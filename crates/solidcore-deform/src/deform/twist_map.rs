//! The twist of a body about an axis ([`TwistMap`]): each slice square to the axis turns about it
//! rigidly, by an angle that follows a smooth law along the twist: evenly from nothing at the
//! start to its whole angle at the end ([`Law::even`]), eased at either end
//! ([`Law::eased`]), or any smooth formula. Material before the start turns rigidly by the
//! law's angle at the start (nothing, for the even and eased laws), and material past the end
//! by its angle at the end.
//!
//! The frame: a point `o` on the axis where the twist starts, the axis' unit direction `a`, and
//! two unit vectors `e1`, `e2` square to it with `e1 x e2 = a`. A point `p` with local
//! coordinates `x = e1.(p - o)`, `y = e2.(p - o)`, `z = a.(p - o)` goes to
//!
//! ```text
//! p' = o + (x cos θ - y sin θ) e1 + (x sin θ + y cos θ) e2 + z a,   θ = A f(clamp(z, 0, L) / L)
//! ```
//!
//! with `L` the twist's length, `A` its angle and `f` its law. The map keeps volumes (its
//! Jacobian determinant is 1) and is one to one whatever the law, so a twist never folds a
//! part into itself.
//!
//! The clamp leaves a crease in the image at the planes `z = 0` and `z = L` where the rate
//! jumps (where the law's slope is not zero), and a jump in curvature where only its
//! curvature is not. A face that crosses one of them has a kinked image no smooth fit follows; the caller
//! splits the body's faces at the two planes first (`solidcore_ops::twist`). Each face then
//! lies in one of three pieces, before, within or after the twist, and is mapped by that
//! piece's own smooth map ([`SpaceMap::pieces`]), which agrees with the twist on the face.

use crate::blend::fillet_section::interval::Ivl;
use crate::curve::curve::p2::Curve;
use crate::deform::law::bounded_sin_cos as sin_cos_certified;
use crate::deform::law::Law;
use crate::deform::{
    Box3, Hessian3, JetEnclosure, SecondJetEnclosure, SpaceMap, Third3, ThirdJetEnclosure,
};
use crate::error::{Result, SolidError};
use crate::geom::axis2_placement::Axis2Placement;
use crate::geom::extent1d::Extent1d;
use crate::geom::extent2d::Extent2d;
use crate::kernel::Kernel;
use crate::math::{det, Point3, Vec3};
use crate::nurbs::curve_enclosure::NurbsCurve;
use crate::nurbs::knots::Side;
use crate::surface::surface::p2::{Surface, SurfaceKind};
use std::sync::Arc;

const OP: &str = "deform::twist";

/// Largest length or coordinate the twist takes (mm).
const MAX_EXTENT: f64 = 1e7;

/// Most whole turns a twist may make.
const MAX_TURNS: f64 = 1000.0;

/// Samples per side of the grid the exact route checks an image on.
const EXACT_SAMPLES: u32 = 6;

/// A plane square to a twist's axis, at its start or its end ([`TwistMap::cut_planes`]):
/// through `origin`, spanned by the unit `u_axis` and `v_axis`, over `domain` in both.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutPlane {
    /// A point on the plane, on the axis.
    pub origin: [f64; 3],
    /// The plane's first direction, square to the axis.
    pub u_axis: [f64; 3],
    /// The plane's second direction, square to the axis and to `u_axis`.
    pub v_axis: [f64; 3],
    /// The plane's extent along each direction, `[-half, half]`.
    pub domain: [f64; 2],
}

/// Which part of the twist a map is ([`TwistMap`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// The whole twist: still before the start, twisting between start and end, turned by the
    /// whole angle after the end.
    Whole,
    /// Before the start: turned rigidly by the law's angle at the start.
    Before,
    /// The twist `θ = A f(z / L)` unclamped, wherever the law is defined (it is the twist
    /// between start and end).
    Within,
    /// After the end: turned rigidly by the law's angle at the end.
    After,
}

/// The twist of space about an axis (module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct TwistMap {
    origin: [f64; 3],
    /// Columns of the frame: `e1`, `e2`, `a` (the axis).
    basis: [[f64; 3]; 3],
    length: f64,
    /// The angle `A` the law scales (radians).
    angle: f64,
    /// The law `f`, over `u = z / L`.
    profile: Arc<Law>,
    /// `A f(0)` and `A f(1)`: the turns before the start and past the end.
    start_angle: f64,
    end_angle: f64,
    piece: Piece,
}

fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite() && c.abs() < MAX_EXTENT)
}

fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = norm(v);
    (l.is_finite() && l > 1e-12).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The sum of the scaled vectors `terms`.
fn combine(terms: &[(f64, [f64; 3])]) -> [f64; 3] {
    terms.iter().fold([0.0; 3], |acc, (f, v)| {
        [acc[0] + f * v[0], acc[1] + f * v[1], acc[2] + f * v[2]]
    })
}

fn pair(i: Ivl) -> (f64, f64) {
    (i.lo, i.hi)
}

fn all_finite<'a>(it: impl IntoIterator<Item = &'a (f64, f64)>) -> bool {
    it.into_iter()
        .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
}

impl TwistMap {
    /// The twist about the axis through `origin` along `axis`, starting at `origin` and
    /// turning by `angle` (radians, right-handed about `axis`) over `length` along it.
    ///
    /// # Errors
    ///
    /// [`SolidError::InvalidInput`] for a non-finite or out-of-range input, a zero axis, a
    /// length not above zero, or an angle of more than [`MAX_TURNS`] turns.
    pub fn new(origin: [f64; 3], axis: [f64; 3], length: f64, angle: f64) -> Result<Self> {
        Self::with_law(origin, axis, length, angle, Law::even())
    }

    /// The twist about the axis through `origin` along `axis`, starting at `origin`, whose
    /// angle at `z` along it is `angle f(z / length)` with `f` the law `profile`, held at its
    /// ends' values before the start and past the end.
    ///
    /// # Errors
    ///
    /// As [`TwistMap::new`], and for a law that is not defined or not smooth (its first three
    /// derivatives bounded) somewhere from `u = 0` to `u = 1`, nested too deeply, or turning by
    /// more than [`MAX_TURNS`] turns.
    pub fn with_law(
        origin: [f64; 3],
        axis: [f64; 3],
        length: f64,
        angle: f64,
        profile: Law,
    ) -> Result<Self> {
        if !finite3(origin) || !finite3(axis) {
            return Err(SolidError::invalid_input(
                OP,
                "the twist axis is not finite",
            ));
        }
        if !(length.is_finite() && length > 0.0 && length < MAX_EXTENT) {
            return Err(SolidError::invalid_input(
                OP,
                "the twist's length must be above zero",
            ));
        }
        if !(angle.is_finite() && angle.abs() <= MAX_TURNS * std::f64::consts::TAU) {
            return Err(SolidError::invalid_input(
                OP,
                "the twist angle is not finite or is too large",
            ));
        }
        let a =
            unit(axis).ok_or_else(|| SolidError::invalid_input(OP, "the twist axis is zero"))?;
        // `e1`: square to `a`, from the world axis least along it.
        let least = if a[0].abs() <= a[1].abs() && a[0].abs() <= a[2].abs() {
            [1.0, 0.0, 0.0]
        } else if a[1].abs() <= a[2].abs() {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        let e1 = unit(cross(least, a))
            .ok_or_else(|| SolidError::invalid_input(OP, "the twist axis is zero"))?;
        let e2 = cross(a, e1);
        let basis = [
            [e1[0], e2[0], a[0]],
            [e1[1], e2[1], a[1]],
            [e1[2], e2[2], a[2]],
        ];
        if !profile.is_shallow() {
            return Err(SolidError::invalid_input(
                OP,
                "the twist's formula is nested too deeply",
            ));
        }
        if profile.first_rough(0.0, 1.0).is_some() {
            return Err(SolidError::invalid_input(
                OP,
                "the twist's formula is not defined, or not smooth, somewhere from u = 0 to 1",
            ));
        }
        let most = (0..64_u32)
            .map(|i| {
                let u = Ivl::new(f64::from(i) / 64.0, f64::from(i + 1) / 64.0);
                profile.jet(u).map_or(f64::INFINITY, |j| j.v.mag())
            })
            .fold(0.0_f64, f64::max);
        let turn = most * angle.abs();
        if turn.is_nan() || turn > MAX_TURNS * std::f64::consts::TAU {
            return Err(SolidError::invalid_input(
                OP,
                "the twist turns too far somewhere along it",
            ));
        }
        let (Some(f0), Some(f1)) = (profile.value(0.0), profile.value(1.0)) else {
            return Err(SolidError::invalid_input(
                OP,
                "the twist's formula is not defined at its ends",
            ));
        };
        Ok(Self {
            origin,
            basis,
            length,
            angle,
            profile: Arc::new(profile),
            start_angle: angle * f0,
            end_angle: angle * f1,
            piece: Piece::Whole,
        })
    }

    /// The planes square to the axis where the twist's rate jumps (its start and its end) that
    /// cut a body inside the box `lo`..`hi`: those the box reaches past on both sides by more
    /// than rounding. Each reaches past the box.
    #[must_use]
    pub fn cut_planes(&self, lo: [f64; 3], hi: [f64; 3]) -> Vec<CutPlane> {
        let (mut z_lo, mut z_hi, mut reach) = (f64::INFINITY, f64::NEG_INFINITY, 0.0_f64);
        for corner in 0..8_u32 {
            let pick = |d: u32, l: f64, h: f64| if corner >> d & 1 == 0 { l } else { h };
            let c = [
                pick(0, lo[0], hi[0]),
                pick(1, lo[1], hi[1]),
                pick(2, lo[2], hi[2]),
            ];
            let [_, _, z] = self.local(c);
            z_lo = z_lo.min(z);
            z_hi = z_hi.max(z);
            reach = reach.max(norm(combine(&[(1.0, c), (-1.0, self.origin)])));
        }
        if !(z_lo.is_finite() && z_hi.is_finite() && reach.is_finite()) {
            return Vec::new();
        }
        let gap = 1e-9 * (1.0 + reach);
        let half = 2.0 * reach + 1.0;
        let a = self.col(2);
        [0.0, self.length]
            .into_iter()
            .filter(|&z| z_lo < z - gap && z_hi > z + gap)
            .map(|z| CutPlane {
                origin: combine(&[(1.0, self.origin), (z, a)]),
                u_axis: self.col(0),
                v_axis: self.col(1),
                domain: [-half, half],
            })
            .collect()
    }

    /// This twist's map for one piece.
    fn as_piece(&self, piece: Piece) -> Self {
        Self {
            piece,
            ..self.clone()
        }
    }

    /// The axis' unit direction.
    #[must_use]
    pub fn axis(&self) -> [f64; 3] {
        self.col(2)
    }

    /// The twist's length along the axis.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.length
    }

    /// Column `c` of the frame (0 `e1`, 1 `e2`, 2 `a`).
    fn col(&self, c: usize) -> [f64; 3] {
        self.basis.map(|row| row.get(c).copied().unwrap_or(0.0))
    }

    /// The local coordinates `(x, y, z)` of `p`.
    #[must_use]
    pub fn local(&self, p: [f64; 3]) -> [f64; 3] {
        let q = combine(&[(1.0, p), (-1.0, self.origin)]);
        [
            dot(q, self.col(0)),
            dot(q, self.col(1)),
            dot(q, self.col(2)),
        ]
    }

    /// The local coordinates of a box, enclosed.
    fn local_box(&self, b: Box3) -> Option<[Ivl; 3]> {
        if !b
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo <= hi)
        {
            return None;
        }
        let [(x0, x1), (y0, y1), (z0, z1)] = b;
        let [ox, oy, oz] = self.origin;
        let q = [
            Ivl::new(x0, x1) - Ivl::from(ox),
            Ivl::new(y0, y1) - Ivl::from(oy),
            Ivl::new(z0, z1) - Ivl::from(oz),
        ];
        Some([0, 1, 2].map(|c| {
            let [b0, b1, b2] = self.col(c);
            q[0] * Ivl::from(b0) + q[1] * Ivl::from(b1) + q[2] * Ivl::from(b2)
        }))
    }

    /// The angle at axial coordinate `z` (not a number where the law is not defined).
    fn angle_at(&self, z: f64) -> f64 {
        let within = |z: f64| {
            self.profile
                .value(z / self.length)
                .map_or(f64::NAN, |f| self.angle * f)
        };
        match self.piece {
            Piece::Before => self.start_angle,
            Piece::Within => within(z),
            Piece::After => self.end_angle,
            Piece::Whole => {
                if z <= 0.0 {
                    self.start_angle
                } else if z >= self.length {
                    self.end_angle
                } else {
                    within(z)
                }
            }
        }
    }

    /// The angle `θ = A f(z / L)` and its first three derivatives along the axis over `z`,
    /// enclosed (the law unclamped); `None` where the law is not defined.
    fn theta_jet(&self, z: Ivl) -> Option<[Ivl; 4]> {
        let l = Ivl::from(self.length);
        let j = self.profile.jet(z / l)?;
        let a = Ivl::from(self.angle);
        Some([
            a * j.v,
            a * j.d1 / l,
            a * j.d2 / (l * l),
            a * j.d3 / (l * l * l),
        ])
    }

    /// The single piece this map is over axial coordinates `z`: its own, or for the whole twist
    /// the one whose closed slab holds `z`; `None` where `z` crosses a plane the rate jumps at.
    fn piece_over(&self, z: Ivl) -> Option<Piece> {
        match self.piece {
            Piece::Whole if z.hi <= 0.0 => Some(Piece::Before),
            Piece::Whole if z.lo >= self.length => Some(Piece::After),
            Piece::Whole if z.lo >= 0.0 && z.hi <= self.length => Some(Piece::Within),
            Piece::Whole => None,
            p => Some(p),
        }
    }

    /// The angle and the rate (`dθ/dz`) over axial coordinates `z`, enclosed: for a box that
    /// crosses a plane the rate jumps at, the hull of the rates on both sides, which still
    /// encloses every difference quotient (the map is continuous and smooth piece by piece).
    /// `None` where the law is not defined.
    fn angle_rate(&self, z: Ivl) -> Option<(Ivl, Ivl)> {
        let zero = Ivl::from(0.0);
        match self.piece_over(z) {
            Some(Piece::Before) => Some((Ivl::from(self.start_angle), zero)),
            Some(Piece::After) => Some((Ivl::from(self.end_angle), zero)),
            Some(Piece::Within) => self.theta_jet(z).map(|[t, t1, ..]| (t, t1)),
            Some(Piece::Whole) | None => {
                let clamped = Ivl::new(z.lo.clamp(0.0, self.length), z.hi.clamp(0.0, self.length));
                let [t, t1, ..] = self.theta_jet(clamped)?;
                Some((t, t1.hull(zero)))
            }
        }
    }

    /// World vector of local components `v` (enclosed).
    fn world(&self, v: [Ivl; 3]) -> [Ivl; 3] {
        self.basis
            .map(|[b0, b1, b2]| v[0] * Ivl::from(b0) + v[1] * Ivl::from(b1) + v[2] * Ivl::from(b2))
    }

    /// Entry `(i, p)` of the frame, as an interval.
    fn b(&self, i: usize, p: usize) -> Ivl {
        Ivl::from(
            self.basis
                .get(i)
                .and_then(|row| row.get(p))
                .copied()
                .unwrap_or(0.0),
        )
    }

    /// `B M Bᵀ`: a local matrix in world coordinates.
    fn in_world(&self, m: &[[Ivl; 3]; 3]) -> [[Ivl; 3]; 3] {
        [0, 1, 2].map(|i| {
            [0, 1, 2].map(|j| {
                let mut acc = Ivl::from(0.0);
                for (p, row) in m.iter().enumerate() {
                    for (q, &v) in row.iter().enumerate() {
                        acc = acc + self.b(i, p) * v * self.b(j, q);
                    }
                }
                acc
            })
        })
    }

    /// `(sin θ, cos θ, [θ′, θ″, θ‴])` over the local box `x` of a single piece (`None` where
    /// it crosses a plane the rate jumps at, or the law is not defined).
    fn smooth_parts(&self, x: &[Ivl; 3]) -> Option<(Ivl, Ivl, [Ivl; 3])> {
        let zero = Ivl::from(0.0);
        let (theta, rates) = match self.piece_over(x[2])? {
            Piece::Before => (Ivl::from(self.start_angle), [zero; 3]),
            Piece::After => (Ivl::from(self.end_angle), [zero; 3]),
            Piece::Within | Piece::Whole => {
                let [t, t1, t2, t3] = self.theta_jet(x[2])?;
                (t, [t1, t2, t3])
            }
        };
        let (s, c) = sin_cos_certified(theta);
        Some((s, c, rates))
    }

    /// The world vector `v` turned about the axis by `theta`.
    fn turn_vector(&self, theta: f64, v: [f64; 3]) -> [f64; 3] {
        let (e1, e2, a) = (self.col(0), self.col(1), self.col(2));
        let (x, y, z) = (dot(v, e1), dot(v, e2), dot(v, a));
        let (s, c) = (det::sin(theta), det::cos(theta));
        combine(&[(x * c - y * s, e1), (x * s + y * c, e2), (z, a)])
    }

    /// The rigid turn about the axis by `theta`, as a placement (the world axes' images and the
    /// origin's).
    fn turn(&self, theta: f64) -> Result<Axis2Placement> {
        let ex = self.turn_vector(theta, [1.0, 0.0, 0.0]);
        let ey = self.turn_vector(theta, [0.0, 1.0, 0.0]);
        let ez = self.turn_vector(theta, [0.0, 0.0, 1.0]);
        // M(x) = Q x + b with M(o) = o.
        let o = self.origin;
        let q_o = combine(&[(o[0], ex), (o[1], ey), (o[2], ez)]);
        let b = combine(&[(1.0, o), (-1.0, q_o)]);
        let mut place = Axis2Placement::default();
        place.set_canonical(
            Point3::new(b[0], b[1], b[2]),
            Vec3::new(ex[0], ex[1], ex[2]),
            Vec3::new(ey[0], ey[1], ey[2]),
        )?;
        Ok(place)
    }

    /// The twisted point of world point `p`.
    fn twisted(&self, p: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = self.local(p);
        let theta = self.angle_at(z);
        let (s, c) = (det::sin(theta), det::cos(theta));
        combine(&[
            (1.0, self.origin),
            (x * c - y * s, self.col(0)),
            (x * s + y * c, self.col(1)),
            (z, self.col(2)),
        ])
    }
}

impl SpaceMap for TwistMap {
    fn map_point(&self, _k: &Kernel, p: Point3) -> Result<Point3> {
        let out = self.twisted([p.x, p.y, p.z]);
        if !out.iter().all(|c| c.is_finite()) {
            return Err(SolidError::invalid_input(
                OP,
                "a point twists to a non-finite one",
            ));
        }
        Ok(Point3::new(out[0], out[1], out[2]))
    }

    fn enclose_box(&self, _k: &Kernel, p_box: Box3) -> Result<Option<Box3>> {
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let Some((theta, _)) = self.angle_rate(x[2]) else {
            return Ok(None);
        };
        let (s, c) = sin_cos_certified(theta);
        let v = self.world([c * x[0] - s * x[1], s * x[0] + c * x[1], x[2]]);
        let [o0, o1, o2] = self.origin;
        let out = [
            pair(Ivl::from(o0) + v[0]),
            pair(Ivl::from(o1) + v[1]),
            pair(Ivl::from(o2) + v[2]),
        ];
        Ok(all_finite(&out).then_some(out))
    }

    fn enclose_jet(&self, _k: &Kernel, p_box: Box3) -> Result<Option<JetEnclosure>> {
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let Some((theta, k)) = self.angle_rate(x[2]) else {
            return Ok(None);
        };
        let (s, c) = sin_cos_certified(theta);
        let (z, one) = (Ivl::from(0.0), Ivl::from(1.0));
        // Rows: the image's `e1`, `e2`, `a` components; columns: `x`, `y`, `z`.
        let local = [
            [c, z - s, z - k * (s * x[0] + c * x[1])],
            [s, c, k * (c * x[0] - s * x[1])],
            [z, z, one],
        ];
        let j = self.in_world(&local).map(|row| row.map(pair));
        if !all_finite(j.iter().flatten()) {
            return Ok(None);
        }
        // The Jacobian is enclosed over the whole box, so the mean value theorem needs no slack.
        Ok(Some((j, [(0.0, 0.0); 3])))
    }

    fn enclose_second_jet(&self, k: &Kernel, p_box: Box3) -> Result<Option<SecondJetEnclosure>> {
        let Some((j, _)) = self.enclose_jet(k, p_box)? else {
            return Ok(None);
        };
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let Some((s, c, [k1, k2, _])) = self.smooth_parts(&x) else {
            return Ok(None);
        };
        let z = Ivl::from(0.0);
        let k1sq = k1 * k1;
        let (sx_cy, cx_sy) = (s * x[0] + c * x[1], c * x[0] - s * x[1]);
        // Local second derivatives of the image's `e1` and `e2` components (the `a` component's
        // are zero), with `θ′ = k1`, `θ″ = k2`; only their `xz`, `yz` and `zz` entries are not
        // zero: `x'_xz = -k1 s`, `x'_yz = -k1 c`, `x'_zz = -k2 (sx + cy) - k1² (cx - sy)`,
        // `y'_xz = k1 c`, `y'_yz = -k1 s`, `y'_zz = k2 (cx - sy) - k1² (sx + cy)`.
        let local = [
            (z - k1 * s, z - k1 * c, z - k2 * sx_cy - k1sq * cx_sy),
            (k1 * c, z - k1 * s, k2 * cx_sy - k1sq * sx_cy),
        ];
        // World `H_ijl = Σ_p b_ip (xz_p (b_j0 b_l2 + b_j2 b_l0) + yz_p (b_j1 b_l2 + b_j2 b_l1)
        //   + zz_p b_j2 b_l2)`.
        let mut h: Hessian3 = [[[(0.0, 0.0); 3]; 3]; 3];
        for (i, hi) in h.iter_mut().enumerate() {
            for (jj, hij) in hi.iter_mut().enumerate() {
                for (ll, out) in hij.iter_mut().enumerate() {
                    let xz = self.b(jj, 0) * self.b(ll, 2) + self.b(jj, 2) * self.b(ll, 0);
                    let yz = self.b(jj, 1) * self.b(ll, 2) + self.b(jj, 2) * self.b(ll, 1);
                    let zz = self.b(jj, 2) * self.b(ll, 2);
                    let mut acc = Ivl::from(0.0);
                    for (p, &(hxz, hyz, hzz)) in local.iter().enumerate() {
                        acc = acc + self.b(i, p) * (hxz * xz + hyz * yz + hzz * zz);
                    }
                    *out = pair(acc);
                }
            }
        }
        if !all_finite(h.iter().flatten().flatten()) {
            return Ok(None);
        }
        Ok(Some((j, h)))
    }

    fn enclose_third_jet(&self, k: &Kernel, p_box: Box3) -> Result<Option<ThirdJetEnclosure>> {
        let Some((j, h)) = self.enclose_second_jet(k, p_box)? else {
            return Ok(None);
        };
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let Some((s, c, [k1, k2, k3])) = self.smooth_parts(&x) else {
            return Ok(None);
        };
        let z = Ivl::from(0.0);
        let k1sq = k1 * k1;
        let (sx_cy, cx_sy) = (s * x[0] + c * x[1], c * x[0] - s * x[1]);
        let (three_k1k2, k3_less) = (Ivl::from(3.0) * k1 * k2, k3 - k1sq * k1);
        // Local third derivatives, from the second ones above (`d(sx + cy)/dz = θ′(cx - sy)`,
        // `d(cx - sy)/dz = -θ′(sx + cy)`): only those with at least two `z`s are not zero, and
        // a mixed one is the same in any order:
        // `x'_xzz = -k2 s - k1² c`, `x'_yzz = -k2 c + k1² s`,
        // `x'_zzz = -(k3 - k1³)(sx + cy) - 3 k1 k2 (cx - sy)`,
        // `y'_xzz = k2 c - k1² s`, `y'_yzz = -k2 s - k1² c`,
        // `y'_zzz = (k3 - k1³)(cx - sy) - 3 k1 k2 (sx + cy)`.
        let local = [
            (
                z - k2 * s - k1sq * c,
                k1sq * s - k2 * c,
                z - k3_less * sx_cy - three_k1k2 * cx_sy,
            ),
            (
                k2 * c - k1sq * s,
                z - k2 * s - k1sq * c,
                k3_less * cx_sy - three_k1k2 * sx_cy,
            ),
        ];
        // World `T_ijlm = Σ_p b_ip (xzz_p S_0 + yzz_p S_1 + zzz_p b_j2 b_l2 b_m2)`, with
        // `S_q = b_jq b_l2 b_m2 + b_j2 b_lq b_m2 + b_j2 b_l2 b_mq`.
        let mut t: Third3 = [[[[(0.0, 0.0); 3]; 3]; 3]; 3];
        for (i, ti) in t.iter_mut().enumerate() {
            for (jj, tij) in ti.iter_mut().enumerate() {
                for (ll, tijl) in tij.iter_mut().enumerate() {
                    for (mm, out) in tijl.iter_mut().enumerate() {
                        let two_z = |q: usize| {
                            self.b(jj, q) * self.b(ll, 2) * self.b(mm, 2)
                                + self.b(jj, 2) * self.b(ll, q) * self.b(mm, 2)
                                + self.b(jj, 2) * self.b(ll, 2) * self.b(mm, q)
                        };
                        let (s0, s1) = (two_z(0), two_z(1));
                        let zzz = self.b(jj, 2) * self.b(ll, 2) * self.b(mm, 2);
                        let mut acc = Ivl::from(0.0);
                        for (p, &(txzz, tyzz, tzzz)) in local.iter().enumerate() {
                            acc = acc + self.b(i, p) * (txzz * s0 + tyzz * s1 + tzzz * zzz);
                        }
                        *out = pair(acc);
                    }
                }
            }
        }
        if !all_finite(t.iter().flatten().flatten().flatten()) {
            return Ok(None);
        }
        Ok(Some((j, h, t)))
    }

    /// Before the start: the surface itself. After the end: the surface turned by the whole
    /// angle. Within: a surface in one slice square to the axis (a flat face across the part)
    /// turned with it. Anything else is refitted, a surface of revolution about the axis too:
    /// the twist keeps it as a set, but swings its face round it, past the angles the surface
    /// is made over, and a face all the way round has its seam edge twisted into a helix.
    fn exact_surface(
        &self,
        k: &Kernel,
        surface: &Surface,
        domain: &Extent2d,
    ) -> Result<Option<Surface>> {
        match self.exact_image(k, surface, domain) {
            Err(e) if e.is_cancelled() => Err(e),
            Err(_) => Ok(None),
            Ok(image) => Ok(image),
        }
    }

    /// Before the start: the edge itself. After the end: the edge turned by the whole angle.
    /// Within: an edge in one slice square to the axis, turned with it.
    fn exact_curve(
        &self,
        k: &Kernel,
        curve: &Curve,
        interval: Extent1d,
    ) -> Result<Option<(Curve, Extent1d)>> {
        match self.exact_edge(k, curve, interval) {
            Err(e) if e.is_cancelled() => Err(e),
            Err(_) => Ok(None),
            Ok(image) => Ok(image),
        }
    }

    /// Every direction square to the axis: a line along one lies in one slice, which the twist
    /// turns rigidly. The Jacobian is a turn plus `k r` along the turning direction for each
    /// unit along the axis (`r` the distance from the axis), so it stretches by at most
    /// `1 + |k| r`.
    fn straight_direction_near(
        &self,
        k: &Kernel,
        p_box: Box3,
        dir: [f64; 3],
    ) -> Result<Option<([f64; 3], f64)>> {
        k.check_cancelled(OP)?;
        let a = self.col(2);
        let Some(d) = unit(dir) else {
            return Ok(None);
        };
        let along = dot(d, a);
        if along.abs() > 1e-6 {
            return Ok(None);
        }
        let Some(kept) = unit(combine(&[(1.0, d), (-along, a)])) else {
            return Ok(None);
        };
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let Some((_, rate)) = self.angle_rate(x[2]) else {
            return Ok(None);
        };
        let reach = (Ivl::from(x[0].mag()) * Ivl::from(x[0].mag())
            + Ivl::from(x[1].mag()) * Ivl::from(x[1].mag()))
        .sqrt();
        let lip = (Ivl::from(1.0) + Ivl::from(rate.mag()) * reach).hi * (1.0 + 1e-9);
        Ok(lip.is_finite().then_some((kept, lip)))
    }

    /// Before, within and after, for the whole twist.
    fn pieces(&self) -> Vec<Box<dyn SpaceMap + '_>> {
        if self.piece != Piece::Whole {
            return Vec::new();
        }
        [Piece::Before, Piece::Within, Piece::After]
            .into_iter()
            .map(|p| Box::new(self.as_piece(p)) as Box<dyn SpaceMap>)
            .collect()
    }

    /// Two turns about the axis by angles `δ` apart differ by at most `r |δ|` at distance `r`
    /// from it; a piece's angle differs from the twist's only past the slab it holds, there by
    /// at most `|A| max|f′| Δu` (the mean value theorem, `f′` over the stretch `Δu` of `u` past
    /// it): before the start the twist moves on from `f(0)` over `u` from 0 to
    /// `min(z, L) / L`; within, the law runs on from `f(0)` below the start and `f(1)` past the
    /// end, where the twist holds them; after the end the twist has not yet reached `f(1)` over
    /// `u` from `max(z, 0) / L` to 1.
    fn piece_gap(&self, piece: usize, p_box: Box3) -> Option<f64> {
        if self.piece != Piece::Whole {
            return None;
        }
        let x = self.local_box(p_box)?;
        let reach = (Ivl::from(x[0].mag()) * Ivl::from(x[0].mag())
            + Ivl::from(x[1].mag()) * Ivl::from(x[1].mag()))
        .sqrt();
        let (z, l) = (x[2], Ivl::from(self.length));
        let a = Ivl::from(self.angle.abs());
        // `|A| max|f′| (u1 - u0)` over `u` from `z0 / L` to `z1 / L` (zero when that is empty).
        let swing = |z0: f64, z1: f64| -> Option<Ivl> {
            if z0.is_nan() || z1.is_nan() || z1 <= z0 {
                return Some(Ivl::from(0.0));
            }
            let u = Ivl::new(z0, z1) / l;
            let slope = Ivl::from(self.profile.jet(u)?.d1.mag());
            Some(a * slope * ((Ivl::from(z1) - Ivl::from(z0)) / l))
        };
        let angle = match piece {
            0 => swing(0.0, z.hi.min(self.length))?,
            1 => swing(z.lo, 0.0)?.max_with(swing(self.length, z.hi)?),
            2 => swing(z.lo.max(0.0), self.length)?,
            _ => return None,
        };
        let gap = (angle * reach).hi;
        gap.is_finite().then_some(gap)
    }
}

/// `max(a, b)` for intervals of non-negative bounds, upward.
trait MaxWith {
    fn max_with(self, other: Self) -> Self;
}

impl MaxWith for Ivl {
    fn max_with(self, other: Self) -> Self {
        Ivl::new(self.lo.max(other.lo), self.hi.max(other.hi))
    }
}

impl TwistMap {
    /// The exact image of `surface` over `domain` (see [`TwistMap::exact_surface`]).
    fn exact_image(
        &self,
        k: &Kernel,
        surface: &Surface,
        domain: &Extent2d,
    ) -> Result<Option<Surface>> {
        let theta = match self.piece {
            Piece::Whole => return Ok(None),
            Piece::Before if self.start_angle == 0.0 => return Ok(Some(surface.clone())),
            Piece::Before => Some(self.start_angle),
            Piece::After => Some(self.end_angle),
            Piece::Within => None,
        };
        if let Some(theta) = theta {
            let mut image = surface.clone();
            image.transform(k, &self.turn(theta)?, None)?;
            return self.checked_turned(k, surface, domain, image);
        }
        let a = self.col(2);
        // A slice square to the axis: a plane whose normal is along it.
        if let SurfaceKind::Plane(plane) = surface.kind() {
            let n = plane.position().z_axis();
            let n = [n.x, n.y, n.z];
            let along = dot(n, a) / norm(n).max(f64::MIN_POSITIVE);
            if along.abs() >= 1.0 - 1e-12 {
                let o = plane.position().origin();
                let theta = self.angle_at(self.local([o.x, o.y, o.z])[2]);
                let mut image = surface.clone();
                image.transform(k, &self.turn(theta)?, None)?;
                return self.checked_turned(k, surface, domain, image);
            }
            return Ok(None);
        }
        Ok(None)
    }

    /// `image` when, at a grid of the face's points, it holds the twisted point at the same
    /// parameters and faces where the twist turns the face's normal: for a face turned
    /// rigidly, by the angle at that point.
    fn checked_turned(
        &self,
        k: &Kernel,
        surface: &Surface,
        domain: &Extent2d,
        image: Surface,
    ) -> Result<Option<Surface>> {
        let n_s = f64::from(EXACT_SAMPLES);
        for i in 0..=EXACT_SAMPLES {
            for j in 0..=EXACT_SAMPLES {
                let uv = domain.evaluate(f64::from(i) / n_s, f64::from(j) / n_s);
                let p = surface.evaluate_point(k, uv)?;
                let nrm = surface.evaluate_normal(k, uv, Side::Left, Side::Left)?;
                let p = [p.x, p.y, p.z];
                let want = self.twisted(p);
                let want_n =
                    self.turn_vector(self.angle_at(self.local(p)[2]), [nrm.x, nrm.y, nrm.z]);
                let q = image.evaluate_point(k, uv)?;
                let qn = image.evaluate_normal(k, uv, Side::Left, Side::Left)?;
                let qn = [qn.x, qn.y, qn.z];
                let reach = 1.0 + norm(combine(&[(1.0, p), (-1.0, self.origin)]));
                let gap = norm(combine(&[(1.0, [q.x, q.y, q.z]), (-1.0, want)]));
                if !(gap <= 1e-9 * reach && dot(qn, want_n) >= 0.5 * norm(qn) * norm(want_n)) {
                    return Ok(None);
                }
            }
        }
        Ok(Some(image))
    }

    /// The exact image of an edge (see [`TwistMap::exact_curve`]).
    fn exact_edge(
        &self,
        k: &Kernel,
        curve: &Curve,
        interval: Extent1d,
    ) -> Result<Option<(Curve, Extent1d)>> {
        let theta = match self.piece {
            Piece::Whole => return Ok(None),
            Piece::Before if self.start_angle == 0.0 => return Ok(Some((curve.clone(), interval))),
            Piece::Before => self.start_angle,
            Piece::After => self.end_angle,
            Piece::Within => {
                // In one slice: its control points all at one `z`.
                let Some(base) = curve.b_spline_base() else {
                    return Ok(None);
                };
                let nc = NurbsCurve::of(base)?;
                let mut zs = Vec::new();
                let mut reach = 1.0_f64;
                for c in nc.pw.chunks_exact(4) {
                    let &[x, y, z, w] = c else {
                        return Ok(None);
                    };
                    if !(w.is_finite() && w > 0.0) {
                        return Ok(None);
                    }
                    let l = self.local([x / w, y / w, z / w]);
                    reach = l.iter().fold(reach, |m, v| m.max(v.abs()));
                    zs.push(l[2]);
                }
                let Some(&z0) = zs.first() else {
                    return Ok(None);
                };
                if !zs.iter().all(|z| (z - z0).abs() <= 1e-9 * reach) {
                    return Ok(None);
                }
                self.angle_at(z0)
            }
        };
        let (t0, t1) = (interval.min(), interval.max());
        if !(t0.is_finite() && t1.is_finite() && t1 > t0) {
            return Ok(None);
        }
        let mut image = curve.clone();
        image.transform(k, &self.turn(theta)?, None)?;
        for j in 0..=EXACT_SAMPLES {
            let t = t0 + (t1 - t0) * f64::from(j) / f64::from(EXACT_SAMPLES);
            let p = curve.evaluate_point(k, t)?;
            let p = [p.x, p.y, p.z];
            let want = self.twisted(p);
            let q = image.evaluate_point(k, t)?;
            let reach = 1.0 + norm(combine(&[(1.0, p), (-1.0, self.origin)]));
            let gap = norm(combine(&[(1.0, [q.x, q.y, q.z]), (-1.0, want)]));
            if gap.is_nan() || gap > 1e-9 * reach {
                return Ok(None);
            }
        }
        Ok(Some((image, interval)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Point3, b: [f64; 3], tol: f64) -> bool {
        (a.x - b[0]).abs() < tol && (a.y - b[1]).abs() < tol && (a.z - b[2]).abs() < tol
    }

    /// About +z from the origin, a quarter turn over 10: before the start nothing moves, halfway
    /// a point on +x turns an eighth of a turn, and past the end a quarter.
    #[test]
    fn canonical_twist_points() {
        let k = Kernel::default();
        let m =
            TwistMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, std::f64::consts::FRAC_PI_2).unwrap();
        let h = std::f64::consts::FRAC_1_SQRT_2;
        assert!(close(
            m.map_point(&k, Point3::new(2.0, 1.0, -3.0)).unwrap(),
            [2.0, 1.0, -3.0],
            1e-12
        ));
        assert!(close(
            m.map_point(&k, Point3::new(2.0, 0.0, 5.0)).unwrap(),
            [2.0 * h, 2.0 * h, 5.0],
            1e-12
        ));
        assert!(close(
            m.map_point(&k, Point3::new(2.0, 0.0, 14.0)).unwrap(),
            [0.0, 2.0, 14.0],
            1e-12
        ));
        // the axis stays put
        assert!(close(
            m.map_point(&k, Point3::new(0.0, 0.0, 7.0)).unwrap(),
            [0.0, 0.0, 7.0],
            1e-12
        ));
    }

    fn slanted() -> TwistMap {
        TwistMap::new([0.5, -1.0, 2.0], [0.3, 1.0, 0.2], 6.0, 1.3).unwrap()
    }

    fn slanted_with(law: Law) -> TwistMap {
        TwistMap::with_law([0.5, -1.0, 2.0], [0.3, 1.0, 0.2], 6.0, 1.3, law).unwrap()
    }

    /// The cuff: no twist in the middle, tightening towards both ends, which turn by `∓A`.
    fn cuff() -> Law {
        Law::var()
            .times(Law::constant(2.0))
            .minus(Law::constant(1.0))
            .powi(3)
    }

    /// Box, Jacobian, Hessian and third-derivative enclosures over a box inside the twist
    /// contain the map, its differences, and the differences of its Hessian (enclosed at
    /// single points) at sample points of the box, in every entry: for the even twist, an
    /// eased one and a formula (whose rate, curvature and third derivative all vary).
    #[test]
    fn enclosures_contain_samples() {
        for m in [
            slanted(),
            slanted_with(Law::eased(
                crate::deform::law::Continuity::Curvature,
                crate::deform::law::Continuity::Tangent,
            )),
            slanted_with(cuff()),
            slanted_with(
                Law::var()
                    .times(Law::constant(5.0))
                    .apply("sin")
                    .unwrap()
                    .plus(Law::var()),
            ),
        ] {
            enclosures_contain_samples_of(&m);
        }
    }

    fn enclosures_contain_samples_of(m: &TwistMap) {
        let k = Kernel::default();
        // a box well inside the twist (z from about 1.3 to 3.4 along the axis)
        let bx: Box3 = [(1.0, 2.0), (1.0, 2.5), (2.0, 3.0)];
        let x = m.local_box(bx).unwrap();
        assert!(x[2].lo > 0.0 && x[2].hi < m.length());
        let out = m.enclose_box(&k, bx).unwrap().unwrap();
        let (j, h, t) = m.enclose_third_jet(&k, bx).unwrap().unwrap();
        let e = 1e-4;
        let f = |q: [f64; 3]| {
            let r = m.map_point(&k, Point3::new(q[0], q[1], q[2])).unwrap();
            [r.x, r.y, r.z]
        };
        let hess_at = |q: [f64; 3]| {
            m.enclose_second_jet(&k, [(q[0], q[0]), (q[1], q[1]), (q[2], q[2])])
                .unwrap()
                .unwrap()
                .1
        };
        let third_at = |q: [f64; 3]| {
            m.enclose_third_jet(&k, [(q[0], q[0]), (q[1], q[1]), (q[2], q[2])])
                .unwrap()
                .unwrap()
                .2
        };
        let mid = |i: (f64, f64)| 0.5 * (i.0 + i.1);
        let mut third_nonzero = 0;
        for a in 0..=2 {
            for b in 0..=2 {
                for c in 0..=2 {
                    let p = [
                        1.0 + f64::from(a) / 2.0,
                        1.0 + 0.75 * f64::from(b),
                        2.0 + f64::from(c) / 2.0,
                    ];
                    let v = f(p);
                    for i in 0..3 {
                        assert!(out[i].0 - 1e-9 <= v[i] && v[i] <= out[i].1 + 1e-9);
                    }
                    for l in 0..3 {
                        let (mut pp, mut pm) = (p, p);
                        pp[l] += e;
                        pm[l] -= e;
                        let (fp, fm) = (f(pp), f(pm));
                        let (hp, hm) = (hess_at(pp), hess_at(pm));
                        for row in 0..3 {
                            let d = (fp[row] - fm[row]) / (2.0 * e);
                            assert!(j[row][l].0 - 1e-6 <= d && d <= j[row][l].1 + 1e-6);
                            let d2 = (fp[row] - 2.0 * v[row] + fm[row]) / (e * e);
                            assert!(h[row][l][l].0 - 1e-3 <= d2 && d2 <= h[row][l][l].1 + 1e-3);
                            for jj in 0..3 {
                                for kk in 0..3 {
                                    let d3 =
                                        (mid(hp[row][jj][kk]) - mid(hm[row][jj][kk])) / (2.0 * e);
                                    let (lo, hi) = t[row][jj][kk][l];
                                    assert!(
                                        lo - 1e-6 <= d3 && d3 <= hi + 1e-6,
                                        "T[{row}][{jj}][{kk}][{l}] {d3} not in [{lo}, {hi}]"
                                    );
                                    // at the point itself the enclosure is all but exact
                                    let tp = third_at(p)[row][jj][kk][l];
                                    assert!(
                                        (mid(tp) - d3).abs() <= 1e-5 * (1.0 + d3.abs()),
                                        "T[{row}][{jj}][{kk}][{l}] at {p:?}: {d3} vs {tp:?}"
                                    );
                                    third_nonzero += usize::from(d3.abs() > 1e-4);
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(third_nonzero > 0);
    }

    /// A formula that does not start at zero turns everything before the start by its angle
    /// there, and everything past the end by its angle at the end; the cuff's middle does not
    /// turn at all.
    #[test]
    fn a_formula_turns_the_ends_by_its_values_there() {
        let k = Kernel::default();
        let a = std::f64::consts::FRAC_PI_2;
        let m = TwistMap::with_law([0.0; 3], [0.0, 0.0, 1.0], 10.0, a, cuff()).unwrap();
        // before the start: turned by -a, so +x goes to -y
        assert!(close(
            m.map_point(&k, Point3::new(2.0, 0.0, -3.0)).unwrap(),
            [0.0, -2.0, -3.0],
            1e-12
        ));
        // the middle stays
        assert!(close(
            m.map_point(&k, Point3::new(2.0, 0.0, 5.0)).unwrap(),
            [2.0, 0.0, 5.0],
            1e-12
        ));
        // past the end: turned by +a
        assert!(close(
            m.map_point(&k, Point3::new(2.0, 0.0, 12.0)).unwrap(),
            [0.0, 2.0, 12.0],
            1e-12
        ));
        // an eased twist meets the untwisted part with no change in rate: a box a little past
        // the start is much nearer the piece within than the even twist's (second order)
        let eased = TwistMap::with_law(
            [0.0; 3],
            [0.0, 0.0, 1.0],
            10.0,
            1.0,
            Law::eased(
                crate::deform::law::Continuity::Tangent,
                crate::deform::law::Continuity::Tangent,
            ),
        )
        .unwrap();
        let even = TwistMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, 1.0).unwrap();
        let near = [(0.0, 2.0), (0.0, 0.0), (-1e-3, 5.0)];
        let (ge, gv) = (
            eased.piece_gap(1, near).unwrap(),
            even.piece_gap(1, near).unwrap(),
        );
        assert!(ge > 0.0 && ge < 1e-3 * gv, "eased {ge} even {gv}");
    }

    /// Across the start or end plane the map is only piecewise smooth: no second jet there,
    /// but the first-order enclosure still holds every difference quotient across the plane.
    #[test]
    fn across_a_plane_only_the_first_order_holds() {
        let k = Kernel::default();
        let m = TwistMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, 1.0).unwrap();
        let bx: Box3 = [(1.0, 2.0), (-1.0, 1.0), (-1.0, 1.0)];
        assert!(m.enclose_second_jet(&k, bx).unwrap().is_none());
        let (j, _) = m.enclose_jet(&k, bx).unwrap().unwrap();
        let f = |q: [f64; 3]| {
            let r = m.map_point(&k, Point3::new(q[0], q[1], q[2])).unwrap();
            [r.x, r.y, r.z]
        };
        // a secant across z = 0
        let (p, q) = ([1.5, 0.5, -0.5], [1.5, 0.5, 0.5]);
        let (fp, fq) = (f(p), f(q));
        for row in 0..3 {
            let d = fq[row] - fp[row];
            assert!(j[row][2].0 - 1e-12 <= d && d <= j[row][2].1 + 1e-12);
        }
    }

    /// A box a hair past the start plane is within a hair of the piece within the twist, and a
    /// box well across it is far from every piece; one past the end is the piece after, exactly.
    #[test]
    fn piece_gaps() {
        let m = TwistMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, 1.0).unwrap();
        let pieces = m.pieces();
        assert_eq!(pieces.len(), 3);
        let hair = [(0.0, 2.0), (0.0, 0.0), (-1e-12, 5.0)];
        let g = m.piece_gap(1, hair).unwrap();
        assert!(g > 0.0 && g < 1e-11);
        // the piece within twists evenly below the plane too
        let k = Kernel::default();
        let q = pieces[1]
            .map_point(&k, Point3::new(1.0, 0.0, -1.0))
            .unwrap();
        assert!(close(
            q,
            [det::cos(-1.0 / 10.0), det::sin(-1.0 / 10.0), -1.0],
            1e-12
        ));
        let across = [(0.0, 2.0), (0.0, 0.0), (-1.0, 5.0)];
        assert!((0..3).all(|i| m.piece_gap(i, across).unwrap() > 0.05));
        // (outward rounding leaves a zero gap a few of the least positive numbers)
        assert!(
            m.piece_gap(2, [(0.0, 2.0), (0.0, 0.0), (11.0, 12.0)])
                .unwrap()
                <= 1e-290
        );
        assert!(
            m.piece_gap(0, [(0.0, 2.0), (0.0, 0.0), (-3.0, -1.0)])
                .unwrap()
                <= 1e-290
        );
    }

    #[test]
    fn refuses_bad_input() {
        assert!(TwistMap::new([0.0; 3], [0.0; 3], 1.0, 1.0).is_err());
        assert!(TwistMap::new([0.0; 3], [0.0, 0.0, 1.0], 0.0, 1.0).is_err());
        assert!(TwistMap::new([0.0; 3], [0.0, 0.0, 1.0], 1.0, f64::NAN).is_err());
        assert!(TwistMap::new([f64::INFINITY, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, 1.0).is_err());
        let z = [0.0, 0.0, 1.0];
        // not smooth at u = 0 (an unbounded slope), not defined past u = 0.5, a pole inside
        for law in [
            Law::var().apply("sqrt").unwrap(),
            Law::constant(0.5).minus(Law::var()).apply("ln").unwrap(),
            Law::constant(1.0).over(Law::var().minus(Law::constant(0.3))),
        ] {
            assert!(TwistMap::with_law([0.0; 3], z, 10.0, 1.0, law).is_err());
        }
        // turning too far somewhere along it, though not at its ends
        let bump = Law::var()
            .times(Law::constant(std::f64::consts::PI))
            .apply("sin")
            .unwrap()
            .times(Law::constant(1e4));
        assert!(TwistMap::with_law([0.0; 3], z, 10.0, 1.0, bump).is_err());
    }
}
