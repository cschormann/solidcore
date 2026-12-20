//! The taper of a body along an axis ([`TaperMap`]): each slice square to the axis is scaled
//! about the axis, by a factor that follows a smooth law along the taper: evenly from 1 at the
//! start to the end's scale `K` ([`Law::even`]), eased at either end ([`Law::eased`]), or any
//! smooth formula. Material before the start is scaled by the law's factor at the start (1, for
//! the even and eased laws), and material past the end by its factor at the end. Positions
//! along the axis do not move.
//!
//! The frame: a point `o` on the axis where the taper starts, the axis' unit direction `a`, and
//! two unit vectors `e1`, `e2` square to it with `e1 x e2 = a`; for a taper in one direction
//! only, `e1` is that direction. A point `p` with local coordinates `x = e1.(p - o)`,
//! `y = e2.(p - o)`, `z = a.(p - o)` goes to
//!
//! ```text
//! p' = o + s(z) x e1 + t(z) y e2 + z a,   s(z) = 1 + (K - 1) f(clamp(z, 0, L) / L)
//! ```
//!
//! with `L` the taper's length, `f` its law, and `t = s` for a taper both ways across the axis
//! or `t = 1` for one in the direction `e1` only (a wedge). The Jacobian determinant is `s t`,
//! so the map is one to one while the scale stays above zero, which [`TaperMap::with_law`]
//! checks along the whole taper. It does not keep volumes.
//!
//! As for a twist ([`crate::deform::TwistMap`]), the clamp creases the image at the planes
//! `z = 0` and `z = L` where the law's slope is not zero; the caller splits the body's faces
//! there first (`solidcore_ops::taper`), and each face is mapped by its piece's smooth map
//! ([`SpaceMap::pieces`]).

use crate::blend::fillet_section::interval::Ivl;
use crate::curve::curve::p2::Curve;
use crate::deform::law::Law;
use crate::deform::{
    Box3, Hessian3, JetEnclosure, SecondJetEnclosure, SpaceMap, Third3, ThirdJetEnclosure,
    PARALLEL_TO_ROUNDING,
};
use crate::error::{Result, SolidError};
use crate::geom::extent1d::Extent1d;
use crate::geom::extent2d::Extent2d;
use crate::kernel::Kernel;
use crate::math::Point3;
use crate::nurbs::knots::Side;
use crate::surface::surface::p2::{Surface, SurfaceKind};
use std::sync::Arc;

const OP: &str = "deform::taper";

/// Largest length or coordinate the taper takes (mm).
const MAX_EXTENT: f64 = 1e7;

/// Largest scale, and the inverse of the smallest, a taper may reach anywhere along it.
const MAX_SCALE: f64 = 1e3;

/// Samples per side of the grid the exact route checks an image on.
const EXACT_SAMPLES: u32 = 6;

/// A plane square to a taper's axis, at its start or its end ([`TaperMap::cut_planes`]):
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

/// Which part of the taper a map is ([`TaperMap`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Piece {
    /// The whole taper: as at the start before it, tapering between start and end, scaled by
    /// the end's factor after it.
    Whole,
    /// Before the start: scaled by the law's factor at the start.
    Before,
    /// The taper `s = 1 + (K - 1) f(z / L)` unclamped, wherever the law is defined (it is the
    /// taper between start and end).
    Within,
    /// After the end: scaled by the law's factor at the end.
    After,
}

/// The taper of space along an axis (module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct TaperMap {
    origin: [f64; 3],
    /// Columns of the frame: `e1`, `e2`, `a` (the axis).
    basis: [[f64; 3]; 3],
    length: f64,
    /// The end's scale `K`.
    scale: f64,
    /// Whether `e2` is scaled too (`t = s`), or only `e1` (`t = 1`).
    both: bool,
    /// The law `f`, over `u = z / L`.
    profile: Arc<Law>,
    /// `s` before the start and past the end.
    start_scale: f64,
    end_scale: f64,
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

impl TaperMap {
    /// The even taper along the axis through `origin` along `axis`, starting at `origin`,
    /// scaling each slice both ways across the axis from 1 there to `scale` at `length` along
    /// it.
    ///
    /// # Errors
    ///
    /// As [`TaperMap::with_law`].
    pub fn new(origin: [f64; 3], axis: [f64; 3], length: f64, scale: f64) -> Result<Self> {
        Self::with_law(origin, axis, None, length, scale, Law::even())
    }

    /// The taper along the axis through `origin` along `axis`, starting at `origin`, whose
    /// scale at `z` along it is `1 + (scale - 1) f(z / length)` with `f` the law `profile`,
    /// held at its ends' values before the start and past the end. With a `direction` (square
    /// to the axis) only that way across the axis is scaled; without, both ways are.
    ///
    /// # Errors
    ///
    /// [`SolidError::InvalidInput`] for a non-finite or out-of-range input, a zero axis, a
    /// direction that is zero or not square to the axis, a length not above zero, a scale not
    /// above zero or past [`MAX_SCALE`], and for a law that is not defined or not smooth
    /// somewhere from `u = 0` to `u = 1`, nested too deeply, or whose scale reaches zero or
    /// past [`MAX_SCALE`] somewhere along the taper.
    pub fn with_law(
        origin: [f64; 3],
        axis: [f64; 3],
        direction: Option<[f64; 3]>,
        length: f64,
        scale: f64,
        profile: Law,
    ) -> Result<Self> {
        if !finite3(origin) || !finite3(axis) || !direction.is_none_or(finite3) {
            return Err(SolidError::invalid_input(
                OP,
                "the taper axis or direction is not finite",
            ));
        }
        if !(length.is_finite() && length > 0.0 && length < MAX_EXTENT) {
            return Err(SolidError::invalid_input(
                OP,
                "the taper's length must be above zero",
            ));
        }
        if !(scale.is_finite() && scale > 1.0 / MAX_SCALE && scale < MAX_SCALE) {
            return Err(SolidError::invalid_input(
                OP,
                "the taper's scale must be above zero and not too large",
            ));
        }
        let a =
            unit(axis).ok_or_else(|| SolidError::invalid_input(OP, "the taper axis is zero"))?;
        let e1 = if let Some(d) = direction {
            let d = unit(d)
                .ok_or_else(|| SolidError::invalid_input(OP, "the taper's direction is zero"))?;
            if dot(d, a).abs() > PARALLEL_TO_ROUNDING {
                return Err(SolidError::invalid_input(
                    OP,
                    "the taper's direction must be square to its axis",
                ));
            }
            unit(combine(&[(1.0, d), (-dot(d, a), a)]))
                .ok_or_else(|| SolidError::invalid_input(OP, "the taper's direction is zero"))?
        } else {
            // Square to `a`, from the world axis least along it.
            let least = if a[0].abs() <= a[1].abs() && a[0].abs() <= a[2].abs() {
                [1.0, 0.0, 0.0]
            } else if a[1].abs() <= a[2].abs() {
                [0.0, 1.0, 0.0]
            } else {
                [0.0, 0.0, 1.0]
            };
            unit(cross(least, a))
                .ok_or_else(|| SolidError::invalid_input(OP, "the taper axis is zero"))?
        };
        let e2 = cross(a, e1);
        let basis = [
            [e1[0], e2[0], a[0]],
            [e1[1], e2[1], a[1]],
            [e1[2], e2[2], a[2]],
        ];
        if !profile.is_shallow() {
            return Err(SolidError::invalid_input(
                OP,
                "the taper's formula is nested too deeply",
            ));
        }
        if profile.first_rough(0.0, 1.0).is_some() {
            return Err(SolidError::invalid_input(
                OP,
                "the taper's formula is not defined, or not smooth, somewhere from u = 0 to 1",
            ));
        }
        // The scale over each of 64 stretches of `u`, enclosed: above zero and below the cap.
        let grow = Ivl::from(scale - 1.0);
        let in_range = (0..64_u32).all(|i| {
            let u = Ivl::new(f64::from(i) / 64.0, f64::from(i + 1) / 64.0);
            profile.jet(u).is_some_and(|j| {
                let s = Ivl::from(1.0) + grow * j.v;
                s.lo > 1.0 / MAX_SCALE && s.hi < MAX_SCALE
            })
        });
        if !in_range {
            return Err(SolidError::invalid_input(
                OP,
                "the taper shrinks a slice to nothing, or grows it too far, somewhere along it",
            ));
        }
        let (Some(f0), Some(f1)) = (profile.value(0.0), profile.value(1.0)) else {
            return Err(SolidError::invalid_input(
                OP,
                "the taper's formula is not defined at its ends",
            ));
        };
        Ok(Self {
            origin,
            basis,
            length,
            scale,
            both: direction.is_none(),
            profile: Arc::new(profile),
            start_scale: 1.0 + (scale - 1.0) * f0,
            end_scale: 1.0 + (scale - 1.0) * f1,
            piece: Piece::Whole,
        })
    }

    /// The planes square to the axis where the taper's rate jumps (its start and its end) that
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

    /// This taper's map for one piece.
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

    /// The taper's length along the axis.
    #[must_use]
    pub fn length(&self) -> f64 {
        self.length
    }

    /// The end's scale.
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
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

    /// The scale at axial coordinate `z` (not a number where the law is not defined).
    fn scale_at(&self, z: f64) -> f64 {
        let within = |z: f64| {
            self.profile
                .value(z / self.length)
                .map_or(f64::NAN, |f| 1.0 + (self.scale - 1.0) * f)
        };
        match self.piece {
            Piece::Before => self.start_scale,
            Piece::Within => within(z),
            Piece::After => self.end_scale,
            Piece::Whole => {
                if z <= 0.0 {
                    self.start_scale
                } else if z >= self.length {
                    self.end_scale
                } else {
                    within(z)
                }
            }
        }
    }

    /// The scale `s = 1 + (K - 1) f(z / L)` and its first three derivatives along the axis
    /// over `z`, enclosed (the law unclamped); `None` where the law is not defined.
    fn scale_jet(&self, z: Ivl) -> Option<[Ivl; 4]> {
        let l = Ivl::from(self.length);
        let j = self.profile.jet(z / l)?;
        let g = Ivl::from(self.scale - 1.0);
        Some([
            Ivl::from(1.0) + g * j.v,
            g * j.d1 / l,
            g * j.d2 / (l * l),
            g * j.d3 / (l * l * l),
        ])
    }

    /// The single piece this map is over axial coordinates `z`: its own, or for the whole taper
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

    /// The scale and its rate (`ds/dz`) over axial coordinates `z`, enclosed: for a box that
    /// crosses a plane the rate jumps at, the hull of the rates on both sides, which still
    /// encloses every difference quotient (the map is continuous and smooth piece by piece).
    /// `None` where the law is not defined.
    fn scale_rate(&self, z: Ivl) -> Option<(Ivl, Ivl)> {
        let zero = Ivl::from(0.0);
        match self.piece_over(z) {
            Some(Piece::Before) => Some((Ivl::from(self.start_scale), zero)),
            Some(Piece::After) => Some((Ivl::from(self.end_scale), zero)),
            Some(Piece::Within) => self.scale_jet(z).map(|[s, s1, ..]| (s, s1)),
            Some(Piece::Whole) | None => {
                let clamped = Ivl::new(z.lo.clamp(0.0, self.length), z.hi.clamp(0.0, self.length));
                let [s, s1, ..] = self.scale_jet(clamped)?;
                Some((s, s1.hull(zero)))
            }
        }
    }

    /// `(s, [s′, s″, s‴])` over the local box `x` of a single piece (`None` where it crosses a
    /// plane the rate jumps at, or the law is not defined).
    fn smooth_parts(&self, x: &[Ivl; 3]) -> Option<(Ivl, [Ivl; 3])> {
        let zero = Ivl::from(0.0);
        match self.piece_over(x[2])? {
            Piece::Before => Some((Ivl::from(self.start_scale), [zero; 3])),
            Piece::After => Some((Ivl::from(self.end_scale), [zero; 3])),
            Piece::Within | Piece::Whole => {
                let [s, s1, s2, s3] = self.scale_jet(x[2])?;
                Some((s, [s1, s2, s3]))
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

    /// The tapered point of world point `p`.
    fn tapered(&self, p: [f64; 3]) -> [f64; 3] {
        let [x, y, z] = self.local(p);
        let s = self.scale_at(z);
        let t = if self.both { s } else { 1.0 };
        combine(&[
            (1.0, self.origin),
            (s * x, self.col(0)),
            (t * y, self.col(1)),
            (z, self.col(2)),
        ])
    }

    /// The world vector `v` (a normal) as the taper at scale `s` turns normals: the inverse
    /// transpose of the slice's scaling, up to a positive factor.
    fn normal_at_scale(&self, s: f64, v: [f64; 3]) -> [f64; 3] {
        let (e1, e2, a) = (self.col(0), self.col(1), self.col(2));
        let t = if self.both { s } else { 1.0 };
        combine(&[(dot(v, e1) / s, e1), (dot(v, e2) / t, e2), (dot(v, a), a)])
    }
}

impl SpaceMap for TaperMap {
    fn map_point(&self, _k: &Kernel, p: Point3) -> Result<Point3> {
        let out = self.tapered([p.x, p.y, p.z]);
        if !out.iter().all(|c| c.is_finite()) {
            return Err(SolidError::invalid_input(
                OP,
                "a point tapers to a non-finite one",
            ));
        }
        Ok(Point3::new(out[0], out[1], out[2]))
    }

    fn enclose_box(&self, _k: &Kernel, p_box: Box3) -> Result<Option<Box3>> {
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let Some((s, _)) = self.scale_rate(x[2]) else {
            return Ok(None);
        };
        let t = if self.both { s } else { Ivl::from(1.0) };
        let v = self.world([s * x[0], t * x[1], x[2]]);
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
        let Some((s, k)) = self.scale_rate(x[2]) else {
            return Ok(None);
        };
        let (z, one) = (Ivl::from(0.0), Ivl::from(1.0));
        let (t, kt) = if self.both { (s, k) } else { (one, z) };
        // Rows: the image's `e1`, `e2`, `a` components; columns: `x`, `y`, `z`.
        let local = [[s, z, k * x[0]], [z, t, kt * x[1]], [z, z, one]];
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
        let Some((_, [k1, k2, _])) = self.smooth_parts(&x) else {
            return Ok(None);
        };
        let z = Ivl::from(0.0);
        // Local second derivatives of the image's `e1` and `e2` components (the `a`
        // component's are zero): only their `xz`, `yz` and `zz` entries are not zero:
        // `x'_xz = s′`, `x'_zz = s″ x`, and for a taper both ways `y'_yz = s′`, `y'_zz = s″ y`.
        let local = [
            (k1, z, k2 * x[0]),
            if self.both {
                (z, k1, k2 * x[1])
            } else {
                (z, z, z)
            },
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
        let Some((_, [_, k2, k3])) = self.smooth_parts(&x) else {
            return Ok(None);
        };
        let z = Ivl::from(0.0);
        // Local third derivatives: only those with at least two `z`s are not zero, and a mixed
        // one is the same in any order: `x'_xzz = s″`, `x'_zzz = s‴ x`, and for a taper both
        // ways `y'_yzz = s″`, `y'_zzz = s‴ y`.
        let local = [
            (k2, z, k3 * x[0]),
            if self.both {
                (z, k2, k3 * x[1])
            } else {
                (z, z, z)
            },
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

    /// Before the start of a taper that starts at scale 1: the surface itself. Anywhere else:
    /// a plane square to the axis (a flat face across the part), which the taper maps onto
    /// itself, scaled about the axis. Anything else is refitted.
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

    /// Before the start of a taper that starts at scale 1: the edge itself.
    fn exact_curve(
        &self,
        _k: &Kernel,
        curve: &Curve,
        interval: Extent1d,
    ) -> Result<Option<(Curve, Extent1d)>> {
        Ok((self.piece == Piece::Before && self.start_scale == 1.0)
            .then(|| (curve.clone(), interval)))
    }

    /// Every direction square to the axis: a line along one lies in one slice, which the taper
    /// scales linearly. The Jacobian is the slice's scaling plus `s′` times the distance from
    /// the axis for each unit along it, so it stretches by at most `max(s, 1) + |s′| r`.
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
        let Some((s, rate)) = self.scale_rate(x[2]) else {
            return Ok(None);
        };
        let reach = (Ivl::from(x[0].mag()) * Ivl::from(x[0].mag())
            + Ivl::from(x[1].mag()) * Ivl::from(x[1].mag()))
        .sqrt();
        let lip = (Ivl::from(s.hi.max(1.0)) + Ivl::from(rate.mag()) * reach).hi * (1.0 + 1e-9);
        Ok(lip.is_finite().then_some((kept, lip)))
    }

    /// Before, within and after, for the whole taper.
    fn pieces(&self) -> Vec<Box<dyn SpaceMap + '_>> {
        if self.piece != Piece::Whole {
            return Vec::new();
        }
        [Piece::Before, Piece::Within, Piece::After]
            .into_iter()
            .map(|p| Box::new(self.as_piece(p)) as Box<dyn SpaceMap>)
            .collect()
    }

    /// Two scalings about the axis by factors `δ` apart differ by at most `r |δ|` at distance
    /// `r` from it; a piece's scale differs from the taper's only past the slab it holds, there
    /// by at most `|K - 1| max|f′| Δu` (the mean value theorem, `f′` over the stretch `Δu` of `u`
    /// past it), as for a twist ([`crate::deform::TwistMap`]).
    fn piece_gap(&self, piece: usize, p_box: Box3) -> Option<f64> {
        if self.piece != Piece::Whole {
            return None;
        }
        let x = self.local_box(p_box)?;
        let reach = (Ivl::from(x[0].mag()) * Ivl::from(x[0].mag())
            + Ivl::from(x[1].mag()) * Ivl::from(x[1].mag()))
        .sqrt();
        let (z, l) = (x[2], Ivl::from(self.length));
        let g = Ivl::from((self.scale - 1.0).abs());
        // `|K - 1| max|f′| (u1 - u0)` over `u` from `z0 / L` to `z1 / L` (zero when that is empty).
        let swing = |z0: f64, z1: f64| -> Option<Ivl> {
            if z0.is_nan() || z1.is_nan() || z1 <= z0 {
                return Some(Ivl::from(0.0));
            }
            let u = Ivl::new(z0, z1) / l;
            let slope = Ivl::from(self.profile.jet(u)?.d1.mag());
            Some(g * slope * ((Ivl::from(z1) - Ivl::from(z0)) / l))
        };
        let change = match piece {
            0 => swing(0.0, z.hi.min(self.length))?,
            1 => {
                let (a, b) = (swing(z.lo, 0.0)?, swing(self.length, z.hi)?);
                Ivl::new(a.lo.max(b.lo), a.hi.max(b.hi))
            }
            2 => swing(z.lo.max(0.0), self.length)?,
            _ => return None,
        };
        let gap = (change * reach).hi;
        gap.is_finite().then_some(gap)
    }
}

impl TaperMap {
    /// The exact image of `surface` over `domain` (see [`TaperMap::exact_surface`]).
    fn exact_image(
        &self,
        k: &Kernel,
        surface: &Surface,
        domain: &Extent2d,
    ) -> Result<Option<Surface>> {
        match self.piece {
            Piece::Whole => return Ok(None),
            Piece::Before if self.start_scale == 1.0 => return Ok(Some(surface.clone())),
            _ => {}
        }
        // A slice square to the axis: a plane whose normal is along it. The taper scales it
        // about the axis, within the plane, so its image is the plane itself.
        let SurfaceKind::Plane(plane) = surface.kind() else {
            return Ok(None);
        };
        let n = plane.position().z_axis();
        let n = [n.x, n.y, n.z];
        let along = dot(n, self.col(2)) / norm(n).max(f64::MIN_POSITIVE);
        if along.abs() < 1.0 - 1e-12 {
            return Ok(None);
        }
        self.checked_on_itself(k, surface, domain)
    }

    /// `surface` when, at a grid of the face's points, it holds the tapered point (on the
    /// plane, at whatever parameters) and faces where the taper turns the face's normal.
    fn checked_on_itself(
        &self,
        k: &Kernel,
        surface: &Surface,
        domain: &Extent2d,
    ) -> Result<Option<Surface>> {
        let SurfaceKind::Plane(plane) = surface.kind() else {
            return Ok(None);
        };
        let o = plane.position().origin();
        let o = [o.x, o.y, o.z];
        let n_s = f64::from(EXACT_SAMPLES);
        for i in 0..=EXACT_SAMPLES {
            for j in 0..=EXACT_SAMPLES {
                let uv = domain.evaluate(f64::from(i) / n_s, f64::from(j) / n_s);
                let p = surface.evaluate_point(k, uv)?;
                let nrm = surface.evaluate_normal(k, uv, Side::Left, Side::Left)?;
                let (p, nrm) = ([p.x, p.y, p.z], [nrm.x, nrm.y, nrm.z]);
                let want = self.tapered(p);
                let want_n = self.normal_at_scale(self.scale_at(self.local(p)[2]), nrm);
                let reach = 1.0 + norm(combine(&[(1.0, want), (-1.0, self.origin)]));
                let off = dot(combine(&[(1.0, want), (-1.0, o)]), nrm).abs() / norm(nrm);
                if !(off <= 1e-9 * reach && dot(nrm, want_n) >= 0.5 * norm(nrm) * norm(want_n)) {
                    return Ok(None);
                }
            }
        }
        Ok(Some(surface.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deform::law::Continuity;

    fn close(a: Point3, b: [f64; 3], tol: f64) -> bool {
        (a.x - b[0]).abs() < tol && (a.y - b[1]).abs() < tol && (a.z - b[2]).abs() < tol
    }

    /// Along +z from the origin, to half size over 10: before the start nothing moves, halfway
    /// a point is at three quarters of its distance from the axis, and past the end at half;
    /// the axis stays put. A wedge along +x leaves `y` alone.
    #[test]
    fn canonical_taper_points() {
        let k = Kernel::default();
        let m = TaperMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, 0.5).unwrap();
        let at =
            |m: &TaperMap, p: [f64; 3]| m.map_point(&k, Point3::new(p[0], p[1], p[2])).unwrap();
        assert!(close(at(&m, [2.0, 1.0, -3.0]), [2.0, 1.0, -3.0], 1e-12));
        assert!(close(at(&m, [2.0, -4.0, 5.0]), [1.5, -3.0, 5.0], 1e-12));
        assert!(close(at(&m, [2.0, -4.0, 14.0]), [1.0, -2.0, 14.0], 1e-12));
        assert!(close(at(&m, [0.0, 0.0, 7.0]), [0.0, 0.0, 7.0], 1e-12));
        let wedge = TaperMap::with_law(
            [0.0; 3],
            [0.0, 0.0, 1.0],
            Some([1.0, 0.0, 0.0]),
            10.0,
            0.5,
            Law::even(),
        )
        .unwrap();
        assert!(close(at(&wedge, [2.0, -4.0, 5.0]), [1.5, -4.0, 5.0], 1e-12));
        assert!(close(
            at(&wedge, [2.0, -4.0, 14.0]),
            [1.0, -4.0, 14.0],
            1e-12
        ));
    }

    fn slanted_with(direction: Option<[f64; 3]>, scale: f64, law: Law) -> TaperMap {
        TaperMap::with_law(
            [0.5, -1.0, 2.0],
            [0.3, 1.0, 0.2],
            direction,
            6.0,
            scale,
            law,
        )
        .unwrap()
    }

    /// A direction square to the slanted axis `[0.3, 1, 0.2]`.
    const SQUARE: [f64; 3] = [1.0, -0.3, 0.0];

    /// Box, Jacobian, Hessian and third-derivative enclosures over a box inside the taper
    /// contain the map, its differences, and the differences of its Hessian (enclosed at single
    /// points) at sample points of the box, in every entry: for even, eased and formula laws,
    /// both ways across the axis and in one direction.
    #[test]
    fn enclosures_contain_samples() {
        let wavy = Law::var()
            .times(Law::constant(5.0))
            .apply("sin")
            .unwrap()
            .times(Law::constant(0.3))
            .plus(Law::var());
        for direction in [None, Some(SQUARE)] {
            for (scale, law) in [
                (0.4, Law::even()),
                (2.5, Law::eased(Continuity::Curvature, Continuity::Tangent)),
                (0.6, wavy.clone()),
            ] {
                enclosures_contain_samples_of(&slanted_with(direction, scale, law));
            }
        }
    }

    fn enclosures_contain_samples_of(m: &TaperMap) {
        let k = Kernel::default();
        // a box well inside the taper (z from about 1.3 to 3.4 along the axis)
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
        let mid = |i: (f64, f64)| 0.5 * (i.0 + i.1);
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
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Across the start plane the map is only piecewise smooth: no second jet there, but the
    /// first-order enclosure still holds every difference quotient across the plane.
    #[test]
    fn across_a_plane_only_the_first_order_holds() {
        let k = Kernel::default();
        let m = TaperMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, 0.3).unwrap();
        let bx: Box3 = [(1.0, 2.0), (-1.0, 1.0), (-1.0, 1.0)];
        assert!(m.enclose_second_jet(&k, bx).unwrap().is_none());
        let (j, _) = m.enclose_jet(&k, bx).unwrap().unwrap();
        let f = |q: [f64; 3]| {
            let r = m.map_point(&k, Point3::new(q[0], q[1], q[2])).unwrap();
            [r.x, r.y, r.z]
        };
        let (p, q) = ([1.5, 0.5, -0.5], [1.5, 0.5, 0.5]);
        let (fp, fq) = (f(p), f(q));
        for row in 0..3 {
            let d = fq[row] - fp[row];
            assert!(j[row][2].0 - 1e-12 <= d && d <= j[row][2].1 + 1e-12);
        }
    }

    /// A box a hair past the start plane is within a hair of the piece within the taper, and a
    /// box well across it is far from every piece; one past the end is the piece after.
    #[test]
    fn piece_gaps() {
        let m = TaperMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, 0.5).unwrap();
        assert_eq!(m.pieces().len(), 3);
        let hair = [(0.0, 2.0), (0.0, 0.0), (-1e-12, 5.0)];
        let g = m.piece_gap(1, hair).unwrap();
        assert!(g > 0.0 && g < 1e-11);
        let across = [(0.0, 2.0), (0.0, 0.0), (-1.0, 5.0)];
        assert!((0..3).all(|i| m.piece_gap(i, across).unwrap() > 0.05));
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

    /// A slice square to the axis keeps its own plane; a plane along the axis is refitted.
    #[test]
    fn a_slice_square_to_the_axis_is_exact() {
        use crate::geom::axis2_placement::Axis2Placement;
        use crate::geom::vector2d::Point2;
        use crate::math::Vec3;
        use crate::surface::plane::Plane;
        let k = Kernel::default();
        let m = TaperMap::new([0.0; 3], [0.0, 0.0, 1.0], 10.0, 0.5).unwrap();
        let within = m.as_piece(Piece::Within);
        let plane = |o: [f64; 3], x: [f64; 3], y: [f64; 3]| {
            let place = Axis2Placement::new(
                Point3::new(o[0], o[1], o[2]),
                Vec3::new(x[0], x[1], x[2]),
                Vec3::new(y[0], y[1], y[2]),
            );
            Surface::from(Plane::create_canonical(&place).unwrap())
        };
        let dom = Extent2d::from_points(Point2::new(-3.0, -2.0), Point2::new(3.0, 2.0));
        let slice = plane([0.0, 0.0, 4.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(within.exact_surface(&k, &slice, &dom).unwrap().is_some());
        let side = plane([3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
        assert!(within.exact_surface(&k, &side, &dom).unwrap().is_none());
    }

    #[test]
    fn refuses_bad_input() {
        let z = [0.0, 0.0, 1.0];
        assert!(TaperMap::new([0.0; 3], [0.0; 3], 1.0, 0.5).is_err());
        assert!(TaperMap::new([0.0; 3], z, 0.0, 0.5).is_err());
        assert!(TaperMap::new([0.0; 3], z, 1.0, 0.0).is_err());
        assert!(TaperMap::new([0.0; 3], z, 1.0, -1.0).is_err());
        assert!(TaperMap::new([0.0; 3], z, 1.0, f64::NAN).is_err());
        assert!(TaperMap::new([f64::INFINITY, 0.0, 0.0], z, 1.0, 0.5).is_err());
        // a direction along the axis, or not square to it
        for d in [[0.0, 0.0, 1.0], [1.0, 0.0, 0.1], [0.0; 3]] {
            assert!(TaperMap::with_law([0.0; 3], z, Some(d), 1.0, 0.5, Law::even()).is_err());
        }
        // not smooth at u = 0, a pole inside
        for law in [
            Law::var().apply("sqrt").unwrap(),
            Law::constant(1.0).over(Law::var().minus(Law::constant(0.3))),
        ] {
            assert!(TaperMap::with_law([0.0; 3], z, None, 10.0, 0.5, law).is_err());
        }
        // a formula that shrinks a slice to nothing partway along (`1 - 2 sin(πu)` at 0.5)
        let dip = Law::var()
            .times(Law::constant(std::f64::consts::PI))
            .apply("sin")
            .unwrap()
            .times(Law::constant(2.0));
        assert!(TaperMap::with_law([0.0; 3], z, None, 10.0, 0.5, dip).is_err());
    }
}
