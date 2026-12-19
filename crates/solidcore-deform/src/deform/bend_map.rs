//! The bend of a body round an axis ([`BendMap`]): lengths on a neutral plane are kept, material
//! on the far side of it from the axis stretches and material on the near side shrinks.
//!
//! The frame: a point `o` on the neutral plane, the plane's unit normal `n` (pointing towards the
//! bend axis), the axis direction `a` (in the plane) and `t = n x a` (along the part). A point
//! `p` with local coordinates `s = t.(p - o)`, `d = n.(p - o)`, `w = a.(p - o)` goes to
//!
//! ```text
//! p' = o + (rho sin phi) t + (R - rho cos phi) n + w a,   phi = s / R,   rho = R - d
//! ```
//!
//! so the line through `o` along `a` stays put (with its neighbourhood unturned), the neutral
//! plane (`d = 0`) wraps onto the cylinder of radius `R` about the axis `o + R n + w a`, and
//! the plane at depth `d` onto the cylinder of radius `R - d`. The map is smooth, and
//! orientation-preserving where `rho > 0` (its Jacobian determinant is `rho / R`).

use crate::blend::fillet_section::interval::{sin_cos_certified, Ivl};
use crate::curve::curve::p2::Curve;
use crate::curve::ellipse::Ellipse;
use crate::deform::{
    Box3, Hessian3, JetEnclosure, SecondJetEnclosure, SpaceMap, Third3, ThirdJetEnclosure,
};
use crate::error::{Result, SolidError};
use crate::geom::axis2_placement::Axis2Placement;
use crate::geom::extent1d::Extent1d;
use crate::geom::extent2d::Extent2d;
use crate::kernel::Kernel;
use crate::math::{det, Point3, Vec3};
use crate::nurbs::b_spline_surface::p1::SurfParamType;
use crate::nurbs::curve_enclosure::NurbsCurve;
use crate::nurbs::knots::Side;
use crate::surface::surface::p2::Surface;

const OP: &str = "deform::bend";

/// Largest radius or coordinate the bend takes (mm).
const MAX_EXTENT: f64 = 1e7;

/// The bend of space round an axis (module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BendMap {
    origin: [f64; 3],
    /// Columns of the frame: `t` (along the part), `n` (towards the axis), `a` (the axis).
    basis: [[f64; 3]; 3],
    radius: f64,
}

fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite() && c.abs() < MAX_EXTENT)
}

fn unit(v: [f64; 3]) -> Option<[f64; 3]> {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (l.is_finite() && l > 1e-12).then(|| [v[0] / l, v[1] / l, v[2] / l])
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn pair(i: Ivl) -> (f64, f64) {
    (i.lo, i.hi)
}

/// The surface whose lengths a bend keeps, as [`BendMap::round_axis`] takes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Neutral {
    /// The plane through `origin` square to `normal` (either sense). It must be parallel to the
    /// bend axis.
    Plane {
        /// A point on the plane.
        origin: [f64; 3],
        /// The plane's normal.
        normal: [f64; 3],
    },
    /// The plane through the line through `origin` along `dir` that is parallel to the bend
    /// axis: a line drawn across the axis, seen end on in a sketch square to it. The line must
    /// not run along the axis.
    Line {
        /// A point on the line.
        origin: [f64; 3],
        /// The line's direction.
        dir: [f64; 3],
    },
}

/// How far from parallel (the sine of the angle) [`BendMap::round_axis`] lets a neutral plane
/// and the bend axis be: rounding only, so a plane parallel by construction passes and one tilted
/// by any angle a design could mean is refused.
pub const PARALLEL_TO_ROUNDING: f64 = 1e-12;

/// The nearest the bend axis may come to the neutral plane (mm) in [`BendMap::round_axis`].
const LEAST_RADIUS: f64 = 1e-9;

impl BendMap {
    /// The bend round the axis line through `axis_origin` along `axis_dir` that keeps lengths on
    /// `neutral`. The neutral radius is the axis's distance from the neutral plane, the bend goes
    /// towards the axis, and the line of the plane nearest the axis (the foot of the
    /// perpendicular from the axis) stays put.
    ///
    /// # Errors
    ///
    /// [`SolidError::InvalidInput`] for a non-finite input, an axis or line with no direction, a
    /// neutral plane not parallel to the axis ([`PARALLEL_TO_ROUNDING`]), a neutral line along
    /// the axis, or an axis in the neutral plane.
    pub fn round_axis(axis_origin: [f64; 3], axis_dir: [f64; 3], neutral: Neutral) -> Result<Self> {
        let (p, q) = match neutral {
            Neutral::Plane { origin, normal } => (origin, normal),
            Neutral::Line { origin, dir } => (origin, dir),
        };
        if !finite3(axis_origin) || !finite3(axis_dir) || !finite3(p) || !finite3(q) {
            return Err(SolidError::invalid_input(
                OP,
                "the bend's axis or neutral plane is not finite",
            ));
        }
        let a = unit(axis_dir)
            .ok_or_else(|| SolidError::invalid_input(OP, "the bend axis has no direction"))?;
        let n = match neutral {
            Neutral::Plane { normal, .. } => {
                let n = unit(normal).ok_or_else(|| {
                    SolidError::invalid_input(OP, "the neutral plane has no normal")
                })?;
                if dot(n, a).abs() > PARALLEL_TO_ROUNDING {
                    return Err(SolidError::invalid_input(
                        OP,
                        "the neutral plane is not parallel to the bend axis",
                    ));
                }
                n
            }
            Neutral::Line { dir, .. } => {
                let l = unit(dir).ok_or_else(|| {
                    SolidError::invalid_input(OP, "the neutral line has no length")
                })?;
                let across = cross(l, a);
                if dot(across, across) <= PARALLEL_TO_ROUNDING * PARALLEL_TO_ROUNDING {
                    return Err(SolidError::invalid_input(
                        OP,
                        "the neutral line runs along the bend axis: it gives no plane",
                    ));
                }
                unit(across).ok_or_else(|| {
                    SolidError::invalid_input(
                        OP,
                        "the neutral line runs along the bend axis: it gives no plane",
                    )
                })?
            }
        };
        let d = dot(
            n,
            [
                axis_origin[0] - p[0],
                axis_origin[1] - p[1],
                axis_origin[2] - p[2],
            ],
        );
        if d.is_nan() || d.abs() <= LEAST_RADIUS {
            return Err(SolidError::invalid_input(
                OP,
                "the bend axis lies in the neutral plane: the plane must be away from the axis",
            ));
        }
        let towards = if d > 0.0 { n } else { [-n[0], -n[1], -n[2]] };
        let foot = [
            axis_origin[0] - d * n[0],
            axis_origin[1] - d * n[1],
            axis_origin[2] - d * n[2],
        ];
        Self::new(foot, towards, a, d.abs())
    }

    /// A point of the line that stays put, on the neutral plane.
    #[must_use]
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// The neutral plane's unit normal, pointing towards the bend axis.
    #[must_use]
    pub fn normal(&self) -> [f64; 3] {
        self.col(1)
    }

    /// The bend axis's unit direction.
    #[must_use]
    pub fn axis(&self) -> [f64; 3] {
        self.col(2)
    }
}

impl BendMap {
    /// The bend whose neutral plane goes through `origin` with unit normal along `normal` (the
    /// side the axis is on), whose axis runs along `axis` (projected into the plane), at neutral
    /// radius `radius`. The line through `origin` along the axis stays put.
    ///
    /// # Errors
    ///
    /// [`SolidError::InvalidInput`] for a non-finite or out-of-range input, a zero normal, an
    /// axis along the normal, or a radius not above zero.
    pub fn new(origin: [f64; 3], normal: [f64; 3], axis: [f64; 3], radius: f64) -> Result<Self> {
        if !finite3(origin) || !finite3(normal) || !finite3(axis) {
            return Err(SolidError::invalid_input(
                OP,
                "the bend's plane or axis is not finite",
            ));
        }
        if !(radius.is_finite() && radius > 0.0 && radius < MAX_EXTENT) {
            return Err(SolidError::invalid_input(
                OP,
                "the bend radius must be above zero",
            ));
        }
        let n = unit(normal)
            .ok_or_else(|| SolidError::invalid_input(OP, "the neutral plane has no normal"))?;
        let along = dot(axis, n);
        let a = unit([
            axis[0] - along * n[0],
            axis[1] - along * n[1],
            axis[2] - along * n[2],
        ])
        .ok_or_else(|| {
            SolidError::invalid_input(
                OP,
                "the bend axis is square to the neutral plane: it must lie along the plane",
            )
        })?;
        let t = cross(n, a);
        let basis = [[t[0], n[0], a[0]], [t[1], n[1], a[1]], [t[2], n[2], a[2]]];
        Ok(Self {
            origin,
            basis,
            radius,
        })
    }

    /// The neutral radius.
    #[must_use]
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Column `c` of the frame (0 `t`, 1 `n`, 2 `a`).
    fn col(&self, c: usize) -> [f64; 3] {
        self.basis.map(|row| row.get(c).copied().unwrap_or(0.0))
    }

    /// The local coordinates `(s, d, w)` of `p`.
    #[must_use]
    pub fn local(&self, p: [f64; 3]) -> [f64; 3] {
        let q = [
            p[0] - self.origin[0],
            p[1] - self.origin[1],
            p[2] - self.origin[2],
        ];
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

    /// `(sin phi, cos phi, rho)` over local coordinates `x`.
    fn parts(&self, x: &[Ivl; 3]) -> (Ivl, Ivl, Ivl) {
        let r = Ivl::from(self.radius);
        let (s, c) = sin_cos_certified(x[0] / r);
        (s, c, r - x[1])
    }

    /// World vector of local components `v` (enclosed).
    fn world(&self, v: [Ivl; 3]) -> [Ivl; 3] {
        self.basis
            .map(|[b0, b1, b2]| v[0] * Ivl::from(b0) + v[1] * Ivl::from(b1) + v[2] * Ivl::from(b2))
    }

    /// The local Jacobian (rows: the image's `t`, `n`, `a` components; columns: `s`, `d`, `w`).
    fn local_jacobian(&self, s: Ivl, c: Ivl, rho: Ivl) -> [[Ivl; 3]; 3] {
        let r = Ivl::from(self.radius);
        let (z, one) = (Ivl::from(0.0), Ivl::from(1.0));
        [[rho * c / r, z - s, z], [rho * s / r, c, z], [z, z, one]]
    }

    /// `B M Bᵀ`: a local matrix in world coordinates.
    fn in_world(&self, m: &[[Ivl; 3]; 3]) -> [[Ivl; 3]; 3] {
        let b = |i: usize, p: usize| {
            Ivl::from(
                self.basis
                    .get(i)
                    .and_then(|row| row.get(p))
                    .copied()
                    .unwrap_or(0.0),
            )
        };
        [0, 1, 2].map(|i| {
            [0, 1, 2].map(|j| {
                let mut acc = Ivl::from(0.0);
                for (p, row) in m.iter().enumerate() {
                    for (q, &v) in row.iter().enumerate() {
                        acc = acc + b(i, p) * v * b(j, q);
                    }
                }
                acc
            })
        })
    }
}

impl SpaceMap for BendMap {
    fn map_point(&self, _k: &Kernel, p: Point3) -> Result<Point3> {
        let [s, d, w] = self.local([p.x, p.y, p.z]);
        let rho = self.radius - d;
        if rho.is_nan() || rho <= 0.0 {
            return Err(SolidError::invalid_input(
                OP,
                "the bend is tighter than the part: some of it lies on or past the bend axis; \
                 use a larger radius, or a neutral plane nearer that side of the part",
            ));
        }
        let phi = s / self.radius;
        let local = [rho * det::sin(phi), self.radius - rho * det::cos(phi), w];
        let mut out = [0.0; 3];
        for ((o, origin), [b0, b1, b2]) in out.iter_mut().zip(self.origin).zip(self.basis) {
            *o = origin + local[0] * b0 + local[1] * b1 + local[2] * b2;
        }
        if !out.iter().all(|c| c.is_finite()) {
            return Err(SolidError::invalid_input(
                OP,
                "a point bends to a non-finite one",
            ));
        }
        Ok(Point3::new(out[0], out[1], out[2]))
    }

    fn enclose_box(&self, _k: &Kernel, p_box: Box3) -> Result<Option<Box3>> {
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let (s, c, rho) = self.parts(&x);
        let v = self.world([rho * s, Ivl::from(self.radius) - rho * c, x[2]]);
        let [o0, o1, o2] = self.origin;
        let [v0, v1, v2] = v;
        let out = [
            pair(Ivl::from(o0) + v0),
            pair(Ivl::from(o1) + v1),
            pair(Ivl::from(o2) + v2),
        ];
        Ok(out
            .iter()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
            .then_some(out))
    }

    fn enclose_jet(&self, _k: &Kernel, p_box: Box3) -> Result<Option<JetEnclosure>> {
        let Some(x) = self.local_box(p_box) else {
            return Ok(None);
        };
        let (s, c, rho) = self.parts(&x);
        let j = self
            .in_world(&self.local_jacobian(s, c, rho))
            .map(|row| row.map(pair));
        if !j
            .iter()
            .flatten()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
        {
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
        let (s, c, rho) = self.parts(&x);
        let r = Ivl::from(self.radius);
        let r2 = r * r;
        let z = Ivl::from(0.0);
        // Local Hessians of the image's `t` and `n` components over (s, d, w); `a`'s is zero.
        // Only their `ss` and `sd` (= `ds`) entries are not zero:
        // `t_ss = -ρs/R²`, `t_sd = -c/R`, `n_ss = ρc/R²`, `n_sd = -s/R`.
        let local = [(z - rho * s / r2, z - c / r), (rho * c / r2, z - s / r)];
        let b = |i: usize, p: usize| {
            Ivl::from(
                self.basis
                    .get(i)
                    .and_then(|row| row.get(p))
                    .copied()
                    .unwrap_or(0.0),
            )
        };
        // World Hessian `H_ijk = Σ_p b_ip (ss_p b_j0 b_k0 + sd_p (b_j0 b_k1 + b_j1 b_k0))`.
        let mut h: Hessian3 = [[[(0.0, 0.0); 3]; 3]; 3];
        for (i, hi) in h.iter_mut().enumerate() {
            for (jj, hij) in hi.iter_mut().enumerate() {
                for (kk, hijk) in hij.iter_mut().enumerate() {
                    let along = b(jj, 0) * b(kk, 0);
                    let across = b(jj, 0) * b(kk, 1) + b(jj, 1) * b(kk, 0);
                    let mut acc = Ivl::from(0.0);
                    for (p, &(ss, sd)) in local.iter().enumerate() {
                        acc = acc + b(i, p) * (ss * along + sd * across);
                    }
                    *hijk = pair(acc);
                }
            }
        }
        if !h
            .iter()
            .flatten()
            .flatten()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
        {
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
        let (s, c, rho) = self.parts(&x);
        let r = Ivl::from(self.radius);
        let (r2, r3) = (r * r, r * r * r);
        let z = Ivl::from(0.0);
        // Local third derivatives over (s, d, w), from the Hessians above (`ρ = R - d`, so
        // `∂ρ/∂d = -1`): `t_sss = -ρc/R³`, `t_ssd = s/R²`, `n_sss = -ρs/R³`, `n_ssd = -c/R²`,
        // the rest (and all of `a`'s) zero; a mixed one is the same in any order.
        let local = [(z - rho * c / r3, s / r2), (z - rho * s / r3, z - c / r2)];
        let b = |i: usize, p: usize| {
            Ivl::from(
                self.basis
                    .get(i)
                    .and_then(|row| row.get(p))
                    .copied()
                    .unwrap_or(0.0),
            )
        };
        // World `T_ijkl = Σ_p b_ip (sss_p b_j0 b_k0 b_l0
        //   + ssd_p (b_j0 b_k0 b_l1 + b_j0 b_k1 b_l0 + b_j1 b_k0 b_l0))`.
        let mut t: Third3 = [[[[(0.0, 0.0); 3]; 3]; 3]; 3];
        for (i, ti) in t.iter_mut().enumerate() {
            for (jj, tij) in ti.iter_mut().enumerate() {
                for (kk, tijk) in tij.iter_mut().enumerate() {
                    for (ll, out) in tijk.iter_mut().enumerate() {
                        let along = b(jj, 0) * b(kk, 0) * b(ll, 0);
                        let across = b(jj, 0) * b(kk, 0) * b(ll, 1)
                            + b(jj, 0) * b(kk, 1) * b(ll, 0)
                            + b(jj, 1) * b(kk, 0) * b(ll, 0);
                        let mut acc = Ivl::from(0.0);
                        for (p, &(sss, ssd)) in local.iter().enumerate() {
                            acc = acc + b(i, p) * (sss * along + ssd * across);
                        }
                        *out = pair(acc);
                    }
                }
            }
        }
        if !t
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .all(|(lo, hi)| lo.is_finite() && hi.is_finite())
        {
            return Ok(None);
        }
        Ok(Some((j, h, t)))
    }

    /// A face the same all along the bend, or square to it ([`BendMap::exact_image`]): its
    /// exact image, a surface of revolution about the axis or the face turned. Anything this
    /// route cannot do (but a stop the caller asked for) leaves the face to the refit.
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

    /// An edge straight along the bend, or lying in one slice square to it
    /// ([`BendMap::exact_edge`]): a circular arc about the axis, or the edge turned.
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

    /// The neutral plane's normal `n` and the axis `a`: for fixed `s` and `w` the image is
    /// affine in the depth `d`, and `w` only moves it along `a`. Its Jacobian, in the orthonormal frames `(t, n, a)` and `(turned t, turned n, a)`,
    /// scales by `rho / R`, `1` and `1`, so `L = max(1, |rho| / R)` over the box's depths.
    fn straight_directions(&self, k: &Kernel, p_box: Box3) -> Result<Option<(Vec<[f64; 3]>, f64)>> {
        k.check_cancelled(OP)?;
        let n = self.col(1);
        let (mut d_lo, mut d_hi) = (0.0_f64, 0.0_f64);
        for (((lo, hi), ni), oi) in p_box.into_iter().zip(n).zip(self.origin) {
            let (a, b) = (ni * (lo - oi), ni * (hi - oi));
            d_lo += a.min(b);
            d_hi += a.max(b);
        }
        let r = self.radius;
        let rho = (r - d_lo).abs().max((r - d_hi).abs());
        let lip = (rho / r).max(1.0) * (1.0 + 1e-9);
        let dirs = vec![n, self.col(2)];
        Ok((lip.is_finite() && d_lo.is_finite() && d_hi.is_finite()).then_some((dirs, lip)))
    }
}

/// Samples per side of the grid the exact route checks an image on.
const EXACT_SAMPLES: u32 = 6;

/// How a face's points name their place on its image ([`BendMap::exact_image`]).
enum ImageParams {
    /// The image is the face's surface moved rigidly: the same parameters.
    Same,
    /// A surface of revolution: the angle `s / R` (degrees) and the section's parameter,
    /// which is the face's `u` (or `v`), or the distance along a line from a point.
    Revolved(Section),
}

/// Where a face's point lies along its section ([`ImageParams::Revolved`]).
enum Section {
    U,
    V,
    Along { from: [f64; 3], dir: [f64; 3] },
}

impl BendMap {
    /// The exact image of `surface` over `domain`, by the two things a bend does exactly. It
    /// turns every slice square to `t` rigidly about the axis, by `s / R`, so:
    ///
    /// 1. a face that is the same all along `t` (an extrusion along it: a flat face parallel to
    ///    `t`, a hole or a sketched profile along it) sweeps its cross-section round the axis:
    ///    its image is the surface of revolution of that section, taken in the slice `s = 0`
    ///    (which the bend leaves where it is);
    /// 2. a flat face square to `t` lies in one slice and turns with it.
    ///
    /// Nothing else has an exact image of a standard kind. The image is taken only when, at a
    /// grid of the face's points, it holds the bent point and its normal points where the
    /// bend takes the face's.
    fn exact_image(
        &self,
        k: &Kernel,
        surface: &Surface,
        domain: &Extent2d,
    ) -> Result<Option<Surface>> {
        use crate::surface::surface::p2::SurfaceKind;

        let t = self.col(0);
        let r = self.radius;
        if let SurfaceKind::Plane(plane) = surface.kind() {
            let z = plane.position().z_axis();
            let normal = [z.x, z.y, z.z];
            let along = dot(normal, t) / norm(normal).max(f64::MIN_POSITIVE);
            if along.abs() >= 1.0 - 1e-12 {
                // 2. A slice square to t: turned by s / R about the axis, rigidly.
                let o = plane.position().origin();
                let s = self.local([o.x, o.y, o.z])[0];
                let mut image = surface.clone();
                image.transform(k, &self.slice_turn(s)?, None)?;
                return self.checked(k, surface, domain, image, &ImageParams::Same);
            }
            if along.abs() > 1e-12 {
                return Ok(None);
            }
            // 1. A plane along t: its section is a line in the slice s = 0.
            let dir =
                unit(cross(normal, t)).ok_or_else(|| SolidError::invalid_input(OP, "plane"))?;
            let o = plane.position().origin();
            let s0 = self.local([o.x, o.y, o.z])[0];
            let from = combine(&[(1.0, [o.x, o.y, o.z]), (-s0, t)]);
            let (mut g_lo, mut g_hi, mut s_lo, mut s_hi) = (
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            );
            for (fu, fv) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let p = surface.evaluate_point(k, domain.evaluate(fu, fv))?;
                let p = [p.x, p.y, p.z];
                let g = dot(combine(&[(1.0, p), (-1.0, from)]), dir);
                let s = self.local(p)[0];
                (g_lo, g_hi, s_lo, s_hi) = (g_lo.min(g), g_hi.max(g), s_lo.min(s), s_hi.max(s));
            }
            let pad = 1e-3 * (g_hi - g_lo) + 1e-9;
            let (g_lo, g_hi) = (g_lo - pad, g_hi + pad);
            let ends = [
                combine(&[(1.0, from), (g_lo, dir)]),
                combine(&[(1.0, from), (g_hi, dir)]),
            ];
            if ends.iter().any(|e| self.local(*e)[1] >= r) {
                return Ok(None);
            }
            let line = section_line(ends, (g_lo, g_hi))?;
            let Some(image) = self.revolved(k, line, (s_lo, s_hi))? else {
                return Ok(None);
            };
            let params = ImageParams::Revolved(Section::Along { from, dir });
            return self.checked(k, surface, domain, image, &params);
        }

        // 1. A surface running straight along t, the same all along it: its first line of
        // control points, slid along t into the slice s = 0, is its section.
        for form in crate::deform::straight::straight_forms(k, surface)? {
            let floor = 1e-9 * (1.0 + form.size());
            let (off, along) = form.against(t);
            if !(off <= floor && along > floor && form.spread() <= floor) {
                continue;
            }
            let (mut s_lo, mut s_hi, mut d_hi) =
                (f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut section = Vec::new();
            for (i, c) in form.rows[0].iter().enumerate() {
                let w = c.w;
                let p = [c.x / w, c.y / w, c.z / w];
                let [s, d, _] = self.local(p);
                let s1 = s + form.deltas.get(i).map_or(0.0, |dl| dot(*dl, t));
                (s_lo, s_hi, d_hi) = (s_lo.min(s).min(s1), s_hi.max(s).max(s1), d_hi.max(d));
                let q = combine(&[(1.0, p), (-s, t)]);
                section.push(crate::nurbs::math::CPoint {
                    x: q[0] * w,
                    y: q[1] * w,
                    z: q[2] * w,
                    w,
                });
            }
            if d_hi.is_nan() || d_hi >= r {
                return Ok(None);
            }
            let nurb = crate::nurbs::crv_basic::Curve::new(section, form.deg, form.knots.clone())?;
            let curve = Curve::new(crate::curve::curve::p2::CurveKind::BSpline(
                crate::nurbs::b_spline_curve::BSplineCurve::from_nurb(nurb, 3, false),
            ));
            let Some(image) = self.revolved(k, curve, (s_lo, s_hi))? else {
                return Ok(None);
            };
            let by = if form.along_v { Section::U } else { Section::V };
            return self.checked(k, surface, domain, image, &ImageParams::Revolved(by));
        }
        Ok(None)
    }

    /// The exact image of an edge, by the same two things as [`BendMap::exact_image`]:
    ///
    /// 1. an edge running straight along `t` (its control points on one line along `t`, in
    ///    strictly rising or falling order of `s`, so it runs along that line one way) goes
    ///    round the axis on the circle of radius `R - d`: an arc, from the bent start to the
    ///    bent end, over the circle's own interval;
    /// 2. an edge lying in one slice square to `t` (its control points all at one `s`) turns
    ///    with it, keeping its parameters.
    ///
    /// The image is taken only when it holds the bent points at a row of the edge's points.
    fn exact_edge(
        &self,
        k: &Kernel,
        curve: &Curve,
        interval: Extent1d,
    ) -> Result<Option<(Curve, Extent1d)>> {
        let Some(base) = curve.b_spline_base() else {
            return Ok(None);
        };
        let nc = NurbsCurve::of(base)?;
        let r = self.radius;
        let mut locals = Vec::new();
        let mut reach = r;
        for c in nc.pw.chunks_exact(4) {
            let &[x, y, z, w] = c else {
                return Ok(None);
            };
            if !(w.is_finite() && w > 0.0) {
                return Ok(None);
            }
            let l = self.local([x / w, y / w, z / w]);
            reach = l.iter().fold(reach, |m, v| m.max(v.abs()));
            locals.push(l);
        }
        let Some(&[s0, d0, w0]) = locals.first() else {
            return Ok(None);
        };
        let floor = 1e-9 * (1.0 + reach);
        let eps = 1e-9 * (1.0 + 2.0 * reach);
        let (t0, t1) = (interval.min(), interval.max());
        if !(t0.is_finite() && t1.is_finite() && t1 > t0) {
            return Ok(None);
        }
        let bent_at = |t: f64| -> Result<[f64; 3]> {
            let p = curve.evaluate_point(k, t)?;
            Ok(self.bend_local(self.local([p.x, p.y, p.z])))
        };
        let near = |q: Point3, want: [f64; 3]| {
            norm(combine(&[(1.0, [q.x, q.y, q.z]), (-1.0, want)])) <= eps
        };

        // 2. In one slice: turned rigidly, same parameters.
        if locals.iter().all(|l| (l[0] - s0).abs() <= floor) {
            let mut image = curve.clone();
            image.transform(k, &self.slice_turn(s0)?, None)?;
            for j in 0..=EXACT_SAMPLES {
                let t = t0 + (t1 - t0) * f64::from(j) / f64::from(EXACT_SAMPLES);
                if !near(image.evaluate_point(k, t)?, bent_at(t)?) {
                    return Ok(None);
                }
            }
            return Ok(Some((image, interval)));
        }

        // 1. Straight along t, one way: an arc about the axis.
        let on_line = locals
            .iter()
            .all(|l| (l[1] - d0).abs() <= floor && (l[2] - w0).abs() <= floor);
        let steps: Vec<f64> = locals
            .iter()
            .zip(locals.iter().skip(1))
            .map(|(a, b)| b[0] - a[0])
            .collect();
        let rising = steps.iter().all(|&ds| ds > floor);
        let falling = steps.iter().all(|&ds| -ds > floor);
        if !(on_line && (rising || falling)) {
            return Ok(None);
        }
        let ends = [curve.evaluate_point(k, t0)?, curve.evaluate_point(k, t1)?];
        let [[sa, d, w], [sb, ..]] = ends.map(|p| self.local([p.x, p.y, p.z]));
        let rho = r - d;
        let sweep = (sb - sa).abs() / r;
        if !(rho.is_finite() && rho > floor && sweep > 0.0 && sweep < 0.999 * std::f64::consts::TAU)
        {
            return Ok(None);
        }
        let way = if sb > sa { 1.0 } else { -1.0 };
        let phi0 = sa / r;
        let x_axis = self.turn_vector(phi0, self.col(1)).map(|c| -c);
        let y_axis = self.turn_vector(phi0, self.col(0)).map(|c| way * c);
        let centre = combine(&[(1.0, self.origin), (r, self.col(1)), (w, self.col(2))]);
        let mut place = Axis2Placement::default();
        place.set_canonical(
            Point3::new(centre[0], centre[1], centre[2]),
            Vec3::new(x_axis[0], x_axis[1], x_axis[2]),
            Vec3::new(y_axis[0], y_axis[1], y_axis[2]),
        )?;
        let arc = Ellipse::create_canonical_circle(
            k,
            &place,
            rho,
            Some(&Extent1d::from_min_max(0.0, sweep.to_degrees())),
            None,
        )?;
        let image = Curve::from(arc);
        let span = image.natural_interval();
        let (u0, u1) = (span.min(), span.max());
        if !(u0.is_finite() && u1.is_finite() && u1 > u0) {
            return Ok(None);
        }
        if !(near(image.evaluate_point(k, u0)?, bent_at(t0)?)
            && near(image.evaluate_point(k, u1)?, bent_at(t1)?))
        {
            return Ok(None);
        }
        // Every point of the arc on the circle, and every bent point of the edge on it.
        let a = self.col(2);
        let on_circle = |q: [f64; 3]| {
            let rel = combine(&[(1.0, q), (-1.0, centre)]);
            let up = dot(rel, a);
            let radial = combine(&[(1.0, rel), (-up, a)]);
            up.abs() <= eps && (norm(radial) - rho).abs() <= eps
        };
        for j in 0..=EXACT_SAMPLES {
            let f = f64::from(j) / f64::from(EXACT_SAMPLES);
            let q = image.evaluate_point(k, u0 + (u1 - u0) * f)?;
            if !(on_circle([q.x, q.y, q.z]) && on_circle(bent_at(t0 + (t1 - t0) * f)?)) {
                return Ok(None);
            }
        }
        Ok(Some((image, span)))
    }

    /// The rigid turn of the slice at `s` about the axis by `s / R`, as a placement (the
    /// world axes' images and the origin's).
    fn slice_turn(&self, s: f64) -> Result<Axis2Placement> {
        let phi = s / self.radius;
        let t = self.col(0);
        let at = combine(&[(1.0, self.origin), (s, t)]);
        let bent = self.bend_local([s, 0.0, 0.0]);
        let ex = self.turn_vector(phi, [1.0, 0.0, 0.0]);
        let ey = self.turn_vector(phi, [0.0, 1.0, 0.0]);
        let ez = self.turn_vector(phi, [0.0, 0.0, 1.0]);
        // M(x) = Q x + b with M(at) = bent.
        let q_at = combine(&[(at[0], ex), (at[1], ey), (at[2], ez)]);
        let b = combine(&[(1.0, bent), (-1.0, q_at)]);
        let mut place = Axis2Placement::default();
        place.set_canonical(
            Point3::new(b[0], b[1], b[2]),
            Vec3::new(ex[0], ex[1], ex[2]),
            Vec3::new(ey[0], ey[1], ey[2]),
        )?;
        Ok(place)
    }

    /// The world vector `v` turned about the axis by `phi` (from `n` towards `-t`, as a slice
    /// turns: `t` goes to `sin phi n + cos phi t`).
    fn turn_vector(&self, phi: f64, v: [f64; 3]) -> [f64; 3] {
        let (t, n, a) = (self.col(0), self.col(1), self.col(2));
        let [vs, vd, vw] = self.local_vector(v);
        let (sn, cs) = (det::sin(phi), det::cos(phi));
        combine(&[(vs * cs - vd * sn, t), (vs * sn + vd * cs, n), (vw, a)])
    }

    /// The bent point of local coordinates `l`.
    fn bend_local(&self, [s, d, w]: [f64; 3]) -> [f64; 3] {
        let (t, n, a) = (self.col(0), self.col(1), self.col(2));
        let rho = self.radius - d;
        let phi = s / self.radius;
        combine(&[
            (1.0, self.origin),
            (rho * det::sin(phi), t),
            (self.radius - rho * det::cos(phi), n),
            (w, a),
        ])
    }

    /// The surface of revolution of `section` (in the slice `s = 0`) about the axis, over the
    /// angles of `s` in `(s_lo, s_hi)` (grown a little); `None` for a full turn or more.
    fn revolved(
        &self,
        k: &Kernel,
        section: Curve,
        (s_lo, s_hi): (f64, f64),
    ) -> Result<Option<Surface>> {
        use crate::surface::surf_of_revolution::SurfOfRevolution;
        let r = self.radius;
        let (n, a) = (self.col(1), self.col(2));
        let pad = 1e-3 * (s_hi - s_lo) + 1e-9;
        let (f_lo, f_hi) = ((s_lo - pad) / r, (s_hi + pad) / r);
        if !(f_lo.is_finite() && f_hi.is_finite() && f_hi - f_lo < 0.999 * std::f64::consts::TAU) {
            return Ok(None);
        }
        let centre = combine(&[(1.0, self.origin), (r, n)]);
        let ivl = section.natural_interval();
        let mut rev = SurfOfRevolution::create_canonical(
            k,
            section,
            Point3::new(centre[0], centre[1], centre[2]),
            Vec3::new(a[0], a[1], a[2]),
            false,
        )?;
        let mut extent = Extent2d::default();
        extent.set_min_max_coords(f_lo.to_degrees(), ivl.min(), f_hi.to_degrees(), ivl.max())?;
        rev.adjust_step_uv_domain(k, &extent)?;
        Ok(Some(rev.into()))
    }

    /// `image` when it is the bent face: at a grid of the face's points, the image (at the
    /// point's place on it, `params`) holds the bent point and faces where the bend turns the
    /// face's normal (by `s / R` about the axis: exact for both kinds of image). Turned over
    /// once when it faces the other way throughout.
    fn checked(
        &self,
        k: &Kernel,
        surface: &Surface,
        domain: &Extent2d,
        mut image: Surface,
        params: &ImageParams,
    ) -> Result<Option<Surface>> {
        let n_s = f64::from(EXACT_SAMPLES);
        let mut samples = Vec::new();
        let mut reach = self.radius;
        for i in 0..=EXACT_SAMPLES {
            for j in 0..=EXACT_SAMPLES {
                let uv = domain.evaluate(f64::from(i) / n_s, f64::from(j) / n_s);
                let p = surface.evaluate_point(k, uv)?;
                let nrm = surface.evaluate_normal(k, uv, Side::Left, Side::Left)?;
                let l = self.local([p.x, p.y, p.z]);
                let bent = self.bend_local(l);
                reach = l.iter().chain(&bent).fold(reach, |m, v| m.max(v.abs()));
                let phi = l[0] / self.radius;
                samples.push((
                    uv,
                    [p.x, p.y, p.z],
                    bent,
                    self.turn_vector(phi, [nrm.x, nrm.y, nrm.z]),
                    phi,
                ));
            }
        }
        let eps = 1e-9 * (1.0 + reach);
        // Where each sample lies on the image as built; turning the image over (U) mirrors
        // its u, so the second attempt mirrors these.
        let built = image.clone();
        let u_span = built.natural_uv_domain_with_nurb(k)?;
        let (u_lo, u_hi) = (u_span.u_min(), u_span.u_max());
        for attempt in 0..2 {
            let mut agree = 0usize;
            let mut fits = true;
            for (uv, p, bent, want, phi) in &samples {
                let mut at = match params {
                    ImageParams::Same => *uv,
                    ImageParams::Revolved(section) => {
                        let g = match section {
                            Section::U => uv.x,
                            Section::V => uv.y,
                            Section::Along { from, dir } => {
                                dot(combine(&[(1.0, *p), (-1.0, *from)]), *dir)
                            }
                        };
                        built.convert_uv_from_step_to_nurbs(
                            k,
                            crate::geom::vector2d::Point2::new(phi.to_degrees(), g),
                        )?
                    }
                };
                if attempt > 0 {
                    at.x = u_lo + u_hi - at.x;
                }
                let q = image.evaluate_point(k, at)?;
                let gap = norm(combine(&[(1.0, [q.x, q.y, q.z]), (-1.0, *bent)]));
                let qn = image.evaluate_normal(k, at, Side::Left, Side::Left)?;
                let qn = [qn.x, qn.y, qn.z];
                let along = dot(qn, *want);
                if !(gap <= eps && along.abs() >= 0.5 * norm(qn) * norm(*want)) {
                    fits = false;
                    break;
                }
                agree += usize::from(along > 0.0);
            }
            if !fits {
                return Ok(None);
            }
            if agree == samples.len() {
                return Ok(Some(image));
            }
            if agree != 0 || attempt > 0 {
                return Ok(None);
            }
            image.reverse(k, SurfParamType::U)?;
        }
        Ok(None)
    }

    /// The local components `(t, n, a)` of the world vector `v`.
    fn local_vector(&self, v: [f64; 3]) -> [f64; 3] {
        [
            dot(v, self.col(0)),
            dot(v, self.col(1)),
            dot(v, self.col(2)),
        ]
    }
}

/// The straight section from `ends[0]` to `ends[1]`, parameterized by `range`.
fn section_line(ends: [[f64; 3]; 2], (g_lo, g_hi): (f64, f64)) -> Result<Curve> {
    use crate::nurbs::math::{CPoint, NOW};
    let [e0, e1] = ends;
    let point = |e: [f64; 3]| CPoint {
        x: e[0],
        y: e[1],
        z: e[2],
        w: NOW,
    };
    let nurb = crate::nurbs::crv_basic::Curve::new(
        vec![point(e0), point(e1)],
        1,
        vec![g_lo, g_lo, g_hi, g_hi],
    )?;
    Ok(Curve::new(crate::curve::curve::p2::CurveKind::BSpline(
        crate::nurbs::b_spline_curve::BSplineCurve::from_nurb(nurb, 3, false),
    )))
}

fn norm(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

/// The sum of the scaled vectors `terms`.
fn combine(terms: &[(f64, [f64; 3])]) -> [f64; 3] {
    terms.iter().fold([0.0; 3], |acc, (f, v)| {
        [acc[0] + f * v[0], acc[1] + f * v[1], acc[2] + f * v[2]]
    })
}

/// Refuses a part that would wrap onto itself: one whose `points` (its vertices) span a full turn
/// or more along the bend.
///
/// # Errors
///
/// [`SolidError::InvalidInput`] when it does.
pub fn check_turn(map: &BendMap, points: impl IntoIterator<Item = [f64; 3]>) -> Result<()> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in points {
        let s = map.local(p)[0];
        lo = lo.min(s);
        hi = hi.max(s);
    }
    let turn = std::f64::consts::TAU * map.radius();
    if hi - lo >= turn {
        return Err(SolidError::invalid_input(
            OP,
            "the part spans a full turn or more along the bend at this radius, so it would \
             wrap onto itself; use a larger radius",
        ));
    }
    Ok(())
}

/// `brep` (a solid or sheet) bent by `map` ([`crate::deform::deform_brep`]), after refusing a
/// part that would wrap onto itself ([`check_turn`] on its vertices).
///
/// # Errors
///
/// Those of [`check_turn`] and [`crate::deform::deform_brep`].
pub fn bend_brep(
    k: &mut Kernel,
    brep: &crate::topology::Brep,
    map: &BendMap,
    options: &crate::deform::DeformOptions,
) -> Result<crate::topology::Brep> {
    let mut points = Vec::new();
    for v in crate::topology::brep::p1::vertices(brep, None)? {
        let p = brep.vertex(v)?.point;
        points.push([p.x, p.y, p.z]);
    }
    check_turn(map, points)?;
    crate::deform::deform_brep(k, brep, map, options)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Point3, b: [f64; 3], tol: f64) -> bool {
        (a.x - b[0]).abs() < tol && (a.y - b[1]).abs() < tol && (a.z - b[2]).abs() < tol
    }

    /// A bend given by its axis line and neutral plane: the radius is the axis's distance from
    /// the plane, the line under the axis stays put, the bend goes towards the axis whichever
    /// way the plane's normal points, and a line across the axis gives the plane it sweeps.
    #[test]
    fn round_axis_takes_its_radius_and_side_from_the_axis() {
        let same = |m: &BendMap, o: [f64; 3], n: [f64; 3], a: [f64; 3], r: f64| {
            let near = |x: [f64; 3], y: [f64; 3]| (0..3).all(|i| (x[i] - y[i]).abs() < 1e-12);
            assert!(
                near(m.origin(), o) && near(m.normal(), n) && near(m.axis(), a),
                "{m:?}"
            );
            assert!((m.radius() - r).abs() < 1e-12, "{m:?}");
        };
        let axis = ([3.0, 20.0, 7.0], [0.0, 0.0, 2.0]);
        for normal in [[0.0, 1.0, 0.0], [0.0, -3.0, 0.0]] {
            let m = BendMap::round_axis(
                axis.0,
                axis.1,
                Neutral::Plane {
                    origin: [-5.0, 0.0, 9.0],
                    normal,
                },
            )
            .unwrap();
            same(&m, [3.0, 0.0, 7.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 20.0);
        }
        // The axis on the other side: the bend turns the other way.
        let m = BendMap::round_axis(
            [3.0, -4.0, 0.0],
            [0.0, 0.0, -1.0],
            Neutral::Plane {
                origin: [0.0; 3],
                normal: [0.0, 1.0, 0.0],
            },
        )
        .unwrap();
        same(&m, [3.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0], 4.0);
        // A line across the axis, square to it or not, gives the plane through it along the axis.
        for dir in [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]] {
            let m = BendMap::round_axis(
                axis.0,
                axis.1,
                Neutral::Line {
                    origin: [40.0, 0.0, 0.0],
                    dir,
                },
            )
            .unwrap();
            same(&m, [3.0, 0.0, 7.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 20.0);
        }
        // Parallel to rounding passes; any tilt a design could mean does not.
        let tilted = |e: f64| Neutral::Plane {
            origin: [0.0; 3],
            normal: [0.0, 1.0, e],
        };
        assert!(BendMap::round_axis(axis.0, axis.1, tilted(1e-14)).is_ok());
        assert!(BendMap::round_axis(axis.0, axis.1, tilted(1e-9)).is_err());
        assert!(BendMap::round_axis(axis.0, axis.1, tilted(1.0)).is_err());
        // An axis in the plane, a line along the axis and an axis with no direction are refused.
        let flat = Neutral::Plane {
            origin: [0.0, 20.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        };
        assert!(BendMap::round_axis(axis.0, axis.1, flat).is_err());
        assert!(BendMap::round_axis(
            axis.0,
            axis.1,
            Neutral::Line {
                origin: [0.0; 3],
                dir: [0.0, 0.0, 5.0]
            }
        )
        .is_err());
        assert!(BendMap::round_axis(axis.0, [0.0; 3], tilted(0.0)).is_err());
        assert!(BendMap::round_axis([f64::NAN, 0.0, 0.0], axis.1, tilted(0.0)).is_err());
    }

    /// The canonical bend (plane y = 0, normal +y, axis +z, origin 0): a point at length `s`
    /// and depth `d` lands at angle `s / R` on the circle of radius `R - d` about (0, R):
    /// `(rho sin phi, R - rho cos phi)`.
    #[test]
    fn canonical_bend_points() {
        let k = Kernel::default();
        let r = 10.0;
        let m = BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], r).unwrap();
        // the fixed line
        assert!(close(
            m.map_point(&k, Point3::new(0.0, 0.0, 3.0)).unwrap(),
            [0.0, 0.0, 3.0],
            1e-12
        ));
        // a quarter turn along the neutral plane: s = pi R / 2 -> (R, R)
        let q = std::f64::consts::FRAC_PI_2 * r;
        assert!(close(
            m.map_point(&k, Point3::new(q, 0.0, 0.0)).unwrap(),
            [r, r, 0.0],
            1e-12
        ));
        // half a turn at depth -2 (away from the axis): radius 12 -> (0, R + 12)
        let h = std::f64::consts::PI * r;
        assert!(close(
            m.map_point(&k, Point3::new(h, -2.0, 1.0)).unwrap(),
            [0.0, r + 12.0, 1.0],
            1e-12
        ));
    }

    /// Lengths on the neutral plane are kept: two points `L` apart along it land on the radius-R
    /// circle an arc of `L` apart (chord `2 R sin(L / 2R)`).
    #[test]
    fn neutral_lengths_kept() {
        let k = Kernel::default();
        let r = 25.0;
        let m = BendMap::new([1.0, 2.0, 3.0], [0.0, 0.0, 2.0], [1.0, 0.0, 0.0], r).unwrap();
        // t = n x a = z x x = y
        let a = m.map_point(&k, Point3::new(1.0, 2.0, 3.0)).unwrap();
        let b = m.map_point(&k, Point3::new(1.0, 9.0, 3.0)).unwrap();
        let chord =
            ((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z))
                .sqrt();
        assert!((chord - 2.0 * r * det::sin(7.0 / (2.0 * r))).abs() < 1e-12);
    }

    /// The third derivatives enclosed over a box contain the central differences of the
    /// Hessian (enclosed at single points, where it is tight) at sample points of the box, in
    /// every entry, and the third jet's Jacobian and Hessian are the second jet's.
    #[test]
    fn third_derivative_enclosures_contain_samples() {
        let k = Kernel::default();
        let m = BendMap::new([0.5, -1.0, 2.0], [0.3, 1.0, 0.2], [0.0, -0.2, 1.0], 12.0).unwrap();
        let bx: Box3 = [(2.0, 3.0), (-1.5, -0.5), (1.0, 2.5)];
        let (j3, h3, t) = m.enclose_third_jet(&k, bx).unwrap().unwrap();
        let (j2, h2) = m.enclose_second_jet(&k, bx).unwrap().unwrap();
        assert_eq!((j3, h3), (j2, h2));
        let e = 1e-4;
        let hess_at = |q: [f64; 3]| {
            m.enclose_second_jet(&k, [(q[0], q[0]), (q[1], q[1]), (q[2], q[2])])
                .unwrap()
                .unwrap()
                .1
        };
        let mut nonzero = 0;
        for a in 0..=2 {
            for b in 0..=2 {
                for c in 0..=2 {
                    let p = [
                        2.0 + f64::from(a) / 2.0,
                        -1.5 + f64::from(b) / 2.0,
                        1.0 + 0.75 * f64::from(c),
                    ];
                    for l in 0..3 {
                        let (mut pp, mut pm) = (p, p);
                        pp[l] += e;
                        pm[l] -= e;
                        let (hp, hm) = (hess_at(pp), hess_at(pm));
                        for i in 0..3 {
                            for jj in 0..3 {
                                for kk in 0..3 {
                                    let mid = |h: Hessian3| 0.5 * (h[i][jj][kk].0 + h[i][jj][kk].1);
                                    let d3 = (mid(hp) - mid(hm)) / (2.0 * e);
                                    let (lo, hi) = t[i][jj][kk][l];
                                    assert!(
                                        lo - 1e-6 <= d3 && d3 <= hi + 1e-6,
                                        "T[{i}][{jj}][{kk}][{l}] {d3} not in [{lo}, {hi}]"
                                    );
                                    nonzero += usize::from(d3.abs() > 1e-4);
                                }
                            }
                        }
                    }
                }
            }
        }
        // The map bends, so its third derivatives are not all zero: the check checked something.
        assert!(nonzero > 0);
    }

    /// The box, Jacobian and Hessian enclosures contain the map, its central differences and its
    /// second differences at sample points of a box.
    #[test]
    fn enclosures_contain_samples() {
        let k = Kernel::default();
        let m = BendMap::new([0.5, -1.0, 2.0], [0.3, 1.0, 0.2], [0.0, -0.2, 1.0], 12.0).unwrap();
        let bx: Box3 = [(2.0, 3.0), (-1.5, -0.5), (1.0, 2.5)];
        let out = m.enclose_box(&k, bx).unwrap().unwrap();
        let (j, h) = m.enclose_second_jet(&k, bx).unwrap().unwrap();
        let e = 1e-4;
        let f = |q: [f64; 3]| {
            let r = m.map_point(&k, Point3::new(q[0], q[1], q[2])).unwrap();
            [r.x, r.y, r.z]
        };
        for a in 0..=4 {
            for b in 0..=4 {
                for c in 0..=4 {
                    let p = [
                        2.0 + f64::from(a) / 4.0,
                        -1.5 + f64::from(b) / 4.0,
                        1.0 + 1.5 * f64::from(c) / 4.0,
                    ];
                    let v = f(p);
                    for i in 0..3 {
                        assert!(out[i].0 - 1e-9 <= v[i] && v[i] <= out[i].1 + 1e-9);
                    }
                    for col in 0..3 {
                        let (mut pp, mut pm) = (p, p);
                        pp[col] += e;
                        pm[col] -= e;
                        let (fp, fm) = (f(pp), f(pm));
                        for row in 0..3 {
                            let d = (fp[row] - fm[row]) / (2.0 * e);
                            assert!(j[row][col].0 - 1e-6 <= d && d <= j[row][col].1 + 1e-6);
                            let d2 = (fp[row] - 2.0 * v[row] + fm[row]) / (e * e);
                            assert!(
                                h[row][col][col].0 - 1e-3 <= d2 && d2 <= h[row][col][col].1 + 1e-3
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn refuses_bad_frames_and_tight_bends() {
        let k = Kernel::default();
        assert!(BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 5.0).is_err());
        assert!(BendMap::new([0.0; 3], [0.0; 3], [0.0, 0.0, 1.0], 5.0).is_err());
        assert!(BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 0.0).is_err());
        assert!(BendMap::new([f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 1.0).is_err());
        let m = BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 5.0).unwrap();
        assert!(m.map_point(&k, Point3::new(0.0, 6.0, 0.0)).is_err());
        // one turn at radius 5 is 31.4 mm
        assert!(check_turn(&m, [[0.0; 3], [32.0, 0.0, 0.0]]).is_err());
        assert!(check_turn(&m, [[0.0; 3], [30.0, 0.0, 0.0]]).is_ok());
    }

    /// A plate's flat faces bend exactly, with no refit: its faces parallel to the neutral
    /// plane become cylinders about the axis (radii 30 and 31.2), its sides square to the axis
    /// stay planes and its ends become planes through the axis. The 20 x 1.2 x 8 plate lies
    /// between radii 30 and 31.2, so its volume is `20 * 8 * 1.2 * (1 + 0.6 / 30)` (Pappus) to
    /// the integrator's accuracy, far inside the tolerance a refit would have.
    #[test]
    fn a_plates_flat_faces_bend_exactly() {
        use crate::kernel::KernelOptions;
        use crate::mass::integrator::properties::brep_volume_default;
        use crate::primitive::api_primitives::create_box;
        use crate::surface::surface::p2::SurfaceKind;
        use crate::topology::brep::p1::faces as brep_faces;

        let mut k = Kernel::new(&KernelOptions::default());
        let plate = create_box(&mut k, Point3::new(0.0, -1.2, -4.0), 20.0, 1.2, 8.0).unwrap();
        let m = BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 30.0).unwrap();
        let options = crate::deform::DeformOptions {
            tolerance: 0.005,
            faces: None,
        };
        let mut bent = bend_brep(&mut k, &plate, &m, &options).unwrap();
        // The four long faces are the same all along the bend: surfaces of revolution about the
        // axis (x = 0, y = 30). Every point of the top and bottom faces is on the cylinders of
        // radius 30 and 31.2 and every point of the side faces stays at z = -4 or 4, far closer
        // than a 0.005 mm refit would put them; the two end faces turn as planes.
        let (mut round, mut flat, mut revolved, mut planes) = (0, 0, 0, 0);
        for f in brep_faces(&bent, None).unwrap() {
            let surface = bent.face(f).unwrap().surface.clone().unwrap();
            match surface.kind() {
                SurfaceKind::SurfOfRevolution(_) => revolved += 1,
                SurfaceKind::Plane(_) => planes += 1,
                _ => {}
            }
            let domain = surface.natural_uv_domain_with_nurb(&k).unwrap();
            let points: Vec<Point3> = (0..=8)
                .flat_map(|i| (0..=8).map(move |j| (f64::from(i) / 8.0, f64::from(j) / 8.0)))
                .map(|(s, t)| surface.evaluate_point(&k, domain.evaluate(s, t)).unwrap())
                .collect();
            let on = |test: &dyn Fn(Point3) -> f64, value: f64| {
                points.iter().all(|p| (test(*p) - value).abs() < 1e-9)
            };
            let rho = |p: Point3| det::hypot(p.x, p.y - 30.0);
            if on(&rho, 30.0) || on(&rho, 31.2) {
                round += 1;
            }
            if on(&|p: Point3| p.z, -4.0) || on(&|p: Point3| p.z, 4.0) {
                flat += 1;
            }
        }
        assert_eq!((revolved, planes, round, flat), (4, 2, 2, 2));
        // The four long edges run along the bend: arcs of radius 30 and 31.2 about the axis.
        // The eight end edges lie in the end slices and turn as lines.
        let (mut arcs, mut lines) = (Vec::new(), 0);
        for e in crate::topology::brep::p1::edges(&bent, None).unwrap() {
            match crate::topology::edge::curve(&bent, e)
                .unwrap()
                .unwrap()
                .kind()
            {
                crate::curve::curve::p2::CurveKind::Ellipse(c) => arcs.push(c.radius()),
                crate::curve::curve::p2::CurveKind::Line(_) => lines += 1,
                _ => {}
            }
            // Exact edges on exact faces: the trims' proof finds them as close as the
            // kernel's own tolerance, not merely within the bend's 0.005.
            let tol = crate::topology::edge::tolerance(&bent, e).unwrap();
            assert!(tol < 2e-5, "edge tolerance {tol}");
        }
        arcs.sort_by(f64::total_cmp);
        assert_eq!(lines, 8);
        assert_eq!(arcs.len(), 4);
        for (got, want) in arcs.iter().zip([30.0, 30.0, 31.2, 31.2]) {
            assert!((got - want).abs() < 1e-9, "arc radius {got} vs {want}");
        }
        let exact = 20.0 * 8.0 * 1.2 * (1.0 + 0.6 / 30.0);
        let volume = brep_volume_default(&k, &mut bent, 1e-9).unwrap();
        assert!((volume - exact).abs() < 1e-6, "volume {volume} vs {exact}");
    }

    /// A rod lying along the bend (along `t`) is the same all along it: its wall bends to the
    /// surface of revolution of its circle about the axis (a torus), exactly. Bent back, every
    /// point of the wall is on the rod to rounding, and the volume is exact.
    #[test]
    fn a_rod_along_the_bend_bends_to_a_torus() {
        use crate::kernel::KernelOptions;
        use crate::mass::integrator::properties::brep_volume_default;
        use crate::primitive::api_primitives::create_cylinder_on;
        use crate::surface::surface::p2::SurfaceKind;
        use crate::topology::brep::p1::faces as brep_faces;

        let mut k = Kernel::new(&KernelOptions::default());
        // Axis along x from (0, -0.6, 0): radius 0.5, length 20.
        let frame = Axis2Placement::new(
            Point3::new(0.0, -0.6, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        );
        let rod = create_cylinder_on(&mut k, &frame, 0.5, 20.0).unwrap();
        let m = BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 30.0).unwrap();
        let options = crate::deform::DeformOptions {
            tolerance: 0.005,
            faces: None,
        };
        let mut bent = bend_brep(&mut k, &rod, &m, &options).unwrap();
        // Bent back: the axis is at (0, 30) along z and t = x, so y = R - rho, z = z.
        let off_rod = |p: Point3| {
            let rho = det::hypot(p.x, p.y - 30.0);
            (det::hypot(30.0 - rho + 0.6, p.z) - 0.5).abs()
        };
        let mut walls = 0;
        for f in brep_faces(&bent, None).unwrap() {
            let surface = bent.face(f).unwrap().surface.clone().unwrap();
            if !matches!(surface.kind(), SurfaceKind::SurfOfRevolution(_)) {
                continue;
            }
            walls += 1;
            let domain = surface.natural_uv_domain_with_nurb(&k).unwrap();
            for i in 0..=8 {
                for j in 0..=8 {
                    let uv = domain.evaluate(f64::from(i) / 8.0, f64::from(j) / 8.0);
                    let gap = off_rod(surface.evaluate_point(&k, uv).unwrap());
                    assert!(gap < 1e-9, "the wall is {gap} off the rod");
                }
            }
        }
        assert_eq!(walls, 1);
        let exact = std::f64::consts::PI * 0.25 * 20.0 * (1.0 + 0.6 / 30.0);
        let volume = brep_volume_default(&k, &mut bent, 1e-9).unwrap();
        assert!((volume - exact).abs() < 1e-6, "volume {volume} vs {exact}");
    }

    /// A plate turned 30 degrees about the bend's direction: its four long faces are slanted
    /// planes along the bend, which bend exactly to cones (surfaces of revolution of slanted
    /// lines), and its ends stay planes. The volume is exact.
    #[test]
    fn slanted_faces_along_the_bend_bend_to_cones() {
        use crate::kernel::KernelOptions;
        use crate::mass::integrator::properties::brep_volume_default;
        use crate::primitive::api_primitives::create_box;
        use crate::surface::surface::p2::SurfaceKind;
        use crate::topology::brep::mirror::transform_matrix;
        use crate::topology::brep::p1::faces as brep_faces;

        let mut k = Kernel::new(&KernelOptions::default());
        let mut plate = create_box(&mut k, Point3::new(0.0, -1.2, -4.0), 20.0, 1.2, 8.0).unwrap();
        let (sn, cs) = (
            det::sin(std::f64::consts::FRAC_PI_6),
            det::cos(std::f64::consts::FRAC_PI_6),
        );
        let turn = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, cs, -sn, 0.0],
            [0.0, sn, cs, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        transform_matrix(&mut k, &mut plate, &turn, false).unwrap();
        let m = BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 30.0).unwrap();
        let options = crate::deform::DeformOptions {
            tolerance: 0.005,
            faces: None,
        };
        let mut bent = bend_brep(&mut k, &plate, &m, &options).unwrap();
        let (mut revolved, mut planes) = (0, 0);
        for f in brep_faces(&bent, None).unwrap() {
            match bent.face(f).unwrap().surface.as_ref().unwrap().kind() {
                SurfaceKind::SurfOfRevolution(_) => revolved += 1,
                SurfaceKind::Plane(_) => planes += 1,
                _ => {}
            }
        }
        assert_eq!((revolved, planes), (4, 2));
        // The centre (10, -0.6, 0) turns to depth -0.6 cos 30 (z = 0 there either way).
        let exact = 20.0 * 8.0 * 1.2 * (1.0 + 0.6 * cs / 30.0);
        let volume = brep_volume_default(&k, &mut bent, 1e-9).unwrap();
        assert!((volume - exact).abs() < 1e-6, "volume {volume} vs {exact}");
    }

    /// A rod lying along the bend axis keeps its straight lines along the axis: the bend only
    /// carries a point's axial coordinate along, so its wall bends to the ruled surface between
    /// its two bent end circles. Bent back, every point of it is on the rod within the tolerance.
    #[test]
    fn a_rod_along_the_axis_bends_to_a_ruled_surface() {
        use crate::kernel::KernelOptions;
        use crate::primitive::api_primitives::create_cylinder;
        use crate::surface::surface::p2::SurfaceKind;
        use crate::topology::brep::p1::faces as brep_faces;

        let mut k = Kernel::new(&KernelOptions::default());
        let rod = create_cylinder(&mut k, Point3::new(10.0, -2.0, -5.0), 1.5, 10.0).unwrap();
        let m = BendMap::new([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 30.0).unwrap();
        let options = crate::deform::DeformOptions {
            tolerance: 0.005,
            faces: None,
        };
        let bent = bend_brep(&mut k, &rod, &m, &options).unwrap();
        // Bent back: the axis is at (0, 30) along z and t = x, so x = R phi, y = R - rho.
        let unbend = |p: Point3| {
            let (qx, qy) = (p.x, p.y - 30.0);
            (30.0 * det::atan2(qx, -qy), 30.0 - det::hypot(qx, qy))
        };
        let mut walls = 0;
        for f in brep_faces(&bent, None).unwrap() {
            let surface = bent.face(f).unwrap().surface.clone().unwrap();
            let domain = surface.natural_uv_domain_with_nurb(&k).unwrap();
            let gaps: Vec<f64> = (0..=12)
                .flat_map(|i| (0..=12).map(move |j| (f64::from(i) / 12.0, f64::from(j) / 12.0)))
                .map(|(s, t)| unbend(surface.evaluate_point(&k, domain.evaluate(s, t)).unwrap()))
                .map(|(x, y)| (det::hypot(x - 10.0, y + 2.0) - 1.5).abs())
                .collect();
            if gaps.iter().all(|g| *g < 0.5) {
                walls += 1;
                let SurfaceKind::BSpline(b) = surface.kind() else {
                    panic!("the wall's image is not a B-spline");
                };
                let degrees = (b.degree(SurfParamType::U), b.degree(SurfParamType::V));
                assert!(
                    degrees.0 == 1 || degrees.1 == 1,
                    "not ruled: degrees {degrees:?}"
                );
                let worst = gaps.iter().copied().fold(0.0, f64::max);
                assert!(worst < 0.005, "the wall is {worst} off");
            }
        }
        assert!(walls >= 1, "no wall found");
    }

    /// A disc's round wall runs straight through the thickness, along the neutral plane's
    /// normal, so it bends to the ruled surface between its two bent edges (straight in one
    /// parameter): every point of it, bent back, lies on the wall within the fit tolerance.
    #[test]
    fn a_discs_round_wall_bends_to_a_ruled_surface() {
        use crate::kernel::KernelOptions;
        use crate::mass::integrator::properties::brep_volume_default;
        use crate::primitive::api_primitives::create_cylinder;
        use crate::surface::surface::p2::SurfaceKind;
        use crate::topology::brep::p1::faces as brep_faces;

        let mut k = Kernel::new(&KernelOptions::default());
        let disc = create_cylinder(&mut k, Point3::new(10.0, 0.0, -1.2), 10.0, 1.2).unwrap();
        let m = BendMap::new([0.0; 3], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 30.0).unwrap();
        let options = crate::deform::DeformOptions {
            tolerance: 0.005,
            faces: None,
        };
        let mut bent = bend_brep(&mut k, &disc, &m, &options).unwrap();
        // Bent back: the axis is at (0, 0, 30) along y, t = -x, so a point's `phi` and `rho`
        // give the original x = -R phi, y = w, z = R - rho.
        let unbend = |p: Point3| {
            let (qx, qz) = (p.x, p.z - 30.0);
            let rho = det::hypot(qx, qz);
            let phi = det::atan2(-qx, -qz);
            (-30.0 * phi, p.y, 30.0 - rho)
        };
        let mut walls = 0;
        for f in brep_faces(&bent, None).unwrap() {
            let surface = bent.face(f).unwrap().surface.clone().unwrap();
            let domain = surface.natural_uv_domain_with_nurb(&k).unwrap();
            let gaps: Vec<f64> = (0..=12)
                .flat_map(|i| (0..=12).map(move |j| (f64::from(i) / 12.0, f64::from(j) / 12.0)))
                .map(|(s, t)| unbend(surface.evaluate_point(&k, domain.evaluate(s, t)).unwrap()))
                .map(|(x, y, _)| (det::hypot(x - 10.0, y) - 10.0).abs())
                .collect();
            if gaps.iter().all(|g| *g < 0.5) {
                walls += 1;
                let SurfaceKind::BSpline(b) = surface.kind() else {
                    panic!("the wall's image is not a B-spline");
                };
                let degrees = (b.degree(SurfParamType::U), b.degree(SurfParamType::V));
                assert!(
                    degrees.0 == 1 || degrees.1 == 1,
                    "not ruled: degrees {degrees:?}"
                );
                let worst = gaps.iter().copied().fold(0.0, f64::max);
                assert!(worst < 0.005, "the wall is {worst} off");
            }
        }
        assert!(walls >= 1, "no wall found");
        // The fitted rims lie on their faces far closer than the bend's 0.005 (their trims'
        // proof aims at the gap measured, not at the gap allowed): their tolerances stay well
        // under a tenth of it (about 7e-5 when this was written, 3.8e-3 before).
        for e in crate::topology::brep::p1::edges(&bent, None).unwrap() {
            let tol = crate::topology::edge::tolerance(&bent, e).unwrap();
            assert!(tol < 5e-4, "edge tolerance {tol}");
        }
        let exact = std::f64::consts::PI * 100.0 * 1.2 * (1.0 + 0.6 / 30.0);
        let volume = brep_volume_default(&k, &mut bent, 1e-9).unwrap();
        assert!((volume - exact).abs() < 0.05, "volume {volume} vs {exact}");
    }
}
