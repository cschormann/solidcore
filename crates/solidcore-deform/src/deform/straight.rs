//! Faces that run straight along a direction ([`straight_forms`]): a surface whose B-spline
//! form is of degree 1 with one span in one parameter is the set of straight segments between
//! its two lines of control points. When every segment has the same direction, the surface is
//! the same all along it, and a map that keeps that direction straight, or carries it round an
//! axis, builds the image from the two lines alone (`brep::ruled_image`,
//! `bend_map::BendMap::exact_image`).

use crate::blend::fillet_section::station::{as_b_spline, Nurbs};
use crate::deform::surface_map::analytic_nurb_slack;
use crate::error::Result;
use crate::kernel::Kernel;
use crate::nurbs::math::CPoint;
use crate::surface::surface::p2::Surface;
use crate::surface::surface_cache::p3::definition_bound;

/// One way a surface's B-spline form runs straight: its two lines of control points and what
/// lies between them.
#[derive(Debug, Clone)]
pub(crate) struct StraightForm {
    /// Whether the straight parameter is v (the lines run in u), else u.
    pub along_v: bool,
    /// The lines' degree and full knot vector (the other parameter).
    pub deg: usize,
    pub knots: Vec<f64>,
    /// The straight parameter's knots (`[a, a, b, b]`).
    pub straight_knots: Vec<f64>,
    /// The two lines' control points as stored (weighted, with their weights). Their weights
    /// agree point by point, so the surface is `(1 - λ) C0 + λ C1` exactly.
    pub rows: [Vec<CPoint>; 2],
    /// Each segment's direction and length, `P1 - P0` (plain coordinates).
    pub deltas: Vec<[f64; 3]>,
    /// The box of the whole net (plain coordinates): it holds the surface.
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    /// How far the B-spline form may lie from the surface itself (an analytic surface's).
    pub slack: f64,
}

impl StraightForm {
    /// The net's largest side: the scale for "zero" in the tests of a direction.
    pub fn size(&self) -> f64 {
        let [x0, y0, z0] = self.lo;
        let [x1, y1, z1] = self.hi;
        (x1 - x0).max(y1 - y0).max(z1 - z0)
    }

    /// How far the segments stray from `dir` (unit) at most, and their longest part along
    /// it: `(off, along)`.
    pub fn against(&self, dir: [f64; 3]) -> (f64, f64) {
        let (mut off, mut along) = (0.0_f64, 0.0_f64);
        for d in &self.deltas {
            let par = d[0] * dir[0] + d[1] * dir[1] + d[2] * dir[2];
            let perp = [
                d[0] - par * dir[0],
                d[1] - par * dir[1],
                d[2] - par * dir[2],
            ];
            off = off.max((perp[0] * perp[0] + perp[1] * perp[1] + perp[2] * perp[2]).sqrt());
            along = along.max(par.abs());
        }
        (off, along)
    }

    /// How far the segments differ from the first one at most: zero for a surface that is
    /// the same all along them (an extrusion).
    pub fn spread(&self) -> f64 {
        let Some(first) = self.deltas.first() else {
            return f64::INFINITY;
        };
        self.deltas.iter().fold(0.0_f64, |m, d| {
            let e = [d[0] - first[0], d[1] - first[1], d[2] - first[2]];
            m.max((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt())
        })
    }
}

/// The ways `surface` runs straight: none for a surface with no exact B-spline form, else one
/// per parameter of degree 1 with one span whose two lines have equal weights (a plane's form
/// runs straight both ways).
///
/// # Errors
///
/// Those of making the surface's B-spline form, and kernel cancellation.
pub(crate) fn straight_forms(k: &Kernel, surface: &Surface) -> Result<Vec<StraightForm>> {
    if definition_bound(surface) > 0.0 || surface.procedural_sweep().is_some() {
        return Ok(Vec::new());
    }
    let Some(form) = as_b_spline(k, surface)? else {
        return Ok(Vec::new());
    };
    let Ok(n) = Nurbs::of(&form) else {
        return Ok(Vec::new());
    };
    let Some(slack) = analytic_nurb_slack(k, surface, &form)? else {
        return Ok(Vec::new());
    };
    // The control point (homogeneous) at (i, j).
    let cp = |i: usize, j: usize| -> Option<[f64; 4]> {
        let at = (i * n.nv + j) * 4;
        let c = n.pw.get(at..at + 4)?;
        Some([*c.first()?, *c.get(1)?, *c.get(2)?, *c.get(3)?])
    };
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for i in 0..n.nu {
        for j in 0..n.nv {
            let Some([x, y, z, w]) = cp(i, j) else {
                return Ok(Vec::new());
            };
            for ((l, h), v) in lo.iter_mut().zip(hi.iter_mut()).zip([x / w, y / w, z / w]) {
                *l = l.min(v);
                *h = h.max(v);
            }
        }
    }
    if !lo.iter().chain(&hi).all(|x| x.is_finite()) {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    for along_v in [true, false] {
        let (deg, count, lines, knots, straight_knots, straight_deg) = if along_v {
            (n.p, n.nu, n.nv, &n.u, &n.v, n.q)
        } else {
            (n.q, n.nv, n.nu, &n.v, &n.u, n.p)
        };
        if straight_deg != 1 || lines != 2 {
            continue;
        }
        let at = |line: usize, i: usize| if along_v { cp(i, line) } else { cp(line, i) };
        let mut rows: [Vec<CPoint>; 2] = [Vec::new(), Vec::new()];
        let mut deltas = Vec::new();
        let mut ok = true;
        for i in 0..count {
            let (Some(a), Some(b)) = (at(0, i), at(1, i)) else {
                ok = false;
                break;
            };
            if a[3] != b[3] || a[3].is_nan() || a[3] <= 0.0 {
                ok = false;
                break;
            }
            deltas.push([
                b[0] / b[3] - a[0] / a[3],
                b[1] / b[3] - a[1] / a[3],
                b[2] / b[3] - a[2] / a[3],
            ]);
            for (row, c) in rows.iter_mut().zip([a, b]) {
                row.push(CPoint {
                    x: c[0],
                    y: c[1],
                    z: c[2],
                    w: c[3],
                });
            }
        }
        if ok {
            out.push(StraightForm {
                along_v,
                deg,
                knots: knots.clone(),
                straight_knots: straight_knots.clone(),
                rows,
                deltas,
                lo,
                hi,
                slack,
            });
        }
    }
    Ok(out)
}
