//! Topology-preserving B-rep deformation driven by a [`SpaceMap`].
//!
//! For each affected face, edge, and vertex:
//! 1. Exact rigid/identity maps (including `scale == 0.0`, identical base/control surfaces,
//!    or isometric planar-to-planar maps without boundary clamping) preserve exact analytic
//!    geometry via `brep_copy` / `transform_matrix` without refitting.
//! 2. Otherwise, affected vertices are mapped through `map.map_point`, affected face surfaces
//!    are adaptively refitted on their active parameter domains and certified cell-by-cell
//!    with rounded interval Mean-Value Form enclosures, and affected edge curves are refitted
//!    and certified span-by-span.
//! 3. Partial face selections certify via rounded interval enclosures that every shared
//!    boundary edge stays fixed within tolerance across its entire curve.
//! 4. Edits are applied inside `apply_deformed_geometry` with `adjust_tolerances = false`,
//!    every rebuilt UV trim curve gap and vertex gap is enclosed and verified against the
//!    certified construction bound, tolerances grow only to proved bounds, and every closed
//!    manifold solid is verified to keep positive volume.

use std::collections::{BTreeMap, BTreeSet};

use crate::blend::fillet_section::certificate::{curve_derivs_over, NurbsCurve};
use crate::blend::fillet_section::interval::{round_up, Ivl};
use crate::blend::fillet_section::series::V3;
use crate::curve::curve::p2::{Curve, CurveKind};
use crate::deform::surface_map::{surface_jet_ivl, PreparedSurface};
use crate::deform::{Box3, Hessian3, SpaceMap};
use crate::error::{EntityRef, Result, SolidError};
use crate::geom::extent1d::Extent1d;
use crate::geom::extent2d::Extent2d;
use crate::geom::vector2d::Point2;
use crate::geom::vector3d::{Point3, Vec3};
use crate::kernel::Kernel;
use crate::mass::enclosure::VolumeSign;
use crate::nurbs::b_spline_curve::BSplineCurve;
use crate::nurbs::b_spline_surface::BSplineSurface;
use crate::nurbs::b_spline_surface_n_lib::p2::OrientType;
use crate::nurbs::crv_basic::Curve as NurbCurve;
use crate::nurbs::crv_fit::p1::interp_knot_vector;
use crate::nurbs::crv_fit::p2::{calc_matrix, cpts_with_matrix, MatrixEnds};
use crate::nurbs::knots::KnotVector;
use crate::nurbs::srf_fit::interp_given_knots;
use crate::surface::surface::p2::{Surface, SurfaceKind};
use crate::topology::brep::mirror::{apply_deformed_geometry, apply_deformed_geometry_with, transform_matrix};
use crate::topology::brep::p1::{
    edges as brep_edges, faces as brep_faces, vertices as brep_vertices,
};
use crate::topology::brep::p2::is_manifold_solid;
use crate::topology::brep::p3::{brep_copy, brep_copy_mapped};
use crate::topology::brep::validation;
use crate::topology::edge as topo_edge;
use crate::topology::edgeuse::p1 as eu1;
use crate::topology::face::p1::calculate_uv_domain_from_uv_trim_curves;
use crate::topology::vertex as topo_vertex;
use crate::topology::{Brep, EdgeId, FaceId, VertexId};

const OP: &str = "deform::brep::deform_brep";

/// Maximum sample count per direction when adaptively refitting deformed surfaces/curves.
const MAX_SAMPLES: usize = 65;

/// Maximum sub-cells inspected while certifying one surface fit.
const MAX_CERT_SURFACE_CELLS: usize = 131_072;

/// Prototype: the per-surface cell cap, overridable with `SC_DEFORM_MAX_CELLS`.
fn max_cells() -> usize {
    std::env::var("SC_DEFORM_MAX_CELLS").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_CERT_SURFACE_CELLS)
}

/// Maximum sub-intervals inspected while certifying one curve fit, boundary edge, or trim gap.
const MAX_CERT_CURVE_SPANS: usize = 4_096;

/// Maximum subdivision depth during interval certification.
const MAX_CERT_DEPTH: usize = 10;
/// Prototype (lattice-deform): the trim-gap check may bisect further; only failing spans do,
/// and a pcurve that runs tangentially into its surface's domain boundary needs it.
const MAX_TRIM_GAP_DEPTH: usize = 16;

const IZ: Ivl = Ivl::new(0.0, 0.0);

/// Prototype diagnostics (lattice-deform investigation): set `SC_DEFORM_DIAG=1`.
fn diag() -> bool {
    std::env::var_os("SC_DEFORM_DIAG").is_some()
}

/// Options for [`deform_brep`].
#[derive(Debug, Clone)]
pub struct DeformOptions {
    /// Refitting tolerance in millimetres (default `1e-2`).
    pub tolerance: f64,
    /// Optional subset of face ids to deform. `None` deforms the entire body.
    pub faces: Option<Vec<FaceId>>,
}

impl Default for DeformOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-2,
            faces: None,
        }
    }
}

/// Deform `brep` through a surface-to-surface map defined by `(base_brep, base_face)` and
/// `(control_brep, control_face)`.
///
/// # Errors
///
/// Returns [`SolidError`] if either reference face is missing or has no surface/domain, or if
/// [`crate::deform::surface_map::SurfaceToSurfaceMap::new`] or [`deform_brep`] fails.
#[allow(clippy::too_many_arguments)]
pub fn deform_brep_by_surface(
    k: &mut Kernel,
    brep: &Brep,
    base_brep: &mut Brep,
    base_face: FaceId,
    control_brep: &mut Brep,
    control_face: FaceId,
    mut surface_options: crate::deform::surface_map::SurfaceToSurfaceOptions,
    deform_options: &DeformOptions,
) -> Result<Brep> {
    if !deform_options.tolerance.is_finite() || deform_options.tolerance <= 0.0 {
        return Err(SolidError::invalid_input(
            OP,
            "deformation tolerance must be positive and finite",
        ));
    }

    let base_dom = face_uv_domain(k, base_brep, base_face)?;
    let base_srf = base_brep
        .face(base_face)?
        .surface
        .as_ref()
        .ok_or_else(|| SolidError::invalid_input(OP, "base face surface"))?
        .copy(k)?;
    let ctrl_dom = face_uv_domain(k, control_brep, control_face)?;
    let ctrl_srf = control_brep
        .face(control_face)?
        .surface
        .as_ref()
        .ok_or_else(|| SolidError::invalid_input(OP, "control face surface"))?
        .copy(k)?;

    surface_options.base_forward = face_forward(base_brep, base_face)?;
    surface_options.control_forward = face_forward(control_brep, control_face)?;

    let map = crate::deform::surface_map::SurfaceToSurfaceMap::new(
        &base_srf,
        base_dom,
        &ctrl_srf,
        ctrl_dom,
        surface_options,
    )?;

    // Validate face list and selection on `brep` before any fast path.
    let src_faces = brep_faces(brep, None)?;
    if src_faces.is_empty() {
        return Err(SolidError::invalid_input(OP, "target body has no faces"));
    }
    let src_face_set: BTreeSet<FaceId> = src_faces.iter().copied().collect();
    let is_partial = match &deform_options.faces {
        None => false,
        Some(list) if list.is_empty() => false,
        Some(list) => {
            let mut chosen = BTreeSet::new();
            for &f in list {
                if !src_face_set.contains(&f) {
                    return Err(SolidError::invalid_input(
                        OP,
                        "selected face does not belong to target body",
                    ));
                }
                chosen.insert(f);
            }
            chosen.len() < src_face_set.len()
        }
    };

    // Zero scale is exact identity: return a topology-preserving copy without refitting.
    if map.scale() == 0.0 {
        let mut out = brep_copy(k, brep)?;
        out.refresh_cached_topology();
        return Ok(out);
    }

    // Exact rigid/identity preservation for whole-body (or identity partial) maps so
    // analytic surfaces and curves (cylinders, circles, spheres, planes) stay exact.
    if let Some(body_box) = body_enclosing_box(k, brep)? {
        if let Some(mat) = map.exact_rigid_matrix(k, body_box)? {
            let is_identity = is_identity_matrix(&mat);
            if !is_partial || is_identity {
                let mut out = brep_copy(k, brep)?;
                if !is_identity {
                    transform_matrix(k, &mut out, &mat, true)?;
                }
                out.refresh_cached_topology();
                return Ok(out);
            }
        }
    }

    deform_brep(k, brep, &map, deform_options)
}

fn face_forward(b: &Brep, f: FaceId) -> Result<bool> {
    let face = b.face(f)?;
    if let Some(fu) = face.faceuse {
        let fu_rec = b.faceuse(fu)?;
        return Ok(fu_rec.orientation == OrientType::Same);
    }
    Ok(true)
}

/// Deform `brep` through `map`, returning a new deformed [`Brep`].
///
/// # Errors
///
/// Returns [`SolidError::InvalidInput`] if `tolerance` is invalid, a requested face id is not
/// in `brep`, a partial face selection would tear shared boundary edges away from unselected
/// adjacent faces, a fit cannot be certified within `tolerance` inside the sample budget, a
/// rebuilt trim curve gap exceeds the certified bound, or a closed solid collapses/inverts to
/// non-positive volume.
pub fn deform_brep(
    k: &mut Kernel,
    brep: &Brep,
    map: &dyn SpaceMap,
    options: &DeformOptions,
) -> Result<Brep> {
    if !options.tolerance.is_finite() || options.tolerance <= 0.0 {
        return Err(SolidError::invalid_input(
            OP,
            "deformation tolerance must be positive and finite",
        ));
    }

    let (mut out, copy_map) = brep_copy_mapped(k, brep)?;
    out.refresh_cached_topology();

    let all_faces = brep_faces(&out, None)?;
    if all_faces.is_empty() {
        return Err(SolidError::invalid_input(OP, "target body has no faces"));
    }

    let all_face_set: BTreeSet<FaceId> = all_faces.iter().copied().collect();
    let selected_faces: BTreeSet<FaceId> = match &options.faces {
        None => all_face_set.clone(),
        Some(list) if list.is_empty() => all_face_set.clone(),
        Some(list) => {
            let mut set = BTreeSet::new();
            for &src_f in list {
                let Some(EntityRef::Face(mapped_f)) =
                    copy_map.get_at(Some(EntityRef::Face(src_f)))?
                else {
                    return Err(SolidError::invalid_input(
                        OP,
                        "selected face does not belong to target body",
                    ));
                };
                if !all_face_set.contains(&mapped_f) {
                    return Err(SolidError::invalid_input(
                        OP,
                        "selected face does not belong to target body",
                    ));
                }
                set.insert(mapped_f);
            }
            set
        }
    };
    let is_partial = selected_faces.len() < all_face_set.len();

    // Collect affected edges and vertices.
    let mut selected_edges: BTreeSet<EdgeId> = BTreeSet::new();
    let mut unselected_edges: BTreeSet<EdgeId> = BTreeSet::new();
    for &f in &all_faces {
        let edges = face_edges(&out, f)?;
        if selected_faces.contains(&f) {
            selected_edges.extend(edges);
        } else {
            unselected_edges.extend(edges);
        }
    }

    // If deforming only a subset of faces, prove via interval enclosure that every shared
    // boundary edge stays fixed within tolerance across its entire curve.
    if is_partial {
        for &e in selected_edges.intersection(&unselected_edges) {
            check_boundary_edge_fixed(k, &out, e, map, options.tolerance)?;
        }
    }

    let affected_edges: BTreeSet<EdgeId> = if is_partial {
        selected_edges
            .difference(&unselected_edges)
            .copied()
            .collect()
    } else {
        brep_edges(&out, None)?.into_iter().collect()
    };

    let affected_vertices: BTreeSet<VertexId> = if is_partial {
        let mut pinned = BTreeSet::new();
        for &e in &unselected_edges {
            if let Some(v) = topo_edge::start_vertex(&out, e)? {
                pinned.insert(v);
            }
            if let Some(v) = topo_edge::end_vertex(&out, e)? {
                pinned.insert(v);
            }
        }
        let mut verts = BTreeSet::new();
        for &e in &affected_edges {
            if let Some(v) = topo_edge::start_vertex(&out, e)? {
                if !pinned.contains(&v) {
                    verts.insert(v);
                }
            }
            if let Some(v) = topo_edge::end_vertex(&out, e)? {
                if !pinned.contains(&v) {
                    verts.insert(v);
                }
            }
        }
        verts
    } else {
        brep_vertices(&out, None)?.into_iter().collect()
    };

    // Fit each surface and edge to a quarter of `options.tolerance` so their combined
    // certified error `eps_f + eps_e` stays strictly below `options.tolerance`.
    let fit_tol = 0.25 * options.tolerance;

    let t_phase = std::time::Instant::now();
    let phase = |name: &str| {
        if diag() {
            eprintln!("[diag] phase {name}: {} ms", t_phase.elapsed().as_millis());
        }
    };
    phase("prepare");
    // 1. Precompute mapped vertices.
    let mut mapped_vertices: BTreeMap<VertexId, Point3> = BTreeMap::new();
    for &v in &affected_vertices {
        let pt = out.vertex(v)?.point;
        mapped_vertices.insert(v, map.map_point(k, pt)?);
    }

    // 2. Precompute and certify refitted face surfaces.
    //    Prototype (lattice-deform): the fit domains first (they need `&mut out`), then the
    //    refits, which only read: beside each other on the kernel's workers where the map
    //    may be shared between threads (`SpaceMap::as_sync`), taken in face order so the
    //    answers, the first error and the work counted are those of one-after-another.
    // Prototype (lattice-deform): fit over the trim box grown by a margin (clipped to the
    // source's own domain), so trim curve enclosures, which overhang their exact extent,
    // stay on the fitted surface. `SC_DEFORM_MARGIN=0` fits the bare trim box.
    let margin: f64 = std::env::var("SC_DEFORM_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.02);
    let mut fit_domains: Vec<(FaceId, Extent2d)> = Vec::with_capacity(selected_faces.len());
    for &f in &selected_faces {
        let domain = face_uv_domain(k, &mut out, f)?;
        let surface = out
            .face(f)?
            .surface
            .as_ref()
            .ok_or_else(|| SolidError::invalid_input(OP, "face surface"))?;
        let domain = if margin > 0.0 {
            let nat = surface.natural_uv_domain_with_nurb(k)?;
            let (du, dv) = (domain.u_max() - domain.u_min(), domain.v_max() - domain.v_min());
            let grow = |lo: f64, hi: f64, d: f64, nlo: f64, nhi: f64| {
                let (a, b) = (lo - margin * d, hi + margin * d);
                (if nlo.is_finite() { a.max(nlo) } else { a }, if nhi.is_finite() { b.min(nhi) } else { b })
            };
            let (u0, u1) = grow(domain.u_min(), domain.u_max(), du, nat.u_min(), nat.u_max());
            let (v0, v1) = grow(domain.v_min(), domain.v_max(), dv, nat.v_min(), nat.v_max());
            Extent2d::from_points(Point2::new(u0, v0), Point2::new(u1, v1))
        } else {
            domain
        };
        fit_domains.push((f, domain));
    }
    let mut mapped_surfaces: BTreeMap<FaceId, Surface> = BTreeMap::new();
    let mut surface_bounds: BTreeMap<FaceId, f64> = BTreeMap::new();
    let face_surface = |f: FaceId| -> Result<&Surface> {
        out.face(f)?
            .surface
            .as_ref()
            .ok_or_else(|| SolidError::invalid_input(OP, "face surface"))
    };
    let beside = match map.as_sync() {
        Some(shared) if fit_domains.len() > 1 && !solidcore_kernel::works_alone(k) => {
            let surfaces: Vec<&Surface> =
                fit_domains.iter().map(|&(f, _)| face_surface(f)).collect::<Result<_>>()?;
            solidcore_kernel::work_out_beside(k, fit_domains.len(), |wk, i| {
                let t = std::time::Instant::now();
                let r = refit_surface(wk, surfaces[i], &fit_domains[i].1, shared, fit_tol);
                if diag() {
                    eprintln!("[diag] refit face {:?}: {} ms", fit_domains[i].0, t.elapsed().as_millis());
                }
                r
            })
        }
        _ => None,
    };
    if let Some(answers) = beside {
        for (&(f, _), answer) in fit_domains.iter().zip(answers) {
            let (refitted, bound) = answer.take(k)?;
            mapped_surfaces.insert(f, refitted);
            surface_bounds.insert(f, bound);
        }
    } else {
        for (f, domain) in &fit_domains {
            let (refitted, bound) = refit_surface(k, face_surface(*f)?, domain, map, fit_tol)?;
            mapped_surfaces.insert(*f, refitted);
            surface_bounds.insert(*f, bound);
        }
    }

    phase("surfaces");
    // 3. Precompute and certify refitted edge curves.
    let mut mapped_curves: BTreeMap<EdgeId, Curve> = BTreeMap::new();
    let mut edge_bounds: BTreeMap<EdgeId, f64> = BTreeMap::new();
    for &e in &affected_edges {
        let Some(curve) = topo_edge::curve(&out, e)? else {
            continue;
        };
        let interval = topo_edge::interval(&out, e)?;
        // Prototype (lattice-deform): an end is pinned to its moved vertex only where the source
        // curve meets that vertex. Imported edges may end within their tolerance of it instead
        // (seen: 2.5e-3 mm after a cusp heal trimmed the curve); pinned, the fit could never come
        // nearer Φ∘C than that gap. Unpinned, the vertex gap is certified with the others.
        let (c0, c1) = (curve.evaluate_point(k, interval.min())?, curve.evaluate_point(k, interval.max())?);
        let pin = |v: Option<VertexId>, c: Point3| -> Option<Point3> {
            let v = v?;
            let at = out.vertex(v).ok()?.point;
            if diag() && (at - c).length() > 1e-7 {
                eprintln!("[diag] edge end {:.3e} from its vertex: not pinned", (at - c).length());
            }
            ((at - c).length() <= 1e-7).then(|| mapped_vertices.get(&v).copied().unwrap_or(at))
        };
        let start_pt = pin(topo_edge::start_vertex(&out, e)?, c0);
        let end_pt = pin(topo_edge::end_vertex(&out, e)?, c1);
        let (refitted, bound) = refit_curve(k, curve, interval, start_pt, end_pt, map, fit_tol)?;
        mapped_curves.insert(e, refitted);
        edge_bounds.insert(e, bound);
    }

    // Classify closed-solid input by topology (`is_manifold_solid`), never by whether the
    // input volume sign was decided `Positive`.
    phase("curves");
    let was_closed_solid = is_closed_solid(&out)?;

    // Prototype (lattice-deform): each rebuilt surface keeps its source's UV parameterization
    // (`F(u, v) ≈ Φ(S(u, v))`), so the source pcurves are already the right trim curves, and
    // step 5 proves their gaps against exactly the budget it assumes. Re-projecting them
    // instead must guess the seam side on a closed surface and can put both uses of a seam
    // edge on the same side (a twisted sphere: zero trimmed area). `SC_DEFORM_REPROJECT=1`
    // keeps the re-projection.
    let keep_pcurves = std::env::var("SC_DEFORM_REPROJECT").map_or(true, |v| v != "1");
    let mut kept_pcurves: Vec<(crate::topology::EdgeuseId, Curve)> = Vec::new();
    // Faces with an edgeuse that has no source pcurve: those still get projected ones.
    let mut project_faces: BTreeSet<FaceId> = BTreeSet::new();
    if keep_pcurves {
        for &f in &selected_faces {
            for l in crate::topology::face::p2::loops(&out, f, false, None)? {
                let Some(lu) = out.loop_(l)?.loopuse else { continue };
                for eu in crate::topology::loopuse::edgeuses(&out, lu, None, None)? {
                    if let (Some(c), _) = eu1::uv_trim_curve(&out, eu)? {
                        kept_pcurves.push((eu, c.clone()));
                    } else {
                        project_faces.insert(f);
                    }
                }
            }
        }
    }

    phase("closed + pcurves kept");
    // 4. Apply all geometry replacements inside `plain_edit` with `adjust_tolerances = false`.
    // Prototype (lattice-deform): with the source pcurves kept, they are set inside the edit
    // and the faces that have one for every edgeuse skip the projection they would replace
    // (most of the edit's time). `SC_DEFORM_PROJECT_ALL=1` projects every face first, as before.
    let project_all = std::env::var("SC_DEFORM_PROJECT_ALL").is_ok_and(|v| v == "1");
    if keep_pcurves && !project_all {
        apply_deformed_geometry_with(
            k,
            &mut out,
            &mapped_vertices,
            mapped_curves,
            mapped_surfaces,
            &selected_faces,
            Some((&kept_pcurves, &project_faces)),
        )?;
    } else {
        apply_deformed_geometry(k, &mut out, &mapped_vertices, mapped_curves, mapped_surfaces, &selected_faces)?;
        for (eu, c) in kept_pcurves {
            eu1::set_uv_trim_curve(&mut out, eu, eu1::UvTrimCurveArg::New(Box::new(c)), 0.0, true, None)?;
        }
    }
    phase("apply geometry");

    // 5. Certify every rebuilt trim curve and vertex gap against the construction bound and
    //    raise local tolerances strictly to the proved, enclosed gaps.
    certify_and_update_tolerances(
        k,
        &mut out,
        &selected_faces,
        &surface_bounds,
        &edge_bounds,
        options.tolerance,
        map.as_sync().is_some(),
    )?;
    phase("trim gaps");

    out.refresh_cached_topology();

    if diag() {
        for &f in &selected_faces {
            let loops = crate::topology::face::p2::loops(&out, f, false, None)?;
            for l in loops {
                let Some(lu) = out.loop_(l)?.loopuse else { continue };
                for eu in crate::topology::loopuse::edgeuses(&out, lu, None, None)? {
                    let e = out.edgeuse(eu)?.edge;
                    if let (Some(c), _) = eu1::uv_trim_curve(&out, eu)? {
                        let iv = c.natural_interval();
                        let a = c.evaluate_point(k, iv.min())?;
                        let b = c.evaluate_point(k, iv.max())?;
                        let m = c.evaluate_point(k, 0.5 * (iv.min() + iv.max()))?;
                        eprintln!(
                            "[diag] face {f:?} loop {l:?} eu {eu:?} edge {e:?}: uv ({:.4},{:.4}) -> ({:.4},{:.4}) -> ({:.4},{:.4})",
                            a.x, a.y, m.x, m.y, b.x, b.y
                        );
                    } else {
                        eprintln!("[diag] face {f:?} loop {l:?} eu {eu:?} edge {e:?}: no uv curve");
                    }
                }
            }
        }
    }
    if was_closed_solid {
        match validation::volume_sign(k, &mut out)? {
            VolumeSign::Positive(_) => {}
            sign @ (VolumeSign::Negative(_) | VolumeSign::Undecided(_)) => {
                if diag() {
                    eprintln!("[diag] volume sign: {}", format!("{sign:?}").chars().take(400).collect::<String>());
                }
                return Err(SolidError::invalid_input(
                    OP,
                    "deformed solid collapsed or inverted",
                ));
            }
        }
    }

    Ok(out)
}

fn is_closed_solid(b: &Brep) -> Result<bool> {
    is_manifold_solid(b)
}

fn is_identity_matrix(m: &[[f64; 4]; 4]) -> bool {
    let id = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    m.iter()
        .flatten()
        .zip(id.iter().flatten())
        .all(|(a, b)| (a - b).abs() <= 1e-14)
}

/// Enclose all faces and vertices of `brep` in an outward-rounded 3D box.
fn body_enclosing_box(k: &Kernel, brep: &Brep) -> Result<Option<Box3>> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut any = false;
    for v in brep_vertices(brep, None)? {
        let p = brep.vertex(v)?.point;
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return Ok(None);
        }
        lo[0] = lo[0].min(p.x);
        lo[1] = lo[1].min(p.y);
        lo[2] = lo[2].min(p.z);
        hi[0] = hi[0].max(p.x);
        hi[1] = hi[1].max(p.y);
        hi[2] = hi[2].max(p.z);
        any = true;
    }
    for f in brep_faces(brep, None)? {
        let face = brep.face(f)?;
        let Some(surf) = face.surface.as_ref() else {
            continue;
        };
        let dom = face.uv_domain;
        let Some(jet) = surface_jet_ivl(
            k,
            surf,
            Ivl::new(dom.u_min(), dom.u_max()),
            Ivl::new(dom.v_min(), dom.v_max()),
            0,
        )?
        else {
            return Ok(None);
        };
        lo[0] = lo[0].min(jet.p.x.lo);
        lo[1] = lo[1].min(jet.p.y.lo);
        lo[2] = lo[2].min(jet.p.z.lo);
        hi[0] = hi[0].max(jet.p.x.hi);
        hi[1] = hi[1].max(jet.p.y.hi);
        hi[2] = hi[2].max(jet.p.z.hi);
        any = true;
    }
    if !any || !lo.iter().chain(&hi).all(|x| x.is_finite()) {
        return Ok(None);
    }
    Ok(Some([(lo[0], hi[0]), (lo[1], hi[1]), (lo[2], hi[2])]))
}

fn face_edges(b: &Brep, f: FaceId) -> Result<Vec<EdgeId>> {
    let mut out = Vec::new();
    let loops = crate::topology::face::p2::loops(b, f, false, None)?;
    for l in loops {
        let Some(lu) = b.loop_(l)?.loopuse else {
            continue;
        };
        let eus = crate::topology::loopuse::edgeuses(b, lu, None, None)?;
        for eu in eus {
            if let Some(e) = b.edgeuse(eu)?.edge {
                out.push(e);
            }
        }
    }
    Ok(out)
}

/// Prove via rounded interval enclosures that `|Φ(C(t)) - C(t)| <= tol` for every `t` on
/// shared boundary edge `e`. Refuses if the map cannot enclose the edge or if the bound
/// exceeds `tol`.
fn check_boundary_edge_fixed(
    k: &Kernel,
    b: &Brep,
    e: EdgeId,
    map: &dyn SpaceMap,
    tol: f64,
) -> Result<()> {
    let Some(curve) = topo_edge::curve(b, e)? else {
        return Ok(());
    };
    let iv = topo_edge::interval(b, e)?;
    let (t0, t1) = (iv.min(), iv.max());
    if !(t0.is_finite() && t1.is_finite() && t1 > t0) {
        return Err(SolidError::invalid_input(
            OP,
            "shared boundary edge has a degenerate interval",
        ));
    }

    let mut work: Vec<(f64, f64, usize)> = vec![(t0, t1, 0)];
    let mut inspected: usize = 0;
    while let Some((ta, tb, depth)) = work.pop() {
        inspected += 1;
        if inspected > MAX_CERT_CURVE_SPANS {
            return Err(SolidError::invalid_input(
                OP,
                "selected faces cannot deform independently: could not certify shared boundary edge stays fixed within tolerance",
            ));
        }

        let tm = 0.5 * (ta + tb);
        let Some((pm, _)) = curve_jet_ivl(curve, Ivl::from(tm), 0)? else {
            return Err(SolidError::invalid_input(
                OP,
                "selected faces cannot deform independently: shared boundary edge cannot be enclosed",
            ));
        };
        let pm_box = [(pm.x.lo, pm.x.hi), (pm.y.lo, pm.y.hi), (pm.z.lo, pm.z.hi)];
        let Some(q_mid_box) = map.enclose_box(k, pm_box)? else {
            return Err(SolidError::invalid_input(
                OP,
                "selected faces cannot deform independently: deformation map cannot enclose shared boundary edge",
            ));
        };
        let qm = box_to_v3(q_mid_box);
        let disp_mid = v3_sub(qm, pm);
        // Fast lower bound: if even the midpoint displacement is proved above `tol`, reject immediately.
        let mid_lo = v3_norm_lower(disp_mid);
        if mid_lo > tol {
            return Err(SolidError::invalid_input(
                OP,
                "selected faces cannot deform independently: shared boundary edges move off unselected adjacent faces",
            ));
        }

        let Some((p_span, dp_span)) = curve_jet_ivl(curve, Ivl::new(ta, tb), 1)? else {
            return Err(SolidError::invalid_input(
                OP,
                "selected faces cannot deform independently: shared boundary edge cannot be enclosed",
            ));
        };
        let p_box = [
            (p_span.x.lo, p_span.x.hi),
            (p_span.y.lo, p_span.y.hi),
            (p_span.z.lo, p_span.z.hi),
        ];
        let bound = if let Some((jac, slack)) = map.enclose_jet(k, p_box)? {
            // G(t) = Φ(C(t)) - C(t) ∈ G(tm) + (J - I) · C'(I) · (I - tm) + slack
            let dt = Ivl::new(ta, tb) - Ivl::from(tm);
            let j_minus_i = jac_sub_identity(jac);
            let slope = mat_mul_v3(j_minus_i, dp_span);
            let total = v3_add(v3_add(disp_mid, v3_scale(slope, dt)), box_to_v3(slack));
            v3_norm_upper(total)
        } else {
            f64::INFINITY
        };

        if bound <= tol {
            continue;
        }
        if depth >= MAX_CERT_DEPTH {
            return Err(SolidError::invalid_input(
                OP,
                "selected faces cannot deform independently: shared boundary edges move off unselected adjacent faces",
            ));
        }
        work.push((ta, tm, depth + 1));
        work.push((tm, tb, depth + 1));
    }
    Ok(())
}

fn face_uv_domain(k: &Kernel, b: &mut Brep, f: FaceId) -> Result<Extent2d> {
    let domain = calculate_uv_domain_from_uv_trim_curves(k, b, f, true, false, false)?.domain;
    let du = domain.u_max() - domain.u_min();
    let dv = domain.v_max() - domain.v_min();
    if du.is_finite() && dv.is_finite() && du > 1e-12 && dv > 1e-12 {
        return Ok(domain);
    }
    let surface = b
        .face(f)?
        .surface
        .as_ref()
        .ok_or_else(|| SolidError::invalid_input(OP, "face surface"))?;
    surface.natural_uv_domain_with_nurb(k)
}

fn refit_surface(
    k: &Kernel,
    surface: &Surface,
    domain: &Extent2d,
    map: &dyn SpaceMap,
    tol: f64,
) -> Result<(Surface, f64)> {
    let u0 = domain.u_min();
    let u1 = domain.u_max();
    let v0 = domain.v_min();
    let v1 = domain.v_max();

    // Prototype (lattice-deform): fit span by span between the source surface's C¹-or-less
    // knot lines, so a source that is only C¹ in its parameters (the rational arcs of an
    // analytic cylinder, sphere or torus) does not limit the cubic fit to O(h²) convergence.
    // `SC_DEFORM_SPANS=0` restores the single-span fit.
    if std::env::var("SC_DEFORM_SPANS").map_or(true, |v| v != "0") {
        return refit_surface_spans(k, surface, domain, map, tol);
    }

    let mut nu: usize = 5;
    let mut nv: usize = 5;

    loop {
        let us = uniform_params(u0, u1, nu);
        let vs = uniform_params(v0, v1, nv);
        let mut grid: Vec<Vec<Vec3>> = Vec::new();
        for &u in &us {
            let mut row = Vec::new();
            for &v in &vs {
                let p = surface.evaluate_point(k, Point2::new(u, v))?;
                row.push(map.map_point(k, p)?);
            }
            grid.push(row);
        }

        let deg_u = 3usize.min(nu.saturating_sub(1));
        let deg_v = 3usize.min(nv.saturating_sub(1));
        let knu_vec = interp_knot_vector(&us, deg_u)?;
        let knv_vec = interp_knot_vector(&vs, deg_v)?;
        let knu = KnotVector::from_slice(&knu_vec)?;
        let knv = KnotVector::from_slice(&knv_vec)?;
        let nurb = interp_given_knots(&grid, &us, &vs, &knu, &knv, deg_u, deg_v)?;
        let bsurf = BSplineSurface::from_nurb(nurb, false);
        let candidate = Surface::new(SurfaceKind::BSpline(bsurf));

        if diag() {
            // Sampled fit error, 8 samples per grid cell and direction: max and where.
            let n = (nu - 1) * 8;
            let m = (nv - 1) * 8;
            let (mut worst, mut at) = (0.0_f64, (0.0, 0.0));
            let mut interior = 0.0_f64;
            let mut hist = [0usize; 4]; // cells by error band: <tol/4, <tol, <4 tol, >=4 tol
            for i in 0..=n {
                for j in 0..=m {
                    let u = u0 + (u1 - u0) * i as f64 / n as f64;
                    let v = v0 + (v1 - v0) * j as f64 / m as f64;
                    let q = map.map_point(k, surface.evaluate_point(k, Point2::new(u, v))?)?;
                    let f = candidate.evaluate_point(k, Point2::new(u, v))?;
                    let d = q.distance(f);
                    let band = if d < tol / 4.0 { 0 } else if d < tol { 1 } else if d < 4.0 * tol { 2 } else { 3 };
                    hist[band] += 1;
                    // Interior: away from the first and last grid cell in both directions.
                    if i >= 8 && i <= n - 8 && j >= 8 && j <= m - 8 {
                        interior = interior.max(d);
                    }
                    if d > worst {
                        worst = d;
                        at = (u, v);
                    }
                }
            }
            eprintln!(
                "[diag]   sampled fit error max {worst:.3e} at (u {:.3}, v {:.3}), interior max {interior:.3e}; samples <tol/4 {} <tol {} <4tol {} >=4tol {}",
                at.0, at.1, hist[0], hist[1], hist[2], hist[3]
            );
        }
        let outcome = certify_surface_fit(k, surface, &candidate, &us, &vs, map, tol)?;
        if diag() {
            let kind = format!("{:?}", surface.kind());
            let kind: String = kind.split(['(', ' ', '{']).next().unwrap_or("?").into();
            let o = match &outcome {
                CertOutcome::Certified(b) => format!("certified bound {b:.3e}"),
                CertOutcome::NeedsRefine { .. } | CertOutcome::FailedCells(_) => "needs refine".into(),
                CertOutcome::Uncertifiable => "UNCERTIFIABLE".into(),
            };
            eprintln!(
                "[diag] refit_surface {kind} u[{u0:.4},{u1:.4}] v[{v0:.4},{v1:.4}] grid {nu}x{nv} tol {tol:.1e}: {o}"
            );
        }
        match outcome {
            CertOutcome::Certified(bound) => return Ok((candidate, bound)),
            CertOutcome::NeedsRefine { .. } | CertOutcome::FailedCells(_) => {
                let (refine_u, refine_v) = match outcome {
                    CertOutcome::NeedsRefine { refine_u, refine_v } => (refine_u, refine_v),
                    _ => (true, true),
                };
                let next_u = if refine_u && nu < MAX_SAMPLES {
                    (nu.saturating_sub(1) * 2 + 1).min(MAX_SAMPLES)
                } else {
                    nu
                };
                let next_v = if refine_v && nv < MAX_SAMPLES {
                    (nv.saturating_sub(1) * 2 + 1).min(MAX_SAMPLES)
                } else {
                    nv
                };
                if next_u == nu && next_v == nv {
                    return Err(SolidError::invalid_input(
                        OP,
                        "surface deformation fit exceeded sample budget before reaching certified tolerance",
                    ));
                }
                nu = next_u;
                nv = next_v;
            }
            CertOutcome::Uncertifiable => {
                return Err(SolidError::invalid_input(
                    OP,
                    "surface deformation fit could not be certified over its UV cells",
                ));
            }
        }
    }
}

/// Most samples in one span of [`refit_surface_spans`], per direction.
const MAX_SPAN_SAMPLES: usize = 257;
/// Prototype (lattice-deform): most samples per direction for [`refit_surface_spans`], all spans
/// together. Spans are doubled one by one where they fail, so this is rarely all used.
const MAX_SURFACE_SAMPLES: usize = 1025;
/// Prototype (lattice-deform): the span-wise edge curve fit's own budget. An edge with many
/// spans (a round along a long B-spline outline: 20+) runs out of `MAX_SPAN_SAMPLES` at a few
/// samples per span; a curve's dense solve stays cheap at this size.
const MAX_CURVE_SPAN_SAMPLES: usize = 1025;

/// The source surface's interior knot values in `(lo, hi)` where it is at most C¹ (knot
/// multiplicity at least degree − 1), per direction. Empty for a plane or a smooth source.
fn source_breaks(k: &Kernel, surface: &Surface, dom: &Extent2d) -> Result<(Vec<f64>, Vec<f64>)> {
    let Some(PreparedSurface::Nurbs { nurbs, .. }) = PreparedSurface::of(k, surface)? else {
        return Ok((Vec::new(), Vec::new()));
    };
    let breaks = |knots: &[f64], p: usize, lo: f64, hi: f64| -> Vec<f64> {
        let eps = 1e-9 * (hi - lo).abs().max(1.0);
        let mut out: Vec<f64> = Vec::new();
        let mut i = 0;
        while i < knots.len() {
            let x = knots[i];
            let mut mult = 1;
            while i + mult < knots.len() && (knots[i + mult] - x).abs() <= 1e-12 {
                mult += 1;
            }
            if x > lo + eps && x < hi - eps && mult + 1 >= p {
                out.push(x);
            }
            i += mult;
        }
        if out.len() > 32 {
            Vec::new()
        } else {
            out
        }
    };
    Ok((
        breaks(&nurbs.u, nurbs.p, dom.u_min(), dom.u_max()),
        breaks(&nurbs.v, nurbs.q, dom.v_min(), dom.v_max()),
    ))
}

/// Parameters and cubic knot vector for interpolation span by span: `per` intervals in each
/// span between consecutive breakpoints and a double knot (a C¹ joint, as smooth as the
/// source's parameterization there) at each interior breakpoint. A C⁰ joint (triple knot) is
/// refused by `check_brep` ("Bad Surf Discontinuity"). Points = control points = `spans·per+1`.
fn span_params_knots(b: &[f64], per: usize) -> (Vec<f64>, Vec<f64>) {
    span_params_knots_each(b, &vec![per; b.len() - 1])
}

/// [`span_params_knots`] with its own sample count per span (each at least 3).
fn span_params_knots_each(b: &[f64], pers: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let m = b.len() - 1;
    let mut params = Vec::with_capacity(pers.iter().sum::<usize>() + 1);
    let mut knots = vec![b[0]; 4];
    for i in 0..m {
        let per = pers[i];
        let (a, c) = (b[i], b[i + 1]);
        for j in 0..per {
            params.push(if j == 0 { a } else { a + (c - a) * (j as f64 / per as f64) });
        }
        // Span 0: not-a-knot at both ends (k-3 interior knots); later spans one more (k-2),
        // paying for the double knot at their left joint, so points = control points.
        let first = if i == 0 { 2 } else { 1 };
        for j in first..per.saturating_sub(1) {
            knots.push(a + (c - a) * (j as f64 / per as f64));
        }
        if i + 1 < m {
            knots.extend([c, c]);
        }
    }
    params.push(b[m]);
    knots.extend([b[m]; 4]);
    (params, knots)
}

/// Row of all cubic-or-other B-spline basis values at `t` (NURBS Book A2.1/A2.2), length `ncp`.
fn basis_row(knots: &[f64], p: usize, t: f64, ncp: usize) -> Vec<f64> {
    let mut span = p;
    if t >= knots[ncp] {
        span = ncp - 1;
    } else {
        while span + 1 < ncp && knots[span + 1] <= t {
            span += 1;
        }
    }
    let mut n = vec![0.0; p + 1];
    let mut left = vec![0.0; p + 1];
    let mut right = vec![0.0; p + 1];
    n[0] = 1.0;
    for j in 1..=p {
        left[j] = t - knots[span + 1 - j];
        right[j] = knots[span + j] - t;
        let mut saved = 0.0;
        for r in 0..j {
            let den = right[r + 1] + left[j - r];
            let temp = if den == 0.0 { 0.0 } else { n[r] / den };
            n[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        n[j] = saved;
    }
    let mut row = vec![0.0; ncp];
    for (r, &v) in n.iter().enumerate() {
        row[span - p + r] = v;
    }
    row
}

/// Solves `a · x = b` for several right-hand sides by Gaussian elimination with partial
/// pivoting; `None` when singular (Schoenberg-Whitney violated).
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<[f64; 3]>) -> Option<Vec<[f64; 3]>> {
    let n = a.len();
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        for r in col + 1..n {
            let f = a[r][col] / a[col][col];
            if f == 0.0 {
                continue;
            }
            for c in col..n {
                a[r][c] -= f * a[col][c];
            }
            for d in 0..3 {
                b[r][d] -= f * b[col][d];
            }
        }
    }
    for r in (0..n).rev() {
        for c in r + 1..n {
            for d in 0..3 {
                b[r][d] -= a[r][c] * b[c][d];
            }
        }
        for d in 0..3 {
            b[r][d] /= a[r][r];
        }
    }
    Some(b)
}

/// Solves `a · x = b` for many right-hand sides at once (rows of `b`), one elimination with
/// partial pivoting; `None` when singular.
fn solve_dense_rows(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    let w = b.first().map_or(0, Vec::len);
    for col in 0..n {
        let piv = (col..n).max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))?;
        if a[piv][col].abs() < 1e-14 {
            return None;
        }
        a.swap(col, piv);
        b.swap(col, piv);
        let (top, rest) = a.split_at_mut(col + 1);
        let (btop, brest) = b.split_at_mut(col + 1);
        let (prow, pb) = (&top[col], &btop[col]);
        for (row, brow) in rest.iter_mut().zip(brest.iter_mut()) {
            let f = row[col] / prow[col];
            if f == 0.0 {
                continue;
            }
            for c in col..n {
                row[c] -= f * prow[c];
            }
            for d in 0..w {
                brow[d] -= f * pb[d];
            }
        }
    }
    for r in (0..n).rev() {
        for c in r + 1..n {
            let f = a[r][c];
            if f == 0.0 {
                continue;
            }
            let (head, tail) = b.split_at_mut(c);
            let bc = &tail[0];
            for d in 0..w {
                head[r][d] -= f * bc[d];
            }
        }
        let piv = a[r][r];
        for d in 0..w {
            b[r][d] /= piv;
        }
    }
    Some(b)
}

/// Bicubic interpolation of `grid` at `us × vs` with the given (possibly multiple-knot) knot
/// vectors, by dense collocation (the kernel's banded routine accepts simple knots only).
fn interp_dense(
    grid: &[Vec<Vec3>],
    us: &[f64],
    vs: &[f64],
    knu_vec: Vec<f64>,
    knv_vec: Vec<f64>,
) -> Result<crate::nurbs::srf_basic::Surface> {
    use crate::nurbs::crv_fit::p1::FitPoint;
    let (nu, nv) = (us.len(), vs.len());
    let au: Vec<Vec<f64>> = us.iter().map(|&t| basis_row(&knu_vec, 3, t, nu)).collect();
    let av: Vec<Vec<f64>> = vs.iter().map(|&t| basis_row(&knv_vec, 3, t, nv)).collect();
    let singular = || SolidError::invalid_input(OP, "span-wise interpolation matrix is singular");
    // u direction: all columns in one elimination (row i holds the nv points of grid row i).
    let rhs: Vec<Vec<f64>> = (0..nu).map(|i| grid[i].iter().flat_map(|p| [p.x, p.y, p.z]).collect()).collect();
    let tmp = solve_dense_rows(au, rhs).ok_or_else(singular)?;
    // v direction: the transposed problem, all rows at once (row j holds the nu points).
    let rhs: Vec<Vec<f64>> = (0..nv).map(|j| (0..nu).flat_map(|i| [tmp[i][3 * j], tmp[i][3 * j + 1], tmp[i][3 * j + 2]]).collect()).collect();
    let x = solve_dense_rows(av, rhs).ok_or_else(singular)?;
    let mut pts: Vec<Vec<Vec3>> =
        (0..nu).map(|i| (0..nv).map(|j| Vec3::new(x[j][3 * i], x[j][3 * i + 1], x[j][3 * i + 2])).collect()).collect();
    // Prototype (lattice-deform): a boundary the samples collapse to one point (a pole: a wing tip,
    // a nose) gets exactly one control point along it. Interpolation leaves its row a rounding
    // apart, which the kernel's check refuses ("Bad Surf Pole Approximation") and which can fold
    // the net beside it. The surface moves by at most the spread, under 1e-6 mm; certified after.
    const POLE_SPREAD: f64 = 1e-6;
    let collapse = |line: &[Vec3]| -> Option<Vec3> {
        let n = line.len() as f64;
        let c = line.iter().fold(Vec3::new(0.0, 0.0, 0.0), |a, p| a + *p) * (1.0 / n);
        line.iter().all(|p| (*p - c).length() <= POLE_SPREAD).then_some(c)
    };
    for (gi, ci) in [(0, 0), (nu - 1, nu - 1)] {
        if let Some(c) = collapse(&grid[gi]) {
            pts[ci].iter_mut().for_each(|p| *p = c);
        }
    }
    for (gj, cj) in [(0, 0), (nv - 1, nv - 1)] {
        let col: Vec<Vec3> = grid.iter().map(|r| r[gj]).collect();
        if let Some(c) = collapse(&col) {
            pts.iter_mut().for_each(|r| r[cj] = c);
        }
    }
    let net = pts.into_iter().map(|r| r.into_iter().map(|p| p.to_cpoint()).collect()).collect();
    crate::nurbs::srf_basic::Surface::new(net, 3, 3, knu_vec, knv_vec)
}

/// [`refit_surface`] span by span (see `source_breaks`), with per-span doubling. Prototype
/// (lattice-deform): only the spans holding a failing cell are doubled, and only in the direction
/// that is short of samples there: the error midway between two samples along a sample line of
/// the other direction is the error of that direction's spacing alone (the fit interpolates
/// every sample). Where neither midway error is large (the miss is between both lines), both.
fn refit_surface_spans(
    k: &Kernel,
    surface: &Surface,
    domain: &Extent2d,
    map: &dyn SpaceMap,
    tol: f64,
) -> Result<(Surface, f64)> {
    let (iu, iv) = source_breaks(k, surface, domain)?;
    let bu: Vec<f64> = std::iter::once(domain.u_min()).chain(iu).chain([domain.u_max()]).collect();
    let bv: Vec<f64> = std::iter::once(domain.v_min()).chain(iv).chain([domain.v_max()]).collect();
    let (mu, mv) = (bu.len() - 1, bv.len() - 1);
    // Start near the single-span fit's 5 samples, at least 3 intervals (a cubic) per span.
    let mut pu = vec![4usize.div_ceil(mu).max(3); mu];
    let mut pv = vec![4usize.div_ceil(mv).max(3); mv];
    let span_of = |b: &[f64], x: f64| b.windows(2).position(|w| x < w[1]).unwrap_or(b.len() - 2);
    // A span may double while it stays within its own budget, its direction's, and the grid's
    // (the certifier's cell cap: as many cells as the old uniform 257 × 257 grid).
    let budget = |pers: &[usize], i: usize, other: usize| {
        let n = pers.iter().sum::<usize>() + pers[i];
        pers[i] * 2 <= MAX_SPAN_SAMPLES - 1 && n < MAX_SURFACE_SAMPLES && (n + 1) * (other + 1) <= MAX_SPAN_SAMPLES * MAX_SPAN_SAMPLES
    };
    loop {
        let (us, knu_vec) = span_params_knots_each(&bu, &pu);
        let (vs, knv_vec) = span_params_knots_each(&bv, &pv);
        let mut grid: Vec<Vec<Vec3>> = Vec::with_capacity(us.len());
        for &u in &us {
            let mut row = Vec::with_capacity(vs.len());
            for &v in &vs {
                let p = surface.evaluate_point(k, Point2::new(u, v))?;
                row.push(map.map_point(k, p)?);
            }
            grid.push(row);
        }
        let nurb = interp_dense(&grid, &us, &vs, knu_vec, knv_vec)?;
        let candidate = Surface::new(SurfaceKind::BSpline(BSplineSurface::from_nurb(nurb, false)));
        let outcome = certify_surface_fit(k, surface, &candidate, &us, &vs, map, tol)?;
        if diag() {
            let o = match &outcome {
                CertOutcome::Certified(b) => format!("certified bound {b:.3e}"),
                CertOutcome::NeedsRefine { .. } => "needs refine".into(),
                CertOutcome::FailedCells(c) => format!("{} failing cell(s)", c.len()),
                CertOutcome::Uncertifiable => "UNCERTIFIABLE".into(),
            };
            eprintln!(
                "[diag] refit_surface_spans spans {mu}x{mv} per-span u{pu:?} v{pv:?} grid {}x{} tol {tol:.1e}: {o}",
                us.len(),
                vs.len()
            );
        }
        // Spans to double, per direction.
        let (mut su, mut sv) = (vec![false; mu], vec![false; mv]);
        match outcome {
            CertOutcome::Certified(bound) => return Ok((candidate, bound)),
            CertOutcome::NeedsRefine { refine_u, refine_v } => {
                su.fill(refine_u);
                sv.fill(refine_v);
            }
            CertOutcome::FailedCells(cells) => {
                let err_at = |u: f64, v: f64| -> Result<f64> {
                    let want = map.map_point(k, surface.evaluate_point(k, Point2::new(u, v))?)?;
                    let got = candidate.evaluate_point(k, Point2::new(u, v))?;
                    Ok((got - want).length())
                };
                let bracket = |s: &[f64], x: f64| {
                    let i = s.windows(2).position(|w| x <= w[1]).unwrap_or(s.len() - 2);
                    (s[i], s[i + 1])
                };
                // At most a few cells per span pair are probed: the verdict is per span anyway.
                let mut probed = vec![0u8; mu * mv];
                for [ua, ub, va, vb] in cells {
                    let (um, vm) = (0.5 * (ua + ub), 0.5 * (va + vb));
                    let pair = span_of(&bu, um) * mv + span_of(&bv, vm);
                    if probed[pair] >= 8 {
                        continue;
                    }
                    probed[pair] += 1;
                    let (u0, u1) = bracket(&us, um);
                    let (v0, v1) = bracket(&vs, vm);
                    let mu_ = 0.5 * (u0 + u1);
                    let mv_ = 0.5 * (v0 + v1);
                    let e_u = err_at(mu_, v0)?.max(err_at(mu_, v1)?);
                    let e_v = err_at(u0, mv_)?.max(err_at(u1, mv_)?);
                    let (iu_, iv_) = (span_of(&bu, um), span_of(&bv, vm));
                    let big = 0.25 * tol;
                    if diag() && probed[pair] == 1 {
                        eprintln!("[diag]   failing cell u[{ua:.4},{ub:.4}] v[{va:.4},{vb:.4}]: midway err along u {e_u:.2e}, along v {e_v:.2e}");
                    }
                    match (e_u > big, e_v > big) {
                        (true, false) => su[iu_] = true,
                        (false, true) => sv[iv_] = true,
                        _ => {
                            su[iu_] = true;
                            sv[iv_] = true;
                        }
                    }
                }
            }
            CertOutcome::Uncertifiable => {
                return Err(SolidError::invalid_input(
                    OP,
                    "surface deformation fit could not be certified over its UV cells",
                ));
            }
        }
        let mut grew = false;
        for i in 0..mu {
            if su[i] && budget(&pu, i, pv.iter().sum()) {
                pu[i] *= 2;
                grew = true;
            }
        }
        for i in 0..mv {
            if sv[i] && budget(&pv, i, pu.iter().sum()) {
                pv[i] *= 2;
                grew = true;
            }
        }
        if !grew {
            return Err(SolidError::invalid_input(
                OP,
                "surface deformation fit exceeded sample budget before reaching certified tolerance",
            ));
        }
    }
}

/// Prototype (lattice-deform): a procedural blend `S` prepared as its certified net `N`, and
/// what that costs: `|Φ(S) − Φ(N)| ≤ L·b`, with `b` the net's bound and `L` an upper bound of
/// `‖J_Φ‖₂` over the net's control hull grown by `b` (it holds `S` and `N` and is convex, so
/// the segment between them stays inside). `‖J‖₂ ≤ √(‖J‖₁‖J‖∞)` of the entrywise magnitudes.
fn blend_net_cost<'a>(
    k: &Kernel,
    orig: &'a Surface,
    map: &dyn SpaceMap,
) -> Result<Option<(PreparedSurface<'a>, f64)>> {
    let Some((prep, b)) = PreparedSurface::of_blend_net(k, orig)? else {
        return Ok(None);
    };
    let SurfaceKind::ProceduralBlend(pb) = orig.kind_with_nurb(k)? else {
        return Ok(None);
    };
    let Some(nurb) = pb.net().gw_nurb() else {
        return Ok(None);
    };
    let mut bx: Box3 = [(f64::INFINITY, f64::NEG_INFINITY); 3];
    for row in nurb.rows() {
        for q in row {
            let w = if q.w == crate::nurbs::math::NOW { 1.0 } else { q.w };
            if !(w > 0.0) {
                return Ok(None);
            }
            for (d, c) in [q.x / w, q.y / w, q.z / w].into_iter().enumerate() {
                bx[d].0 = bx[d].0.min(c);
                bx[d].1 = bx[d].1.max(c);
            }
        }
    }
    let grow = 2.0 * b + 1e-9 * bx.iter().map(|(l, h)| l.abs().max(h.abs())).fold(1.0, f64::max);
    for d in &mut bx {
        *d = (d.0 - grow, d.1 + grow);
    }
    let Some((jac, _)) = map.enclose_jet(k, bx)? else {
        return Ok(None);
    };
    let mag = |r: usize, c: usize| jac[r][c].0.abs().max(jac[r][c].1.abs());
    let n_inf = (0..3).map(|r| (0..3).map(|c| mag(r, c)).sum::<f64>()).fold(0.0, f64::max);
    let n_one = (0..3).map(|c| (0..3).map(|r| mag(r, c)).sum::<f64>()).fold(0.0, f64::max);
    let l = round_up((n_inf * n_one).sqrt() * (1.0 + 1e-12));
    let cost = round_up(l * b);
    if diag() {
        eprintln!("[diag]   blend: net bound {b:.3e}, L {l:.4} -> cost {cost:.3e}");
    }
    Ok(Some((prep, cost)))
}

enum CertOutcome {
    Certified(f64),
    NeedsRefine { refine_u: bool, refine_v: bool },
    /// Prototype (lattice-deform): the surface cells (u0, u1, v0, v1) whose error is real or whose
    /// bound stayed loose at the deepest split, at most `MAX_FAIL_CELLS` of them.
    FailedCells(Vec<[f64; 4]>),
    Uncertifiable,
}

/// Most failing cells [`certify_surface_fit`] collects before it stops.
const MAX_FAIL_CELLS: usize = 4096;

/// Certify `|fitted(u, v) - Φ(orig(u, v))| <= tol` across every UV cell of `us × vs`
/// using rounded-interval Mean-Value Form enclosures.
fn certify_surface_fit(
    k: &Kernel,
    orig: &Surface,
    fitted: &Surface,
    us: &[f64],
    vs: &[f64],
    map: &dyn SpaceMap,
    tol_full: f64,
) -> Result<CertOutcome> {
    // `extra`: what certifying against a stand-in for the source costs (see `blend_net_cost`).
    let (orig_prep, extra) = match PreparedSurface::of(k, orig)? {
        Some(p) => (p, 0.0),
        None => match blend_net_cost(k, orig, map)? {
            Some(pe) => pe,
            None => {
                if diag() {
                    eprintln!("[diag]   source surface has no PreparedSurface (definition bound or procedural)");
                }
                return Ok(CertOutcome::Uncertifiable);
            }
        },
    };
    let tol = tol_full - extra;
    if !(tol > 0.0) {
        if diag() {
            eprintln!("[diag]   blend net cost {extra:.3e} uses up the tolerance {tol_full:.3e}");
        }
        return Ok(CertOutcome::Uncertifiable);
    }
    let Some(fit_prep) = PreparedSurface::of(k, fitted)? else {
        return Ok(CertOutcome::Uncertifiable);
    };
    if diag() {
        if let PreparedSurface::Nurbs { form_slack, nurbs, .. } = &orig_prep {
            let distinct = |k: &[f64]| {
                let mut d: Vec<f64> = Vec::new();
                for &x in k {
                    if d.last().is_none_or(|&l| (x - l).abs() > 1e-12) {
                        d.push(x);
                    }
                }
                d.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",")
            };
            eprintln!(
                "[diag]   source form_slack {form_slack:.3e}; degree {}x{}; u knots [{}]; v knots [{}]",
                nurbs.p,
                nurbs.q,
                distinct(&nurbs.u),
                distinct(&nurbs.v)
            );
        }
    }
    let mut d_max_depth_fail = 0usize;
    let mut d_best_failing = f64::INFINITY;
    let mut d_worst_mid_err = 0.0_f64;
    let mut d_worst_first = 0.0_f64;
    let mut d_worst_second = 0.0_f64;
    let mut d_split_depth = [0usize; 12];
    let mut d_split_v = [0usize; 10];
    let mut d_split_u = [0usize; 8];
    let mut d_split_why = [0usize; 3]; // [first finite & second inf, both finite, first inf]
    let mut d_sample: Vec<String> = Vec::new();
    let (d_u0, d_u1) = (us[0], us[us.len() - 1]);
    let (d_v0, d_v1) = (vs[0], vs[vs.len() - 1]);
    let mut work: Vec<(f64, f64, f64, f64, usize)> = Vec::new();
    for pu in us.windows(2) {
        let &[ua, ub] = pu else { continue };
        for pv in vs.windows(2) {
            let &[va, vb] = pv else { continue };
            work.push((ua, ub, va, vb, 0));
        }
    }

    let mut worst = 0.0_f64;
    let mut inspected: usize = 0;
    let mut any_uncertified = false;
    let mut fails: Vec<[f64; 4]> = Vec::new();

    while let Some((ua, ub, va, vb, depth)) = work.pop() {
        k.check_cancelled(OP)?;
        inspected += 1;
        if inspected > max_cells() {
            any_uncertified = true;
            break;
        }

        let um = 0.5 * (ua + ub);
        let vm = 0.5 * (va + vb);

        let Some(orig_mid) = orig_prep.jet_ivl(Ivl::from(um), Ivl::from(vm), 0)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let Some(fit_mid) = fit_prep.jet_ivl(Ivl::from(um), Ivl::from(vm), 0)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let p_mid_box = [
            (orig_mid.p.x.lo, orig_mid.p.x.hi),
            (orig_mid.p.y.lo, orig_mid.p.y.hi),
            (orig_mid.p.z.lo, orig_mid.p.z.hi),
        ];
        let Some(phi_mid_box) = map.enclose_box(k, p_mid_box)? else {
            if depth < MAX_CERT_DEPTH {
                push_quarters(&mut work, ua, ub, va, vb, um, vm, depth);
                continue;
            }
            return Ok(CertOutcome::Uncertifiable);
        };
        let err_mid = v3_sub(fit_mid.p, box_to_v3(phi_mid_box));
        if diag() {
            d_worst_mid_err = d_worst_mid_err.max(v3_norm_upper(err_mid));
        }
        // If even the midpoint error is already proved above `tol`, stop certifying and refine.
        if v3_norm_lower(err_mid) > tol {
            if diag() {
                eprintln!(
                    "[diag]   REAL FIT ERROR: midpoint error >= {:.3e} at depth {depth} cell u[{ua:.4},{ub:.4}] v[{va:.4},{vb:.4}]",
                    v3_norm_lower(err_mid)
                );
            }
            fails.push([ua, ub, va, vb]);
            if fails.len() >= MAX_FAIL_CELLS {
                break;
            }
            continue;
        }

        let u_ivl = Ivl::new(ua, ub);
        let v_ivl = Ivl::new(va, vb);
        let Some(orig_cell) = orig_prep.jet_ivl(u_ivl, v_ivl, 1)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let Some(fit_cell) = fit_prep.jet_ivl(u_ivl, v_ivl, 1)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let cell_box = centred_cell_box(
            orig_mid.p,
            orig_cell.p,
            orig_cell.su,
            orig_cell.sv,
            u_ivl - Ivl::from(um),
            v_ivl - Ivl::from(vm),
        );

        let first_order = if let Some((jac, slack)) = map.enclose_jet(k, cell_box)? {
            let du = u_ivl - Ivl::from(um);
            let dv = v_ivl - Ivl::from(vm);
            let dphi_du = mat_mul_v3(jac, orig_cell.su);
            let dphi_dv = mat_mul_v3(jac, orig_cell.sv);
            let rem_u = v3_scale(v3_sub(fit_cell.su, dphi_du), du);
            let rem_v = v3_scale(v3_sub(fit_cell.sv, dphi_dv), dv);
            let total = v3_add(v3_add(err_mid, v3_add(rem_u, rem_v)), box_to_v3(slack));
            v3_norm_upper(total)
        } else {
            f64::INFINITY
        };
        // A cell the first-order bound certifies keeps that bound; only where it fails is
        // the second-order bound tried.
        let second_order = if first_order <= tol {
            f64::INFINITY
        } else {
            surface_cell_taylor_bound(
                k,
                &orig_prep,
                &fit_prep,
                map,
                (um, vm),
                (u_ivl, v_ivl),
                err_mid,
                p_mid_box,
            )?
        };
        let bound = first_order.min(second_order);

        if bound <= tol {
            worst = worst.max(bound);
            continue;
        }
        if depth >= MAX_CERT_DEPTH {
            if diag() {
                d_max_depth_fail += 1;
                d_best_failing = d_best_failing.min(bound);
                d_worst_first = d_worst_first.max(first_order);
                d_worst_second = d_worst_second.max(second_order);
                eprintln!(
                    "[diag]   LOOSE BOUND at max depth: cell u[{ua:.6},{ub:.6}] v[{va:.6},{vb:.6}] mid err <= {:.3e}, 1st-order {first_order:.3e}, 2nd-order {second_order:.3e}",
                    v3_norm_upper(err_mid)
                );
            }
            fails.push([ua, ub, va, vb]);
            if fails.len() >= MAX_FAIL_CELLS {
                break;
            }
            continue;
        }
        if diag() {
            d_split_depth[depth.min(11)] += 1;
            d_split_v[(((vm - d_v0) / (d_v1 - d_v0) * 10.0) as usize).min(9)] += 1;
            d_split_u[(((um - d_u0) / (d_u1 - d_u0) * 8.0) as usize).min(7)] += 1;
            let w = if first_order.is_infinite() { 2 } else if second_order.is_finite() { 1 } else { 0 };
            d_split_why[w] += 1;
            if d_sample.len() < 4 && (vm - d_v0) / (d_v1 - d_v0) > 0.45 && (vm - d_v0) / (d_v1 - d_v0) < 0.6 {
                d_sample.push(format!(
                    "d{depth} u[{ua:.5},{ub:.5}] v[{va:.5},{vb:.5}] mid {:.2e} 1st {first_order:.2e} 2nd {second_order:.2e} |Su| {:.2e} |Sv| {:.2e}",
                    v3_norm_upper(err_mid), v3_norm_upper(orig_cell.su), v3_norm_upper(orig_cell.sv)
                ));
            }
        }
        push_quarters(&mut work, ua, ub, va, vb, um, vm, depth);
    }

    if diag() {
        eprintln!("[diag]   splits by depth {d_split_depth:?}");
        eprintln!("[diag]   splits by v decile {d_split_v:?}  by u octant {d_split_u:?}  why [2nd-inf, both, 1st-inf] {d_split_why:?}");
        for l in &d_sample {
            eprintln!("[diag]   deep split: {l}");
        }
        eprintln!(
            "[diag]   cells inspected {inspected} (cap {}), cap hit {any_uncertified}, worst mid err {d_worst_mid_err:.3e}, max-depth fails {d_max_depth_fail} best {d_best_failing:.3e} 1st {d_worst_first:.3e} 2nd {d_worst_second:.3e}",
            max_cells()
        );
    }
    if any_uncertified {
        return Ok(CertOutcome::NeedsRefine {
            refine_u: true,
            refine_v: true,
        });
    }
    if !fails.is_empty() {
        return Ok(CertOutcome::FailedCells(fails));
    }
    Ok(CertOutcome::Certified(round_up(worst + extra)))
}

/// Second-order (Taylor) bound on `|fitted - Φ∘orig|` over one UV cell, for a map that
/// gives [`SpaceMap::enclose_second_jet`]. With `E = F - Φ∘S` and `m` the cell's middle,
/// `E(cell) ⊂ E(m) + E_u(m) du + E_v(m) dv + ½ E_uu du² + E_uv du dv + ½ E_vv dv²`, where
/// `E_a(m) = F_a(m) - J(S(m)) S_a(m)` and, over the cell, `E_ab = F_ab - (H(S_a, S_b) + J S_ab)`.
/// Its overestimate shrinks with the cube of the cell size (the first-order bound's with the
/// square). `INFINITY` where the map or either surface gives no second-order enclosure.
#[allow(clippy::too_many_arguments)]
fn surface_cell_taylor_bound(
    k: &Kernel,
    orig: &PreparedSurface<'_>,
    fit: &PreparedSurface<'_>,
    map: &dyn SpaceMap,
    (um, vm): (f64, f64),
    (u_ivl, v_ivl): (Ivl, Ivl),
    err_mid: V3<Ivl>,
    p_mid_box: Box3,
) -> Result<f64> {
    let Some((jac_mid, _)) = map.enclose_second_jet(k, p_mid_box)? else {
        return Ok(f64::INFINITY);
    };
    let (u_mid, v_mid) = (Ivl::from(um), Ivl::from(vm));
    let (Some(orig_mid), Some(fit_mid)) = (
        orig.jet_ivl(u_mid, v_mid, 1)?,
        fit.jet_ivl(u_mid, v_mid, 1)?,
    ) else {
        return Ok(f64::INFINITY);
    };
    let (Some(orig_cell), Some(fit_cell)) = (
        orig.jet_ivl(u_ivl, v_ivl, 2)?,
        fit.jet_ivl(u_ivl, v_ivl, 2)?,
    ) else {
        return Ok(f64::INFINITY);
    };
    let cell_box = centred_cell_box(
        orig_mid.p,
        orig_cell.p,
        orig_cell.su,
        orig_cell.sv,
        u_ivl - u_mid,
        v_ivl - v_mid,
    );
    let Some((jac, hess)) = map.enclose_second_jet(k, cell_box)? else {
        return Ok(f64::INFINITY);
    };

    let e_u = v3_sub(fit_mid.su, mat_mul_v3(jac_mid, orig_mid.su));
    let e_v = v3_sub(fit_mid.sv, mat_mul_v3(jac_mid, orig_mid.sv));
    let e_ab = |f_ab: V3<Ivl>, s_a: V3<Ivl>, s_b: V3<Ivl>, s_ab: V3<Ivl>| {
        v3_sub(
            f_ab,
            v3_add(hess_apply(&hess, s_a, s_b), mat_mul_v3(jac, s_ab)),
        )
    };
    let e_uu = e_ab(fit_cell.suu, orig_cell.su, orig_cell.su, orig_cell.suu);
    let e_uv = e_ab(fit_cell.suv, orig_cell.su, orig_cell.sv, orig_cell.suv);
    let e_vv = e_ab(fit_cell.svv, orig_cell.sv, orig_cell.sv, orig_cell.svv);

    let du = u_ivl - u_mid;
    let dv = v_ivl - v_mid;
    let half = Ivl::from(0.5);
    let linear = v3_add(v3_scale(e_u, du), v3_scale(e_v, dv));
    let quadratic = v3_add(
        v3_add(v3_scale(e_uu, half * ivl_sqr(du)), v3_scale(e_uv, du * dv)),
        v3_scale(e_vv, half * ivl_sqr(dv)),
    );
    let total = v3_norm_upper(v3_add(err_mid, v3_add(linear, quadratic)));
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let rel = (vm - 0.0).abs();
        if diag() && total > 2.5e-3 && rel > 0.45 && rel < 0.55 && N.fetch_add(1, Ordering::Relaxed) < 3 {
            let w = |x: V3<Ivl>| v3_norm_upper(x);
            let hu = hess_apply(&hess, orig_cell.su, orig_cell.su);
            let js = mat_mul_v3(jac, orig_cell.suu);
            eprintln!(
                "[diag]   taylor cell u {u_ivl:?} v {v_ivl:?}: total {total:.2e} = mid {:.2e} + lin {:.2e} (|e_u| {:.2e} |e_v| {:.2e}) + quad {:.2e} (|e_uu| {:.2e} |e_uv| {:.2e} |e_vv| {:.2e}); |F_uu| {:.2e} |H(Su,Su)| {:.2e} |J Suu| {:.2e} |Su| {:.2e} |Suu| {:.2e}",
                w(err_mid), w(linear), w(e_u), w(e_v), w(quadratic), w(e_uu), w(e_uv), w(e_vv),
                w(fit_cell.suu), w(hu), w(js), w(orig_cell.su), w(orig_cell.suu)
            );
            let wid = |x: V3<Ivl>| [x.x.hi - x.x.lo, x.y.hi - x.y.lo, x.z.hi - x.z.lo];
            eprintln!(
                "[diag]     widths: F_uu {:?} H(Su,Su) {:?} J·Suu {:?} Suu {:?} Su {:?}; J[0][0] {:?} H[0][0][0] {:?} cell_box {:?}",
                wid(fit_cell.suu), wid(hu), wid(js), wid(orig_cell.suu), wid(orig_cell.su), jac[0][0], hess[0][0][0], cell_box
            );
        }
    }
    Ok(total)
}

/// Second-order (Taylor) bound on `|fitted - Φ∘orig|` over one curve span `t_ivl` about
/// its middle `tm`: `E(span) ⊂ E(tm) + E'(tm) dt + ½ E'' dt²`, with
/// `E'(tm) = F'(tm) - J(C(tm)) C'(tm)` and, over the span, `E'' = F'' - (H(C', C') + J C'')`.
/// `INFINITY` where the map or either curve gives no second-order enclosure.
fn curve_span_taylor_bound(
    k: &Kernel,
    (orig, fitted): (&Curve, &Curve),
    map: &dyn SpaceMap,
    tm: f64,
    t_ivl: Ivl,
    err_mid: V3<Ivl>,
    p_mid_box: Box3,
) -> Result<f64> {
    let Some((jac_mid, _)) = map.enclose_second_jet(k, p_mid_box)? else {
        return Ok(f64::INFINITY);
    };
    let t_mid = Ivl::from(tm);
    let (Some((_, orig_dm)), Some((_, fit_dm))) = (
        curve_jet_ivl(orig, t_mid, 1)?,
        curve_jet_ivl(fitted, t_mid, 1)?,
    ) else {
        return Ok(f64::INFINITY);
    };
    let (Some((orig_p, orig_d1, orig_d2)), Some((_, _, fit_d2))) =
        (curve_jet2_ivl(orig, t_ivl)?, curve_jet2_ivl(fitted, t_ivl)?)
    else {
        return Ok(f64::INFINITY);
    };
    let p_box = [
        (orig_p.x.lo, orig_p.x.hi),
        (orig_p.y.lo, orig_p.y.hi),
        (orig_p.z.lo, orig_p.z.hi),
    ];
    let Some((jac, hess)) = map.enclose_second_jet(k, p_box)? else {
        return Ok(f64::INFINITY);
    };
    let e1 = v3_sub(fit_dm, mat_mul_v3(jac_mid, orig_dm));
    let e2 = v3_sub(
        fit_d2,
        v3_add(
            hess_apply(&hess, orig_d1, orig_d1),
            mat_mul_v3(jac, orig_d2),
        ),
    );
    let dt = t_ivl - t_mid;
    let total = v3_add(
        err_mid,
        v3_add(v3_scale(e1, dt), v3_scale(e2, Ivl::from(0.5) * ivl_sqr(dt))),
    );
    Ok(v3_norm_upper(total))
}

/// Prototype (lattice-deform): the points of a surface over a cell, enclosed as the plain
/// interval evaluation `p_cell` intersected with the mean-value form
/// `p(m) + S_u(cell)·(u − u_m) + S_v(cell)·(v − v_m)` (componentwise mean value theorem on the
/// convex cell). A rational surface's plain enclosure is several times wider than the cell's
/// image; the centred one is not. `SC_DEFORM_CENTRED_BOX=0` keeps the plain box.
fn centred_cell_box(p_mid: V3<Ivl>, p_cell: V3<Ivl>, su: V3<Ivl>, sv: V3<Ivl>, du: Ivl, dv: Ivl) -> Box3 {
    let plain = [(p_cell.x.lo, p_cell.x.hi), (p_cell.y.lo, p_cell.y.hi), (p_cell.z.lo, p_cell.z.hi)];
    if std::env::var("SC_DEFORM_CENTRED_BOX").is_ok_and(|v| v == "0") {
        return plain;
    }
    let c = v3_add(p_mid, v3_add(v3_scale(su, du), v3_scale(sv, dv)));
    let cen = [(c.x.lo, c.x.hi), (c.y.lo, c.y.hi), (c.z.lo, c.z.hi)];
    std::array::from_fn(|r| {
        let (lo, hi) = (plain[r].0.max(cen[r].0), plain[r].1.min(cen[r].1));
        if lo <= hi && lo.is_finite() && hi.is_finite() { (lo, hi) } else { plain[r] }
    })
}

/// `H(a, b)`: row `r` is `Σ_jk H[r][j][k] a_j b_k`.
fn hess_apply(h: &Hessian3, a: V3<Ivl>, b: V3<Ivl>) -> V3<Ivl> {
    let row = |m: [[(f64, f64); 3]; 3]| {
        let mb = mat_mul_v3(m, b);
        a.x * mb.x + a.y * mb.y + a.z * mb.z
    };
    V3 {
        x: row(h[0]),
        y: row(h[1]),
        z: row(h[2]),
    }
}

/// `x²` over an interval: never negative, unlike `x * x` over an interval that holds 0.
fn ivl_sqr(x: Ivl) -> Ivl {
    let lo = Ivl::from(x.mig());
    let hi = Ivl::from(x.mag());
    Ivl::new((lo * lo).lo, (hi * hi).hi)
}

#[allow(clippy::too_many_arguments)]
fn push_quarters(
    work: &mut Vec<(f64, f64, f64, f64, usize)>,
    ua: f64,
    ub: f64,
    va: f64,
    vb: f64,
    um: f64,
    vm: f64,
    depth: usize,
) {
    let nd = depth + 1;
    work.push((ua, um, va, vm, nd));
    work.push((ua, um, vm, vb, nd));
    work.push((um, ub, va, vm, nd));
    work.push((um, ub, vm, vb, nd));
}

fn refit_curve(
    k: &Kernel,
    curve: &Curve,
    interval: Extent1d,
    start_pt: Option<Point3>,
    end_pt: Option<Point3>,
    map: &dyn SpaceMap,
    tol: f64,
) -> Result<(Curve, f64)> {
    let t0 = interval.min();
    let t1 = interval.max();
    if !t0.is_finite() || !t1.is_finite() || (t1 - t0) <= 1e-12 {
        return Err(SolidError::invalid_input(
            OP,
            "edge has a degenerate parameter interval",
        ));
    }

    if std::env::var("SC_DEFORM_SPANS").map_or(true, |v| v != "0") {
        return refit_curve_spans(k, curve, interval, start_pt, end_pt, map, tol);
    }
    let mut nt: usize = 9;
    loop {
        let ts = uniform_params(t0, t1, nt);
        let mut pts: Vec<Vec3> = Vec::new();
        for (idx, &t) in ts.iter().enumerate() {
            if idx == 0 {
                if let Some(p) = start_pt {
                    pts.push(p);
                    continue;
                }
            }
            if idx + 1 == ts.len() {
                if let Some(p) = end_pt {
                    pts.push(p);
                    continue;
                }
            }
            let p = curve.evaluate_point(k, t)?;
            pts.push(map.map_point(k, p)?);
        }

        let deg = 3usize.min(nt.saturating_sub(1));
        let uk = interp_knot_vector(&ts, deg)?;
        let knt = KnotVector::from_slice(&uk)?;
        let cm = calc_matrix(&knt, deg, &ts, MatrixEnds::None)?;
        let cpts = cpts_with_matrix(&pts, deg, &cm)?;
        let nurb = NurbCurve::new(cpts, deg, uk)?;
        let bcrv = BSplineCurve::from_nurb(nurb, 3, false);
        let candidate = Curve::new(CurveKind::BSpline(bcrv));

        match certify_curve_fit(k, curve, &candidate, &ts, map, tol)? {
            CertOutcome::Certified(bound) => return Ok((candidate, bound)),
            CertOutcome::NeedsRefine { .. } | CertOutcome::FailedCells(_) => {
                if nt >= MAX_SAMPLES {
                    return Err(SolidError::invalid_input(
                        OP,
                        "edge curve deformation fit exceeded sample budget before reaching certified tolerance",
                    ));
                }
                nt = (nt.saturating_sub(1) * 2 + 1).min(MAX_SAMPLES);
            }
            CertOutcome::Uncertifiable => {
                return Err(SolidError::invalid_input(
                    OP,
                    "edge curve deformation fit could not be certified",
                ));
            }
        }
    }
}

/// The source curve's interior knot values in `(t0, t1)` where it is at most C¹ (multiplicity
/// at least degree − 1): the quarter-arc joins of a circle. Empty for a line or smooth curve.
fn curve_breaks(k: &Kernel, curve: &Curve, t0: f64, t1: f64) -> Vec<f64> {
    let Ok(p) = curve.degree() else { return Vec::new() };
    let ivl = Extent1d::from_min_max(t0, t1);
    let Ok((knots, mults)) = curve.knots(k, Some(&ivl)) else { return Vec::new() };
    let eps = 1e-9 * (t1 - t0).abs().max(1.0);
    let out: Vec<f64> = knots
        .iter()
        .zip(&mults)
        .filter(|&(&x, &m)| x > t0 + eps && x < t1 - eps && m + 1 >= p)
        .map(|(&x, _)| x)
        .collect();
    if out.len() > 32 {
        Vec::new()
    } else {
        out
    }
}

/// [`refit_curve`] span by span between [`curve_breaks`], C¹ double knots at the joints
/// (see `span_params_knots`), dense collocation, per-span doubling up to `MAX_CURVE_SPAN_SAMPLES`.
fn refit_curve_spans(
    k: &Kernel,
    curve: &Curve,
    interval: Extent1d,
    start_pt: Option<Point3>,
    end_pt: Option<Point3>,
    map: &dyn SpaceMap,
    tol: f64,
) -> Result<(Curve, f64)> {
    use crate::nurbs::crv_fit::p1::FitPoint;
    let (t0, t1) = (interval.min(), interval.max());
    let b: Vec<f64> = std::iter::once(t0).chain(curve_breaks(k, curve, t0, t1)).chain([t1]).collect();
    let m = b.len() - 1;
    let mut per = 8usize.div_ceil(m).max(3);
    loop {
        let (ts, knots) = span_params_knots(&b, per);
        let n = ts.len();
        let mut rhs: Vec<[f64; 3]> = Vec::with_capacity(n);
        for (idx, &t) in ts.iter().enumerate() {
            let p = match (idx, start_pt, end_pt) {
                (0, Some(p), _) => p,
                (i, _, Some(p)) if i + 1 == n => p,
                _ => map.map_point(k, curve.evaluate_point(k, t)?)?,
            };
            rhs.push([p.x, p.y, p.z]);
        }
        let a: Vec<Vec<f64>> = ts.iter().map(|&t| basis_row(&knots, 3, t, n)).collect();
        let x = solve_dense(a, rhs)
            .ok_or_else(|| SolidError::invalid_input(OP, "span-wise curve interpolation matrix is singular"))?;
        let cpts = x.into_iter().map(|p| Vec3::new(p[0], p[1], p[2]).to_cpoint()).collect();
        let nurb = NurbCurve::new(cpts, 3, knots)?;
        let candidate = Curve::new(CurveKind::BSpline(BSplineCurve::from_nurb(nurb, 3, false)));
        let outcome = certify_curve_fit(k, curve, &candidate, &ts, map, tol)?;
        if diag() {
            let o = match &outcome {
                CertOutcome::Certified(b) => format!("certified bound {b:.3e}"),
                CertOutcome::NeedsRefine { .. } | CertOutcome::FailedCells(_) => "needs refine".into(),
                CertOutcome::Uncertifiable => "UNCERTIFIABLE".into(),
            };
            eprintln!("[diag] refit_curve_spans spans {m} per-span {per} samples {n} tol {tol:.1e}: {o}");
        }
        match outcome {
            CertOutcome::Certified(bound) => return Ok((candidate, bound)),
            CertOutcome::NeedsRefine { .. } | CertOutcome::FailedCells(_) if m * per * 2 < MAX_CURVE_SPAN_SAMPLES => per *= 2,
            CertOutcome::NeedsRefine { .. } | CertOutcome::FailedCells(_) => {
                return Err(SolidError::invalid_input(
                    OP,
                    "edge curve deformation fit exceeded sample budget before reaching certified tolerance",
                ));
            }
            CertOutcome::Uncertifiable => {
                return Err(SolidError::invalid_input(OP, "edge curve deformation fit could not be certified"));
            }
        }
    }
}

/// Certify `|fitted(t) - Φ(orig(t))| <= tol` across every span of `ts` using
/// rounded-interval Mean-Value Form enclosures.
fn certify_curve_fit(
    k: &Kernel,
    orig: &Curve,
    fitted: &Curve,
    ts: &[f64],
    map: &dyn SpaceMap,
    tol: f64,
) -> Result<CertOutcome> {
    let mut work: Vec<(f64, f64, usize)> = Vec::new();
    for pair in ts.windows(2) {
        let &[ta, tb] = pair else { continue };
        work.push((ta, tb, 0));
    }

    let mut worst = 0.0_f64;
    let mut inspected: usize = 0;

    while let Some((ta, tb, depth)) = work.pop() {
        k.check_cancelled(OP)?;
        inspected += 1;
        if inspected > MAX_CERT_CURVE_SPANS {
            return Ok(CertOutcome::NeedsRefine {
                refine_u: true,
                refine_v: false,
            });
        }

        let tm = 0.5 * (ta + tb);
        let Some((orig_mid, _)) = curve_jet_ivl(orig, Ivl::from(tm), 0)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let Some((fit_mid, _)) = curve_jet_ivl(fitted, Ivl::from(tm), 0)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let p_mid_box = [
            (orig_mid.x.lo, orig_mid.x.hi),
            (orig_mid.y.lo, orig_mid.y.hi),
            (orig_mid.z.lo, orig_mid.z.hi),
        ];
        let Some(phi_mid_box) = map.enclose_box(k, p_mid_box)? else {
            if depth < MAX_CERT_DEPTH {
                work.push((ta, tm, depth + 1));
                work.push((tm, tb, depth + 1));
                continue;
            }
            return Ok(CertOutcome::Uncertifiable);
        };
        let err_mid = v3_sub(fit_mid, box_to_v3(phi_mid_box));
        if v3_norm_lower(err_mid) > tol {
            if diag() {
                eprintln!("[diag]   curve REAL FIT ERROR >= {:.3e} at t [{ta:.6},{tb:.6}] (depth {depth}); curve {}", v3_norm_lower(err_mid), curve_summary(orig, ts));
            }
            return Ok(CertOutcome::NeedsRefine {
                refine_u: true,
                refine_v: false,
            });
        }

        let t_ivl = Ivl::new(ta, tb);
        let Some((orig_p, orig_dp)) = curve_jet_ivl(orig, t_ivl, 1)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let Some((_, fit_dp)) = curve_jet_ivl(fitted, t_ivl, 1)? else {
            return Ok(CertOutcome::Uncertifiable);
        };
        let p_box = [
            (orig_p.x.lo, orig_p.x.hi),
            (orig_p.y.lo, orig_p.y.hi),
            (orig_p.z.lo, orig_p.z.hi),
        ];
        let first_order = if let Some((jac, slack)) = map.enclose_jet(k, p_box)? {
            let dt = t_ivl - Ivl::from(tm);
            let dphi_dt = mat_mul_v3(jac, orig_dp);
            let rem = v3_scale(v3_sub(fit_dp, dphi_dt), dt);
            let total = v3_add(v3_add(err_mid, rem), box_to_v3(slack));
            v3_norm_upper(total)
        } else {
            f64::INFINITY
        };
        // As for surfaces: the second-order bound only where the first-order one fails.
        let bound = if first_order <= tol {
            first_order
        } else {
            first_order.min(curve_span_taylor_bound(
                k,
                (orig, fitted),
                map,
                tm,
                t_ivl,
                err_mid,
                p_mid_box,
            )?)
        };

        if bound <= tol {
            worst = worst.max(bound);
            continue;
        }
        if depth >= MAX_CERT_DEPTH {
            if diag() {
                eprintln!("[diag]   curve LOOSE BOUND {bound:.3e} (1st {first_order:.3e}, mid {:.3e}) at t [{ta:.8},{tb:.8}]; |C'| <= {:.3e}; curve {}", v3_norm_upper(err_mid), v3_norm_upper(orig_dp), curve_summary(orig, ts));
            }
            return Ok(CertOutcome::NeedsRefine {
                refine_u: true,
                refine_v: false,
            });
        }
        work.push((ta, tm, depth + 1));
        work.push((tm, tb, depth + 1));
    }

    Ok(CertOutcome::Certified(worst))
}

/// Diagnostic: a curve's kind, its fitted range and, for a spline, its degree and knots.
fn curve_summary(c: &Curve, ts: &[f64]) -> String {
    let kind = format!("{:?}", c.kind());
    let head: String = kind.split(['(', ' ', '{']).next().unwrap_or("?").into();
    let mut s = format!("{head} t[{:.6},{:.6}]", ts.first().copied().unwrap_or(0.0), ts.last().copied().unwrap_or(0.0));
    if let CurveKind::BSpline(b) = c.clone().into_kind() {
        if let Ok((k, m)) = b.knots(None) {
            let ks: Vec<String> = k.iter().zip(&m).map(|(x, n)| format!("{x:.5}x{n}")).collect();
            s += &format!(" degree {:?} knots [{}]", b.degree(), ks.join(", "));
        }
    }
    s
}

/// Certify every rebuilt face's UV trim curve gap `|C'(t) - S'(p_eu(t))|` and vertex gap
/// over the full parameter interval in rounded interval arithmetic, refusing any uncertified
/// or out-of-bound gap and raising edge/vertex tolerances strictly to the proved bounds.
fn certify_and_update_tolerances(
    k: &Kernel,
    b: &mut Brep,
    rebuild_faces: &BTreeSet<FaceId>,
    surface_bounds: &BTreeMap<FaceId, f64>,
    edge_bounds: &BTreeMap<EdgeId, f64>,
    tol: f64,
    parallel: bool,
) -> Result<()> {
    let mut edge_certified_gap: BTreeMap<EdgeId, f64> = BTreeMap::new();
    let mut vertex_certified_gap: BTreeMap<VertexId, f64> = BTreeMap::new();
    // `validate_pointers` rejects edge/vertex tolerances exceeding `1000 * brep.tolerance`.
    // Tighten the interval enclosure target so even after safety factors (`1.05x` / `2.02x`)
    // every certified edge/vertex tolerance stays strictly below that cap.
    // Prototype (lattice-deform): one cap per factor, edges' (1.05x: 900x) apart from vertices'
    // (2.02x: 490x), so an imported edge already loose by most of its share (a cusp-healed
    // trim, 3e-3 mm against a 1e-5 body tolerance) is not held to the vertices' tighter cap.
    let base_tol = b.tolerance().max(k.tolerances.zone_tol_3d);
    let max_entity_tol = 900.0 * base_tol;
    let max_vertex_tol = 490.0 * base_tol;

    // Prototype (lattice-deform): the trim-gap proofs only read the body, so they are listed
    // first and, where `parallel`, worked out beside each other on the kernel's workers; the
    // checks then run over the answers in the original order (same first error, same counts).
    #[derive(Clone, Copy)]
    struct GapJob<'a> {
        f: FaceId,
        e: EdgeId,
        edge_curve: &'a Curve,
        uv_curve: &'a Curve,
        surface: &'a Surface,
        interval: Extent1d,
        eps_e: f64,
        eps_f: f64,
        allowed: f64,
        /// The old single cap's target, tried first: the enclosure refines only until its bound
        /// is under its target, so a looser target alone would give looser tolerances.
        tight: f64,
    }
    let br: &Brep = b;
    let mut jobs: Vec<GapJob<'_>> = Vec::new();
    for &f in rebuild_faces {
        let eps_f = surface_bounds.get(&f).copied().unwrap_or(0.0);
        let surface = br
            .face(f)?
            .surface
            .as_ref()
            .ok_or_else(|| SolidError::invalid_input(OP, "rebuilt face has no surface"))?;
        let loops = crate::topology::face::p2::loops(br, f, false, None)?;
        for l in loops {
            let Some(lu) = br.loop_(l)?.loopuse else {
                continue;
            };
            let eus = crate::topology::loopuse::edgeuses(br, lu, None, None)?;
            for eu in eus {
                let Some(e) = br.edgeuse(eu)?.edge else {
                    continue;
                };
                let Some(edge_curve) = topo_edge::curve(br, e)? else {
                    continue;
                };
                let interval = topo_edge::interval(br, e)?;
                let (Some(uv_curve), _) = eu1::uv_trim_curve(br, eu)? else {
                    continue;
                };
                let eps_e = edge_bounds.get(&e).copied().unwrap_or(0.0);
                let allowed =
                    round_up(tol.max(eps_e + eps_f + br.edge(e)?.tolerance + br.face(f)?.tolerance))
                        .min(max_entity_tol);
                let tight = allowed.min(max_vertex_tol.min(450.0 * base_tol));
                jobs.push(GapJob { f, e, edge_curve, uv_curve, surface, interval, eps_e, eps_f, allowed, tight });
            }
        }
    }
    let gap_of = |kk: &Kernel, j: &GapJob<'_>| -> Result<f64> {
        let g = enclose_edge_trim_gap(kk, j.edge_curve, j.uv_curve, j.surface, j.interval, j.tight)?;
        if g.is_finite() && g <= j.tight || j.allowed <= j.tight {
            return Ok(g);
        }
        enclose_edge_trim_gap(kk, j.edge_curve, j.uv_curve, j.surface, j.interval, j.allowed)
    };
    let beside = if parallel && jobs.len() > 1 && !solidcore_kernel::works_alone(k) {
        solidcore_kernel::work_out_beside(k, jobs.len(), |wk, i| gap_of(wk, &jobs[i]))
    } else {
        None
    };
    let mut beside = beside.map(Vec::into_iter);
    for j in &jobs {
        let gap = match beside.as_mut() {
            Some(it) => it
                .next()
                .ok_or_else(|| SolidError::port_invariant(OP, "a trim gap answer per edgeuse"))?
                .take(k)?,
            None => gap_of(k, j)?,
        };
        let GapJob { f, e, edge_curve, uv_curve, surface, interval, eps_e, eps_f, allowed, .. } = *j;
        let b = br;
        if diag() && !(gap.is_finite() && gap <= allowed) {
            let kind = |d: String| -> String { d.split(['(', ' ', '{']).next().unwrap_or("?").into() };
            let (t0, t1) = (interval.min(), interval.max());
            let uv_iv = uv_curve.natural_interval();
            let (u0, u1) = (uv_iv.min(), uv_iv.max());
            let (mut worst, mut at) = (0.0_f64, 0.0_f64);
            for i in 0..=400 {
                let sp = i as f64 / 400.0;
                let c = edge_curve.evaluate_point(k, t0 + (t1 - t0) * sp)?;
                let uv = uv_curve.evaluate_point(k, u0 + (u1 - u0) * sp)?;
                let q = surface.evaluate_point(k, Point2::new(uv.x, uv.y))?;
                let d = c.distance(q);
                if d > worst {
                    worst = d;
                    at = sp;
                }
            }
            eprintln!(
                "[diag] TRIM GAP FAIL face {:?} ({}) edge {:?} ({}) pcurve {}: proved gap {gap:.3e} > allowed {allowed:.3e} (eps_e {eps_e:.2e} eps_f {eps_f:.2e}); sampled same-param gap {worst:.3e} at s={at:.3}; t[{t0:.4},{t1:.4}] u[{u0:.4},{u1:.4}]",
                f, kind(format!("{:?}", surface.kind())), e, kind(format!("{:?}", edge_curve.kind())), kind(format!("{:?}", uv_curve.kind()))
            );
        }
        if !(gap.is_finite() && gap <= allowed) {
            return Err(SolidError::invalid_input(
                OP,
                "rebuilt UV trim curve gap exceeds certified deformation bound",
            ));
        }
        let entry = edge_certified_gap.entry(e).or_insert(0.0);
        *entry = entry.max(gap);

        // Certify vertex-to-curve endpoint gaps in rounded intervals.
        for (v_opt, t_end) in [
            (topo_edge::start_vertex(b, e)?, interval.min()),
            (topo_edge::end_vertex(b, e)?, interval.max()),
        ] {
            if let Some(v) = v_opt {
                let vp = b.vertex(v)?.point;
                let Some((cp, _)) = curve_jet_ivl(edge_curve, Ivl::from(t_end), 0)? else {
                    return Err(SolidError::invalid_input(
                        OP,
                        "could not enclose edge endpoint at vertex",
                    ));
                };
                let diff = v3_sub(
                    cp,
                    V3 {
                        x: Ivl::from(vp.x),
                        y: Ivl::from(vp.y),
                        z: Ivl::from(vp.z),
                    },
                );
                let v_gap = v3_norm_upper(diff);
                let v_allowed = round_up(allowed + b.vertex(v)?.tolerance).min(max_vertex_tol);
                if !(v_gap.is_finite() && v_gap <= v_allowed) {
                    return Err(SolidError::invalid_input(
                        OP,
                        "rebuilt vertex gap exceeds certified deformation bound",
                    ));
                }
                let ventry = vertex_certified_gap.entry(v).or_insert(0.0);
                *ventry = ventry.max(v_gap);
            }
        }

    }

    for (e, gap) in edge_certified_gap {
        let certified_tol = round_up(gap * 1.05);
        if certified_tol > b.edge(e)?.tolerance {
            topo_edge::set_tolerance(b, e, certified_tol, true, true)?;
        }
    }
    for (v, gap) in vertex_certified_gap {
        let certified_tol = round_up(gap * 2.02);
        if certified_tol > b.vertex(v)?.tolerance {
            topo_vertex::set_tolerance(b, v, certified_tol, true, false)?;
        }
    }
    Ok(())
}

/// Certified upper bound of `sup_{s ∈ [0, 1]} |edge_curve(t(s)) - surface(uv_curve(u(s)))|`.
fn enclose_edge_trim_gap(
    k: &Kernel,
    edge_curve: &Curve,
    uv_curve: &Curve,
    surface: &Surface,
    interval: Extent1d,
    allowed: f64,
) -> Result<f64> {
    let (t0, t1) = (interval.min(), interval.max());
    let uv_iv = uv_curve.natural_interval();
    let (u0, u1) = (uv_iv.min(), uv_iv.max());
    if !(t0.is_finite() && t1.is_finite() && t1 > t0 && u0.is_finite() && u1.is_finite() && u1 > u0)
    {
        { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #1"); } return Ok(f64::INFINITY); }
    }
    let dt_ds = Ivl::from(t1) - Ivl::from(t0);
    let du_ds = Ivl::from(u1) - Ivl::from(u0);
    let map_t = |s: Ivl| Ivl::from(t0) + s * dt_ds;
    let map_u = |s: Ivl| Ivl::from(u0) + s * du_ds;

    let Some(srf_prep) = PreparedSurface::of(k, surface)? else {
        { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #2"); } return Ok(f64::INFINITY); }
    };
    let srf_dom = surface.natural_uv_domain_with_nurb(k)?;
    let (su0, su1) = (srf_dom.u_min(), srf_dom.u_max());
    let (sv0, sv1) = (srf_dom.v_min(), srf_dom.v_max());
    // Prototype (lattice-deform): a pcurve on the domain boundary (a cylinder's rim) is often
    // ~1e-6 off it in a real model, and a pcurve that runs into the boundary tangentially (a
    // blend's corner patch) has span enclosures that overshoot it by far more than the curve
    // does; the overhang is paid for soundly by `clamp_slack` below (`overhang · |S_u|`), so
    // allow it up to 1e-3 relative instead of refusing at 1e-10 (`SC_DEFORM_PAD`: `0` for
    // 1e-10, or a relative pad).
    let pad_rel = match std::env::var("SC_DEFORM_PAD") {
        Ok(v) if v == "0" => 1e-10,
        Ok(v) => v.parse().unwrap_or(1e-3),
        Err(_) => 1e-3,
    };
    let pad_u = pad_rel * ((su1 - su0).abs() + 1.0);
    let pad_v = pad_rel * ((sv1 - sv0).abs() + 1.0);
    let clamp_dom = |iv: Ivl, lo: f64, hi: f64, pad: f64| -> Option<(Ivl, f64)> {
        if iv.lo < lo - pad || iv.hi > hi + pad {
            return None;
        }
        let overhang = round_up((lo - iv.lo).max(0.0).max((iv.hi - hi).max(0.0)));
        let c = Ivl::new(iv.lo.max(lo).min(hi), iv.hi.min(hi).max(lo));
        Some((c, overhang))
    };

    let mut work: Vec<(f64, f64, usize)> = vec![(0.0, 1.0, 0)];
    let mut worst = 0.0_f64;
    let mut inspected: usize = 0;

    while let Some((sa, sb, depth)) = work.pop() {
        inspected += 1;
        if inspected > MAX_CERT_CURVE_SPANS {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #3"); } return Ok(f64::INFINITY); }
        }

        let sm = 0.5 * (sa + sb);
        let tm = map_t(Ivl::from(sm));
        let um = map_u(Ivl::from(sm));
        let Some((c_mid, _)) = curve_jet_ivl(edge_curve, tm, 0)? else {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #4"); } return Ok(f64::INFINITY); }
        };
        let Some((uv_mid, _)) = curve_jet_ivl(uv_curve, um, 0)? else {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #5"); } return Ok(f64::INFINITY); }
        };
        let Some((um_c, ov_mu)) = clamp_dom(uv_mid.x, su0, su1, pad_u) else {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #6"); } return Ok(f64::INFINITY); }
        };
        let Some((vm_c, ov_mv)) = clamp_dom(uv_mid.y, sv0, sv1, pad_v) else {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #7"); } return Ok(f64::INFINITY); }
        };
        let Some(s_mid) = srf_prep.jet_ivl(um_c, vm_c, 0)? else {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #8"); } return Ok(f64::INFINITY); }
        };
        let err_mid = v3_sub(c_mid, s_mid.p);
        if v3_norm_lower(err_mid) > allowed {
            return Ok(v3_norm_upper(err_mid));
        }

        let s_ivl = Ivl::new(sa, sb);
        let t_ivl = Ivl::new(map_t(s_ivl).lo.max(t0), map_t(s_ivl).hi.min(t1));
        let u_ivl = Ivl::new(map_u(s_ivl).lo.max(u0), map_u(s_ivl).hi.min(u1));
        let Some((_, dc_dt)) = curve_jet_ivl(edge_curve, t_ivl, 1)? else {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #9"); } return Ok(f64::INFINITY); }
        };
        let Some((uv_span, duv_du)) = curve_jet_ivl(uv_curve, u_ivl, 1)? else {
            { if diag() { eprintln!("[diag]   trim-gap enclosure gave up at exit #10"); } return Ok(f64::INFINITY); }
        };
        let bound = if let (Some((us_c, ov_u)), Some((vs_c, ov_v))) = (
            clamp_dom(uv_span.x, su0, su1, pad_u),
            clamp_dom(uv_span.y, sv0, sv1, pad_v),
        ) {
            if let Some(s_span) = srf_prep.jet_ivl(us_c, vs_c, 1)? {
                let ds = s_ivl - Ivl::from(sm);
                let dc_ds = v3_scale(dc_dt, dt_ds);
                let ds_ds = v3_scale(
                    v3_add(v3_scale(s_span.su, duv_du.x), v3_scale(s_span.sv, duv_du.y)),
                    du_ds,
                );
                let rem = v3_scale(v3_sub(dc_ds, ds_ds), ds);
                let clamp_slack = round_up(
                    ov_u.max(ov_mu) * v3_norm_upper(s_span.su)
                        + ov_v.max(ov_mv) * v3_norm_upper(s_span.sv),
                );
                round_up(v3_norm_upper(v3_add(err_mid, rem)) + clamp_slack)
            } else {
                if diag() { eprintln!("[diag]   trim-gap: surface jet over span unavailable"); }
                f64::INFINITY
            }
        } else {
            if diag() {
                eprintln!(
                    "[diag]   trim-gap: uv span outside surface domain (clamp): u [{:.12e},{:.12e}] of [{su0},{su1}] pad {pad_u:.1e}; v [{:.12e},{:.12e}] of [{sv0},{sv1}] pad {pad_v:.1e}; depth {depth}",
                    uv_span.x.lo, uv_span.x.hi, uv_span.y.lo, uv_span.y.hi
                );
            }
            f64::INFINITY
        };

        if bound <= allowed {
            worst = worst.max(bound);
            continue;
        }
        if depth >= MAX_TRIM_GAP_DEPTH {
            return Ok(bound);
        }
        work.push((sa, sm, depth + 1));
        work.push((sm, sb, depth + 1));
    }
    Ok(worst)
}

/// Outward-rounded enclosure of a curve's position (and first derivative when `order >= 1`)
/// over parameter interval `t`.
fn curve_jet_ivl(curve: &Curve, t: Ivl, order: usize) -> Result<Option<(V3<Ivl>, V3<Ivl>)>> {
    if !t.is_finite() {
        return Ok(None);
    }
    if let CurveKind::Line(l) = curve.kind() {
        let p0 = l.line_point();
        let dir = l.line_vector();
        let scale = Ivl::from(l.line_scale());
        let (step_t, jac) = if l.is_bounded() {
            let nurb_ivl = l.natural_interval();
            let anal_ivl = l.step_interval();
            let nlen = Ivl::from(nurb_ivl.max()) - Ivl::from(nurb_ivl.min());
            let alen = Ivl::from(anal_ivl.max()) - Ivl::from(anal_ivl.min());
            if !(nlen.is_finite() && nlen.lo > 0.0 && alen.is_finite()) {
                return Ok(None);
            }
            let ratio = alen / nlen;
            if l.inside_out() {
                let s = Ivl::from(anal_ivl.min()) + (Ivl::from(nurb_ivl.max()) - t) * ratio;
                (s, IZ - ratio)
            } else {
                let s = Ivl::from(anal_ivl.min()) + (t - Ivl::from(nurb_ivl.min())) * ratio;
                (s, ratio)
            }
        } else if l.inside_out() {
            (IZ - t, Ivl::from(-1.0))
        } else {
            (t, Ivl::from(1.0))
        };
        let v = V3 {
            x: Ivl::from(dir.x) * scale,
            y: Ivl::from(dir.y) * scale,
            z: Ivl::from(dir.z) * scale,
        };
        let pos = V3 {
            x: Ivl::from(p0.x) + v.x * step_t,
            y: Ivl::from(p0.y) + v.y * step_t,
            z: Ivl::from(p0.z) + v.z * step_t,
        };
        let dp = v3_scale(v, jac);
        return Ok((v3_finite(pos) && v3_finite(dp)).then_some((pos, dp)));
    }

    let Some(bs) = curve.b_spline_base() else {
        return Ok(None);
    };
    let Ok(nc) = NurbsCurve::of(bs) else {
        return Ok(None);
    };
    let derivs = match curve_derivs_over(&nc, t, order, None) {
        Ok(d) => d,
        Err(e) if e.is_unported_or_cancelled() => return Err(e),
        Err(_) => return Ok(None),
    };
    let Some(&pos) = derivs.first() else {
        return Ok(None);
    };
    let dp = if order >= 1 {
        let Some(&d1) = derivs.get(1) else {
            return Ok(None);
        };
        d1
    } else {
        V3 {
            x: IZ,
            y: IZ,
            z: IZ,
        }
    };
    Ok((v3_finite(pos) && v3_finite(dp)).then_some((pos, dp)))
}

/// A curve's position, first and second derivatives over a parameter interval.
type CurveJet2 = (V3<Ivl>, V3<Ivl>, V3<Ivl>);

/// [`curve_jet_ivl`] up to the second derivative: position, first and second derivatives
/// over parameter interval `t`. `None` where a knot inside `t` breaks C1 (a slope jump).
fn curve_jet2_ivl(curve: &Curve, t: Ivl) -> Result<Option<CurveJet2>> {
    if let CurveKind::Line(_) = curve.kind() {
        let zero = V3 {
            x: IZ,
            y: IZ,
            z: IZ,
        };
        return Ok(curve_jet_ivl(curve, t, 1)?.map(|(p, dp)| (p, dp, zero)));
    }
    if !t.is_finite() {
        return Ok(None);
    }
    let Some(bs) = curve.b_spline_base() else {
        return Ok(None);
    };
    let Ok(nc) = NurbsCurve::of(bs) else {
        return Ok(None);
    };
    // The Taylor remainder needs a continuous first derivative over `t`: the second
    // derivative is hulled span by span, so it would miss a slope jump at a knot inside `t`
    // (a degree-1 kink has a zero hull on both sides).
    if nc.u.iter().any(|&x| {
        x > t.lo && x < t.hi && crate::geom::nurbs_enclosure::below_continuity(&nc.u, nc.p, x, 1)
    }) {
        return Ok(None);
    }
    let derivs = match curve_derivs_over(&nc, t, 2, None) {
        Ok(d) => d,
        Err(e) if e.is_unported_or_cancelled() => return Err(e),
        Err(_) => return Ok(None),
    };
    let (Some(&p), Some(&d1), Some(&d2)) = (derivs.first(), derivs.get(1), derivs.get(2)) else {
        return Ok(None);
    };
    Ok((v3_finite(p) && v3_finite(d1) && v3_finite(d2)).then_some((p, d1, d2)))
}

fn box_to_v3(b: Box3) -> V3<Ivl> {
    V3 {
        x: Ivl::new(b[0].0, b[0].1),
        y: Ivl::new(b[1].0, b[1].1),
        z: Ivl::new(b[2].0, b[2].1),
    }
}

fn jac_sub_identity(mut j: [[(f64, f64); 3]; 3]) -> [[(f64, f64); 3]; 3] {
    let d0 = Ivl::new(j[0][0].0, j[0][0].1) - Ivl::from(1.0);
    let d1 = Ivl::new(j[1][1].0, j[1][1].1) - Ivl::from(1.0);
    let d2 = Ivl::new(j[2][2].0, j[2][2].1) - Ivl::from(1.0);
    j[0][0] = (d0.lo, d0.hi);
    j[1][1] = (d1.lo, d1.hi);
    j[2][2] = (d2.lo, d2.hi);
    j
}

fn mat_mul_v3(m: [[(f64, f64); 3]; 3], v: V3<Ivl>) -> V3<Ivl> {
    let dot_row = |row: [(f64, f64); 3]| {
        Ivl::new(row[0].0, row[0].1) * v.x
            + Ivl::new(row[1].0, row[1].1) * v.y
            + Ivl::new(row[2].0, row[2].1) * v.z
    };
    V3 {
        x: dot_row(m[0]),
        y: dot_row(m[1]),
        z: dot_row(m[2]),
    }
}

fn v3_finite(v: V3<Ivl>) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn v3_add(a: V3<Ivl>, b: V3<Ivl>) -> V3<Ivl> {
    V3 {
        x: a.x + b.x,
        y: a.y + b.y,
        z: a.z + b.z,
    }
}

fn v3_sub(a: V3<Ivl>, b: V3<Ivl>) -> V3<Ivl> {
    V3 {
        x: a.x - b.x,
        y: a.y - b.y,
        z: a.z - b.z,
    }
}

fn v3_scale(a: V3<Ivl>, s: Ivl) -> V3<Ivl> {
    V3 {
        x: a.x * s,
        y: a.y * s,
        z: a.z * s,
    }
}

fn v3_norm_upper(v: V3<Ivl>) -> f64 {
    if !v3_finite(v) {
        return f64::INFINITY;
    }
    let mx = Ivl::from(v.x.mag());
    let my = Ivl::from(v.y.mag());
    let mz = Ivl::from(v.z.mag());
    (mx * mx + my * my + mz * mz).sqrt().hi
}

fn v3_norm_lower(v: V3<Ivl>) -> f64 {
    if !v3_finite(v) {
        return 0.0;
    }
    let mx = Ivl::from(v.x.mig());
    let my = Ivl::from(v.y.mig());
    let mz = Ivl::from(v.z.mig());
    (mx * mx + my * my + mz * mz).sqrt().lo
}

fn uniform_params(a: f64, b: f64, count: usize) -> Vec<f64> {
    let steps = count.saturating_sub(1).max(1);
    let mut out = Vec::new();
    for i in 0..=steps {
        if i == 0 {
            out.push(a);
        } else if i == steps {
            out.push(b);
        } else {
            out.push(a + (b - a) * (i as f64 / steps as f64));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deform::surface_map::{
        is_valid_direction, MapMode, ProjectionMode, SurfaceToSurfaceMap, SurfaceToSurfaceOptions,
    };
    use crate::geom::extent2d::Extent2d;
    use crate::kernel::KernelOptions;
    use crate::mass::integrator::properties::brep_volume_default;
    use crate::nurbs::math::CPoint;
    use crate::nurbs::srf_basic::Surface as NurbSurface;
    use crate::primitive::api_primitives::{create_box, create_cylinder};
    use crate::surface::plane::Plane;
    use crate::surface::surface::p2::{Surface, SurfaceKind};
    use crate::topology::brep::sheet::sheet_on;

    fn xy_plane() -> Surface {
        let dom = Extent2d::from_bounds(-100.0, -100.0, 100.0, 100.0);
        Surface::new(SurfaceKind::Plane(Plane::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            crate::math::Vec2::new(1.0, 1.0),
            &dom,
        )))
    }

    fn flat_sheet_surface(width: f64, depth: f64) -> Surface {
        let mut grid = Vec::new();
        for iu in 0..=1_i32 {
            let x = f64::from(iu) * width;
            let mut row = Vec::new();
            for iv in 0..=1_i32 {
                let y = f64::from(iv) * depth;
                row.push(CPoint::from_point(Vec3::new(x, y, 0.0)));
            }
            grid.push(row);
        }
        let nurb = NurbSurface::new(
            grid,
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        )
        .unwrap();
        Surface::new(SurfaceKind::BSpline(BSplineSurface::from_nurb(nurb, false)))
    }

    fn dome_surface(width: f64, depth: f64, height: f64) -> Surface {
        let mut grid = Vec::new();
        for iu in 0..=2_i32 {
            let u = f64::from(iu) / 2.0;
            let x = u * width;
            let mut row = Vec::new();
            for iv in 0..=2_i32 {
                let v = f64::from(iv) / 2.0;
                let y = v * depth;
                // Quadratic Bezier basis at (0.5, 0.5) has weight 0.25 on the center pole,
                // so placing the center pole at 4*height gives surface peak = height.
                let z = if iu == 1 && iv == 1 {
                    4.0 * height
                } else {
                    0.0
                };
                row.push(CPoint::from_point(Vec3::new(x, y, z)));
            }
            grid.push(row);
        }
        let nurb = NurbSurface::new(
            grid,
            2,
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        Surface::new(SurfaceKind::BSpline(BSplineSurface::from_nurb(nurb, false)))
    }

    /// `B(u, v) = ((u - a)², v, u)` on `[0, 1]²`, a sheet folded over `x`: a line along `+Z`
    /// through a small enough `x > 0` meets it twice, at `u = a ± √x`.
    fn folded_sheet(a: f64) -> Surface {
        let xs = [a * a, a * a - a, (1.0 - a) * (1.0 - a)];
        let mut grid = Vec::new();
        for (x, z) in xs.into_iter().zip([0.0, 0.5, 1.0]) {
            let mut row = Vec::new();
            for iv in 0..=1_i32 {
                row.push(CPoint::from_point(Vec3::new(x, f64::from(iv), z)));
            }
            grid.push(row);
        }
        let nurb = NurbSurface::new(
            grid,
            2,
            1,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        )
        .unwrap();
        Surface::new(SurfaceKind::BSpline(BSplineSurface::from_nurb(nurb, false)))
    }

    /// A bilinear sheet over `[0, 1]²` through `corner(s, t)` at `s, t ∈ {0, 1}`.
    fn bilinear_sheet(corner: impl Fn(f64, f64) -> Vec3) -> Surface {
        let mut grid = Vec::new();
        for iu in 0..=1_i32 {
            let mut row = Vec::new();
            for iv in 0..=1_i32 {
                row.push(CPoint::from_point(corner(f64::from(iu), f64::from(iv))));
            }
            grid.push(row);
        }
        let nurb = NurbSurface::new(
            grid,
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
        )
        .unwrap();
        Surface::new(SurfaceKind::BSpline(BSplineSurface::from_nurb(nurb, false)))
    }

    #[test]
    fn identity_surface_map_preserves_box_volume() {
        let mut k = Kernel::new(&KernelOptions::default());
        let mut bx = create_box(&mut k, Point3::new(0.0, 0.0, 0.0), 10.0, 10.0, 4.0).unwrap();
        let orig_vol = brep_volume_default(&k, &mut bx, 1e-6).unwrap();

        let base = xy_plane();
        let control = xy_plane();
        let dom = Extent2d::from_bounds(0.0, 0.0, 10.0, 10.0);
        let map = SurfaceToSurfaceMap::new(
            &base,
            dom,
            &control,
            dom,
            SurfaceToSurfaceOptions::default(),
        )
        .unwrap();

        let mut deformed = deform_brep(&mut k, &bx, &map, &DeformOptions::default()).unwrap();
        let new_vol = brep_volume_default(&k, &mut deformed, 1e-6).unwrap();
        assert!(
            (new_vol - orig_vol).abs() < 1e-2,
            "expected {orig_vol}, got {new_vol}"
        );
    }

    #[test]
    fn dome_control_surface_shapes_box_and_sheet() {
        let mut k = Kernel::new(&KernelOptions::default());
        let bx = create_box(&mut k, Point3::new(0.0, 0.0, 0.0), 10.0, 10.0, 2.0).unwrap();

        let base = xy_plane();
        let base_dom = Extent2d::from_bounds(0.0, 0.0, 10.0, 10.0);
        let control = dome_surface(10.0, 10.0, 3.0);
        let ctrl_dom = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);

        let map = SurfaceToSurfaceMap::new(
            &base,
            base_dom,
            &control,
            ctrl_dom,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Normal,
                map_mode: MapMode::NormalToNormal,
                scale: 1.0,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();

        // Center of bottom face (5, 5, 0) should rise to z = 3.0.
        let p_mid = map.map_point(&k, Point3::new(5.0, 5.0, 0.0)).unwrap();
        assert!(
            (p_mid.z - 3.0).abs() < 1e-4,
            "expected z=3.0, got {}",
            p_mid.z
        );

        let mut deformed = deform_brep(&mut k, &bx, &map, &DeformOptions::default()).unwrap();
        let chk =
            validation::check_brep(&mut k, &mut deformed, validation::CheckLevel::Level0).unwrap();
        assert!(
            chk.assert_valid == Some(true),
            "deformed box failed check_brep: pointers={:?} assert_valid={:?} pointer_reports={:?} reports={:?}",
            chk.pointers,
            chk.assert_valid,
            chk.pointer_reports.reports(),
            chk.reports.reports()
        );
        let failure =
            crate::topology::brep::valid_and_outward_failure(&mut k, &mut deformed).unwrap();
        assert!(
            failure.is_none(),
            "deformed box failed valid_and_outward_failure: {failure:?}"
        );
        let vol = brep_volume_default(&k, &mut deformed, 1e-5).unwrap();
        // Convex dome offset outward by h=2 along normals expands volume by Steiner's formula (> 200).
        assert!(
            vol > 220.0 && vol < 360.0,
            "unexpected NormalToNormal deformed volume {vol}"
        );

        // Under Translate mode, vertical shearing preserves exact volume (Cavalieri's principle: 200.0).
        let translate_map = SurfaceToSurfaceMap::new(
            &base,
            base_dom,
            &control,
            ctrl_dom,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Normal,
                map_mode: MapMode::Translate,
                scale: 1.0,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();
        let mut sheared =
            deform_brep(&mut k, &bx, &translate_map, &DeformOptions::default()).unwrap();
        let sheared_vol = brep_volume_default(&k, &mut sheared, 1e-5).unwrap();
        assert!(
            (sheared_vol - 200.0).abs() < 1.0,
            "expected Cavalieri volume 200.0, got {sheared_vol}"
        );

        // Sheet body deformation: bounded flat sheet over [0,10]^2 deformed onto the dome.
        let flat = flat_sheet_surface(10.0, 10.0);
        let (sheet, _f) = sheet_on(&mut k, flat, 1e-6).unwrap();
        let deformed_sheet = deform_brep(&mut k, &sheet, &map, &DeformOptions::default()).unwrap();
        let faces = brep_faces(&deformed_sheet, None).unwrap();
        assert_eq!(faces.len(), 1);
        let face_srf = deformed_sheet
            .face(faces[0])
            .unwrap()
            .surface
            .as_ref()
            .unwrap();
        let center_pt = face_srf.evaluate_point(&k, Point2::new(0.5, 0.5)).unwrap();
        assert!(
            (center_pt.z - 3.0).abs() < 1e-2,
            "expected deformed sheet center z ≈ 3.0, got {}",
            center_pt.z
        );
    }

    #[test]
    fn cell_interior_bump_vanishing_on_initial_grid_lines_is_captured() {
        let mut k = Kernel::new(&KernelOptions::default());
        let flat = flat_sheet_surface(10.0, 10.0);
        let (sheet, _f) = sheet_on(&mut k, flat, 1e-6).unwrap();

        // Build a smooth cubic B-spline control surface on [0, 1]^2 with a localized bump
        // strictly inside the first cell [0, 0.25] x [0, 0.25], vanishing identically on
        // every initial 5x5 grid line u, v ∈ {0.0, 0.25, 0.5, 0.75, 1.0}.
        // With clamped cubic knot vector [0,0,0,0, 0.25, 0.25, 0.25, 1,1,1,1] (Wait: C^0 at
        // 0.25 gives support [0, 0.25]; even smoother: C^2 clamped cubic with knots
        // [0,0,0,0, 0.0625, 0.125, 0.1875, 0.25, 0.5, 0.75, 1,1,1,1] -> single B-spline
        // basis function B_{1,3} is C^2 smooth and strictly supported on [0, 0.25]!).
        let knots = vec![
            0.0, 0.0, 0.0, 0.0, 0.0625, 0.125, 0.1875, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0,
        ];
        // Greville abscissae for exact linear x(u), y(v) parameterization.
        let n_cp = knots.len() - 4; // 10 control points
        let greville: Vec<f64> = (0..n_cp)
            .map(|i| (knots[i + 1] + knots[i + 2] + knots[i + 3]) / 3.0)
            .collect();
        // Basis function index 3 has support [knots[3], knots[7]] = [0.0, 0.25]!
        // It is C^2 smooth everywhere, vanishes identically at u = 0 and u >= 0.25,
        // and peaks inside (0, 0.25) near u = 0.125!
        let mut grid = Vec::new();
        for iu in 0..n_cp {
            let mut row = Vec::new();
            for iv in 0..n_cp {
                let z = if iu == 3 && iv == 3 { 4.0 } else { 0.0 };
                row.push(CPoint::from_point(Vec3::new(
                    greville[iu] * 10.0,
                    greville[iv] * 10.0,
                    z,
                )));
            }
            grid.push(row);
        }
        let nurb = NurbSurface::new(grid, 3, 3, knots.clone(), knots).unwrap();
        let control = Surface::new(SurfaceKind::BSpline(BSplineSurface::from_nurb(nurb, false)));
        let base = xy_plane();
        let base_dom = Extent2d::from_bounds(0.0, 0.0, 10.0, 10.0);
        let ctrl_dom = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);

        let map = SurfaceToSurfaceMap::new(
            &base,
            base_dom,
            &control,
            ctrl_dom,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Normal,
                map_mode: MapMode::Translate,
                scale: 1.0,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();

        // Confirm the bump is strictly nonzero inside the first cell at (1.25, 1.25)
        // while vanishing on the initial 5x5 grid lines.
        let expected_peak = map.map_point(&k, Point3::new(1.25, 1.25, 0.0)).unwrap();
        assert!(
            expected_peak.z > 0.5,
            "bump should be substantial: {}",
            expected_peak.z
        );
        assert!(
            map.map_point(&k, Point3::new(2.5, 2.5, 0.0))
                .unwrap()
                .z
                .abs()
                < 1e-12
        );

        let tol = 1e-2;
        let deformed = deform_brep(
            &mut k,
            &sheet,
            &map,
            &DeformOptions {
                tolerance: tol,
                faces: None,
            },
        )
        .unwrap();
        let faces = brep_faces(&deformed, None).unwrap();
        let face_srf = deformed.face(faces[0]).unwrap().surface.as_ref().unwrap();
        let got_peak = face_srf
            .evaluate_point(&k, Point2::new(0.125, 0.125))
            .unwrap();
        assert!(
            (got_peak.z - expected_peak.z).abs() <= tol,
            "interior bump missed: got z={}, expected z={}",
            got_peak.z,
            expected_peak.z
        );
    }

    #[test]
    fn zero_scale_and_identity_preserve_exact_cylinder_analytics() {
        let mut k = Kernel::new(&KernelOptions::default());
        let cyl = create_cylinder(&mut k, Point3::new(5.0, 5.0, 0.0), 3.0, 4.0).unwrap();
        let (mut base_sheet, base_f) =
            sheet_on(&mut k, flat_sheet_surface(10.0, 10.0), 1e-6).unwrap();
        let (mut dome_sheet, dome_f) =
            sheet_on(&mut k, dome_surface(10.0, 10.0, 3.0), 1e-6).unwrap();

        // Zero scale on a non-trivial dome still preserves exact cylinder/circle analytics.
        let zero_out = deform_brep_by_surface(
            &mut k,
            &cyl,
            &mut base_sheet,
            base_f,
            &mut dome_sheet,
            dome_f,
            SurfaceToSurfaceOptions {
                scale: 0.0,
                ..SurfaceToSurfaceOptions::default()
            },
            &DeformOptions::default(),
        )
        .unwrap();
        let has_exact_cone = brep_faces(&zero_out, None).unwrap().into_iter().any(|f| {
            matches!(
                zero_out.face(f).unwrap().surface.as_ref().unwrap().kind(),
                SurfaceKind::Cone(_)
            )
        });
        assert!(
            has_exact_cone,
            "zero scale must preserve exact analytic cylinder face"
        );

        // Identity map (base == control) at scale = 1.0 also preserves exact cylinder analytics.
        let (mut base_sheet_2, base_f_2) =
            sheet_on(&mut k, flat_sheet_surface(10.0, 10.0), 1e-6).unwrap();
        let id_out = deform_brep_by_surface(
            &mut k,
            &cyl,
            &mut base_sheet,
            base_f,
            &mut base_sheet_2,
            base_f_2,
            SurfaceToSurfaceOptions::default(),
            &DeformOptions::default(),
        )
        .unwrap();
        let has_exact_cone_id = brep_faces(&id_out, None).unwrap().into_iter().any(|f| {
            matches!(
                id_out.face(f).unwrap().surface.as_ref().unwrap().kind(),
                SurfaceKind::Cone(_)
            )
        });
        assert!(
            has_exact_cone_id,
            "identity map must preserve exact analytic cylinder face"
        );
    }

    #[test]
    fn directional_projection_rejects_misses_and_accepts_tiny_scale_directions() {
        let k = Kernel::new(&KernelOptions::default());
        assert!(is_valid_direction(Vec3::new(0.0, 0.0, 1e-13)));
        assert!(is_valid_direction(Vec3::new(0.0, 0.0, 1e200)));
        assert!(!is_valid_direction(Vec3::new(0.0, 0.0, 0.0)));
        assert!(!is_valid_direction(Vec3::new(f64::NAN, 0.0, 1.0)));

        let base = xy_plane();
        let dom = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);
        let map = SurfaceToSurfaceMap::new(
            &base,
            dom,
            &base,
            dom,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1e-13)),
                map_mode: MapMode::Translate,
                scale: 1.0,
                tolerance: 1e-4,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();
        // Interior hit succeeds.
        let hit = map.map_point(&k, Point3::new(0.5, 0.5, 1.0)).unwrap();
        assert!((hit - Point3::new(0.5, 0.5, 1.0)).length() < 1e-9);
        // Ray through (2, 0.5, 1) along +Z misses [0, 1]^2 and must be rejected.
        assert!(map.map_point(&k, Point3::new(2.0, 0.5, 1.0)).is_err());
    }

    /// The dome lift `Φ(x, y, z) = (x, y, z + h(x, y))`, `h` the dome over [0, 10]² (peak 3):
    /// the xy plane as base (projected onto along its normal), the dome as control, Translate.
    fn dome_lift_map<'a>(base: &'a Surface, dome: &'a Surface) -> SurfaceToSurfaceMap<'a> {
        SurfaceToSurfaceMap::new(
            base,
            Extent2d::from_bounds(0.0, 0.0, 10.0, 10.0),
            dome,
            Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0),
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Normal,
                map_mode: MapMode::Translate,
                scale: 1.0,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap()
    }

    /// A map with its second-order enclosure hidden: the fit proofs as they were before it.
    struct FirstOrderOnly<'m>(&'m dyn SpaceMap);

    impl SpaceMap for FirstOrderOnly<'_> {
        fn map_point(&self, k: &Kernel, p: Point3) -> Result<Point3> {
            self.0.map_point(k, p)
        }
        fn enclose_box(&self, k: &Kernel, p_box: Box3) -> Result<Option<Box3>> {
            self.0.enclose_box(k, p_box)
        }
        fn enclose_jet(
            &self,
            k: &Kernel,
            p_box: Box3,
        ) -> Result<Option<crate::deform::JetEnclosure>> {
            self.0.enclose_jet(k, p_box)
        }
    }

    fn assert_encloses(what: &str, (lo, hi): (f64, f64), want: f64) {
        assert!(
            lo <= want + 1e-9 && hi >= want - 1e-9 && hi - lo < 1e-6,
            "{what} = ({lo}, {hi}), want {want}"
        );
    }

    /// With `h = 48 u(1-u) v(1-v)`, `u = x/10`, `v = y/10`, at (4, 3): `h_x = 0.2016`,
    /// `h_y = 0.4608`, `h_xx = -0.2016`, `h_xy = 0.0384`, `h_yy = -0.2304`. The lift's
    /// second-order enclosure holds `J = I + e_z ⊗ ∇h` and `H_z = ∇²h`. A curved base (either
    /// projection: along a direction its root can jump between grid seeds inside one box) and
    /// `NormalToNormal` give none.
    #[test]
    fn second_jet_encloses_the_dome_lift_derivatives() {
        let k = Kernel::new(&KernelOptions::default());
        let base = xy_plane();
        let dome = dome_surface(10.0, 10.0, 3.0);
        let lift = dome_lift_map(&base, &dome);
        let p = [(4.0, 4.0), (3.0, 3.0), (0.5, 0.5)];
        let grad = [0.2016, 0.4608, 0.0];
        let hess_z = [[-0.2016, 0.0384, 0.0], [0.0384, -0.2304, 0.0], [0.0; 3]];

        let (jac, hess) = lift.enclose_second_jet(&k, p).unwrap().unwrap();
        for (r, (jrow, hrow)) in jac.iter().zip(hess.iter()).enumerate() {
            for (c, &j) in jrow.iter().enumerate() {
                let eye = if r == c { 1.0 } else { 0.0 };
                let want = if r == 2 { eye + grad[c] } else { eye };
                assert_encloses(&format!("J[{r}][{c}]"), j, want);
            }
            for (a, row) in hrow.iter().enumerate() {
                for (b, &h) in row.iter().enumerate() {
                    let want = if r == 2 { hess_z[a][b] } else { 0.0 };
                    assert_encloses(&format!("H[{r}][{a}][{b}]"), h, want);
                }
            }
        }

        let flat = flat_sheet_surface(10.0, 10.0);
        let unit = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);
        for (projection, map_mode) in [
            (ProjectionMode::Normal, MapMode::Translate),
            (
                ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1.0)),
                MapMode::Translate,
            ),
            (
                ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1.0)),
                MapMode::NormalToNormal,
            ),
        ] {
            let map = SurfaceToSurfaceMap::new(
                &dome,
                unit,
                &flat,
                unit,
                SurfaceToSurfaceOptions {
                    projection,
                    map_mode,
                    ..SurfaceToSurfaceOptions::default()
                },
            )
            .unwrap();
            assert!(map.enclose_second_jet(&k, p).unwrap().is_none());
        }
    }

    /// A degree-1 curve with a kink at t = 0.5: its second derivative is zero on both sides,
    /// so over a span across the kink the Taylor remainder would miss the slope jump. That
    /// span gives no second-order jet; a span ending on the kink does.
    #[test]
    fn curve_second_jet_refuses_a_span_across_a_slope_jump() {
        let pts = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
            .map(|(x, y)| CPoint::from_point(Vec3::new(x, y, 0.0)))
            .to_vec();
        let nurb = NurbCurve::new(pts, 1, vec![0.0, 0.0, 0.5, 1.0, 1.0]).unwrap();
        let kinked = Curve::new(CurveKind::BSpline(BSplineCurve::from_nurb(nurb, 3, false)));
        assert!(curve_jet2_ivl(&kinked, Ivl::new(0.25, 0.75))
            .unwrap()
            .is_none());
        assert!(curve_jet2_ivl(&kinked, Ivl::new(0.0, 0.5))
            .unwrap()
            .is_some());
    }

    /// Along Z onto the xy plane with control `C(u, v) = (u, v, u)`: `Φ(x, y, z) = (x, y,
    /// z + x)`. Next to a seed of the grid search (4/9, 4/9) the iterative projection
    /// stopped on the seed within its tolerance; the planar base now uses the exact affine
    /// projection, the one the enclosures hold.
    #[test]
    fn plane_base_map_point_is_the_enclosed_affine_projection() {
        let k = Kernel::new(&KernelOptions::default());
        let base = xy_plane();
        let grid = (0..=1_i32)
            .map(|iu| {
                let u = f64::from(iu);
                (0..=1_i32)
                    .map(|iv| CPoint::from_point(Vec3::new(u, f64::from(iv), u)))
                    .collect()
            })
            .collect();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        let nurb = NurbSurface::new(grid, 1, 1, knots.clone(), knots).unwrap();
        let control = Surface::new(SurfaceKind::BSpline(BSplineSurface::from_nurb(nurb, false)));
        let unit = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);
        let map = SurfaceToSurfaceMap::new(
            &base,
            unit,
            &control,
            unit,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1.0)),
                map_mode: MapMode::Translate,
                scale: 1.0,
                tolerance: 0.01,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();
        let (x, y) = (4.0 / 9.0 + 1e-6, 4.0 / 9.0);
        let q = map.map_point(&k, Point3::new(x, y, 0.5)).unwrap();
        let want = 0.5 + x;
        assert!(
            (q.x - x).abs() < 1e-12 && (q.y - y).abs() < 1e-12 && (q.z - want).abs() < 1e-12,
            "{q:?}, want z {want}"
        );
        let phi = map
            .enclose_box(&k, [(x, x), (y, y), (0.5, 0.5)])
            .unwrap()
            .unwrap();
        assert!(phi[2].0 <= q.z && q.z <= phi[2].1, "{phi:?} vs {}", q.z);
    }

    /// A 2 × 2 × 1 box lifted onto the dome certifies within 1e-4 mm and keeps its
    /// volume (points move along Z only). With the first-order bound alone it ran out of its
    /// sample budget (`dome_lift_timings_first_and_second_order`).
    #[test]
    fn dome_lift_certifies_within_a_tenth_of_a_micron() {
        let mut k = Kernel::new(&KernelOptions::default());
        let base = xy_plane();
        let dome = dome_surface(10.0, 10.0, 3.0);
        let map = dome_lift_map(&base, &dome);
        let bx = create_box(&mut k, Point3::new(4.0, 4.0, 0.0), 2.0, 2.0, 1.0).unwrap();
        let options = DeformOptions {
            tolerance: 1e-4,
            faces: None,
        };
        let mut lifted = deform_brep(&mut k, &bx, &map, &options).unwrap();
        let vol = brep_volume_default(&k, &mut lifted, 1e-9).unwrap();
        assert!((vol - 4.0).abs() < 1e-3, "volume {vol}");
    }

    /// Timings of the dome lift with the first-order bound alone and with the second-order
    /// one, at 1e-3 and 1e-4 mm. Run by hand, one thread:
    /// `cargo test -p solidcore-kernel --lib -- dome_lift_timings --ignored --nocapture --test-threads=1`.
    #[test]
    #[ignore = "timing comparison, run by hand"]
    fn dome_lift_timings_first_and_second_order() {
        let mut k = Kernel::new(&KernelOptions::default());
        let base = xy_plane();
        let dome = dome_surface(10.0, 10.0, 3.0);
        let map = dome_lift_map(&base, &dome);
        let first = FirstOrderOnly(&map);
        let bx = create_box(&mut k, Point3::new(4.0, 4.0, 0.0), 2.0, 2.0, 1.0).unwrap();
        for tolerance in [1e-3, 1e-4] {
            let options = DeformOptions {
                tolerance,
                faces: None,
            };
            for (name, m) in [
                ("first order", &first as &dyn SpaceMap),
                ("second order", &map as &dyn SpaceMap),
            ] {
                let start = std::time::Instant::now();
                let outcome = match deform_brep(&mut k, &bx, m, &options) {
                    Ok(_) => "certified".to_owned(),
                    Err(e) => format!("refused ({e})"),
                };
                println!(
                    "TIMING dome lift, tolerance {tolerance:e}, {name}: {outcome} in {:.2} s",
                    start.elapsed().as_secs_f64()
                );
            }
        }
    }

    /// Projected along a direction onto a plane, a box well inside the domain is enclosed (its
    /// point and first-order enclosures), and a box lifted along that direction deforms: inside
    /// the domain the clamp adds no slack. It used to add `round_up(0.0)`, which sent every box
    /// to the miss check, so no box over a plane could be enclosed.
    #[test]
    fn directional_projection_encloses_a_box_inside_the_domain() {
        let mut k = Kernel::new(&KernelOptions::default());
        let base = xy_plane();
        let dom = Extent2d::from_bounds(0.0, 0.0, 10.0, 10.0);
        let map = SurfaceToSurfaceMap::new(
            &base,
            dom,
            &base,
            dom,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1.0)),
                map_mode: MapMode::Translate,
                scale: 1.0,
                tolerance: 1e-4,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();
        let cell = [(2.0, 3.0), (2.0, 3.0), (0.0, 1.0)];
        assert!(
            map.enclose_box(&k, cell).unwrap().is_some(),
            "box enclosure"
        );
        assert!(
            map.enclose_jet(&k, cell).unwrap().is_some(),
            "jet enclosure"
        );

        let bx = create_box(&mut k, Point3::new(2.0, 2.0, 0.0), 6.0, 6.0, 1.0).unwrap();
        let options = DeformOptions {
            tolerance: 1e-4,
            faces: None,
        };
        let mut out = deform_brep(&mut k, &bx, &map, &options).unwrap();
        let vol = brep_volume_default(&k, &mut out, 1e-9).unwrap();
        assert!((vol - 36.0).abs() < 1e-6, "volume {vol}");
    }

    #[test]
    fn oblique_direction_normal_to_normal_on_one_plane_is_not_the_identity() {
        let mut k = Kernel::new(&KernelOptions::default());
        let options = SurfaceToSurfaceOptions {
            projection: ProjectionMode::Direction(Vec3::new(1.0, 0.0, 1.0)),
            map_mode: MapMode::NormalToNormal,
            scale: 1.0,
            tolerance: 1e-4,
            ..SurfaceToSurfaceOptions::default()
        };
        // Along d = (1, 0, 1)/√2 onto z = 0 and back up the normal: (x, y, z) goes to
        // (x - z, y, ±√2 z), a shear that scales volumes by √2.
        let base = xy_plane();
        let dom = Extent2d::from_bounds(0.0, 0.0, 10.0, 10.0);
        let map = SurfaceToSurfaceMap::new(&base, dom, &base, dom, options).unwrap();
        let q = map.map_point(&k, Point3::new(5.0, 5.0, 1.0)).unwrap();
        let root2 = std::f64::consts::SQRT_2;
        let close = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert!(
            close(q.x, 4.0) && close(q.y, 5.0) && close(q.z.abs(), root2),
            "{q:?}"
        );

        // Through `deform_brep_by_surface` the box is sheared, not returned as it is.
        let (mut base_sheet, base_f) = sheet_on(&mut k, xy_plane(), 1e-6).unwrap();
        let (mut control_sheet, control_f) = sheet_on(&mut k, xy_plane(), 1e-6).unwrap();
        let bx = create_box(&mut k, Point3::new(4.0, 4.0, 0.0), 2.0, 2.0, 1.0).unwrap();
        let deform = DeformOptions {
            tolerance: 1e-4,
            faces: None,
        };
        let mut out = deform_brep_by_surface(
            &mut k,
            &bx,
            &mut base_sheet,
            base_f,
            &mut control_sheet,
            control_f,
            options,
            &deform,
        )
        .unwrap();
        let vol = brep_volume_default(&k, &mut out, 1e-9).unwrap();
        assert!((vol - 4.0 * root2).abs() < 1e-6, "volume {vol}");
    }

    /// tangency-labs/solidcraft#27930: along `+Z` onto a sheet folded over `x`, `map_point`
    /// takes the root Newton reaches from the nearest node of its 10 × 10 grid, and at
    /// `v = 4/9` the nodes `u = 2/9` and `u = 7/9` nearly tie: just above the tie in `x` it
    /// takes `u ≈ 0.222`, just below it `u ≈ 0.778`. A box over the tie was enclosed around
    /// its middle's root alone, so a fit through that root could be certified while
    /// `map_point` sent part of the cell half a unit away. The second hit now refuses the
    /// enclosures, and the fit is not certified.
    #[test]
    fn directional_projection_refuses_a_box_where_map_point_takes_another_root() {
        let k = Kernel::new(&KernelOptions::default());
        let a = 0.500_001;
        let base = folded_sheet(a);
        let control = flat_sheet_surface(1.0, 1.0);
        let dom = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);
        let map = SurfaceToSurfaceMap::new(
            &base,
            dom,
            &control,
            dom,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1.0)),
                map_mode: MapMode::Translate,
                scale: 1.0,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();

        // The `x` where the nodes `u = 2/9` and `u = 7/9` tie at `v = 4/9`.
        let (d2, d7) = (2.0 / 9.0 - a, 7.0 / 9.0 - a);
        let tie = 0.5 * (d2 * d2 + d7 * d7);
        let y = 4.0 / 9.0;
        // Translate onto `C(u, v) = (u, v, 0)` sends `P` to `(u, P.y, P.z - u)`.
        let above = map.map_point(&k, Point3::new(tie + 1e-4, y, 0.5)).unwrap();
        let below = map.map_point(&k, Point3::new(tie - 1e-4, y, 0.5)).unwrap();
        let root_above = a - (tie + 1e-4).sqrt();
        let root_below = a + (tie - 1e-4).sqrt();
        assert!((above.x - root_above).abs() < 1e-6, "{above:?}");
        assert!((below.x - root_below).abs() < 1e-6, "{below:?}");

        // The fold keeps the whole-domain shortcut off, so the search for a second hit runs.
        assert!(map.direction_global_contraction(&k).unwrap().is_none());

        let (x0, y0) = (tie - 1e-4, y - 1e-4);
        let cell = [(x0, tie + 3e-4), (y0, y + 1e-4), (0.5, 0.5)];
        assert!(
            map.enclose_box(&k, cell).unwrap().is_none(),
            "box enclosure"
        );
        assert!(
            map.enclose_jet(&k, cell).unwrap().is_none(),
            "jet enclosure"
        );

        // A fit through the `u ≈ 0.222` root, the one the cell's middle (above the tie) takes.
        let corner = |s: f64, t: f64| Vec3::new(x0 + 4e-4 * s, y0 + 2e-4 * t, 0.5);
        let orig = bilinear_sheet(corner);
        let fitted = bilinear_sheet(|s, t| {
            let p = corner(s, t);
            let u = a - p.x.sqrt();
            Vec3::new(u, p.y, p.z - u)
        });
        // Below the tie `map_point` takes the other root, half a unit from the fit.
        let p = orig.evaluate_point(&k, Point2::new(0.0, 0.5)).unwrap();
        let q = fitted.evaluate_point(&k, Point2::new(0.0, 0.5)).unwrap();
        let off = (map.map_point(&k, p).unwrap() - q).length();
        assert!(off > 0.5, "map_point is {off} from the fit there");
        let span = [0.0, 1.0];
        let outcome = certify_surface_fit(&k, &orig, &fitted, &span, &span, &map, 1e-3);
        assert!(
            !matches!(outcome, Ok(CertOutcome::Certified(_))),
            "a fit over two roots was certified"
        );
    }

    /// Along `+Z` a line meets the dome once, so the whole-domain contraction skips the
    /// search for a second hit; the box enclosure still holds every `map_point`.
    #[test]
    fn directional_projection_onto_a_dome_encloses_without_the_search() {
        let k = Kernel::new(&KernelOptions::default());
        let dome = dome_surface(10.0, 10.0, 3.0);
        let flat = flat_sheet_surface(10.0, 10.0);
        let unit = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);
        let map = SurfaceToSurfaceMap::new(
            &dome,
            unit,
            &flat,
            unit,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1.0)),
                map_mode: MapMode::Translate,
                scale: 1.0,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();
        let found = map.direction_global_contraction(&k).unwrap();
        assert!(found.is_some_and(|(_, q)| q < 1e-6), "{found:?}");
        let cell = [(4.0, 4.2), (3.0, 3.2), (0.5, 0.7)];
        let phi = map.enclose_box(&k, cell).unwrap().expect("enclosed");
        for x in [4.0, 4.1, 4.2] {
            for y in [3.0, 3.2] {
                for z in [0.5, 0.7] {
                    let q = map.map_point(&k, Point3::new(x, y, z)).unwrap();
                    for (c, (lo, hi)) in [q.x, q.y, q.z].into_iter().zip(phi) {
                        assert!(lo <= c && c <= hi, "{q:?} outside {phi:?}");
                    }
                }
            }
        }
    }

    /// Cost of the hit proof: a 2 × 2 × 1 box under the dome of #27905 (peak 3 over
    /// [0, 10]²) flattened along `+Z` onto the xy sheet, `Φ = (x, y, z - h(x, y))`, at
    /// 1e-3 and 1e-4 mm, three runs each. Run by hand, one thread:
    /// `cargo test -p solidcore-deform --profile goldens --lib -- dome_flatten_direction_timing --ignored --nocapture --test-threads=1`.
    #[test]
    #[ignore = "timing, run by hand"]
    fn dome_flatten_direction_timing() {
        let mut k = Kernel::new(&KernelOptions::default());
        let dome = dome_surface(10.0, 10.0, 3.0);
        let flat = flat_sheet_surface(10.0, 10.0);
        let unit = Extent2d::from_bounds(0.0, 0.0, 1.0, 1.0);
        let map = SurfaceToSurfaceMap::new(
            &dome,
            unit,
            &flat,
            unit,
            SurfaceToSurfaceOptions {
                projection: ProjectionMode::Direction(Vec3::new(0.0, 0.0, 1.0)),
                map_mode: MapMode::Translate,
                scale: 1.0,
                ..SurfaceToSurfaceOptions::default()
            },
        )
        .unwrap();
        let bx = create_box(&mut k, Point3::new(4.0, 4.0, 0.0), 2.0, 2.0, 1.0).unwrap();
        for tolerance in [1e-3, 1e-4] {
            let options = DeformOptions {
                tolerance,
                faces: None,
            };
            for run in 1..=3 {
                let start = std::time::Instant::now();
                let result = deform_brep(&mut k, &bx, &map, &options);
                let secs = start.elapsed().as_secs_f64();
                let outcome = match result {
                    Ok(mut out) => match brep_volume_default(&k, &mut out, 1e-9) {
                        Ok(vol) => format!("certified, volume {vol:.6}"),
                        Err(e) => format!("certified, volume failed ({e})"),
                    },
                    Err(e) => format!("refused ({e})"),
                };
                println!(
                    "TIMING dome flatten Direction, tolerance {tolerance:e}, run {run}: {outcome} in {secs:.3} s"
                );
            }
        }
    }
}
