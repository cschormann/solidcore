//! Space deformations of B-rep bodies and faces (surface morphing).
//!
//! A deformation is defined by a continuous 3D space map [`SpaceMap`] that sends any point
//! `P` in 3D space to a deformed point `P' = Φ(P)`. [`brep::deform_brep`] applies any
//! [`SpaceMap`] to a whole [`crate::topology::Brep`] or a selected subset of its faces by
//! mapping vertices, refitting face surfaces over their active parameter domains so existing
//! 2D trim curves stay parameterized in the same space, refitting edge curves to match the
//! mapped vertices, certifying every fitted surface cell, edge span, shared boundary edge,
//! and UV trim curve with rounded interval enclosures, and rebuilding region topology.
//!
//! Currently implemented space maps:
//! - [`bend_map::BendMap`]: bends space round an axis, keeping lengths on a neutral plane.
//! - [`twist_map::TwistMap`]: twists space about an axis, between a start and an end along it.
//! - [`surface_map::SurfaceToSurfaceMap`]: morphs geometry relative to a base surface onto
//!   a target surface.

pub mod bend_map;
pub mod brep;
pub mod law;
mod straight;
pub mod surface_map;
pub mod taper_map;
pub mod twist_map;

use crate::error::Result;
use crate::kernel::Kernel;
use crate::math::Point3;

pub use bend_map::{bend_brep, check_turn, BendMap, Neutral, PARALLEL_TO_ROUNDING};
pub use brep::{deform_brep, deform_brep_by_surface, DeformOptions};
pub use law::{Continuity, Law};
pub use surface_map::{
    is_valid_direction, MapMode, ProjectionMode, SurfaceToSurfaceMap, SurfaceToSurfaceOptions,
};
pub use taper_map::TaperMap;
pub use twist_map::TwistMap;

/// Closed 3D interval box `[x, y, z]`, each coordinate stored as `(lo, hi)`.
pub type Box3 = [(f64, f64); 3];

/// Closed 3×3 Jacobian interval enclosure `J[row][col]` (`∂Φ_row / ∂x_col`).
pub type Jacobian3 = [[(f64, f64); 3]; 3];

/// Centred first-order enclosure of `Φ` over a 3D box `X` about its midpoint `m`:
/// for every `P ∈ X`, `Φ(P) - Φ(m) ∈ J · (P - m) + slack`.
pub type JetEnclosure = (Jacobian3, Box3);

/// Closed 3×3×3 Hessian interval enclosure `H[row][a][b]` (`∂²Φ_row / ∂x_a ∂x_b`).
pub type Hessian3 = [[[(f64, f64); 3]; 3]; 3];

/// Enclosures `(J, H)` of `Φ`'s first and second partial derivatives at every point of a
/// 3D box.
pub type SecondJetEnclosure = (Jacobian3, Hessian3);

/// Third derivatives over a box: `T[i][j][k][l]` encloses `∂³Φ_i / ∂x_j ∂x_k ∂x_l`.
pub type Third3 = [[[[(f64, f64); 3]; 3]; 3]; 3];

/// [`SecondJetEnclosure`] with the third derivatives ([`SpaceMap::enclose_third_jet`]).
pub type ThirdJetEnclosure = (Jacobian3, Hessian3, Third3);

/// A deterministic 3D space deformation `Φ: R³ -> R³`.
pub trait SpaceMap {
    /// Map a 3D point `p` to its deformed position.
    ///
    /// # Errors
    ///
    /// Returns [`crate::SolidError`] if evaluation or projection fails or produces a
    /// non-finite coordinate.
    fn map_point(&self, k: &Kernel, p: Point3) -> Result<Point3>;

    /// Certified outward-rounded enclosure of `Φ(P)` over every `P` in `p_box`.
    ///
    /// Returns `Ok(None)` when this map cannot certify an enclosure over `p_box` (the
    /// caller refines `p_box` or refuses the operation rather than sampling).
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation and underlying geometry evaluation errors.
    fn enclose_box(&self, k: &Kernel, p_box: Box3) -> Result<Option<Box3>> {
        let _ = (k, p_box);
        Ok(None)
    }

    /// Certified outward-rounded first-order enclosure `(J, slack)` of `Φ` over `p_box`
    /// about its midpoint `m = 0.5 * (lo + hi)`, such that for all `P ∈ p_box`,
    /// `Φ(P) - Φ(m) ∈ J · (P - m) + slack`.
    ///
    /// Returns `Ok(None)` when the map cannot establish a smooth/piecewise-smooth
    /// first-order enclosure on `p_box`.
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation and underlying geometry evaluation errors.
    fn enclose_jet(&self, k: &Kernel, p_box: Box3) -> Result<Option<JetEnclosure>> {
        let _ = (k, p_box);
        Ok(None)
    }

    /// Certified outward-rounded enclosures `(J, H)` of `Φ`'s first and second partial
    /// derivatives over `p_box`, for a map that is continuously differentiable on all of
    /// `p_box` (no clamping or kink inside it) and twice differentiable piece by piece: `H`
    /// encloses the second partials of every piece, which is all the integral form of the
    /// Taylor remainder needs. `Φ` must be the map [`SpaceMap::map_point`] evaluates.
    ///
    /// The fit proofs use it for a second-order (Taylor) bound, whose overestimate shrinks
    /// with the cube of the cell size instead of the square. Returns `Ok(None)` (the default)
    /// where the map cannot give one; the proofs then keep the first-order
    /// [`SpaceMap::enclose_jet`] bound alone.
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation and underlying geometry evaluation errors.
    fn enclose_second_jet(&self, k: &Kernel, p_box: Box3) -> Result<Option<SecondJetEnclosure>> {
        let _ = (k, p_box);
        Ok(None)
    }

    /// Prototype (lattice-deform): the map as one that may be shared between threads, where
    /// it is (`Some(self)` from an implementation that is `Sync`). [`deform_brep`] then refits
    /// the faces' surfaces beside each other on the kernel's workers
    /// ([`solidcore_kernel::work_out_beside`]), taking the answers in face order, so the
    /// result is the same as refitting them one after another. `None` (the default) keeps
    /// every refit on the calling thread.
    fn as_sync(&self) -> Option<&(dyn SpaceMap + Sync)> {
        None
    }

    /// [`SpaceMap::enclose_second_jet`] with the third derivatives over `p_box`, for a fit
    /// certificate one order higher: `None` (the default) where the map gives none, and the
    /// certificate keeps its second-order bound.
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation and underlying geometry evaluation errors.
    fn enclose_third_jet(&self, k: &Kernel, p_box: Box3) -> Result<Option<ThirdJetEnclosure>> {
        let _ = (k, p_box);
        Ok(None)
    }

    /// The exact image of `surface` over `domain` (a face's parameter box), as one of the
    /// kernel's own surfaces, where the map knows one: a bend takes a plane parallel to its
    /// neutral plane to a cylinder about its axis. The image may be parameterized its own way
    /// ([`brep::deform_brep`] projects the face's trims onto it again), but it must hold every
    /// `Φ(P)` for `P` on `surface` over `domain`, with its normal where `Φ` takes the surface's.
    /// Such a face needs no refit and no fit certificate: its edges are still refitted and
    /// certified, and the trims projected onto it are checked against them.
    ///
    /// Returns `Ok(None)` (the default) where the map knows no exact image.
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation and underlying geometry evaluation errors.
    fn exact_surface(
        &self,
        k: &Kernel,
        surface: &crate::surface::surface::p2::Surface,
        domain: &crate::geom::extent2d::Extent2d,
    ) -> Result<Option<crate::surface::surface::p2::Surface>> {
        let _ = (k, surface, domain);
        Ok(None)
    }

    /// The exact image of an edge's `curve` over `interval`, as one of the kernel's own
    /// curves, with the interval of the image that the edge then uses (start to start, end to
    /// end), where the map knows one: a bend takes a line along the part to a circular arc.
    /// Such an edge needs no refit and no fit certificate; the trims are still checked
    /// against it.
    ///
    /// Returns `Ok(None)` (the default) where the map knows no exact image.
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation and underlying geometry evaluation errors.
    fn exact_curve(
        &self,
        k: &Kernel,
        curve: &crate::curve::curve::p2::Curve,
        interval: crate::geom::extent1d::Extent1d,
    ) -> Result<
        Option<(
            crate::curve::curve::p2::Curve,
            crate::geom::extent1d::Extent1d,
        )>,
    > {
        let _ = (k, curve, interval);
        Ok(None)
    }

    /// Unit directions the map keeps straight, with how far it stretches over `p_box`:
    /// `(cs, L)` such that, for each `c` in `cs`, `Φ(p + λ c) = Φ(p) + λ (Φ(p + c) - Φ(p))` for every point `p` and
    /// every `λ` (a line along `c` goes to a line, evenly), and `|Φ(p) - Φ(q)| <= L |p - q|`
    /// for `p`, `q` in `p_box`. A bend keeps its neutral plane's normal and its axis straight.
    ///
    /// A face ruled along `c` then goes to the ruled surface between its two bent edge lines
    /// ([`brep::deform_brep`]), which needs only those two curves fitted and proved.
    ///
    /// Returns `Ok(None)` (the default) where the map keeps no direction straight.
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation.
    fn straight_directions(&self, k: &Kernel, p_box: Box3) -> Result<Option<(Vec<[f64; 3]>, f64)>> {
        let _ = (k, p_box);
        Ok(None)
    }

    /// For a map that keeps a whole family of directions straight (a twist keeps every
    /// direction square to its axis), where [`SpaceMap::straight_directions`] gives none: the
    /// kept direction nearest the unit direction `dir`, with the stretch bound over `p_box`,
    /// as [`SpaceMap::straight_directions`] gives them. `None` (the default) where no kept
    /// direction is near `dir`.
    ///
    /// # Errors
    ///
    /// Propagates kernel cancellation.
    fn straight_direction_near(
        &self,
        k: &Kernel,
        p_box: Box3,
        dir: [f64; 3],
    ) -> Result<Option<([f64; 3], f64)>> {
        let _ = (k, p_box, dir);
        Ok(None)
    }

    /// For a map that is smooth only piece by piece (a twist, whose rate jumps at its start and
    /// end): its pieces, each a map smooth everywhere that agrees with this one on part of
    /// space. A face or edge is fitted and proved against a piece that differs from this map
    /// by next to nothing on it ([`SpaceMap::piece_gap`]). Empty (the default) for a map that
    /// is its own one piece.
    fn pieces(&self) -> Vec<Box<dyn SpaceMap + '_>> {
        Vec::new()
    }

    /// A bound on `|piece(P) - Φ(P)|` over every `P` in `p_box`, for the piece numbered `piece`
    /// in [`SpaceMap::pieces`]; `None` where there is none (no such piece, or a box it cannot
    /// bound).
    fn piece_gap(&self, piece: usize, p_box: Box3) -> Option<f64> {
        let _ = (piece, p_box);
        None
    }
}
