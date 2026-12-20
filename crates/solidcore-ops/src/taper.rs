//! Tapering a solid or sheet body along an axis, between a start and an end along it.
//!
//! Ops validates the options, splits the body's faces at the planes square to the axis where
//! the taper starts and ends (the taper creases there, and each face must lie on one side:
//! [`solidcore::deform::TaperMap`]), converts through `solidcore-convert`, calls
//! [`solidcore::deform::deform_brep`] with the map, enforces the result contract via
//! [`crate::body::finish_under`] and converts the result back to a
//! [`solidcore_record::brep::Brep`]; all geometric computation lives in `solidcore`.

use solidcore::deform::{deform_brep, DeformOptions, TaperMap};
pub use solidcore::deform::{Continuity, Law};
use solidcore_convert::brep::{to_kernel, to_record, Unsupported};
use solidcore_record::brep::Brep as Record;
use solidcore_record::brep::Surface as RecordSurface;

use crate::body::{finish_under, refused, Body, Contract, Expect};
use crate::error::status;
use crate::session::run;
use crate::split::{split_faces, Tool};
use crate::{Error, Result};

/// Options for [`taper_body`].
#[derive(Clone, Debug, PartialEq)]
pub struct TaperOptions {
    /// The point on the axis where the taper starts.
    pub origin: [f64; 3],
    /// The axis direction; the taper runs from `origin` this way.
    pub axis: [f64; 3],
    /// The one direction across the axis to scale (square to `axis`), for a wedge; `None` to
    /// scale both ways across it.
    pub direction: Option<[f64; 3]>,
    /// How far along the axis the taper runs, in millimetres.
    pub length: f64,
    /// The end slice's size as a ratio of the start slice's (above zero; for the even and
    /// eased laws; a formula's scale at `u` is `1 + (scale - 1)` times its value there).
    pub scale: f64,
    /// How the scale changes along the taper: a smooth law over `u`, from 0 at the start to 1
    /// at the end ([`Law::even`] for an even taper, [`Law::eased`] to ease either end, or a
    /// formula).
    pub profile: Law,
    /// Refitting tolerance in millimetres.
    pub tolerance: f64,
}

/// `target` (a solid or sheet B-rep record) tapered as `options` say: before the start it is
/// unchanged, between start and end each slice square to the axis is scaled about it by a
/// factor changing from 1 to `scale`, and past the end it stays scaled by `scale`. Faces that
/// cross the start or end plane are split there.
///
/// [`Contract::Proved`] proves a closed target a valid solid facing out, and its result so too;
/// under [`Contract::Closed`] a closed target counts as a solid by its topology and the result is
/// given by the topology test alone, for a caller that checks the result itself.
///
/// # Errors
///
/// [`Error::Argument`] for invalid options, [`Error::Record`] if a record cannot be converted, the
/// split's errors, the kernel's refusal (a fit it cannot certify within the tolerance), or the
/// result contract's.
pub fn taper_body(target: &Record, options: &TaperOptions, contract: Contract) -> Result<Record> {
    if !(options.tolerance.is_finite() && options.tolerance > 0.0) {
        return Err(Error::Argument);
    }
    let map = TaperMap::with_law(
        options.origin,
        options.axis,
        options.direction,
        options.length,
        options.scale,
        options.profile.clone(),
    )
    .map_err(status)?;
    let split = split_at_ends(target, &map)?;
    let target = split.as_ref().unwrap_or(target);
    let mut refusal: Option<Error> = None;
    let out = run("taper::body", |k| {
        let (mut brep, _order) = match to_kernel(k, target, true) {
            Ok(pair) => pair,
            Err(Unsupported::Kernel(e)) => return Err(e),
            Err(e) => {
                refusal = Some(refused(e));
                return Ok(None);
            }
        };
        let expect = Expect::of_under(k, &mut brep, contract)?;
        let deform_opts = DeformOptions {
            tolerance: options.tolerance,
            faces: None,
        };
        let tapered = match deform_brep(k, &brep, &map, &deform_opts) {
            Ok(b) => b,
            Err(e) => {
                refusal = Some(status(e));
                return Ok(None);
            }
        };
        let mut finished = match finish_under(k, tapered, expect, contract)? {
            Ok((b, _)) => b,
            Err(e) => {
                refusal = Some(e);
                return Ok(None);
            }
        };
        match to_record(k, &mut finished) {
            Ok((rec, _)) => Ok(Some(rec)),
            Err(Unsupported::Kernel(e)) => Err(e),
            Err(e) => {
                refusal = Some(refused(e));
                Ok(None)
            }
        }
    })?;
    if let Some(e) = refusal {
        return Err(e);
    }
    out.ok_or(Error::Argument)
}

/// `target` with its faces split at the start and end planes of the taper, those of them the
/// body reaches past on both sides ([`TaperMap::cut_planes`]); `None` when it reaches past
/// neither (no face to split).
fn split_at_ends(target: &Record, map: &TaperMap) -> Result<Option<Record>> {
    let (body, order) = Body::from_record(target, true)?;
    let (lo, hi) = body.loose_bounds()?;
    let tools: Vec<Tool> = map
        .cut_planes(lo, hi)
        .into_iter()
        .map(|p| Tool {
            surface: RecordSurface::Plane {
                origin: p.origin,
                u_axis: p.u_axis,
                v_axis: p.v_axis,
            },
            domain: [p.domain, p.domain],
        })
        .collect();
    if tools.is_empty() {
        return Ok(None);
    }
    let faces: Vec<usize> = (0..target.faces.len()).collect();
    match split_faces(&body, &order, &faces, &tools)? {
        Some((split, _)) => Ok(Some(split.to_record()?.0)),
        None => Ok(None),
    }
}

#[cfg(test)]
#[path = "taper/tests.rs"]
mod tests;
