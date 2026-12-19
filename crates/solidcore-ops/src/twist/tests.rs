//! Twist Body against closed forms: a twist keeps volume (its Jacobian determinant is 1), leaves
//! what lies before its start where it is, turns what lies past its end rigidly, and keeps a
//! round bar on its axis exactly.
#![allow(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use super::*;
use crate::test_corpus::{rel, valid};
use crate::{make_box, make_cylinder};
use solidcore_record::brep::Surface as S;

const TOL: f64 = 0.005;

fn quarter_turn_over_10() -> TwistOptions {
    TwistOptions {
        origin: [0.0; 3],
        axis: [0.0, 0.0, 1.0],
        length: 10.0,
        angle: std::f64::consts::FRAC_PI_2,
        profile: Law::even(),
        tolerance: TOL,
    }
}

fn twisted(b: &Body, options: &TwistOptions) -> (Body, Record) {
    let (rec, _) = b.to_record().unwrap();
    let out = twist_body(&rec, options, Contract::Proved).unwrap();
    let (body, _) = Body::from_record(&out, true).unwrap();
    (body, out)
}

fn has_vertex(r: &Record, p: [f64; 3]) -> bool {
    r.vertices.iter().any(|v| {
        let q = v.point;
        (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9 && (q[2] - p[2]).abs() < 1e-9
    })
}

/// A 4 x 4 bar along z from -5 to 15, twisted a quarter turn between z = 0 and 10: its sides
/// split at both planes, its volume kept, its bottom where it was, its top turned a quarter
/// (onto itself, as a square), and halfway up its corners turned an eighth, out to 2√2.
#[test]
fn a_square_bar_twists_a_quarter_turn() {
    let bar = make_box([-2.0, -2.0, -5.0], [4.0, 4.0, 20.0]).unwrap();
    let (r, rec) = twisted(&bar, &quarter_turn_over_10());
    valid("square bar", &r);
    // Each twisted side is fitted to within a quarter of the tolerance (the 160 mm² of them
    // could move the volume by 0.2 mm³); the fits land far closer.
    assert!(rel(r.volume(1e-8).unwrap(), 320.0) < 1e-5);
    // 4 sides in three each, and the two ends
    assert_eq!(rec.faces.len(), 14);
    // the bottom stays, the top turns (2, 2) to (-2, 2), the end plane's corners turn too
    assert!(has_vertex(&rec, [2.0, -2.0, -5.0]));
    assert!(has_vertex(&rec, [2.0, -2.0, 0.0]));
    assert!(has_vertex(&rec, [-2.0, 2.0, 10.0]) && has_vertex(&rec, [2.0, 2.0, 10.0]));
    // the corner (2, 2) at the top is now where (2, -2) turned to: (2, 2)
    assert!(has_vertex(&rec, [2.0, 2.0, 15.0]));
    let (lo, hi) = r.bounds().unwrap();
    let diag = 2.0 * std::f64::consts::SQRT_2;
    for (got, want) in lo
        .iter()
        .zip([-diag, -diag, -5.0])
        .chain(hi.iter().zip([diag, diag, 15.0]))
    {
        assert!((got - want).abs() < 2.0 * TOL, "bounds {lo:?} {hi:?}");
    }
}

/// A round bar on the axis twists onto itself: its volume is the bar's (within what the refit
/// of the round face, whose seam twists into a helix, may move it), and before the start and
/// past the end its faces stay cylinders and planes, exactly.
#[test]
fn a_round_bar_on_the_axis_twists_onto_itself() {
    let bar = make_cylinder([0.0, 0.0, -5.0], 3.0, 20.0).unwrap();
    let (r, rec) = twisted(&bar, &quarter_turn_over_10());
    valid("round bar", &r);
    let v = std::f64::consts::PI * 9.0 * 20.0;
    assert!(rel(r.volume(1e-8).unwrap(), v) < 1e-5);
    let exact = rec
        .faces
        .iter()
        .filter(|f| matches!(f.surface, S::Cylinder { .. } | S::Plane { .. }))
        .count();
    // the two ends and the round faces before and after
    assert!(exact >= 4, "{exact} exact faces of {}", rec.faces.len());
    let (lo, hi) = r.bounds().unwrap();
    assert!((hi[0] - 3.0).abs() < 2.0 * TOL && (lo[1] + 3.0).abs() < 2.0 * TOL);
}

/// A square bar with its corners rounded about the axis: its round faces stay cylinders,
/// exactly, before the start and past the end, and the volume is kept.
#[test]
fn a_rounded_square_bar_keeps_its_round_faces() {
    let square = make_box([-3.0, -3.0, -5.0], [6.0, 6.0, 20.0]).unwrap();
    let round = make_cylinder([0.0, 0.0, -5.0], 4.0, 20.0).unwrap();
    let bar = crate::boolean::intersect_copies(&square, &round)
        .unwrap()
        .unwrap();
    let before = bar.volume(1e-8).unwrap();
    let (r, rec) = twisted(&bar, &quarter_turn_over_10());
    valid("rounded square bar", &r);
    assert!(rel(r.volume(1e-8).unwrap(), before) < 1e-5);
    let round_faces = rec
        .faces
        .iter()
        .filter(|f| matches!(f.surface, S::Cylinder { .. }))
        .count();
    // four round corners, each before and after the twist (within it, they are fitted)
    assert_eq!(round_faces, 8, "of {} faces", rec.faces.len());
}

/// A twist that starts at the bar's end and runs past its other end splits nothing.
#[test]
fn a_twist_past_both_ends_splits_nothing() {
    let bar = make_box([-2.0, -2.0, 0.0], [4.0, 4.0, 10.0]).unwrap();
    let options = TwistOptions {
        length: 20.0,
        ..quarter_turn_over_10()
    };
    let (r, rec) = twisted(&bar, &options);
    valid("whole bar", &r);
    assert_eq!(rec.faces.len(), 6);
    assert!(rel(r.volume(1e-8).unwrap(), 160.0) < 1e-6);
    // the top turned an eighth of a turn: (2, 2) to (0, 2√2)
    assert!(has_vertex(
        &rec,
        [0.0, 2.0 * std::f64::consts::SQRT_2, 10.0]
    ));
}

#[test]
fn refuses_bad_options() {
    let bar = make_box([0.0; 3], [1.0; 3]).unwrap();
    let (rec, _) = bar.to_record().unwrap();
    for options in [
        TwistOptions {
            tolerance: 0.0,
            ..quarter_turn_over_10()
        },
        TwistOptions {
            length: -1.0,
            ..quarter_turn_over_10()
        },
        TwistOptions {
            axis: [0.0; 3],
            ..quarter_turn_over_10()
        },
    ] {
        assert!(twist_body(&rec, &options, Contract::Proved).is_err());
    }
}

/// A round bar twisted hard, half a turn over 10 mm at radius 3: its round face, which closes
/// on itself, comes out valid, its seam a helix on the fitted surface's own seam, and the
/// volume is the bar's.
#[test]
fn a_round_bar_twists_half_a_turn() {
    let bar = make_cylinder([0.0, 0.0, -5.0], 3.0, 20.0).unwrap();
    let options = TwistOptions {
        angle: std::f64::consts::PI,
        ..quarter_turn_over_10()
    };
    let (r, _) = twisted(&bar, &options);
    valid("half turn", &r);
    let v = std::f64::consts::PI * 9.0 * 20.0;
    assert!(rel(r.volume(1e-8).unwrap(), v) < 1e-5);
}

/// An eased twist (curvature-continuous at both ends) of a 4 x 4 bar, a quarter turn over its
/// middle 10 mm: valid, its volume kept, and its top turned a quarter turn like an even twist's.
#[test]
fn an_eased_bar_keeps_its_volume_and_turns_its_end() {
    let bar = make_box([-2.0, -2.0, -10.0], [4.0, 4.0, 30.0]).unwrap();
    let options = TwistOptions {
        profile: Law::eased(Continuity::Curvature, Continuity::Curvature),
        ..quarter_turn_over_10()
    };
    let (r, rec) = twisted(&bar, &options);
    valid("eased bar", &r);
    assert!(rel(r.volume(1e-8).unwrap(), 480.0) < 1e-5);
    // a quarter turn takes (2, 2) to (-2, 2); the bottom has not moved
    assert!(has_vertex(&rec, [-2.0, 2.0, 20.0]));
    assert!(has_vertex(&rec, [2.0, 2.0, -10.0]));
}

/// The cuff: `(2u - 1)³` times an eighth of a turn. No twist in the middle; before the start
/// the bar has turned an eighth of a turn back, past the end an eighth forward, each rigidly.
#[test]
fn a_cuff_formula_turns_its_ends_opposite_ways() {
    let bar = make_box([-2.0, -2.0, -10.0], [4.0, 4.0, 30.0]).unwrap();
    let cuff = Law::var()
        .times(Law::constant(2.0))
        .minus(Law::constant(1.0))
        .powi(3);
    let options = TwistOptions {
        angle: std::f64::consts::FRAC_PI_4,
        profile: cuff,
        ..quarter_turn_over_10()
    };
    let (r, rec) = twisted(&bar, &options);
    valid("cuff", &r);
    assert!(rel(r.volume(1e-8).unwrap(), 480.0) < 1e-5);
    let d = 2.0 * std::f64::consts::SQRT_2;
    // (2, 2) turned back an eighth of a turn is (2√2, 0); forward, (0, 2√2)
    assert!(has_vertex(&rec, [d, 0.0, -10.0]));
    assert!(has_vertex(&rec, [0.0, d, 20.0]));
}

/// A round bar eased at both ends (tangent-continuous), half a turn over 10 mm: its round face
/// that closes on itself comes out valid with the volume kept.
#[test]
fn an_eased_round_bar_twists_half_a_turn() {
    let bar = make_cylinder([0.0, 0.0, -5.0], 3.0, 20.0).unwrap();
    let options = TwistOptions {
        angle: std::f64::consts::PI,
        profile: Law::eased(Continuity::Tangent, Continuity::Tangent),
        ..quarter_turn_over_10()
    };
    let (r, _) = twisted(&bar, &options);
    valid("eased round bar", &r);
    let v = std::f64::consts::PI * 9.0 * 20.0;
    eprintln!("VOLUME {} vs {v}", r.volume(1e-8).unwrap());
    assert!(rel(r.volume(1e-8).unwrap(), v) < 1e-5);
}

/// A formula that is not smooth all along the twist is refused.
#[test]
fn refuses_a_rough_formula() {
    let bar = make_box([0.0; 3], [1.0; 3]).unwrap();
    let (rec, _) = bar.to_record().unwrap();
    let options = TwistOptions {
        profile: Law::var().apply("sqrt").unwrap(),
        ..quarter_turn_over_10()
    };
    assert!(twist_body(&rec, &options, Contract::Proved).is_err());
}
