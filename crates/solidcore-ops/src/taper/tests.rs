//! Taper Body against closed forms: an even taper makes a box's tapered stretch an exact
//! frustum (volume `A L (1 + K + K²) / 3`), leaves what lies before its start where it is,
//! scales what lies past its end by the end's scale, and a wedge scales one way only.
#![allow(
    clippy::disallowed_methods,
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use super::*;
use crate::test_corpus::{rel, valid};
use crate::{make_box, make_cylinder};

const TOL: f64 = 0.005;

/// Along +z from the origin, to half size over 10, both ways across the axis.
fn half_over_10() -> TaperOptions {
    TaperOptions {
        origin: [0.0; 3],
        axis: [0.0, 0.0, 1.0],
        direction: None,
        length: 10.0,
        scale: 0.5,
        profile: Law::even(),
        tolerance: TOL,
    }
}

fn tapered(b: &Body, options: &TaperOptions) -> (Body, Record) {
    let (rec, _) = b.to_record().unwrap();
    let out = taper_body(&rec, options, Contract::Proved).unwrap();
    let (body, _) = Body::from_record(&out, true).unwrap();
    (body, out)
}

fn has_vertex(r: &Record, p: [f64; 3]) -> bool {
    r.vertices.iter().any(|v| {
        let q = v.point;
        (q[0] - p[0]).abs() < 1e-9 && (q[1] - p[1]).abs() < 1e-9 && (q[2] - p[2]).abs() < 1e-9
    })
}

/// A 4 x 4 bar along z from -5 to 15, tapered to half size between z = 0 and 10: its sides
/// split at both planes, its bottom where it was, its top half size, and its volume 80 below
/// the start, the frustum's 160 (1 + 1/2 + 1/4) / 3 within and 20 past the end.
#[test]
fn a_square_bar_tapers_to_a_frustum() {
    let bar = make_box([-2.0, -2.0, -5.0], [4.0, 4.0, 20.0]).unwrap();
    let (r, rec) = tapered(&bar, &half_over_10());
    valid("square bar", &r);
    let want = 80.0 + 160.0 * 1.75 / 3.0 + 20.0;
    let got = r.volume(1e-8).unwrap();
    assert!(rel(got, want) < 1e-5, "volume {got} want {want}");
    // 4 sides in three each, and the two ends
    assert_eq!(rec.faces.len(), 14);
    for (x, y) in [(2.0, 2.0), (2.0, -2.0), (-2.0, 2.0), (-2.0, -2.0)] {
        assert!(has_vertex(&rec, [x, y, -5.0]) && has_vertex(&rec, [x, y, 0.0]));
        assert!(has_vertex(&rec, [x / 2.0, y / 2.0, 10.0]));
        assert!(has_vertex(&rec, [x / 2.0, y / 2.0, 15.0]));
    }
}

/// A wedge along x: the same bar keeps its width in y, and narrows to half in x; its volume is
/// 80 + 160 (1 + 1/2) / 2 + 40.
#[test]
fn a_wedge_scales_one_way_only() {
    let bar = make_box([-2.0, -2.0, -5.0], [4.0, 4.0, 20.0]).unwrap();
    let options = TaperOptions {
        direction: Some([1.0, 0.0, 0.0]),
        ..half_over_10()
    };
    let (r, rec) = tapered(&bar, &options);
    valid("wedge", &r);
    let want = 80.0 + 120.0 + 40.0;
    let got = r.volume(1e-8).unwrap();
    assert!(rel(got, want) < 1e-5, "volume {got} want {want}");
    for (x, y) in [(2.0, 2.0), (2.0, -2.0), (-2.0, 2.0), (-2.0, -2.0)] {
        assert!(has_vertex(&rec, [x / 2.0, y, 15.0]));
    }
}

/// A round bar on the axis: its volume is 9π (5 + 10 (1 + 1/2 + 1/4) / 3 + 5/4), and its top
/// end is a disc of half the radius.
#[test]
fn a_round_bar_tapers_to_a_cone() {
    let bar = make_cylinder([0.0, 0.0, -5.0], 3.0, 20.0).unwrap();
    let (r, _) = tapered(&bar, &half_over_10());
    valid("round bar", &r);
    let want = 9.0 * std::f64::consts::PI * (5.0 + 10.0 * 1.75 / 3.0 + 1.25);
    let got = r.volume(1e-8).unwrap();
    assert!(rel(got, want) < 1e-4, "volume {got} want {want}");
    let (lo, hi) = r.bounds().unwrap();
    assert!((hi[2] - 15.0).abs() < 1e-9 && (lo[2] + 5.0).abs() < 1e-9);
    assert!((hi[0] - 3.0).abs() < 2.0 * TOL, "bounds {lo:?} {hi:?}");
}

/// A formula: the scale `1 - u² / 2` reaches half size at the end with no slope at the start;
/// the tapered stretch's volume is 160 (1 - 1/3 + 1/20).
#[test]
fn a_formula_sets_how_the_scale_changes() {
    let bar = make_box([-2.0, -2.0, -5.0], [4.0, 4.0, 20.0]).unwrap();
    let options = TaperOptions {
        profile: Law::var().powi(2),
        ..half_over_10()
    };
    let (r, rec) = tapered(&bar, &options);
    valid("formula", &r);
    let want = 80.0 + 160.0 * (1.0 - 1.0 / 3.0 + 0.05) + 20.0;
    let got = r.volume(1e-8).unwrap();
    assert!(rel(got, want) < 1e-4, "volume {got} want {want}");
    assert!(has_vertex(&rec, [1.0, 1.0, 15.0]) && has_vertex(&rec, [2.0, 2.0, -5.0]));
}

#[test]
fn refuses_bad_options() {
    let bar = make_box([-2.0, -2.0, -5.0], [4.0, 4.0, 20.0]).unwrap();
    let (rec, _) = bar.to_record().unwrap();
    for options in [
        TaperOptions {
            tolerance: 0.0,
            ..half_over_10()
        },
        TaperOptions {
            scale: 0.0,
            ..half_over_10()
        },
        TaperOptions {
            direction: Some([0.0, 0.0, 1.0]),
            ..half_over_10()
        },
        TaperOptions {
            length: -1.0,
            ..half_over_10()
        },
    ] {
        assert!(taper_body(&rec, &options, Contract::Proved).is_err());
    }
}
