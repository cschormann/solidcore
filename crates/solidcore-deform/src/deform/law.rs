//! Smooth laws of one variable ([`Law`]): a formula in `u` built from numbers, `+ - * /`,
//! powers and the smooth elementary functions, which can be evaluated with its first three
//! derivatives enclosed over an interval of `u` ([`Law::jet`]). A twist's angle follows one
//! along its length ([`crate::deform::TwistMap`]); the proofs that bound a fitted face's
//! distance from the twisted one need those enclosures.
//!
//! Everything here is enclosed with outward rounding and no trust in the platform's `exp`,
//! `ln` or `atan`: each is summed from its series with the rest of the series bounded, as
//! [`sin_cos_certified`] does for the sine and cosine.
//!
//! A law is smooth wherever it is defined: there are no `abs`, `min`, `floor` or the like,
//! whose corners and jumps would crease a twist. Where it is not defined (`ln` of a number not
//! above zero, a division by an interval holding zero, `tan` at a quarter turn) the enclosure
//! is `None`.

use std::sync::Arc;

use crate::blend::fillet_section::interval::{sin_cos_certified, Ivl};
use crate::math::det;

/// How smoothly a law's ends meet the constant before and after it: through the same value
/// only, with the same slope too, or with the same slope and curvature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Continuity {
    /// The same value (G0): the slope may jump.
    #[default]
    Position,
    /// The same value and slope (G1).
    Tangent,
    /// The same value, slope and curvature (G2).
    Curvature,
}

/// A smooth formula in one variable `u` (module docs). Build one with [`Law::var`],
/// [`Law::constant`] and the methods that combine laws.
#[derive(Debug, Clone, PartialEq)]
pub enum Law {
    /// A number.
    Const(f64),
    /// The variable `u`.
    Var,
    /// `-a`.
    Neg(Arc<Law>),
    /// `a + b`.
    Add(Arc<Law>, Arc<Law>),
    /// `a - b`.
    Sub(Arc<Law>, Arc<Law>),
    /// `a * b`.
    Mul(Arc<Law>, Arc<Law>),
    /// `a / b`.
    Div(Arc<Law>, Arc<Law>),
    /// `a` to a whole power.
    Powi(Arc<Law>, i32),
    /// `a` to a fixed real power (`a` above zero).
    Pow(Arc<Law>, f64),
    /// `e` to the power `a`.
    Exp(Arc<Law>),
    /// The natural logarithm of `a` (above zero).
    Ln(Arc<Law>),
    /// The square root of `a` (above zero).
    Sqrt(Arc<Law>),
    /// The sine of `a` (radians).
    Sin(Arc<Law>),
    /// The cosine of `a` (radians).
    Cos(Arc<Law>),
    /// The tangent of `a` (radians).
    Tan(Arc<Law>),
    /// The hyperbolic sine of `a`.
    Sinh(Arc<Law>),
    /// The hyperbolic cosine of `a`.
    Cosh(Arc<Law>),
    /// The hyperbolic tangent of `a`.
    Tanh(Arc<Law>),
    /// The arctangent of `a` (radians).
    Atan(Arc<Law>),
    /// The inverse hyperbolic sine of `a`.
    Asinh(Arc<Law>),
}

/// A law's value and first three derivatives over an interval of `u`, enclosed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet {
    /// The value.
    pub v: Ivl,
    /// The first derivative.
    pub d1: Ivl,
    /// The second derivative.
    pub d2: Ivl,
    /// The third derivative.
    pub d3: Ivl,
}

/// The most nested a law may be: deeper ones are refused, so evaluating never runs deep.
pub const MAX_LAW_DEPTH: usize = 256;

fn zero() -> Ivl {
    Ivl::from(0.0)
}

fn finite(i: Ivl) -> Option<Ivl> {
    (i.lo.is_finite() && i.hi.is_finite() && i.lo <= i.hi).then_some(i)
}

/// The sine and cosine of `angle`, enclosed: [`sin_cos_certified`]'s, met with `[-1, 1]`, so
/// an angle too wide for it still gets a bound.
#[must_use]
pub fn bounded_sin_cos(angle: Ivl) -> (Ivl, Ivl) {
    let (s, c) = sin_cos_certified(angle);
    let unit = |i: Ivl| Ivl::new(i.lo.max(-1.0), i.hi.min(1.0));
    (unit(s), unit(c))
}

/// The doubles either side of a positive finite `x`.
fn either_side(x: f64) -> Ivl {
    let b = x.to_bits();
    Ivl::new(f64::from_bits(b - 1), f64::from_bits(b + 1))
}

/// `π` and `ln 2`, enclosed by the doubles either side of the nearest one.
fn pi() -> Ivl {
    either_side(std::f64::consts::PI)
}

fn ln2() -> Ivl {
    either_side(std::f64::consts::LN_2)
}

/// `2^n` for a whole `n` from -1022 to 1023, exactly (from its bits).
fn pow2(n: f64) -> Option<f64> {
    if !(n.is_finite() && n.fract() == 0.0 && (-1022.0..=1023.0).contains(&n)) {
        return None;
    }
    // a whole number from 1 to 2046: the biased exponent
    let biased = u64::try_from((n + 1023.0) as i64).ok()?;
    Some(f64::from_bits(biased << 52))
}

/// `e^p`, enclosed: `p = n ln 2 + r` with `|r| <= ln 2 / 2` (up to rounding), the series of
/// `e^r` to 24 terms and its rest bounded by twice the next term (`e^|r| < 2`), then scaled
/// by `2^n` exactly.
fn exp_point(p: f64) -> Option<Ivl> {
    if p.is_nan() || p > 700.0 {
        return None;
    }
    if p < -700.0 {
        // e^-700 is below 1e-304
        return Some(Ivl::new(0.0, 1e-300));
    }
    let n = (p / std::f64::consts::LN_2).round();
    let r = Ivl::from(p) - Ivl::from(n) * ln2();
    let mut sum = Ivl::from(1.0);
    let mut term = Ivl::from(1.0);
    for k in 1..=24_u32 {
        term = term * r / Ivl::from(f64::from(k));
        sum = sum + term;
    }
    let rest = (term * r / Ivl::from(25.0)).mag() * 2.0;
    let sum = sum + Ivl::new(-rest, rest);
    // n is a whole number with |n| <= 1010
    let scale = pow2(n)?;
    finite(sum * Ivl::from(scale))
}

/// `ln p` for `p >= 1e-300`, enclosed: `p = m 2^e` with `m` in `[0.75, 1.5)`, and
/// `ln m = 2 atanh t`, `t = (m - 1) / (m + 1)`, `|t| <= 1/5`, summed to 21 terms with the rest
/// bounded by the geometric series after them.
fn ln_point(p: f64) -> Option<Ivl> {
    if !(p.is_finite() && p >= 1e-300) {
        return None;
    }
    let mut e = det::log2(p).floor();
    // e is a whole number in [-997, 1023]: 2^e is exact, and so is the division by it
    let mut m = p / pow2(e)?;
    // m is exact: a power of two scales a normal double without rounding
    while m >= 1.5 {
        m /= 2.0;
        e += 1.0;
    }
    while m < 0.75 {
        m *= 2.0;
        e -= 1.0;
    }
    let mi = Ivl::from(m);
    let t = (mi - Ivl::from(1.0)) / (mi + Ivl::from(1.0));
    let t2 = t * t;
    let mut power = t;
    let mut sum = t;
    for k in 1..=20_u32 {
        power = power * t2;
        sum = sum + power / Ivl::from(f64::from(2 * k + 1));
    }
    let tm = t.mag();
    let next = (power * t2).mag() / 43.0;
    let rest = next / (1.0 - tm * tm).max(0.5);
    let ln_m = Ivl::from(2.0) * (sum + Ivl::new(-rest, rest));
    finite(ln_m + Ivl::from(e) * ln2())
}

/// `atan y` for `y` in `[0, 1]`, enclosed: two halvings `y -> y / (1 + sqrt(1 + y²))` bring it
/// under `tan(π/16) < 0.2`, then 21 terms of the alternating series, the rest bounded by the
/// next term.
fn atan_unit(y: Ivl) -> Ivl {
    let one = Ivl::from(1.0);
    let mut z = y;
    for _ in 0..2 {
        z = z / (one + (one + z * z).sqrt());
    }
    let z2 = z * z;
    let mut power = z;
    let mut sum = z;
    for k in 1..=20_u32 {
        power = power * z2;
        let term = power / Ivl::from(f64::from(2 * k + 1));
        sum = if k % 2 == 1 { sum - term } else { sum + term };
    }
    let rest = (power * z2).mag() / 43.0;
    Ivl::from(4.0) * (sum + Ivl::new(-rest, rest))
}

/// `atan p`, enclosed (odd; past 1 through `π/2 - atan(1/p)`).
fn atan_point(p: f64) -> Option<Ivl> {
    if !p.is_finite() {
        return None;
    }
    let y = p.abs();
    let r = if y <= 1.0 {
        atan_unit(Ivl::from(y))
    } else {
        let inv = Ivl::from(1.0) / Ivl::from(y);
        let inv = Ivl::new(inv.lo.max(0.0), inv.hi.min(1.0));
        pi() / Ivl::from(2.0) - atan_unit(inv)
    };
    finite(if p < 0.0 { zero() - r } else { r })
}

/// An increasing function over `x` from its enclosures at the two ends.
fn increasing(x: Ivl, at: impl Fn(f64) -> Option<Ivl>) -> Option<Ivl> {
    let (lo, hi) = (at(x.lo)?, at(x.hi)?);
    finite(Ivl::new(lo.lo, hi.hi))
}

fn exp_ivl(x: Ivl) -> Option<Ivl> {
    increasing(x, exp_point)
}

fn ln_ivl(x: Ivl) -> Option<Ivl> {
    if x.lo.is_nan() || x.lo <= 0.0 {
        return None;
    }
    increasing(x, ln_point)
}

fn atan_ivl(x: Ivl) -> Option<Ivl> {
    increasing(x, atan_point)
}

fn sinh_point(p: f64) -> Option<Ivl> {
    finite((exp_point(p)? - exp_point(-p)?) * Ivl::from(0.5))
}

fn cosh_point(p: f64) -> Option<Ivl> {
    finite((exp_point(p)? + exp_point(-p)?) * Ivl::from(0.5))
}

fn tanh_point(p: f64) -> Option<Ivl> {
    if p.abs() > 300.0 {
        // within 1e-300 of ±1
        let one = Ivl::new(f64::from_bits(1.0_f64.to_bits() - 1), 1.0);
        return Some(if p < 0.0 { zero() - one } else { one });
    }
    // 1 - 2 / (e^2p + 1): no cancellation for large p, and e^2p fits
    let e = exp_point(2.0 * p)?;
    finite(Ivl::from(1.0) - Ivl::from(2.0) / (e + Ivl::from(1.0)))
}

fn asinh_point(p: f64) -> Option<Ivl> {
    if !p.is_finite() || p.abs() > 1e150 {
        return None;
    }
    let y = Ivl::from(p.abs());
    let r = ln_ivl(y + (y * y + Ivl::from(1.0)).sqrt())?;
    finite(if p < 0.0 { zero() - r } else { r })
}

fn cosh_ivl(x: Ivl) -> Option<Ivl> {
    if x.lo <= 0.0 && x.hi >= 0.0 {
        let top = cosh_point(x.mag())?;
        return finite(Ivl::new(1.0, top.hi));
    }
    let (lo, hi) = (cosh_point(x.mig())?, cosh_point(x.mag())?);
    finite(Ivl::new(lo.lo, hi.hi))
}

/// `p^n`, enclosed, by repeated multiplication of the point.
fn powi_point(p: f64, n: u32) -> Ivl {
    let mut acc = Ivl::from(1.0);
    for _ in 0..n {
        acc = acc * Ivl::from(p);
    }
    acc
}

/// `x^n` for a whole `n`, enclosed: an even power through the magnitudes, an odd one is
/// increasing; a negative power needs `x` away from zero.
fn powi_ivl(x: Ivl, n: i32) -> Option<Ivl> {
    if n == 0 {
        return Some(Ivl::from(1.0));
    }
    let m = n.unsigned_abs();
    let pos = if m % 2 == 0 {
        let (lo, hi) = (powi_point(x.mig(), m), powi_point(x.mag(), m));
        Ivl::new(lo.lo.max(0.0), hi.hi)
    } else {
        Ivl::new(powi_point(x.lo, m).lo, powi_point(x.hi, m).hi)
    };
    if n > 0 {
        return finite(pos);
    }
    if pos.lo > 0.0 || pos.hi < 0.0 {
        finite(Ivl::from(1.0) / pos)
    } else {
        None
    }
}

/// `x^c` for `x` above zero, as `e^(c ln x)`.
fn powf_ivl(x: Ivl, c: f64) -> Option<Ivl> {
    exp_ivl(ln_ivl(x)? * Ivl::from(c))
}

/// The jet of `φ(f)` from `f`'s jet and `φ`'s value and first three derivatives at `f`'s
/// value: `h' = φ1 f'`, `h'' = φ2 f'² + φ1 f''`, `h''' = φ3 f'³ + 3 φ2 f' f'' + φ1 f'''`.
fn compose(f: Jet, phi: [Ivl; 4]) -> Option<Jet> {
    let [p0, p1, p2, p3] = phi;
    let f1sq = f.d1 * f.d1;
    let jet = Jet {
        v: p0,
        d1: p1 * f.d1,
        d2: p2 * f1sq + p1 * f.d2,
        d3: p3 * f1sq * f.d1 + Ivl::from(3.0) * p2 * f.d1 * f.d2 + p1 * f.d3,
    };
    Jet::checked(jet)
}

impl Jet {
    fn checked(j: Self) -> Option<Self> {
        Some(Self {
            v: finite(j.v)?,
            d1: finite(j.d1)?,
            d2: finite(j.d2)?,
            d3: finite(j.d3)?,
        })
    }
}

impl Law {
    /// The variable `u`.
    #[must_use]
    pub fn var() -> Self {
        Self::Var
    }

    /// The number `c`.
    #[must_use]
    pub fn constant(c: f64) -> Self {
        Self::Const(c)
    }

    /// The even law `u`, from 0 at `u = 0` to 1 at `u = 1`.
    #[must_use]
    pub fn even() -> Self {
        Self::Var
    }

    /// The lowest-degree polynomial from 0 at `u = 0` to 1 at `u = 1` whose ends meet the
    /// constants 0 before and 1 after as smoothly as `start` and `end` say: its slope is zero
    /// at an end of [`Continuity::Tangent`], and its slope and curvature at one of
    /// [`Continuity::Curvature`]. Both [`Continuity::Position`] give the even law `u`.
    #[must_use]
    pub fn eased(start: Continuity, end: Continuity) -> Self {
        use Continuity::{Curvature as C, Position as P, Tangent as T};
        // Coefficients of u^0..u^5.
        let c: [f64; 6] = match (start, end) {
            (P, P) => [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            (T, P) => [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            (P, T) => [0.0, 2.0, -1.0, 0.0, 0.0, 0.0],
            (T, T) => [0.0, 0.0, 3.0, -2.0, 0.0, 0.0],
            (C, P) => [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            (P, C) => [0.0, 3.0, -3.0, 1.0, 0.0, 0.0],
            (C, T) => [0.0, 0.0, 0.0, 4.0, -3.0, 0.0],
            (T, C) => [0.0, 0.0, 6.0, -8.0, 3.0, 0.0],
            (C, C) => [0.0, 0.0, 0.0, 10.0, -15.0, 6.0],
        };
        Self::polynomial(&c)
    }

    /// `Σ c_i u^i`, in Horner's form.
    fn polynomial(c: &[f64]) -> Self {
        let mut acc: Option<Law> = None;
        for &ci in c.iter().rev() {
            acc = Some(match acc {
                None => Law::Const(ci),
                Some(a) => Law::Const(ci).plus(a.times(Law::Var)),
            });
        }
        acc.unwrap_or(Law::Const(0.0))
    }

    /// `-self`.
    #[must_use]
    pub fn negated(self) -> Self {
        Self::Neg(Arc::new(self))
    }

    /// `self + b`.
    #[must_use]
    pub fn plus(self, b: Self) -> Self {
        Self::Add(Arc::new(self), Arc::new(b))
    }

    /// `self - b`.
    #[must_use]
    pub fn minus(self, b: Self) -> Self {
        Self::Sub(Arc::new(self), Arc::new(b))
    }

    /// `self * b`.
    #[must_use]
    pub fn times(self, b: Self) -> Self {
        Self::Mul(Arc::new(self), Arc::new(b))
    }

    /// `self / b`.
    #[must_use]
    pub fn over(self, b: Self) -> Self {
        Self::Div(Arc::new(self), Arc::new(b))
    }

    /// `self` to the whole power `n`.
    #[must_use]
    pub fn powi(self, n: i32) -> Self {
        Self::Powi(Arc::new(self), n)
    }

    /// `self` to the real power `c` (`self` must be above zero).
    #[must_use]
    pub fn powf(self, c: f64) -> Self {
        Self::Pow(Arc::new(self), c)
    }

    /// One of the smooth functions by name (`exp`, `ln`, `sqrt`, `sin`, `cos`, `tan`, `sinh`,
    /// `cosh`, `tanh`, `atan`, `asinh`) of `self`; `None` for any other name.
    #[must_use]
    pub fn apply(self, name: &str) -> Option<Self> {
        let a = Arc::new(self);
        Some(match name {
            "exp" => Self::Exp(a),
            "ln" => Self::Ln(a),
            "sqrt" => Self::Sqrt(a),
            "sin" => Self::Sin(a),
            "cos" => Self::Cos(a),
            "tan" => Self::Tan(a),
            "sinh" => Self::Sinh(a),
            "cosh" => Self::Cosh(a),
            "tanh" => Self::Tanh(a),
            "atan" => Self::Atan(a),
            "asinh" => Self::Asinh(a),
            _ => return None,
        })
    }

    /// Whether the law is nested no deeper than `budget`.
    fn within_depth(&self, budget: usize) -> bool {
        let Some(rest) = budget.checked_sub(1) else {
            return false;
        };
        match self {
            Self::Const(_) | Self::Var => true,
            Self::Add(a, b) | Self::Sub(a, b) | Self::Mul(a, b) | Self::Div(a, b) => {
                a.within_depth(rest) && b.within_depth(rest)
            }
            Self::Neg(a)
            | Self::Powi(a, _)
            | Self::Pow(a, _)
            | Self::Exp(a)
            | Self::Ln(a)
            | Self::Sqrt(a)
            | Self::Sin(a)
            | Self::Cos(a)
            | Self::Tan(a)
            | Self::Sinh(a)
            | Self::Cosh(a)
            | Self::Tanh(a)
            | Self::Atan(a)
            | Self::Asinh(a) => a.within_depth(rest),
        }
    }

    /// Whether the law is nested no deeper than [`MAX_LAW_DEPTH`].
    #[must_use]
    pub fn is_shallow(&self) -> bool {
        self.within_depth(MAX_LAW_DEPTH)
    }

    /// The law's value and first three derivatives over `u`, enclosed; `None` where it is not
    /// defined somewhere over `u` (or its enclosure is not finite).
    #[must_use]
    pub fn jet(&self, u: Ivl) -> Option<Jet> {
        if !self.is_shallow() {
            return None;
        }
        self.jet_inner(finite(u)?)
    }

    fn jet_inner(&self, u: Ivl) -> Option<Jet> {
        let z = zero();
        Some(match self {
            Self::Const(c) => Jet {
                v: finite(Ivl::from(*c))?,
                d1: z,
                d2: z,
                d3: z,
            },
            Self::Var => Jet {
                v: u,
                d1: Ivl::from(1.0),
                d2: z,
                d3: z,
            },
            Self::Neg(a) => {
                let a = a.jet_inner(u)?;
                Jet {
                    v: z - a.v,
                    d1: z - a.d1,
                    d2: z - a.d2,
                    d3: z - a.d3,
                }
            }
            Self::Add(a, b) | Self::Sub(a, b) => {
                let (a_, b_) = (a.jet_inner(u)?, b.jet_inner(u)?);
                let plus = matches!(self, Self::Add(..));
                let op = |x: Ivl, y: Ivl| if plus { x + y } else { x - y };
                Jet::checked(Jet {
                    v: op(a_.v, b_.v),
                    d1: op(a_.d1, b_.d1),
                    d2: op(a_.d2, b_.d2),
                    d3: op(a_.d3, b_.d3),
                })?
            }
            Self::Mul(a, b) => {
                let (f, g) = (a.jet_inner(u)?, b.jet_inner(u)?);
                Self::product(f, g)?
            }
            Self::Div(a, b) => {
                let (f, g) = (a.jet_inner(u)?, b.jet_inner(u)?);
                if !(g.v.lo > 0.0 || g.v.hi < 0.0) {
                    return None;
                }
                // 1/x: -1/x², 2/x³, -6/x⁴
                let r = Ivl::from(1.0) / g.v;
                let r2 = r * r;
                let inv = compose(
                    g,
                    [
                        r,
                        z - r2,
                        Ivl::from(2.0) * r2 * r,
                        Ivl::from(-6.0) * r2 * r2,
                    ],
                )?;
                Self::product(f, inv)?
            }
            Self::Powi(a, n) => {
                let f = a.jet_inner(u)?;
                let n = *n;
                let nf = f64::from(n);
                // n x^(n-1), n(n-1) x^(n-2), n(n-1)(n-2) x^(n-3), skipping a zero coefficient
                let term = |coef: f64, k: i32| -> Option<Ivl> {
                    if coef == 0.0 {
                        Some(z)
                    } else {
                        Some(Ivl::from(coef) * powi_ivl(f.v, n.checked_sub(k)?)?)
                    }
                };
                compose(
                    f,
                    [
                        powi_ivl(f.v, n)?,
                        term(nf, 1)?,
                        term(nf * (nf - 1.0), 2)?,
                        term(nf * (nf - 1.0) * (nf - 2.0), 3)?,
                    ],
                )?
            }
            Self::Pow(a, c) => {
                let f = a.jet_inner(u)?;
                let c = *c;
                if !(f.v.lo > 0.0 && c.is_finite()) {
                    return None;
                }
                compose(
                    f,
                    [
                        powf_ivl(f.v, c)?,
                        Ivl::from(c) * powf_ivl(f.v, c - 1.0)?,
                        Ivl::from(c * (c - 1.0)) * powf_ivl(f.v, c - 2.0)?,
                        Ivl::from(c * (c - 1.0) * (c - 2.0)) * powf_ivl(f.v, c - 3.0)?,
                    ],
                )?
            }
            Self::Exp(a) => {
                let f = a.jet_inner(u)?;
                let e = exp_ivl(f.v)?;
                compose(f, [e, e, e, e])?
            }
            Self::Ln(a) => {
                let f = a.jet_inner(u)?;
                let l = ln_ivl(f.v)?;
                let r = Ivl::from(1.0) / f.v;
                let r2 = r * r;
                compose(f, [l, r, z - r2, Ivl::from(2.0) * r2 * r])?
            }
            Self::Sqrt(a) => {
                let f = a.jet_inner(u)?;
                if f.v.lo.is_nan() || f.v.lo <= 0.0 {
                    return None;
                }
                let s = f.v.sqrt();
                let r = Ivl::from(1.0) / s;
                let r3 = r * r * r;
                compose(
                    f,
                    [
                        s,
                        Ivl::from(0.5) * r,
                        Ivl::from(-0.25) * r3,
                        Ivl::from(0.375) * r3 * r * r,
                    ],
                )?
            }
            Self::Sin(a) | Self::Cos(a) => {
                let f = a.jet_inner(u)?;
                let (s, c) = bounded_sin_cos(f.v);
                let (s, c) = (finite(s)?, finite(c)?);
                if matches!(self, Self::Sin(_)) {
                    compose(f, [s, c, z - s, z - c])?
                } else {
                    compose(f, [c, z - s, z - c, s])?
                }
            }
            Self::Tan(a) => {
                let f = a.jet_inner(u)?;
                let (s, c) = sin_cos_certified(f.v);
                if !(c.lo > 0.0 || c.hi < 0.0) {
                    return None;
                }
                let t = s / c;
                let sec2 = Ivl::from(1.0) + t * t;
                compose(
                    f,
                    [
                        t,
                        sec2,
                        Ivl::from(2.0) * t * sec2,
                        Ivl::from(2.0) * sec2 * (Ivl::from(1.0) + Ivl::from(3.0) * t * t),
                    ],
                )?
            }
            Self::Sinh(a) | Self::Cosh(a) => {
                let f = a.jet_inner(u)?;
                let sh = increasing(f.v, sinh_point)?;
                let ch = cosh_ivl(f.v)?;
                if matches!(self, Self::Sinh(_)) {
                    compose(f, [sh, ch, sh, ch])?
                } else {
                    compose(f, [ch, sh, ch, sh])?
                }
            }
            Self::Tanh(a) => {
                let f = a.jet_inner(u)?;
                let t = increasing(f.v, tanh_point)?;
                let w = Ivl::from(1.0) - t * t;
                compose(
                    f,
                    [
                        t,
                        w,
                        Ivl::from(-2.0) * t * w,
                        w * (Ivl::from(6.0) * t * t - Ivl::from(2.0)),
                    ],
                )?
            }
            Self::Atan(a) => {
                let f = a.jet_inner(u)?;
                let q = Ivl::from(1.0) / (Ivl::from(1.0) + f.v * f.v);
                compose(
                    f,
                    [
                        atan_ivl(f.v)?,
                        q,
                        Ivl::from(-2.0) * f.v * q * q,
                        (Ivl::from(6.0) * f.v * f.v - Ivl::from(2.0)) * q * q * q,
                    ],
                )?
            }
            Self::Asinh(a) => {
                let f = a.jet_inner(u)?;
                let w = Ivl::from(1.0) / (Ivl::from(1.0) + f.v * f.v).sqrt();
                let w2 = w * w;
                compose(
                    f,
                    [
                        increasing(f.v, asinh_point)?,
                        w,
                        z - f.v * w2 * w,
                        (Ivl::from(2.0) * f.v * f.v - Ivl::from(1.0)) * w2 * w2 * w,
                    ],
                )?
            }
        })
    }

    /// `(fg)' = f'g + fg'`, `'' = f''g + 2f'g' + fg''`, `''' = f'''g + 3f''g' + 3f'g'' + fg'''`.
    fn product(f: Jet, g: Jet) -> Option<Jet> {
        let (two, three) = (Ivl::from(2.0), Ivl::from(3.0));
        Jet::checked(Jet {
            v: f.v * g.v,
            d1: f.d1 * g.v + f.v * g.d1,
            d2: f.d2 * g.v + two * f.d1 * g.d1 + f.v * g.d2,
            d3: f.d3 * g.v + three * f.d2 * g.d1 + three * f.d1 * g.d2 + f.v * g.d3,
        })
    }

    /// The law's value and first three derivatives at `u` (the middles of their tight
    /// enclosures); `None` where it is not defined.
    #[must_use]
    pub fn at(&self, u: f64) -> Option<[f64; 4]> {
        let j = self.jet(Ivl::from(u))?;
        Some([j.v.mid(), j.d1.mid(), j.d2.mid(), j.d3.mid()])
    }

    /// The law's value at `u`.
    #[must_use]
    pub fn value(&self, u: f64) -> Option<f64> {
        self.at(u).map(|[v, ..]| v)
    }

    /// The first place in `[lo, hi]` (the start of a short interval round it) where the law or
    /// one of its first three derivatives has no finite enclosure, splitting each failing
    /// interval in two down to widths of `(hi - lo) / 2^14`; `None` when it is smooth all over.
    #[must_use]
    pub fn first_rough(&self, lo: f64, hi: f64) -> Option<f64> {
        let mut stack = vec![(lo, hi, 0_u32)];
        // left to right: the left half is pushed last
        while let Some((a, b, depth)) = stack.pop() {
            if self.jet(Ivl::new(a, b)).is_some() {
                continue;
            }
            if depth >= 14 {
                return Some(a);
            }
            let m = 0.5 * (a + b);
            stack.push((m, b, depth + 1));
            stack.push((a, m, depth + 1));
        }
        None
    }

    /// The continuity a law's ends meet constants with: at `u = 0` and at `u = 1`, from its
    /// slope and curvature there (zero to within `1e-9` of the law's size).
    #[must_use]
    pub fn end_continuity(&self) -> Option<(Continuity, Continuity)> {
        let a = self.at(0.0)?;
        let b = self.at(1.0)?;
        let size = 1.0 + a[0].abs().max(b[0].abs());
        let of = |j: [f64; 4]| {
            let flat = |x: f64| x.abs() <= 1e-9 * size;
            match (flat(j[1]), flat(j[2])) {
                (true, true) => Continuity::Curvature,
                (true, false) => Continuity::Tangent,
                _ => Continuity::Position,
            }
        };
        Some((of(a), of(b)))
    }
}

#[cfg(test)]
mod tests {
    // the platform's functions are the reference the enclosures are checked against
    #![allow(clippy::disallowed_methods)]
    use super::*;

    fn contains(i: Ivl, x: f64, slack: f64) -> bool {
        i.lo - slack <= x && x <= i.hi + slack
    }

    /// The certified elementary functions hold the library's values (to a few ulps) and are
    /// tight.
    #[test]
    fn elementary_enclosures_hold_the_values() {
        for p in [
            -30.0, -2.5, -1.0, -0.3, 0.0, 1e-8, 0.4, 1.0, 3.7, 50.0, 690.0,
        ] {
            let e = exp_point(p).unwrap();
            let want = f64::exp(p);
            assert!(
                contains(e, want, 4.0 * f64::EPSILON * want),
                "exp {p}: {e:?} {want}"
            );
            // `p - n ln 2` carries `ln 2`'s rounding times `n`: relative width about `|p| 1e-16`
            assert!(
                e.hi - e.lo <= 1e-13 * (1.0 + p.abs()) * want.max(1e-300),
                "exp {p} loose: {e:?}"
            );
            let a = atan_point(p).unwrap();
            assert!(contains(a, p.atan(), 1e-15), "atan {p}: {a:?}");
            assert!(a.hi - a.lo <= 1e-13);
            let t = tanh_point(p).unwrap();
            assert!(contains(t, p.tanh(), 1e-15), "tanh {p}: {t:?}");
            let s = asinh_point(p).unwrap();
            assert!(contains(s, p.asinh(), 1e-14), "asinh {p}: {s:?}");
        }
        for p in [1e-300, 1e-8, 0.1, 0.75, 1.0, 1.4999, 2.0, 10.0, 1e10, 1e300] {
            let l = ln_point(p).unwrap();
            assert!(
                contains(l, p.ln(), 4.0 * f64::EPSILON * p.ln().abs().max(1.0)),
                "ln {p}: {l:?}"
            );
            assert!(
                l.hi - l.lo <= 1e-12 * p.ln().abs().max(1.0),
                "ln {p} loose: {l:?}"
            );
        }
        assert!(ln_point(0.0).is_none() && ln_point(-1.0).is_none() && exp_point(800.0).is_none());
    }

    /// A formula's jet over an interval holds its value and derivatives (by differences) at
    /// points in it, for each kind of node.
    #[test]
    fn jets_contain_differences() {
        let u = Law::var();
        let laws = [
            Law::eased(Continuity::Curvature, Continuity::Curvature),
            u.clone()
                .times(Law::constant(2.0))
                .minus(Law::constant(1.0))
                .powi(3),
            u.clone().plus(Law::constant(0.5)).powf(1.7),
            u.clone()
                .times(Law::constant(3.0))
                .apply("sin")
                .unwrap()
                .plus(u.clone().apply("exp").unwrap()),
            u.clone()
                .plus(Law::constant(0.2))
                .apply("ln")
                .unwrap()
                .times(u.clone().apply("cos").unwrap()),
            u.clone()
                .plus(Law::constant(1.0))
                .apply("sqrt")
                .unwrap()
                .over(u.clone().apply("cosh").unwrap()),
            u.clone()
                .apply("tan")
                .unwrap()
                .minus(u.clone().apply("tanh").unwrap()),
            u.clone()
                .times(Law::constant(4.0))
                .apply("atan")
                .unwrap()
                .plus(u.clone().apply("asinh").unwrap()),
            u.clone()
                .apply("sinh")
                .unwrap()
                .powi(-2)
                .negated()
                .plus(Law::constant(7.0)),
            Law::constant(1.0).over(u.clone().plus(Law::constant(2.0))),
        ];
        let e = 1e-4;
        for law in &laws {
            let jet = law
                .jet(Ivl::new(0.3, 0.7))
                .unwrap_or_else(|| panic!("{law:?}"));
            for i in 0..=8 {
                let x = 0.3 + 0.4 * f64::from(i) / 8.0;
                let x = x.clamp(0.3 + 2.0 * e, 0.7 - 2.0 * e);
                let f = |t: f64| law.value(t).unwrap();
                let d1 = (f(x + e) - f(x - e)) / (2.0 * e);
                let d2 = (f(x + e) - 2.0 * f(x) + f(x - e)) / (e * e);
                let d3 = (f(x + 2.0 * e) - 2.0 * f(x + e) + 2.0 * f(x - e) - f(x - 2.0 * e))
                    / (2.0 * e * e * e);
                assert!(contains(jet.v, f(x), 1e-12), "{law:?} v at {x}");
                // the differences' own errors grow with the higher derivatives
                let (t1, t2, t3) = (
                    1e-6 * (1.0 + d1.abs()),
                    1e-3 * (1.0 + d2.abs()),
                    1e-1 * (1.0 + d3.abs()),
                );
                assert!(
                    contains(jet.d1, d1, t1),
                    "{law:?} d1 at {x}: {d1} {:?}",
                    jet.d1
                );
                assert!(
                    contains(jet.d2, d2, t2),
                    "{law:?} d2 at {x}: {d2} {:?}",
                    jet.d2
                );
                assert!(
                    contains(jet.d3, d3, t3),
                    "{law:?} d3 at {x}: {d3} {:?}",
                    jet.d3
                );
                // and the point jets agree with the differences closely
                let p = law.at(x).unwrap();
                assert!(
                    (p[1] - d1).abs() < t1 && (p[2] - d2).abs() < t2 && (p[3] - d3).abs() < t3,
                    "{law:?} at {x}"
                );
            }
        }
    }

    /// Each eased law runs from 0 to 1 and its ends have the continuity asked for, no more.
    #[test]
    fn eased_laws_meet_their_ends_as_asked() {
        use Continuity::{Curvature, Position, Tangent};
        for s in [Position, Tangent, Curvature] {
            for t in [Position, Tangent, Curvature] {
                let law = Law::eased(s, t);
                let a = law.at(0.0).unwrap();
                let b = law.at(1.0).unwrap();
                assert!(
                    a[0].abs() < 1e-15 && (b[0] - 1.0).abs() < 1e-15,
                    "{s:?} {t:?}"
                );
                assert_eq!(law.end_continuity(), Some((s, t)), "{s:?} {t:?}");
                // it climbs all the way (no overshoot past 0 or 1)
                for i in 0..=100 {
                    let v = law.value(f64::from(i) / 100.0).unwrap();
                    assert!(
                        (-1e-15..=1.0 + 1e-15).contains(&v),
                        "{s:?} {t:?} at {i}: {v}"
                    );
                }
            }
        }
    }

    /// Undefined or unbounded places are found, smooth laws pass.
    #[test]
    fn rough_places_are_found() {
        let u = Law::var();
        assert_eq!(
            u.clone().apply("sqrt").unwrap().first_rough(0.0, 1.0),
            Some(0.0)
        );
        let at = u
            .clone()
            .minus(Law::constant(0.5))
            .apply("ln")
            .unwrap()
            .first_rough(0.0, 1.0)
            .unwrap();
        assert!(at <= 0.5);
        let pole = Law::constant(1.0)
            .over(u.clone().minus(Law::constant(0.75)))
            .first_rough(0.0, 1.0)
            .unwrap();
        assert!((0.7..=0.75).contains(&pole), "{pole}");
        assert_eq!(
            Law::eased(Continuity::Curvature, Continuity::Tangent).first_rough(0.0, 1.0),
            None
        );
        let mut deep = Law::var();
        for _ in 0..MAX_LAW_DEPTH + 5 {
            deep = deep.negated();
        }
        assert!(deep.jet(Ivl::from(0.5)).is_none());
    }
}
