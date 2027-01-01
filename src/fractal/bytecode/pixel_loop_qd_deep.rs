//! Étage quad-double à exposant étendu : pixels au-delà du double-double dans une
//! vue trop profonde pour les voies de [`super::lanes`] (`|dc| < 2⁻⁸⁴⁰`).
//!
//! Sans lui, ces pixels partaient à l'itération directe, à la précision de
//! l'orbite et sans aucun saut : un seul, sur orion (1e396), coûtait 40 s.
//! Un pixel à la fois : ils sont rares.

use num_complex::Complex64;
use rug::{Complex, Float};
use std::sync::atomic::{AtomicBool, Ordering};

use super::{GAMMA_QD, U_QD};
use crate::fractal::bytecode::bla_quad_exp::{Cx, Fine, QuadTableExp};
use crate::fractal::perturbation::qd::{ComplexQd, Qd};
use crate::fractal::perturbation::types::{pow2i, FloatExp};

/// `z·2^e`, la plus grande partie haute de `z` dans `[1, 2)`, ou zéro.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CxQd {
    z: ComplexQd,
    e: i32,
}

impl CxQd {
    pub const ZERO: CxQd = CxQd { z: ComplexQd::ZERO, e: Cx::ZERO.e };

    #[inline(always)]
    pub fn new(z: ComplexQd, e: i32) -> CxQd {
        let h = Cx::from_f64(Complex64::new(z.re.hi(), z.im.hi()));
        if h.e == Cx::ZERO.e {
            return CxQd::ZERO;
        }
        CxQd { z: z.mul_pow2(pow2i(-h.e)), e: e + h.e }
    }

    pub fn from_complex(v: &Complex, scratch: &mut Float) -> CxQd {
        let Some(e) = [v.real(), v.imag()].iter().filter_map(|f| f.get_exp()).max() else { return CxQd::ZERO };
        let mut v = v.clone();
        if e < 0 { v <<= e.unsigned_abs() } else { v >>= e as u32 }
        CxQd::new(ComplexQd::from_complex(&v, scratch), e)
    }

    #[inline(always)]
    fn hi(self) -> Cx {
        Cx { m: Complex64::new(self.z.re.hi(), self.z.im.hi()), e: self.e }
    }

    #[inline(always)]
    fn mul(self, o: CxQd) -> CxQd {
        CxQd::new(self.z.mul(o.z), self.e + o.e)
    }

    #[inline(always)]
    fn add(self, o: CxQd) -> CxQd {
        let (a, b) = if self.e >= o.e { (self, o) } else { (o, self) };
        let k = a.e - b.e;
        if k > 440 {
            return a;
        }
        CxQd::new(a.z.add(b.z.mul_pow2(pow2i(-k))), a.e)
    }

    #[inline(always)]
    fn plus(self, x: Cx) -> CxQd {
        self.add(CxQd { z: ComplexQd { re: Qd::from_f64(x.m.re), im: Qd::from_f64(x.m.im) }, e: x.e })
    }

    /// `|·|²` des parties hautes.
    #[inline(always)]
    fn size(self) -> FloatExp {
        FloatExp::new(self.hi().m.norm_sqr(), 2 * self.e)
    }

    fn to_qd(self) -> ComplexQd {
        if self.e < -900 { ComplexQd::ZERO } else { self.z.mul_pow2(pow2i(self.e.min(1000))) }
    }
}

/// `A` et `B` en quad-double, et l'amplification de l'arrondi de la référence.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FineQd {
    a: CxQd,
    b: CxQd,
    gain: FloatExp,
}

impl Fine for FineQd {
    const FIRST: usize = 3;
    type High = [Complex64; 0];
    type Point = CxQd;
    fn exp(z: CxQd) -> Cx {
        z.hi()
    }
    fn single(z: CxQd) -> Self {
        let one = ComplexQd { re: Qd::from_f64(1.0), im: Qd::ZERO };
        // `|Z[m+1]| ≤ |Z[m]|² + 2`, comme `bla_quad`.
        let gain = z.size() * 2.0 + FloatExp::from_f64(3.0);
        FineQd { a: CxQd { e: z.e + 1, ..z }, b: CxQd { z: one, e: 0 }, gain }
    }
    fn merge(x: &Self, y: &Self) -> Self {
        FineQd {
            a: y.a.mul(x.a),
            b: y.a.mul(x.b).add(y.b),
            gain: y.a.hi().l1() * x.gain + y.gain,
        }
    }
}

/// Orbite d'une vue profonde : qd simple, et à exposant étendu là où `Z` est
/// minuscule.
pub(crate) struct DeepOrbit<'a> {
    pub z: &'a [ComplexQd],
    pub tiny: &'a [(usize, CxQd)],
    pub prec: u32,
}

/// `max(|re|, |im|)` sous lequel `Z` se range dans [`DeepOrbit::tiny`].
pub(crate) const TINY: f64 = 1e-90;

impl DeepOrbit<'_> {
    #[inline(always)]
    fn at(&self, m: usize) -> CxQd {
        let z = self.z[m];
        if z.re.hi().abs().max(z.im.hi().abs()) < TINY {
            return self.tiny.binary_search_by_key(&m, |t| t.0).map_or(CxQd::ZERO, |k| self.tiny[k].1);
        }
        CxQd::new(z, 0)
    }

    pub fn table(&self, c_max: FloatExp) -> QuadTableExp<FineQd> {
        QuadTableExp::build_with(self.z.len(), |i| self.at(i), c_max, super::lanes::QD_EPSILON)
    }
}

/// ns·fil d'un pas, saut ou direct (machine de référence, tous fils pris).
pub(crate) const STEP_NS: f64 = 700.0;

/// Réglages communs aux pixels d'un appel.
pub(crate) struct Frame<'a> {
    pub orbit: DeepOrbit<'a>,
    pub table: Option<&'a QuadTableExp<FineQd>>,
    pub iteration_max: u32,
    pub bailout: f64,
    pub cancel: &'a AtomicBool,
}

/// `(itérations, z, borne)` d'un pixel et nombre de pas faits. Borne `+∞` : le
/// quad-double ne suffit pas (ou rendu annulé).
pub(crate) fn iterate(f: &Frame, dc: CxQd) -> ((u32, Complex64, f32), u64) {
    let len = f.orbit.z.len();
    let gamma = FloatExp::from_f64(GAMMA_QD);
    let u_ref = FloatExp::new(1.0, 2 - f.orbit.prec as i32);
    let stop = FloatExp::from_f64(crate::fractal::bytecode::reliability::reliability_runaway());
    let b2 = f.bailout * f.bailout;
    let (mut n, mut m, mut d, mut err) = (0u32, 0usize, CxQd::ZERO, FloatExp::zero());
    let mut turns = 0u64;
    loop {
        let mut z = f.orbit.at(m);
        let mut full = z.add(d);
        if m + 1 >= len || full.size() < d.size() {
            err = err + (z.hi().l1() + full.hi().l1()) * U_QD;
            (d, m, z) = (full, 0, CxQd::ZERO);
            full = d;
        }
        let w = full.to_qd();
        let h = w.hi();
        let n2 = h.norm_sqr();
        if !(err < stop) || (turns & 0xfff == 0 && f.cancel.load(Ordering::Relaxed)) {
            return ((n, h, f32::INFINITY), turns);
        }
        let escaped = if (n2 - b2).abs() > 1e-12 * b2 {
            !(n2 < b2)
        } else {
            !(w.re.mul(w.re).add(w.im.mul(w.im)).sub(Qd::from_f64(b2)).hi() < 0.0)
        };
        if escaped || n >= f.iteration_max {
            return ((n, h, err.to_f64() as f32), turns);
        }
        turns += 1;
        if let Some(node) = f.table.and_then(|t| t.lookup(m, d.size())) {
            let (n1, m1) = (n + node.l, m + node.l as usize);
            if n1 <= f.iteration_max && m1 < len && err * 2.0 <= node.r {
                let fine = node.fine();
                let bend = node.c.mul(d.hi()).add(node.d.mul(dc.hi()));
                let ad = fine.a.plus(bend).mul(d);
                let bd = fine.b.plus(node.e.mul(dc.hi())).mul(dc);
                let moved = ad.hi().l1() + bd.hi().l1();
                let end = f.orbit.z[m1];
                // Saut qui peut passer par-dessus l'évasion : pas direct.
                if end.re.hi().hypot(end.im.hi()) + moved.to_f64() < f.bailout * (1.0 - 1e-12) {
                    let epsilon = super::lanes::QD_EPSILON * node.l as f64;
                    err = err * FloatExp::new(node.slope, node.a.e)
                        + moved * (epsilon + 2.0 * GAMMA_QD)
                        + u_ref * fine.gain;
                    (n, m, d) = (n1, m1, ad.add(bd));
                    continue;
                }
            }
        }
        // δ' = (2Z + δ)·δ + dc.
        let two_z = CxQd { e: z.e + 1, ..z };
        let size = d.hi().l1();
        let next = f.orbit.z.get(m + 1).map_or(0.0, |w| w.re.hi().abs() + w.im.hi().abs());
        let local = (two_z.hi().l1() * size + size * size + dc.hi().l1()) * gamma + u_ref * next;
        err = err * (full.hi().abs() * 2.0 + err) + local;
        d = two_z.add(d).mul(d).add(dc);
        (n, m) = (n + 1, m + 1);
    }
}
