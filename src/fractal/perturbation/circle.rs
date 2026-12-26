//! Vue profonde traversée par le cercle d'évasion : une seule orbite GMP, celle du
//! centre, départage tous les pixels.
//!
//! Tant que l'écart d'un pixel au centre reste petit il est linéaire en `dc` :
//! `z_n = Z_n + a_n·dc + ρ_n`, avec `a' = 2Z·a + 1` et
//! `|ρ'| ≤ 2|Z|·|ρ| + (|a|·r + |ρ|)²` pour tout `|dc| ≤ r`. Aux rares pas où le
//! cercle passe dans la vue, le signe de `|z|² − R²` se lit alors sans annulation :
//! `|Z|² − R²` est formé en GMP, le reste en exposant étendu. Un pixel dont le signe
//! est sous la borne n'est pas tranché ici.

use std::sync::atomic::{AtomicBool, Ordering};

use num_complex::Complex64;
use rayon::prelude::*;
use rug::Float;

use super::types::{ComplexExp, FloatExp};
use super::DcGmpContext;
use crate::fractal::FractalParams;

/// Écart au centre (borne sur la vue) au-delà duquel la linéarisation ne vaut plus.
const MAX_SPREAD: f64 = 1e-3;

/// Pas où le cercle traverse la vue.
struct Crossing {
    n: u32,
    z: Complex64,
    /// `|Z|² − R²`, exact à l'arrondi de l'orbite près.
    gap: FloatExp,
    slope: ComplexExp,
    /// Borne d'erreur sur `z_n` d'un pixel.
    err: FloatExp,
}

impl Crossing {
    fn at(&self, dc: ComplexExp) -> ComplexExp {
        self.slope.mul(dc)
    }

    /// `Some(dehors)`, ou `None` sous la borne d'erreur.
    fn outside(&self, dc: ComplexExp) -> Option<bool> {
        let f = FloatExp::from_f64;
        let w = self.at(dc);
        let cross = (f(self.z.re) * w.re + f(self.z.im) * w.im) * f(2.0);
        let side = self.gap + cross + w.norm_sqr_fexp();
        let (size, len) = (f(self.z.norm()), w.norm_sqr_fexp().sqrt());
        let bound = (size + len) * self.err * f(4.0) + (self.gap.abs() + size * len) * f(1e-14);
        (side.abs() > bound).then_some(side.mantissa > 0.0)
    }
}

/// `z² + c` depuis 0 : les pixels tranchés, puis les autres.
pub(super) fn settle(
    params: &FractalParams,
    (cx, cy): (&Float, &Float),
    dc_ctx: &DcGmpContext,
    pixels: Vec<usize>,
    longest: u32,
    cancel: &AtomicBool,
) -> (Vec<(usize, u32, Complex64)>, Vec<usize>) {
    let f = FloatExp::from_f64;
    let width = params.width.max(1) as usize;
    let dcs: Vec<ComplexExp> =
        pixels.par_iter().map(|&i| ComplexExp::from_gmp(&dc_ctx.compute_dc(i % width, i / width))).collect();
    let r = dcs.par_iter().map(|dc| dc.norm_sqr_fexp().sqrt()).reduce(FloatExp::zero, FloatExp::max);

    let prec = cx.prec();
    let bail = Float::with_val(prec, params.bailout) * params.bailout;
    let ulp = FloatExp::new(1.0, 3 - prec as i32);
    let (mut x, mut y) = (Float::new(prec), Float::new(prec));
    let mut slope = ComplexExp::zero();
    // Reste du second ordre et arrondi de l'orbite ; arrondi de la pente.
    let (mut rest, mut slope_err) = (FloatExp::zero(), FloatExp::zero());
    let mut crossings: Vec<Crossing> = Vec::new();
    let mut n = 0u32;
    loop {
        let len = slope.norm_sqr_fexp().sqrt();
        let err = rest + slope_err * r;
        let spread = len * r + err;
        // Une vue trop étalée, ou un centre qui survit aux pixels : pas ici.
        if spread > f(MAX_SPREAD) || n > longest.saturating_add(4) || (n & 1023 == 0 && cancel.load(Ordering::Relaxed)) {
            return (Vec::new(), pixels);
        }
        let z = Complex64::new(x.to_f64(), y.to_f64());
        let (x2, y2) = (Float::with_val(2 * prec, x.square_ref()), Float::with_val(2 * prec, y.square_ref()));
        let gap = FloatExp::from_gmp(&(Float::with_val(2 * prec, &x2 + &y2) - &bail));
        let step = Crossing { n, z, gap, slope, err };
        let reach = (f(z.norm()) + spread) * spread * f(4.0);
        if n >= params.iteration_max || (gap.mantissa > 0.0 && gap > reach) {
            crossings.push(step);
            break;
        }
        if gap.abs() <= reach {
            crossings.push(step);
        }
        let two_z = FloatExp::from_f64(2.0 * z.norm());
        let next = two_z * len;
        rest = two_z * rest * f(1.0 + 1e-14) + spread.sqr() + ulp * f(z.norm_sqr() + 4.0);
        slope_err = two_z * slope_err * f(1.0 + 1e-14) + (next + f(1.0)) * f(1e-15);
        slope = slope.mul_complex64(2.0 * z).add(ComplexExp::from_complex64(Complex64::new(1.0, 0.0)));
        let xy = Float::with_val(2 * prec, &x * &y) * 2u32;
        x = Float::with_val(prec, x2 - y2) + cx;
        y = Float::with_val(prec, xy + cy);
        n += 1;
    }

    let (last, before) = crossings.split_last().expect("la boucle finit par un pas");
    let settled: Vec<Option<(u32, Complex64)>> = dcs
        .par_iter()
        .map(|&dc| {
            let mut exit = last;
            for step in before {
                if step.outside(dc)? {
                    exit = step;
                    break;
                }
            }
            Some((exit.n, exit.z + exit.at(dc).to_complex64_approx()))
        })
        .collect();
    let mut left = Vec::new();
    let mut done = Vec::with_capacity(pixels.len());
    for (&i, got) in pixels.iter().zip(settled) {
        match got {
            Some((n, z)) => done.push((i, n, z)),
            None => left.push(i),
        }
    }
    (done, left)
}
