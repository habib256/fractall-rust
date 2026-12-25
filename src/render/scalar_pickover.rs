//! Pickover Stalks suivi : la « valeur d'itération » n'y est pas un compte
//! mais le logarithme de la distance MINIMALE de l'orbite aux axes.
//!
//! La borne d'erreur `E` de l'orbite (celle de `z² + c`) encadre cette
//! distance entre `lo = min(t_k − E_k)` et `hi = min(t_k + E_k)` : le pixel est
//! sûr si les deux donnent la même valeur et si la sortie est déterminée (un
//! pas de plus pourrait passer plus près d'un axe).

use num_complex::Complex64;
use rayon::prelude::*;

use super::scalar_reliability::U64;
use crate::fractal::iterations::pickover_value;
use crate::fractal::perturbation::dd::DoubleDouble as Dd;

/// Borne au-delà de laquelle l'orbite n'est plus suivie.
pub(crate) const LOST: f64 = 1e10;

/// Les valeurs extrêmes de l'encadrement diffèrent-elles ? (Marge : arrondi des
/// distances et du logarithme.)
#[inline(always)]
pub(crate) fn undetermined(lo: f64, hi: f64, iteration_max: u32) -> bool {
    pickover_value(lo * (1.0 - 1e-13), iteration_max) != pickover_value(hi * (1.0 + 1e-13), iteration_max)
}

/// `iterations::pickover_stalks` tracée ; `e_c` = erreur du pixel.
pub(crate) fn pickover_f64(
    seed: Complex64,
    c: Complex64,
    e_c: f64,
    iteration_max: u32,
    bailout: f64,
) -> (u32, Complex64, bool) {
    let b2 = bailout * bailout;
    let add = e_c + 2.0 * U64 * (c.re.abs() + c.im.abs());
    let (mut z, mut i, mut e) = (seed, 0u32, 0.0f64);
    let mut n2 = z.norm_sqr();
    let (mut trap, mut lo, mut hi, mut bad) = (1e10f64, 1e10f64, 1e10f64, false);
    let mut cyc = crate::fractal::cycle::CycleCut::<2>::new();
    while i < iteration_max && n2 < b2 {
        z = z * z + c;
        e = e * (2.0 * n2.sqrt() + e) + (2.0 * U64 * n2 + add);
        n2 = z.norm_sqr();
        let t = z.re.abs().min(z.im.abs());
        trap = if t < trap { t } else { trap };
        lo = if t - e < lo { t - e } else { lo };
        hi = if t + e < hi { t + e } else { hi };
        bad |= !(e < LOST) || (n2 - b2).abs() <= e * (2.0 * bailout + e);
        i += 1;
        cyc.observe(&mut i, iteration_max, [z.re, z.im]);
    }
    (pickover_value(trap, iteration_max), z, bad || undetermined(lo, hi, iteration_max))
}

/// Même boucle en double-double (~106 b) ; `(valeur, z, fiable)`.
fn pickover_dd(seed: Complex64, c: (Dd, Dd), iteration_max: u32, bailout: f64) -> (u32, Complex64, bool) {
    const U: f64 = crate::fractal::bytecode::direct_dd::DD_UNIT;
    let b2 = bailout * bailout;
    let add = 4.0 * U * (c.0.hi.abs() + c.1.hi.abs());
    let (mut x, mut y) = (Dd::from_f64(seed.re), Dd::from_f64(seed.im));
    let (mut i, mut e, mut n2) = (0u32, 0.0f64, seed.norm_sqr());
    let (mut trap, mut lo, mut hi) = (1e10f64, 1e10f64, 1e10f64);
    let mut cyc = crate::fractal::cycle::CycleCut::<5>::new();
    let mut ok = true;
    while i < iteration_max && n2 < b2 {
        let xy = x.mul(y);
        (x, y) = (x.sqr().sub(y.sqr()).add(c.0), xy.add(xy).add(c.1));
        e = e * (2.0 * n2.sqrt() + e) + (16.0 * U * n2 + add);
        n2 = x.hi * x.hi + y.hi * y.hi;
        // Distances lues en f64 : leur arrondi relatif entre dans la borne.
        let t = x.hi.abs().min(y.hi.abs());
        trap = trap.min(t);
        lo = lo.min(t * (1.0 - U64) - e);
        hi = hi.min(t * (1.0 + U64) + e);
        i += 1;
        if !(e < LOST) || (n2 - b2).abs() <= e * (2.0 * bailout + e) + 8.0 * U64 * b2 {
            ok = false;
            break;
        }
        cyc.observe(&mut i, iteration_max, [x.hi, x.lo, y.hi, y.lo, e]);
    }
    let z = Complex64::new(x.hi, y.hi);
    (pickover_value(trap, iteration_max), z, ok && !undetermined(lo, hi, iteration_max))
}

pub(crate) fn dd_stage(
    seed: Complex64,
    points: &[(Dd, Dd)],
    iteration_max: u32,
    bailout: f64,
) -> Vec<(u32, Complex64, bool)> {
    points.par_iter().map(|&c| pickover_dd(seed, c, iteration_max, bailout)).collect()
}
