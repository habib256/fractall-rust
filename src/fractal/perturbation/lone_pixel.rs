//! Quelques pixels Mandelbrot isolés que même le quad-double refuse : une orbite
//! directe chacun, à erreur suivie, sur trois cœurs ([`super::orbit_par`]).
//!
//! C'est le plus souvent le pixel central d'une image de dimensions impaires,
//! quand le centre de vue porte plus de chiffres que la vue n'en demande : posé
//! presque exactement sur un point périodique, il exige des dizaines de
//! milliers de bits que ses voisins n'exigent pas. Le mener en virgule fixe puis
//! en GMP, sur un fil et deux fois par précision, prenait de 20 s à plus d'une
//! heure dans une image qui en demande deux.
//!
//! La précision descend à mesure que l'erreur croît : un seul passage suffit
//! dès que la précision de départ couvre l'orbite. Au-delà de
//! [`work::pixel_budget`], le pixel garde sa valeur approchée et un
//! avertissement.

use std::sync::atomic::{AtomicBool, Ordering};

use num_complex::Complex64;
use rug::{Complex, Float};

use super::orbit_par::ParSqr;
use super::sampling::DcGmpContext;
use super::types::FloatExp;
use crate::fractal::bytecode::direct_dd::E_MAX;
use crate::fractal::{work, FractalParams};

/// Au plus autant de pixels : au-delà, un fil par pixel vaut mieux.
pub(super) const MAX_PIXELS: usize = 3;
/// Bits gardés sous l'erreur présente.
const GUARD: i64 = 40;
/// Précision plancher.
const FLOOR: i64 = 128;

/// ns d'un pas à `bits` sur trois cœurs (machine de référence).
fn step_ns(bits: f64) -> f64 {
    100.0 + 0.3 * bits * (1.0 + (bits / 40_000.0).powf(0.6))
}

/// Fin d'un passage.
enum Pass {
    Done(u32, Complex64),
    /// Précision épuisée à cette itération.
    Spent(u32),
    /// Budget épuisé.
    Over,
}

/// Orbite de `c` depuis 0, à `prec` bits au départ, payée sur `left`. `None` si annulé.
fn pass(c: &Complex, prec: u32, params: &FractalParams, left: &mut f64, cancel: &AtomicBool) -> Option<Pass> {
    let (iteration_max, bailout) = (params.iteration_max, params.bailout);
    let mut cost = step_ns(prec as f64);
    let mut z = Complex::new(prec);
    let (mut t1, mut t2) = (Float::new(prec), Float::new(prec));
    let mut par = ParSqr::new(prec);
    // Borne absolue de l'erreur sur `z`.
    let mut e = FloatExp::zero();
    let c_abs = c.real().to_f64().hypot(c.imag().to_f64());
    let (mut n, mut bits) = (0u32, prec);
    let mut unit = FloatExp::new(1.0, -(prec as i32));
    loop {
        let at = Complex64::new(z.real().to_f64(), z.imag().to_f64());
        let size = at.norm() * (1.0 + 1e-15);
        let err = e.to_f64();
        if !(err < E_MAX) {
            return Some(Pass::Spent(n));
        }
        if (size - bailout).abs() <= err + 1e-12 * bailout {
            // La norme f64 ne tranche pas : `|z|² − R²` à pleine précision.
            let mut gap = Float::with_val(bits + 64, z.real().square_ref());
            gap += Float::with_val(bits + 64, z.imag().square_ref());
            gap -= bailout * bailout;
            if gap.to_f64().abs() <= 2.1 * bailout * err + 1e-300 {
                return Some(Pass::Spent(n));
            }
            if gap.is_sign_positive() {
                return Some(Pass::Done(n, at));
            }
        } else if size > bailout {
            return Some(Pass::Done(n, at));
        }
        if n >= iteration_max {
            return Some(Pass::Done(n, at));
        }
        if n & 0xff == 0 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        // Précision du pas : `GUARD` bits sous l'erreur.
        if e.mantissa != 0.0 {
            let need = (GUARD - e.exponent as i64).max(FLOOR);
            let want = (((need + 63) >> 6 << 6) as u32).min(prec);
            if want != bits {
                bits = want;
                z.set_prec(bits);
                t1.set_prec(bits);
                t2.set_prec(bits);
                unit = FloatExp::new(1.0, -(bits as i32));
                cost = step_ns(bits as f64);
            }
        }
        *left -= cost;
        if *left < 0.0 {
            return Some(Pass::Over);
        }
        let tiny = if size < 1e-280 {
            (FloatExp::from_gmp(z.real()).abs() + FloatExp::from_gmp(z.imag()).abs() + e) * 2.0
        } else {
            FloatExp::zero()
        };
        match par.as_mut() {
            Some(par) => par.step(&mut z, c, &mut t1, &mut t2),
            None => super::orbit::fast_sqr_step(&mut z, c, &mut t1, &mut t2),
        }
        // Moins de dix opérations arrondies, d'opérandes ≤ 2|z|² + |c|.
        let local = unit * (24.0 * (size * size + c_abs) + 1e-290);
        // `z` minuscule (retour de période) : hors du f64.
        let slope = if size < 1e-280 { tiny } else { FloatExp::from_f64(2.0 * size + err) };
        e = e * slope + local;
        n += 1;
    }
}

/// Bits que portent les chiffres écrits du centre de vue.
fn center_bits(params: &FractalParams) -> f64 {
    let digits = |hp: &Option<String>| {
        let mantissa = hp.as_deref().unwrap_or("").split(['e', 'E']).next().unwrap_or("");
        mantissa.bytes().filter(u8::is_ascii_digit).count()
    };
    digits(&params.center_x_hp).max(digits(&params.center_y_hp)) as f64 * std::f64::consts::LOG2_10
}

/// Mène `idx` à son compte exact. `Ok(None)` : au-delà du budget d'un pixel.
/// `Err(())` : annulé.
pub(super) fn exact(params: &FractalParams, idx: usize, cancel: &AtomicBool) -> Result<Option<(u32, Complex64)>, ()> {
    let width = params.width.max(1) as usize;
    let mut left = work::pixel_budget();
    let mut prec = (super::compute_perturbation_precision_bits(params) as u64 * 3 / 2).max(512);
    let mut steps = params.iteration_max as f64;
    let mut rate = 0.0;
    loop {
        // Itérations que ces bits portent, au rythme du passage précédent. La
        // précision descend : le pas moyen coûte moins de la moitié du premier.
        let reach = if rate > 0.0 { (prec as f64 / rate).min(steps) } else { 0.0 };
        if 0.4 * reach * step_ns(prec as f64) > left || prec > i32::MAX as u64 / 4 {
            return Ok(None);
        }
        let bits = prec as u32;
        let center = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
            Some(Ok(v)) => Float::with_val(bits + 64, v),
            _ => Float::with_val(bits + 64, f),
        };
        let (cx, cy) = (center(&params.center_x_hp, params.center_x), center(&params.center_y_hp, params.center_y));
        let (re, im) = super::direct_point(params, &cx, &cy, &DcGmpContext::new(params, bits + 64), idx, width);
        let c = Complex::with_val(bits, (re, im));
        // `c` arrondi : compté dans l'erreur de chaque pas.
        match pass(&c, bits, params, &mut left, cancel).ok_or(())? {
            Pass::Done(n, z) => return Ok(Some((n, z))),
            Pass::Over => return Ok(None),
            Pass::Spent(n) => {
                rate = prec as f64 / n.max(1) as f64;
                // Le compte est au moins `n` ; doubler, sans dépasser ce que le
                // plafond exige.
                steps = params.iteration_max as f64;
                let cap = 1.1 * rate * steps + 256.0;
                prec = (2 * prec).min(cap as u64).max(prec + prec / 2);
                // Un centre est choisi pour que son orbite s'évade ou se referme
                // dans ce que ses chiffres décrivent. Au-delà, le point est
                // quelconque et rien n'annonce une fin avant le plafond : autant
                // renoncer tout de suite si le plafond est hors budget.
                if prec as f64 > 1.5 * center_bits(params) + 512.0 && 0.4 * steps * step_ns(cap) > left {
                    return Ok(None);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Coût réel d'un pas, pour [`step_ns`].
    #[test]
    #[ignore]
    fn bench_step() {
        crate::fractal::gmp_kernels::tune();
        for bits in [256u32, 512, 1000, 2000, 2100, 2560, 3072, 4000, 5000, 6000, 8000, 16000, 32000, 64000, 128000, 512000] {
            let c = Complex::with_val(bits, (-0.12, 0.74));
            for par in [false, true] {
            let mut z = Complex::new(bits);
            let (mut a, mut b) = (Float::new(bits), Float::new(bits));
            let mut par = if par { ParSqr::new(bits) } else { None };
            let n = (300_000_000 / bits).min(100_000);
            let t = std::time::Instant::now();
            for _ in 0..n {
                match par.as_mut() {
                    Some(p) => p.step(&mut z, &c, &mut a, &mut b),
                    None => super::super::orbit::fast_sqr_step(&mut z, &c, &mut a, &mut b),
                }
            }
            println!("{bits} : {:.0} ns, modèle {:.0}", t.elapsed().as_nanos() as f64 / n as f64, step_ns(bits as f64));
            }
        }
    }

    use crate::fractal::{default_params_for_type, FractalType};

    /// Points chaotiques : même compte et même z que le GMP pur à une précision
    /// trois fois suffisante ; hors budget, aucune valeur inventée.
    #[test]
    fn exact_orbit_matches_plain_gmp() {
        let mut escaped = 0;
        for (cx, cy, cap) in [
            // Antenne et vallée : l'orbite perd ~1 bit par pas.
            ("-1.9", "1e-300", 4000),
            ("-1.99999", "1e-900", 9000),
            ("-1.543689012692076361570855971801747986525203297650983935240", "1e-200", 6000),
            ("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139", 20000),
            // Intérieur : borné jusqu'au plafond.
            ("-0.1", "0.2", 3000),
        ] {
            let mut p = default_params_for_type(FractalType::Mandelbrot, 1, 1);
            (p.center_x, p.center_y) = (cx.parse().unwrap(), cy.parse().unwrap());
            (p.center_x_hp, p.center_y_hp) = (Some(cx.into()), Some(cy.into()));
            p.iteration_max = cap;
            let (n, z) = exact(&p, 0, &AtomicBool::new(false)).unwrap().expect("dans le budget");
            let bits = 3 * cap.max(4000);
            let c = Complex::with_val(bits, (Float::parse(cx).unwrap(), Float::parse(cy).unwrap()));
            let mut w = Complex::new(bits);
            let mut k = 0;
            while k < cap && w.real().to_f64().hypot(w.imag().to_f64()) < p.bailout {
                w.square_mut();
                w += &c;
                k += 1;
            }
            let w = Complex64::new(w.real().to_f64(), w.imag().to_f64());
            assert_eq!(n, k, "{cx} {cy}");
            assert!((z - w).norm() <= 2.0 * E_MAX.max(1e-12 * w.norm()), "{cx} {cy} : {z} ≠ {w}");
            escaped += (n < cap) as usize;
        }
        assert!(escaped >= 3);
    }
}
