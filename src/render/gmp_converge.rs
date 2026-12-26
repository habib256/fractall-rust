//! GMP à précision CROISSANTE : dernier recours des corrections.
//!
//! Un pixel que ni le dd ni le qd ne garantissent est presque toujours une
//! orbite chaotique dont le compte `n` exige ~`λ·n` bits : le GMP à la
//! précision de la vue (256 bits) y rend une valeur arbitraire. Chaque pixel
//! est donc mené à des précisions croissantes jusqu'à ce que deux d'entre
//! elles rendent le même compte ET le même z. Exiger z compte : deux
//! précisions insuffisantes tombent parfois sur le même compte (bords
//! Mandelbrot et Tricorn, 512 et 1024 bits d'accord sur un compte faux).
//!
//! Aucune limite de précision ; un budget de TRAVAIL (`fractal::work`), les
//! pixels les moins chers d'abord.

use std::sync::atomic::AtomicBool;

use num_complex::Complex64;

use super::std_reliability::{gmp_pixels, GmpPointContext};
use crate::fractal::bytecode::reliability as rel;
use crate::fractal::{work, FractalParams, FractalType};

/// Un pixel hors budget garde sa meilleure valeur ; `left` les compte.
pub(crate) struct Converged {
    pub values: Vec<(usize, u32, Complex64)>,
    pub left: usize,
}

/// ns par itération GMP pure à `bits` (machine de référence, ordre de grandeur).
pub(crate) fn step_ns(params: &FractalParams, bits: u32) -> f64 {
    let at_256 = match params.fractal_type {
        FractalType::MandelbrotSin | FractalType::JuliaSin => 15_000.0,
        // Puissance quelconque : `pow`, `atan2`, `sin`, `cos` MPFR à chaque pas.
        FractalType::Multibrot | FractalType::MultibrotJulia
            if crate::render::scalar_reliability::tracked_any_power(params).is_some() => 60_000.0,
        FractalType::Multibrot | FractalType::MultibrotJulia => 1_500.0,
        FractalType::MagnetJulia
        | FractalType::MagnetMandelbrot
        | FractalType::Nova
        | FractalType::Newton
        | FractalType::Mandelbulb => 1_200.0,
        FractalType::AlphaMandelbrot | FractalType::AlphaMandelbrotJulia => 400.0,
        _ if params.is_hybrid_formula() => 500.0,
        _ => 150.0,
    };
    // Sous ~2 000 bits les appels dominent, au-delà la multiplication.
    let x = bits as f64 / 256.0;
    at_256 * (0.6 + 0.4 * x.powf(1.5))
}

/// Budget des corrections GMP d'une image (`FRACTALL_RELIABILITY_GMP_MAX_FRACTION`
/// ≥ 1 : aucun).
pub(crate) fn budget() -> f64 {
    if rel::reliability_gmp_max_fraction() >= 1.0 {
        f64::INFINITY
    } else {
        work::frame_budget()
    }
}

/// Le GMP de ces pixels d'une vue en perturbation est-il admis : sous le
/// plafond en pixels, ou assez peu de travail (deux précisions) ?
pub(crate) fn affordable(params: &FractalParams, pixels: &[usize], iterations: &[u32]) -> bool {
    let bits = crate::fractal::perturbation::compute_perturbation_precision_bits(params).max(256);
    let steps: f64 = pixels.iter().map(|&i| iterations[i] as f64).sum();
    rel::gmp_escalation_allowed(pixels.len(), iterations.len(), rel::reliability_gmp_max_fraction())
        || 2.5 * steps * step_ns(params, bits) <= work::AUTO_BUDGET.min(budget())
}

fn same(a: (u32, Complex64), b: (u32, Complex64)) -> bool {
    let close = (a.1 - b.1).norm() <= 1e-6 * b.1.norm().max(1.0);
    a.0 == b.0 && (close || !(a.1.is_finite() && b.1.is_finite()))
}

/// Mène `pixels` à convergence. `estimate[i]` : compte approché du pixel `i`.
/// `first_free` : la première précision est calculée hors budget (vues où la
/// valeur de repli est fausse partout). `None` si annulé.
pub(crate) fn converge(
    params: &FractalParams,
    cancel: &AtomicBool,
    pixels: &[usize],
    estimate: &[u32],
    budget: f64,
    first_free: bool,
) -> Option<Converged> {
    let mut todo: Vec<(usize, u32, Option<Complex64>)> =
        pixels.iter().map(|&i| (i, estimate[i].max(1), None)).collect();
    let mut out = Converged { values: Vec::with_capacity(pixels.len()), left: 0 };
    let (mut spent, mut left_work) = (0.0, 0.0);
    let mut q = params.clone();
    q.engine.precision_bits = 0;
    let mut bits = crate::fractal::perturbation::compute_perturbation_precision_bits(params).max(256);
    let mut first = true;
    while !todo.is_empty() {
        let ns = step_ns(params, bits);
        // Ordre des pixels non fiables : dépend des fils. Celui-ci, non.
        todo.sort_unstable_by_key(|p| (p.1, p.0));
        let mut planned = spent;
        let fits = if first && first_free {
            todo.len()
        } else {
            todo.iter()
                .take_while(|p| {
                    planned += p.1 as f64 * ns;
                    planned <= budget
                })
                .count()
        };
        for (i, n, z) in todo.drain(fits..) {
            out.left += 1;
            left_work += n as f64 * ns;
            out.values.extend(z.map(|z| (i, n, z)));
        }
        q.engine.precision_bits = bits;
        let ctx = GmpPointContext::new(&q);
        let idx: Vec<usize> = todo.iter().map(|p| p.0).collect();
        let got = gmp_pixels(&q, &ctx, cancel, &idx)?;
        let mut next = Vec::new();
        for (p, (i, n, z)) in todo.iter().zip(got) {
            spent += n as f64 * ns;
            if p.2.is_some_and(|before| same((p.1, before), (n, z))) {
                out.values.push((i, n, z));
            } else {
                next.push((i, n, Some(z)));
            }
        }
        todo = next;
        bits = bits.saturating_add(bits / 2);
        first = false;
    }
    work::report(spent + left_work);
    if crate::fractal::perturbation::perf_enabled() {
        eprintln!(
            "[RELIABILITY-GMP] px={} left={} deepest={bits}b work={:.2e}",
            pixels.len(),
            out.left,
            spent
        );
    }
    Some(out)
}
