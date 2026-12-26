//! Premier étage de la correction directe : les pixels chaotiques dont l'orbite
//! est PROUVÉE bornée ([`trapping`]) gardent le plafond, sans être itérés.
//!
//! Sont essayés les pixels signalés que le f64 mène au plafond ; ce qu'il en dit
//! ne sert qu'à choisir qui essayer, jamais à conclure. Leur `z` final reste
//! celui du f64 : un point quelconque d'une orbite chaotique, qu'aucun mode de
//! couleur ne lit au plafond.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use num_complex::Complex64;
use rug::Float;

use super::{direct_points, long_stages, perf_enabled, DcGmpContext};
use crate::fractal::bytecode::trapping::{self, Candidate, Search};
use crate::fractal::bytecode::{Formula, Phase};
use crate::fractal::FractalParams;

/// `FRACTALL_TRAPPING=0` : chaque orbite bornée est itérée jusqu'au plafond (lu
/// une fois).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_TRAPPING").as_deref(), Ok("0") | Ok("off")))
}

/// Sépare `flagged` en pixels prouvés bornés et pixels à itérer.
/// `current` : comptes et `z` f64 de l'image entière.
pub(super) fn split_bounded(
    params: &FractalParams,
    phases: &[Phase],
    (cx, cy): (&Float, &Float),
    dc_ctx: &DcGmpContext,
    flagged: &[usize],
    current: (&[u32], &[Complex64]),
    cancel: &AtomicBool,
) -> super::long_stages::Out {
    let cap = params.iteration_max;
    let capped: Vec<usize> = flagged.iter().copied().filter(|&i| current.0[i] >= cap).collect();
    if capped.is_empty() || !enabled() || !trapping::supported(phases) {
        return (Vec::new(), flagged.to_vec());
    }
    let t = Instant::now();
    let width = params.width.max(1) as usize;
    let points = direct_points(params, cx, cy, dc_ctx, &capped, Float::to_f64);
    let candidates = capped
        .iter()
        .zip(points)
        .filter(|(_, p)| p.0.is_finite() && p.1.is_finite())
        .map(|(&i, point)| Candidate { at: ((i % width) as u32, (i / width) as u32), point })
        .collect();
    let search = Search {
        phases,
        julia: Formula::is_julia_for(params.fractal_type),
        other: (params.seed.re, params.seed.im),
        bailout: params.bailout,
        pixel_ns: long_stages::capped_orbit_cost(phases, cap),
        cancel,
    };
    let mut proved: Vec<usize> =
        search.prove(candidates).iter().map(|c| c.at.1 as usize * width + c.at.0 as usize).collect();
    proved.sort_unstable();
    if perf_enabled() {
        eprintln!("[BOUNDED] px={} proved={} time={:.3}s", capped.len(), proved.len(), t.elapsed().as_secs_f64());
    }
    let rest = flagged.iter().copied().filter(|i| proved.binary_search(i).is_err()).collect();
    (proved.into_iter().map(|i| (i, cap, current.1[i])).collect(), rest)
}
