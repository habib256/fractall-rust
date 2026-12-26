//! Fiabilité du path f64 STANDARD (chantier de correction n° 1, 2026-11-18).
//!
//! Le mode Auto rend les vues dont le pixel dépasse ~1e-12 par l'itération
//! directe en f64 (`interp_batch`). Sur un bord chaotique à fort plafond,
//! l'arrondi y est amplifié par l'orbite : seahorse 1e10, 2500 it., 256×160,
//! 7,8 % de pixels faux contre le GMP pur — sans aucun signal. Le noyau par
//! lots porte désormais un traqueur de borne d'erreur
//! ([`iterate_bytecode_f64_batch_tracked`]) ; ce module décide QUAND le
//! brancher et recalcule les SEULS pixels signalés :
//!
//! - **Mandelbrot / Julia / Tricorn** (mapping sans K ni offset AA uniforme) :
//!   [`recompute_pixels_cpu`] — perturbation f64 tracée autour d'une orbite
//!   de référence au centre de la vue (≈ 1 ms à ces profondeurs), puis la
//!   chaîne existante dd → qd → GMP pour ce qu'elle juge encore non fiable.
//!   Même code que la correction des pixels du kernel GPU f32.
//! - **autres familles suivables** — Mandelbrot / Julia tournés et, par
//!   défaut, les variantes Julia de Burning Ship / Tricorn / Buffalo / Perp. BS
//!   (2026-11-19) ; toutes les autres en opt-in `FRACTALL_RELIABILITY_STD=all` : itération DIRECTE en double-double
//!   tracée (`bytecode::direct_dd`, ~10-15 ns/itération), puis GMP pur par
//!   pixel ([`iterate_point_mpc`], le juge de la QA) pour ce que le dd ne
//!   garantit pas, sous le plafond des familles sans dd de la perturbation —
//!   0,1 % des pixels OU 5 % des itérations de la frame — sinon valeur f64
//!   gardée et avertissement.
//! - **Burning Ship, Buffalo, Celtic, Perp. Burning Ship**, hybrides et
//!   opcodes : même chaîne. Leurs bords sont chaotiques : un compte `n` y
//!   demande jusqu'à ~0,9·n bits, donnés par `perturbation::long_stages` sous
//!   un budget de TRAVAIL (aucun plafond de bits ni de pixels).
//!
//! Interrupteurs (lus une fois) : `FRACTALL_RELIABILITY=off` coupe tout,
//! `observe` suit et rapporte sans corriger ; `FRACTALL_RELIABILITY_STD=0`
//! coupe ce seul path, `all` y ajoute les familles hors Mandelbrot/Julia.
//!
//! [`iterate_bytecode_f64_batch_tracked`]: crate::fractal::bytecode::interp_batch::iterate_bytecode_f64_batch_tracked
//! [`recompute_pixels_cpu`]: crate::fractal::perturbation::recompute_pixels_cpu

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use num_complex::Complex64;
use rayon::prelude::*;
use rug::Float;

use crate::fractal::bytecode::interp_batch::phases_trackable;
use crate::fractal::bytecode::reliability::{self as rel, ReliabilityMode};
use crate::fractal::bytecode::Phase;
use crate::fractal::gmp::{complex_from_xy, complex_to_complex64, iterate_formula_mpc, iterate_point_mpc, MpcParams};
use crate::fractal::perturbation::{
    compute_perturbation_precision_bits, direct_dd_phases, direct_fixed_applies, direct_point, direct_stage_fits, direct_stages,
    effective_pixel_size, perf_enabled, recompute_pixels_with, DcGmpContext, SHALLOW_DD_PIXEL,
};
use crate::fractal::perturbation::ReferenceOrbitCache;
use crate::fractal::{FractalParams, FractalType, PlaneTransform};
use crate::render::gmp_converge::{self, converge};

/// Le suivi du path standard est-il coupé (`FRACTALL_RELIABILITY_STD=0`) ?
/// Partagé avec le suivi des boucles scalaires (`scalar_reliability`).
pub(crate) fn std_scope_is_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| parse_off(std::env::var("FRACTALL_RELIABILITY_STD").ok().as_deref()))
}

fn parse_off(raw: Option<&str>) -> bool {
    matches!(raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("0") | Some("off") | Some("false"))
}

/// Correction des pixels signalés : par perturbation (Mandelbrot / Julia) ou
/// par les étages directs puis GMP à précision croissante (tout le reste).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StdCorrection {
    Perturbation,
    GmpCapped,
}

/// Erreur absolue que la transformation de plan f64 ajoute au point `p` :
/// arrondi du pixel (`e_p`, centre + décalage) transporté par la dérivée,
/// plus l'arrondi des opérations de [`PlaneTransform::transform`].
pub fn plane_error(plane: PlaneTransform, p: Complex64) -> f64 {
    const U4: f64 = 4.0 * rel::U;
    let l1 = |z: Complex64| z.re.abs() + z.im.abs();
    let e_p = U4 * l1(p);
    let one = Complex64::new(1.0, 0.0);
    // 4p(1 − p) : dérivée 4(1 − 2p), reste 4e² ; trois produits, une somme.
    let lambda = || {
        let e = 4.0 * l1(one - p * 2.0) * e_p + 4.0 * e_p * e_p + 4.0 * U4 * l1(p) * (1.0 + l1(p));
        (p * (one - p) * 4.0, e)
    };
    // 1/w connu à `e` près : |1/w − 1/ŵ| = |w − ŵ| / (|w|·|ŵ|).
    let inverse = |w: Complex64, e: f64| {
        let n = w.norm();
        if n > e { e / (n * (n - e)) + 2.0 * U4 / n } else { f64::INFINITY }
    };
    let shifted = |a: f64| {
        let w = p + Complex64::new(a, 0.0);
        inverse(w, e_p + U4 * l1(w))
    };
    match plane {
        PlaneTransform::Mu => 0.0,
        PlaneTransform::Inversion => shifted(0.0),
        PlaneTransform::InversionShifted => shifted(0.25),
        PlaneTransform::InversionSpecial => shifted(-1.40115),
        PlaneTransform::Lambda => lambda().1,
        PlaneTransform::InversionLambda | PlaneTransform::InversionLambdaMinus1 => {
            let (w, e) = lambda();
            inverse(w, e) + U4
        }
    }
}

/// Plan de suivi du path standard pour ce rendu : `Some((correction,
/// escalade))` si le noyau par lots doit tourner avec le traqueur.
/// `escalade == false` : mode `observe` (rapport seulement).
pub fn std_tracking_plan(
    params: &FractalParams,
    phase: &[Phase],
) -> Option<(StdCorrection, bool)> {
    plan_for(params, phase, rel::reliability_mode(), std_scope_is_off())
}

fn plan_for(
    params: &FractalParams,
    phase: &[Phase],
    mode: ReliabilityMode,
    off: bool,
) -> Option<(StdCorrection, bool)> {
    if !mode.tracks() || off || !phases_trackable(phase) {
        return None;
    }
    let mandelbrot_like = !crate::fractal::bytecode::Formula::is_julia_for(params.fractal_type);
    // Graine non nulle : ni la perturbation ni les boucles GMP pures ne la
    // portent (cf. `seeded_mandelbrot_is_never_rendered_by_perturbation`).
    if mandelbrot_like && (params.seed.re != 0.0 || params.seed.im != 0.0) {
        return None;
    }
    let escalate = mode == ReliabilityMode::Escalate;
    // Tricorn (2026-11-19) : même correction que Mandelbrot / Julia — ses
    // pixels signalés sont recalculés par la perturbation tracée de la
    // famille, puis en GMP pur pour ce qu'elle signale encore (pas de dd).
    let perturbable = matches!(
        params.fractal_type,
        FractalType::Mandelbrot | FractalType::Julia | FractalType::Tricorn
    ) && params.engine.use_bytecode_engine
        && params.plane_transform == PlaneTransform::Mu
        && !params.is_hybrid_formula()
        && params.transform_matrix().is_none()
        && params.sampling.aa_subpixel_offset == [0.0, 0.0];
    if perturbable {
        return Some((StdCorrection::Perturbation, escalate));
    }
    // Tout le reste (vues tournées, autres plans, Multibrot entier, familles à
    // pliage et leurs variantes Julia, hybrides) : étages directs, puis GMP
    // (`DcGmpContext` porte K, `direct_point` la transformation).
    Some((StdCorrection::GmpCapped, escalate))
}

/// Vue où l'image f64 brute ne vaut plus rien (pixel < 1e-13, ~450 ulp de 1).
pub(crate) fn deep_view(params: &FractalParams) -> bool {
    effective_pixel_size(params) < SHALLOW_DD_PIXEL
}

/// Le path f64 standard rend-il cette vue profonde JUSTE — traqueur actif,
/// pixels signalés refaits par les étages directs à la précision voulue ? Il
/// remplace alors le GMP de chaque pixel (×20 à ×50 plus lent).
pub fn std_certifies_deep_view(params: &FractalParams) -> bool {
    crate::render::escape_time::batch_phase_for(params).is_some_and(|phase| {
        std_tracking_plan(params, &phase) == Some((StdCorrection::GmpCapped, true))
            && direct_fixed_applies(params, &phase)
            && direct_dd_phases(params, true).is_some()
    })
}

/// Recalcule les pixels `flagged` (indices plein cadre) et écrit les valeurs
/// corrigées dans `iterations` / `zs`. Renvoie le nombre de pixels corrigés
/// (`None` si annulé).
pub fn correct_std_pixels(
    params: &FractalParams,
    correction: StdCorrection,
    cancel: &AtomicBool,
    flagged: &[usize],
    iterations: &mut [u32],
    zs: &mut [Complex64],
) -> Option<usize> {
    correct_std_pixels_cached(params, correction, cancel, flagged, iterations, zs, None, None)
}

/// [`correct_std_pixels`] avec le cache d'orbite du dispatcher : la référence
/// de la correction par perturbation (orbite GMP au centre + tables) y est
/// LUE si elle est valide pour la vue (`ReferenceOrbitCache::is_valid_for` :
/// même centre HP, précision et plafond suffisants) et y est RANGÉE sinon —
/// passes progressives GUI, rendu final après la sonde d'itérations. Seahorse
/// 1e7 à 90 000 it. : la référence (orbite intérieure de 90 001 points)
/// faisait la moitié du temps de correction.
pub fn correct_std_pixels_cached(
    params: &FractalParams,
    correction: StdCorrection,
    cancel: &AtomicBool,
    flagged: &[usize],
    iterations: &mut [u32],
    zs: &mut [Complex64],
    orbit_cache: Option<&mut Option<Arc<ReferenceOrbitCache>>>,
    // Reçoit les pixels laissés à leur valeur d'entrée.
    left_out: Option<&mut Vec<usize>>,
) -> Option<usize> {
    if flagged.is_empty() {
        return Some(0);
    }
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let t = std::time::Instant::now();
    let n_pixels = iterations.len();
    let mut dd_fixed = 0usize;
    let fixed: Vec<(usize, u32, Complex64)> = match correction {
        StdCorrection::Perturbation => {
            let mut orbit_params = params.clone();
            orbit_params.engine.precision_bits = compute_perturbation_precision_bits(params);
            let previous = orbit_cache.as_ref().and_then(|c| c.as_ref()).cloned();
            let cache = crate::fractal::perturbation::orbit::compute_reference_orbit_cached(
                &orbit_params,
                Some(cancel),
                previous.as_ref(),
                None,
                false,
            )?;
            let hit = previous.as_ref().is_some_and(|p| Arc::ptr_eq(p, &cache));
            if let Some(slot) = orbit_cache {
                *slot = Some(Arc::clone(&cache));
            }
            if perf_enabled() {
                eprintln!(
                    "[RELIABILITY-STD] reference orbit+bla={:.3}s ref_len={} cache={}",
                    t.elapsed().as_secs_f64(),
                    cache.orbit.z_ref_f64.len(),
                    if hit { "hit" } else { "miss" }
                );
            }
            recompute_pixels_with(&orbit_params, &cache, flagged, Some(iterations))
        }
        StdCorrection::GmpCapped => {
            let ctx = GmpPointContext::new(params);
            // Étages DIRECTS d'abord — double-double (~10-15 ns/itération)
            // puis quad-double, contre ~150 en GMP pur : ils ne rendent que
            // des pixels garantis, le reste seul passe au GMP sous plafond.
            // Le reste passe au GMP à précision croissante — sauf ce que les
            // étages longs laissent, qui a déjà épuisé le budget de travail.
            let mut fixed_point = false;
            // Hors de portée de tout étage direct : le f64 de repli est faux
            // partout, la première précision GMP est due à tous.
            let mut no_stage = deep_view(params);
            let (mut fixed, rest) = match direct_dd_phases(params, true) {
                Some(phase) => {
                    fixed_point = direct_fixed_applies(params, &phase);
                    no_stage &= !fixed_point && !direct_stage_fits(params, 212.0);
                    direct_stages(params, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, flagged, Some((iterations, zs)), Some(iterations), cancel)
                }
                None => (Vec::new(), flagged.to_vec()),
            };
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            dd_fixed = fixed.len();
            let mut left = rest.len();
            if left > 0 && !fixed_point {
                let c = converge(params, cancel, &rest, iterations, gmp_converge::budget(), no_stage)?;
                fixed.extend(c.values);
                left = c.left;
            }
            if left > 0 {
                eprintln!(
                    "[RELIABILITY-STD] {left} unreliable pixels ({:.2} %) not guaranteed (type {:?}) — over the work budget; lower --iterations, or set FRACTALL_DIRECT_WORK_BUDGET=inf to correct them all",
                    100.0 * left as f64 / n_pixels.max(1) as f64,
                    params.fractal_type
                );
            }
            fixed
        }
    };
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let n = fixed.len();
    if let Some(left_out) = left_out {
        let mut done = vec![false; n_pixels];
        fixed.iter().for_each(|f| done[f.0] = true);
        left_out.extend(flagged.iter().filter(|&&i| !done[i]));
    }
    for (idx, it, z) in fixed {
        iterations[idx] = it;
        zs[idx] = z;
    }
    if perf_enabled() {
        eprintln!(
            "[RELIABILITY-STD] flagged={} ({:.3} %) corrected={} dd_direct={} via={:?} time={:.3}s",
            flagged.len(),
            100.0 * flagged.len() as f64 / n_pixels.max(1) as f64,
            n,
            dd_fixed,
            correction,
            t.elapsed().as_secs_f64()
        );
    }
    Some(n)
}

/// Point exact d'un pixel : centre HP + dc GMP (K compris), à la précision
/// de la perturbation. Partagé par l'étage double-double et le GMP pur.
pub(crate) struct GmpPointContext {
    pub prec: u32,
    gmp_params: MpcParams,
    pub cx: Float,
    pub cy: Float,
    pub dc_ctx: DcGmpContext,
}

impl GmpPointContext {
    pub(crate) fn new(params: &FractalParams) -> Self {
        // Plancher 256 b : cet étage ARBITRE ce que le dd (~106 b) et le qd
        // (~212 b) directs n'ont pas garanti. Avec un `precision_bits`
        // utilisateur abaissé la formule retombe à 128 b sur une vue peu
        // profonde — moins que le qd qu'elle doit départager (même défaut
        // fermé dans `scalar_reliability::correct`, Mandelbulb 1667 ≠ 1492).
        // 256 est la valeur par défaut : sorties par défaut inchangées.
        let prec = compute_perturbation_precision_bits(params).max(256);
        let mut gp = params.clone();
        gp.engine.precision_bits = prec;
        let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
            Some(Ok(v)) => Float::with_val(prec, v),
            _ => Float::with_val(prec, f),
        };
        Self {
            prec,
            gmp_params: MpcParams::from_params(&gp),
            cx: parse(&params.center_x_hp, params.center_x),
            cy: parse(&params.center_y_hp, params.center_y),
            dc_ctx: DcGmpContext::new(params, prec),
        }
    }
}

pub(crate) fn gmp_pixels(
    params: &FractalParams,
    ctx: &GmpPointContext,
    cancel: &AtomicBool,
    flagged: &[usize],
) -> Option<Vec<(usize, u32, Complex64)>> {
    let width = params.width.max(1) as usize;
    let prec = ctx.prec;
    let hybrid = crate::fractal::bytecode::hybrid_formula(params);
    let out: Vec<_> = flagged
        .par_iter()
        .map(|&idx| {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let (re, im) = direct_point(params, &ctx.cx, &ctx.cy, &ctx.dc_ctx, idx, width);
            let point = complex_from_xy(prec, re, im);
            let (it, z) = match hybrid.as_ref() {
                Some(f) => iterate_formula_mpc(&ctx.gmp_params, f, &point),
                None => iterate_point_mpc(&ctx.gmp_params, &point),
            };
            Some((idx, it, complex_to_complex64(&z)))
        })
        .collect();
    out.into_iter().collect()
}

#[cfg(test)]
#[path = "std_reliability_tests.rs"]
mod tests;
