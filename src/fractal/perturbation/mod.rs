//! Module de perturbation pour les zooms profonds (Section 2 de la théorie des zooms profonds).
//!
//! # Section 2: Perturbation
//!
//! Low precision deltas relative to high precision orbit.
//!
//! Pour les zooms très profonds (>1e13), la précision standard f64 devient insuffisante.
//! La méthode de perturbation permet de calculer les pixels avec une précision relative
//! en utilisant:
//!
//! 1. **Orbite de référence haute précision** `Z_m` calculée au centre de l'image (GMP)
//! 2. **Deltas de perturbation basse précision** `z_n` relatifs à cette orbite (f64)
//!
//! ## Formules mathématiques
//!
//! - **Pixel orbit**: `Z_m + z_n` où:
//!   - `Z_m` est l'orbite de référence haute précision à l'itération `m`
//!   - `z_n` est le delta de perturbation basse précision à l'itération `n`
//!
//! - **Point C du pixel**: `C + c` où:
//!   - `C` est le point de référence (centre de l'image)
//!   - `c` est l'offset du pixel par rapport au centre
//!
//! - **Formule de perturbation**: `z_{n+1} = 2·Z_m·z_n + z_n² + c`
//!
//!   Cette formule découle du développement de Taylor de `(Z_m + z_n)² + (C + c)`:
//!   ```text
//!   (Z_m + z_n)² + (C + c) = Z_m² + 2·Z_m·z_n + z_n² + C + c
//!                           = (Z_m² + C) + (2·Z_m·z_n + z_n² + c)
//!                           = Z_{m+1} + z_{n+1}
//!   ```
//!
//! ## Initialisation
//!
//! - `m` et `n` commencent à 0 (`m = 0`, `n = 0`)
//! - `z_0 = 0` (delta initial = 0 pour Mandelbrot)
//!
//! **Note**: Dans le code, `m` et `n` sont représentés par une seule variable `n` qui est toujours
//! synchronisée (`m = n`). Pour Julia, l'initialisation diffère: `z_0 = c` (delta initial = offset du pixel).
//!
//! ## Avantages
//!
//! - Calcul de l'orbite de référence une seule fois (au centre)
//! - Calcul des pixels en f64 (rapide) au lieu de GMP (lent)
//! - Permet les zooms jusqu'à ~1e15 avant de nécessiter GMP complet
//!
//! ## Rebasing
//!
//! Rebasing to avoid glitches: when `|Z_m + z_n| < |z_n|`, replace `z_n` with `Z_m + z_n`
//! and reset the reference iteration count `m` to 0.
//!
//! **Dans le code**: Comme `m = n` (une seule variable `n`), réinitialiser `n` à 0 équivaut
//! à réinitialiser `m` à 0.
//!
//! ## Optimisations
//!
//! - **Bivariate Linear Approximation (BLA)**: Sometimes, `l` iterations starting at `n` can be
//!   approximated by bivariate linear function: `z_{n+l} = A_{n,l}·z_n + B_{n,l}·c`. This is valid
//!   when the non-linear part of the full perturbation iterations is so small that omitting it would
//!   cause fewer problems than the rounding error of the low precision data type.
//!
//! - **ABS Variation BLA**: The only problem with the Mandelbrot set is the non-linearity, but some
//!   other formulas have other problems, for example the Burning Ship, defined by:
//!   `X + iY → (|X| + i|Y|)² + C`. The absolute value folds the plane when `X` or `Y` are near 0,
//!   so the single step BLA radius becomes the minimum of the non-linearity radius and the folding
//!   radii: `R = max{0, min{ε·inf|A| - sup|B|·|c| / inf|A|, |X|, |Y|}}`. Currently Fraktaler 3 uses
//!   a fudge factor for paranoia, dividing `|X|` and `|Y|` by 2. The merged BLA step radius is unchanged.
//!
//! - **Non-Conformal BLA**: The Mandelbrot set is conformal (angles are preserved). This means
//!   complex numbers can be used for derivatives. Some other formulas are not conformal, for
//!   example the Tricorn aka Mandelbar, defined by: `X + iY → (X - iY)² + C`. For non-conformal
//!   formulas, replace complex numbers by 2×2 real matrices for `A`, `B`. Be careful finding norms:
//!   define `sup|M|` and `inf|M|` as the largest and smallest singular values of `M`. Then:
//!   - Single step BLA radius: `R = ε·inf|A| - sup|B|·|c| / inf|A|`
//!   - Merging BLA steps radius: `R_z = max{0, min{R_x, R_y - sup|B_x|·|c| / sup|A_x|}}`
//! - **Séries**: Approximation par séries de Taylor pour les termes d'ordre supérieur
//! - **Rebasing**: Quand `|Z_m + z_n| < |z_n|`, remplace `z_n` par `Z_m + z_n` et réinitialise `m` à 0
//! - **Hybrid BLA**: For a hybrid loop with multiple phases, you need multiple references, one
//!   starting at each phase in the loop. Rebasing switches to the reference for the current phase.
//!   You need one BLA table per reference. Current implementation uses secondary references for
//!   glitch correction, where each reference has its own orbit and BLA table.
//! - **Détection de glitches**: Recalcule en GMP les pixels suspects

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Instant;

use num_complex::Complex64;
use rayon::prelude::*;

use crate::fractal::bytecode::trunk;
use crate::fractal::bytecode::compile_formula;
use crate::fractal::bytecode::pixel_loop_gmp::iterate_pixel_gmp;
use crate::fractal::gmp::{complex_from_xy, complex_to_complex64, iterate_point_mpc, MpcParams};
use crate::fractal::perturbation::compress::strip_orbit_arrays_for_compress;
use crate::fractal::perturbation::delta::{bytecode_path_label, iterate_pixel_with_dd};
use crate::fractal::perturbation::orbit::{
    compute_reference_orbit, compute_reference_orbit_cached,
};
use crate::fractal::perturbation::types::{ComplexExp, DeltaResult, FloatExp};
use crate::fractal::{FractalParams, FractalType};
use rug::Float;

/// Le pixel passe par le path bytecode/F3 (BLA mat2 + rebasing F3 strict) ?
/// Si oui, `iterate_pixel` retourne toujours `glitched: false` et le post-traitement
/// (neighbor pass Pauldelbrot + secondary references) n'est qu'overhead + source
/// de pixels divergents (corrigés via GMP avec résultat ≠ fexp).
fn uses_bytecode_path(params: &FractalParams) -> bool {
    params.engine.use_bytecode_engine
        && compile_formula(params.fractal_type, params.formula.multibrot_power).is_some()
}

pub mod bla;
pub mod compress;
pub mod counter;
pub mod dd;
pub mod qd;
pub mod orbit_qd;
mod circle;
mod correct_qd;
pub(crate) mod long_stages;
use correct_qd::qd_stage;

/// Rapport du détecteur de fiabilité (G9.6) : ligne `[RELIABILITY]` (quand
/// le suivi est actif et que les stats perturbation — `FRACTALL_PERTURB_STATS`,
/// actives par défaut — ou `FRACTALL_RELIABILITY_LOG` le demandent) et dump
/// des bornes d'erreur (`FRACTALL_RELIABILITY_DUMP=path`, f32
/// little-endian par pixel, ligne par ligne) pour la calibration hors-ligne.
fn report_reliability(
    params: &FractalParams,
    ratios: &[f32],
    unreliable: &[usize],
    width: usize,
    height: usize,
) {
    let mode = crate::fractal::bytecode::reliability::reliability_mode();
    if !mode.tracks() {
        return;
    }
    if perf_enabled() || std::env::var_os("FRACTALL_RELIABILITY_LOG").is_some() {
        eprintln!(
            "[RELIABILITY] mode={:?} runaway={:e} flagged={}/{} ({:.4}%) type={:?}",
            mode,
            crate::fractal::bytecode::reliability::reliability_runaway(),
            unreliable.len(),
            width * height,
            100.0 * unreliable.len() as f64 / (width * height).max(1) as f64,
            params.fractal_type,
        );
    }
    if let Some(path) = std::env::var_os("FRACTALL_RELIABILITY_DUMP") {
        let bytes: Vec<u8> = ratios.iter().flat_map(|r| r.to_le_bytes()).collect();
        if let Err(e) = std::fs::write(&path, &bytes) {
            eprintln!("[RELIABILITY] cannot write dump {:?}: {e}", path);
        }
    }
}

/// Fix G3 (anneaux concentriques) : `max_perturb_iterations` / `max_bla_steps`
/// ne doivent JAMAIS plafonner sous `iteration_max`. Comme `iters_ptb ≤ n <
/// iteration_max`, un cap < iteration_max tronque les pixels qui ont besoin de
/// beaucoup de pas directs → ils sortent tôt avec un compte d'itération
/// ~radial → anneaux (cf. cusp -0.75, défaut 1024 < iter requis ~1700). F3 met
/// `maximum_perturb_iterations = iterations` ; on s'aligne. Le loader TOML le
/// faisait déjà ; ceci couvre GUI + CLI non-TOML ET tout appel pixel isolé
/// (`recompute_pixels_cpu` : oublié, il rendait 1024 sur l'hôte GPU f32).
fn with_uncapped_perturb_limits(params: &FractalParams) -> FractalParams {
    let mut p = params.clone();
    p.perturbation.max_perturb_iterations =
        p.perturbation.max_perturb_iterations.max(p.iteration_max);
    p.perturbation.max_bla_steps = p.perturbation.max_bla_steps.max(p.iteration_max);
    p
}

/// Correction **dd** des pixels non fiables (G9.6) : orbite référence dd
/// (~106 b, centrée sur la vue) + boucle pixel dd avec dc dd, sur les SEULS
/// pixels désignés — la même arithmétique que l'escalade frame entière
/// (`use_dd_tier`), sans payer les pixels fiables. ~25× moins cher qu'une
/// correction GMP par pixel sur les orbites longues. Hypothèses (gardées par
/// l'appelant) : Mandelbrot bytecode, sans nucleus (K appliquée au dc dd).
///
/// Renvoie `(index, iterations, z_final, statut)`, ou `None` si l'orbite dd
/// n'a pu être construite (annulation). `track` : détecteur de fiabilité dd
/// (faux = boucle dd complète « meilleur effort », celle d'avant le
/// garde-fou, pour les pixels laissés hors budget GMP).
/// Un étage direct de `bits` bits sert-il à cette profondeur ? Le pixel en
/// absorbe `−log2(taille)` ; il en faut encore une trentaine pour
/// l'amplification des erreurs, sans quoi l'étage refuse presque tout.
pub(crate) fn direct_stage_fits(params: &FractalParams, bits: f64) -> bool {
    bits >= 32.0 - effective_pixel_size(params).log2()
}

/// Phase à itérer par l'étage double-double direct de la correction, ou
/// `None` s'il ne s'applique pas : formule mono-phase à opcodes simples, plan
/// Mu, vue à portée d'un étage, et — sauf `with_dd_tier_types` — PAS le
/// Mandelbrot non hybride (dans la correction par perturbation son tier dd
/// de perturbation, plus rapide, passe avant ; la correction `GmpCapped` du
/// path standard, qui sert le Mandelbrot TOURNÉ, n'a pas ce tier). Graine
/// non nulle d'un type Mandelbrot-like : exclue (le GMP pur de repli ne la
/// porte pas non plus).
pub(crate) fn direct_dd_phase(
    params: &FractalParams,
    with_dd_tier_types: bool,
) -> Option<Vec<crate::fractal::bytecode::Phase>> {
    // La correction par perturbation ne suit pas les hybrides.
    if params.is_hybrid_formula() {
        return None;
    }
    direct_dd_phases(params, with_dd_tier_types)
}

/// [`direct_dd_phase`], hybrides et opcodes compris (path f64 standard).
pub(crate) fn direct_dd_phases(
    params: &FractalParams,
    with_dd_tier_types: bool,
) -> Option<Vec<crate::fractal::bytecode::Phase>> {
    use crate::fractal::bytecode::{direct_dd, formula_for_params, Formula};
    if !direct_dd::direct_dd_enabled()
        || (!with_dd_tier_types && crate::fractal::wisdom::dd_tier_applicable(params))
        || !direct_stage_fits(params, DEEPEST_DIRECT_BITS)
    {
        return None;
    }
    let mandelbrot_like = !Formula::is_julia_for(params.fractal_type);
    if mandelbrot_like && (params.seed.re != 0.0 || params.seed.im != 0.0) {
        return None;
    }
    let formula = formula_for_params(params)?;
    direct_dd::phases_supported(&formula.phases).then_some(formula.phases)
}

/// Étage double-double DIRECT d'une correction : itère les pixels `flagged`
/// (indices plein cadre) en double-double tracé depuis le point exact
/// `centre HP + dc` (dc en GMP : K, jitter AA et décalage de référence
/// compris). Renvoie `(pixels garantis, pixels à recalculer en GMP)`.
pub(crate) fn direct_dd_pixels(
    params: &FractalParams,
    phase: &[crate::fractal::bytecode::Phase],
    cx: &Float,
    cy: &Float,
    dc_ctx: &DcGmpContext,
    flagged: &[usize],
) -> StageOut {
    use crate::fractal::bytecode::{direct_dd as ddd, direct_simd};
    use crate::fractal::perturbation::dd::DoubleDouble;
    let is_julia = crate::fractal::bytecode::Formula::is_julia_for(params.fractal_type);
    let seed = (
        DoubleDouble::from_f64(params.seed.re),
        DoubleDouble::from_f64(params.seed.im),
    );
    let points = direct_points(params, cx, cy, dc_ctx, flagged, ddd::dd_from_gmp);
    let tried: Vec<ddd::DirectDdResult> =
        direct_simd::direct_dd_lanes(phase, &points, seed, is_julia, params.iteration_max, params.bailout);
    split_direct_results(flagged, tried)
}

/// Point exact `centre HP + dc` d'un pixel (dc en GMP : K, jitter AA et
/// décalage de référence compris), transformation de plan appliquée.
pub(crate) fn direct_point(
    params: &FractalParams,
    cx: &Float,
    cy: &Float,
    dc_ctx: &DcGmpContext,
    idx: usize,
    width: usize,
) -> (Float, Float) {
    let dc_gmp = dc_ctx.compute_dc(idx % width, idx / width);
    let mut re = cx.clone();
    re += dc_gmp.real();
    let mut im = cy.clone();
    im += dc_gmp.imag();
    if params.plane_transform == crate::fractal::PlaneTransform::Mu {
        return (re, im);
    }
    let prec = re.prec();
    params.plane_transform.transform_gmp(&rug::Complex::with_val(prec, (re, im)), prec).into_real_imag()
}

/// [`direct_point`] de chaque pixel, converti par `conv`. Sans rotation,
/// jitter ni transformation de plan, `x` ne dépend que de la colonne et `y` que
/// de la ligne : une conversion GMP par colonne et par ligne au lieu de deux
/// par pixel (la moitié de l'étage td en 720p), mêmes valeurs.
pub(crate) fn direct_points<T: Copy + Send + Sync>(
    params: &FractalParams,
    cx: &Float,
    cy: &Float,
    dc_ctx: &DcGmpContext,
    pixels: &[usize],
    conv: impl Fn(&Float) -> T + Sync,
) -> Vec<(T, T)> {
    let (width, height) = (params.width.max(1) as usize, params.height.max(1) as usize);
    let point = |idx: usize| direct_point(params, cx, cy, dc_ctx, idx, width);
    let separable = params.plane_transform == crate::fractal::PlaneTransform::Mu
        && dc_ctx.rot.is_none()
        && dc_ctx.aa_jitter.is_none();
    if separable && pixels.len() > width + height {
        let xs: Vec<T> = (0..width).into_par_iter().map(|i| conv(&point(i).0)).collect();
        let ys: Vec<T> = (0..height).into_par_iter().map(|j| conv(&point(j * width).1)).collect();
        return pixels.iter().map(|&idx| (xs[idx % width], ys[idx / width])).collect();
    }
    let both = |&idx: &usize| {
        let (re, im) = point(idx);
        (conv(&re), conv(&im))
    };
    pixels.par_iter().map(both).collect()
}

/// Sortie d'un étage : pixels garantis, pixels refusés, itérations faites sur
/// les refusés avant l'abandon.
type StageOut = (Vec<(usize, u32, Complex64)>, Vec<usize>, u64);

fn split_direct_results(
    flagged: &[usize],
    tried: Vec<crate::fractal::bytecode::direct_dd::DirectDdResult>,
) -> StageOut {
    let mut fixed = Vec::with_capacity(tried.len());
    let mut rest = Vec::new();
    let ko: u64 = tried.iter().filter(|r| !r.reliable).map(|r| r.iteration as u64).sum();
    if perf_enabled() {
        let ok: u64 = tried.iter().filter(|r| r.reliable).map(|r| r.iteration as u64).sum();
        eprintln!("[DIRECT-STAGE] kept_iters={ok} refused_iters={ko} (iterations done before the stage gave up)");
    }
    for (&idx, r) in flagged.iter().zip(tried) {
        if r.reliable {
            fixed.push((idx, r.iteration, r.z));
        } else {
            rest.push(idx);
        }
    }
    (fixed, rest, ko)
}

/// Étage quad-double DIRECT (~212 bits) : comme [`direct_dd_pixels`], pour
/// les pixels que le double-double direct ne garantit pas. Pas de plafond en
/// fraction de pixels : il ne remplace que du GMP pur, plusieurs fois plus
/// cher (éléphants 1e7, 60 000 it., 256×160 : 3 885 pixels en 7,8-9,6 s contre
/// 24,8 s en GMP pur à 256 b, machine chargée).
pub(crate) fn direct_qd_pixels(
    params: &FractalParams,
    phase: &[crate::fractal::bytecode::Phase],
    cx: &Float,
    cy: &Float,
    dc_ctx: &DcGmpContext,
    flagged: &[usize],
) -> StageOut {
    use crate::fractal::bytecode::{direct_dd as ddd, direct_simd};
    use crate::fractal::perturbation::qd::Qd;
    let is_julia = crate::fractal::bytecode::Formula::is_julia_for(params.fractal_type);
    let seed = (Qd::from_f64(params.seed.re), Qd::from_f64(params.seed.im));
    let points = direct_points(params, cx, cy, dc_ctx, flagged, ddd::qd_from_gmp);
    let tried: Vec<ddd::DirectDdResult> =
        direct_simd::direct_qd_lanes(phase, &points, seed, is_julia, params.iteration_max, params.bailout);
    split_direct_results(flagged, tried)
}

/// Étage triple-double DIRECT (~159 bits) : comme [`direct_qd_pixels`],
/// entre le double-double et le quad-double. Le dd abandonne les pixels d'un
/// bord parabolique à 84-87 % de leur orbite : la plupart n'ont besoin que de
/// quelques dizaines de bits de plus, au prix td plutôt qu'au prix qd.
pub(crate) fn direct_td_pixels(
    params: &FractalParams,
    phase: &[crate::fractal::bytecode::Phase],
    cx: &Float,
    cy: &Float,
    dc_ctx: &DcGmpContext,
    flagged: &[usize],
) -> StageOut {
    use crate::fractal::bytecode::direct_simd::{self, Td};
    use crate::fractal::bytecode::direct_dd as ddd;
    let is_julia = crate::fractal::bytecode::Formula::is_julia_for(params.fractal_type);
    let seed = (Td::from_f64(params.seed.re), Td::from_f64(params.seed.im));
    let points = direct_points(params, cx, cy, dc_ctx, flagged, ddd::td_from_gmp);
    let tried: Vec<ddd::DirectDdResult> =
        direct_simd::direct_td_lanes(phase, &points, seed, is_julia, params.iteration_max, params.bailout);
    split_direct_results(flagged, tried)
}

/// Étages directs AU-DELÀ du double-double : triple-double puis quad-double
/// (`FRACTALL_DIRECT_TD=0` / `FRACTALL_DIRECT_QD=0` coupent l'un ou
/// l'autre). Renvoie `(pixels garantis, pixels à recalculer en GMP, temps td,
/// pixels garantis par le td)`.
pub(crate) fn direct_beyond_dd_pixels(
    params: &FractalParams,
    phase: &[crate::fractal::bytecode::Phase],
    cx: &Float,
    cy: &Float,
    dc_ctx: &DcGmpContext,
    flagged: &[usize],
    cancel: &AtomicBool,
) -> (Vec<(usize, u32, Complex64)>, Vec<usize>, std::time::Duration, usize) {
    use crate::fractal::bytecode::direct_dd;
    let t = Instant::now();
    let td = direct_dd::direct_td_enabled() && direct_stage_fits(params, 159.0);
    let (mut fixed, rest) = if !flagged.is_empty() && td {
        sampled_stage(flagged, TD_MIN_KEPT, |px| direct_td_pixels(params, phase, cx, cy, dc_ctx, &px))
    } else {
        (Vec::new(), flagged.to_vec())
    };
    let t_td = t.elapsed();
    let n_td = fixed.len();
    let rest = if !rest.is_empty() && direct_dd::direct_qd_enabled() {
        // 224 bits en virgule fixe : plus de bits que le quad-double, pour
        // moitié moins cher. Le qd reste le repli des formules et des rayons
        // d'évasion hors du domaine de la virgule fixe.
        let (fq, rq) = if !direct_stage_fits(params, 212.0) {
            (Vec::new(), rest)
        } else if direct_fixed_applies(params, phase) {
            sampled_stage(&rest, FIXED_MIN_KEPT, |px| fixed_stage::<9>(params, phase, px, cancel))
        } else {
            let (fixed, rest, _) = direct_qd_pixels(params, phase, cx, cy, dc_ctx, &rest);
            (fixed, rest)
        };
        fixed.extend(fq);
        rq
    } else {
        rest
    };
    let (more, rest) = if direct_fixed_applies(params, phase) {
        long_stages::long_stages(params, crate::fractal::bytecode::direct_fixed::Map::Phases(phase), rest, cancel)
    } else {
        (Vec::new(), rest)
    };
    fixed.extend(more);
    (fixed, rest, t_td, n_td)
}

/// Profondeur, en bits, au-delà de laquelle une vue ne passe plus par les
/// étages directs (routage du sage compris). Ce n'est PAS la précision du
/// dernier étage : une orbite chaotique y monte autant qu'il faut
/// (`long_stages`).
pub(crate) const DEEPEST_DIRECT_BITS: f64 = 980.0;

/// Pour les corrections sans jeton d'annulation.
static NEVER_CANCELLED: AtomicBool = AtomicBool::new(false);

/// Les étages en virgule fixe servent-ils ce rendu ? `FRACTALL_DIRECT_FIXED=0`
/// les coupe (lu une fois).
pub(crate) fn direct_fixed_applies(params: &FractalParams, phase: &[crate::fractal::bytecode::Phase]) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_DIRECT_FIXED").as_deref(), Ok("0") | Ok("off")))
        && crate::fractal::bytecode::direct_fixed::supported(phase, params.bailout)
}

fn fixed_stage<const N: usize>(
    params: &FractalParams,
    phase: &[crate::fractal::bytecode::Phase],
    flagged: Vec<usize>,
    cancel: &AtomicBool,
) -> StageOut {
    use crate::fractal::bytecode::direct_fixed as fx;
    let t = Instant::now();
    let prec = fx::frac_bits(N) + 64;
    let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
        Some(Ok(v)) => Float::with_val(prec, v),
        _ => Float::with_val(prec, f),
    };
    let cx = parse(&params.center_x_hp, params.center_x);
    let cy = parse(&params.center_y_hp, params.center_y);
    let dc_ctx = DcGmpContext::new(params, prec);
    let digits = |v: &(Float, Float)| Some((fx::digits::<N>(&v.0)?, fx::digits::<N>(&v.1)?));
    let seed = (Float::with_val(64, params.seed.re), Float::with_val(64, params.seed.im));
    let Some(seed) = digits(&seed) else { return (Vec::new(), flagged, 0) };
    // Point hors du domaine (pôle d'une transformation de plan) : compté
    // comme refusé, sans priver les autres de l'étage.
    let all = direct_points(params, &cx, &cy, &dc_ctx, &flagged, fx::digits::<N>);
    let (mut out, mut points) = (Vec::new(), Vec::with_capacity(all.len()));
    let mut inside = Vec::with_capacity(all.len());
    for (idx, p) in flagged.into_iter().zip(all) {
        match p {
            (Some(x), Some(y)) => {
                inside.push(idx);
                points.push((x, y));
            }
            _ => out.push(idx),
        }
    }
    let flagged = inside;
    let is_julia = crate::fractal::bytecode::Formula::is_julia_for(params.fractal_type);
    let t_pts = t.elapsed();
    let tried = fx::iterate(phase, &points, seed, is_julia, params.iteration_max, params.bailout, cancel);
    let n = flagged.len();
    let its: u64 = tried.iter().map(|r| r.iteration as u64).sum();
    let (fixed, mut rest, refused) = split_direct_results(&flagged, tried);
    rest.extend(out);
    if perf_enabled() {
        eprintln!(
            "[DIRECT-FIXED] iters={its} bits={} px={n} kept={} points={:.3}s time={:.3}s",
            fx::frac_bits(N),
            fixed.len(),
            t_pts.as_secs_f64(),
            t.elapsed().as_secs_f64()
        );
    }
    (fixed, rest, refused)
}

/// Part des itérations qu'un étage doit GARANTIR pour valoir son passage :
/// son coût par itération rapporté à celui de l'étage suivant, qui referait
/// tout sans lui (mesuré tous fils : dd 22 ns, td 50, 224 b 60, 476 b ~110).
const DD_MIN_KEPT: f64 = 0.4;
const TD_MIN_KEPT: f64 = 0.75;
const FIXED_MIN_KEPT: f64 = 0.5;

/// Passe un étage direct, sauf si un échantillon régulier (1 pixel sur 64)
/// montre qu'il en garantirait trop peu : le reste va alors droit au suivant,
/// plus précis. Ne change que le coût : ce qu'un étage garantit, les suivants
/// le garantissent aussi.
fn sampled_stage(
    flagged: &[usize],
    min_kept: f64,
    run: impl Fn(Vec<usize>) -> StageOut,
) -> (Vec<(usize, u32, Complex64)>, Vec<usize>) {
    const STRIDE: usize = 64;
    if flagged.len() < 128 * STRIDE {
        let (fixed, rest, _) = run(flagged.to_vec());
        return (fixed, rest);
    }
    let pick = |sample: bool| {
        let keep = move |&(k, _): &(usize, &usize)| (k % STRIDE == 0) == sample;
        flagged.iter().enumerate().filter(keep).map(|(_, &i)| i).collect::<Vec<_>>()
    };
    let (mut fixed, mut rest, refused) = run(pick(true));
    let kept: u64 = fixed.iter().map(|f| f.1 as u64).sum();
    let others = pick(false);
    if (kept as f64) < min_kept * (kept + refused) as f64 {
        rest.extend(others);
    } else {
        let (f, r, _) = run(others);
        fixed.extend(f);
        rest.extend(r);
    }
    (fixed, rest)
}

/// Étages DIRECTS d'une correction : double-double, triple-double puis
/// quad-double (`FRACTALL_DIRECT_TD=0` / `FRACTALL_DIRECT_QD=0` coupent les
/// deux derniers). Renvoie `(pixels garantis, pixels à recalculer en GMP)`.
/// `current` : comptes et `z` f64 de l'image, d'où partent les preuves de
/// `bounded`.
pub(crate) fn direct_stages(
    params: &FractalParams,
    phase: &[crate::fractal::bytecode::Phase],
    cx: &Float,
    cy: &Float,
    dc_ctx: &DcGmpContext,
    flagged: &[usize],
    current: Option<(&[u32], &[Complex64])>,
    // Comptes f64 de l'image, s'ils sont connus : estiment le travail.
    counts: Option<&[u32]>,
    cancel: &AtomicBool,
) -> (Vec<(usize, u32, Complex64)>, Vec<usize>) {
    use crate::fractal::bytecode::{direct_dd, trapping::Rule};
    let (bounded, flagged) = match current {
        Some(current) => bounded::split_bounded(params, Rule::Phases(phase), (cx, cy), dc_ctx, flagged, current, cancel),
        None => (Vec::new(), flagged.to_vec()),
    };
    let flagged = &flagged[..];
    if direct_dd::direct_qd_enabled() && direct_fixed_applies(params, phase) {
        let map = crate::fractal::bytecode::direct_fixed::Map::Phases(phase);
        if let Some((mut fixed, rest)) = long_stages::first_on_gpu(params, map, flagged, counts, cancel) {
            let (more, rest) = long_stages::long_stages(params, map, rest, cancel);
            fixed.extend(more);
            fixed.extend(bounded);
            return (fixed, rest);
        }
    }
    let t = Instant::now();
    let (mut fixed, rest) = if direct_stage_fits(params, 106.0) {
        sampled_stage(flagged, DD_MIN_KEPT, |px| direct_dd_pixels(params, phase, cx, cy, dc_ctx, &px))
    } else {
        (Vec::new(), flagged.to_vec())
    };
    let t_dd = t.elapsed();
    let n_dd = fixed.len();
    let t = Instant::now();
    let (more, rest, t_td, n_td) = direct_beyond_dd_pixels(params, phase, cx, cy, dc_ctx, &rest, cancel);
    fixed.extend(more);
    if perf_enabled() {
        let n_qd = fixed.len() - n_dd - n_td;
        eprintln!(
            "[DIRECT] px={} dd_kept={} dd={:.3}s td_kept={} td_kept_iters={} td={:.3}s qd_kept={} qd_kept_iters={} qd={:.3}s rest={}",
            flagged.len(),
            n_dd,
            t_dd.as_secs_f64(),
            n_td,
            fixed[n_dd..n_dd + n_td].iter().map(|f| f.1 as u64).sum::<u64>(),
            t_td.as_secs_f64(),
            n_qd,
            fixed[n_dd + n_td..].iter().map(|f| f.1 as u64).sum::<u64>(),
            (t.elapsed() - t_td).as_secs_f64(),
            rest.len()
        );
    }
    fixed.extend(bounded);
    (fixed, rest)
}

/// Résultats f64 d'un pixel sur [`Coarse::STEP`]², à la place de tous : la
/// plupart sont faux, les étages directs les referaient.
struct Coarse {
    wide: usize,
    pixels: Vec<(u32, Complex64)>,
}

impl Coarse {
    const STEP: usize = 16;
    /// Part de pixels non fiables à partir de laquelle l'étage f64 est sauté. Il
    /// coûte autant par pixel que les étages directs : la moitié suffit.
    const USELESS: f64 = 0.6;

    /// `None` : l'étage f64 sert, ou rien ne le remplacerait. `pixel` : compte,
    /// `z` et borne d'erreur.
    fn instead_of_f64(
        params: &FractalParams,
        pixel: impl Fn(usize, usize) -> (u32, Complex64, f32) + Sync,
    ) -> Option<Self> {
        use crate::fractal::bytecode::reliability::{reliability_mode, reliability_runaway, ReliabilityMode};
        let (width, height) = (params.width as usize, params.height as usize);
        let family = params.is_hybrid_formula()
            || matches!(params.fractal_type, FractalType::Julia | FractalType::BurningShip | FractalType::Tricorn);
        if !family
            || width * height < 128 * Self::STEP * Self::STEP
            || !uses_bytecode_path(params)
            || reliability_mode() != ReliabilityMode::Escalate
            || params.channels.enable_interior_detection
            || params.channels.enable_distance_estimation
            || direct_dd_phases(params, false).is_none()
        {
            return None;
        }
        let (wide, high) = (width.div_ceil(Self::STEP), height.div_ceil(Self::STEP));
        let mid = |k: usize, n: usize| (k * Self::STEP + Self::STEP / 2).min(n - 1);
        let all: Vec<_> =
            (0..wide * high).into_par_iter().map(|k| pixel(mid(k % wide, width), mid(k / wide, height))).collect();
        let runaway = reliability_runaway() as f32;
        let wrong = all.iter().filter(|r| !(r.2 < runaway)).count();
        (wrong as f64 >= Self::USELESS * all.len() as f64)
            .then(|| Coarse { wide, pixels: all.into_iter().map(|r| (r.0, r.1)).collect() })
    }

    /// Valeur provisoire du pixel : celle de son carreau.
    fn at(&self, i: usize, j: usize) -> (u32, Complex64) {
        self.pixels[j / Self::STEP * self.wide + i / Self::STEP]
    }
}

/// Mandelbrot : refait par les étages directs les pixels dont le dernier `|z|`
/// (ou l'avant-dernier) tombe sur le cercle d'évasion à [`delta::CIRCLE_BAND`]
/// près. Une vue profonde peut être traversée par ce cercle : l'arrondi — f64,
/// puis dd au-delà de ~1e30 — y décide du compte. En fin de rendu plutôt que
/// dans le traqueur : la correction dd de la famille aurait la même faiblesse,
/// et rendrait la frame entière en dd pour rien. Coûte un parcours des `zs`.
fn settle_circle_pixels(
    params: &FractalParams,
    cancel: &AtomicBool,
    iterations: &mut [u32],
    zs: &mut [Complex64],
) -> Option<()> {
    if !crate::fractal::wisdom::dd_tier_applicable(params) {
        return Some(());
    }
    let c = Complex64::new(params.center_x, params.center_y);
    let at: Vec<usize> = zs
        .par_iter()
        .enumerate()
        .filter(|(_, z)| delta::on_escape_circle(delta::CIRCLE_BAND, **z, c, params.bailout))
        .map(|(i, _)| i)
        .collect();
    if at.is_empty() {
        return Some(());
    }
    let prec = compute_perturbation_precision_bits(params);
    let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
        Some(Ok(v)) => Float::with_val(prec, v),
        _ => Float::with_val(prec, f),
    };
    let cx = parse(&params.center_x_hp, params.center_x);
    let cy = parse(&params.center_y_hp, params.center_y);
    let dc_ctx = DcGmpContext::new(params, prec);
    let longest = at.iter().map(|&i| iterations[i]).max().unwrap_or(0);
    let (by_centre, at) = circle::settle(params, (&cx, &cy), &dc_ctx, at, longest, cancel);
    let (fixed, rest) = if at.is_empty() {
        (Vec::new(), at)
    } else if let Some(phase) = direct_dd_phases(params, true) {
        direct_stages(params, &phase, &cx, &cy, &dc_ctx, &at, None, None, cancel)
    } else {
        // Hors de portée des étages courts : une largeur qui couvre la vue.
        match crate::fractal::bytecode::formula_for_params(params).filter(|f| direct_fixed_applies(params, &f.phases)) {
            Some(f) => {
                let map = crate::fractal::bytecode::direct_fixed::Map::Phases(&f.phases);
                long_stages::long_stages(params, map, at, cancel)
            }
            None => (Vec::new(), at),
        }
    };
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let mut left = 0;
    let last = if rest.is_empty() {
        Vec::new()
    } else {
        let budget = crate::render::gmp_converge::budget();
        let c = crate::render::gmp_converge::converge(params, cancel, &rest, iterations, budget, false)?;
        left = c.left;
        c.values
    };
    if left > 0 {
        eprintln!("[RELIABILITY] {left} pixels on the escape circle left one iteration uncertain — over the work budget");
    }
    for (idx, it, z) in by_centre.into_iter().chain(fixed).chain(last) {
        iterations[idx] = it;
        zs[idx] = z;
    }
    Some(())
}

/// Paramètres dont le centre est celui de la référence de `cache`, pour la
/// recalculer (la vue peut être ailleurs : noyau, orbite réutilisée).
fn at_reference(params: &FractalParams, cache: &ReferenceOrbitCache) -> FractalParams {
    let mut p = params.clone();
    let value = |s: &str| Float::parse(s).map_or(0.0, |v| Float::with_val(64, v).to_f64());
    (p.center_x, p.center_y) = (value(&cache.center_x_gmp), value(&cache.center_y_gmp));
    (p.center_x_hp, p.center_y_hp) = (Some(cache.center_x_gmp.clone()), Some(cache.center_y_gmp.clone()));
    p
}

/// Distance du centre de vue à la référence, en pixels.
fn reference_distance_px(params: &FractalParams, cache: &ReferenceOrbitCache) -> f64 {
    let plan = ResolvedSamplingPlan::with_reference(params, cache.precision_bits.max(256), cache);
    let Some((x, y)) = plan.ref_offset else { return 0.0 };
    let (sx, sy) = effective_spans_fexp(params);
    let px = sx.abs().div(FloatExp::from_f64(params.width.max(1) as f64));
    let py = sy.abs().div(FloatExp::from_f64(params.height.max(1) as f64));
    FloatExp::from_gmp(&x.hypot(&y)).div(px.max(py)).to_f64()
}

/// Taille de pixel au-dessus de laquelle une vue est « peu profonde » pour la
/// correction dd : le domaine que le mode Auto rend par le path f64 standard
/// (pixel > ~1e-12), avec une décade de marge.
pub(crate) const SHALLOW_DD_PIXEL: f64 = 1e-13;

/// Correction d'une vue peu profonde par les étages directs : l'étage
/// perturbation f64 tracée est-il sauté (pixels envoyés droit au dd direct) ?
/// Oui quand la référence s'est ÉVADÉE avant le quart du plafond : passé son
/// bout, chaque pixel rebase sans cesse sur une orbite qui n'offre aucun saut
/// BLA — la perturbation f64 n'est plus qu'une itération directe avec frais
/// généraux, et elle déclarait fiables des pixels faux sur un bord
/// PARABOLIQUE (évasion décalée d'un pas, borne loin de l'emballement).
/// Éléphants 1e7, 60 000 it., 256×160 (référence évadée à 1 767) : étage f64
/// 1,1 s (17 747 px, 8 978 réglés) + dd 0,8 s → dd seul 1,25 s, et pixels ≠
/// GMP pur 256 b 6 → 2. Référence intérieure (seahorse 1e7 / 1e10, longueur
/// = plafond) : la BLA rend l'étage f64 3-20× moins cher que le dd direct, il
/// est gardé. Décision déterministe. `FRACTALL_SHALLOW_SKIP_F64=0` la coupe.
pub(crate) fn short_reference_skips_f64(ref_len: usize, iteration_max: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        !matches!(
            std::env::var("FRACTALL_SHALLOW_SKIP_F64").ok().as_deref().map(str::trim),
            Some("0") | Some("off") | Some("false")
        )
    });
    on && (ref_len as u64) * 4 < iteration_max as u64
}

/// `FRACTALL_SHALLOW_DIRECT=0` : correction des pixels d'une vue peu profonde
/// par la perturbation dd/qd (comportement d'avant) au lieu des étages
/// directs dd/qd (cf. `recompute_pixels_cpu`). Lu une fois.
fn shallow_direct_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FRACTALL_SHALLOW_DIRECT").ok().as_deref().map(str::trim),
            Some("0") | Some("off") | Some("false")
        )
    })
}

fn correct_pixels_dd(
    params: &FractalParams,
    base: &ReferenceOrbitCache,
    cancel: &AtomicBool,
    indices: &[usize],
    aa_uniform: [f64; 2],
    aa_jitter: Option<(u64, f64)>,
    rot: Option<(f64, f64, f64, f64)>,
    track: bool,
    ref_offset: Option<&(Float, Float)>,
) -> Option<Vec<(usize, u32, Complex64, DdFix)>> {
    use crate::fractal::perturbation::dd::{ComplexDDExp, DoubleDoubleExp as DdE};
    let mut dd_params = params.clone();
    dd_params.engine.use_dd_tier = true;
    dd_params.engine.precision_bits = compute_perturbation_precision_bits(params);
    let t0 = Instant::now();
    // Orbite dd : reconstruite depuis la partie basse capturée avec
    // l'orbite primaire (`z_ref_lo`, même centre, même précision) — sinon
    // RE-CALCULÉE (dragon : 2,5 s). Le repli couvre les orbites sans
    // capture (compression, cache GUI bâti avant l'activation).
    // Frame dd (`use_dd_tier`) : l'orbite du cache EST déjà l'orbite dd.
    let rebuilt;
    let from_lo;
    let orbit: &orbit::ReferenceOrbit = if base.orbit.has_dd() {
        &base.orbit
    } else if let Some(o) = base.orbit.with_dd_from_lo() {
        from_lo = o;
        &from_lo
    } else {
        rebuilt = compute_reference_orbit_cached(&at_reference(&dd_params, base), Some(cancel), None, None, false)?;
        &rebuilt.orbit
    };
    if !orbit.has_dd() {
        return None;
    }
    let t_orbit = t0.elapsed();
    let t1 = Instant::now();
    // Table BLA dd SEULE, bâtie ici : passer par l'entrée du cache BLA
    // (`prewarm_bla_entry` avec `use_dd_tier`) reconstruisait AUSSI les tables
    // f64 de l'orbite entière, que la boucle dd ne lit jamais (dragon : ~½ du
    // temps « bla » de la correction). Mêmes entrées (`z_ref_dd`, `c_norm`,
    // ε = 2⁻⁸⁰) que la table du tier dd plein cadre ⇒ même table.
    use crate::fractal::bytecode::bla_dd::{BlaTableDd, DD_BLA_EPSILON, DD_FINE_EPSILON};
    let c_max = delta::bla_c_norm_fexp(&dd_params);
    let deep = delta::quad_enabled();
    let limits = crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(&dd_params);
    let track_dd = track && crate::fractal::bytecode::reliability::reliability_tracks_dd();
    let runaway = crate::fractal::bytecode::reliability::reliability_runaway() as f32;
    let width = params.width.max(1) as usize;
    let (x_range, y_range) = effective_spans_dd(params);
    let width_dd = DdE::from_f64(params.width.max(1) as f64);
    let height_dd = DdE::from_f64(params.height.max(1) as f64);
    let half = DdE::from_f64(0.5);
    let (jit_re, jit_im) = (x_range.div(width_dd), y_range.div(height_dd));
    // G10.2 : `dc = grille + (centre_vue − cref)`. Non nul quand l'orbite du
    // cache est RÉUTILISÉE hors centre (pan GUI à profondeur fixe) — sans lui
    // le pixel « corrigé » était recalculé au point `cref + grille`, décalé de
    // toute la distance du pan (sel-et-poivre silencieux parmi les pixels
    // corrigés ; invisible en CLI/QA, qui n'ont pas de cache d'orbite).
    let offset_dd = ref_offset.map(|(re, im)| (DdE::from_gmp(re), DdE::from_gmp(im)));
    let dcs: Vec<ComplexDDExp> = indices
        .par_iter()
        .map(|&idx| {
            let (i, j) = (idx % width, idx / width);
            let mut re = x_range.mul(
                DdE::from_f64(i as f64 + 0.5 + aa_uniform[0])
                    .div(width_dd)
                    .sub(half),
            );
            let mut im = y_range.mul(
                DdE::from_f64(j as f64 + 0.5 + aa_uniform[1])
                    .div(height_dd)
                    .sub(half),
            );
            if let Some((k, scale)) = aa_jitter {
                let (jx, jy) = crate::fractal::jitter::pixel_offset(width, i, j, k, scale);
                re = re.add(jit_re.mul(DdE::from_f64(jx)));
                im = im.add(jit_im.mul(DdE::from_f64(jy)));
            }
            // Rotation/transform K (coefficients f64, comme le plein
            // cadre) appliquée au dc dd : sans elle, une scène tournée
            // (olbaid3) partait au GMP par pixel — 11 s pour 1 pixel.
            let (re, im) = match rot {
                Some((a, b, c, d)) => (
                    re.mul_f64(a).add(im.mul_f64(b)),
                    re.mul_f64(c).add(im.mul_f64(d)),
                ),
                None => (re, im),
            };
            // `centre_vue − cref` n'est pas dans le repère de la grille : ajouté
            // APRÈS K, comme `DcGmpContext::compute_dc_ref`.
            let (re, im) = match offset_dd {
                Some((off_re, off_im)) => (re.add(off_re), im.add(off_im)),
                None => (re, im),
            };
            ComplexDDExp { re, im }
        })
        .collect();
    use crate::fractal::bytecode::pixel_loop_dd as pdd;
    // Détecteur de fiabilité au niveau dd : un pixel dont la borne dd
    // s'emballe ENCORE (sensibilité > 106 b) est rendu « encore glitché » →
    // l'appelant le recalcule en qd / GMP.
    let (t_bla, t2);
    let null = |dc: &ComplexDDExp| dc.re.mantissa.hi == 0.0 && dc.im.mantissa.hi == 0.0;
    let mut central = None;
    let results: Vec<(u32, Complex64, f32, bool)> = if pdd::lanes::supported(orbit, &dcs, &limits, deep) {
        let build = |eps| pdd::lanes::DdTable::for_view(&orbit.z_ref_dd, c_max, eps, delta::quad_enabled());
        let z_ref = pdd::lanes::plain_orbit(&orbit.z_ref_dd);
        let z = pdd::lanes::DdOrbit { plain: &z_ref, exact: &orbit.z_ref_dd };
        let table = build(DD_BLA_EPSILON);
        (t_bla, t2) = (t1.elapsed(), Instant::now());
        let got: Vec<_> =
            pdd::lanes::iterate(z, Some(&table), || Arc::new(build(DD_FINE_EPSILON)), &dcs, &limits, true, track_dd)
                .into_iter()
                .map(|(it, z, b)| (it, z, b, false))
                .collect();
        // Pixel central au-delà de la référence : il en suit l'erreur.
        if track_dd && central::enabled() {
            central = (0..dcs.len())
                .find(|&k| null(&dcs[k]))
                .filter(|&k| !(delta::dd_central_bound(params, &base.orbit, &dcs[k], got[k].0, got[k].1) < runaway))
                .map(|_| central::settle(&base.orbit, compute_perturbation_precision_bits(params), z, &table, &limits));
        }
        got
    } else {
        let dd_table = BlaTableDd::build_mandelbrot(&orbit.z_ref_dd, delta::bla_c_norm(&dd_params), DD_BLA_EPSILON);
        (t_bla, t2) = (t1.elapsed(), Instant::now());
        // Boucle dd appelée DIRECTEMENT (c'est la branche que prend
        // `iterate_pixel_with_dd` pour un Mandelbrot `use_dd_tier` à orbite
        // dd : mêmes arguments, `glitched` = `ref_exhausted`, toujours faux
        // en dd).
        dcs.par_iter()
            .map(|&dc_dd| {
                let (r, bound) = pdd::iterate_pixel_unified_ddexp_mandelbrot_tracked(
                    orbit,
                    Some(&dd_table),
                    dc_dd,
                    ComplexDDExp::ZERO,
                    limits,
                    track_dd,
                );
                (r.iteration, r.z_final, bound, r.ref_exhausted)
            })
            .collect()
    };
    Some(
        indices
            .iter()
            .zip(results.iter().zip(&dcs))
            .map(|(&idx, (&(iteration, z_final, bound, ref_exhausted), dc))| {
                match central {
                    Some(central::Central::Done(n, z)) if null(dc) => return (idx, n, z, DdFix::Ok),
                    Some(central::Central::BeyondReference) if null(dc) => {
                        return (idx, iteration, z_final, DdFix::BeyondReference)
                    }
                    _ => {}
                }
                let bound = if track_dd {
                    bound.max(delta::dd_central_bound(params, &base.orbit, dc, iteration, z_final))
                } else {
                    bound
                };
                let status = if ref_exhausted {
                    DdFix::RefExhausted
                } else if !(bound < runaway) {
                    DdFix::Unreliable
                } else {
                    DdFix::Ok
                };
                (idx, iteration, z_final, status)
            })
            .collect::<Vec<_>>(),
    )
    .inspect(|res| {
        if perf_enabled() {
            eprintln!(
                "[RELIABILITY-DD] px={} dd_runaway={} track={} orbit={:.3}s bla={:.3}s pixels={:.3}s",
                indices.len(),
                res.iter().filter(|r| matches!(r.3, DdFix::Unreliable | DdFix::BeyondReference)).count(),
                track_dd,
                t_orbit.as_secs_f64(),
                t_bla.as_secs_f64(),
                t2.elapsed().as_secs_f64()
            );
        }
    })
}

/// Statut d'un pixel corrigé au tier dd.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DdFix {
    /// Valeur dd fiable.
    Ok,
    /// Référence épuisée (glitch) : GMP par pixel, hors plafond.
    RefExhausted,
    /// Borne dd emballée : au-delà de la précision dd (GMP si le budget le
    /// permet, cf. `reliability::gmp_escalation_allowed`). Valeur NON
    /// exploitable (pixel arrêté à l'emballement).
    Unreliable,
    /// Pixel central que l'erreur de la référence suffit à perdre : l'étage
    /// quad-double, qui relit la même, n'y peut rien.
    BeyondReference,
}

/// Recalcule des pixels isolés sur le CPU (perturbation f64, même boucle que
/// le rendu plein cadre), pour l'hôte GPU : les pixels que le kernel f32
/// (G9.6) déclare non fiables. Un pixel que le CPU f64 juge LUI AUSSI non
/// fiable (borne emballée) est escaladé au tier dd (Mandelbrot bytecode),
/// puis au GMP pur par point s'il reste glitché. Hypothèses
/// de l'appelant (vérifiées par l'hôte GPU) : pas de transformation K, pas
/// d'hybride, référence `cache` construite pour `params`.
///
/// Renvoie `(index, iterations, z_final)` par pixel demandé.
pub fn recompute_pixels_cpu(
    params: &FractalParams,
    cache: &ReferenceOrbitCache,
    indices: &[usize],
) -> Vec<(usize, u32, Complex64)> {
    recompute_pixels_with(params, cache, indices, None)
}

/// [`recompute_pixels_cpu`] ; `counts` : comptes f64 de l'image, s'ils existent.
pub(crate) fn recompute_pixels_with(
    params: &FractalParams,
    cache: &ReferenceOrbitCache,
    indices: &[usize],
    counts: Option<&[u32]>,
) -> Vec<(usize, u32, Complex64)> {
    // Mêmes plafonds que le rendu plein cadre (sinon les pixels corrigés
    // sortent à `max_perturb_iterations` = 1024, cf. `with_uncapped_perturb_limits`).
    let params = &with_uncapped_perturb_limits(params);
    let width = params.width.max(1) as usize;
    let (w, h) = (params.width.max(1) as f64, params.height.max(1) as f64);
    let offset = Complex64::new(
        params.center_x - cache.orbit.cref.re,
        params.center_y - cache.orbit.cref.im,
    );
    let aa_jit = params.sampling.aa_jitter;
    let runaway = crate::fractal::bytecode::reliability::reliability_runaway() as f32;
    let is_julia = params.fractal_type == FractalType::Julia;
    let t_f64 = Instant::now();
    // Vue PEU PROFONDE (pixel ≥ `SHALLOW_DD_PIXEL`) : les étages DIRECTS
    // (double-double puis quad-double, `bytecode::direct_dd`) remplacent la
    // perturbation dd/qd. À ces profondeurs `c` tient dans 106 bits, la
    // référence (au centre, souvent évadée tôt) n'offre aucun saut BLA et le
    // pixel rebase sans cesse : la perturbation dd y coûtait ~7× l'itération
    // directe (éléphants 1e7, 60 000 it., 256×160 : 18,3 s contre 2,6 s pour
    // 8 769 pixels) pour une garantie du même ordre.
    let shallow_direct = shallow_direct_enabled()
        && effective_pixel_size(params) >= SHALLOW_DD_PIXEL
        && direct_dd_phase(params, true).is_some();
    // Et si la référence s'est évadée bien avant le plafond, même l'étage
    // perturbation f64 est sauté (cf. `short_reference_skips_f64`).
    let skip_f64 = shallow_direct && short_reference_skips_f64(cache.orbit.z_ref_f64.len(), params.iteration_max);
    if !skip_f64 {
        delta::prewarm_bla_entry(params, &cache.orbit);
    }
    let results: Vec<(usize, u32, Complex64, bool)> = indices
        .par_iter()
        .filter(|_| !skip_f64)
        .map(|&idx| {
            let (i, j) = (idx % width, idx / width);
            let (jx, jy) = match aa_jit {
                Some((k, scale)) => crate::fractal::jitter::pixel_offset(width, i, j, k, scale),
                None => (0.0, 0.0),
            };
            let dc = Complex64::new(
                ((i as f64 + 0.5 + jx) / w - 0.5) * params.span_x + offset.re,
                ((j as f64 + 0.5 + jy) / h - 0.5) * params.span_y + offset.im,
            );
            let dc = ComplexExp::from_complex64(dc);
            let (delta0, dc_term) = if is_julia {
                (dc, ComplexExp::zero())
            } else {
                (ComplexExp::zero(), dc)
            };
            let r = iterate_pixel_with_dd(
                delta::PerturbPixelRequest::new(
                    params,
                    &cache.orbit,
                    &cache.conformal_bla,
                    delta0,
                    dc_term,
                )
                .with_series(cache.series_table.as_ref()),
            );
            let escalate = r.glitched || !(r.error_bound < runaway);
            (idx, r.iteration, r.z_final, escalate)
        })
        .collect();

    let escalate: Vec<usize> = if skip_f64 {
        indices.to_vec()
    } else {
        results.iter().filter_map(|&(idx, _, _, e)| e.then_some(idx)).collect()
    };
    let mut out: Vec<(usize, u32, Complex64)> = results
        .iter()
        .filter(|r| !r.3)
        .map(|&(idx, it, z, _)| (idx, it, z))
        .collect();
    let perf = perf_enabled();
    if perf {
        eprintln!(
            "[RECOMPUTE] f64 px={} kept={} escalated={} time={:.3}s ref_len={}",
            indices.len(),
            out.len(),
            escalate.len(),
            t_f64.elapsed().as_secs_f64(),
            cache.orbit.z_ref_f64.len()
        );
    }
    // Escalade préférée : tier dd sur les seuls pixels que le f64 juge aussi
    // non fiables (même arithmétique que l'escalade du plein cadre, ~25× moins
    // chère que le GMP par point) ; ce qui reste glitché en dd passe au GMP.
    // Mesuré Apple M4, hôte GPU f32, 1024² : coût d'escalade seahorse 1e6
    // 0,54 → 0,15 s, 1e8 1,92 → 0,74 s, spirale e20 3,49 → 1,08 s.
    let mut escalate = escalate;
    // Vue peu profonde : étages directs au lieu de la perturbation dd/qd
    // (cf. `shallow_direct` plus haut).
    if !shallow_direct && !escalate.is_empty()
        && params.engine.use_bytecode_engine
        && !params.engine.use_dd_tier
        && crate::fractal::wisdom::dd_tier_applicable(params)
        && cache.hybrid_refs.is_none()
    {
        let cancel = AtomicBool::new(false);
        if let Some(fixed) =
            correct_pixels_dd(params, cache, &cancel, &escalate, [0.0, 0.0], aa_jit, None, true, None)
        {
            let mut still = Vec::new();
            for (idx, it, z, status) in fixed {
                if status != DdFix::Ok {
                    still.push(idx);
                } else {
                    out.push((idx, it, z));
                }
            }
            escalate = still;
            // Tier qd entre le dd et le GMP (G14.1 h), même plafond que le
            // plein cadre.
            use crate::fractal::bytecode::pixel_loop_qd as q;
            if !escalate.is_empty()
                && q::qd_enabled()
            {
                let free = q::qd_escalation_allowed(escalate.len(), width * params.height.max(1) as usize, q::qd_max_fraction());
                let mut budget = if free { f64::INFINITY } else { crate::fractal::work::frame_budget() };
                if let Some(fixed) = correct_qd::correct_pixels_qd(params, cache, &cancel, &escalate, &mut budget, f64::INFINITY) {
                    escalate.clear();
                    for (idx, it, z, ok) in fixed {
                        if ok {
                            out.push((idx, it, z));
                        } else {
                            escalate.push(idx);
                        }
                    }
                }
            }
        }
    }
    if !escalate.is_empty() {
        let prec = compute_perturbation_precision_bits(params);
        let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
            Some(Ok(v)) => Float::with_val(prec, v),
            _ => Float::with_val(prec, f),
        };
        let cx = parse(&params.center_x_hp, params.center_x);
        let cy = parse(&params.center_y_hp, params.center_y);
        let dc_ctx = DcGmpContext::new(params, prec);
        // Étages DIRECTS (double-double puis quad-double) avant le GMP pur :
        // familles sans tier dd de perturbation (Julia, Tricorn) et, en vue
        // peu profonde, Mandelbrot. ~10× (dd) et ~2,5× (qd) moins chers par
        // itération que le GMP ; un pixel qu'ils ne garantissent pas garde le
        // chemin GMP (cf. `bytecode::direct_dd`).
        if let Some(phase) = direct_dd_phase(params, shallow_direct) {
            let (fixed, rest) = direct_stages(params, &phase, &cx, &cy, &dc_ctx, &escalate, None, counts, &NEVER_CANCELLED);
            out.extend(fixed);
            escalate = rest;
        }
        if !escalate.is_empty() {
            let mut estimate = vec![1u32; width * params.height.max(1) as usize];
            for r in &results {
                estimate[r.0] = r.1;
            }
            let budget = crate::render::gmp_converge::budget();
            if let Some(c) =
                crate::render::gmp_converge::converge(params, &NEVER_CANCELLED, &escalate, &estimate, budget, true)
            {
                out.extend(c.values);
            }
        }
    }
    out
}

#[cfg(test)]
pub mod debug_pure_f3;
#[cfg(test)]
mod diag_exp;
pub mod delta;
pub mod nonconformal;
pub mod nucleus;
pub mod orbit;
mod orbit_par;
#[cfg(target_arch = "x86_64")]
mod orbit_fixed;
#[cfg(target_arch = "x86_64")]
mod orbit_kernel;
#[cfg(target_arch = "x86_64")]
mod orbit_pipe;
#[cfg_attr(not(target_arch = "x86_64"), path = "orbit_steps_none.rs")]
mod orbit_steps;
mod orbit_descent;
mod central;
mod lone_pixel;
mod interior_blocks;
pub(crate) mod bounded;
pub mod pixel_math;
mod precision;
mod progress;
mod reuse;
pub mod sampling;
pub mod series;
pub mod types;
pub use orbit::{HybridBlaReferences, ReferenceOrbitCache};
pub use precision::should_use_full_gmp_perturbation;
pub(crate) use precision::{
    compute_perturbation_precision_bits, effective_pixel_size, effective_spans_dd,
    effective_spans_fexp, log2_zoom,
};
pub(crate) use progress::{
    perf_enabled, print_fractall_summary, spawn_progress_reporter, ProgressState,
};
use reuse::build_reuse;
pub use sampling::{DcGmpContext, ResolvedSamplingPlan};

/// Iterate a pixel using Hybrid BLA with multiple references (one per phase).
///
/// For a hybrid loop with multiple phases, you need multiple references, one starting at
/// each phase in the loop. Rebasing switches to the reference for the current phase.
/// You need one BLA table per reference.
///
/// This function manages phase switching during rebasing: when rebasing occurs (reaching
/// end of effective orbit), it switches to the reference for the next phase in the cycle.
fn iterate_pixel_hybrid_bla(
    params: &FractalParams,
    hybrid_refs: &HybridBlaReferences,
    series_table: Option<&crate::fractal::perturbation::series::SeriesTable>,
    delta0: crate::fractal::perturbation::types::ComplexExp,
    dc: crate::fractal::perturbation::types::ComplexExp,
) -> DeltaResult {
    use crate::fractal::perturbation::types::ComplexExp;

    if hybrid_refs.cycle_period == 0 {
        // No cycle detected: use primary reference (single reference)
        return iterate_pixel_with_dd(
            delta::PerturbPixelRequest::new(
                params,
                &hybrid_refs.primary,
                &hybrid_refs.primary_bla,
                delta0,
                dc,
            )
            .with_series(series_table),
        );
    }

    // Hybrid BLA: iterate through phases, switching references on rebasing
    // For Hybrid BLA: rebasing switches to the reference for the current phase
    // The current phase is determined by the total iteration count: phase = (iteration - cycle_start) % cycle_period
    let mut delta = delta0;
    let mut total_iterations = 0u32;
    let mut current_phase = hybrid_refs.get_current_phase(total_iterations);

    // Iterate through phases until bailout or max iterations
    // Rebasing switches to the reference for the current phase (determined by iteration count)
    while total_iterations < params.iteration_max {
        // Get reference and BLA table for current phase
        let ref_orbit = hybrid_refs.get_reference(current_phase);
        let bla_table = hybrid_refs.get_bla_table(current_phase);
        let effective_len = ref_orbit.effective_len() as u32;

        // Create a modified params with reduced iteration_max for this phase
        let mut phase_params = params.clone();
        phase_params.iteration_max = (params.iteration_max - total_iterations).min(effective_len);

        // Iterate with current phase reference
        // Pass current_phase and hybrid_refs to iterate_pixel() so it can update phase on rebasing
        let result = iterate_pixel_with_dd(
            delta::PerturbPixelRequest::new(&phase_params, ref_orbit, bla_table, delta, dc)
                .with_series(series_table)
                .with_hybrid_state(&mut current_phase, hybrid_refs),
        );

        total_iterations += result.iteration;

        // Check if we escaped, glitched, or reached max iterations
        if result.z_final.norm_sqr() > params.bailout * params.bailout
            || result.glitched
            || total_iterations >= params.iteration_max
        {
            return DeltaResult {
                iteration: total_iterations.min(params.iteration_max),
                z_final: result.z_final,
                glitched: result.glitched,
                suspect: result.suspect,
                error_bound: result.error_bound,
                distance: result.distance,
                is_interior: result.is_interior,
                phase_changed: result.phase_changed,
                smooth_iteration: result.smooth_iteration,
            };
        }

        // Check if phase changed during rebasing
        if result.phase_changed {
            // Phase changed: update delta and continue with new phase
            // The current_phase has already been updated by iterate_pixel()
            delta = ComplexExp::from_complex64(result.z_final);
            continue;
        }

        // Check if rebasing occurred (completed effective orbit for this phase)
        // If result.iteration == effective_len, we reached the end and rebased
        // In Hybrid BLA, rebasing switches to the reference for the current phase
        // (which will be determined by the new total_iterations count)
        if result.iteration >= effective_len.saturating_sub(1) {
            // Rebasing occurred: update delta and continue with next iteration
            // The phase will be recalculated based on the new total_iterations count
            delta = ComplexExp::from_complex64(result.z_final);
            // Recalculate phase based on new total_iterations (in case iterate_pixel didn't update it)
            current_phase = hybrid_refs.get_current_phase(total_iterations);
            continue;
        } else {
            // Normal iteration: return result with accumulated iterations
            return DeltaResult {
                iteration: total_iterations,
                z_final: result.z_final,
                glitched: result.glitched,
                suspect: result.suspect,
                error_bound: result.error_bound,
                distance: result.distance,
                is_interior: result.is_interior,
                phase_changed: result.phase_changed,
                smooth_iteration: result.smooth_iteration,
            };
        }
    }

    // Fallback: use primary reference
    iterate_pixel_with_dd(
        delta::PerturbPixelRequest::new(
            params,
            &hybrid_refs.primary,
            &hybrid_refs.primary_bla,
            delta0,
            dc,
        )
        .with_series(series_table),
    )
}

pub fn render_perturbation_cancellable_with_reuse(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    reuse: Option<(&[u32], &[Complex64], u32, u32)>,
) -> Option<(Vec<u32>, Vec<Complex64>, Vec<f64>)> {
    let (result, _cache) = render_perturbation_with_cache(params, cancel, reuse, None, None, None)?;
    Some(result)
}

/// Rend une fractale en utilisant la méthode de perturbation.
///
/// Cette fonction calcule l'orbite de référence haute précision au centre de l'image,
/// puis itère chaque pixel en utilisant la formule de perturbation:
/// `z_{n+1} = 2·Z_m·z_n + z_n² + c`
///
/// # Pipeline de rendu
///
/// 1. Calcul de l'orbite de référence `Z_m` au centre (GMP, haute précision)
/// 2. Construction de la table BLA pour sauter des itérations
/// 3. Pour chaque pixel:
///    - Calcul de `dc` (offset par rapport au centre)
///    - Itération avec perturbation (`iterate_pixel`)
///    - Détection de glitches
/// 4. Correction des glitches détectés (recalcul en GMP ou références secondaires)
///
/// # Arguments
///
/// * `params` - Paramètres de la fractale (dimensions, centre, zoom, etc.)
/// * `cancel` - Flag d'annulation pour interrompre le calcul
/// * `reuse` - Données de réutilisation d'un rendu précédent (optionnel)
/// * `orbit_cache` - Cache de l'orbite de référence pour éviter le recalcul (optionnel)
///
/// # Retour
///
/// Retourne `Some((iterations, zs), cache)` si le calcul réussit, `None` si annulé.
/// - `iterations`: Nombre d'itérations avant divergence pour chaque pixel
/// - `zs`: Valeur finale de z pour chaque pixel (pour le coloriage)
/// - `cache`: Cache de l'orbite de référence pour réutilisation
pub fn render_perturbation_with_cache(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    reuse: Option<(&[u32], &[Complex64], u32, u32)>,
    orbit_cache: Option<&Arc<ReferenceOrbitCache>>,
    xaos: Option<&crate::fractal::xaos::XaosMap>,
    tiles: Option<&crate::render::tiles::TileOpts>,
) -> Option<(
    (Vec<u32>, Vec<Complex64>, Vec<f64>),
    Arc<ReferenceOrbitCache>,
)> {
    // Garde-fou (miroir du dispatcher, pour les appels directs) : mapping XaoS
    // ignoré si ses dimensions ne correspondent pas aux params (indexation
    // hors bornes sinon).
    let xaos = xaos.filter(|m| {
        m.src_col.len() == params.width as usize && m.src_row.len() == params.height as usize
    });
    // INVARIANT G10.4b (miroir du dispatcher) : écho XaoS ⊃ pas de reuse
    // basse-résolution — les pixels frais du map doivent être réellement
    // calculés (le reuse copie des centres décalés de (ratio−1)/2 px, ce qui
    // contaminerait les axes déclarés exacts, consommés par le refine union).
    let reuse = if xaos.is_some() { None } else { reuse };
    // Fix G3 (anneaux concentriques), cf. `with_uncapped_perturb_limits`.
    let params = &with_uncapped_perturb_limits(params);
    let perf = perf_enabled();
    let t_all_start = Instant::now();
    let t_orbit_start = Instant::now();
    // Reporter live façon Fraktaler-3 (Frame[NN%] Ref[NN%] BLA[NN%] Tile[NN%]).
    let progress = Arc::new(ProgressState::default());
    let reporter = spawn_progress_reporter(Arc::clone(&progress));
    if cancel.load(Ordering::Relaxed) {
        progress.finish();
        let _ = reporter.join();
        return None;
    }
    let supports = matches!(
        params.fractal_type,
        FractalType::Mandelbrot
            | FractalType::Julia
            | FractalType::BurningShip
            | FractalType::Tricorn
            | FractalType::Multibrot
    );
    if !supports {
        progress.finish();
        let _ = reporter.join();
        return None;
    }

    // Réutiliser les pixels de la passe précédente quand les résolutions s'alignent.
    // Les pixels réutilisés sont à des positions alignées avec le même dc (à un sous-pixel près).
    // La fonction build_reuse() désactive automatiquement le reuse pour les modes de colorisation
    // nécessitant des données supplémentaires (Distance, OrbitTraps, Wings).
    // Les artefacts historiques ("cercle au centre") étaient causés par des bugs corrigés depuis
    // (BLA off-by-one, centrage pixels, glitch tolerance scaling, GMP z_ref stale).
    let reuse_for_pixels = reuse;

    let mut orbit_params = params.clone();
    orbit_params.engine.precision_bits = compute_perturbation_precision_bits(params);

    // Check if we need full GMP perturbation (very deep zooms >10^15)
    let use_full_gmp = should_use_full_gmp_perturbation(params);

    let ahead = if orbit_cache.is_none() && !use_full_gmp { lone_pixel::Ahead::start(params) } else { None };
    // Use cached orbit/BLA or compute fresh
    // `effective_cap` : plafond que l'auto-ajustement de la série donne à un
    // rendu FRAIS de cette vue, décidé aussi quand l'orbite vient du cache
    // (cf. `orbit::auto_adjusted_cap`).
    let (cache, effective_cap) = orbit::compute_reference_orbit_cached_with_cap(
        &orbit_params,
        Some(cancel.as_ref()),
        orbit_cache,
        Some(&progress.r#ref),
        true, // G10.2 : chemin CPU FloatExp → réutilisation off-center autorisée (offset dc propagé plus bas)
    )?;
    let t_orbit = t_orbit_start.elapsed();
    if let Some(ahead) = &ahead {
        ahead.reference_done(cache.orbit.z_ref_f64.len());
    }
    // Ref + BLA + series complétés en bloc dans compute_reference_orbit_cached.
    progress.r#ref.store(100, Ordering::Relaxed);
    progress.bla.store(100, Ordering::Relaxed);

    // Use the cache's iteration_max if it was auto-adjusted upward by series skip ratio.
    // This ensures iterate_pixel uses the adjusted value to reveal detail that would
    // otherwise be hidden behind an insufficient iteration count.
    // Idem pour la matrice K du nucleus finder : F3 rend la vue dans le frame
    // du minibrot (`out.transform = K`, `engine.cc:208`). K vit dans le cache
    // (calculée avec l'orbite) et s'applique ici au mapping pixel→c —
    // `transform_matrix()` (rot) ET `transform_sigma1()` (rayon BLA).
    let nucleus_k = if params.engine.find_nucleus {
        cache.nucleus_transform
    } else {
        None
    };
    // ⚠️ Le relèvement est la décision d'auto-ajustement d'un rendu FRAIS de
    // cette vue, jamais le plafond du cache : un cache bâti pour un plafond
    // utilisateur plus haut (5000) réutilisé à 2000 imposait ses 5000, et un
    // cache bâti à 200 sans ajustement servi à 40 ne relevait pas à 160.
    let cache_lift = effective_cap;
    let params = if cache_lift > params.iteration_max || params.engine.find_nucleus {
        let mut adjusted = params.clone();
        adjusted.iteration_max = adjusted.iteration_max.max(cache_lift);
        if let Some((k, rot_deg)) = nucleus_k {
            adjusted.transform_k = Some(k);
            adjusted.rotation = rot_deg;
        }
        if params.engine.find_nucleus {
            adjusted.sampling.reference_distance_px = reference_distance_px(params, &cache);
            // Le noyau est trouvé et la vue tournée : la suite est une vue
            // ordinaire dont la référence n'est pas au centre. Les étages de
            // correction (dd, qd, directs) s'y appliquent tels quels.
            adjusted.engine.find_nucleus = false;
        }
        std::borrow::Cow::Owned(adjusted)
    } else {
        std::borrow::Cow::Borrowed(params)
    };
    let params = params.as_ref();

    let width = params.width as usize;
    let height = params.height as usize;
    let pixel_count = width.saturating_mul(height);
    // Heuristique "petite image": privilégier le coût/pixel (moins de post-traitements).
    let small_image = params.width.max(params.height) <= 512;
    let mut iterations = vec![0u32; width * height];
    let mut zs = vec![Complex64::new(0.0, 0.0); width * height];
    let mut distances = vec![f64::INFINITY; width * height];
    let glitch_mask: Vec<AtomicBool> = (0..width * height)
        .map(|_| AtomicBool::new(false))
        .collect();
    // Détecteur de fiabilité (G9.6) : borne d'erreur finale par pixel
    // (bits f32 ; cf. `bytecode::reliability`). Distinct du
    // glitch_mask : autre cause (plancher de précision, pas référence
    // épuisée), autre remède. Vide quand le suivi est coupé.
    let track_reliability = crate::fractal::bytecode::reliability::reliability_mode().tracks();
    let error_bounds: Vec<std::sync::atomic::AtomicU32> = if track_reliability {
        (0..width * height)
            .map(|_| std::sync::atomic::AtomicU32::new(0))
            .collect()
    } else {
        Vec::new()
    };

    if width == 0 || height == 0 {
        progress.tile.store(100, Ordering::Relaxed);
        progress.finish();
        let _ = reporter.join();
        return Some(((iterations, zs, distances), cache));
    }

    // For very deep zooms, use full GMP perturbation path
    if use_full_gmp {
        let prec_gmp = compute_perturbation_precision_bits(params);
        let t_gmp_pixels_start = Instant::now();
        let result = render_perturbation_gmp_path(
            params,
            cancel,
            reuse_for_pixels,
            xaos,
            tiles,
            &cache,
            iterations,
            zs,
            distances,
            Arc::clone(&progress),
            t_all_start,
        );
        let t_gmp_pixels = t_gmp_pixels_start.elapsed();
        progress.finish();
        let _ = reporter.join();
        if let Some(((ref iters_ref, _, _), _)) = result.as_ref() {
            print_fractall_summary(
                "full_gmp",
                params.fractal_type,
                prec_gmp,
                params.iteration_max,
                iters_ref,
                pixel_count,
                t_gmp_pixels,
                t_all_start.elapsed(),
            );
        }
        return result;
    }

    // Compute dc (pixel offset from center) directly to avoid precision loss.
    //
    // Formule: dc = (pixel_index/dimension - 0.5) * range
    //
    // Cette méthode évite la soustraction de grands nombres proches (xmin vs center_x)
    // qui causerait des erreurs de précision lors de zooms profonds.
    //
    // Pour un pixel à la position (i, j):
    // - dc_re = (i/width - 0.5) * span_x
    // - dc_im = (j/height - 0.5) * span_y
    //
    // Le point complexe du pixel est alors: C + dc où C = (center_x, center_y)
    // Spans HP-aware en FloatExp pour les zooms > 1e308 où le f64
    // span underflow à 0 (cf. e1000 zoom 1e1000 → dc = 0 partout → image
    // uniforme avant ce fix).
    let (x_range_fexp, y_range_fexp) = effective_spans_fexp(params);
    let inv_width = 1.0 / params.width as f64;
    let inv_height = 1.0 / params.height as f64;

    let cancelled = AtomicBool::new(false);
    // Ne pas réutiliser les pixels pour la perturbation (voir commentaire ci-dessus)
    let reuse = build_reuse(params, reuse_for_pixels);

    // Offset sous-pixel AA « per-frame » (en unités de pixel), constant sur
    // tout le frame : décale la grille pour le sample courant. Replié dans le
    // précalcul dc ci-dessous (la moyenne des frames colorés est faite par
    // l'appelant, CLI/GUI). Remplace l'ancien jitter per-pixel non-moyenné.
    let resolved_sampling =
        ResolvedSamplingPlan::with_reference(params, cache.precision_bits.max(256), &cache);
    let sampling = resolved_sampling.sampling;
    let [aa_dx, aa_dy] = sampling.aa_uniform;
    // AA **par pixel** (Cranley-Patterson F3, `jitter::pixel_offset`) :
    // prioritaire sur l'offset uniforme. Quand actif, `aa_dx/aa_dy` valent 0
    // (le précalcul dc reste la base non-jitterée) et la boucle ajoute l'offset
    // décorrélé du pixel `jx·(span/width)`, `jy·(span/height)` en c-space avant
    // rotation. `None` hors AA → aucun surcoût (branche non prise).
    let aa_jit = sampling.aa_jitter;
    let img_w = params.width as usize;
    // Échelles pixel→c en FloatExp (survivent l'underflow deep zoom).
    let jit_re_fexp = x_range_fexp * inv_width;
    let jit_im_fexp = y_range_fexp * inv_height;

    // Pré-calcul dc pour amortir le coût par pixel (surtout utile sur petites images).
    // Stocker directement en FloatExp pour éviter les conversions via Complex64.
    // dx/dy sont précalculés sans rotation ; K (rot) est appliqué par pixel dans
    // la boucle (mélange re/im) — cf. plus bas.
    let rot = sampling.transform;
    // G10.2 : offset dc = centre_vue − centre_référence. La boucle calcule
    // `c = cref + dc` ; pour que `c` soit la coordonnée réelle du pixel il faut
    // `dc = grille + (centre_vue − cref)`. NUL quand la référence est centrée
    // (exact-reuse / rebuild) ; non nul en réutilisation subset off-center
    // (G10.2, sans rotation : ajouté à la grille séparable) et quand la
    // référence est un NOYAU, dont le repère K tourne la grille mais pas cet
    // écart — ajouté alors par pixel, après K.
    let (off_re_fexp, off_im_fexp) = resolved_sampling
        .ref_offset
        .as_ref()
        .map(|(re, im)| (FloatExp::from_gmp(re), FloatExp::from_gmp(im)))
        .unwrap_or((FloatExp::from_f64(0.0), FloatExp::from_f64(0.0)));
    let after_k = rot.is_some().then_some((off_re_fexp, off_im_fexp));
    let (off_re_fexp, off_im_fexp) = match after_k {
        Some(_) => (FloatExp::from_f64(0.0), FloatExp::from_f64(0.0)),
        None => (off_re_fexp, off_im_fexp),
    };
    let dc_re_fexp: Vec<FloatExp> = (0..width)
        .map(|i| x_range_fexp * ((i as f64 + 0.5 + aa_dx) * inv_width - 0.5) + off_re_fexp)
        .collect();
    let dc_im_fexp: Vec<FloatExp> = (0..height)
        .map(|j| y_range_fexp * ((j as f64 + 0.5 + aa_dy) * inv_height - 0.5) + off_im_fexp)
        .collect();

    // Tier dd : précompute `dc` en double-double (~106 b) quand le tier est
    // actif (Mandelbrot, sans rotation — K non appliqué ici). Le `dc` ComplexExp
    // ci-dessus est 53 b (span f64 × fraction f64) → plancher résiduel sur les
    // pixels de bord (grand |dc|). En dd : span depuis la string HP (106 b) et
    // fraction pixel via division dd. Vide sinon (path ComplexExp inchangé).
    let build_dc_dd = params.engine.use_dd_tier
        && crate::fractal::wisdom::dd_tier_applicable(params)
        && rot.is_none();
    #[allow(clippy::type_complexity)]
    let (dc_re_dd, dc_im_dd, jit_re_dd, jit_im_dd): (
        Vec<crate::fractal::perturbation::dd::DoubleDoubleExp>,
        Vec<crate::fractal::perturbation::dd::DoubleDoubleExp>,
        crate::fractal::perturbation::dd::DoubleDoubleExp,
        crate::fractal::perturbation::dd::DoubleDoubleExp,
    ) = if build_dc_dd {
        use crate::fractal::perturbation::dd::DoubleDoubleExp as DdE;
        let (x_range_dd, y_range_dd) = effective_spans_dd(params);
        let width_dd = DdE::from_f64(width as f64);
        let height_dd = DdE::from_f64(height as f64);
        let half = DdE::from_f64(0.5);
        let re = (0..width)
            .map(|i| {
                let frac = DdE::from_f64(i as f64 + 0.5 + aa_dx)
                    .div(width_dd)
                    .sub(half);
                x_range_dd.mul(frac)
            })
            .collect();
        let im = (0..height)
            .map(|j| {
                let frac = DdE::from_f64(j as f64 + 0.5 + aa_dy)
                    .div(height_dd)
                    .sub(half);
                y_range_dd.mul(frac)
            })
            .collect();
        // Échelle pixel→c en dd pour l'AA par pixel (jx·span/width).
        (re, im, x_range_dd.div(width_dd), y_range_dd.div(height_dd))
    } else {
        use crate::fractal::perturbation::dd::DoubleDoubleExp as DdE;
        (
            Vec::new(),
            Vec::new(),
            DdE::from_f64(0.0),
            DdE::from_f64(0.0),
        )
    };

    // Pré-construit la table BLA partagée pendant que le pool rayon est libre :
    // son build (parallélisé) serait sinon refait par chaque worker au premier pixel.
    // `cache.orbit` est l'orbite que `iterate_pixel` utilisera (branche
    // non-hybride, même ptr → hit cache). Sur les hybrides multi-phase, le pixel
    // loop consomme d'autres orbites → on saute (le build se fera comme avant).
    // Chronométré à part (`bla=` de la ligne `[PERTURB PERF]`) : ce build n'est
    // ni de l'orbite ni de la boucle pixel, il disparaissait dans le résidu.
    let t_bla_start = Instant::now();
    // Frame dd : tuiles itérées en voies vectorielles quand elles s'y prêtent.
    let dd_lanes = if build_dc_dd
        && cache.hybrid_refs.is_none()
        && cache.orbit.has_dd()
        && crate::fractal::bytecode::reliability::reliability_tracks_dd()
        && bytecode_path_label(params).is_some()
    {
        delta::DdLanesFrame::new(params, &cache.orbit)
    } else {
        None
    };
    // Au-delà de 1e280, les voies ont leur propre table.
    let exp_lanes =
        cache.hybrid_refs.is_none().then(|| delta::ExpLanesFrame::new(params, &cache.orbit)).flatten();
    if cache.hybrid_refs.is_none() && exp_lanes.is_none() && dd_lanes.is_none() {
        crate::fractal::perturbation::delta::prewarm_bla_entry(params, &cache.orbit);
    }
    // Table conformale (paresseuse) : quand le path bytecode ne s'applique pas,
    // TOUS les pixels passent par le repli legacy qui la lit — la bâtir ici,
    // pool rayon libre, plutôt qu'au premier pixel.
    if !params.engine.use_bytecode_engine
        || crate::fractal::perturbation::delta::bytecode_path_label(params).is_none()
    {
        cache.prewarm_conformal_bla();
    }
    // Tier f64 Mandelbrot : voies aussi, au bit près.
    let f64_lanes = if dd_lanes.is_none() && cache.hybrid_refs.is_none() {
        delta::F64LanesFrame::new(params, &cache.orbit)
    } else {
        None
    };
    let interior =
        (f64_lanes.is_some() || dd_lanes.is_some()).then(|| interior_blocks::Frame::new(params)).flatten();
    let t_bla = t_bla_start.elapsed();

    // ── COMPRESS phase 2 (FRACTALL_COMPRESS_REF=1) : la boucle pixel lit la
    // réf via le décompresseur à waypoints (routage delta.rs) → les tableaux
    // pleins `z_ref_f64` (16 o/iter) + `z_ref` (32 o/iter) deviennent du poids
    // mort. On les libère APRÈS le prewarm BLA (le build lit le tableau plein ;
    // la clé de cache = identité COMPRESSÉE, stable à travers la libération,
    // cf. `delta::orbit_identity`). ⚠️ Doit précéder le clone `cache_ref`
    // (Arc::try_unwrap exige refcount 1).
    let cache = strip_orbit_arrays_for_compress(cache, params);

    // Clone cache for use in parallel iteration
    let cache_ref = Arc::clone(&cache);

    let t_pixels_start = Instant::now();
    // dc dd du pixel. AA par pixel en dd : ajoute jx·(span/width),
    // jy·(span/height), gaté → dd non-AA bit-identique.
    let dc_dd_at = |i: usize, j: usize| {
        use crate::fractal::perturbation::dd::DoubleDoubleExp as DdE;
        let (mut re, mut im) = (dc_re_dd[i], dc_im_dd[j]);
        if let Some((k, scale)) = aa_jit {
            let (jx, jy) = crate::fractal::jitter::pixel_offset(img_w, i, j, k, scale);
            re = re.add(jit_re_dd.mul(DdE::from_f64(jx)));
            im = im.add(jit_im_dd.mul(DdE::from_f64(jy)));
        }
        crate::fractal::perturbation::dd::ComplexDDExp { re, im }
    };
    // dc du pixel : décalage AA, rotation K et écart à la référence compris.
    let dc_at = |i: usize, j: usize| -> ComplexExp {
        let dc_im = dc_im_fexp[j];

        // AA par pixel (Cranley-Patterson F3) : offset décorrélé du
        // pixel, en unités de pixel. `(0,0)` hors AA per-pixel.
        let (jx, jy) = match aa_jit {
            Some((k, scale)) => {
                crate::fractal::jitter::pixel_offset(img_w, i, j, k, scale)
            }
            None => (0.0, 0.0),
        };

        // dc précalculé (base séparable non-jitterée). L'offset AA
        // par pixel (converti en c-space via l'échelle pixel→c) n'est
        // ajouté QUE si l'AA per-pixel est actif → hors AA, `dc` est
        // l'expression d'origine bit-identique (goldens verrouillés).
        let mut dc = ComplexExp {
            re: dc_re_fexp[i],
            im: dc_im,
        };
        if aa_jit.is_some() {
            dc.re = dc.re + jit_re_fexp * jx;
            dc.im = dc.im + jit_im_fexp * jy;
        }

        // Rotation : dc' = K * dc (aligné F3 hybrid.cc:265).
        // Cas dominant rot=None : no-op. Sinon, mélange re/im en restant
        // sur FloatExp pour préserver l'exposant étendu en deep zoom.
        let dc = match rot {
            Some((a, b, c, d)) => ComplexExp {
                re: dc.re * a + dc.im * b,
                im: dc.re * c + dc.im * d,
            },
            None => dc,
        };
        match after_k {
            Some((re, im)) => ComplexExp { re: dc.re + re, im: dc.im + im },
            None => dc,
        }
    };
    // Un pixel par la boucle mono-pixel.
    let pixel_at = |i: usize, j: usize| {
        let dc = dc_at(i, j);

        // Initialisation du delta selon le type de fractale:
        // - Mandelbrot: z_0 = 0, donc delta0 = 0, et c = dc dans la formule
        // - Julia: z_0 = c (le point C du pixel), donc delta0 = dc, et pas de terme c
        let (delta0, dc_term) = if params.fractal_type == FractalType::Julia {
            // Julia: delta initial = dc (car z_0 = C + c pour Julia)
            (dc, ComplexExp::zero())
        } else {
            // Mandelbrot: delta initial = 0 (car z_0 = 0), terme c = dc
            (ComplexExp::zero(), dc)
        };

        // Hybrid BLA: use the appropriate reference for the current phase
        // For a hybrid loop with multiple phases, you need multiple references, one starting at
        // each phase in the loop. Rebasing switches to the reference for the current phase.
        // You need one BLA table per reference.
        // Tier dd : `dc` du pixel en ~106 b (Mandelbrot, précompute plus
        // haut). `None` → le dispatch retombe sur le dc ComplexExp 53 b.
        let dc_dd = build_dc_dd.then(|| dc_dd_at(i, j));
        if let Some(ref hybrid) = cache_ref.hybrid_refs {
            iterate_pixel_hybrid_bla(
                params,
                hybrid,
                cache_ref.series_table.as_ref(),
                delta0,
                dc_term,
            )
        } else {
            iterate_pixel_with_dd(delta::PerturbPixelRequest {
                params,
                ref_orbit: &cache_ref.orbit,
                bla_table: &cache_ref.conformal_bla,
                series_table: cache_ref.series_table.as_ref(),
                delta0,
                dc: dc_term,
                dc_dd,
                current_phase: None,
                hybrid_refs: None,
            })
        }
    };
    // Familles sans tier dd : étage f64 sauté si un échantillon le montre inutile.
    let coarse = if f64_lanes.is_none() && dd_lanes.is_none() && exp_lanes.is_none() && !cancel.load(Ordering::Relaxed) {
        Coarse::instead_of_f64(params, |i, j| {
            let r = pixel_at(i, j);
            (r.iteration, r.z_final, r.error_bound)
        })
    } else {
        None
    };
    // G10.5 : file de tuiles priorité-centre (remplace le chunking linéaire).
    // La granularité {64,32,16} de TileGrid vise ≥ 8 tuiles/thread — même
    // objectif d'équilibrage que l'ancien chunking (les lignes entières
    // créaient un déséquilibre extérieur-rapide / intérieur-lent), plus
    // l'ordre curseur-d'abord et le streaming intra-passe (sink GUI).
    let tile_priority = tiles.map(|t| t.priority).unwrap_or((0.5, 0.5));
    let tile_sink = tiles.and_then(|t| t.sink);
    let grid = crate::render::tiles::TileGrid::new(width, height, tile_priority);
    let tiles_done = Arc::new(AtomicU32::new(0));
    let total_tiles = grid.order.len().max(1) as u32;
    let it_grid = grid.split(&mut iterations);
    let zs_grid = grid.split(&mut zs);
    let dist_grid = grid.split(&mut distances);
    let slots: Vec<_> = it_grid
        .into_iter()
        .zip(zs_grid)
        .zip(dist_grid)
        .map(|((it, z), di)| std::sync::Mutex::new(Some((it, z, di))))
        .collect();
    let completed = crate::render::tiles::run_prioritized(
        &grid.order,
        &slots,
        cancel.as_ref(),
        &|tile_id, tile_bufs| {
            let (mut it_rows, mut z_rows, mut dist_rows) = tile_bufs;
            let reuse_row = reuse.as_ref();
            let (x0, y0, tw, th) = grid.rect(tile_id);
            // Pixel copié d'une frame ou d'une passe précédente : son index
            // dans la source XaoS (écho/refine) ou la passe grossière.
            let copied = |i: usize, j: usize| -> Option<(u32, Complex64)> {
                // G10.4 : copie inter-frame XaoS (écho produit ou refine
                // union). Les pixels copiés sont absolus (iterations + z à
                // l'échappement) : valides quelle que soit l'orbite référence.
                if let Some(x) = xaos {
                    if let Some(sidx) = x.source_index(i, j) {
                        if let Some(&it) = x.iterations.get(sidx) {
                            return Some((it, x.zs[sidx]));
                        }
                    }
                }
                let reuse = reuse_row?;
                let ratio = reuse.ratio as usize;
                if j % ratio == 0 && i % ratio == 0 {
                    let src_idx = (j / ratio) * reuse.width as usize + i / ratio;
                    if src_idx < reuse.iterations.len() {
                        return Some((reuse.iterations[src_idx], reuse.zs[src_idx]));
                    }
                }
                None
            };
            // Par voies : pixels à calculer de la tuile, les autres sont copiés.
            let by_lanes = dd_lanes.is_some() || f64_lanes.is_some() || exp_lanes.is_some();
            let todo: Vec<(usize, usize)> = if by_lanes {
                (0..th)
                    .flat_map(|dj| (0..tw).map(move |di| (di, dj)))
                    .filter(|&(di, dj)| match copied(x0 + di, y0 + dj) {
                        Some((it, z)) => {
                            it_rows[dj][di] = it;
                            z_rows[dj][di] = z;
                            false
                        }
                        None => true,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            if f64_lanes.is_some() || exp_lanes.is_some() {
                let run = |cells: &[(usize, usize)]| {
                    let dcs = cells.iter().map(|&(di, dj)| dc_at(x0 + di, y0 + dj));
                    let orbit = &cache_ref.orbit;
                    // Pavés voisins suivis d'un bloc (`bytecode::trunk`).
                    let all = || cells.iter().map(|&(di, dj)| (x0 + di, y0 + dj)).filter(|_| delta::trunk_enabled());
                    let out = match (&f64_lanes, &exp_lanes) {
                        (Some(frame), _) => {
                            let dcs: Vec<_> = dcs.map(|dc| dc.to_complex64_approx()).collect();
                            let near = trunk::blocks(all(), (width, height), |i, j| dc_at(i, j).to_complex64_approx());
                            frame.iterate(params, orbit, &dcs, &near, cancel)
                        }
                        (_, Some(frame)) => {
                            let near = trunk::blocks(all(), (width, height), dc_at);
                            frame.iterate(params, orbit, &dcs.collect::<Vec<_>>(), &near, cancel)
                        }
                        _ => None,
                    };
                    cancelled.fetch_or(out.is_none(), Ordering::Relaxed);
                    out
                };
                let all = match &interior {
                    Some(blocks) => blocks.settle((x0, y0), &todo, run),
                    None => run(&todo),
                };
                let Some(all) = all else { return };
                for (&(di, dj), (it, z, bound, exhausted)) in todo.iter().zip(all) {
                    it_rows[dj][di] = it;
                    z_rows[dj][di] = z;
                    dist_rows[dj][di] = f64::INFINITY;
                    let k = (y0 + dj) * width + x0 + di;
                    error_bounds[k].store(bound.to_bits(), Ordering::Relaxed);
                    if exhausted {
                        glitch_mask[k].store(true, Ordering::Relaxed);
                    }
                }
            }
            if let Some(frame) = &dd_lanes {
                // Par bandes : l'annulation est relevée entre deux.
                let run = |cells: &[(usize, usize)]| {
                    let mut out = Vec::with_capacity(cells.len());
                    for band in cells.chunks(256) {
                        if cancel.load(Ordering::Relaxed) {
                            cancelled.store(true, Ordering::Relaxed);
                            return None;
                        }
                        let dcs: Vec<_> = band.iter().map(|&(di, dj)| dc_dd_at(x0 + di, y0 + dj)).collect();
                        let all = frame.iterate(&cache_ref.orbit, &dcs);
                        out.extend(all.into_iter().map(|(it, z, bound)| (it, z, bound, false)));
                    }
                    Some(out)
                };
                let all = match &interior {
                    Some(blocks) => blocks.settle((x0, y0), &todo, run),
                    None => run(&todo),
                };
                let Some(all) = all else { return };
                for (&(di, dj), (it, z, bound, _)) in todo.iter().zip(all) {
                    it_rows[dj][di] = it;
                    z_rows[dj][di] = z;
                    error_bounds[(y0 + dj) * width + x0 + di].store(bound.to_bits(), Ordering::Relaxed);
                }
            }
            for dj in 0..if by_lanes { 0 } else { th } {
                // Les pixels perturbation sont lourds en deep zoom : poll
                // d'annulation par ligne de tuile (en plus du poll par tuile
                // de l'exécuteur).
                if cancel.load(Ordering::Relaxed) {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                let j = y0 + dj;
                for di in 0..tw {
                    let i = x0 + di;
                    let iter = &mut it_rows[dj][di];
                    let z = &mut z_rows[dj][di];
                    let dist = &mut dist_rows[dj][di];
                    if let Some((it, zc)) = copied(i, j) {
                        *iter = it;
                        *z = zc;
                        continue;
                    }
                    if let Some(coarse) = &coarse {
                        let r = coarse.at(i, j);
                        (*iter, *z) = (r.0, r.1);
                        error_bounds[j * width + i].store(f32::INFINITY.to_bits(), Ordering::Relaxed);
                        continue;
                    }
                    let result = pixel_at(i, j);

                    // Use distance estimation and interior detection results
                    // Encode is_interior in z.im sign: negative = interior point
                    // Encode distance in z.re when available (for distance-based coloring)
                    let mut z_value = result.z_final;

                    if result.is_interior {
                        // Interior point: encode flag in z.im sign (negative = interior)
                        // This allows color_for_pixel to detect and color interior points black
                        z_value = Complex64::new(z_value.re, -z_value.im.abs());
                    } else if result.distance.is_finite()
                        && result.distance != f64::INFINITY
                        && result.distance > 0.0
                    {
                        // Distance estimation available: can be used for distance field coloring
                        // For now, we keep z as-is to preserve smooth_iteration calculation
                        // Distance can be accessed via result.distance if needed in the future
                        // Optionally encode distance in z.re for special distance-based coloring modes
                        // z_value = Complex64::new(result.distance, z_value.im);
                    }

                    *iter = result.iteration;
                    *z = z_value;
                    *dist = result.distance;

                    // Fast-path petites images: corriger seulement les vrais glitches (pas "suspect")
                    if small_image {
                        if result.glitched {
                            glitch_mask[j * width + i].store(true, Ordering::Relaxed);
                        }
                    } else if result.glitched || result.suspect {
                        glitch_mask[j * width + i].store(true, Ordering::Relaxed);
                    }
                    if track_reliability {
                        error_bounds[j * width + i]
                            .store(result.error_bound.to_bits(), Ordering::Relaxed);
                    }
                }
            }
            // G10.5 : streaming intra-passe — tuile terminée livrée au sink
            // (copies locales ; les buffers de sortie restent la vérité).
            if let Some(report) = tiles.and_then(|t| t.progress) {
                report(tw * th);
            }
            if let Some(sink) = tile_sink {
                sink(crate::render::tiles::TileUpdate {
                    x0,
                    y0,
                    w: tw,
                    h: th,
                    iterations: crate::render::tiles::collect_rows(&it_rows),
                    zs: crate::render::tiles::collect_rows(&z_rows),
                    distances: crate::render::tiles::collect_rows(&dist_rows),
                });
            }
            // Progression Tile[%] : une unité de parallélisme = une tuile.
            let done = tiles_done.fetch_add(1, Ordering::Relaxed) + 1;
            progress
                .tile
                .store((done * 100 / total_tiles).min(100), Ordering::Relaxed);
        },
    );
    drop(slots);
    // Re-check : un cancel observé DANS une tuile (early-return par ligne)
    // peut ne pas être vu par l'exécuteur si la file était déjà vide.
    if !completed || cancel.load(Ordering::Relaxed) {
        cancelled.store(true, Ordering::Relaxed);
    }
    let t_pixels = t_pixels_start.elapsed();

    if cancelled.load(Ordering::Relaxed) {
        progress.finish();
        let _ = reporter.join();
        None
    } else {
        let t_post_start = Instant::now();
        let glitch_mask: Vec<bool> = glitch_mask
            .iter()
            .map(|flag| flag.load(Ordering::Relaxed))
            .collect();
        let glitched_initial = glitch_mask.iter().filter(|v| **v).count();

        // Les pixels signalés le sont par la boucle pixel elle-même (référence
        // épuisée, ou critère de fiabilité du chemin legacy) : ils sont corrigés
        // pixel par pixel en GMP plus bas. Il n'y a plus de passe d'inférence
        // par voisinage ni de références secondaires — voir l'en-tête du module.

        // Neighbor pass (heuristique Pauldelbrot legacy) : flag les pixels dont
        // l'itération diffère fortement des voisins. Inutile + nuisible quand le
        // path bytecode/F3 est utilisé car (a) le rebasing F3 prévient les vrais
        // glitches structurellement, (b) sur le détail fractal fin les sauts
        // d'itération entre pixels adjacents sont réels, pas des glitches, et
        // (c) les pixels flaggés sont re-rendus via GMP (path secondary refs)
        // dont le résultat diverge légèrement du fexp → diff visuelle artificielle.
        let bytecode_path = uses_bytecode_path(params);
        // Hybrid BLA: Multi-reference glitch correction
        //
        // For a hybrid loop with multiple phases, you need multiple references, one starting at
        // each phase in the loop. Rebasing switches to the reference for the current phase.
        // You need one BLA table per reference.
        //
        // Current implementation: Use secondary reference points to fix glitch clusters.
        // Each secondary reference has its own orbit and BLA table. When a pixel is recalculated
        // with a secondary reference, it uses that reference's orbit and BLA table.
        //
        // Note: The current rebasing implementation (in iterate_pixel) resets n to 0 with the
        // same reference. A full Hybrid BLA implementation would switch to a different reference
        // corresponding to the current phase when rebasing.
        // Skip secondary references entirely when bytecode/F3 path is used.
        // Le bytecode pixel_loop flag `glitched: true` UNIQUEMENT pour les
        // pixels en orbite référence exhaustée (centres escape-time), qui
        // sont resolus par `iterate_pixel_gmp` (per-pixel GMP) en aval.
        // Les "vrais" glitches Pauldelbrot ne sont pas produits par le
        // bytecode (rebasing F3 strict les prévient structurellement), donc
        // les références secondaires (overhead lourd) restent inutiles ici.
        // Second pass: recursive iteration-based glitch resolution (inspired by rust-fractal-core).
        //
        // rust-fractal-core's `resolve_glitches()` groups glitched pixels by iteration depth,
        // creates delta-based references using the pixel with smallest |z| as center,
        // and recursively resolves remaining glitches. This is more effective than spatial
        // clustering for glitches at similar iterations but spatially dispersed.
        //
        // Key improvements over previous approach:
        // 1. Delta-based reference: uses existing orbit + delta offset (faster than full recompute)
        // 2. Recursive: after resolving one level, remaining glitches are re-resolved
        // 3. Selects optimal reference pixel (smallest |z| norm in each group)
        //
        // ⚠️ `!bytecode_path` (miroir du bloc secondary-refs ci-dessus, l.1534) :
        // sur le path bytecode/F3 les pixels flaggés sont des ref_exhausted /
        // fausses évasions de PRÉCISION (réf INTÉRIEURE frôlant zéro → annulation
        // f64 au rebase), PAS des glitches Pauldelbrot. Les re-rendre via le
        // `iterate_pixel` LEGACY (référence secondaire) leur donne une valeur
        // TOUJOURS fausse (même imprécision f64) mais NON-flaggée → un-flag
        // (glitch_mask=false) qui les retire du set ET fait tomber le glitch_ratio
        // sous `GLITCH_FALLBACK_THRESHOLD` (0.30) → le fallback full-GMP ne se
        // déclenche plus. C'était la cause du bug « réf intérieure » : PASS à
        // ≤512² (bloc sauté, small_image) mais 3.4 % de structure spurious à
        // 800×547 (bloc actif). Gate → le ratio reste haut → fallback GMP → correct.
        let glitched_indices: Vec<usize> = glitch_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, flagged)| if *flagged { Some(idx) } else { None })
            .collect();
        let corrections_requested = glitched_indices.len();

        // Détecteur de fiabilité (G9.6) : pixels non fiables NON déjà flaggés
        // glitch (ceux-là suivent leur propre correction).
        let error_bounds: Vec<f32> = error_bounds
            .iter()
            .map(|r| f32::from_bits(r.load(Ordering::Relaxed)))
            .collect();
        let runaway = crate::fractal::bytecode::reliability::reliability_runaway() as f32;
        let unreliable_indices: Vec<usize> = error_bounds
            .iter()
            .enumerate()
            .filter_map(|(idx, &r)| (!(r < runaway) && !glitch_mask[idx]).then_some(idx))
            .collect();
        report_reliability(params, &error_bounds, &unreliable_indices, width, height);

        // Fallback complet vers GMP si trop de glitches (>30% des pixels)
        // Augmenté de 10% à 30% pour éviter de recalculer toute l'image trop souvent.
        // La correction individuelle avec perturbation GMP est maintenant plus efficace.
        let total_pixels = width * height;
        // Ratio sur les pixels réellement CALCULÉS : les pixels copiés par
        // l'écho XaoS ne sont jamais flaggés et diluaient le ratio (régime
        // réf-intérieure ~36 % flaggés → < 0.30 après écho → escalade dd
        // sautée → chaque pixel frais passait en GMP par-pixel, ordres de
        // grandeur plus lent, bug 2026-08-23).
        let computed_pixels = total_pixels
            .saturating_sub(xaos.map_or(0, |m| m.copied))
            .max(1);
        let glitch_ratio = glitched_indices.len() as f64 / computed_pixels as f64;
        const GLITCH_FALLBACK_THRESHOLD: f64 = 0.30; // 30% (augmenté de 10%)

        // Le bytecode flag `glitched: true` UNIQUEMENT en exhaustion d'orbite
        // référence (centres escape-time non-périodiques). Dans ce cas, l'orbite
        // GMP est elle aussi tronquée — `iterate_pixel_gmp` (perturbation GMP)
        // cape au même iter que pixel_loop_exp et donne le même mauvais résultat
        // uniforme (cf. e113.toml). Seul `iterate_point_mpc` (full GMP per pixel,
        // sans dépendance à l'orbite référence) produit le bon iter d'escape.
        // On autorise donc le full recalc même en bytecode_path. Les "vrais"
        // glitches Pauldelbrot ne sont jamais flaggés par le bytecode (rebasing
        // F3 strict les prévient), donc tout pixel glitched ici est ref_exhausted.
        let allow_full_gmp_fallback = true;

        // Détecteur de fiabilité (G9.6) — escalade FRAME : au-delà d'une
        // fraction de pixels non fiables, la correction pixel par pixel (GMP
        // perturbation, ~25× le coût dd par itération) coûte plus que de
        // re-rendre toute la frame au tier dd (~4-8× le f64). Même mécanisme
        // et mêmes gardes que l'escalade glitch ci-dessous (Mandelbrot
        // bytecode, pas de récursion).
        let escalate_unreliable = crate::fractal::bytecode::reliability::reliability_mode()
            == crate::fractal::bytecode::reliability::ReliabilityMode::Escalate;
        let unreliable_ratio = unreliable_indices.len() as f64 / computed_pixels as f64;
        let wants_dd_frame = escalate_unreliable
            && unreliable_ratio > crate::fractal::bytecode::reliability::UNRELIABLE_FRAME_THRESHOLD
            && bytecode_path
            && !params.engine.use_dd_tier
            && crate::fractal::wisdom::dd_tier_applicable(params);
        // Sonde dd (opt-in `FRACTALL_DD_PROBE=1`, TODO G14.1 k) : avant de
        // payer une frame dd, un échantillon fixe des pixels non fiables est
        // rendu en dd suivi. Si la majorité échappe AUSSI au dd, la frame dd
        // ne donnerait pas une image juste : les pixels gardent leur valeur
        // f64, avec un avertissement, et ni la frame dd ni la correction
        // pixel par pixel ne tournent. Sans objet si l'utilisateur a levé le
        // plafond GMP (il veut tout corriger, quel qu'en soit le prix).
        let mut keep_f64_unreliable = false;
        if wants_dd_frame
            && crate::fractal::bytecode::reliability::dd_probe_enabled()
            && crate::fractal::bytecode::reliability::reliability_gmp_max_fraction() < 1.0
            && cache.hybrid_refs.is_none()
        {
            use crate::fractal::bytecode::reliability as rel;
            let sample = rel::dd_probe_sample(&unreliable_indices);
            if let Some(probed) = correct_pixels_dd(
                params,
                &cache,
                cancel.as_ref(),
                &sample,
                [aa_dx, aa_dy],
                aa_jit,
                rot,
                true,
                resolved_sampling.ref_offset.as_ref(),
            ) {
                let beyond = probed.iter().filter(|r| r.3 == DdFix::Unreliable).count();
                if rel::dd_probe_hopeless(beyond, sample.len()) {
                    keep_f64_unreliable = true;
                    eprintln!(
                        "[RELIABILITY-DD] probe: {}/{} unreliable pixels are also beyond the dd tier — {} pixels ({:.2} %) left at their f64 value (unreliable), dd frame not rendered; set FRACTALL_RELIABILITY_GMP_MAX_FRACTION=1 to correct them all",
                        beyond,
                        sample.len(),
                        unreliable_indices.len(),
                        100.0 * unreliable_ratio
                    );
                }
            }
        }
        if wants_dd_frame && !keep_f64_unreliable {
            let mut dd_params = params.clone();
            dd_params.engine.use_dd_tier = true;
            if let Some(dd_result) =
                render_perturbation_with_cache(&dd_params, cancel, None, None, None, None)
            {
                if perf {
                    eprintln!(
                        "[DD-ESCALATION] unreliable_ratio={:.4} > {:.2} → re-render tier dd",
                        unreliable_ratio,
                        crate::fractal::bytecode::reliability::UNRELIABLE_FRAME_THRESHOLD
                    );
                }
                return Some(dd_result);
            }
        }

        if allow_full_gmp_fallback && glitch_ratio > GLITCH_FALLBACK_THRESHOLD {
            // Escalade tier **dd** (perf) AVANT le fallback full-GMP. Le régime
            // qui déclenche ce fallback (réf INTÉRIEURE frôlant zéro → annulation
            // f64 au rebase → ~36 % de pixels ref_exhausted flaggés) est
            // exactement celui que le tier dd (~106 b) résout : le pixel loop dd
            // NE flagge PAS ces pixels (`glitched_initial=0`, mesuré) → il rend
            // toute la frame proprement, pixel-exact GMP (vérifié 800²), sans
            // re-déclencher ce fallback. Coût ~25× moindre que `iterate_point_mpc`
            // (full GMP per-pixel, ~1 µs/iter) qui suit. Mandelbrot bytecode
            // seulement (tier dd) ; garde `!use_dd_tier` = pas de récursion (si
            // le rendu dd flaggait quand même >30 %, la ré-entrée retomberait sur
            // le full-GMP ci-dessous = backstop). `tiles=None` : la frame dd est
            // blittée en entier par l'appelant (pas de double-stream du sink).
            if bytecode_path
                && !params.engine.use_dd_tier
                && crate::fractal::wisdom::dd_tier_applicable(params)
            {
                let mut dd_params = params.clone();
                dd_params.engine.use_dd_tier = true;
                if let Some(dd_result) =
                    render_perturbation_with_cache(&dd_params, cancel, None, None, None, None)
                {
                    if perf {
                        eprintln!(
                            "[DD-ESCALATION] glitch_ratio={:.3} > {:.2} → re-render tier dd (full-GMP backstop avoided)",
                            glitch_ratio, GLITCH_FALLBACK_THRESHOLD
                        );
                    }
                    return Some(dd_result);
                }
            }
            // Trop de glitches: recalculer tous les pixels en GMP
            let gmp_params = MpcParams::from_params(&orbit_params);
            let prec = compute_perturbation_precision_bits(params);
            let width_u32 = params.width;

            // Pre-compute shared GMP constants for dc computation
            let center_x_gmp = if let Some(ref cx_hp) = params.center_x_hp {
                match Float::parse(cx_hp) {
                    Ok(parse_result) => Float::with_val(prec, parse_result),
                    Err(_) => Float::with_val(prec, params.center_x),
                }
            } else {
                Float::with_val(prec, params.center_x)
            };
            let center_y_gmp = if let Some(ref cy_hp) = params.center_y_hp {
                match Float::parse(cy_hp) {
                    Ok(parse_result) => Float::with_val(prec, parse_result),
                    Err(_) => Float::with_val(prec, params.center_y),
                }
            } else {
                Float::with_val(prec, params.center_y)
            };
            let dc_ctx = DcGmpContext::new(params, prec);

            let all_corrections: Vec<_> = (0..total_pixels)
                .into_par_iter()
                .map(|idx| {
                    let i = (idx as u32 % width_u32) as usize;
                    let j = (idx as u32 / width_u32) as usize;

                    // Calculer dc en GMP directement
                    let dc_gmp = dc_ctx.compute_dc(i, j);

                    // Calculer le point pixel = center + dc en GMP
                    let mut z_pixel_re = center_x_gmp.clone();
                    z_pixel_re += dc_gmp.real();
                    let mut z_pixel_im = center_y_gmp.clone();
                    z_pixel_im += dc_gmp.imag();
                    let z_pixel = complex_from_xy(prec, z_pixel_re, z_pixel_im);

                    let (iter_val, z_final) = iterate_point_mpc(&gmp_params, &z_pixel);
                    (idx, iter_val, complex_to_complex64(&z_final))
                })
                .collect();

            for (idx, iter_val, z_final) in all_corrections {
                iterations[idx] = iter_val;
                zs[idx] = z_final;
            }

            return Some(((iterations, zs, distances), cache));
        }

        // Pixels à corriger en GMP perturbation : glitchés (référence
        // épuisée) + non fiables (G9.6, en mode escalade). Les seconds ne
        // participent PAS à la statistique de saturation plus bas, qui
        // diagnostique une référence trop courte à partir des seuls glitchés.
        let mut to_correct = glitched_indices.clone();
        // Pixels au-delà de la précision du tier dd (borne dd emballée) :
        // GMP par pixel SOUS PLAFOND seulement (cf. plus bas).
        let mut dd_unreliable: Vec<usize> = Vec::new();
        let mut beyond_reference: Option<usize> = None;
        // Pixels envoyés DROIT au GMP pur (`iterate_point_mpc`), cf. plus bas.
        let mut pure_first: Vec<usize> = Vec::new();
        // Familles sans tier dd : ce que les étages directs n'ont pas garanti.
        let family_rest: Vec<usize>;
        // Frame dd : les pixels non fiables sont ceux du traqueur DD.
        let frame_dd = bytecode_path
            && params.engine.use_dd_tier
            && crate::fractal::wisdom::dd_tier_applicable(params)
            && cache.hybrid_refs.is_none()
            && cache.orbit.has_dd();
        if escalate_unreliable && !unreliable_indices.is_empty() && frame_dd {
            dd_unreliable.extend_from_slice(&unreliable_indices);
        } else if escalate_unreliable && !unreliable_indices.is_empty() && !keep_f64_unreliable {
            // Correction préférée : tier dd sur les seuls pixels non fiables
            // (même arithmétique que l'escalade frame, ~25× moins chère que
            // le GMP par pixel sur les orbites longues). Ce qui reste glitché
            // en dd — ou si le dd n'est pas applicable — passe au GMP.
            let dd_ok = bytecode_path
                && !params.engine.use_dd_tier
                && crate::fractal::wisdom::dd_tier_applicable(params)
                && cache.hybrid_refs.is_none();
            // Julia / Burning Ship / Tricorn (pas de tier dd) : les pixels
            // non fiables vont DROIT au GMP pur (`iterate_point_mpc`, le
            // juge de `fractall-quality`), sous le même plafond que
            // l'escalade dd → GMP ; au-delà, valeur f64 gardée + avertissement.
            // (La perturbation GMP par pixel n'est pas une correction sûre ici :
            // elle rebasait Julia relativement à 0 et ne connaît que le critère
            // de glitch Pauldelbrot.)
            // Hybrides et opcodes : même route, étages directs qui cyclent
            // les phases puis `iterate_formula_mpc`.
            let family_pure = !dd_ok
                && (params.is_hybrid_formula()
                    || matches!(
                        params.fractal_type,
                        crate::fractal::FractalType::Julia
                            | crate::fractal::FractalType::BurningShip
                            | crate::fractal::FractalType::Tricorn
                    ));
            if family_pure {
                // Étages DIRECTS d'abord (dd → td → virgule fixe) : ~10× moins
                // chers que le GMP et vérifiés par leur borne. Le budget
                // ci-dessous ne vaut que pour ce qu'ils refusent.
                if let Some(phase) = direct_dd_phases(params, false) {
                    let prec = compute_perturbation_precision_bits(params);
                    let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
                        Some(Ok(v)) => Float::with_val(prec, v),
                        _ => Float::with_val(prec, f),
                    };
                    let cx = parse(&params.center_x_hp, params.center_x);
                    let cy = parse(&params.center_y_hp, params.center_y);
                    let dc_ctx = DcGmpContext::new(params, prec);
                    let (fixed, rest) =
                        direct_stages(params, &phase, &cx, &cy, &dc_ctx, &unreliable_indices, Some((&iterations, &zs)), Some(&iterations), cancel);
                    if cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    for (idx, it, z) in fixed {
                        iterations[idx] = it;
                        zs[idx] = z;
                    }
                    if coarse.is_some() {
                        // L'étage f64 a été sauté : ce que les étages directs
                        // laissent lui revient.
                        let late: Vec<_> = rest
                            .par_iter()
                            .map(|&idx| (idx, pixel_at(idx % width, idx / width)))
                            .collect();
                        for (idx, r) in late {
                            iterations[idx] = r.iteration;
                            zs[idx] = r.z_final;
                        }
                    }
                    family_rest = rest;
                } else {
                    family_rest = unreliable_indices.clone();
                }
                // Ce qu'ils refusent : GMP à précision croissante, s'il est
                // abordable (`gmp_converge`).
                if crate::render::gmp_converge::affordable(params, &family_rest, &iterations) {
                    pure_first.extend_from_slice(&family_rest);
                } else {
                    eprintln!(
                        "[RELIABILITY] {} unreliable pixels ({:.2} %) left at their f64 value (type {:?}, no dd tier) — estimated GMP recomputation over budget; set FRACTALL_RELIABILITY_GMP_MAX_FRACTION=1 to correct them all",
                        family_rest.len(),
                        100.0 * family_rest.len() as f64 / (width * height).max(1) as f64,
                        params.fractal_type
                    );
                }
            }
            // Vue peu profonde : double-double DIRECT au lieu de la
            // perturbation dd (cf. `recompute_pixels_cpu`) — ~4× moins cher (éléphants
            // 1e7 forcé : 10,0 → 2,3 s pour 8 769 pixels) et plus strict ; ce qu'il
            // ne garantit pas suit l'étage qd.
            let shallow_phase = if dd_ok
                && shallow_direct_enabled()
                && effective_pixel_size(params) >= SHALLOW_DD_PIXEL
            {
                direct_dd_phase(params, true)
            } else {
                None
            };
            let fixed = if family_pure {
                Some(Vec::new())
            } else if let Some(phase) = shallow_phase.as_ref() {
                let prec = compute_perturbation_precision_bits(params);
                let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
                    Some(Ok(v)) => Float::with_val(prec, v),
                    _ => Float::with_val(prec, f),
                };
                let cx = parse(&params.center_x_hp, params.center_x);
                let cy = parse(&params.center_y_hp, params.center_y);
                let dc_ctx = DcGmpContext::new(params, prec);
                let t_d = Instant::now();
                let (ok, rest, _) =
                    direct_dd_pixels(params, phase, &cx, &cy, &dc_ctx, &unreliable_indices);
                if perf_enabled() {
                    eprintln!(
                        "[RELIABILITY-DD-DIRECT] px={} kept={} time={:.3}s",
                        unreliable_indices.len(),
                        ok.len(),
                        t_d.elapsed().as_secs_f64()
                    );
                }
                let mut v: Vec<(usize, u32, Complex64, DdFix)> =
                    ok.into_iter().map(|(i, it, z)| (i, it, z, DdFix::Ok)).collect();
                v.extend(rest.into_iter().map(|i| (i, 0, Complex64::new(0.0, 0.0), DdFix::Unreliable)));
                Some(v)
            } else if dd_ok {
                correct_pixels_dd(
                    params,
                    &cache,
                    cancel.as_ref(),
                    &unreliable_indices,
                    [aa_dx, aa_dy],
                    aa_jit,
                    rot,
                    true,
                    resolved_sampling.ref_offset.as_ref(),
                )
            } else {
                None
            };
            match fixed {
                Some(fixed) => {
                    for (idx, it, z, status) in fixed {
                        match status {
                            DdFix::Ok => {
                                iterations[idx] = it;
                                zs[idx] = z;
                            }
                            DdFix::RefExhausted => to_correct.push(idx),
                            DdFix::Unreliable => dd_unreliable.push(idx),
                            DdFix::BeyondReference => beyond_reference = Some(idx),
                        }
                    }
                }
                None => to_correct.extend_from_slice(&unreliable_indices),
            }
        }
        // Plafond DÉTERMINISTE de l'escalade dd → GMP (en fraction de pixels,
        // jamais en temps : la sortie ne dépend pas de la machine). Tout ou
        // rien : au-delà, AUCUN de ces pixels ne part au GMP — ils sont
        // refaits en dd SANS traqueur (la valeur d'un pixel arrêté à
        // l'emballement n'est pas exploitable) et gardent cette valeur dd de
        // meilleur effort, avec un avertissement. Mesuré : lethal_weapon 48²
        // envoyait 406 px (17,6 %) au GMP, 73 s.
        let mut dd_left_unreliable = 0usize;
        // Pixels au-delà de la précision du dd admis au GMP : ils vont DROIT
        // à l'itération GMP pure (`iterate_point_mpc`, un carré par
        // itération), pas à la perturbation GMP — celle-ci coûte deux produits
        // complexes par itération ET exige l'orbite GMP DENSE, à reconstruire
        // (dragon : +4,3 s et +700 Mo pour un seul pixel). (Déclaré plus
        // haut : les familles sans tier dd y versent leurs pixels non fiables.)
        // Tier qd (~212 b, G14.1 h) AVANT le GMP : sous son propre plafond
        // déterministe ; ce qu'il rend fiable est réglé, le reste (borne qd
        // emballée, hors domaine) suit la politique GMP ci-dessous.
        // Vue PEU PROFONDE : étages directs d'abord (`c` y tient dans 106 bits),
        // bornés par le budget de travail commun.
        if !dd_unreliable.is_empty()
            && effective_pixel_size(params) >= SHALLOW_DD_PIXEL
            && (crate::fractal::bytecode::direct_dd::direct_qd_enabled()
                || crate::fractal::bytecode::direct_dd::direct_td_enabled())
            && shallow_direct_enabled()
        {
            if let Some(phase) = direct_dd_phase(params, true) {
                {
                    let prec = compute_perturbation_precision_bits(params);
                    let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
                        Some(Ok(v)) => Float::with_val(prec, v),
                        _ => Float::with_val(prec, f),
                    };
                    let cx = parse(&params.center_x_hp, params.center_x);
                    let cy = parse(&params.center_y_hp, params.center_y);
                    let dc_ctx = DcGmpContext::new(params, prec);
                    let t_q = Instant::now();
                    let n_in = dd_unreliable.len();
                    // Triple-double puis quad-double (mêmes interrupteurs que
                    // `direct_stages`).
                    let (fixed, rest, _, _) =
                        direct_beyond_dd_pixels(params, &phase, &cx, &cy, &dc_ctx, &dd_unreliable, cancel);
                    if cancel.load(Ordering::Relaxed) {
                        return None;
                    }
                    for (idx, it, z) in fixed {
                        iterations[idx] = it;
                        zs[idx] = z;
                    }
                    dd_unreliable = rest;
                    if perf_enabled() {
                        eprintln!(
                            "[RELIABILITY-QD-DIRECT] px={} kept={} time={:.3}s",
                            n_in,
                            n_in - dd_unreliable.len(),
                            t_q.elapsed().as_secs_f64()
                        );
                    }
                }
            }
        }
        if !dd_unreliable.is_empty() || beyond_reference.is_some() {
            dd_unreliable = qd_stage(
                params,
                &cache,
                cancel.as_ref(),
                dd_unreliable,
                beyond_reference,
                ahead,
                width * height,
                &mut iterations,
                &mut zs,
            )?;
        }
        if !dd_unreliable.is_empty() {
            let frame_pixels = width * height;
            if crate::render::gmp_converge::affordable(params, &dd_unreliable, &iterations) {
                pure_first.extend_from_slice(&dd_unreliable);
            } else {
                let best = correct_pixels_dd(
                    params,
                    &cache,
                    cancel.as_ref(),
                    &dd_unreliable,
                    [aa_dx, aa_dy],
                    aa_jit,
                    rot,
                    false,
                    resolved_sampling.ref_offset.as_ref(),
                );
                match best {
                    Some(best) => {
                        for (idx, it, z, status) in best {
                            if status == DdFix::RefExhausted {
                                to_correct.push(idx);
                            } else {
                                iterations[idx] = it;
                                zs[idx] = z;
                                dd_left_unreliable += 1;
                            }
                        }
                    }
                    None => {
                        if cancel.load(Ordering::Relaxed) {
                            return None;
                        }
                        to_correct.extend_from_slice(&dd_unreliable);
                    }
                }
                if dd_left_unreliable > 0 {
                    eprintln!(
                        "[RELIABILITY-DD] {} pixels ({:.2} %) beyond the dd tier's precision left at their dd value (unreliable) — estimated GMP recomputation over budget; set FRACTALL_RELIABILITY_GMP_MAX_FRACTION=1 to correct them all",
                        dd_left_unreliable,
                        100.0 * dd_left_unreliable as f64 / frame_pixels.max(1) as f64
                    );
                }
            }
        }
        let glitched_set: std::collections::HashSet<usize> =
            glitched_indices.iter().copied().collect();

        if !to_correct.is_empty() || !pure_first.is_empty() {
            let t_gmp_corr = Instant::now();
            let prec = compute_perturbation_precision_bits(params);
            let width_u32 = params.width;
            // Relatif à la référence pour `iterate_pixel_gmp` (compute_dc_ref) ;
            // les escalades full-GMP ci-dessous restent absolues (compute_dc).
            let dc_ctx = DcGmpContext::with_reference(params, prec, &cache);

            // `iterate_pixel_gmp` lit `z_ref_gmp` (orbite GMP dense), qui peut
            // être vide sur le path bytecode (stockage sauté à la construction,
            // cf. `compute_reference_orbit` force_dense_gmp). Le recompute ici,
            // une seule fois, avec le MÊME chemin bytecode + force_dense_gmp=true
            // → valeurs GMP bit-identiques à l'ancien stockage eager. Orbite
            // courte sur les cas qui glitchent (cusp ~2500 iters → ms) ; jamais
            // atteint sur un deep zoom nominal sans glitch (dragon).
            let rebuilt_gmp_orbit = if !to_correct.is_empty() && cache.orbit.z_ref_gmp.is_empty() {
                compute_reference_orbit(&at_reference(params, &cache), Some(cancel.as_ref()), true).map(|r| r.0)
            } else {
                None
            };
            let gmp_orbit = rebuilt_gmp_orbit.as_ref().unwrap_or(&cache.orbit);

            // Stratégie deux-passes : (a) perturbation GMP per-pixel
            // (`iterate_pixel_gmp`) — rapide (réutilise l'orbite référence,
            // ~10³× plus rapide que le full GMP). (b) si la majorité des
            // pixels saturent à `effective_len-1` (signe que l'orbite
            // référence est trop courte), on bascule sur `iterate_point_mpc`
            // (full GMP per-pixel, lent mais sans dépendance à l'orbite) pour
            // récupérer le vrai escape iter. Le seuil 30 % est aligné sur
            // GLITCH_FALLBACK_THRESHOLD plus haut.
            let effective_len = gmp_orbit.effective_len() as u32;
            let cap_iter = params.iteration_max.min(effective_len.saturating_sub(1));
            let corrections: Vec<_> = to_correct
                .par_iter()
                .map(|&idx| {
                    // Annulation entre deux pixels (passe GUI abandonnée) : le
                    // résultat est jeté plus bas (`return None`).
                    if cancel.load(Ordering::Relaxed) {
                        return (idx, 0, Complex64::new(0.0, 0.0), false);
                    }
                    let i = (idx as u32 % width_u32) as usize;
                    let j = (idx as u32 / width_u32) as usize;
                    let dc_gmp = dc_ctx.compute_dc_ref(i, j);
                    let result = iterate_pixel_gmp(
                        crate::fractal::bytecode::pixel_loop_gmp::GmpPixelRequest {
                            params,
                            ref_orbit: gmp_orbit,
                            dc: &dc_gmp,
                            precision: prec,
                        },
                    );
                    (idx, result.iteration, result.z_final, result.glitched)
                })
                .collect();
            if cancel.load(Ordering::Relaxed) {
                return None;
            }

            // Détection de saturation : si la grande majorité des pixels glitchés
            // sont coincés à `cap_iter` (saturation à la fin de l'orbite référence),
            // l'orbite référence est inutilisable — on refait ces pixels en pure GMP.
            let glitched_corrections = corrections
                .iter()
                .filter(|&&(idx, _, _, _)| glitched_set.contains(&idx));
            let (saturated_count, glitched_count) = glitched_corrections
                .fold((0usize, 0usize), |(sat, tot), &(_, it, _, _)| {
                    (sat + usize::from(it >= cap_iter), tot + 1)
                });
            let need_pure_gmp = bytecode_path
                && cap_iter < params.iteration_max
                && glitched_count > 0
                && saturated_count as f64 / glitched_count as f64 > 0.30;

            // Pixels à escalader vers le full GMP par-pixel (`iterate_point_mpc`,
            // sans dépendance à l'orbite référence) :
            //  - `need_pure_gmp` : orbite référence trop courte (ref-exhausted,
            //    saturation à `cap_iter`) → tout le cluster.
            //  - sinon : les pixels TOUJOURS glitchés après la correction GMP-delta.
            //    C'est le **glitch de référence unique** — δ a décorrélé du vrai
            //    orbit sans que le rebase (`|Z+δ|²<|δ|²`) ni la validité BLA ne le
            //    captent. La précision GMP sur la MÊME référence ne corrige rien
            //    (structural, pas numérique) ; seul un rendu GMP indépendant de la
            //    référence résout ces pixels (cf. fuzz mandelbrot -0.615+0.401i
            //    zoom 6e7 : blob intérieur au z_pert bit-identique, faussement
            //    évadé à iter 304 vs 2048 réel).
            let mut escalate: Vec<usize> = corrections
                .iter()
                .filter_map(|&(idx, _, _, g)| {
                    (g || (need_pure_gmp && glitched_set.contains(&idx))).then_some(idx)
                })
                .collect();
            escalate.extend_from_slice(&pure_first);
            let escalate_set: std::collections::HashSet<usize> = escalate.iter().copied().collect();
            // Applique les corrections GMP-delta rapides pour les pixels résolus.
            for (idx, iter_val, z_final, _) in &corrections {
                if !escalate_set.contains(idx) {
                    iterations[*idx] = *iter_val;
                    zs[*idx] = *z_final;
                }
            }
            if !escalate.is_empty() {
                let budget = crate::render::gmp_converge::budget();
                let done = crate::render::gmp_converge::converge(params, cancel, &escalate, &iterations, budget, true)?;
                for (idx, iter_val, z_final) in done.values {
                    iterations[idx] = iter_val;
                    zs[idx] = z_final;
                }
                if done.left > 0 {
                    eprintln!(
                        "[RELIABILITY] {} pixels not guaranteed (type {:?}) — over the work budget; lower --iterations, or set FRACTALL_DIRECT_WORK_BUDGET=inf",
                        done.left, params.fractal_type
                    );
                }
            }
                    if perf_enabled() {
                eprintln!(
                    "[RELIABILITY-GMP] px={} (glitched={}) dd_left_unreliable={} time={:.3}s",
                    to_correct.len() + pure_first.len(),
                    glitched_indices.len(),
                    dd_left_unreliable,
                    t_gmp_corr.elapsed().as_secs_f64()
                );
            }
}
        if escalate_unreliable {
            settle_circle_pixels(params, cancel, &mut iterations, &mut zs)?;
        }
        let t_post = t_post_start.elapsed();

        if perf {
            // Zoom HP-aware : au-delà de 1e308 le span f64 vaut 0 et la ligne
            // affichait « zoom=0.00e0 » pour tous les cas profonds.
            let zoom = precision::format_zoom_sci(precision::log2_zoom(params));
            // Effective work per pixel = smoking gun for BLA / rebasing efficiency.
            // avg ≪ params.iteration_max → BLA + rebasing skipping correctly.
            // avg ≈ params.iteration_max → BLA not helping, the pixel loop is
            // doing the full iteration count per pixel and the cost scales linearly
            // with iteration_max regardless of zoom depth.
            let total_iters: u64 = iterations.iter().map(|&n| n as u64).sum();
            let max_iter = iterations.iter().copied().max().unwrap_or(0);
            let avg_iter = if pixel_count > 0 {
                total_iters as f64 / pixel_count as f64
            } else {
                0.0
            };
            let total = t_all_start.elapsed().as_secs_f64();
            let ns_per_iter = if total_iters > 0 {
                t_pixels.as_secs_f64() * 1e9 / total_iters as f64
            } else {
                0.0
            };
            eprintln!(
                "[PERTURB PERF] {}x{} pixels={} zoom={} small_image={} orbit={:.3}s bla={:.3}s pixels={:.3}s post={:.3}s total={:.3}s avg_iter/px={:.0} max_iter/px={} ns/iter={:.1} glitched_initial={} corrections={} fallback_ratio={:.3}",
                params.width,
                params.height,
                pixel_count,
                zoom,
                small_image,
                t_orbit.as_secs_f64(),
                t_bla.as_secs_f64(),
                t_pixels.as_secs_f64(),
                t_post.as_secs_f64(),
                total,
                avg_iter,
                max_iter,
                ns_per_iter,
                glitched_initial,
                corrections_requested,
                glitch_ratio,
            );
        }

        // Reporter live + ligne finale [FRACTALL] (format aligné F3 pour
        // comparaison directe avec sa sortie batch).
        progress.tile.store(100, Ordering::Relaxed);
        progress.finish();
        let _ = reporter.join();
        crate::fractal::wisdom::log_plan_if_enabled(params);
        // Marqueur du path compressé (vérifiable dans la ligne [FRACTALL]) :
        // le routage delta.rs a envoyé chaque pixel Mandelbrot f64 vers le
        // décompresseur à waypoints.
        let path_label = if delta::compressed_ref_route_active(params, &cache.orbit) {
            "bytecode_f64_compressed"
        } else if delta::harmonic_entry_active(params, &cache.orbit) {
            // Marqueur du path Harmonic LA (routé wisdom G9.3, forcé via
            // FRACTALL_HARMONIC_LA) : reflète la décision RÉELLE (table
            // construite dans l'entrée cache), pas le seul candidat.
            match crate::fractal::bytecode::harmonic_mla::harmonic_variant() {
                Some(crate::fractal::bytecode::harmonic_mla::HarmonicVariant::Mla) => {
                    "bytecode_f64_harmonic_mla"
                }
                _ => "bytecode_f64_harmonic_lla",
            }
        } else {
            bytecode_path_label(params).unwrap_or("legacy_fexp")
        };
        print_fractall_summary(
            path_label,
            params.fractal_type,
            orbit_params.engine.precision_bits,
            params.iteration_max,
            &iterations,
            pixel_count,
            t_pixels,
            t_all_start.elapsed(),
        );
        Some(((iterations, zs, distances), cache))
    }
}

/// Rendu avec chemin GMP complet pour les zooms très profonds (>10^15).
/// Cette fonction utilise GMP pour tous les calculs de perturbation.
fn render_perturbation_gmp_path(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    reuse: Option<(&[u32], &[Complex64], u32, u32)>,
    xaos: Option<&crate::fractal::xaos::XaosMap>,
    tiles: Option<&crate::render::tiles::TileOpts>,
    cache: &Arc<ReferenceOrbitCache>,
    mut iterations: Vec<u32>,
    mut zs: Vec<Complex64>,
    distances: Vec<f64>,
    progress: Arc<ProgressState>,
    t_all_start: Instant,
) -> Option<(
    (Vec<u32>, Vec<Complex64>, Vec<f64>),
    Arc<ReferenceOrbitCache>,
)> {
    // Utiliser la précision calculée au lieu du preset
    let prec = compute_perturbation_precision_bits(params);
    let width = params.width as usize;
    let height = params.height as usize;
    let _pixel_count = width.saturating_mul(height);
    let t_pixels_start = Instant::now();

    // IMPORTANT: Vérifier que la précision du cache correspond à la précision calculée
    // Si la précision du cache est inférieure, cela peut causer des erreurs de précision
    if cache.precision_bits < prec {
        let ps = (params.span_x.abs() / params.width as f64)
            .max(params.span_y.abs() / params.height as f64);
        eprintln!("[PRECISION WARNING] Cache precision ({}) < required precision ({}) for zoom {:.2e}. Cache may need recomputation.",
            cache.precision_bits, prec, ps);
    }

    // Parse center from GMP strings stored in cache
    let center_x_gmp = match Float::parse(&cache.center_x_gmp) {
        Ok(parse_result) => Float::with_val(prec, parse_result),
        Err(_) => {
            eprintln!(
                "[PRECISION ERROR] Failed to parse center_x_gmp: {}",
                cache.center_x_gmp
            );
            return None;
        }
    };
    let center_y_gmp = match Float::parse(&cache.center_y_gmp) {
        Ok(parse_result) => Float::with_val(prec, parse_result),
        Err(_) => {
            eprintln!(
                "[PRECISION ERROR] Failed to parse center_y_gmp: {}",
                cache.center_y_gmp
            );
            return None;
        }
    };

    let cancelled = AtomicBool::new(false);
    // Réutiliser les pixels alignés de la passe précédente (même logique que le chemin f64).
    // build_reuse() valide l'alignement et désactive le reuse pour les modes distance/orbit.
    let reuse_data = build_reuse(params, reuse);

    // Clone cache for use in parallel iteration
    let cache_ref = Arc::clone(cache);

    // Collect glitched pixels for correction
    let glitch_mask: Vec<AtomicBool> = (0..width * params.height as usize)
        .map(|_| AtomicBool::new(false))
        .collect();

    // Pre-compute shared GMP constants for dc computation (relatif à la
    // référence `cache` : offset off-center G10.2 inclus).
    let dc_ctx = DcGmpContext::with_reference(params, prec, cache);

    // G10.5 : file de tuiles priorité-centre. Pixels GMP très lourds → poll
    // d'annulation par ligne de tuile.
    let tile_priority = tiles.map(|t| t.priority).unwrap_or((0.5, 0.5));
    let tile_sink = tiles.and_then(|t| t.sink);
    let grid = crate::render::tiles::TileGrid::new(width, height, tile_priority);
    let tiles_done = Arc::new(AtomicU32::new(0));
    let total_tiles = grid.order.len().max(1) as u32;
    let it_grid = grid.split(&mut iterations);
    let zs_grid = grid.split(&mut zs);
    let slots: Vec<_> = it_grid
        .into_iter()
        .zip(zs_grid)
        .map(|(it, z)| std::sync::Mutex::new(Some((it, z))))
        .collect();
    let completed = crate::render::tiles::run_prioritized(
        &grid.order,
        &slots,
        cancel.as_ref(),
        &|tile_id, tile_bufs| {
            let (mut it_rows, mut z_rows) = tile_bufs;
            let reuse_row = reuse_data.as_ref();
            let (x0, y0, tw, th) = grid.rect(tile_id);
            for dj in 0..th {
                if cancel.load(Ordering::Relaxed) {
                    cancelled.store(true, Ordering::Relaxed);
                    return;
                }
                let j = y0 + dj;
                for di in 0..tw {
                    let i = x0 + di;
                    let iter = &mut it_rows[dj][di];
                    let z = &mut z_rows[dj][di];
                    // G10.4 : copie inter-frame XaoS (écho produit ou refine union).
                    if let Some(x) = xaos {
                        if let Some(sidx) = x.source_index(i, j) {
                            if let Some(&it) = x.iterations.get(sidx) {
                                *iter = it;
                                *z = x.zs[sidx];
                                continue;
                            }
                        }
                    }
                    if let Some(reuse) = reuse_row {
                        let ratio = reuse.ratio as usize;
                        if j % ratio == 0 && i % ratio == 0 {
                            let src_x = i / ratio;
                            let src_y = j / ratio;
                            let src_idx = src_y * reuse.width as usize + src_x;
                            if src_idx < reuse.iterations.len() {
                                *iter = reuse.iterations[src_idx];
                                *z = reuse.zs[src_idx];
                                continue;
                            }
                        }
                    }

                    // Compute dc in GMP precision (relatif à la référence)
                    let dc_gmp = dc_ctx.compute_dc_ref(i, j);

                    // Iterate pixel with full GMP precision
                    let result = iterate_pixel_gmp(
                        crate::fractal::bytecode::pixel_loop_gmp::GmpPixelRequest {
                            params,
                            ref_orbit: &cache_ref.orbit,
                            dc: &dc_gmp,
                            precision: prec,
                        },
                    );

                    *iter = result.iteration;
                    *z = result.z_final;

                    // Mark glitched or suspect pixels for correction
                    if result.glitched
                        || result.suspect
                        || !result.z_final.re.is_finite()
                        || !result.z_final.im.is_finite()
                    {
                        let idx = j * width + i;
                        glitch_mask[idx].store(true, Ordering::Relaxed);
                    }
                }
            }
            if let Some(report) = tiles.and_then(|t| t.progress) {
                report(tw * th);
            }
            if let Some(sink) = tile_sink {
                sink(crate::render::tiles::TileUpdate {
                    x0,
                    y0,
                    w: tw,
                    h: th,
                    iterations: crate::render::tiles::collect_rows(&it_rows),
                    zs: crate::render::tiles::collect_rows(&z_rows),
                    distances: Vec::new(),
                });
            }
            let done = tiles_done.fetch_add(1, Ordering::Relaxed) + 1;
            progress
                .tile
                .store((done * 100 / total_tiles).min(100), Ordering::Relaxed);
        },
    );
    drop(slots);
    if !completed || cancel.load(Ordering::Relaxed) {
        cancelled.store(true, Ordering::Relaxed);
    }
    let t_pixels = t_pixels_start.elapsed();

    if cancelled.load(Ordering::Relaxed) {
        None
    } else {
        // Correct glitched pixels using direct GMP iteration (fallback)
        let glitched_indices: Vec<usize> = glitch_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, flag)| {
                if flag.load(Ordering::Relaxed) {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect();

        if !glitched_indices.is_empty() {
            // Use direct GMP iteration as fallback for glitched pixels
            let mut orbit_params = params.clone();
            orbit_params.engine.precision_bits = prec;
            let gmp_params = MpcParams::from_params(&orbit_params);
            let width_u32 = params.width;

            // Pre-compute shared GMP constants for dc computation. La base
            // `center_*_gmp` est ici le centre de la RÉFÉRENCE (cache) →
            // dc relatif à la référence (offset off-center inclus).
            let dc_ctx = DcGmpContext::with_reference(params, prec, cache);

            let corrections: Vec<_> = glitched_indices
                .par_iter()
                .map(|&idx| {
                    let i = (idx as u32 % width_u32) as usize;
                    let j = (idx as u32 / width_u32) as usize;

                    // Calculate pixel point directly in GMP: cref + dc_ref
                    let dc_gmp = dc_ctx.compute_dc_ref(i, j);
                    let mut z_pixel_re = center_x_gmp.clone();
                    z_pixel_re += dc_gmp.real();
                    let mut z_pixel_im = center_y_gmp.clone();
                    z_pixel_im += dc_gmp.imag();
                    let z_pixel = complex_from_xy(prec, z_pixel_re, z_pixel_im);

                    // Use direct GMP iteration (no perturbation)
                    let (iter_val, z_final) = iterate_point_mpc(&gmp_params, &z_pixel);
                    (idx, iter_val, complex_to_complex64(&z_final))
                })
                .collect();

            for (idx, iter_val, z_final) in corrections {
                iterations[idx] = iter_val;
                zs[idx] = z_final;
            }
        }

        progress.tile.store(100, Ordering::Relaxed);
        // Le summary [FRACTALL] est imprimé par le caller, après join du reporter,
        // pour que la ligne finale `Frame[100%] ...` apparaisse AVANT [FRACTALL].
        let _ = t_pixels;
        let _ = t_all_start;
        Some(((iterations, zs, distances), Arc::clone(cache)))
    }
}

#[cfg(test)]
mod tests {
    use super::render_perturbation_cancellable_with_reuse;
    use crate::fractal::definitions::default_params_for_type;
    use crate::fractal::iterations::iterate_point;
    use crate::fractal::{AlgorithmMode, FractalParams, FractalType};
    use num_complex::Complex64;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    /// G10.2 : la réutilisation OFF-CENTER d'une référence pour une vue CONTENUE
    /// dans son empreinte produit exactement le même rendu qu'une référence
    /// fraîche (même `c = cref + dc` pour chaque pixel), et réutilise bien (pas
    /// de rebuild). Verrou du chemin offset≠0 (les goldens ne testent que offset=0).
    #[test]
    fn subset_reuse_offcenter_matches_fresh_and_reuses() {
        use super::render_perturbation_with_cache;
        // Vue « large » : référence centrée en A=(-0.5, 0), empreinte 3×3.
        // -0.5 est dans la cardioïde → orbite bornée (référence pleine longueur).
        let mut big = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        big.engine.algorithm_mode = AlgorithmMode::Perturbation; // force le path même en shallow
        big.center_x = -0.5;
        big.center_y = 0.0;
        big.center_x_hp = None;
        big.center_y_hp = None;
        big.span_x = 3.0;
        big.span_y = 3.0;
        big.span_x_hp = None;
        big.span_y_hp = None;
        big.engine.precision_bits = 256;
        big.iteration_max = 400;
        let cancel = Arc::new(AtomicBool::new(false));
        let (_r, cache_big) = render_perturbation_with_cache(&big, &cancel, None, None, None, None)
            .expect("render big");

        // Vue CONTENUE : zoom-in ×2 (span 1.5) + pan (0.3, 0.1).
        // x: |0.3|+0.75=1.05 ≤ 1.5 ; y: |0.1|+0.75=0.85 ≤ 1.5 → sous-ensemble.
        let mut view = big.clone();
        view.center_x = -0.2;
        view.center_y = 0.1;
        view.span_x = 1.5;
        view.span_y = 1.5;

        assert!(
            cache_big.can_subset_reuse(&view),
            "la vue devrait être contenue dans l'empreinte de la référence"
        );
        // Verrou 2026-08-23 : un changement de FORMULE au même centre
        // invalide la réutilisation subset (comme is_valid_for).
        let mut hybrid = view.clone();
        hybrid.formula.hybrid_phases =
            Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
        assert!(!cache_big.can_subset_reuse(&hybrid), "hybride ≠ z²+c");
        assert!(!cache_big.is_valid_for(&hybrid));
        let mut opcodes = view.clone();
        opcodes.formula.hybrid_opcodes = Some("sqr rot{30} add".into());
        assert!(!cache_big.can_subset_reuse(&opcodes), "opcodes ≠ z²+c");
        let mut power = view.clone();
        power.formula.multibrot_power = 3.0;
        assert!(!cache_big.can_subset_reuse(&power), "puissance ≠");
        assert!(!cache_big.is_valid_for(&power));

        // Rendu avec réutilisation off-center (offset dc = view.center - big.center).
        let (res_reuse, cache_after) =
            render_perturbation_with_cache(&view, &cancel, None, Some(&cache_big), None, None)
                .expect("reuse");
        // Preuve de RÉUTILISATION : la référence est restée en A (-0.5), pas
        // recalculée au centre de la vue (-0.2).
        assert_eq!(
            cache_after.center_x_gmp, cache_big.center_x_gmp,
            "doit réutiliser la référence off-center, pas rebuild"
        );

        // Rendu FRAIS : référence recalculée au centre de la vue.
        let (res_fresh, _c) =
            render_perturbation_with_cache(&view, &cancel, None, None, None, None).expect("fresh");

        // Correctness : même vue → même c par pixel → même compte d'itération
        // (à ~±1 iter de bord près sur quelques pixels dus au path delta f64).
        let (it_reuse, _z1, _d1) = res_reuse;
        let (it_fresh, _z2, _d2) = res_fresh;
        assert_eq!(it_reuse.len(), it_fresh.len());
        let ndiff = it_reuse
            .iter()
            .zip(&it_fresh)
            .filter(|(a, b)| a != b)
            .count();
        let total = it_reuse.len();
        assert!(
            ndiff * 100 <= total, // ≤ 1 % de pixels de bord tolérés
            "subset-reuse diverge du rendu frais : {ndiff}/{total} px"
        );

        use super::{
            compute_reference_orbit_cached, render_perturbation_gmp_path, DcGmpContext,
            ProgressState, ReferenceOrbitCache, ResolvedSamplingPlan,
        };
        use std::time::Instant;
        // Verrou #24 (2026-08-23) : le path GMP legacy (iterate_pixel_gmp)
        // propage aussi l'offset off-center. Références LEGACY (GMP dense,
        // `use_bytecode_engine = false`) : big en A, réutilisée off-center pour
        // `view`, vs référence fraîche au centre de la vue — même image
        // (avant : frame décalée du pan). Juge : le rendu f64 frais.
        let mut big_legacy = big.clone();
        big_legacy.engine.use_bytecode_engine = false;
        let mut view_legacy = view.clone();
        view_legacy.engine.use_bytecode_engine = false;
        let cache_big_legacy =
            compute_reference_orbit_cached(&big_legacy, Some(&cancel), None, None, false)
                .expect("réf legacy A");
        assert!(
            !cache_big_legacy.orbit.z_ref_gmp.is_empty(),
            "GMP dense requis"
        );
        assert!(cache_big_legacy.can_subset_reuse(&view_legacy));
        let ctx = DcGmpContext::with_reference(&view_legacy, 256, &cache_big_legacy);
        let resolved = ResolvedSamplingPlan::with_reference(&view_legacy, 256, &cache_big_legacy);
        let (ox, oy) = ctx
            .ref_offset
            .clone()
            .expect("offset non nul (pan 0.3, 0.1)");
        let (rx, ry) = resolved.ref_offset.expect("plan résolu off-center");
        assert_eq!((ox.clone(), oy.clone()), (rx, ry));
        assert!((ox.to_f64() - 0.3).abs() < 1e-12 && (oy.to_f64() - 0.1).abs() < 1e-12);
        let n = (view.width * view.height) as usize;
        let gmp_render = |cache: &Arc<ReferenceOrbitCache>| {
            let progress = Arc::new(ProgressState::default());
            let (r, _) = render_perturbation_gmp_path(
                &view_legacy,
                &cancel,
                None,
                None,
                None,
                cache,
                vec![0u32; n],
                vec![Complex64::new(0.0, 0.0); n],
                vec![f64::INFINITY; n],
                progress,
                Instant::now(),
            )
            .expect("gmp path");
            r.0
        };
        let it_gmp_offcenter = gmp_render(&cache_big_legacy);
        let nd = it_gmp_offcenter
            .iter()
            .zip(&it_fresh)
            .filter(|(a, b)| a != b)
            .count();
        assert!(
            nd * 100 <= total,
            "path GMP off-center diverge du rendu frais : {nd}/{total} px (offset non propagé ?)"
        );
        // Prouver que l'offset compte : sans lui (ancien comportement) l'image
        // serait celle de la vue centrée en A.
        let mut no_off = ctx.clone();
        no_off.ref_offset = None;
        let d_ref = ctx.compute_dc_ref(3, 5);
        let d_plain = no_off.compute_dc_ref(3, 5);
        assert!((d_ref.real().to_f64() - d_plain.real().to_f64() - 0.3).abs() < 1e-12);
    }

    /// Points des étages directs : une conversion par colonne et par ligne rend
    /// ceux du calcul par pixel ; rotation et jitter restent par pixel.
    #[test]
    fn direct_points_by_row_and_column_match_per_pixel_points() {
        use super::{direct_point, direct_points, DcGmpContext};
        use rug::Float;
        let mut p = default_params_for_type(FractalType::Mandelbrot, 24, 16);
        crate::fractal::ViewHp::from_center_and_zoom("-0.743643887037158704752191506", "0.1318259042053119704931", "1e30", 24, 16, 256)
            .unwrap()
            .write_to_params(&mut p);
        for variant in 0..4 {
            let mut q = p.clone();
            match variant {
                1 => q.rotation = 30.0,
                2 => q.sampling.aa_jitter = Some((3, 1.0)),
                3 => q.sampling.aa_subpixel_offset = [0.25, -0.125],
                _ => {}
            }
            let parse = |s: &Option<String>| Float::with_val(256, Float::parse(s.as_deref().unwrap()).unwrap());
            let (cx, cy, ctx) = (parse(&q.center_x_hp), parse(&q.center_y_hp), DcGmpContext::new(&q, 256));
            let all: Vec<usize> = (0..24 * 16).collect();
            let conv = crate::fractal::bytecode::direct_dd::qd_from_gmp;
            let points = direct_points(&q, &cx, &cy, &ctx, &all, conv);
            for (idx, (x, y)) in points.into_iter().enumerate() {
                let (re, im) = direct_point(&q, &cx, &cy, &ctx, idx, 24);
                assert_eq!((format!("{x:?}"), format!("{y:?}")), (format!("{:?}", conv(&re)), format!("{:?}", conv(&im))), "variante {variant} pixel {idx}");
            }
        }
    }

    /// Verrou #25 (2026-08-23) : les corrections GMP suivent le jitter AA
    /// (par pixel prioritaire, sinon uniforme) ; hors AA, bit-identique.
    #[test]
    fn gmp_dc_context_applies_aa_jitter() {
        use super::DcGmpContext;
        let mut p = default_params_for_type(FractalType::Mandelbrot, 16, 16);
        p.center_x_hp = None;
        p.center_y_hp = None;
        p.span_x_hp = None;
        p.span_y_hp = None;
        let base = DcGmpContext::new(&p, 128);
        let d0 = base.compute_dc(4, 7);
        // Uniforme legacy : +0.25 px en x → +0.25·span/width.
        let mut pu = p.clone();
        pu.sampling.aa_subpixel_offset = [0.25, 0.0];
        let du = DcGmpContext::new(&pu, 128).compute_dc(4, 7);
        let expect = 0.25 * p.span_x / 16.0;
        assert!((du.real().to_f64() - d0.real().to_f64() - expect).abs() < 1e-15);
        assert_eq!(du.imag().to_f64(), d0.imag().to_f64());
        // Par pixel (prioritaire sur l'uniforme) : = pixel_offset en c-space.
        let mut pj = pu.clone();
        pj.sampling.aa_jitter = Some((2, 1.0));
        let dj = DcGmpContext::new(&pj, 128).compute_dc(4, 7);
        let (jx, jy) = crate::fractal::jitter::pixel_offset(16, 4, 7, 2, 1.0);
        assert!((dj.real().to_f64() - d0.real().to_f64() - jx * p.span_x / 16.0).abs() < 1e-15);
        assert!((dj.imag().to_f64() - d0.imag().to_f64() - jy * p.span_y / 16.0).abs() < 1e-15);
        // Deux pixels voisins → jitters décorrélés.
        let dj2 = DcGmpContext::new(&pj, 128).compute_dc(5, 7);
        let dx_plain = d0.real().to_f64() + p.span_x / 16.0;
        assert!((dj2.real().to_f64() - dx_plain) != (dj.real().to_f64() - d0.real().to_f64()));
    }

    /// Régression (bug « zones d'erreur » 2026-07-16, centre d'image 1
    /// -1.3719…, -0.0860…) : un zoom CONTINU qui thread le cache d'orbite de
    /// frame en frame (comme la GUI post-G10.2, qui ne jette plus `orbit_cache`
    /// au zoom) doit produire la frame profonde finale PIXEL-EXACTE vs un rendu
    /// FRAIS (`cache=None`). Avant le fix, une référence bâtie hors régime
    /// atom-domain (span large) était réutilisée jusqu'à 4e25 (précision
    /// suffisante ⇒ jamais invalidée) : sa troncature ne correspondait pas à
    /// celle d'un build frais → ~1.7 % de pixels faux (bruit sel-et-poivre).
    /// Le fix (`atom_regime_scale_mismatch`) rebuild quand l'échelle change dans
    /// le régime atom-domain. Verrou : divergence EXACTEMENT nulle.
    #[test]
    fn continuous_zoom_cache_reuse_matches_fresh() {
        use super::{render_perturbation_with_cache, ReferenceOrbitCache};
        let cx =
            "-1.371894034497786177276218629447827355152810566065208011938331009089941256128969";
        let cy =
            "-8.596946447921205325727880816022532777086452667518370092652771867971556457154214e-2";
        let final_span = 9.462012871361855867690684674541606291146700322899874668115416663170852644098815e-26_f64;
        let (w, h) = (128u32, 96u32);
        let cancel = Arc::new(AtomicBool::new(false));

        let make = |span_x: f64| -> FractalParams {
            let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
            p.engine.algorithm_mode = AlgorithmMode::Perturbation;
            p.iteration_max = 2500;
            p.center_x = -1.3718940344977861;
            p.center_y = -0.08596946447921205;
            p.center_x_hp = Some(cx.to_string());
            p.center_y_hp = Some(cy.to_string());
            let span_y = span_x * h as f64 / w as f64;
            p.span_x = span_x;
            p.span_y = span_y;
            p.span_x_hp = Some(format!("{span_x:.17e}"));
            p.span_y_hp = Some(format!("{span_y:.17e}"));
            p
        };

        // Zoom continu ×2 depuis span 1.0 (régime peu profond, réf non-atom)
        // jusqu'au span final (régime atom-domain profond), cache threadé.
        let mut cache: Option<Arc<ReferenceOrbitCache>> = None;
        let mut span = 1.0_f64;
        while span > final_span {
            let p = make(span);
            let (_r, c) =
                render_perturbation_with_cache(&p, &cancel, None, cache.as_ref(), None, None)
                    .expect("zoom step");
            cache = Some(c);
            span /= 2.0;
        }
        let p_final = make(final_span);
        let (res_reuse, _c1) =
            render_perturbation_with_cache(&p_final, &cancel, None, cache.as_ref(), None, None)
                .expect("final reuse");
        let (res_fresh, _c2) =
            render_perturbation_with_cache(&p_final, &cancel, None, None, None, None)
                .expect("final fresh");

        let (it_reuse, _z1, _d1) = res_reuse;
        let (it_fresh, _z2, _d2) = res_fresh;
        let ndiff = it_reuse
            .iter()
            .zip(&it_fresh)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            ndiff,
            0,
            "zoom continu (cache réutilisé) diverge du rendu frais : {ndiff}/{} px",
            it_reuse.len()
        );
    }

    /// Verrou du décalage centre − référence dans la CORRECTION dd (G10.2 ×
    /// G9.6) : sur un zoom avant ANCRÉ hors centre dont la nouvelle vue tient
    /// dans l'empreinte de la précédente (`can_subset_reuse`), la GUI réutilise
    /// l'orbite de la vue précédente (référence hors centre). Le plein cadre et la correction
    /// GMP ajoutaient `centre_vue − cref` au dc ; `correct_pixels_dd` non — un
    /// pixel flaggé était « corrigé » au point `cref + grille`, décalé de
    /// toute la distance du pan. Invisible en CLI / QA (pas de cache d'orbite).
    /// Scène : seahorse 1e8, qui flagge des pixels (escalade dd par défaut).
    #[test]
    fn panned_view_with_reused_orbit_matches_fresh_render() {
        use super::{render_perturbation_with_cache, ReferenceOrbitCache};
        use rug::Float;
        let (w, h) = (128u32, 96u32);
        let cancel = Arc::new(AtomicBool::new(false));
        let span0 = 4.0e-8_f64;
        let cx0 = Float::with_val(256, Float::parse("-0.743643887037158704752191506114774").unwrap());
        let cy0 = Float::with_val(256, Float::parse("0.131825904205311970493132056385139").unwrap());
        // `shift_px` en pixels de la vue INITIALE ; `zoom` divise le span.
        let make = |shift_px: i32, zoom: f64| -> FractalParams {
            let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
            p.engine.algorithm_mode = AlgorithmMode::Perturbation;
            p.iteration_max = 4096;
            let span_x = span0 / zoom;
            let span_y = span_x * h as f64 / w as f64;
            let dx = Float::with_val(256, span0 / w as f64 * shift_px as f64);
            let cx = Float::with_val(256, &cx0 + &dx);
            p.center_x = cx.to_f64();
            p.center_y = cy0.to_f64();
            p.center_x_hp = Some(cx.to_string_radix(10, Some(60)));
            p.center_y_hp = Some(cy0.to_string_radix(10, Some(60)));
            p.span_x = span_x;
            p.span_y = span_y;
            p.span_x_hp = Some(format!("{span_x:.17e}"));
            p.span_y_hp = Some(format!("{span_y:.17e}"));
            p
        };
        let (_first, cache): (_, Arc<ReferenceOrbitCache>) =
            render_perturbation_with_cache(&make(0, 1.0), &cancel, None, None, None, None)
                .expect("vue initiale");
        // Zoom ×2 ancré 10 px à côté du centre : contenu dans l'empreinte.
        let panned = make(10, 2.0);
        let (reused, cache_after) =
            render_perturbation_with_cache(&panned, &cancel, None, Some(&cache), None, None)
                .expect("vue décalée, orbite réutilisée");
        // Anti-vacuité : l'orbite de la première vue a bien été réutilisée
        // (référence hors centre), sinon le test ne dit rien.
        assert_eq!(
            cache_after.orbit.z_ref_f64.as_ptr(),
            cache.orbit.z_ref_f64.as_ptr(),
            "l'orbite n'a pas été réutilisée : le pan ne teste plus la référence hors centre"
        );
        let (fresh, _) = render_perturbation_with_cache(&panned, &cancel, None, None, None, None)
            .expect("vue décalée, rendu frais");
        let ndiff = reused.0.iter().zip(&fresh.0).filter(|(a, b)| a != b).count();
        // Mesuré : 39 pixels (tous les pixels corrigés) sans le décalage, 1
        // avec. Ce pixel restant est la dépendance normale à la référence au
        // plancher f64 (les deux rendus n'ont pas la même orbite, 38 vs 39
        // pixels flaggés) — d'où une tolérance de 2, très loin des 39.
        assert!(
            ndiff <= 2,
            "vue zoomée à orbite réutilisée ≠ rendu frais : {ndiff}/{} pixels",
            fresh.0.len()
        );
    }

    /// Baisser le plafond d'itérations avec un cache d'orbite bâti pour un
    /// plafond plus haut (GUI : 5000 puis 2000) rend la vue au plafond
    /// DEMANDÉ, comme un rendu frais — le cache imposait le sien.
    #[test]
    fn lowering_the_cap_with_a_reused_orbit_matches_fresh_render() {
        use super::{render_perturbation_with_cache, ReferenceOrbitCache};
        let (w, h) = (64u32, 40u32);
        let cancel = Arc::new(AtomicBool::new(false));
        let make = |iters: u32| -> FractalParams {
            let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
            p.engine.algorithm_mode = AlgorithmMode::Perturbation;
            p.iteration_max = iters;
            let span_x = 4.0e-25_f64;
            let span_y = span_x * h as f64 / w as f64;
            p.center_x = -0.743643887037158704752191506114774;
            p.center_y = 0.131825904205311970493132056385139;
            p.center_x_hp = Some("-0.743643887037158704752191506114774".into());
            p.center_y_hp = Some("0.131825904205311970493132056385139".into());
            p.span_x = span_x;
            p.span_y = span_y;
            p.span_x_hp = Some(format!("{span_x:.17e}"));
            p.span_y_hp = Some(format!("{span_y:.17e}"));
            p
        };
        let (_high, cache): (_, Arc<ReferenceOrbitCache>) =
            render_perturbation_with_cache(&make(5000), &cancel, None, None, None, None)
                .expect("plafond haut");
        let low = make(2000);
        let (reused, _) =
            render_perturbation_with_cache(&low, &cancel, None, Some(&cache), None, None)
                .expect("plafond bas, cache réutilisé");
        let (fresh, _) = render_perturbation_with_cache(&low, &cancel, None, None, None, None)
            .expect("plafond bas, rendu frais");
        // Anti-vacuité : le plafond bas mord (des pixels y butent), sinon
        // l'abaisser ne changerait rien.
        let capped = fresh.0.iter().filter(|&&i| i >= 2000).count();
        assert!(capped > 0, "le plafond bas ne mord pas");
        assert!(reused.0.iter().all(|&i| i <= 2000), "compte au-delà du plafond demandé");
        let ndiff = reused.0.iter().zip(&fresh.0).filter(|(a, b)| a != b).count();
        assert!(ndiff <= 2, "plafond abaissé, cache réutilisé ≠ rendu frais : {ndiff} pixels");
    }

    #[test]
    fn dbg_effective_spans_extreme_zoom() {
        use super::effective_spans_fexp;
        for (label, span_str, expected_log2) in [
            ("e50", "4e-50", -161.0),
            ("e1000", "4e-1000", -3320.0),
            ("e1121", "9.68e-1122", -3725.0),
        ] {
            let mut p = default_params_for_type(FractalType::Mandelbrot, 200, 200);
            p.span_x = 0.0;
            p.span_y = 0.0;
            p.span_x_hp = Some(span_str.to_string());
            p.span_y_hp = Some(span_str.to_string());
            let (sx, _sy) = effective_spans_fexp(&p);
            let actual_log2 = (sx.mantissa.abs().ln() / 2.0f64.ln()) + sx.exponent as f64;
            eprintln!(
                "{}: span_str={} sx=(mant={:.4}, exp={}) log2={:.2} expected_log2={}",
                label, span_str, sx.mantissa, sx.exponent, actual_log2, expected_log2
            );
            assert!(sx.mantissa != 0.0, "{} mantissa zero!", label);
            assert!(
                (actual_log2 - expected_log2).abs() < 5.0,
                "{} log2 mismatch: got {} expected {}",
                label,
                actual_log2,
                expected_log2
            );
        }
    }

    /// VERROU précision ultra-deep (2026-07-12) : le plafond 65 536 b rendait
    /// e22522 (74 855 b requis) et e52465 (174 350 b) en image UNIFORME fausse
    /// (réf sous-précise). F3 n'a AUCUN plafond (`param.cc:132`) ; le nôtre est
    /// SUPPRIMÉ (u32::MAX = borne du type rug, décision utilisateur 2026-07-12) —
    /// le cas 1e300000 verrouille l'absence de plafond de design. Régression =
    /// ce test casse.
    #[test]
    fn precision_bits_covers_ultra_deep_corpus() {
        use super::compute_perturbation_precision_bits;
        for (label, span_str, min_bits) in [
            ("e22522", "1.38e-22522", 74_000u32),
            ("e52465", "3.88e-52465", 174_000u32),
            ("no-design-cap-1e300000", "1e-300000", 996_000u32),
        ] {
            let mut p = default_params_for_type(FractalType::Mandelbrot, 256, 256);
            p.span_x = 0.0;
            p.span_y = 0.0;
            p.span_x_hp = Some(span_str.to_string());
            p.span_y_hp = Some(span_str.to_string());
            let bits = compute_perturbation_precision_bits(&p);
            assert!(
                bits >= min_bits,
                "{label}: {bits} bits < {min_bits} requis — plafond MAX_PERTURB_PRECISION_BITS \
                 trop bas (réf sous-précise → image uniforme fausse)"
            );
        }
    }

    fn base_params(fractal_type: FractalType) -> FractalParams {
        // center=(0,0), span=(4,3) -> xmin=-2, xmax=2, ymin=-1.5, ymax=1.5
        let mut p = default_params_for_type(fractal_type, 5, 5);
        p.span_x = 4.0;
        p.span_y = 3.0;
        p.iteration_max = 64;
        p.engine.precision_bits = 192;
        p.engine.algorithm_mode = AlgorithmMode::Perturbation;
        p.perturbation.bla_threshold = 1e-6;
        p
    }

    fn assert_close_iterations(params: &FractalParams, indices: &[(u32, u32)], tolerance: i32) {
        let cancel = Arc::new(AtomicBool::new(false));
        let (iters, _, _) =
            render_perturbation_cancellable_with_reuse(params, &cancel, None).unwrap();
        for &(x, y) in indices {
            let idx = (y * params.width + x) as usize;
            // Utiliser center+span directement pour éviter les problèmes de précision
            // +0.5 pour centrer sur le pixel (même convention que le rendu)
            let x_ratio = (x as f64 + 0.5) / params.width as f64;
            let y_ratio = (y as f64 + 0.5) / params.height as f64;
            let xg = params.center_x + (x_ratio - 0.5) * params.span_x;
            let yg = params.center_y + (y_ratio - 0.5) * params.span_y;
            let z_pixel = Complex64::new(xg, yg);
            let ref_iter = iterate_point(params, z_pixel).iteration;
            let got = iters[idx];
            let diff = (got as i32 - ref_iter as i32).abs();
            assert!(
                diff <= tolerance,
                "iter mismatch: got {got}, ref {ref_iter}, diff {diff} > tolerance {tolerance}"
            );
        }
    }

    #[test]
    fn perturbation_matches_f64_mandelbrot() {
        let mut params = base_params(FractalType::Mandelbrot);
        // xmin=-2.5, xmax=1.5 -> center=-0.5, span=4.0
        params.center_x = -0.5;
        params.span_x = 4.0;
        assert_close_iterations(&params, &[(0, 0), (2, 2), (4, 4)], 1);
    }

    #[test]
    fn perturbation_matches_f64_julia() {
        let mut params = base_params(FractalType::Julia);
        params.seed = Complex64::new(0.36228, -0.0777);
        // Tolérance plus large que pour Mandelbrot : l'orbite de référence Julia
        // n'a pas un point critique 0 stable, donc avec REFERENCE_BAILOUT_SQR=1e10
        // (F3-aligned, cf. orbit.rs:243) elle peut accumuler |z|² largement au-delà
        // de bailout pixel = 16 avant de bailer. Le bruit numérique sur les grandes
        // valeurs z_ref peut décaler la détection d'escape de quelques itérations
        // côté perturbation vs f64 pur. Le rendu visuel reste correct, c'est une
        // marge attendue. Si la tolérance doit monter au-delà de 5 → investiguer.
        assert_close_iterations(&params, &[(1, 1), (2, 2), (3, 3)], 5);
    }

    /// **Julia : rendu de PRODUCTION == GMP pur** sur une scène de bord où la
    /// boucle f64 rend des pixels faux sans le signaler (preset sentinelle
    /// `julia-edge-e20` à 64²). Sans le traqueur Julia : 28 pixels faux
    /// (jusqu'à 293 itérations d'écart ; GMP 256 b == 512 b) ; avec traqueur +
    /// correction GMP pure : 0. Avant le correctif de rebase (Z[0] ≠ 0), ~99 %.
    #[test]
    fn julia_edge_default_render_matches_pure_gmp() {
        use crate::render::escape_time::render_escape_time;
        let (cx, cy) = (
            "1.42279534109440317773666336881783446850630340e-1",
            "5.17774645170123477959332321568757233266599329e-1",
        );
        let mut params = crate::fractal::default_params_for_type(FractalType::Julia, 64, 64);
        params.seed = Complex64::new(-0.8, 0.156);
        params.iteration_max = 8192;
        params.center_x_hp = Some(cx.to_string());
        params.center_y_hp = Some(cy.to_string());
        crate::fractal::ViewHp::from_center_and_zoom(cx, cy, "1e20", 64, 64, 1024)
            .expect("vue")
            .write_to_params(&mut params);
        let prod = render_escape_time(&params).iterations;
        let mut gmp = params.clone();
        gmp.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
        gmp.engine.use_gmp = true;
        let truth = render_escape_time(&gmp).iterations;
        let wrong = prod.iter().zip(&truth).filter(|(a, b)| a != b).count();
        let structured = truth.iter().collect::<std::collections::BTreeSet<_>>().len();
        assert!(structured > 50, "scène sans structure ({structured} comptes distincts)");
        assert_eq!(wrong, 0, "{wrong} pixels du rendu par défaut ≠ GMP pur");
    }

    /// VERROU (2026-11-06) : vue Julia centrée sur un point PÉRIODIQUE de
    /// l'ensemble (ici le point fixe répulsif de c = 0,36228 − 0,0777i, la
    /// cible d'un zoom auto-similaire). L'orbite de référence repasse alors
    /// exactement par `Z[0]` à chaque pas ; le rebase relatif à `Z[0]` formé
    /// comme `(Z[m] + δ) − Z[0]` y absorbait δ et rebasait le pixel sur δ = 0 :
    /// 100 % de pixels faux vs GMP pur, de 1e15 à 1e30. Formé comme
    /// `(Z[m] − Z[0]) + δ`, le rendu par défaut égale le GMP pur.
    #[test]
    fn julia_view_centred_on_a_fixed_point_matches_gmp() {
        use crate::render::escape_time::render_escape_time;
        let (cx, cy) = (
            "0.38985610044883755171257630877868839385202331242396118850684663074760495785995127",
            "-0.35272039721050518557877671863632904493924129254397061795699969009747042512071816",
        );
        for zoom in ["1e15", "1e20", "1e30"] {
            let mut params = crate::fractal::default_params_for_type(FractalType::Julia, 48, 48);
            params.seed = Complex64::new(0.36228, -0.0777);
            params.iteration_max = 3000;
            params.center_x_hp = Some(cx.to_string());
            params.center_y_hp = Some(cy.to_string());
            crate::fractal::ViewHp::from_center_and_zoom(cx, cy, zoom, 48, 48, 1024)
                .expect("vue")
                .write_to_params(&mut params);
            let prod = render_escape_time(&params).iterations;
            let mut gmp = params.clone();
            gmp.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
            gmp.engine.use_gmp = true;
            let truth = render_escape_time(&gmp).iterations;
            let wrong = prod.iter().zip(&truth).filter(|(a, b)| a != b).count();
            let structured = truth.iter().collect::<std::collections::BTreeSet<_>>().len();
            assert!(structured > 20, "zoom {zoom} : scène sans structure ({structured} comptes)");
            assert!(
                wrong * 100 <= prod.len(),
                "zoom {zoom} : {wrong}/{} pixels du rendu par défaut ≠ GMP pur",
                prod.len()
            );
        }
    }

    /// VERROU (2026-11-06) : Mandelbrot à graine NON NULLE (z₀ = seed ≠ 0,
    /// atteignable par des métadonnées PNG / TOML éditées). Sa référence part
    /// de `Z[0] = seed`, alors que les boucles Mandelbrot rebasent comme si
    /// `Z[0] = 0` — la même classe que le défaut Julia. Le sélecteur ne doit
    /// donc JAMAIS router ce cas en perturbation : même forcée, la vue est
    /// rendue par un chemin exact et égale le GMP pur.
    #[test]
    fn seeded_mandelbrot_is_never_rendered_by_perturbation() {
        use crate::render::escape_time::render_escape_time;
        let seed = Complex64::new(0.21, -0.13);
        let mut base = crate::fractal::default_params_for_type(FractalType::Mandelbrot, 48, 48);
        base.seed = seed;
        base.iteration_max = 600;
        // Descente ×6 sur la cellule de bord la plus « lente » (f64 standard).
        let (mut cx, mut cy, mut span) = (base.center_x, base.center_y, base.span_x);
        for _ in 0..7 {
            let mut p = base.clone();
            p.engine.algorithm_mode = AlgorithmMode::StandardF64;
            (p.center_x, p.center_y, p.span_x, p.span_y) = (cx, cy, span, span);
            let it = render_escape_time(&p).iterations;
            let (mut best, mut at) = (0u32, (24usize, 24usize));
            for j in 1..47usize {
                for i in 1..47usize {
                    let v = it[j * 48 + i];
                    let mixed = [it[j * 48 + i - 1], it[j * 48 + i + 1], it[(j - 1) * 48 + i], it[(j + 1) * 48 + i]]
                        .iter()
                        .any(|&n| n >= p.iteration_max);
                    if v < p.iteration_max && mixed && v > best {
                        best = v;
                        at = (i, j);
                    }
                }
            }
            cx += span * ((at.0 as f64 + 0.5) / 48.0 - 0.5);
            cy += span * ((at.1 as f64 + 0.5) / 48.0 - 0.5);
            span /= 6.0;
        }
        let mut view = base.clone();
        (view.center_x, view.center_y, view.span_x, view.span_y) = (cx, cy, span, span);
        let mut forced = view.clone();
        forced.engine.algorithm_mode = AlgorithmMode::Perturbation;
        assert_ne!(
            crate::fractal::wisdom::select_algorithm(&forced, crate::fractal::wisdom::Device::Cpu),
            crate::fractal::wisdom::Algorithm::Perturbation,
            "Mandelbrot à graine non nulle routé en perturbation"
        );
        // Là où la perturbation aurait pris le relais du f64 (~1e13 → 1e16,
        // avant le seuil GMP ordinaire), la graine non nulle va au GMP par
        // pixel — pas au f64 standard, mantisse épuisée.
        let mut deep = view.clone();
        (deep.span_x, deep.span_y) = (4e-14, 4e-14);
        for mode in [AlgorithmMode::Auto, AlgorithmMode::Perturbation] {
            deep.engine.algorithm_mode = mode;
            assert_eq!(
                crate::fractal::wisdom::select_algorithm(&deep, crate::fractal::wisdom::Device::Cpu),
                crate::fractal::wisdom::Algorithm::ReferenceGmp,
                "graine non nulle à 1e14, mode {mode:?}"
            );
        }
        let prod = render_escape_time(&forced).iterations;
        let mut gmp = view.clone();
        gmp.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
        gmp.engine.use_gmp = true;
        let truth = render_escape_time(&gmp).iterations;
        let structured = truth.iter().collect::<std::collections::BTreeSet<_>>().len();
        assert!(structured > 15, "scène sans structure ({structured} comptes)");
        let wrong = prod.iter().zip(&truth).filter(|(a, b)| a != b).count();
        assert!(wrong * 50 <= prod.len(), "{wrong}/{} pixels ≠ GMP pur", prod.len());
    }

    #[test]
    fn perturbation_matches_f64_burning_ship() {
        let mut params = base_params(FractalType::BurningShip);
        // xmin=-2.5, xmax=1.5, ymin=-2.0, ymax=2.0 -> center=(-0.5, 0), span=(4, 4)
        params.center_x = -0.5;
        params.center_y = 0.0;
        params.span_x = 4.0;
        params.span_y = 4.0;
        assert_close_iterations(&params, &[(0, 4), (2, 2), (4, 0)], 1);
    }

    // VERROU (2026-07-13) : la perturbation des types non-conformes Celtic /
    // Buffalo / PerpendicularBurningShip doit égaler l'itération f64 directe
    // (`iterate_point`), comme Mandelbrot/Julia/BurningShip ci-dessus. Ces types
    // partagent le pixel-loop bytecode unifié (opcodes AbsX/AbsY/NegY après/avant
    // Sqr) mais n'avaient AUCUN verrou perturbation↔f64. Diagnostic 2026-07-13 :
    // à un zoom modéré (span 4) f64 est ample, donc pert == f64 exactement ; la
    // divergence vs GMP observée à l'antenne -1.75 (zoom 1e6) est une
    // sensibilité de PRÉCISION (GMP-128 lui-même non convergé, il faut 256+ b —
    // même classe que e13/dd-sensibilité), PAS un bug de perturbation. Ces
    // verrous protègent la correction de la boucle pixel pour ces 3 types.
    // Ces 3 types passent par le pixel-loop BYTECODE perturbation (via le
    // dispatcher unique), pas par le `render_perturbation_cancellable_with_reuse`
    // legacy (réservé Mandelbrot/Julia/BurningShip/Tricorn — renvoie None sinon).
    // On vérifie donc le chemin de PRODUCTION (dispatcher, mode Perturbation forcé)
    // vs l'itération f64 directe `iterate_point`.
    fn assert_pert_dispatch_matches_f64(base: &FractalParams, indices: &[(u32, u32)], tol: i32) {
        use crate::render::escape_time::render_escape_time;
        let mut params = base.clone();
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let iters = render_escape_time(&params).iterations;
        for &(x, y) in indices {
            let idx = (y * params.width + x) as usize;
            let x_ratio = (x as f64 + 0.5) / params.width as f64;
            let y_ratio = (y as f64 + 0.5) / params.height as f64;
            let xg = params.center_x + (x_ratio - 0.5) * params.span_x;
            let yg = params.center_y + (y_ratio - 0.5) * params.span_y;
            let z_pixel = Complex64::new(xg, yg);
            let ref_iter = iterate_point(&params, z_pixel).iteration;
            let got = iters[idx];
            let diff = (got as i32 - ref_iter as i32).abs();
            assert!(
                diff <= tol,
                "{:?} pixel ({x},{y}): pert {got}, f64 {ref_iter}, diff {diff} > {tol}",
                params.fractal_type
            );
        }
    }

    fn celtic_family_params(fractal_type: FractalType) -> FractalParams {
        let mut p = base_params(fractal_type);
        p.center_x = -0.5;
        p.center_y = 0.0;
        p.span_x = 4.0;
        p.span_y = 4.0;
        p
    }

    #[test]
    fn perturbation_matches_f64_celtic() {
        assert_pert_dispatch_matches_f64(
            &celtic_family_params(FractalType::Celtic),
            &[(0, 4), (2, 2), (4, 0)],
            1,
        );
    }

    #[test]
    fn perturbation_matches_f64_buffalo() {
        assert_pert_dispatch_matches_f64(
            &celtic_family_params(FractalType::Buffalo),
            &[(0, 4), (2, 2), (4, 0)],
            1,
        );
    }

    #[test]
    fn perturbation_matches_f64_perpendicular_burning_ship() {
        assert_pert_dispatch_matches_f64(
            &celtic_family_params(FractalType::PerpendicularBurningShip),
            &[(0, 4), (2, 2), (4, 0)],
            1,
        );
    }

    /// Verrou du détecteur de fiabilité **dd** : seahorse 1e6 256², pixel
    /// (117,17) — sensibilité au-delà de 106 bits. GMP pur (aussi à 768 b) :
    /// 1598 itérations ; le tier dd rendait 1838 SANS rien signaler, en
    /// frame dd entière comme en correction des pixels flaggés par le f64.
    /// Avec le traqueur dd, la borne s'emballe → recalcul GMP par pixel.
    #[test]
    fn dd_tracker_escalates_pixel_beyond_dd_precision() {
        use crate::fractal::bytecode::reliability::{reliability_mode, ReliabilityMode};
        // NB : PAS de court-circuit sur `FRACTALL_RELIABILITY_DD=0` — le test
        // doit alors ÉCHOUER (1838) : c'est la preuve qu'il verrouille le
        // traqueur dd.
        if reliability_mode() != ReliabilityMode::Escalate {
            return; // détecteur coupé par l'environnement du test
        }
        let span_hp = "4.000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000013e-6";
        for dd_tier in [false, true] {
            let mut p = default_params_for_type(FractalType::Mandelbrot, 256, 256);
            p.center_x = -0.743643887037158;
            p.center_y = 0.131825904205311;
            p.center_x_hp = Some("-0.743643887037158".into());
            p.center_y_hp = Some("0.131825904205311".into());
            p.span_x = 4e-6;
            p.span_y = 4e-6;
            p.span_x_hp = Some(span_hp.into());
            p.span_y_hp = Some(span_hp.into());
            p.iteration_max = 5000;
            p.bailout = 25.0;
            p.engine.precision_bits = 256;
            p.engine.algorithm_mode = AlgorithmMode::Perturbation;
            p.engine.use_dd_tier = dd_tier;
            let cancel = Arc::new(AtomicBool::new(false));
            let (iters, _, _) =
                render_perturbation_cancellable_with_reuse(&p, &cancel, None).expect("rendu");
            assert_eq!(iters[17 * 256 + 117], 1598, "dd_tier={dd_tier}");
            // Même pixel par le chemin de l'hôte GPU (f64 → dd → qd → GMP).
            if !dd_tier {
                let cache = super::orbit::compute_reference_orbit_cached(&p, None, None, None, false).expect("orbite");
                let out = super::recompute_pixels_cpu(&p, &cache, &[17 * 256 + 117]);
                assert_eq!(out.len(), 1);
                assert_eq!(out[0].1, 1598, "recompute_pixels_cpu");
            }
        }
    }

    #[test]
    fn should_rebase_hysteresis() {
        use super::delta::should_rebase;

        // Defaut: hysteresis=1.0 (F3-strict), rebase si z_curr < delta.
        // L'hysteresis <1.0 est opt-in via FRACTALL_REBASE_HYSTERESIS env var.

        // Standard rebase: z_curr < delta
        assert!(should_rebase(0.1, 1.0, 0.5));
        // Rebase aussi quand z_curr est proche mais inferieur (sans hysteresis)
        assert!(should_rebase(0.8, 1.0, 0.5));
        // Pas de rebase quand z_curr >= delta
        assert!(!should_rebase(1.0, 1.0, 0.5));
        assert!(!should_rebase(1.2, 1.0, 0.5));

        // No rebase: z_ref est minuscule (pres d'un zero de l'orbite)
        assert!(!should_rebase(0.1, 1.0, 1e-25));

        // No rebase: valeurs nulles
        assert!(!should_rebase(0.0, 1.0, 0.5));
        assert!(!should_rebase(0.1, 0.0, 0.5));
    }
}
