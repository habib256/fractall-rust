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
//! - **Burning Ship, Buffalo, Celtic, Perp. Burning Ship** (Mandelbrot-like) :
//!   même chaîne en mode [`StdCorrection::Budgeted`] — seuls les pixels évadés
//!   sont tentés, rien au-delà de 12 % de pixels signalés ; une sonde
//!   ([`budgeted_probe_gives_up`]) évite même de payer le traqueur sur ces vues.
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
use crate::fractal::bytecode::{Op, Phase};
use crate::fractal::gmp::{complex_from_xy, complex_to_complex64, iterate_formula_mpc, iterate_point_mpc, MpcParams};
use crate::fractal::perturbation::{
    compute_perturbation_precision_bits, direct_dd_phases, direct_fixed_applies, direct_point, direct_stage_fits, direct_stages,
    effective_pixel_size, perf_enabled, recompute_pixels_cpu, DcGmpContext, SHALLOW_DD_PIXEL,
};
use crate::fractal::perturbation::ReferenceOrbitCache;
use crate::fractal::{FractalParams, FractalType, PlaneTransform};

/// Réglage `FRACTALL_RELIABILITY_STD`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StdScope {
    /// Pas de suivi du path standard.
    Off,
    /// Mandelbrot et Julia (correction par perturbation) — défaut.
    MandelbrotJulia,
    /// + toutes les familles suivables (correction GMP sous plafond).
    All,
}

fn parse_scope(raw: Option<&str>) -> StdScope {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("off") | Some("false") => StdScope::Off,
        Some("all") => StdScope::All,
        _ => StdScope::MandelbrotJulia,
    }
}

fn std_scope() -> StdScope {
    static SCOPE: std::sync::OnceLock<StdScope> = std::sync::OnceLock::new();
    *SCOPE.get_or_init(|| parse_scope(std::env::var("FRACTALL_RELIABILITY_STD").ok().as_deref()))
}

/// Le suivi du path standard est-il coupé (`FRACTALL_RELIABILITY_STD=0`) ?
/// Partagé avec le suivi des boucles scalaires (`scalar_reliability`).
pub(crate) fn std_scope_is_off() -> bool {
    std_scope() == StdScope::Off
}

/// Correction des pixels signalés : par perturbation (Mandelbrot / Julia) ou
/// par double-double direct puis GMP pur sous plafond (autres familles).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StdCorrection {
    Perturbation,
    GmpCapped,
    /// Comme `GmpCapped`, mais SILENCIEUX et borné en amont : au-delà de
    /// [`FOLD_FLAG_BUDGET`] pixels signalés la frame garde ses valeurs f64
    /// sans rien payer, et ce que ni le double-double ni le budget GMP ne
    /// couvrent reste en f64 sans avertissement. Familles à pliage
    /// Mandelbrot-like par défaut, dont le bord est `CHAOS` (~98 % signalés).
    Budgeted,
}

/// Fraction de pixels signalés au-delà de laquelle la correction
/// [`StdCorrection::Budgeted`] renonce (vue d'accueil Perp. BS 128×80 :
/// 1,3 % ; Burning Ship / Celtic ~5 % ; Buffalo 9,6 % ; bords ×4096 : 97-99 %).
/// Le seuil laisse passer les quatre vues d'accueil.
pub const FOLD_FLAG_BUDGET: f64 = 0.12;

/// Variantes Julia des familles à pliage suivies par défaut (correction
/// double-double puis GMP sous plafond). Leurs bords sont CONVERGÉS (juge
/// 256 b ≡ 512 b), contrairement aux versions Mandelbrot-like. Celtic Julia
/// n'y est PAS : son intérieur est un attracteur chaotique borné — la borne
/// s'emballe (52 % des pixels signalés sur le bord ×4096) sans que le compte
/// (le plafond) soit jamais faux, et aucun de ces pixels n'est garanti par le
/// double-double ; le suivre coûterait ×7 pour un avertissement.
fn fold_julia_tracked_by_default(ft: FractalType) -> bool {
    matches!(
        ft,
        FractalType::BurningShipJulia
            | FractalType::TricornJulia
            | FractalType::BuffaloJulia
            | FractalType::PerpendicularBurningShipJulia
    )
}

/// Familles à pliage Mandelbrot-like suivies par défaut en mode
/// [`StdCorrection::Budgeted`].
fn fold_mandelbrot_budgeted_by_default(ft: FractalType) -> bool {
    matches!(
        ft,
        FractalType::PerpendicularBurningShip
            | FractalType::BurningShip
            | FractalType::Buffalo
            | FractalType::Celtic
    )
}

/// Sonde du mode [`StdCorrection::Budgeted`], AVANT la frame : itère moins de
/// 1 % des pixels avec le traqueur et renvoie `true` si la part signalée
/// dépasse le DOUBLE du budget — la correction renoncerait, autant ne pas
/// payer le traqueur (+30 % sur un bord Burning Ship / Buffalo 720p). Entre le
/// budget et son double, la frame entière décide. Les valeurs f64 du noyau
/// sont les mêmes avec ou sans traqueur : la sonde ne change aucun pixel.
pub fn budgeted_probe_gives_up(params: &FractalParams, phase: &[Phase]) -> bool {
    use crate::fractal::bytecode::interp_batch::iterate_bytecode_f64_batch_tracked;
    let (w, h) = (params.width as usize, params.height as usize);
    let n = w * h;
    // Petite frame : l'échantillon ne serait ni représentatif ni rentable.
    if n < 8192 {
        return false;
    }
    let count = (n / 128).min(4096);
    let rot = params.transform_matrix();
    // Suite R2 (Roberts) : couverture régulière, sans alignement sur la grille.
    let points: Vec<Complex64> = (0..count)
        .map(|k| {
            let u = (0.5 + (k + 1) as f64 * 0.7548776662466927).fract() - 0.5;
            let v = (0.5 + (k + 1) as f64 * 0.5698402909980532).fract() - 0.5;
            let (dx, dy) = (u * params.span_x, v * params.span_y);
            let (dx, dy) = match rot {
                Some((a, b, c, d)) => (a * dx + b * dy, c * dx + d * dy),
                None => (dx, dy),
            };
            params.plane_transform.transform(Complex64::new(params.center_x + dx, params.center_y + dy))
        })
        .collect();
    let bad: usize = points
        .par_chunks(64)
        .map(|chunk| {
            let mut it = vec![0u32; chunk.len()];
            let mut z = vec![Complex64::new(0.0, 0.0); chunk.len()];
            let mut unreliable = vec![false; chunk.len()];
            iterate_bytecode_f64_batch_tracked(
                phase,
                chunk,
                params.seed,
                false,
                params.iteration_max,
                params.bailout,
                &mut it,
                &mut z,
                &mut unreliable,
                &[],
            );
            unreliable.iter().filter(|&&u| u).count()
        })
        .sum();
    let frac = bad as f64 / count as f64;
    let give_up = frac > 2.0 * FOLD_FLAG_BUDGET;
    if give_up {
        if perf_enabled() {
            eprintln!(
                "[RELIABILITY-STD] probe: {bad}/{count} flagged ({:.1} %) — over budget, f64 kept",
                100.0 * frac
            );
        }
        warn_budgeted_left((frac * n as f64) as usize, n, params);
    }
    give_up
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
    plan_for(params, phase, rel::reliability_mode(), std_scope())
}

fn plan_for(
    params: &FractalParams,
    phase: &[Phase],
    mode: ReliabilityMode,
    scope: StdScope,
) -> Option<(StdCorrection, bool)> {
    if !mode.tracks() || scope == StdScope::Off || !phases_trackable(phase) {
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
    // Hybride ou opcodes avec un pliage : comme les familles à pliage, bords
    // justes mais 6 à 18 s en 720p (1 à 2 s en f64) — budgétés.
    let hybrid = params.is_hybrid_formula();
    if hybrid && mandelbrot_like && scope != StdScope::All {
        let folds = |p: &Phase| p.ops.iter().any(|op| matches!(op, Op::AbsX | Op::AbsY));
        if phase.iter().any(folds) {
            return Some((StdCorrection::Budgeted, escalate));
        }
    }
    // Mandelbrot / Julia / Tricorn tournés ou dans un autre plan que Mu,
    // Multibrot entier, hybrides sans pliage : étages directs, puis GMP pur
    // sous plafond (DcGmpContext porte K, `direct_point` la transformation).
    if hybrid || matches!(
        params.fractal_type,
        FractalType::Mandelbrot
            | FractalType::Julia
            | FractalType::Tricorn
            | FractalType::Multibrot
            | FractalType::MultibrotJulia
    )
        || fold_julia_tracked_by_default(params.fractal_type)
        || scope == StdScope::All
    {
        return Some((StdCorrection::GmpCapped, escalate));
    }
    if fold_mandelbrot_budgeted_by_default(params.fractal_type) {
        // Vue profonde : la grille f64 ne sépare plus les pixels, renoncer
        // rendrait une image entièrement fausse.
        let correction = if deep_view(params) { StdCorrection::GmpCapped } else { StdCorrection::Budgeted };
        return Some((correction, escalate));
    }
    // Celtic Julia : 52 % du bord signalé sans compte faux en vue peu profonde
    // (option `all`) ; en vue profonde le f64 brut est faux partout.
    if params.fractal_type == FractalType::CelticJulia && deep_view(params) {
        return Some((StdCorrection::GmpCapped, escalate));
    }
    None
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
    correct_std_pixels_cached(params, correction, cancel, flagged, iterations, zs, None)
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
) -> Option<usize> {
    if flagged.is_empty() {
        return Some(0);
    }
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let t = std::time::Instant::now();
    let n_pixels = iterations.len();
    let quiet_over_budget = correction == StdCorrection::Budgeted;
    if quiet_over_budget && flagged.len() as f64 > FOLD_FLAG_BUDGET * n_pixels as f64 {
        if perf_enabled() {
            eprintln!(
                "[RELIABILITY-STD] flagged={} ({:.3} %) over the {:.0} % budget — f64 kept",
                flagged.len(),
                100.0 * flagged.len() as f64 / n_pixels.max(1) as f64,
                100.0 * FOLD_FLAG_BUDGET
            );
        }
        warn_budgeted_left(flagged.len(), n_pixels, params);
        return Some(0);
    }
    // Mode Budgeted : les pixels signalés restés au PLAFOND sont, sur ces
    // familles, des orbites bornées chaotiques (intérieur « hirsute ») que le
    // double-double ne garantit pas non plus — Perp. BS accueil 720p : 86 %
    // des signalés, ×3 sur le rendu pour 0 pixel garanti. Seuls les pixels
    // évadés sont tentés (meilleur effort, sans avertissement).
    let escaped_only: Vec<usize>;
    let flagged: &[usize] = if quiet_over_budget {
        let cap = params.iteration_max;
        escaped_only = flagged.iter().copied().filter(|&i| iterations[i] < cap).collect();
        &escaped_only
    } else {
        flagged
    };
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
            recompute_pixels_cpu(&orbit_params, &cache, flagged)
        }
        StdCorrection::GmpCapped | StdCorrection::Budgeted => {
            let ctx = GmpPointContext::new(params);
            // Étages DIRECTS d'abord — double-double (~10-15 ns/itération)
            // puis quad-double, contre ~150 en GMP pur : ils ne rendent que
            // des pixels garantis, le reste seul passe au GMP sous plafond.
            // Un pixel que les 476 b n'ont pas garanti ne l'est pas
            // davantage par le GMP à 256 b — il garde sa valeur f64.
            let mut gmp_useful = true;
            // Vue profonde hors de portée de tout étage direct : GMP pour
            // tous, sans budget (le f64 de repli serait faux partout).
            let mut gmp_only = deep_view(params);
            let (mut fixed, rest) = match direct_dd_phases(params, true) {
                Some(phase) => {
                    let fixed_point = direct_fixed_applies(params, &phase);
                    gmp_only &= !fixed_point && !direct_stage_fits(params, 212.0);
                    gmp_useful = !fixed_point || ctx.prec > 476;
                    direct_stages(params, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, flagged, cancel)
                }
                None => (Vec::new(), flagged.to_vec()),
            };
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            dd_fixed = fixed.len();
            let rest_iters: f64 = rest.iter().map(|&i| iterations[i] as f64).sum();
            let frame_iters: f64 = iterations.iter().map(|&n| n as f64).sum();
            // Budgeted : le plafond en PIXELS seulement — le budget de 5 % des
            // itérations y coûtait ×4 (Perp. BS accueil 720p : 1 056 pixels
            // évadés au-delà du dd, 1,25 s de GMP pour un rendu de 0,28 s).
            if rest.is_empty()
                || gmp_only
                || (gmp_useful
                    && rel::gmp_escalation_allowed(
                        rest.len(),
                        n_pixels,
                        rel::reliability_gmp_max_fraction(),
                    ))
                || (!quiet_over_budget && rest_iters <= STD_GMP_ITER_BUDGET * frame_iters)
            {
                fixed.extend(gmp_pixels(params, &ctx, cancel, &rest)?);
            } else if quiet_over_budget {
                warn_budgeted_left(rest.len(), n_pixels, params);
            } else {
                eprintln!(
                    "[RELIABILITY-STD] {} unreliable pixels ({:.2} %) left at their f64 value (type {:?}) — GMP recomputation over budget; set FRACTALL_RELIABILITY_GMP_MAX_FRACTION=1 to correct them all",
                    rest.len(),
                    100.0 * rest.len() as f64 / n_pixels.max(1) as f64,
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

/// Mode [`StdCorrection::Budgeted`] : des pixels signalés gardent leur valeur
/// f64. Le mode ne corrige rien de plus, mais il le DIT — une fois par
/// processus (la GUI rend des dizaines de passes), sur stderr. Jusqu'au
/// 2026-12-04 il se taisait : l'axe `types` du harness mesure 1,3 % de pixels
/// faux sur les vues d'accueil Buffalo / Burning Ship à 5000 itérations et
/// 83-86 % sur leurs bords ×4096, là où Barnsley (mode `GmpCapped`) avertit.
fn warn_budgeted_left(left: usize, n_pixels: usize, params: &FractalParams) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if left == 0 || WARNED.swap(true, Ordering::Relaxed) {
        return;
    }
    eprintln!(
        "[RELIABILITY-STD] {} unreliable pixels ({:.2} %) left at their f64 value (type {:?}) — over the correction budget of this family; set FRACTALL_RELIABILITY_STD=all to correct them (slower). Reported once.",
        left,
        100.0 * left as f64 / n_pixels.max(1) as f64,
        params.fractal_type
    );
}

/// Budget du GMP pur des familles sans perturbation : Σ itérations des pixels
/// signalés ≤ cette fraction des itérations de la frame (même valeur que
/// `FAMILY_GMP_ITER_BUDGET` en perturbation).
const STD_GMP_ITER_BUDGET: f64 = 0.05;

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

fn gmp_pixels(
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
