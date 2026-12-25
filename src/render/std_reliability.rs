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
    None
}

/// Vue où l'image f64 brute ne vaut plus rien (pixel < 1e-13, ~450 ulp de 1).
fn deep_view(params: &FractalParams) -> bool {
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
struct GmpPointContext {
    prec: u32,
    gmp_params: MpcParams,
    cx: Float,
    cy: Float,
    dc_ctx: DcGmpContext,
}

impl GmpPointContext {
    fn new(params: &FractalParams) -> Self {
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
mod tests {
    use super::*;
    use crate::fractal::bytecode::compile_formula;
    use crate::fractal::perturbation::direct_dd_pixels;
    use crate::fractal::default_params_for_type;

    fn phase(ty: FractalType) -> Vec<Phase> {
        compile_formula(ty, 2.0).unwrap().phases
    }

    /// E2E par le dispatcher unique : seahorse 1e10, 2500 it., rendu Auto
    /// (path f64 standard à cette taille de pixel) contre le GMP pur. Sans
    /// suivi le path standard rend ~8 % de pixels faux ; avec, au plus un
    /// résidu de quelques pixels.
    #[test]
    fn std_path_matches_gmp_on_a_chaotic_edge() {
        use crate::fractal::AlgorithmMode;
        let (w, h) = (96u32, 60u32);
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.center_x_hp = Some("-0.743643887037158704752191506114774".into());
        p.center_y_hp = Some("0.131825904205311970493132056385139".into());
        p.center_x = -0.743_643_887_037_158_7;
        p.center_y = 0.131_825_904_205_311_97;
        p.span_x = 4e-10;
        p.span_y = 4e-10 * h as f64 / w as f64;
        p.span_x_hp = None;
        p.span_y_hp = None;
        p.iteration_max = 2500;
        assert_eq!(
            crate::fractal::wisdom::select_algorithm(&p, crate::fractal::wisdom::Device::Cpu),
            crate::fractal::wisdom::Algorithm::StandardF64,
            "la scène doit passer par le path f64 standard"
        );
        let prod = crate::render::render_escape_time(&p);
        let mut g = p.clone();
        g.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
        let gmp = crate::render::render_escape_time(&g);
        // Référence sans correction : le noyau par lots nu.
        let phase = crate::fractal::bytecode::formula_for_params(&p).unwrap().phases;
        let pts: Vec<Complex64> = (0..(w * h) as usize)
            .map(|k| {
                let (i, j) = (k % w as usize, k / w as usize);
                Complex64::new(
                    p.center_x + ((i as f64 + 0.5) / w as f64 - 0.5) * p.span_x,
                    p.center_y + ((j as f64 + 0.5) / h as f64 - 0.5) * p.span_y,
                )
            })
            .collect();
        let mut raw = vec![0u32; pts.len()];
        let mut zs = vec![Complex64::new(0.0, 0.0); pts.len()];
        crate::fractal::bytecode::interp_batch::iterate_bytecode_f64_batch(
            &phase, &pts, p.seed, false, 2500, p.bailout, &mut raw, &mut zs,
        );
        let wrong = |a: &[u32]| a.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
        let before = wrong(&raw);
        let after = wrong(&prod.iterations);
        assert!(before * 100 > pts.len() * 3, "sans suivi : {before} pixels faux attendus en masse");
        assert!(after <= 3, "path standard corrigé : {after} pixels ≠ GMP (avant : {before})");
    }

    /// Bord PARABOLIQUE au plafond que choisit la sonde d'itérations
    /// (vallée des éléphants 1e7, 60 000 it.) : la borne dd des pixels
    /// corrigés ne s'emballe pas — l'orbite s'évade juste après le goulot —
    /// mais elle est comparable à |z|. Avant le test d'évasion relatif des
    /// vues peu profondes (`shallow_dd_escape_rel`) : 1,2 % de pixels faux
    /// contre GMP pur à 128×80, invisibles au plafond 2500.
    #[test]
    fn parabolic_edge_at_auto_cap_matches_gmp() {
        let (w, h) = (64u32, 40u32);
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.center_x_hp = Some("0.27631692275258796".into());
        p.center_y_hp = Some("0.0085".into());
        p.center_x = 0.276_316_922_752_587_96;
        p.center_y = 0.0085;
        p.span_x = 4e-7;
        p.span_y = 4e-7 * h as f64 / w as f64;
        p.span_x_hp = None;
        p.span_y_hp = None;
        p.iteration_max = 60_000;
        assert_eq!(
            crate::fractal::wisdom::select_algorithm(&p, crate::fractal::wisdom::Device::Cpu),
            crate::fractal::wisdom::Algorithm::StandardF64,
        );
        let prod = crate::render::render_escape_time(&p);
        let mut g = p.clone();
        g.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
        let gmp = crate::render::render_escape_time(&g);
        let wrong = prod.iterations.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
        // Anti-vacuité : la vue a bien un bord (ni tout évadé tôt, ni intérieur).
        let late = gmp.iterations.iter().filter(|&&n| n > 5_000).count();
        assert!(late * 20 > (w * h) as usize, "scène sans bord tardif ({late})");
        assert!(wrong * 500 <= (w * h) as usize, "{wrong} pixels ≠ GMP pur sur {}", w * h);
        // Même vue en perturbation FORCÉE (plein cadre) : ses pixels au-delà
        // du dd dépassaient les plafonds qd (1 %) et GMP (0,1 %) en fraction
        // de pixels et restaient faux (4,2 % à 256×160). Le qd direct sous
        // budget en itérations (`SHALLOW_QD_ITER_BUDGET`) les corrige.
        let mut f = p.clone();
        f.engine.algorithm_mode = crate::fractal::AlgorithmMode::Perturbation;
        let forced = crate::render::render_escape_time(&f);
        let wrong = forced.iterations.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
        assert!(wrong * 500 <= (w * h) as usize, "perturbation forcée : {wrong} pixels ≠ GMP pur");
    }

    /// Vue de l'axe `types` (zoom = 4/span_x, plafond figé).
    fn scene(ty: FractalType, cx: f64, cy: f64, zoom: f64, w: u32, h: u32, n: u32) -> FractalParams {
        let mut p = default_params_for_type(ty, w, h);
        p.center_x = cx;
        p.center_y = cy;
        p.center_x_hp = Some(format!("{cx:?}"));
        p.center_y_hp = Some(format!("{cy:?}"));
        p.span_x = 4.0 / zoom;
        p.span_y = p.span_x * h as f64 / w as f64;
        p.span_x_hp = None;
        p.span_y_hp = None;
        p.iteration_max = n;
        p
    }

    /// L'étage double-double DIRECT de la correction `GmpCapped` ne rend que
    /// des valeurs que le GMP pur confirme : sur des vues de bord de familles
    /// à PLIAGE (abs), Mandelbrot-like comme Julia, chaque pixel que le dd
    /// déclare fiable a le MÊME compte que le chemin tout-GMP. Au pli, la
    /// borne absolue reste valable (|abs(x+e) − abs(x)| ≤ |e|) : aucun test
    /// « |Re z| ≤ E » n'est nécessaire, et l'anti-vacuité vérifie que le dd
    /// garantit bien des pixels ET en refuse.
    #[test]
    fn direct_dd_stage_agrees_with_gmp_on_fold_families() {
        let cancel = AtomicBool::new(false);
        let cases = [
            (FractalType::PerpendicularBurningShipJulia, 0.321075439453125, -0.36871948242187497),
            (FractalType::BurningShipJulia, -0.476837158203125, -1.077777099609375),
            (FractalType::BurningShip, -0.857635498046875, -0.591802978515625),
            (FractalType::Celtic, -1.2645797729492188, -0.14105072021484374),
            (FractalType::Buffalo, -1.524261474609375, -0.731927490234375),
        ];
        let (mut total_ok, mut total_refused) = (0usize, 0usize);
        for (ty, cx, cy) in cases {
            let p = scene(ty, cx, cy, 4096.0, 24, 16, 1500);
            let phase = direct_dd_phases(&p, true).expect("phase dd");
            let ctx = GmpPointContext::new(&p);
            let all: Vec<usize> = (0..(24 * 16)).collect();
            let (dd, refused) = direct_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &all);
            let gmp = gmp_pixels(&p, &ctx, &cancel, &all).unwrap();
            for &(idx, it, z) in &dd {
                let (_, git, gz) = gmp[idx];
                assert_eq!(it, git, "{ty:?} pixel {idx} : dd {it} ≠ GMP {git}");
                // z final : garanti à la borne d'évasion du dd seulement
                // (E < max(E_MAX, 0,01·|z|)) — mesuré jusqu'à 1e-8 relatif
                // d'écart au GMP sur Celtic, invisible en couleur lissée.
                if it < p.iteration_max {
                    assert!((z - gz).norm() <= 0.01 * gz.norm(), "{ty:?} pixel {idx} : z {z} ≠ {gz}");
                }
            }
            total_ok += dd.len();
            total_refused += refused.len();
        }
        assert!(total_ok > 500 && total_refused > 50, "dd fiable {total_ok}, refusé {total_refused}");
    }

    /// Étage quad-double DIRECT : sur le bord parabolique des éléphants
    /// (1e7, 60 000 it.), les pixels que le double-double direct refuse sont
    /// en majorité garantis par le qd, et chaque pixel qd « fiable » a le
    /// MÊME compte que le GMP pur. Anti-vacuité : le dd refuse bien des
    /// pixels et le qd en garantit.
    #[test]
    fn direct_qd_stage_agrees_with_gmp_beyond_dd() {
        use crate::fractal::perturbation::direct_qd_pixels;
        let cancel = AtomicBool::new(false);
        let (w, h) = (40u32, 25u32);
        let p = scene(FractalType::Mandelbrot, 0.27631692275258796, 0.0085, 1e7, w, h, 60_000);
        let phase = direct_dd_phases(&p, true).expect("phase dd");
        let ctx = GmpPointContext::new(&p);
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        let (_, refused) = direct_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &all);
        let (qd, rest) = direct_qd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused);
        let gmp = gmp_pixels(&p, &ctx, &cancel, &qd.iter().map(|f| f.0).collect::<Vec<_>>()).unwrap();
        for (&(idx, it, _), &(gidx, git, _)) in qd.iter().zip(&gmp) {
            assert_eq!(idx, gidx);
            assert_eq!(it, git, "pixel {idx} : qd {it} ≠ GMP {git}");
        }
        assert!(refused.len() >= 20, "dd refusés : {}", refused.len());
        assert!(qd.len() * 2 > refused.len(), "qd garantis {} sur {} (reste {})", qd.len(), refused.len(), rest.len());
    }

    /// Étage triple-double DIRECT, même scène : chaque pixel que le td
    /// garantit a le MÊME compte que le quad-double et que le GMP pur, et la
    /// chaîne td → qd rend les mêmes comptes que le qd seul. Anti-vacuité :
    /// le td garantit la majorité des pixels que le qd garantit.
    #[test]
    fn direct_td_stage_agrees_with_qd_and_gmp_beyond_dd() {
        use crate::fractal::perturbation::{direct_beyond_dd_pixels, direct_qd_pixels, direct_td_pixels};
        let cancel = AtomicBool::new(false);
        let (w, h) = (40u32, 25u32);
        let p = scene(FractalType::Mandelbrot, 0.27631692275258796, 0.0085, 1e7, w, h, 60_000);
        let phase = direct_dd_phases(&p, true).expect("phase dd");
        let ctx = GmpPointContext::new(&p);
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        let (_, refused) = direct_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &all);
        let (td, _) = direct_td_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused);
        let (qd, _) = direct_qd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused);
        let qd_of: std::collections::HashMap<usize, u32> = qd.iter().map(|f| (f.0, f.1)).collect();
        let gmp = gmp_pixels(&p, &ctx, &cancel, &td.iter().map(|f| f.0).collect::<Vec<_>>()).unwrap();
        let mut both = 0;
        for (&(idx, it, _), &(gidx, git, _)) in td.iter().zip(&gmp) {
            assert_eq!(idx, gidx);
            assert_eq!(it, git, "pixel {idx} : td {it} ≠ GMP {git}");
            if let Some(&q) = qd_of.get(&idx) {
                assert_eq!(it, q, "pixel {idx} : td {it} ≠ qd {q}");
                both += 1;
            }
        }
        // Chaîne td → qd == qd seul, pixel pour pixel.
        let (chain, chain_rest, _, _) = direct_beyond_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused, &AtomicBool::new(false));
        let chain_of: std::collections::HashMap<usize, u32> = chain.iter().map(|f| (f.0, f.1)).collect();
        for (idx, q) in &qd_of {
            assert_eq!(chain_of.get(idx), Some(q), "pixel {idx} : chaîne td→qd ≠ qd seul");
        }
        assert!(chain_rest.iter().all(|i| !qd_of.contains_key(i)));
        assert!(refused.len() >= 20, "dd refusés : {}", refused.len());
        assert!(both * 2 > qd.len(), "td garantit {both} des {} pixels du qd", qd.len());
    }

    /// La référence de la correction du path standard passe par le cache
    /// d'orbite du dispatcher : rangée au premier rendu, RELUE (même `Arc`)
    /// par un second rendu de la même vue à plafond ≤, sortie identique au
    /// bit près à celle d'un rendu sans cache.
    #[test]
    fn std_correction_reference_goes_through_the_orbit_cache() {
        use crate::render::{render_request, RenderRequest};
        let (w, h) = (48u32, 30u32);
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.center_x_hp = Some("-0.743643887037158704752191506114774".into());
        p.center_y_hp = Some("0.131825904205311970493132056385139".into());
        p.center_x = -0.743_643_887_037_158_7;
        p.center_y = 0.131_825_904_205_311_97;
        p.span_x = 4e-10;
        p.span_y = 4e-10 * h as f64 / w as f64;
        p.span_x_hp = None;
        p.span_y_hp = None;
        p.iteration_max = 2500;
        let cancel = Arc::new(AtomicBool::new(false));
        let mut cache = None;
        let first = render_request(RenderRequest::new(&p, &cancel), &mut cache).unwrap();
        let stored = cache.clone().expect("référence de correction rangée dans le cache");
        let mut q = p.clone();
        q.iteration_max = 2000;
        let second = render_request(RenderRequest::new(&q, &cancel), &mut cache).unwrap();
        assert!(Arc::ptr_eq(&stored, cache.as_ref().unwrap()), "référence relue");
        let fresh = crate::render::render_escape_time(&q);
        assert_eq!(second.iterations, fresh.iterations);
        assert_eq!(first.iterations, crate::render::render_escape_time(&p).iterations);
    }

    /// Perp. Burning Ship Julia, bord ×4096 de l'axe `types` : 9 pixels ≠ GMP
    /// pur (0,35 %, juge convergé) avant le suivi par défaut des variantes
    /// Julia à pliage ; 0 après — corrigés par le double-double direct.
    #[test]
    fn perp_burning_ship_julia_edge_matches_gmp() {
        let p = scene(
            FractalType::PerpendicularBurningShipJulia,
            0.321075439453125,
            -0.36871948242187497,
            4096.0,
            64,
            40,
            5000,
        );
        let prod = crate::render::render_escape_time(&p);
        let mut g = p.clone();
        g.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
        let gmp = crate::render::render_escape_time(&g);
        let wrong = prod.iterations.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
        assert_eq!(wrong, 0, "{wrong} pixels ≠ GMP pur");
    }

    #[test]
    fn scope_parsing() {
        assert_eq!(parse_scope(None), StdScope::MandelbrotJulia);
        assert_eq!(parse_scope(Some("0")), StdScope::Off);
        assert_eq!(parse_scope(Some(" ALL ")), StdScope::All);
        assert_eq!(parse_scope(Some("1")), StdScope::MandelbrotJulia);
    }

    /// Bords ×1e5 des Multibrot entiers, des plans ≠ Mu et des formules à
    /// rotation ou à plusieurs phases sans pliage : aucun pixel faux
    /// contre le GMP 1024 b. Sans suivi (jusqu'au 2026-12-25), 3 à 14 % des
    /// pixels étaient faux, sans avertissement.
    #[test]
    fn plane_multibrot_and_hybrid_edges_match_gmp() {
        let cancel = Arc::new(AtomicBool::new(false));
        let (w, h) = (96u32, 60u32);
        let p3 = |power: f64, x: f64, y: f64| {
            let mut p = default_params_for_type(FractalType::Multibrot, w, h);
            p.formula.multibrot_power = power;
            (p.center_x, p.center_y) = (x, y);
            p
        };
        let pl = |plane: PlaneTransform, x: f64, y: f64| {
            let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
            p.plane_transform = plane;
            (p.center_x, p.center_y) = (x, y);
            p
        };
        let op = |text: &str, x: f64, y: f64| {
            let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
            p.formula.hybrid_opcodes = Some(text.to_string());
            (p.center_x, p.center_y) = (x, y);
            p
        };
        for mut p in [
            op("sqr rot{30} add", 0.104557, 0.676905),
            op("sqr add sqr rot{20} add store sqr mul add", 0.402095, -0.223216),
            p3(3.0, 0.540981, -0.346966),
            p3(4.0, -1.119216, -0.009057),
            p3(5.0, 0.283814, 0.697299),
            pl(PlaneTransform::Inversion, -1.251792, 0.482201),
            pl(PlaneTransform::Lambda, 0.910610, -0.016860),
            pl(PlaneTransform::InversionLambda, -0.173557, 0.248458),
            pl(PlaneTransform::InversionLambdaMinus1, -0.601898, -0.131057),
            pl(PlaneTransform::InversionSpecial, 0.190913, 0.595610),
        ] {
            p.iteration_max = 2000;
            p.span_x = 4e-5;
            p.span_y = p.span_x * h as f64 / w as f64;
            (p.center_x_hp, p.center_y_hp, p.span_x_hp, p.span_y_hp) = (None, None, None, None);
            let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut None)
                .unwrap();
            let mut q = p.clone();
            q.engine.precision_bits = 1024;
            let all: Vec<usize> = (0..(w * h) as usize).collect();
            let gmp = gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap();
            let wrong = gmp.iter().filter(|g| out.iterations[g.0] != g.1).count();
            let label = format!("{:?} d={} {:?}", p.fractal_type, p.formula.multibrot_power, p.plane_transform);
            let distinct = gmp.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
            println!("{label}: {wrong} wrong, {distinct} distinct");
            assert!(distinct > 100, "{label} : vue sans structure");
            assert_eq!(wrong, 0, "{label}");
        }
    }

    /// Vues profondes des types sans perturbation (1e20 : la grille f64 ne
    /// sépare plus les pixels). Jusqu'au 2026-12-25, Celtic, Buffalo et
    /// Perp. BS y rendaient l'image f64 brute, fausse sur 85 à 100 % des pixels.
    #[test]
    fn deep_views_without_perturbation_match_gmp() {
        use FractalType::*;
        let cancel = Arc::new(AtomicBool::new(false));
        let (w, h) = (96u32, 60u32);
        for (ty, plane, x, y) in [
            (Celtic, PlaneTransform::Mu, "-1.411822551461201868580208332", "-0.001409857768102767851874999998"),
            (Buffalo, PlaneTransform::Mu, "-1.328821474242731148404791666", "-0.9180134680134680134681249997"),
            (PerpendicularBurningShip, PlaneTransform::Mu, "-0.6695062114130551154456250001", "-0.7160136915637293055131249999"),
            (Mandelbrot, PlaneTransform::InversionLambda, "1.172875843535932835201458332", "-0.2311318505260947392602083332"),
        ] {
            let mut p = default_params_for_type(ty, w, h);
            let view = crate::fractal::ViewHp::from_center_and_zoom(x, y, "1e20", w, h, 256).unwrap();
            view.write_to_params(&mut p);
            p.plane_transform = plane;
            p.iteration_max = 1000;
            assert!(std_certifies_deep_view(&p), "{ty:?}");
            assert_eq!(
                crate::fractal::wisdom::plan(&p).algorithm,
                crate::fractal::wisdom::Algorithm::StandardF64,
                "{ty:?} : plan annoncé"
            );
            let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut None)
                .unwrap();
            let all: Vec<usize> = (0..(w * h) as usize).collect();
            let judge = |bits: u32| {
                let mut q = p.clone();
                q.engine.precision_bits = bits;
                gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap()
            };
            let (a, b) = (judge(512), judge(1024));
            let decided = a.iter().zip(&b).filter(|(a, b)| a.1 == b.1);
            let (mut n, mut wrong) = (0, 0);
            for (g, _) in decided {
                n += 1;
                wrong += (out.iterations[g.0] != g.1) as usize;
            }
            let distinct = a.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
            println!("{ty:?} {plane:?} : {wrong} faux / {n}, {distinct} comptes");
            assert!(distinct > 100 && n > 4500 && wrong == 0, "{ty:?} {plane:?} : {wrong} faux");
        }
    }

    /// Julia en perturbation : les pixels signalés dépassent ici le budget GMP ;
    /// les étages directs doivent passer avant lui (17 pixels faux sinon). Le
    /// pixel toléré n'est pas signalé par le traqueur f64 (marge à l'évasion).
    #[test]
    fn family_correction_runs_direct_stages_before_the_gmp_budget() {
        let cancel = Arc::new(AtomicBool::new(false));
        let (w, h) = (96u32, 60u32);
        let mut p = default_params_for_type(FractalType::Julia, w, h);
        p.seed = Complex64::new(-1.25, 0.02);
        let (x, y) = ("-1.71118697468764434729377554471073", "0.00512381707668770670608693402381");
        crate::fractal::ViewHp::from_center_and_zoom(x, y, "1e14", w, h, 256)
            .unwrap()
            .write_to_params(&mut p);
        p.iteration_max = 2000;
        assert_eq!(
            crate::fractal::wisdom::plan(&p).algorithm,
            crate::fractal::wisdom::Algorithm::Perturbation
        );
        let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut None)
            .unwrap();
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        let mut q = p.clone();
        q.engine.precision_bits = 1024;
        let judge = gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap();
        let wrong = judge.iter().filter(|g| out.iterations[g.0] != g.1).count();
        let distinct = judge.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
        assert!(distinct > 500 && wrong <= 1, "{wrong} pixels faux, {distinct} comptes");
    }

    /// Hybride à pliage : budgété, et vue d'accueil juste.
    #[test]
    fn folding_hybrid_is_budgeted_and_its_home_view_matches_gmp() {
        let (w, h) = (96u32, 60u32);
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
        p.iteration_max = 2000;
        let phases = crate::fractal::bytecode::hybrid_formula(&p).unwrap().phases;
        let plan = |scope| plan_for(&p, &phases, ReliabilityMode::Escalate, scope);
        assert_eq!(plan(StdScope::MandelbrotJulia), Some((StdCorrection::Budgeted, true)));
        assert_eq!(plan(StdScope::All), Some((StdCorrection::GmpCapped, true)));
        let cancel = Arc::new(AtomicBool::new(false));
        let render = |p: &FractalParams| {
            crate::render::render_request(crate::render::RenderRequest::new(p, &cancel), &mut None).unwrap()
        };
        let out = render(&p);
        // Juge : le GMP demandé par l'utilisateur cycle bien les phases.
        let mut q = p.clone();
        q.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
        q.engine.precision_bits = 1024;
        let judge = render(&q);
        let wrong = (0..(w * h) as usize).filter(|&i| out.iterations[i] != judge.iterations[i]).count();
        println!("hybride accueil : {wrong} faux");
        assert!(wrong <= 2, "{wrong} faux");
    }

    /// Vues d'accueil des familles à pliage par le dispatcher de production :
    /// parmi les évadés tardifs que le GMP décide (256 b == 512 b), la
    /// correction par défaut élimine au moins les deux tiers des comptes faux.
    #[test]
    fn fold_home_views_match_gmp_by_default() {
        let cancel = Arc::new(AtomicBool::new(false));
        let (w, h) = (96u32, 60u32);
        for ty in [FractalType::BurningShip, FractalType::Buffalo, FractalType::Celtic] {
            let mut p = default_params_for_type(ty, w, h);
            p.iteration_max = 2500;
            let out = crate::render::render_request(
                crate::render::RenderRequest::new(&p, &cancel),
                &mut None,
            )
            .unwrap();
            // Référence : même noyau sans traqueur.
            let n = (w * h) as usize;
            let points: Vec<Complex64> = (0..n)
                .map(|k| {
                    let (i, j) = (k % w as usize, k / w as usize);
                    Complex64::new(
                        p.center_x + ((i as f64 + 0.5) / w as f64 - 0.5) * p.span_x,
                        p.center_y + ((j as f64 + 0.5) / h as f64 - 0.5) * p.span_y,
                    )
                })
                .collect();
            let mut raw = vec![0u32; n];
            let mut z = vec![Complex64::new(0.0, 0.0); n];
            crate::fractal::bytecode::interp_batch::iterate_bytecode_f64_batch(
                &phase(ty), &points, p.seed, false, p.iteration_max, p.bailout, &mut raw, &mut z,
            );
            // Seuls les pixels touchés par la correction peuvent différer du
            // f64 : le GMP les juge, avec les évadés tardifs (là où sont les faux).
            let judged: Vec<usize> =
                (0..n).filter(|&k| raw[k] < p.iteration_max && raw[k] > 60).collect();
            let gmp = |bits: u32| {
                let mut q = p.clone();
                q.engine.precision_bits = bits;
                gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &judged).unwrap()
            };
            let (a, b) = (gmp(256), gmp(512));
            let (mut decided, mut wrong, mut wrong_raw) = (0, 0, 0);
            for (x, y) in a.iter().zip(&b) {
                if x.1 == y.1 && x.1 < p.iteration_max {
                    decided += 1;
                    wrong += usize::from(out.iterations[x.0] != x.1);
                    wrong_raw += usize::from(raw[x.0] != x.1);
                }
            }
            println!("{ty:?}: {wrong_raw} -> {wrong} wrong of {decided} decided");
            assert!(wrong_raw >= 10, "{ty:?} : la vue n'exerce plus la correction");
            assert!(wrong * 3 <= wrong_raw, "{ty:?} : {wrong_raw} → {wrong} pixels faux");
        }
    }

    #[test]
    fn budgeted_probe_gives_up_only_on_edges() {
        for (ty, cx, cy) in [
            (FractalType::BurningShip, -0.857635498046875, -0.591802978515625),
            (FractalType::Buffalo, -1.524261474609375, -0.731927490234375),
            (FractalType::Celtic, -1.2645797729492188, -0.14105072021484374),
            (FractalType::PerpendicularBurningShip, -0.756500244140625, -0.556121826171875),
        ] {
            let mut p = default_params_for_type(ty, 160, 100);
            p.iteration_max = 5000;
            assert!(!budgeted_probe_gives_up(&p, &phase(ty)), "{ty:?} accueil");
            let edge = scene(ty, cx, cy, 4096.0, 160, 100, 5000);
            assert!(budgeted_probe_gives_up(&edge, &phase(ty)), "{ty:?} bord");
        }
    }

    #[test]
    fn tracking_plan_routes_families() {
        let esc = ReliabilityMode::Escalate;
        let m = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        let mp = phase(FractalType::Mandelbrot);
        assert_eq!(
            plan_for(&m, &mp, esc, StdScope::MandelbrotJulia),
            Some((StdCorrection::Perturbation, true))
        );
        assert_eq!(plan_for(&m, &mp, esc, StdScope::Off), None);
        assert_eq!(plan_for(&m, &mp, ReliabilityMode::Off, StdScope::All), None);
        assert_eq!(
            plan_for(&m, &mp, ReliabilityMode::Observe, StdScope::MandelbrotJulia),
            Some((StdCorrection::Perturbation, false))
        );
        // Rotation : la perturbation par pixel ne porte pas K → GMP.
        let mut r = m.clone();
        r.rotation = 30.0;
        assert_eq!(
            plan_for(&r, &mp, esc, StdScope::MandelbrotJulia),
            Some((StdCorrection::GmpCapped, true))
        );
        // Graine non nulle : non suivie. Autre plan que Mu : étages directs.
        let mut s = m.clone();
        s.seed = Complex64::new(0.1, 0.0);
        assert_eq!(plan_for(&s, &mp, esc, StdScope::All), None);
        let mut pl = m.clone();
        pl.plane_transform = PlaneTransform::Inversion;
        assert_eq!(
            plan_for(&pl, &mp, esc, StdScope::MandelbrotJulia),
            Some((StdCorrection::GmpCapped, true))
        );
        // Burning Ship : budgété par défaut, GMP sous plafond en `all`.
        let bs = default_params_for_type(FractalType::BurningShip, 64, 64);
        let bp = phase(FractalType::BurningShip);
        assert_eq!(
            plan_for(&bs, &bp, esc, StdScope::MandelbrotJulia),
            Some((StdCorrection::Budgeted, true))
        );
        assert_eq!(
            plan_for(&bs, &bp, esc, StdScope::All),
            Some((StdCorrection::GmpCapped, true))
        );
        // Variantes Julia à pliage : par défaut (dd puis GMP sous plafond),
        // sauf Celtic Julia (intérieur chaotique) — opt-in `all`.
        for ty in [
            FractalType::BurningShipJulia,
            FractalType::TricornJulia,
            FractalType::BuffaloJulia,
            FractalType::PerpendicularBurningShipJulia,
        ] {
            let q = default_params_for_type(ty, 64, 64);
            assert_eq!(
                plan_for(&q, &phase(ty), esc, StdScope::MandelbrotJulia),
                Some((StdCorrection::GmpCapped, true)),
                "{ty:?}"
            );
        }
        let cj = default_params_for_type(FractalType::CelticJulia, 64, 64);
        let cjp = phase(FractalType::CelticJulia);
        assert_eq!(plan_for(&cj, &cjp, esc, StdScope::MandelbrotJulia), None);
        assert_eq!(
            plan_for(&cj, &cjp, esc, StdScope::All),
            Some((StdCorrection::GmpCapped, true))
        );
        // Perp. BS : budgété par défaut, GMP sous plafond en `all`.
        let pb = default_params_for_type(FractalType::PerpendicularBurningShip, 64, 64);
        let pbp = phase(FractalType::PerpendicularBurningShip);
        assert_eq!(
            plan_for(&pb, &pbp, esc, StdScope::MandelbrotJulia),
            Some((StdCorrection::Budgeted, true))
        );
        assert_eq!(
            plan_for(&pb, &pbp, esc, StdScope::All),
            Some((StdCorrection::GmpCapped, true))
        );
        // Julia : perturbation.
        let j = default_params_for_type(FractalType::Julia, 64, 64);
        assert_eq!(
            plan_for(&j, &mp, esc, StdScope::MandelbrotJulia),
            Some((StdCorrection::Perturbation, true))
        );
    }
}
