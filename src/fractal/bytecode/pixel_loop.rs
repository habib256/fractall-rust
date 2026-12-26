//! Pixel loop perturbation F3-pur avec BLA mat2 unifiée.
//!
//! Mirror direct de `hybrid_render` de Fraktaler-3 (cf.
//! `docs/fraktaler-3-analysis.md` §3). Architecture :
//! 1. BLA lookup : `bla.lookup(m, |δ|²)`. Si trouvé : `δ := A·δ + B·dc`,
//!    skip `l` itérations.
//! 2. Sinon : pas perturbation via la forme delta de l'opcode.
//! 3. Check rebasing F3 strict : `|Z[m+1] + δ|² < |δ|²` OR fin d'orbite
//!    → reseat `δ := Z[m+1] + δ`, `m := 0`.
//!
//! Pas de glitch detection (Pauldelbrot). Pas de secondary refs. C'est
//! l'objectif F3 : remplacer toute la machinerie glitch par le rebasing
//! proactif.
//!
//! Limitations actuelles (incrémental) :
//! - Mandelbrot uniquement pour le pas perturbation (formule
//!   `δ' = 2·Z·δ + δ² + dc` hardcodée). Les autres types appellent le
//!   path existant via fallback. Extension à BS/Tricorn/Celtic/Multibrot
//!   = chantier suivant (utilise la forme delta du bytecode).
//! - f64 path (pas de ComplexExp pour très deep zoom).
//! - Mono-phase seulement (la `BlaTableUnified` est passée seule, pas
//!   `Vec<BlaTableUnified>`).

use num_complex::Complex64;

use super::bla_dual::BlaTableUnified;
use super::reliability::{NoObserve, ShadowTracker, StepObserver};
use super::delta_form::DeltaState;
use crate::fractal::perturbation::delta::diffabs;
use super::{Formula, Phase};
use crate::fractal::orbit_traps::{OrbitData, OrbitTrapType};
use crate::fractal::perturbation::counter::PixelCounter;
use crate::fractal::perturbation::orbit::ReferenceOrbit;
use crate::fractal::FractalParams;

/// Bornes communes aux boucles pixel perturbées. Le type évite d'intervertir
/// les quatre scalaires positionnels entre les backends f64/exp/dd.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelLoopLimits {
    pub iteration_max: u32,
    pub bailout: f64,
    pub max_perturb_iterations: u32,
    pub max_bla_steps: u32,
}

impl PixelLoopLimits {
    pub const fn uncapped(iteration_max: u32, bailout: f64) -> Self {
        Self {
            iteration_max,
            bailout,
            max_perturb_iterations: 0,
            max_bla_steps: 0,
        }
    }
}

impl From<&FractalParams> for PixelLoopLimits {
    fn from(params: &FractalParams) -> Self {
        Self {
            iteration_max: params.iteration_max,
            bailout: params.bailout,
            max_perturb_iterations: params.perturbation.max_perturb_iterations,
            max_bla_steps: params.perturbation.max_bla_steps,
        }
    }
}

/// Résultat d'un pixel via le pixel loop unifié.
pub struct UnifiedPixelResult {
    pub iteration: u32,
    pub z_final: Complex64,
    /// Nombre de rebases effectués (utile pour stats/debug).
    pub rebase_count: u32,
    /// Nombre de pas BLA appliqués (utile pour stats/debug).
    pub bla_steps: u32,
    /// Orbit data (uniquement si demandé via param). Stocke les z_abs
    /// traversés pour le calcul de orbit traps (distance min à un point/
    /// ligne/croix/cercle).
    pub orbit: Option<OrbitData>,
    /// Distance estimate à la frontière du set (formule 2|z|·ln|z|/|dz|).
    /// `None` si non demandé ou pixel intérieur.
    pub distance: Option<f64>,
    /// `true` si le pixel est détecté comme intérieur (|dz| < threshold à
    /// `iter_max`). Encoder éventuellement via signe z.im pour le pipeline
    /// coloring (cf. convention legacy).
    pub is_interior: bool,
    /// `true` si la boucle a quitté parce que l'orbite référence s'est
    /// épuisée avant `iteration_max` (centre escape-time, non-périodique).
    /// L'iteration count retourné est non fiable : le caller doit
    /// re-rendre via `iterate_pixel_gmp` (per-pixel GMP) pour obtenir le
    /// vrai iter d'évasion, sinon tous les pixels se collent à `ref_len`
    /// (cf. e113.toml uniforme avant ce flag).
    pub ref_exhausted: bool,
}

/// Options pour le pixel loop unifié (dual-numbers features).
#[derive(Clone, Copy, Debug, Default)]
pub struct UnifiedOptions {
    pub orbit_trap: Option<OrbitTrapType>,
    pub enable_distance: bool,
    pub enable_interior: bool,
    pub interior_threshold: f64,
    /// `true` si Julia-like : ddelta init=1, dc=0, distance factor=1.
    /// `false` si Mandelbrot-like : ddelta init=0, dc≠0, distance factor=2.
    pub is_julia: bool,
}

/// Pixel loop unifié pour TOUS les types escape-time supportés par le bytecode :
/// BLA mat2 + interpréteur delta-form + rebasing F3.
///
/// Généralise `iterate_pixel_unified_mandelbrot` à tous les types via
/// `DeltaState::step` qui propage (Z, δ) selon la règle de chaîne propre
/// à chaque opcode.
///
/// - `ref_orbit` : orbite référence (f64 path).
/// - `bla` : table BLA unifiée pour la phase.
/// - `formula` : compile_formula(type, multibrot_power) — défini la phase
///   appliquée à chaque itération.
/// - `c_ref` : constante ajoutée à la reference (cref pour Mandelbrot-like,
///   seed pour Julia-like).
/// - `dc` : offset = c_pixel - c_ref.
pub fn iterate_pixel_unified(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    formula: &Formula,
    c_ref: Complex64,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    iterate_pixel_unified_with_options(
        ref_orbit,
        bla,
        formula,
        c_ref,
        dc,
        delta_initial,
        limits,
        None,
    )
}

/// Variante avec orbit_trap_type optionnel. Quand `Some`, désactive la BLA
/// (pour tracker chaque z_abs individuel) et construit un `OrbitData` qu'on
/// retourne dans le résultat. Hook pour `OutColoringMode::OrbitTraps` et
/// `Wings` qui ont besoin de l'orbite complète.
pub fn iterate_pixel_unified_with_options(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    formula: &Formula,
    c_ref: Complex64,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    orbit_trap_type: Option<OrbitTrapType>,
) -> UnifiedPixelResult {
    iterate_pixel_unified_full(
        ref_orbit,
        bla,
        formula,
        c_ref,
        dc,
        delta_initial,
        limits,
        UnifiedOptions {
            orbit_trap: orbit_trap_type,
            ..Default::default()
        },
    )
}

/// Version complète avec toutes les options dual-numbers (distance,
/// interior, orbit_traps). Propage `ddelta = ∂δ/∂dc` à travers la boucle
/// pour permettre :
/// - Distance estimation : `d = factor·|z|·ln|z|/|dz|` à l'évasion
/// - Interior detection : `|dz| < threshold` à `iter_max`
///
/// Le caller doit fournir `options.is_julia` correctement (Julia-like
/// utilise ddelta init = 1 et Add n'incrémente pas ddelta ; Mandelbrot-like
/// utilise ddelta init = 0 et Add fait ddelta += 1).
pub fn iterate_pixel_unified_full(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    formula: &Formula,
    c_ref: Complex64,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    options: UnifiedOptions,
) -> UnifiedPixelResult {
    let PixelLoopLimits {
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
    } = limits;
    // Mono-phase : path optimisé direct.
    if formula.phases.len() == 1 {
        return iterate_pixel_unified_single_phase(
            ref_orbit,
            bla,
            &formula.phases[0],
            c_ref,
            dc,
            delta_initial,
            limits,
            options,
        );
    }
    // Multi-phase : cycle de phases via les réfs par phase de l'orbite
    // (`hybrid_phase_refs`, jalon 5a). PAS de BLA à ce niveau (`&[]`) : la
    // table `bla` reçue est mono-phase, inapplicable au mélange — le path
    // production (delta.rs) appelle DIRECTEMENT
    // `iterate_pixel_unified_multi_phase` avec les tables CYCLÉES par phase
    // (jalon 5b, `entry.tables`).
    let _ = bla;
    iterate_pixel_unified_multi_phase(
        ref_orbit,
        &[],
        formula,
        c_ref,
        dc,
        delta_initial,
        PixelLoopLimits {
            iteration_max,
            bailout,
            max_perturb_iterations,
            max_bla_steps,
        },
    )
}

/// Multi-phase mono-orbit. Conservé pour Vec<Phase> ; cycle l'index de
/// phase à chaque itération via le compteur n (pas via la position dans
/// la formule, pour rester cohérent quand un BLA step saute `l` itérations).
/// Boucle perturbation multi-phase (hybrides G4). `tables` = BLA PAR PHASE
/// (jalon 5b, F3 `hybrid_blas` : `tables[p]` bâtie CYCLÉE sur `refs[p]`) —
/// la BLA n'est active que si `tables.len() == n_phases` (les callers sans
/// tables par phase passent `&[]` → pas directs purs, comportement jalon 5a).
pub fn iterate_pixel_unified_multi_phase(
    ref_orbit: &ReferenceOrbit,
    tables: &[BlaTableUnified],
    formula: &Formula,
    c_ref: Complex64,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    multi_phase_loop(ref_orbit, tables, formula, c_ref, dc, delta_initial, limits, &[], &mut NoObserve)
}

/// [`iterate_pixel_unified_multi_phase`] avec le traqueur de fiabilité (même
/// résultat au bit près). `None` si une phase n'a pas de borne connue.
pub fn iterate_pixel_unified_multi_phase_tracked(
    ref_orbit: &ReferenceOrbit,
    tables: &[BlaTableUnified],
    formula: &Formula,
    c_ref: Complex64,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    bla_epsilon: f64,
) -> Option<(UnifiedPixelResult, ShadowTracker)> {
    // Appelé par pixel : pas d'allocation pour les formules usuelles.
    let mut few = [super::interp_batch::PhaseShape::SQUARE; 8];
    let many: Vec<_>;
    let shapes = if formula.phases.len() <= few.len() {
        for (s, p) in few.iter_mut().zip(&formula.phases) {
            *s = super::interp_batch::phase_shape(p)?;
        }
        &few[..formula.phases.len()]
    } else {
        many = formula.phases.iter().map(super::interp_batch::phase_shape).collect::<Option<_>>()?;
        &many[..]
    };
    let mut tracker = ShadowTracker::new(dc, bla_epsilon);
    let r = multi_phase_loop(
        ref_orbit, tables, formula, c_ref, dc, delta_initial, limits, shapes, &mut tracker,
    );
    Some((r, tracker))
}

#[allow(clippy::too_many_arguments)]
fn multi_phase_loop<O: StepObserver>(
    ref_orbit: &ReferenceOrbit,
    tables: &[BlaTableUnified],
    formula: &Formula,
    c_ref: Complex64,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    shapes: &[super::interp_batch::PhaseShape],
    obs: &mut O,
) -> UnifiedPixelResult {
    let PixelLoopLimits {
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
    } = limits;
    let bailout_sqr = bailout * bailout;
    let ref_len = ref_orbit.z_ref_f64.len();
    if ref_len < 2 {
        return UnifiedPixelResult {
            iteration: 0,
            z_final: Complex64::new(0.0, 0.0),
            rebase_count: 0,
            bla_steps: 0,
            orbit: None,
            distance: None,
            is_interior: false,
            ref_exhausted: false,
        };
    }
    let n_phases = formula.phases.len();
    // G4 jalon 5 : références PAR PHASE (F3 `hybrid_references`). `refs(p)` =
    // orbite itérée avec `phases[(p+i) % N]`. Invariant de la boucle (F3
    // `hybrid.cc:266-341`) : `(phase + m) ≡ n (mod N)` — le pas pixel
    // `phases[n % N]` correspond TOUJOURS au pas de référence `Z[m]→Z[m+1]`.
    // Chaque rebase (norme OU bout de réf) fait `phase := (phase + m) % N`
    // AVANT `m := 0`, préservant l'invariant. Sans ça, tout rebase avec
    // `n % N ≠ 0` désynchronise → garbage (prouvé [M,BS] @3e10 uniforme).
    let refs = |p: usize| -> &ReferenceOrbit {
        if p == 0 {
            ref_orbit
        } else {
            &ref_orbit.hybrid_phase_refs[p - 1]
        }
    };
    // BLA par phase (jalon 5b) : active seulement avec une table par phase.
    let use_bla = tables.len() == n_phases;
    // Fast-path Mandelbrot inline (jalon 5g) : bitmask des phases [Sqr, Add],
    // steppées `δ' = 2·Z·δ + δ² + dc` sans DeltaState ni dispatch opcode
    // (mêmes opérandes/ordre que DeltaState Sqr+Add → bit-identique). Bitmask
    // (pas de Vec : la fonction est appelée PAR PIXEL) ; > 64 phases → tout
    // passe par l'interpréteur générique.
    let mb_mask: u64 = if n_phases <= 64 {
        formula
            .phases
            .iter()
            .enumerate()
            .fold(0u64, |acc, (i, ph)| {
                let is_mb = ph.ops.len() == 2
                    && matches!(ph.ops[0], super::Op::Sqr)
                    && matches!(ph.ops[1], super::Op::Add);
                if is_mb {
                    acc | (1u64 << i)
                } else {
                    acc
                }
            })
    } else {
        0
    };
    let mut guard = ObsGuard { local: *obs, out: obs };
    let obs = &mut guard.local;
    let mut delta = delta_initial;
    let mut c = PixelCounter::new();
    let mut phase: usize = 0;
    let mut rebase_count = 0u32;
    let mut bla_steps = 0u32;
    let mut iters_ptb = 0u32;

    // Cache de la réf de phase COURANTE (jalon 5g) : `phase` ne change qu'au
    // rebase → slice/longueur/flag rechargés là uniquement (remplace le
    // `refs(phase).z_ref_f64[…]` multi-indirection à chaque itération). Cache
    // tête-de-boucle chaîné (mirror du fast-path single-phase, mêmes opérandes
    // f64 → bit-identique) : en tête, `z_m == Z[m]` et les normes sont celles
    // de l'état courant.
    let mut zr: &[Complex64] = &refs(phase).z_ref_f64;
    let mut ref_len_cur = zr.len();
    let mut atom_truncated_cur = refs(phase).atom_truncated;
    let mut z_m = zr[c.m_usize()];
    let mut z_abs = z_m + delta;
    let mut z_abs_norm_sqr = z_abs.norm_sqr();
    let mut delta_norm_sqr = delta.norm_sqr();

    while c.keep_iterating(iteration_max)
        && (max_perturb_iterations == 0 || iters_ptb < max_perturb_iterations)
        && (max_bla_steps == 0 || bla_steps < max_bla_steps)
    {
        if z_abs_norm_sqr >= bailout_sqr {
            return UnifiedPixelResult {
                iteration: c.n(),
                z_final: z_abs,
                rebase_count,
                bla_steps,
                orbit: None,
                distance: None,
                is_interior: false,
                ref_exhausted: false,
            };
        }

        // Saut BLA (jalon 5b, F3 `hybrid.cc:310-321`) : table de la phase
        // COURANTE (`tables[phase]` bâtie cyclée sur `refs[phase]`). n et m
        // avancent du même l → invariant (phase+m) ≡ n préservé sans màj de
        // phase. Mêmes gardes que le single-phase : bornes, lands_on_ref_end
        // (inerte, atom gaté off hybride — symétrie), anti-over-skip endpoint.
        if use_bla {
            if let Some(node) = tables[phase].lookup(c.m_usize(), delta_norm_sqr) {
                let jumped = c.after_jump(node.l);
                let lands_on_ref_end = atom_truncated_cur && jumped.m_usize() + 1 >= ref_len_cur;
                if jumped.n() <= iteration_max
                    && jumped.m_usize() < ref_len_cur
                    && !lands_on_ref_end
                {
                    let a = node.a;
                    let b = node.b;
                    let (a_re, a_im) = (
                        a.m00 * delta.re + a.m01 * delta.im,
                        a.m10 * delta.re + a.m11 * delta.im,
                    );
                    let (b_re, b_im) =
                        (b.m00 * dc.re + b.m01 * dc.im, b.m10 * dc.re + b.m11 * dc.im);
                    let cand = Complex64::new(a_re + b_re, a_im + b_im);
                    // `node.z_land` = bit-copie de `refs(phase)[new_m]`
                    // (rempli au build cyclé) : pas d'accès tableau, et le
                    // z_end sert de cache de tête si le saut est accepté.
                    let z_new_m = node.z_land;
                    let z_end = z_new_m + cand;
                    let z_end_norm_sqr = z_end.norm_sqr();
                    let overshoots_escape = node.l >= 2 && z_end_norm_sqr >= bailout_sqr;
                    if !overshoots_escape {
                        obs.bla(&a, &b, Complex64::new(a_re, a_im), Complex64::new(b_re, b_im), node.l);
                        delta = cand;
                        c = jumped;
                        bla_steps += 1;
                        if !delta.re.is_finite() || !delta.im.is_finite() {
                            return UnifiedPixelResult {
                                iteration: c.n(),
                                z_final: z_end,
                                rebase_count,
                                bla_steps,
                                orbit: None,
                                distance: None,
                                is_interior: false,
                                ref_exhausted: false,
                            };
                        }
                        // PAS de rebase-check post-saut : mirror du single-phase
                        // (le check ne tourne qu'après un pas DIRECT). Un rebase
                        // mid-chaîne casse la rampe géométrique des skips
                        // (l : 8→16→…→2^k) : mesuré 70 k rebases → l moyen 270
                        // au lieu de ~milliers → ~20× de lookups en trop. Le
                        // bout de réf reste sûr : un saut qui dépasserait est
                        // REJETÉ par les bornes ci-dessus → pas direct → rebase
                        // au bas de boucle (avec màj de phase).
                        z_m = z_new_m;
                        z_abs = z_end;
                        z_abs_norm_sqr = z_end_norm_sqr;
                        delta_norm_sqr = delta.norm_sqr();
                        continue;
                    }
                }
            }
        }

        // Pas perturbation : phase courante = phases[n % n_phases] — cohérent
        // avec le pas de référence grâce à l'invariant (phase + m) ≡ n.
        let ph_idx = (c.n() as usize) % n_phases;
        if (mb_mask >> (ph_idx & 63)) & 1 != 0 {
            // Fast-path Mandelbrot (jalon 5g) : δ' = 2·Z·δ + δ² + dc, mêmes
            // opérandes/ordre que DeltaState [Sqr → Add] → bit-identique.
            let two_zm = z_m * 2.0;
            let two_zm_delta = two_zm * delta;
            obs.direct(z_abs_norm_sqr, two_zm_delta, delta_norm_sqr);
            delta = two_zm_delta + delta * delta + dc;
        } else {
            if let Some(shape) = shapes.get(ph_idx) {
                obs.phase(shape, z_abs_norm_sqr, delta_norm_sqr);
            }
            let mut state = super::delta_form::DeltaState::new(z_m, delta);
            state.step_delta_only(&formula.phases[ph_idx], c_ref, dc);
            delta = state.delta;
        }
        c.step();
        iters_ptb += 1;

        let m_read = c.m_usize().min(ref_len_cur - 1);
        let z_after = zr[m_read];
        if !delta.re.is_finite() || !delta.im.is_finite() {
            return UnifiedPixelResult {
                iteration: c.n(),
                z_final: z_after + delta,
                rebase_count,
                bla_steps,
                orbit: None,
                distance: None,
                is_interior: false,
                ref_exhausted: false,
            };
        }

        // Rebase F3 (`hybrid.cc:296-307`) : norme OU bout de référence ⇒
        // `δ := Z[m]+δ ; phase := (phase+m) % N ; m := 0`. Pas de wrap_periodic
        // ni de fallback GMP par-pixel en multi-phase : le Brent est gaté OFF
        // pour les hybrides (cycle_period=0) et `iterate_pixel_gmp` est z²+c
        // hardcodé (ne cycle pas) — le rebase-at-end F3 couvre les réfs
        // tronquées par escape (chaque réf de phase repart de Z[0]=0).
        let z_curr = z_after + delta;
        let z_curr_norm_sqr = z_curr.norm_sqr();
        delta_norm_sqr = delta.norm_sqr();
        let end_of_ref = c.m_usize() + 1 >= ref_len_cur;
        if end_of_ref || z_curr_norm_sqr < delta_norm_sqr {
            obs.rebase(z_after, z_curr);
            delta = z_curr;
            phase = (phase + c.m_usize()) % n_phases;
            c.rebase();
            rebase_count += 1;
            // `phase` a changé : recharger la réf de phase (froid — au plus
            // 1×/rebase) + recalculer le cache de tête.
            let r = refs(phase);
            zr = &r.z_ref_f64;
            ref_len_cur = zr.len();
            atom_truncated_cur = r.atom_truncated;
            z_m = zr[0];
            z_abs = z_m + delta;
            z_abs_norm_sqr = z_abs.norm_sqr();
            delta_norm_sqr = delta.norm_sqr();
        } else {
            // Pas de rebase : la tête suivante lit exactement z_curr.
            z_m = z_after;
            z_abs = z_curr;
            z_abs_norm_sqr = z_curr_norm_sqr;
        }
    }
    let final_m = c.m_usize().min(ref_len_cur - 1);
    UnifiedPixelResult {
        iteration: c.n(),
        z_final: zr[final_m] + delta,
        rebase_count,
        bla_steps,
        orbit: None,
        distance: None,
        is_interior: false,
        ref_exhausted: false,
    }
}

fn phase_fast_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("FRACTALL_PHASE_FAST").as_deref() != Ok("0"))
}

fn julia_fast_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("FRACTALL_JULIA_FAST").as_deref() != Ok("0"))
}

fn iterate_pixel_unified_single_phase(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    phase: &Phase,
    c_ref: Complex64,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    options: UnifiedOptions,
) -> UnifiedPixelResult {
    let PixelLoopLimits {
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
    } = limits;
    // Hot path Mandelbrot : phase exactement [Sqr, Add] + aucune feature
    // dual-numbers (distance/interior/orbit_traps) + Mandelbrot-like (not
    // Julia, delta_initial ≈ 0). Dispatch vers `iterate_pixel_unified_mandelbrot`
    // qui inline `δ' = 2·Z·δ + δ² + dc` sans DeltaState et sans dispatch opcode.
    let is_mandelbrot_phase = phase.ops.len() == 2
        && matches!(phase.ops[0], super::Op::Sqr)
        && matches!(phase.ops[1], super::Op::Add);
    let no_dual_features =
        options.orbit_trap.is_none() && !options.enable_distance && !options.enable_interior;
    if is_mandelbrot_phase
        && no_dual_features
        && !options.is_julia
        && delta_initial.norm_sqr() == 0.0
    {
        let _ = c_ref;
        return iterate_pixel_unified_mandelbrot(ref_orbit, bla, dc, limits);
    }
    // Julia : même phase [Sqr, Add], δ₀ ≠ 0 et dc = 0 (le caller passe
    // `dc_for_add = 0`). `FRACTALL_JULIA_FAST=0` garde le pas générique (A/B).
    if is_mandelbrot_phase
        && no_dual_features
        && options.is_julia
        && dc.re == 0.0
        && dc.im == 0.0
        && julia_fast_enabled()
    {
        return iterate_pixel_unified_julia(ref_orbit, bla, delta_initial, limits);
    }
    // Burning Ship et Tricorn : boucle rapide + noyau statique. `FRACTALL_PHASE_FAST=0` garde la boucle
    // générique (A/B).
    if no_dual_features && !is_mandelbrot_phase && phase_fast_enabled() {
        if let Some(res) =
            iterate_pixel_unified_static_kernel(ref_orbit, bla, phase, dc, delta_initial, limits)
        {
            return res;
        }
    }

    let bailout_sqr = bailout * bailout;
    let ref_len = ref_orbit.z_ref_f64.len();
    if ref_len < 2 {
        return UnifiedPixelResult {
            iteration: 0,
            z_final: Complex64::new(0.0, 0.0),
            rebase_count: 0,
            bla_steps: 0,
            orbit: options.orbit_trap.map(OrbitData::new),
            distance: None,
            is_interior: false,
            ref_exhausted: false,
        };
    }

    // Quand orbit traps demandé, on tracke chaque z_abs → désactive la BLA.
    let mut orbit_data = options.orbit_trap.map(OrbitData::new);
    let bla_enabled = orbit_data.is_none();
    let track_ddelta = options.enable_distance || options.enable_interior;

    let mut delta = delta_initial;
    // ddelta init : 0 pour Mandelbrot-like (δ₀=0 indépendant de dc),
    //               1 pour Julia-like (δ₀ = dc, ∂/∂dc = I).
    let mut ddelta = if options.is_julia {
        Complex64::new(1.0, 0.0)
    } else {
        Complex64::new(0.0, 0.0)
    };
    let mut c = PixelCounter::new();
    let mut rebase_count = 0u32;
    let mut bla_steps = 0u32;
    let mut iters_ptb = 0u32;
    let max_ptb = max_perturb_iterations;
    let max_bla = max_bla_steps;
    let mut ref_exhausted_flag = false;

    // Point initial pour orbit traps.
    if let Some(ref mut od) = orbit_data {
        od.start(ref_orbit.z_ref_f64[0] + delta, options.is_julia);
    }

    while c.keep_iterating(iteration_max)
        && (max_ptb == 0 || iters_ptb < max_ptb)
        && (max_bla == 0 || bla_steps < max_bla)
    {
        let z_m = ref_orbit.z_ref_f64[c.m_usize()];
        let z_abs = z_m + delta;
        if z_abs.norm_sqr() >= bailout_sqr {
            // Distance estimation à l'évasion.
            let distance = if options.enable_distance && c.n() > 0 {
                compute_distance_from_dz(z_abs, ddelta, options.is_julia)
            } else {
                None
            };
            return UnifiedPixelResult {
                iteration: c.n(),
                z_final: z_abs,
                rebase_count,
                bla_steps,
                orbit: orbit_data,
                distance,
                is_interior: false,
                ref_exhausted: false,
            };
        }

        // BLA lookup (skipped when orbit traps demande tracking par itération).
        let delta_norm_sqr = delta.norm_sqr();
        if bla_enabled {
            if let Some(node) = bla.lookup(c.m_usize(), delta_norm_sqr) {
                let jumped = c.after_jump(node.l);
                // Réf atom-tronquée : interdire au BLA d'atterrir SUR la dernière
                // entrée (le graze |Z[end]| ~ atome). Le `continue` BLA saute le
                // check end-of-ref du bas de boucle → le pas direct suivant
                // partirait du graze (δ' ≈ δ²+dc, minuscule) puis le rebase
                // ajouterait Z[end] ≫ δ' qui ABSORBE δ en f64 → tous les pixels
                // identiques → image intérieure uniforme (cf. G2 mid-range atom).
                // En forçant l'arrivée en fin de réf par pas direct, le check du
                // bas rebase AVANT le pas de graze (ordre F3 `hybrid.cc:295-308`).
                let lands_on_ref_end = ref_orbit.atom_truncated && jumped.m_usize() + 1 >= ref_len;
                if jumped.n() <= iteration_max && jumped.m_usize() < ref_len && !lands_on_ref_end {
                    let a = node.a;
                    let b = node.b;
                    let (a_re, a_im) = (
                        a.m00 * delta.re + a.m01 * delta.im,
                        a.m10 * delta.re + a.m11 * delta.im,
                    );
                    let (b_re, b_im) =
                        (b.m00 * dc.re + b.m01 * dc.im, b.m10 * dc.re + b.m11 * dc.im);
                    let cand = Complex64::new(a_re + b_re, a_im + b_im);
                    // Garde anti-over-skip BLA : un saut multi-pas (l ≥ 2) est
                    // linéarisé autour de la RÉFÉRENCE, aveugle à la divergence
                    // propre du pixel. Si le point d'arrivée `Z[m']+δ'` est déjà
                    // échappé, l'escape a eu lieu PENDANT le saut → le pas BLA le
                    // rapporterait jusqu'à l-1 itérations trop tard (F3 fait cet
                    // over-skip ; le GMP pur non — cf. julia-siegel FAIL max_diff=2).
                    // L'escape étant irréversible (|z| > ER ≫ |c|), tester le seul
                    // point d'arrivée suffit. On rejette alors le saut et on
                    // single-steppe pour trouver l'itér d'évasion exacte.
                    let overshoots_escape = node.l >= 2 && {
                        let z_end = ref_orbit.z_ref_f64[jumped.m_usize()] + cand;
                        z_end.norm_sqr() >= bailout_sqr
                    };
                    if !overshoots_escape {
                        // ddelta : applique aussi le BLA. ddelta' = A·ddelta + B (col0 pour dc).
                        if track_ddelta {
                            let (dd_re, dd_im) = (
                                a.m00 * ddelta.re + a.m01 * ddelta.im + b.m00,
                                a.m10 * ddelta.re + a.m11 * ddelta.im + b.m10,
                            );
                            ddelta = Complex64::new(dd_re, dd_im);
                        }
                        delta = cand;
                        c = jumped;
                        bla_steps += 1;

                        if !delta.re.is_finite() || !delta.im.is_finite() {
                            return UnifiedPixelResult {
                                iteration: c.n(),
                                z_final: ref_orbit.z_ref_f64[c.m_usize()] + delta,
                                rebase_count,
                                bla_steps,
                                orbit: orbit_data,
                                distance: None,
                                is_interior: false,
                                ref_exhausted: false,
                            };
                        }
                        continue;
                    }
                }
            }
        }

        // Pas perturbation via delta-form interpreter (avec tracking ddelta
        // si demandé via track_ddelta).
        let mut state = if track_ddelta {
            DeltaState::with_ddelta(z_m, delta, ddelta)
        } else {
            DeltaState::new(z_m, delta)
        };
        if track_ddelta {
            state.step_with_julia(phase, c_ref, dc, options.is_julia);
        } else {
            // Sans distance ni intérieur : pas de dérivée à propager.
            state.step_delta_only(phase, c_ref, dc);
        }
        delta = state.delta;
        if track_ddelta {
            ddelta = state.ddelta;
        }
        c.step();
        iters_ptb += 1;

        if !delta.re.is_finite() || !delta.im.is_finite() {
            return UnifiedPixelResult {
                iteration: c.n(),
                z_final: ref_orbit.z_ref_f64[c.m().min((ref_len - 1) as u32) as usize] + delta,
                rebase_count,
                bla_steps,
                orbit: orbit_data,
                distance: None,
                is_interior: false,
                ref_exhausted: false,
            };
        }

        // Hook orbit traps : ajouter z_abs après le pas perturbation.
        if let Some(ref mut od) = orbit_data {
            let z_m_new = if c.m_usize() < ref_len {
                ref_orbit.z_ref_f64[c.m_usize()]
            } else {
                ref_orbit.z_ref_f64[ref_len - 1]
            };
            od.add_point(z_m_new + delta);
        }

        // Rebase F3 (ddelta inchangé par rebase : δ_new = Z+δ, d(Z+δ)/d(dc) = d(δ)/d(dc)).
        // Quand l'orbite référence est tronquée par période détectée (interior
        // center), on cycle m via modulo (orbite cyclique, valeurs identiques
        // à epsilon près) — évite l'uniformisation observée sur glitch_test_1.
        // Réf tronquée atom-domain : rebase-at-end F3 (cf. site homologue de
        // `iterate_pixel_unified_mandelbrot` plus bas). Sinon (orbite échappée
        // ou non-périodique), on flag exhaustion : le rebase blind sur
        // z_ref[end] uniformiserait tous les pixels post-escape
        // (cf. e113.toml). Le caller route ces pixels vers `iterate_pixel_gmp`.
        let end_of_ref = c.m_usize() + 1 >= ref_len;
        if end_of_ref {
            if let Some(m_wrapped) = ref_orbit.wrap_periodic(c.m()) {
                c.set_ref_index(m_wrapped);
            } else if ref_orbit.atom_truncated {
                let z_m_end = ref_orbit.z_ref_f64[c.m_usize().min(ref_len - 1)];
                delta = if options.is_julia {
                    // Julia : la référence part de `Z[0] = centre` (≠ 0),
                    // cf. `DirectKernel::REF_ORIGIN_NONZERO` (ordre des
                    // opérations compris).
                    (z_m_end - ref_orbit.z_ref_f64[0]) + delta
                } else {
                    z_m_end + delta
                };
                c.rebase();
                rebase_count += 1;
            } else {
                // Un pixel qui atteint `iteration_max` PILE sur le dernier
                // point de la référence a fini : il n'est pas « épuisé ».
                // Sans cette garde, une vue entièrement intérieure (réf de
                // longueur iteration_max+1, aucun rebase) marquait 100 % des
                // pixels → frame dd entière pour rien (×10 sur la vue). Même
                // garde que `pixel_loop_gmp.rs` (`n < iteration_max`).
                ref_exhausted_flag = c.keep_iterating(iteration_max);
                break;
            }
        } else {
            let z_m_new = ref_orbit.z_ref_f64[c.m_usize()];
            let z_curr = z_m_new + delta;
            let delta_norm_sqr = delta.norm_sqr();
            if options.is_julia {
                let rel = (z_m_new - ref_orbit.z_ref_f64[0]) + delta;
                if rel.norm_sqr() < delta_norm_sqr {
                    delta = rel;
                    c.rebase();
                    rebase_count += 1;
                }
            } else if z_curr.norm_sqr() < delta_norm_sqr {
                delta = z_curr;
                c.rebase();
                rebase_count += 1;
            }
        }
    }

    // Pixel intérieur (n == iteration_max) : check interior.
    let final_m = c.m().min((ref_len - 1) as u32);
    let z_final = ref_orbit.z_ref_f64[final_m as usize] + delta;
    let is_interior = if options.enable_interior {
        let dd_norm = ddelta.norm();
        dd_norm.is_finite() && dd_norm > 0.0 && dd_norm < options.interior_threshold
    } else {
        false
    };
    // Encoder is_interior via le signe de z.im (convention legacy).
    let z_out = if is_interior {
        Complex64::new(z_final.re, -z_final.im.abs())
    } else {
        z_final
    };
    UnifiedPixelResult {
        iteration: c.n(),
        z_final: z_out,
        rebase_count,
        bla_steps,
        orbit: orbit_data,
        distance: None,
        is_interior,
        ref_exhausted: ref_exhausted_flag,
    }
}

/// Formule distance estimation à l'évasion. `z_abs` = Z + δ au moment de
/// bailout, `dz` = ddelta = ∂δ/∂dc. Factor 2 pour Mandelbrot, 1 pour Julia.
fn compute_distance_from_dz(z_abs: Complex64, dz: Complex64, is_julia: bool) -> Option<f64> {
    let z_norm = z_abs.norm().max(2.0);
    let dz_norm = dz.norm();
    if dz_norm > 1e-300 && z_norm > 1.0 {
        let factor = if is_julia { 1.0 } else { 2.0 };
        Some(factor * z_norm * z_norm.ln() / dz_norm)
    } else {
        None
    }
}

/// Source de lecture de la référence f64 pour le fast-path Mandelbrot
/// (PTWithCompression G8.2 phase 2). Deux impls :
/// - [`SliceSource`] : indexation directe de `z_ref_f64` (path par défaut,
///   inline zéro coût, BIT-IDENTIQUE à l'ancienne indexation).
/// - [`CompressedSource`] : décompresseur à waypoints Imagina
///   (`FRACTALL_COMPRESS_REF=1`), mémoire O(waypoints).
///
/// La boucle n'accède la référence QUE séquentiellement (`advance`), aux
/// rebases (`reset`), à l'atterrissage d'un saut BLA accepté (`teleport`,
/// valeur exacte = `BlaMultiStep::z_land`) et au rebase-at-end (`end_value`).
trait RefF64Source {
    /// État → itération 0, rend `Z[0]` (= 0 pour Mandelbrot seed 0).
    fn reset(&mut self) -> Complex64;
    /// Itération += 1, rend `Z[iter]`. Précondition : le nouvel index est
    /// dans l'orbite (le caller garde `m < ref_len`).
    fn advance(&mut self) -> Complex64;
    /// État → itération `m` (atterrissage BLA) avec la valeur EXACTE fournie
    /// (`node.z_land`, bit-copie de l'orbite). Rend `Z[m]`. À n'appeler QUE si
    /// le saut est ACCEPTÉ (la garde anti-over-skip lit `z_land` sans état).
    fn teleport(&mut self, m: u32, z_exact: Complex64) -> Complex64;
    /// `Z[ref_len-1]` (rebase-at-end F3). Ne modifie pas l'état.
    fn end_value(&self) -> Complex64;
    /// Accès arbitraire `Z[m]` SANS valeur exacte fournie (wrap_periodic
    /// Brent, `cycle_period > 0`). Jamais atteint sur la source compressée
    /// (routage gaté `cycle_period == 0`, cf. delta.rs) — l'impl compressée
    /// reste correcte (replay) mais lente.
    fn wrap(&mut self, m: u32) -> Complex64;
}

/// Indexation directe du tableau `z_ref_f64` (path par défaut).
struct SliceSource<'a> {
    z: &'a [Complex64],
    cursor: usize,
}

impl RefF64Source for SliceSource<'_> {
    #[inline(always)]
    fn reset(&mut self) -> Complex64 {
        self.cursor = 0;
        self.z[0]
    }
    #[inline(always)]
    fn advance(&mut self) -> Complex64 {
        self.cursor += 1;
        self.z[self.cursor]
    }
    #[inline(always)]
    fn teleport(&mut self, m: u32, _z_exact: Complex64) -> Complex64 {
        self.cursor = m as usize;
        self.z[self.cursor]
    }
    #[inline(always)]
    fn end_value(&self) -> Complex64 {
        self.z[self.z.len() - 1]
    }
    #[inline(always)]
    fn wrap(&mut self, m: u32) -> Complex64 {
        self.cursor = m as usize;
        self.z[self.cursor]
    }
}

/// Lecture via le décompresseur à waypoints (`FRACTALL_COMPRESS_REF=1`).
struct CompressedSource<'a> {
    dec: crate::fractal::perturbation::compress::ReferenceDecompressor<'a>,
}

impl RefF64Source for CompressedSource<'_> {
    #[inline]
    fn reset(&mut self) -> Complex64 {
        self.dec.reset()
    }
    #[inline]
    fn advance(&mut self) -> Complex64 {
        self.dec.next()
    }
    #[inline]
    fn teleport(&mut self, m: u32, z_exact: Complex64) -> Complex64 {
        // `z_exact` = `node.z_land` (valeur f64 exacte de l'orbite) : le seek
        // repart d'un point exact → erreur de replay ≤ fantôme canonique.
        self.dec.seek(m, z_exact);
        z_exact
    }
    #[inline]
    fn end_value(&self) -> Complex64 {
        self.dec.end_value()
    }
    fn wrap(&mut self, m: u32) -> Complex64 {
        // Jamais atteint (routage gaté `cycle_period == 0`) : replay complet
        // correct-mais-lent, par sûreté.
        debug_assert!(
            false,
            "wrap_periodic on a compressed source (gate cycle_period)"
        );
        let mut z = self.dec.reset();
        for _ in 0..m {
            z = self.dec.next();
        }
        z
    }
}

/// Pixel loop Mandelbrot spécialisé : BLA mat2 + perturbation delta + rebasing F3.
/// Inline `δ' = 2·Z·δ + δ² + dc` sans DeltaState ni dispatch opcode, ~2× plus
/// rapide que `iterate_pixel_unified_full` pour le cas Mandelbrot pur.
///
/// Dispatché automatiquement depuis `iterate_pixel_unified_single_phase` quand :
/// - Phase = [Sqr, Add] (Mandelbrot)
/// - No orbit_trap / distance / interior
/// - !is_julia
/// - delta_initial = 0
///
/// - `ref_orbit` : orbite référence (f64 path).
/// - `bla` : table BLA unifiée pour la phase.
/// - `dc` : offset du pixel par rapport au centre de la référence (Complex64).
/// - `limits` : bornes d'évasion et caps perturbation/BLA partagés.
pub fn iterate_pixel_unified_mandelbrot(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    run_fast_kernel(MandelbrotKernel, ref_orbit, bla, dc, Complex64::new(0.0, 0.0), limits)
}

/// Pas direct de la boucle rapide, monomorphisé. Renvoie `(δ', terme
/// linéaire)` — le second n'est lu que par le traqueur de fiabilité
/// (Mandelbrot) ; les autres noyaux rendent zéro et tournent sans traqueur.
trait DirectKernel: Copy {
    /// Référence qui ne part PAS de 0 (Julia : `Z[0] = centre de la vue`).
    /// Un rebase vers `m = 0` doit alors exprimer l'état relativement à
    /// `Z[0]` : critère `|z − Z[0]| < |δ|`, `δ := z − Z[0]`.
    ///
    /// ⚠️ `z − Z[0]` se calcule `(Z[m] − Z[0]) + δ`, JAMAIS `(Z[m] + δ) − Z[0]` :
    /// en zoom profond δ est sous l'ulp de Z[m], la somme l'absorbe, et dès
    /// que l'orbite de référence repasse EXACTEMENT par `Z[0]` (centre sur un
    /// point périodique de l'ensemble de Julia — la cible même d'un zoom
    /// auto-similaire) la différence vaut 0 < |δ| : le pixel rebasait sur
    /// δ = 0 et devenait la référence. Mesuré le 2026-11-06 sur le point fixe
    /// répulsif de c = 0,36228 − 0,0777i : 100 % de pixels faux vs GMP pur de
    /// 1e15 à 1e30 (verrou `julia_view_centred_on_a_fixed_point_matches_gmp`).
    /// Dans le bon ordre la soustraction est exacte quand Z[m] ≈ Z[0]
    /// (Sterbenz) et δ garde toute sa précision. Avec `Z[0] = 0`
    /// (Mandelbrot, Burning Ship, Tricorn) la constante vaut `false` et les
    /// boucles restent inchangées au bit près.
    const REF_ORIGIN_NONZERO: bool = false;
    fn step(&self, z_m: Complex64, delta: Complex64, dc: Complex64) -> (Complex64, Complex64);
}

/// `δ' = 2·Z·δ + δ² + dc`, inline. Mêmes opérandes et même ordre que le pas
/// `DeltaState` [Sqr, Add] : bit-identique.
#[derive(Clone, Copy)]
struct MandelbrotKernel;

impl DirectKernel for MandelbrotKernel {
    #[inline(always)]
    fn step(&self, z_m: Complex64, delta: Complex64, dc: Complex64) -> (Complex64, Complex64) {
        let two_zm = z_m * 2.0;
        let two_zm_delta = two_zm * delta;
        (two_zm_delta + delta * delta + dc, two_zm_delta)
    }
}

/// Julia : même pas que Mandelbrot (`dc = 0` fourni par l'appelant), mais la
/// référence part du centre de la vue (`Z[0] ≠ 0`) — cf.
/// [`DirectKernel::REF_ORIGIN_NONZERO`].
///
/// ⚠️ Avant 2026-11-06 le fast-path Julia prenait `MandelbrotKernel` et
/// rebasait `δ := z` comme si `Z[0] = 0` : tout pixel qui rebasait repartait
/// de `Z[0] + z` — 99 % de pixels faux vs GMP pur sur un centre Julia ≠ 0
/// (le preset `julia-siegel-disk` est centré en 0, où le défaut ne se voit
/// pas). Verrou `julia_rebase_is_relative_to_reference_origin`.
#[derive(Clone, Copy)]
struct JuliaKernel;

impl DirectKernel for JuliaKernel {
    const REF_ORIGIN_NONZERO: bool = true;
    #[inline(always)]
    fn step(&self, z_m: Complex64, delta: Complex64, dc: Complex64) -> (Complex64, Complex64) {
        MandelbrotKernel.step(z_m, delta, dc)
    }
}

// ── Noyaux statiques : Burning Ship et Tricorn ─────────────────────────────
// Chaque noyau reproduit, opération pour opération et dans le même ordre, ce
// que fait `DeltaState::step_delta_only` sur la phase correspondante (verrou
// `static_kernels_match_delta_state`). Le gain vient de la disparition du
// dispatch d'opcode par pas et des mises à jour de `z_ref` jetées : mesuré
// ×1,65 sur Burning Ship — alors que la même boucle rapide avec le pas
// bytecode NON spécialisé ne gagne rien (mesuré aussi, d'où l'absence de
// noyau générique ici : une phase sans noyau garde la boucle générique).

/// Burning Ship `[AbsX, AbsY, Sqr, Add]`.
#[derive(Clone, Copy)]
struct BurningShipKernel;

impl DirectKernel for BurningShipKernel {
    #[inline(always)]
    fn step(&self, z_m: Complex64, delta: Complex64, dc: Complex64) -> (Complex64, Complex64) {
        let d = Complex64::new(diffabs(z_m.re, delta.re), diffabs(z_m.im, delta.im));
        let z = Complex64::new(z_m.re.abs(), z_m.im.abs());
        let (sq, linear) = sqr_delta(z, d);
        (sq + dc, linear)
    }
}

/// Tricorn `[NegY, Sqr, Add]`.
#[derive(Clone, Copy)]
struct TricornKernel;

impl DirectKernel for TricornKernel {
    #[inline(always)]
    fn step(&self, z_m: Complex64, delta: Complex64, dc: Complex64) -> (Complex64, Complex64) {
        let d = Complex64::new(delta.re, -delta.im);
        let z = Complex64::new(z_m.re, -z_m.im);
        let (sq, linear) = sqr_delta(z, d);
        (sq + dc, linear)
    }
}

/// `Op::Sqr` côté δ : `2·Z·δ + δ²` (mêmes opérandes que `DeltaState`), et
/// le terme linéaire `2·Z·δ` (lu par le traqueur de fiabilité seulement).
#[inline(always)]
fn sqr_delta(z: Complex64, delta: Complex64) -> (Complex64, Complex64) {
    let two_z = z * 2.0;
    let linear = two_z * delta;
    (linear + delta * delta, linear)
}

/// Boucle rapide avec un noyau donné, sans traqueur. Même aiguillage à
/// l'exécution que [`tracked_loop`] (copie `avx2,fma` dans les binaires
/// baseline sur CPU récent, identique au bit près).
#[inline(always)]
fn run_fast_kernel<K: DirectKernel>(
    kernel: K,
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    if crate::fractal::eft::avx2_fma_dispatch() {
        // SAFETY : la variante n'exige que `avx2` et `fma`, présents
        // (`avx2_fma_dispatch` = détection `cpuid`, lue une fois).
        return unsafe { untracked_loop_avx2(kernel, ref_orbit, bla, dc, delta_initial, limits) };
    }
    untracked_loop_body(kernel, ref_orbit, bla, dc, delta_initial, limits)
}

/// [`untracked_loop_body`] compilée avec `avx2,fma` (cf. [`run_fast_kernel`]).
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[target_feature(enable = "avx2,fma")]
fn untracked_loop_avx2<K: DirectKernel>(
    kernel: K,
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    untracked_loop_body(kernel, ref_orbit, bla, dc, delta_initial, limits)
}

#[inline(always)]
fn untracked_loop_body<K: DirectKernel>(
    kernel: K,
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    let PixelLoopLimits {
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
    } = limits;
    let ref_len = ref_orbit.z_ref_f64.len();
    let mut src = SliceSource {
        z: &ref_orbit.z_ref_f64,
        cursor: 0,
    };
    iterate_pixel_unified_mandelbrot_impl(
        kernel,
        ref_orbit,
        &mut src,
        ref_len,
        bla,
        dc,
        delta_initial,
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
        &mut NoObserve,
    )
}

/// Boucle rapide pour les phases qui ont un noyau statique (Burning Ship,
/// Tricorn — conventions Mandelbrot ET Julia) ; `None` pour toute autre phase.
/// Résultat bit-identique à la boucle générique (verrou
/// `static_kernel_fast_path_matches_generic_loop`).
fn iterate_pixel_unified_static_kernel(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    phase: &Phase,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
) -> Option<UnifiedPixelResult> {
    use super::Op::{AbsX, AbsY, Add, NegY, Sqr};
    // Celtic, Buffalo et Perp. Burning Ship n'ont pas de noyau : ces familles
    // ne passent pas par la perturbation (pas d'orbite de référence), un noyau
    // y serait du code mort.
    Some(match phase.ops.as_slice() {
        [AbsX, AbsY, Sqr, Add] => {
            run_fast_kernel(BurningShipKernel, ref_orbit, bla, dc, delta_initial, limits)
        }
        [NegY, Sqr, Add] => {
            run_fast_kernel(TricornKernel, ref_orbit, bla, dc, delta_initial, limits)
        }
        _ => return None,
    })
}

/// Fast-path **Julia** : la même boucle inline que Mandelbrot, avec
/// `δ₀ = pixel − centre` et `dc = 0` (c = seed constant) — soit exactement le
/// pas `δ' = 2·Z·δ + δ²` du chemin générique `DeltaState` (qui ajoute lui aussi
/// `dc = 0` en fin de phase : mêmes opérations, même ordre → bit-identique,
/// verrou `julia_fast_path_matches_generic_loop`). Sans traqueur de
/// fiabilité : la correction dd n'existe que pour Mandelbrot.
pub fn iterate_pixel_unified_julia(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    run_fast_kernel(JuliaKernel, ref_orbit, bla, Complex64::new(0.0, 0.0), delta_initial, limits)
}

/// Variante **suivie** des boucles rapides Julia / Burning Ship / Tricorn
/// (détecteur de fiabilité G9.6, cf. [`super::reliability`]) : MÊME boucle,
/// monomorphisée avec un [`ShadowTracker`] au lieu de `NoObserve` (résultat
/// bit-identique, verrou `tracked_family_loops_are_bit_identical`), plus le
/// traqueur final. La borne du pas direct `E·(2|z|+E) + γ·local` vaut telle
/// quelle : Julia est z²+c ; le pliage |·| de Burning Ship est 1-lipschitzien
/// composante par composante et la conjugaison de Tricorn est une isométrie,
/// donc `|F(z+e) − F(z)| ≤ |e|·(2|z| + |e|)` dans les trois cas. Saut BLA non
/// conforme : `σ₁(A)·E + troncature l·ε` (hook `bla` inchangé).
///
/// `None` si la phase n'a pas de noyau (l'appelant garde la boucle non
/// suivie). Julia : `is_julia`, phase [Sqr, Add], `dc` ignoré (0).
#[allow(clippy::too_many_arguments)]
pub fn iterate_pixel_unified_family_tracked(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    phase: &Phase,
    is_julia: bool,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    bla_epsilon: f64,
) -> Option<(UnifiedPixelResult, ShadowTracker)> {
    use super::Op::{AbsX, AbsY, Add, NegY, Sqr};
    let zero = Complex64::new(0.0, 0.0);
    Some(match (phase.ops.as_slice(), is_julia) {
        ([Sqr, Add], true) => tracked_loop(JuliaKernel, ref_orbit, bla, zero, delta_initial, limits, bla_epsilon),
        ([AbsX, AbsY, Sqr, Add], false) => {
            tracked_loop(BurningShipKernel, ref_orbit, bla, dc, delta_initial, limits, bla_epsilon)
        }
        ([NegY, Sqr, Add], false) => {
            tracked_loop(TricornKernel, ref_orbit, bla, dc, delta_initial, limits, bla_epsilon)
        }
        _ => return None,
    })
}

/// Copie locale d'un observateur, réécrite dans `out` au drop (couvre les
/// nombreux `return` de la boucle).
struct ObsGuard<'a, O: StepObserver> {
    local: O,
    out: &'a mut O,
}

impl<O: StepObserver> Drop for ObsGuard<'_, O> {
    #[inline(always)]
    fn drop(&mut self) {
        *self.out = self.local;
    }
}

/// Variante du fast-path Mandelbrot f64 avec **détecteur de fiabilité**
/// (G9.6, cf. [`super::reliability`]) : MÊME boucle (monomorphisée avec un
/// [`ShadowTracker`] au lieu de `NoObserve`, donc mêmes décisions et même
/// résultat bit-à-bit), plus le traqueur final — borne d'erreur et dérivée —
/// pour le test de shadowing par l'appelant.
pub fn iterate_pixel_unified_mandelbrot_tracked(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    limits: PixelLoopLimits,
    bla_epsilon: f64,
) -> (UnifiedPixelResult, ShadowTracker) {
    tracked_loop(MandelbrotKernel, ref_orbit, bla, dc, Complex64::new(0.0, 0.0), limits, bla_epsilon)
}

/// Pas d'un pixel Mandelbrot par la boucle BLA, ajoutés à `count`.
pub(crate) fn count_steps(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    limits: PixelLoopLimits,
    count: &mut super::reliability::StepCount,
) {
    let mut src = SliceSource { z: &ref_orbit.z_ref_f64, cursor: 0 };
    let (len, zero) = (ref_orbit.z_ref_f64.len(), Complex64::new(0.0, 0.0));
    let (max, bailout) = (limits.iteration_max, limits.bailout);
    iterate_pixel_unified_mandelbrot_impl(
        MandelbrotKernel, ref_orbit, &mut src, len, bla, dc, zero, max, bailout, 0, 0, count,
    );
}

/// Boucle rapide TRACÉE (Mandelbrot, Julia, Burning Ship, Tricorn), avec
/// aiguillage à l'exécution : binaire baseline x86-64 des releases sur CPU à
/// AVX2 + FMA (`eft::avx2_fma_dispatch`) → copie compilée avec `avx2,fma`
/// ([`tracked_loop_avx2`]) — ×1,3 sur la phase pixels (e50 128²
/// mono-thread : 1,73 → 1,33 s, le niveau du binaire `target-cpu=native`).
/// Mêmes opérations IEEE, même ordre (Rust ne contracte jamais `a·b + c`
/// implicitement) : identique au bit près, borne du traqueur comprise
/// (verrou `avx2_tracked_loop_matches_baseline_loop`).
#[inline(always)]
fn tracked_loop<K: DirectKernel>(
    kernel: K,
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    bla_epsilon: f64,
) -> (UnifiedPixelResult, ShadowTracker) {
    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    if crate::fractal::eft::avx2_fma_dispatch() {
        // SAFETY : la variante n'exige que `avx2` et `fma`, présents
        // (`avx2_fma_dispatch` = détection `cpuid`, lue une fois).
        return unsafe { tracked_loop_avx2(kernel, ref_orbit, bla, dc, delta_initial, limits, bla_epsilon) };
    }
    tracked_loop_body(kernel, ref_orbit, bla, dc, delta_initial, limits, bla_epsilon)
}

/// [`tracked_loop_body`] compilée avec `avx2,fma` (cf. [`tracked_loop`]).
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[target_feature(enable = "avx2,fma")]
fn tracked_loop_avx2<K: DirectKernel>(
    kernel: K,
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    bla_epsilon: f64,
) -> (UnifiedPixelResult, ShadowTracker) {
    tracked_loop_body(kernel, ref_orbit, bla, dc, delta_initial, limits, bla_epsilon)
}

#[inline(always)]
fn tracked_loop_body<K: DirectKernel>(
    kernel: K,
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    delta_initial: Complex64,
    limits: PixelLoopLimits,
    bla_epsilon: f64,
) -> (UnifiedPixelResult, ShadowTracker) {
    let ref_len = ref_orbit.z_ref_f64.len();
    let mut src = SliceSource {
        z: &ref_orbit.z_ref_f64,
        cursor: 0,
    };
    let mut tracker = ShadowTracker::new(dc, bla_epsilon);
    let res = iterate_pixel_unified_mandelbrot_impl(
        kernel,
        ref_orbit,
        &mut src,
        ref_len,
        bla,
        dc,
        delta_initial,
        limits.iteration_max,
        limits.bailout,
        limits.max_perturb_iterations,
        limits.max_bla_steps,
        &mut tracker,
    );
    (res, tracker)
}

/// Variante COMPRESSÉE (`FRACTALL_COMPRESS_REF=1`, G8.2 phase 2) : lit la
/// référence via `ReferenceOrbit::compressed_f64` (waypoints + replay f64) au
/// lieu de `z_ref_f64` — qui peut avoir été LIBÉRÉ (cf. mod.rs
/// `strip_orbit_arrays_for_compress`). `ref_len` = longueur LOGIQUE
/// (`CompressedReference::len`). Routage : `delta.rs`
/// (`compressed_ref_route_active`), Mandelbrot f64 pur uniquement.
pub fn iterate_pixel_unified_mandelbrot_compressed(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: Complex64,
    limits: PixelLoopLimits,
) -> UnifiedPixelResult {
    let PixelLoopLimits {
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
    } = limits;
    let Some(compressed) = ref_orbit.compressed_f64.as_ref() else {
        // Garde défensive : sans réf compressée, path plein classique.
        return iterate_pixel_unified_mandelbrot(ref_orbit, bla, dc, limits);
    };
    let ref_len = compressed.len as usize;
    let mut src = CompressedSource {
        dec: crate::fractal::perturbation::compress::ReferenceDecompressor::new(compressed),
    };
    iterate_pixel_unified_mandelbrot_impl(
        MandelbrotKernel,
        ref_orbit,
        &mut src,
        ref_len,
        bla,
        dc,
        Complex64::new(0.0, 0.0),
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
        &mut NoObserve,
    )
}

/// Cœur générique du fast-path Mandelbrot, paramétré par la source de
/// référence (cf. [`RefF64Source`]). Avec [`SliceSource`], monomorphise en un
/// code logiquement identique à l'ancienne indexation directe (bit-identique,
/// verrouillé par les goldens). `ref_len` est passé explicitement (longueur
/// logique pour la source compressée ; `z_ref_f64` peut être vide).
///
/// `inline(always)` seulement quand une copie `avx2,fma` existe (le corps
/// doit être fondu dans la fonction à `target_feature`) ; en
/// `target-cpu=native`, laissé à l'heuristique comme avant l'aiguillage (le
/// même attribut a coûté ×2 au noyau par lots tracé, cf. `interp_batch`).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(all(target_feature = "avx2", target_feature = "fma")), inline(always))]
fn iterate_pixel_unified_mandelbrot_impl<S: RefF64Source, O: StepObserver, K: DirectKernel>(
    kernel: K,
    ref_orbit: &ReferenceOrbit,
    src: &mut S,
    ref_len: usize,
    bla: &BlaTableUnified,
    dc: Complex64,
    delta_initial: Complex64,
    iteration_max: u32,
    bailout: f64,
    max_perturb_iterations: u32,
    max_bla_steps: u32,
    obs_out: &mut O,
) -> UnifiedPixelResult {
    // Observateur en LOCAL (copie, réécrite par le garde de sortie) : derrière
    // `&mut`, LLVM le laisse en mémoire et ses chaînes de dépendance (borne,
    // dérivée) paient un aller-retour store→load par itération.
    let mut obs = ObsGuard {
        local: *obs_out,
        out: obs_out,
    };
    let obs = &mut obs.local;
    let bailout_sqr = bailout * bailout;
    if ref_len < 2 {
        return UnifiedPixelResult {
            iteration: 0,
            z_final: Complex64::new(0.0, 0.0),
            rebase_count: 0,
            bla_steps: 0,
            orbit: None,
            distance: None,
            is_interior: false,
            ref_exhausted: false,
        };
    }

    let mut delta = delta_initial;
    let mut c = PixelCounter::new();
    let mut rebase_count = 0u32;
    let mut bla_steps = 0u32;
    let mut iters_ptb = 0u32;
    let mut ref_exhausted_flag = false;

    // Cache tête-de-boucle : le bas de boucle (check de rebase) et la garde
    // anti-over-skip BLA calculent déjà `Z[m']+δ'` et sa norme pour l'état
    // suivant — les réutiliser évite un load + add + norm_sqr redondants par
    // itération (bit-identique : mêmes opérandes f64, style chaînage MipLA,
    // cf. docs/imagina-algorithms-analysis.md). Invariant : en tête de boucle,
    // `z_m == Z[m]` et `m ≤ ref_len-1`.
    let mut z_m = src.reset();
    // `Z[0]` (0 sauf Julia) : origine des rebases, cf. `REF_ORIGIN_NONZERO`.
    let ref_origin = z_m;
    let mut z_abs = z_m + delta;
    let mut z_abs_norm_sqr = z_abs.norm_sqr();
    let mut delta_norm_sqr = delta.norm_sqr();

    while c.keep_iterating(iteration_max)
        && (max_perturb_iterations == 0 || iters_ptb < max_perturb_iterations)
        && (max_bla_steps == 0 || bla_steps < max_bla_steps)
    {
        // Bailout absolu : |Z[m] + δ|² ≥ bailout²
        if z_abs_norm_sqr >= bailout_sqr {
            return UnifiedPixelResult {
                iteration: c.n(),
                z_final: z_abs,
                rebase_count,
                bla_steps,
                orbit: None,
                distance: None,
                is_interior: false,
                ref_exhausted: false,
            };
        }

        // Étape 1 : essai BLA
        if let Some(node) = bla.lookup(c.m_usize(), delta_norm_sqr) {
            // Vérifier qu'on ne dépasse pas iteration_max ni ref_len. Réf
            // atom-tronquée : le BLA ne doit pas atterrir SUR la dernière entrée
            // (graze) — le `continue` sauterait le check end-of-ref du bas et le
            // pas direct partirait du graze, puis le rebase absorberait δ en f64
            // (image uniforme). Arrivée en fin de réf par pas direct uniquement,
            // pour rebaser AVANT le pas de graze (ordre F3 `hybrid.cc:295-308`).
            let jumped = c.after_jump(node.l);
            let lands_on_ref_end = ref_orbit.atom_truncated && jumped.m_usize() + 1 >= ref_len;
            if jumped.n() <= iteration_max && jumped.m_usize() < ref_len && !lands_on_ref_end {
                // δ := A·δ + B·dc
                let a = node.a;
                let b = node.b;
                let (a_re, a_im) = (
                    a.m00 * delta.re + a.m01 * delta.im,
                    a.m10 * delta.re + a.m11 * delta.im,
                );
                let (b_re, b_im) = (b.m00 * dc.re + b.m01 * dc.im, b.m10 * dc.re + b.m11 * dc.im);
                let cand = Complex64::new(a_re + b_re, a_im + b_im);
                // Garde anti-over-skip BLA : un saut multi-pas (l ≥ 2) linéarisé
                // autour de la référence peut sauter par-dessus l'évasion propre
                // du pixel et rapporter l'iter d'escape jusqu'à l-1 trop tard
                // (cf. julia-siegel). Escape irréversible (|z| > ER ≫ |c|) → le
                // seul point d'arrivée suffit ; si échappé, on rejette le saut et
                // on single-steppe pour l'iter exacte.
                // `Z[m']` = `node.z_land` (bit-copie de l'orbite, remplie au
                // build BLA) : la garde n'accède PAS la source — le saut peut
                // être REJETÉ sans toucher l'état du décompresseur.
                // (z_end calculé sans condition : c'est la valeur de cache de la
                // tête suivante ; pour l == 1 — dernier nœud d'un niveau — la
                // garde n'est juste pas appliquée, comme avant.)
                let z_new_m = node.z_land;
                let z_end = z_new_m + cand;
                let z_end_norm_sqr = z_end.norm_sqr();
                let overshoots_escape = node.l >= 2 && z_end_norm_sqr >= bailout_sqr;
                if !overshoots_escape {
                    obs.bla(
                        &a,
                        &b,
                        Complex64::new(a_re, a_im),
                        Complex64::new(b_re, b_im),
                        node.l,
                    );
                    delta = cand;
                    c = jumped;
                    bla_steps += 1;

                    // NaN / Inf protection
                    if !delta.re.is_finite() || !delta.im.is_finite() {
                        return UnifiedPixelResult {
                            iteration: c.n(),
                            z_final: z_end,
                            rebase_count,
                            bla_steps,
                            orbit: None,
                            distance: None,
                            is_interior: false,
                            ref_exhausted: false,
                        };
                    }
                    // Saut ACCEPTÉ : téléporter la source au point
                    // d'atterrissage (valeur exacte = z_land).
                    z_m = src.teleport(jumped.m(), z_new_m);
                    z_abs = z_end;
                    z_abs_norm_sqr = z_end_norm_sqr;
                    delta_norm_sqr = delta.norm_sqr();
                    continue;
                }
            }
            // BLA voulait sauter trop loin → on tombe sur le pas perturbation.
        }

        // Étape 2 : pas perturbation direct (noyau monomorphisé — Mandelbrot :
        // δ_{n+1} = 2·Z[m]·δ + δ² + dc ; autres formules : phase bytecode).
        let (delta_next, linear_term) = kernel.step(z_m, delta, dc);
        obs.direct(z_abs_norm_sqr, linear_term, delta_norm_sqr);
        delta = delta_next;
        c.step();
        iters_ptb += 1;

        // Avance de la source : `Z[m]` si m est dans l'orbite. `m == ref_len`
        // (possible quand un BLA a atterri sur ref_len-1) ne correspond à
        // aucune valeur → clamp historique `Z[min(m, ref_len-1)]` = end_value.
        let z_after = if c.m_usize() < ref_len {
            src.advance()
        } else {
            src.end_value()
        };

        if !delta.re.is_finite() || !delta.im.is_finite() {
            return UnifiedPixelResult {
                iteration: c.n(),
                z_final: z_after + delta,
                rebase_count,
                bla_steps,
                orbit: None,
                distance: None,
                is_interior: false,
                ref_exhausted: false,
            };
        }

        // Étape 3 : cyclage si périodique (intérieur) ; rebase-at-end F3 si réf
        // tronquée atom-domain (quasi-périodique, `δ := Z[end]+δ, m := 0`,
        // cf. `hybrid.cc:301` + diag G2) ; sinon flag exhaustion
        // (cf. e113.toml : rebase blind = uniformise tous les pixels post-escape).
        let end_of_ref = c.m_usize() + 1 >= ref_len;
        if end_of_ref {
            if let Some(m_wrapped) = ref_orbit.wrap_periodic(c.m()) {
                c.set_ref_index(m_wrapped);
                z_m = src.wrap(c.m());
            } else if ref_orbit.atom_truncated {
                // `z_after` == Z[min(m, ref_len-1)] == Z[end] ici (m ≥ ref_len-1).
                if K::REF_ORIGIN_NONZERO {
                    delta = (z_after - ref_origin) + delta;
                    obs.rebase(z_after, z_after + delta);
                    obs.rebase(ref_origin, delta);
                } else {
                    delta = z_after + delta;
                    obs.rebase(z_after, delta);
                }
                c.rebase();
                rebase_count += 1;
                z_m = src.reset();
            } else {
                // Un pixel qui atteint `iteration_max` PILE sur le dernier
                // point de la référence a fini : il n'est pas « épuisé ».
                // Sans cette garde, une vue entièrement intérieure (réf de
                // longueur iteration_max+1, aucun rebase) marquait 100 % des
                // pixels → frame dd entière pour rien (×10 sur la vue). Même
                // garde que `pixel_loop_gmp.rs` (`n < iteration_max`).
                ref_exhausted_flag = c.keep_iterating(iteration_max);
                // Pour le z_final du bas : Z[min(m, ref_len-1)] = Z[end].
                z_m = z_after;
                break;
            }
            // m (et éventuellement δ) a changé : recalculer le cache de tête
            // (froid — au plus 1×/tour de référence).
            z_abs = z_m + delta;
            z_abs_norm_sqr = z_abs.norm_sqr();
            delta_norm_sqr = delta.norm_sqr();
        } else {
            let z_curr = z_after + delta;
            let z_curr_norm_sqr = z_curr.norm_sqr();
            delta_norm_sqr = delta.norm_sqr();
            if K::REF_ORIGIN_NONZERO {
                // Julia : rebase vers `Z[0] ≠ 0` (cf. `REF_ORIGIN_NONZERO`).
                // `(Z[m] − Z[0]) + δ`, pas `(Z[m] + δ) − Z[0]`.
                let rel = (z_after - ref_origin) + delta;
                let rel_norm_sqr = rel.norm_sqr();
                if rel_norm_sqr < delta_norm_sqr {
                    delta = rel;
                    obs.rebase(z_after, z_curr);
                    // Arrondi de la soustraction de `Z[0]`.
                    obs.rebase(ref_origin, rel);
                    c.rebase();
                    rebase_count += 1;
                    z_m = src.reset();
                    z_abs = z_m + delta;
                    z_abs_norm_sqr = z_abs.norm_sqr();
                    delta_norm_sqr = rel_norm_sqr;
                } else {
                    z_m = z_after;
                    z_abs = z_curr;
                    z_abs_norm_sqr = z_curr_norm_sqr;
                }
            } else if z_curr_norm_sqr < delta_norm_sqr {
                delta = z_curr;
                obs.rebase(z_after, z_curr);
                c.rebase();
                rebase_count += 1;
                z_m = src.reset();
                z_abs = z_m + delta;
                z_abs_norm_sqr = z_abs.norm_sqr();
                // |δ_nouveau|² = |z_curr|², déjà calculé.
                delta_norm_sqr = z_curr_norm_sqr;
            } else {
                // Pas de rebase : la tête suivante lit exactement z_curr.
                z_m = z_after;
                z_abs = z_curr;
                z_abs_norm_sqr = z_curr_norm_sqr;
            }
        }
    }

    // Sortie de boucle (iteration_max / caps / exhaustion) : l'invariant de
    // tête garantit `z_m == Z[min(m, ref_len-1)]` (cf. branche exhaustion).
    UnifiedPixelResult {
        iteration: c.n(),
        z_final: z_m + delta,
        rebase_count,
        bla_steps,
        orbit: None,
        distance: None,
        is_interior: false,
        ref_exhausted: ref_exhausted_flag,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::bytecode::{build_bla_table_for_formula, compile_formula};
    use crate::fractal::perturbation::orbit::compute_reference_orbit;
    use crate::fractal::{default_params_for_type, AlgorithmMode, FractalType};
    use std::path::PathBuf;

    fn make_ref_orbit(
        center_x: f64,
        center_y: f64,
        zoom: f64,
        iter_max: u32,
    ) -> crate::fractal::perturbation::orbit::ReferenceOrbit {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 160, 100);
        params.center_x = center_x;
        params.center_y = center_y;
        let span_x = 4.0 / zoom;
        params.span_x = span_x;
        params.span_y = span_x * 100.0 / 160.0;
        params.iteration_max = iter_max;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) =
            compute_reference_orbit(&params, None, true).expect("compute_reference_orbit failed");
        orbit
    }

    /// **G9.6 — le détecteur de fiabilité n'altère pas la boucle.** La variante
    /// trackée monomorphise la MÊME boucle avec un `ShadowTracker` au lieu de
    /// `NoObserve` : itérations, z final, rebases et sauts BLA doivent être
    /// bit-identiques sur toute une grille (bord chaotique). Deux tables :
    /// ε = 6e-8 (rayons larges → sauts BLA exercés) et ε = 2⁻⁵³ (production).
    /// Avec la table de production, le détecteur doit rester sobre : l'étude
    /// vs GMP (`quality::reliability_study`) mesure ~0,4 % de pixels flaggés
    /// sur seahorse, dont la moitié réellement faux — on borne à 2 %. (Avec
    /// ε = 6e-8 il flagge ~8 % : la troncature BLA y est réellement ~2⁻²⁴.)
    #[test]
    fn tracked_mandelbrot_loop_is_bit_identical_and_quiet() {
        // Seahorse 1e10 : orbite longue + bord chaotique (rebases).
        let (width, height, iter_max) = (64u32, 40u32, 4000u32);
        let (cx, cy, zoom) = (-0.743643887037158, 0.131825904205312, 1e10);
        let span_x = 4.0 / zoom;
        let span_y = span_x * height as f64 / width as f64;
        let orbit = make_ref_orbit(cx, cy, zoom, iter_max);
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        // Rayon BLA de production : max |dc| sur l'image (cf. `delta::bla_c_norm`).
        let c_norm = 0.5 * span_x.hypot(span_y);
        let run = |eps: f64| -> (u32, u32, u32) {
            let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, eps)
                .expect("BLA table build");
            let bla = &tables[0];
            let (mut rebases, mut jumps, mut flagged) = (0u32, 0u32, 0u32);
            for j in 0..height {
                for i in 0..width {
                    let dc = Complex64::new(
                        ((i as f64 + 0.5) / width as f64 - 0.5) * span_x,
                        ((j as f64 + 0.5) / height as f64 - 0.5) * span_y,
                    );
                    let limits = PixelLoopLimits::uncapped(iter_max, 25.0);
                    let plain = iterate_pixel_unified_mandelbrot(&orbit, bla, dc, limits);
                    let (tracked, tracker) =
                        iterate_pixel_unified_mandelbrot_tracked(&orbit, bla, dc, limits, eps);
                    assert_eq!(plain.iteration, tracked.iteration, "px ({i},{j})");
                    assert_eq!(plain.z_final.re.to_bits(), tracked.z_final.re.to_bits());
                    assert_eq!(plain.z_final.im.to_bits(), tracked.z_final.im.to_bits());
                    assert_eq!(plain.rebase_count, tracked.rebase_count);
                    assert_eq!(plain.bla_steps, tracked.bla_steps);
                    rebases += plain.rebase_count;
                    jumps += plain.bla_steps;
                    if !(tracker.error_bound()
                        < super::super::reliability::DEFAULT_RUNAWAY as f32)
                    {
                        flagged += 1;
                    }
                }
            }
            (rebases, jumps, flagged)
        };
        let (rebases, jumps, _) = run(6e-8);
        // Garde anti-vacuité : la grille exerce rebases ET sauts BLA.
        assert!(rebases > 0 && jumps > 0, "rebases={rebases} jumps={jumps}");
        let (_, _, flagged) = run(1.0 / (1u64 << 53) as f64);
        assert!(
            flagged * 50 <= width * height,
            "détecteur trop bavard : {flagged}/{} flaggés",
            width * height
        );
    }

    /// Boucle tracée compilée `avx2,fma` (aiguillage des binaires baseline)
    /// == boucle compilée pour la cible, au bit près : compte, z, rebases,
    /// sauts BLA ET borne du traqueur. Sans objet sur un CPU sans AVX2/FMA.
    #[test]
    fn avx2_tracked_loop_matches_baseline_loop() {
        // Sans objet dans un binaire déjà compilé avec AVX2 + FMA (pas de copie).
        #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return;
            }
            fn check<K: DirectKernel>(kernel: K, ty: FractalType, julia: bool) -> (u32, u32) {
                let (width, height, iter_max) = (40u32, 28u32, 4000u32);
                let (cx, cy, zoom) = match (ty, julia) {
                    (FractalType::Mandelbrot, false) => (-0.743643887037158, 0.131825904205312, 1e10),
                    // Point fixe répulsif de c = -0.8+0.156i (bord de Julia).
                    (FractalType::Mandelbrot, true) => {
                        let s = Complex64::new(-0.8, 0.156);
                        let f = (Complex64::new(1.0, 0.0) + (Complex64::new(1.0, 0.0) - s * 4.0).sqrt()) * 0.5;
                        (f.re, f.im, 1e6)
                    }
                    (FractalType::BurningShip, _) => (-1.7492060, -0.0286762, 1e3),
                    _ => (-0.7, 0.15, 1e3),
                };
                let span_x = 4.0 / zoom;
                let span_y = span_x * height as f64 / width as f64;
                let fty = if julia { FractalType::Julia } else { ty };
                let mut p = default_params_for_type(fty, width, height);
                p.center_x = cx;
                p.center_y = cy;
                p.span_x = span_x;
                p.span_y = span_y;
                p.iteration_max = iter_max;
                p.engine.algorithm_mode = AlgorithmMode::Perturbation;
                p.bailout = 25.0;
                p.seed = if julia { Complex64::new(-0.8, 0.156) } else { Complex64::new(0.0, 0.0) };
                let (orbit, _, _) = compute_reference_orbit(&p, None, true).expect("orbite");
                let formula = compile_formula(fty, 2.0).unwrap();
                let c_norm = 0.5 * span_x.hypot(span_y);
                let eps = 6e-8;
                let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, eps)
                    .expect("BLA table build");
                let bla = &tables[0];
                let limits = PixelLoopLimits::uncapped(iter_max, 25.0);
                let (mut rebases, mut jumps) = (0u32, 0u32);
                for j in 0..height {
                    for i in 0..width {
                        let d = Complex64::new(
                            ((i as f64 + 0.5) / width as f64 - 0.5) * span_x,
                            ((j as f64 + 0.5) / height as f64 - 0.5) * span_y,
                        );
                        let (dc, d0) = if julia { (Complex64::new(0.0, 0.0), d) } else { (d, Complex64::new(0.0, 0.0)) };
                        let u = untracked_loop_body(kernel, &orbit, bla, dc, d0, limits);
                        // SAFETY : AVX2 + FMA détectés.
                        let v = unsafe { untracked_loop_avx2(kernel, &orbit, bla, dc, d0, limits) };
                        assert_eq!((u.iteration, u.rebase_count, u.bla_steps), (v.iteration, v.rebase_count, v.bla_steps));
                        assert_eq!((u.z_final.re.to_bits(), u.z_final.im.to_bits()), (v.z_final.re.to_bits(), v.z_final.im.to_bits()));
                        let (a, ta) = tracked_loop_body(kernel, &orbit, bla, dc, d0, limits, eps);
                        // SAFETY : AVX2 + FMA détectés.
                        let (b, tb) = unsafe { tracked_loop_avx2(kernel, &orbit, bla, dc, d0, limits, eps) };
                        let at = format!("{ty:?} julia={julia} px ({i},{j})");
                        assert_eq!(a.iteration, b.iteration, "{at}");
                        assert_eq!(a.z_final.re.to_bits(), b.z_final.re.to_bits(), "{at}");
                        assert_eq!(a.z_final.im.to_bits(), b.z_final.im.to_bits(), "{at}");
                        assert_eq!(a.rebase_count, b.rebase_count, "{at}");
                        assert_eq!(a.bla_steps, b.bla_steps, "{at}");
                        assert_eq!(ta.error_bound().to_bits(), tb.error_bound().to_bits(), "{at}");
                        rebases += a.rebase_count;
                        jumps += a.bla_steps;
                    }
                }
                (rebases, jumps)
            }
            let (r, j) = check(MandelbrotKernel, FractalType::Mandelbrot, false);
            assert!(r > 0 && j > 0, "Mandelbrot rebases={r} jumps={j}");
            for (r, j) in [
                check(JuliaKernel, FractalType::Mandelbrot, true),
                check(BurningShipKernel, FractalType::BurningShip, false),
                check(TricornKernel, FractalType::Tricorn, false),
            ] {
                assert!(r + j > 0, "anti-vacuité : rebases={r} jumps={j}");
            }
        }
    }

    /// **G4 jalon 5 — verrou GMP des hybrides genuine en perturbation.**
    ///
    /// Le SEUL ground truth valable pour un hybride multi-phase est le GMP
    /// par-pixel qui CYCLE les phases (`GmpInterpState`) : le f64-std diverge
    /// par chaos sur bord hirsute (mesuré : 4 %→85 % de désaccord entre 300 et
    /// 2000 iters, sans qu'aucun des deux côtés soit « vrai »), et
    /// `iterate_point_mpc` est z²+c hardcodé. Ici : grille de dc autour d'un
    /// centre [M,BS] à 3e10 (structure réelle, trouvée par zoom-hunt),
    /// perturbation multi-phase (réfs par phase + tracking F3) vs itération
    /// GMP-256 par point. Avant le fix jalon 5 (désync phase/référence au
    /// rebase + réf dd z²+c), l'image était UNIFORME (100 % faux).
    /// Grille de dc → (exact, off1, worse, max_diff) : perturbation bytecode
    /// vs GMP par-point cyclant les phases (`GmpInterpState`, même interpréteur
    /// que l'orbite référence). Instrument des verrous hybrides jalon 5.
    fn grid_vs_gmp_cycling(
        label: &str,
        phases: Option<Vec<FractalType>>,
        opcodes: Option<&str>,
        cx: &str,
        cy: &str,
        zoom: f64,
        iter_max: u32,
    ) -> (u32, u32, u32, u32, i64, u32) {
        use crate::fractal::bytecode::formula_for_params;
        use rug::{Assign, Complex as GmpComplex};

        let width = 160u32;
        let height = 100u32;
        let span_x = 4.0 / zoom;
        let span_y = span_x * height as f64 / width as f64;

        let mut params = default_params_for_type(FractalType::Mandelbrot, width, height);
        params.center_x = cx.parse().unwrap();
        params.center_y = cy.parse().unwrap();
        params.center_x_hp = Some(cx.into());
        params.center_y_hp = Some(cy.into());
        params.span_x = span_x;
        params.span_y = span_y;
        params.iteration_max = iter_max;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        params.formula.hybrid_phases = phases;
        params.formula.hybrid_opcodes = opcodes.map(str::to_string);

        let (orbit, _, _) =
            compute_reference_orbit(&params, None, false).expect("compute_reference_orbit failed");
        let formula = formula_for_params(&params).expect("formula");
        assert_eq!(
            orbit.hybrid_phase_refs.len() + 1,
            formula.phases.len().max(1),
            "réfs par phase manquantes"
        );
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        // Configuration PRODUCTION (jalon 5b) : tables BLA cyclées PAR PHASE
        // (mirror build_bla_entry, epsilon 2⁻⁵³) + appel direct de la boucle
        // multi-phase — la grille exerce le path BLA réel, pas le fallback &[].
        const F64_BLA_EPSILON: f64 = 1.0 / (1u64 << 53) as f64;
        let n_phases = formula.phases.len();
        let phase_tables: Vec<BlaTableUnified> = (0..n_phases)
            .map(|p| {
                let orbit_p = if p == 0 {
                    &orbit
                } else {
                    &orbit.hybrid_phase_refs[p - 1]
                };
                BlaTableUnified::build_cycled(
                    &orbit_p.z_ref_f64,
                    &formula,
                    p,
                    c_norm,
                    F64_BLA_EPSILON,
                )
            })
            .collect();

        let prec = crate::fractal::perturbation::compute_perturbation_precision_bits(&params);
        let bailout_sqr = params.bailout * params.bailout;

        let (mut total, mut exact, mut off_by_1, mut worse) = (0u32, 0u32, 0u32, 0u32);
        let mut max_diff = 0i64;
        let (mut gmp_min, mut gmp_max) = (u32::MAX, 0u32);
        for gj in 0..10 {
            for gi in 0..16 {
                let dx = ((gi as f64 + 0.5) / 16.0 - 0.5) * span_x;
                let dy = ((gj as f64 + 0.5) / 10.0 - 0.5) * span_y;
                let dc = Complex64::new(dx, dy);

                let res = iterate_pixel_unified_multi_phase(
                    &orbit,
                    &phase_tables,
                    &formula,
                    orbit.cref,
                    dc,
                    Complex64::new(0.0, 0.0),
                    PixelLoopLimits::uncapped(iter_max, params.bailout),
                );

                // Avec traqueur : même résultat au bit près.
                let (tracked, _) = iterate_pixel_unified_multi_phase_tracked(
                    &orbit,
                    &phase_tables,
                    &formula,
                    orbit.cref,
                    dc,
                    Complex64::new(0.0, 0.0),
                    PixelLoopLimits::uncapped(iter_max, params.bailout),
                    F64_BLA_EPSILON,
                )
                .expect("formule suivable");
                assert_eq!(
                    (res.iteration, res.z_final.re.to_bits(), res.z_final.im.to_bits(), res.bla_steps),
                    (
                        tracked.iteration,
                        tracked.z_final.re.to_bits(),
                        tracked.z_final.im.to_bits(),
                        tracked.bla_steps
                    ),
                    "{label} : le traqueur change le pixel ({gi}, {gj})"
                );

                let mut c_px = GmpComplex::with_val(prec, (dx, dy));
                c_px += &orbit.cref_gmp;
                let mut st = crate::fractal::bytecode::GmpInterpState::new(
                    prec,
                    GmpComplex::with_val(prec, (0.0, 0.0)),
                );
                let mut n_gmp = iter_max;
                let mut n = 0u32;
                let mut norm = rug::Float::with_val(prec, 0);
                while n < iter_max {
                    // |z|² >= bailout² → escape à n (convention tête-de-boucle
                    // du pixel loop).
                    norm.assign(st.z.real() * st.z.real());
                    norm += GmpComplex::with_val(prec, (st.z.imag() * st.z.imag(), 0)).real();
                    if norm.to_f64() >= bailout_sqr {
                        n_gmp = n;
                        break;
                    }
                    st.step(&formula, &c_px);
                    n += 1;
                }

                gmp_min = gmp_min.min(n_gmp);
                gmp_max = gmp_max.max(n_gmp);
                let diff = (res.iteration as i64 - n_gmp as i64).abs();
                total += 1;
                if diff == 0 {
                    exact += 1;
                } else if diff == 1 {
                    off_by_1 += 1;
                } else {
                    worse += 1;
                }
                max_diff = max_diff.max(diff);
            }
        }
        eprintln!(
            "[GRID-GMP {label}] total={total} exact={exact} off1={off_by_1} worse={worse} max_diff={max_diff} gmp_iters={gmp_min}..{gmp_max}"
        );
        (total, exact, off_by_1, worse, max_diff, gmp_max - gmp_min)
    }

    /// **G4 jalon 5 — verrou GMP des hybrides genuine en perturbation.**
    ///
    /// Le SEUL ground truth valable pour un hybride multi-phase est le GMP
    /// par-pixel qui CYCLE les phases (le f64-std diverge par chaos sur bord
    /// hirsute : 4 %→85 % de désaccord entre 300 et 2000 iters, et
    /// `iterate_point_mpc` est z²+c hardcodé). Contrôles imprimés : [M,M] à un
    /// bord M (mécanique multi-phase, dynamique douce) et [M,BS] (hérite la
    /// sensibilité hirsute BS, cf. G3 : presets BS-famille sur frontières
    /// LISSES uniquement). Avant le fix jalon 5 (désync phase/réf au rebase +
    /// réf dd z²+c), [M,BS] rendait UNIFORME (0 % de structure).
    #[test]
    fn multi_phase_perturbation_matches_gmp_per_pixel() {
        // Contrôle : [M,M] au bord seahorse — multi-phase mécanique, chaos M.
        // iter_max 2000 : à 800 la vue seahorse @3e10 est TOUT intérieur
        // (800..800) → le verrou passait à vide (découvert en posant la garde
        // anti-vacuité, 2026-07-18). À 2000 la majorité escape (~1220 avg).
        let (t_mm, e_mm, o_mm, _w_mm, _m_mm, s_mm) = grid_vs_gmp_cycling(
            "MM@3e10",
            Some(vec![FractalType::Mandelbrot, FractalType::Mandelbrot]),
            None,
            "-0.743643887037158704752191506114774",
            "0.131825904205311970493132056385139",
            3e10,
            2000,
        );
        assert!(s_mm >= 10, "grille [M,M] dégénérée (spread={s_mm})");
        // Hybride genuine : [M,BS] (bord hirsute BS-famille).
        let (t_bs, e_bs, o_bs, _w_bs, _m_bs, s_bs) = grid_vs_gmp_cycling(
            "MBS@3e10",
            Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]),
            None,
            "-0.4744047619051931",
            "-0.6327380952385265",
            3e10,
            800,
        );
        assert!(s_bs >= 10, "grille [M,BS] dégénérée (spread={s_bs})");
        // [M,M] : dynamique M douce → quasi-exactitude exigée.
        assert!(
            (e_mm + o_mm) as f64 >= t_mm as f64 * 0.97,
            "[M,M] vs GMP cyclant : exact+off1={}/{}",
            e_mm + o_mm,
            t_mm
        );
        // [M,BS] : bord hirsute — la MAJORITÉ doit être exacte (avant fix :
        // 0 % de structure, uniforme). Le résidu est le plancher chaos f64
        // (même classe que les frontières hirsutes single-phase, cf. G3).
        assert!(
            e_bs as f64 >= t_bs as f64 * 0.50,
            "[M,BS] vs GMP cyclant : exact={}/{} off1={}",
            e_bs,
            t_bs,
            o_bs
        );
    }

    /// **G4 Op::Rot — verrou GMP des formules opcodes avec rotation.**
    ///
    /// Une formule `rot{θ}` n'a AUCUN équivalent `hybrid_phases` : le seul
    /// ground truth est le GMP par-pixel cyclant (GmpInterpState gère Op::Rot).
    /// Deux contrôles au même protocole que le verrou multi-phase :
    /// - single-phase `sqr rot{30} add` (z' = R·z² + c, CONFORME — dynamique
    ///   douce type M) au bord seahorse → quasi-exactitude exigée ;
    /// - genuine 2-phases `sqr rot{30} add absx absy sqr add` (rot-Mandel ⊕
    ///   BS, non-conforme via les plis abs) → majorité exacte (résidu =
    ///   plancher chaos f64, classe hirsute G3).
    #[test]
    fn opcodes_rot_perturbation_matches_gmp_per_pixel() {
        // Centres trouvés par zoom-hunt (2026-07-18) : vues à VRAIE structure
        // (442 / 361 couleurs à 3e10, escapes < 800 iters) — indispensable, la
        // garde anti-vacuité ci-dessous a montré qu'un centre arbitraire donne
        // une grille uniforme qui valide à vide.
        let (t_r, e_r, o_r, _w_r, _m_r, s_r) = grid_vs_gmp_cycling(
            "ROT30@3e10",
            None,
            Some("sqr rot{30} add"),
            "-0.530231463251894682062709821991976701834255771",
            "-0.891369642680984335400552917639371990525318402",
            3e10,
            800,
        );
        // Genuine 2-phases rot⊕BS (aucune conjugaison possible : plis abs).
        let (t_rb, e_rb, o_rb, _w_rb, _m_rb, s_rb) = grid_vs_gmp_cycling(
            "ROT30+BS@3e10",
            None,
            Some("sqr rot{30} add absx absy sqr add"),
            "0.318374239329688913564690459907790553408524326",
            "-1.39581666762444131506360484710213194042097119",
            3e10,
            800,
        );
        // Anti-vacuité : une grille où tous les points GMP escapent au même
        // iter (vue uniforme) validerait à vide — exiger un vrai spread.
        assert!(s_r >= 10, "grille rot30 dégénérée (spread={s_r})");
        assert!(s_rb >= 10, "grille rot30+BS dégénérée (spread={s_rb})");
        // rot conforme (dynamique M douce) : quasi-exactitude exigée.
        assert!(
            (e_r + o_r) as f64 >= t_r as f64 * 0.97,
            "rot30 vs GMP cyclant : exact+off1={}/{}",
            e_r + o_r,
            t_r
        );
        // rot⊕BS : plis abs → majorité exacte (résidu = plancher chaos f64).
        assert!(
            e_rb as f64 >= t_rb as f64 * 0.50,
            "rot30+BS vs GMP cyclant : exact={}/{} off1={}",
            e_rb,
            t_rb,
            o_rb
        );
    }

    /// Diagnostic (--ignored) : hybride GENUINE deep [M,BS] @ 1e30 vs GMP
    /// cyclant — valide end-to-end le stack G4 complet (réfs par phase
    /// atom-tronquées MAT2 non-conformes + tables BLA cyclées + tracking de
    /// phase). Coordonnée trouvée par zoom-hunt HP (structure réelle, 567
    /// couleurs). ~30 s (GMP 30k iters × 160 points).
    #[test]
    #[ignore]
    fn multi_phase_deep_e30_genuine_diagnostic() {
        let (t, e, o1, w, m, _s) = grid_vs_gmp_cycling(
            "MBS@1e30",
            Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]),
            None,
            "-0.47440476190400262380952380952382565777042389143502987280953675508499145507812500",
            "-0.63273809523733602380952380952382565777042389143502987280953675508499145507812500",
            1e30,
            30000,
        );
        eprintln!("[E30-GENUINE] total={t} exact={e} off1={o1} worse={w} max={m}");
    }

    /// Diagnostic (--ignored) : stabilité du ground truth GMP sur la grille
    /// [M,BS] — itère chaque point à 256 ET 512 bits et compte les désaccords
    /// ENTRE LES DEUX VÉRITÉS. Des points truth-instables = scène au-delà de la
    /// sensibilité de précision (classe « hirsute » G3) : le résidu du verrou
    /// principal sur ces points n'est PAS attribuable au pixel loop.
    #[test]
    #[ignore]
    fn multi_phase_truth_stability_diagnostic() {
        use crate::fractal::bytecode::formula_for_params;
        use rug::{Assign, Complex as GmpComplex};

        let iter_max = 800u32;
        let zoom = 3e10;
        let span_x = 4.0 / zoom;
        let span_y = span_x * 100.0 / 160.0;
        let mut params = default_params_for_type(FractalType::Mandelbrot, 160, 100);
        params.center_x_hp = Some("-0.4744047619051931".into());
        params.center_y_hp = Some("-0.6327380952385265".into());
        params.span_x = span_x;
        params.span_y = span_y;
        params.iteration_max = iter_max;
        params.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
        let formula = formula_for_params(&params).expect("formula");
        let bailout_sqr = params.bailout * params.bailout;

        let truth = |prec: u32, dx: f64, dy: f64| -> u32 {
            let cx = rug::Float::parse(params.center_x_hp.as_deref().unwrap()).unwrap();
            let cy = rug::Float::parse(params.center_y_hp.as_deref().unwrap()).unwrap();
            let mut c_px = GmpComplex::with_val(prec, (dx, dy));
            c_px += GmpComplex::with_val(
                prec,
                (
                    rug::Float::with_val(prec, cx),
                    rug::Float::with_val(prec, cy),
                ),
            );
            let mut st = crate::fractal::bytecode::GmpInterpState::new(
                prec,
                GmpComplex::with_val(prec, (0.0, 0.0)),
            );
            let mut n = 0u32;
            let mut norm = rug::Float::with_val(prec, 0);
            while n < iter_max {
                norm.assign(st.z.real() * st.z.real());
                norm += GmpComplex::with_val(prec, (st.z.imag() * st.z.imag(), 0)).real();
                if norm.to_f64() >= bailout_sqr {
                    return n;
                }
                st.step(&formula, &c_px);
                n += 1;
            }
            iter_max
        };

        let (mut unstable, mut total) = (0u32, 0u32);
        for gj in 0..10 {
            for gi in 0..16 {
                let dx = ((gi as f64 + 0.5) / 16.0 - 0.5) * span_x;
                let dy = ((gj as f64 + 0.5) / 10.0 - 0.5) * span_y;
                let a = truth(256, dx, dy);
                let b = truth(512, dx, dy);
                total += 1;
                if a != b {
                    unstable += 1;
                }
            }
        }
        eprintln!("[TRUTH-STAB MBS@3e10] truth256≠truth512 : {unstable}/{total}");
    }

    /// Diagnostic (--ignored) : attribution du résidu [M,BS] — bruit inhérent
    /// vs bug systématique. Rend la MÊME grille absolue avec deux références
    /// différentes (centre décalé de ~span/3). Points dont la réponse CHANGE
    /// avec la référence = dominés par le bruit f64 du delta (chaque réf = une
    /// réalisation de bruit) ; stables mais ≠ vérité = systématique.
    #[test]
    #[ignore]
    fn multi_phase_reference_sensitivity_diagnostic() {
        use crate::fractal::bytecode::formula_for_params;
        use rug::{Assign, Complex as GmpComplex, Float};

        let iter_max = 800u32;
        let zoom = 3e10;
        let span_x = 4.0 / zoom;
        let span_y = span_x * 100.0 / 160.0;
        let cx_hp = "-0.4744047619051931";
        let cy_hp = "-0.6327380952385265";

        let build = |cx_hp: &str, cy_hp: &str| {
            let mut params = default_params_for_type(FractalType::Mandelbrot, 160, 100);
            params.center_x = cx_hp.parse().unwrap();
            params.center_y = cy_hp.parse().unwrap();
            params.center_x_hp = Some(cx_hp.into());
            params.center_y_hp = Some(cy_hp.into());
            params.span_x = span_x;
            params.span_y = span_y;
            params.iteration_max = iter_max;
            params.engine.algorithm_mode = AlgorithmMode::Perturbation;
            params.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
            let (orbit, _, _) = compute_reference_orbit(&params, None, false).expect("orbit");
            (params, orbit)
        };

        // Réf 1 : centre nominal. Réf 2 : centre décalé (span/3, span/7).
        let shift_x = span_x / 3.0;
        let shift_y = span_y / 7.0;
        let prec = 256u32;
        let cx2 = {
            let v = Float::with_val(prec, Float::parse(cx_hp).unwrap()) + shift_x;
            v.to_string_radix(10, None)
        };
        let cy2 = {
            let v = Float::with_val(prec, Float::parse(cy_hp).unwrap()) + shift_y;
            v.to_string_radix(10, None)
        };
        let (params1, orbit1) = build(cx_hp, cy_hp);
        let (_params2, orbit2) = build(&cx2, &cy2);
        let formula = formula_for_params(&params1).expect("formula");
        let c_norm = (orbit1.cref.re * orbit1.cref.re + orbit1.cref.im * orbit1.cref.im).sqrt();
        let t1 =
            build_bla_table_for_formula(&formula, &orbit1.z_ref_f64, c_norm, 6e-8).expect("bla1");
        let t2 =
            build_bla_table_for_formula(&formula, &orbit2.z_ref_f64, c_norm, 6e-8).expect("bla2");

        let bailout_sqr = params1.bailout * params1.bailout;
        let truth = |dx: f64, dy: f64| -> u32 {
            let mut c_px = GmpComplex::with_val(prec, (dx, dy));
            c_px += &orbit1.cref_gmp;
            let mut st = crate::fractal::bytecode::GmpInterpState::new(
                prec,
                GmpComplex::with_val(prec, (0.0, 0.0)),
            );
            let mut n = 0u32;
            let mut norm = Float::with_val(prec, 0);
            while n < iter_max {
                norm.assign(st.z.real() * st.z.real());
                norm += GmpComplex::with_val(prec, (st.z.imag() * st.z.imag(), 0)).real();
                if norm.to_f64() >= bailout_sqr {
                    return n;
                }
                st.step(&formula, &c_px);
                n += 1;
            }
            iter_max
        };

        let (mut both_ok, mut noise, mut systematic, mut total_bad) = (0u32, 0u32, 0u32, 0u32);
        for gj in 0..10 {
            for gi in 0..16 {
                let dx = ((gi as f64 + 0.5) / 16.0 - 0.5) * span_x;
                let dy = ((gj as f64 + 0.5) / 10.0 - 0.5) * span_y;
                let run = |orbit: &crate::fractal::perturbation::orbit::ReferenceOrbit,
                           bla: &BlaTableUnified,
                           dcx: f64,
                           dcy: f64| {
                    iterate_pixel_unified_full(
                        orbit,
                        bla,
                        &formula,
                        orbit.cref,
                        Complex64::new(dcx, dcy),
                        Complex64::new(0.0, 0.0),
                        PixelLoopLimits::uncapped(iter_max, params1.bailout),
                        UnifiedOptions::default(),
                    )
                    .iteration
                };
                let n1 = run(&orbit1, &t1[0], dx, dy);
                let n2 = run(&orbit2, &t2[0], dx - shift_x, dy - shift_y);
                let nt = truth(dx, dy);
                if n1 == nt && n2 == nt {
                    both_ok += 1;
                } else {
                    total_bad += 1;
                    if n1 != n2 {
                        noise += 1; // réponse dépend de la réf → plancher bruit
                    } else {
                        systematic += 1; // stable mais faux → suspect
                    }
                }
            }
        }
        eprintln!(
            "[REF-SENS MBS@3e10] both_exact={both_ok} bad={total_bad} (noise={noise} systematic={systematic})"
        );
    }

    /// Render une image complète Mandelbrot zoom 1e6 via le pixel loop
    /// unifié, sauvegarde-la, et diffe vs la golden legacy
    /// `tests/golden/mandelbrot_perturb_1e6.png`.
    ///
    /// Cette comparaison est *le* test de Session C : si le diff est faible
    /// (<1% pixels), l'unified path produit une image visuellement
    /// équivalente à legacy. Si gros, on a quantifié le travail restant.
    ///
    /// Le test ne fait PAS échouer le build sur diff > 0 — il rapporte.
    #[test]
    fn render_full_image_vs_legacy_golden() {
        use crate::color::palettes::{color_for_pixel_with_lut, PaletteLut};
        use crate::fractal::OutColoringMode;

        let width = 160u32;
        let height = 100u32;
        let iter_max = 1500u32;
        let cx = -1.7693831791955;
        let cy = 0.004236847918736;
        let zoom = 1e6;
        let span_x = 4.0 / zoom;
        let span_y = span_x * height as f64 / width as f64;

        let orbit = make_ref_orbit(cx, cy, zoom, iter_max);
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8)
            .expect("BLA table build");
        let bla = &tables[0];

        // Render
        let mut pixels: Vec<u8> = Vec::with_capacity((width * height * 4) as usize);
        let palette = PaletteLut::new(
            6, // Plasma
            crate::fractal::ColorSpace::Rgb,
        );

        for j in 0..height {
            for i in 0..width {
                let dx = ((i as f64 + 0.5) / width as f64 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / height as f64 - 0.5) * span_y;
                let dc = Complex64::new(dx, dy);

                let res = iterate_pixel_unified_mandelbrot(
                    &orbit,
                    bla,
                    dc,
                    PixelLoopLimits::uncapped(iter_max, 4.0),
                );

                // Coloriage via la fonction de production (mêmes constantes
                // que default_params_for_type pour Mandelbrot : palette 6 (Plasma),
                // color_repeat 40, OutColoringMode::Smooth, ColorSpace::Rgb).
                let (r, g, b) = color_for_pixel_with_lut(
                    res.iteration,
                    res.z_final,
                    iter_max,
                    6,   // palette index Plasma
                    40,  // color_repeat
                    0.0, // color_offset neutre
                    OutColoringMode::Smooth,
                    crate::fractal::ColorSpace::Rgb,
                    None,  // orbit
                    None,  // distance
                    false, // interior_flag_encoded
                    Some(&palette),
                );
                pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }

        // Save the unified-render output
        let unified_path = std::env::temp_dir().join("mandelbrot_perturb_1e6_unified.png");
        let buf = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(width, height, pixels.clone())
            .expect("buffer build");
        buf.save(&unified_path).expect("save unified png");

        // Diff vs legacy golden
        let golden_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/golden/mandelbrot_perturb_1e6.png");
        let golden = image::open(&golden_path)
            .expect("open golden")
            .to_rgba8()
            .into_raw();

        assert_eq!(
            golden.len(),
            pixels.len(),
            "Tailles différentes : golden {} vs unified {}",
            golden.len(),
            pixels.len()
        );

        // Stats supplémentaires : combien de pixels utilisent la BLA ?
        let mut total_bla_steps = 0u64;
        let mut total_rebase = 0u64;
        let mut total_iter = 0u64;
        for j in 0..height {
            for i in 0..width {
                let dx = ((i as f64 + 0.5) / width as f64 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / height as f64 - 0.5) * span_y;
                let res = iterate_pixel_unified_mandelbrot(
                    &orbit,
                    bla,
                    Complex64::new(dx, dy),
                    PixelLoopLimits::uncapped(iter_max, 4.0),
                );
                total_bla_steps += res.bla_steps as u64;
                total_rebase += res.rebase_count as u64;
                total_iter += res.iteration as u64;
            }
        }

        let mut diffs = 0usize;
        let mut total_abs_diff = 0u64;
        let mut heavy_diff = 0usize;
        for (g, u) in golden.chunks_exact(4).zip(pixels.chunks_exact(4)) {
            if g != u {
                diffs += 1;
            }
            let mut max_chan = 0u8;
            for k in 0..3 {
                let d = (g[k] as i64 - u[k] as i64).unsigned_abs() as u8;
                total_abs_diff += d as u64;
                if d > max_chan {
                    max_chan = d;
                }
            }
            if max_chan > 50 {
                heavy_diff += 1;
            }
        }
        let total_pixels = (width * height) as usize;
        let mean_abs_diff = total_abs_diff as f64 / (total_pixels as f64 * 3.0);
        eprintln!(
            "Session C unified vs legacy golden (mandelbrot zoom 1e6) :\n  \
             {}/{} pixels diffèrent ({:.2}%), mean |diff|/canal = {:.2}/255\n  \
             pixels lourdement diff (>50/canal) : {}/{} ({:.2}%)\n  \
             stats unified : BLA steps total {}, rebases {}, iter sum {}\n  \
             Output: {}",
            diffs,
            total_pixels,
            100.0 * diffs as f64 / total_pixels as f64,
            mean_abs_diff,
            heavy_diff,
            total_pixels,
            100.0 * heavy_diff as f64 / total_pixels as f64,
            total_bla_steps,
            total_rebase,
            total_iter,
            unified_path.display()
        );
    }

    /// P1.3 — caps `max_perturb_iterations` / `max_bla_steps`. Quand un cap
    /// est atteint, la boucle sort avec `iteration < iteration_max` (le
    /// smooth coloring du caller le rend "échappé tard" plutôt qu'intérieur).
    /// Pour un pixel intérieur (centre de la cardioïde), avec caps=0 la boucle
    /// va jusqu'à iter_max ; avec un cap petit, elle s'arrête au cap.
    #[test]
    fn caps_max_perturb_iterations_truncates_interior_pixel() {
        let iter_max = 2000u32;
        let cx = 0.0;
        let cy = 0.0;
        let zoom = 1.0;
        let orbit = make_ref_orbit(cx, cy, zoom, iter_max);
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8)
            .expect("BLA table build");
        let bla = &tables[0];
        // Pixel intérieur (cardioïde principale) — sans cap, devrait atteindre iter_max.
        let dc = Complex64::new(0.0, 0.0);
        let res_uncapped = iterate_pixel_unified_mandelbrot(
            &orbit,
            bla,
            dc,
            PixelLoopLimits::uncapped(iter_max, 4.0),
        );
        assert_eq!(
            res_uncapped.iteration, iter_max,
            "expected interior pixel to reach iter_max without cap"
        );
        // Avec cap=200 raw perturbations, la boucle sort dès qu'on en a fait
        // 200 (les pas BLA ne comptent pas, mais à zoom 1.0 et centre 0 la BLA
        // ne sera pas particulièrement active non plus).
        let cap = 200u32;
        let res_capped = iterate_pixel_unified_mandelbrot(
            &orbit,
            bla,
            dc,
            PixelLoopLimits {
                max_perturb_iterations: cap,
                ..PixelLoopLimits::uncapped(iter_max, 4.0)
            },
        );
        assert!(
            res_capped.iteration < iter_max,
            "expected cap to truncate before iter_max, got {} >= {}",
            res_capped.iteration,
            iter_max
        );
    }

    /// Test le pixel loop unifié généralisé sur Burning Ship.
    /// Le delta-form gère les ops AbsX/AbsY via diffabs.
    #[test]
    fn unified_pixel_loop_burning_ship_zoom_100() {
        let iter_max = 800u32;
        let cx = -1.762f64;
        let cy = -0.028f64;
        let zoom = 100.0f64;
        let span_x = 4.0 / zoom;
        let span_y = span_x * 100.0 / 160.0;

        // ReferenceOrbit pour BurningShip
        let mut params = default_params_for_type(FractalType::BurningShip, 160, 100);
        params.center_x = cx;
        params.center_y = cy;
        params.span_x = span_x;
        params.span_y = span_y;
        params.iteration_max = iter_max;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&params, None, true).expect("ref orbit");

        let formula = compile_formula(FractalType::BurningShip, 2.0).unwrap();
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8)
            .expect("BLA table");
        let bla = &tables[0];

        // Itération directe BurningShip pour ref classification.
        let mut mismatches = 0usize;
        let mut total = 0usize;
        for i in (0..160).step_by(16) {
            for j in (0..100).step_by(10) {
                let dx = ((i as f64 + 0.5) / 160.0 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / 100.0 - 0.5) * span_y;
                let dc = Complex64::new(dx, dy);
                let c_abs = Complex64::new(cx + dx, cy + dy);

                let res = iterate_pixel_unified(
                    &orbit,
                    bla,
                    &formula,
                    orbit.cref,
                    dc,
                    Complex64::new(0.0, 0.0),
                    PixelLoopLimits::uncapped(iter_max, 4.0),
                );
                let escaped_unif = res.iteration < iter_max;

                let mut z = Complex64::new(0.0, 0.0);
                let mut nn = 0u32;
                while nn < iter_max && z.norm_sqr() < 16.0 {
                    let z_abs = Complex64::new(z.re.abs(), z.im.abs());
                    z = z_abs * z_abs + c_abs;
                    nn += 1;
                }
                let escaped_direct = nn < iter_max;
                if escaped_unif != escaped_direct {
                    mismatches += 1;
                    if mismatches <= 5 {
                        eprintln!(
                            "BS ({},{}) unif n={} esc={} | direct n={} esc={}",
                            i, j, res.iteration, escaped_unif, nn, escaped_direct
                        );
                    }
                }
                total += 1;
            }
        }
        eprintln!(
            "Unified loop BurningShip zoom 100 : {}/{} classifications matchent",
            total - mismatches,
            total
        );
        // BurningShip est non-conformal et hautement chaotique : tolérer
        // 1-2 pixels frontière sur 100 (cas typique : pixel à l'extrême
        // limite d'un minibrot).
        let mismatch_pct = 100.0 * mismatches as f64 / total as f64;
        assert!(
            mismatch_pct <= 5.0,
            "Trop de mismatches BS unified vs direct : {:.1}%",
            mismatch_pct
        );
    }

    /// Idem sur Tricorn.
    #[test]
    fn unified_pixel_loop_tricorn_zoom_50() {
        let iter_max = 500u32;
        let cx = -0.5f64;
        let cy = 0.1f64;
        let zoom = 50.0f64;
        let span_x = 4.0 / zoom;
        let span_y = span_x * 100.0 / 160.0;

        let mut params = default_params_for_type(FractalType::Tricorn, 160, 100);
        params.center_x = cx;
        params.center_y = cy;
        params.span_x = span_x;
        params.span_y = span_y;
        params.iteration_max = iter_max;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&params, None, true).expect("ref orbit");

        let formula = compile_formula(FractalType::Tricorn, 2.0).unwrap();
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8)
            .expect("BLA table");
        let bla = &tables[0];

        let mut mismatches = 0usize;
        let mut total = 0usize;
        for i in (0..160).step_by(16) {
            for j in (0..100).step_by(10) {
                let dx = ((i as f64 + 0.5) / 160.0 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / 100.0 - 0.5) * span_y;
                let dc = Complex64::new(dx, dy);
                let c_abs = Complex64::new(cx + dx, cy + dy);

                let res = iterate_pixel_unified(
                    &orbit,
                    bla,
                    &formula,
                    orbit.cref,
                    dc,
                    Complex64::new(0.0, 0.0),
                    PixelLoopLimits::uncapped(iter_max, 4.0),
                );
                let escaped_unif = res.iteration < iter_max;

                // Tricorn direct : (X - iY)² + C
                let mut z = Complex64::new(0.0, 0.0);
                let mut nn = 0u32;
                while nn < iter_max && z.norm_sqr() < 16.0 {
                    let conj = Complex64::new(z.re, -z.im);
                    z = conj * conj + c_abs;
                    nn += 1;
                }
                let escaped_direct = nn < iter_max;
                if escaped_unif != escaped_direct {
                    mismatches += 1;
                    if mismatches <= 5 {
                        eprintln!(
                            "Tricorn ({},{}) unif n={} esc={} | direct n={} esc={}",
                            i, j, res.iteration, escaped_unif, nn, escaped_direct
                        );
                    }
                }
                total += 1;
            }
        }
        eprintln!(
            "Unified loop Tricorn zoom 50 : {}/{} classifications matchent",
            total - mismatches,
            total
        );
        assert_eq!(mismatches, 0);
    }

    /// Sanity-check multi-phase : Formula::hybrid(vec![mandel_phase,
    /// mandel_phase]) = formula avec 2 phases identiques Mandelbrot. Le
    /// pixel loop doit produire le même résultat que la formule mono-phase
    /// Mandelbrot (modulo le path multi-phase qui n'utilise pas la BLA).
    /// Jalon 5 : l'orbite est bâtie avec `hybrid_phases` — le contrat du
    /// loop multi-phase exige les références PAR PHASE (`hybrid_phase_refs`).
    #[test]
    fn unified_multi_phase_identical_phases_eq_mono() {
        let iter_max = 300u32;
        let cx = -0.5f64;
        let cy = 0.0f64;
        let zoom = 1.0f64;
        let span_x = 4.0 / zoom;
        let span_y = span_x * 100.0 / 160.0;

        let orbit = {
            let mut params = default_params_for_type(FractalType::Mandelbrot, 160, 100);
            params.center_x = cx;
            params.center_y = cy;
            params.span_x = span_x;
            params.span_y = span_y;
            params.iteration_max = iter_max;
            params.engine.algorithm_mode = AlgorithmMode::Perturbation;
            params.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::Mandelbrot]);
            let (orbit, _, _) = compute_reference_orbit(&params, None, true)
                .expect("compute_reference_orbit failed");
            orbit
        };
        let mono = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let hybrid = Formula::hybrid(vec![mono.phases[0].clone(), mono.phases[0].clone()]);

        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables = build_bla_table_for_formula(&mono, &orbit.z_ref_f64, c_norm, 6e-8).unwrap();
        let bla = &tables[0];

        // Mono-phase et hybrid devraient donner la même classification.
        // Iter counts peuvent différer parce que multi-phase ne fait pas BLA.
        let mut classif_match = 0usize;
        let mut total = 0usize;
        for i in (0..160).step_by(20) {
            for j in (0..100).step_by(20) {
                let dx = ((i as f64 + 0.5) / 160.0 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / 100.0 - 0.5) * span_y;
                let dc = Complex64::new(dx, dy);

                let r_mono = iterate_pixel_unified(
                    &orbit,
                    bla,
                    &mono,
                    orbit.cref,
                    dc,
                    Complex64::new(0.0, 0.0),
                    PixelLoopLimits::uncapped(iter_max, 4.0),
                );
                let r_hybrid = iterate_pixel_unified(
                    &orbit,
                    bla,
                    &hybrid,
                    orbit.cref,
                    dc,
                    Complex64::new(0.0, 0.0),
                    PixelLoopLimits::uncapped(iter_max, 4.0),
                );
                let esc_mono = r_mono.iteration < iter_max;
                let esc_hybrid = r_hybrid.iteration < iter_max;
                if esc_mono == esc_hybrid {
                    classif_match += 1;
                }
                total += 1;
            }
        }
        assert_eq!(
            classif_match, total,
            "Hybrid avec 2 phases identiques doit classifier comme mono"
        );
    }

    /// À zoom 1e6, la classification doit matcher l'itération directe.
    #[test]
    fn unified_pixel_loop_mandelbrot_zoom_1e6() {
        let iter_max = 1500u32;
        let cx = -1.7693831791955;
        let cy = 0.004236847918736;
        let zoom = 1e6;
        let span_x = 4.0 / zoom;
        let span_y = span_x * 100.0 / 160.0;

        let orbit = make_ref_orbit(cx, cy, zoom, iter_max);
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        // c_norm pour la formule de merge BLA = |cref|
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8)
            .expect("BLA table build");
        let bla = &tables[0];

        let mut mismatches = 0usize;
        let mut total = 0usize;
        for i in (0..160).step_by(16) {
            for j in (0..100).step_by(10) {
                let dx = ((i as f64 + 0.5) / 160.0 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / 100.0 - 0.5) * span_y;
                let dc = Complex64::new(dx, dy);
                let c_abs = Complex64::new(cx + dx, cy + dy);

                let res = iterate_pixel_unified_mandelbrot(
                    &orbit,
                    bla,
                    dc,
                    PixelLoopLimits::uncapped(iter_max, 4.0),
                );
                let escaped_unif = res.iteration < iter_max;

                let mut z = Complex64::new(0.0, 0.0);
                let mut nn = 0u32;
                while nn < iter_max && z.norm_sqr() < 16.0 {
                    z = z * z + c_abs;
                    nn += 1;
                }
                let escaped_direct = nn < iter_max;

                if escaped_unif != escaped_direct {
                    mismatches += 1;
                    if mismatches <= 5 {
                        eprintln!(
                            "  ({},{}) unif n={} esc={} bla_steps={} rebase={} | direct n={} esc={}",
                            i, j, res.iteration, escaped_unif, res.bla_steps, res.rebase_count, nn, escaped_direct
                        );
                    }
                }
                total += 1;
            }
        }
        eprintln!(
            "Unified loop zoom 1e6 : {}/{} classifications matchent",
            total - mismatches,
            total
        );
        assert_eq!(
            mismatches, 0,
            "Unified pixel loop doit classifier comme l'itération directe"
        );
    }

    fn bits_eq(a: Complex64, b: Complex64) -> bool {
        a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits()
    }

    /// Verrou des noyaux statiques : chacun rend EXACTEMENT le δ que rend
    /// `DeltaState::step_delta_only` sur la phase compilée de sa famille —
    /// des deux côtés de chaque pli, zéros signés compris.
    #[test]
    fn static_kernels_match_delta_state() {
        fn check<K: DirectKernel>(kernel: K, ty: FractalType) {
            let formula = compile_formula(ty, 2.0).unwrap();
            let phase = &formula.phases[0];
            let vals = [0.7, -0.7, 0.3, -0.3, 1e-9, -1e-9, 0.0, -0.0, 1.5, -1.5];
            let deltas = [1e-3, -1e-3, 2.0, -2.0, 1e-12, -1e-12, 0.0, -0.0];
            let c_ref = Complex64::new(-0.3, 0.11);
            for &zr in &vals {
                for &zi in &vals {
                    for &dr in &deltas {
                        for &di in &deltas {
                            for dc in [Complex64::new(1e-4, -2e-4), Complex64::new(0.0, 0.0)] {
                                let (z, d) = (Complex64::new(zr, zi), Complex64::new(dr, di));
                                let mut st = DeltaState::new(z, d);
                                st.step_delta_only(phase, c_ref, dc);
                                let (got, _) = kernel.step(z, d, dc);
                                assert!(
                                    bits_eq(got, st.delta),
                                    "{ty:?} z={z:?} δ={d:?} dc={dc:?} : noyau {got:?} ≠ DeltaState {:?}",
                                    st.delta
                                );
                            }
                        }
                    }
                }
            }
        }
        check(BurningShipKernel, FractalType::BurningShip);
        check(TricornKernel, FractalType::Tricorn);
        // Les variantes Julia compilent la même phase.
        for (m, j) in [
            (FractalType::BurningShip, FractalType::BurningShipJulia),
            (FractalType::Tricorn, FractalType::TricornJulia),
        ] {
            assert_eq!(
                compile_formula(m, 2.0).unwrap().phases[0],
                compile_formula(j, 2.0).unwrap().phases[0]
            );
        }
    }

    /// Un pixel qui atteint `iteration_max` PILE sur le dernier point de la
    /// référence a FINI : il ne doit pas être marqué `ref_exhausted`. Sinon
    /// une vue entièrement intérieure (référence de longueur
    /// `iteration_max + 1`, ni périodique ni tronquée atom-domain, aucun
    /// rebase) marquait 100 % des pixels et le pipeline re-rendait toute la
    /// frame au tier dd pour rien (vue GUI réelle 264×156 : 5,0 → 0,41 s,
    /// identique au GMP pur). Boucle rapide ET boucle générique.
    #[test]
    fn pixel_finishing_on_last_reference_point_is_not_exhausted() {
        use crate::fractal::perturbation::{effective_pixel_size, orbit::compute_reference_orbit};
        let (width, height) = (24u32, 14u32);
        let iter_max = 6400u32;
        let mut params = default_params_for_type(FractalType::Mandelbrot, width, height);
        params.center_x_hp = Some(
            "-7.322647541723557040777984393348525446820125659278667935268758374491342856499556e-1"
                .into(),
        );
        params.center_y_hp = Some(
            "-2.080330180258656467872993792845119026332559583217740698709065928418477306435652e-1"
                .into(),
        );
        params.center_x = -0.7322647541723557;
        params.center_y = -0.2080330180258656;
        let span = 4.0 / 3.6237e13;
        params.span_x = span;
        params.span_y = span * height as f64 / width as f64;
        params.iteration_max = iter_max;
        params.bailout = 25.0;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&params, None, true).expect("orbite");
        // Garde anti-vacuité : la scène doit exercer exactement le cas fautif.
        assert_eq!(orbit.z_ref_f64.len(), iter_max as usize + 1);
        assert!(!orbit.atom_truncated && orbit.cycle_period == 0);
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let c_norm = effective_pixel_size(&params)
            * ((width as f64).powi(2) + (height as f64).powi(2)).sqrt();
        let limits = PixelLoopLimits {
            iteration_max: iter_max,
            bailout: 25.0,
            max_perturb_iterations: iter_max,
            max_bla_steps: iter_max,
        };
        let zero = Complex64::new(0.0, 0.0);
        // ε de production (2⁻⁵³) et ε large : selon la table, le dernier pas
        // est direct (cas fautif) ou BLA.
        for eps in [1.0 / (1u64 << 53) as f64, 6e-8] {
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, eps)
            .expect("table BLA");
        for j in 0..height {
            for i in 0..width {
                let dc = Complex64::new(
                    ((i as f64 + 0.5) / width as f64 - 0.5) * params.span_x,
                    ((j as f64 + 0.5) / height as f64 - 0.5) * params.span_y,
                );
                let fast = iterate_pixel_unified_mandelbrot(&orbit, &tables[0], dc, limits);
                let generic = iterate_pixel_unified_single_phase(
                    &orbit,
                    &tables[0],
                    &formula.phases[0],
                    orbit.cref,
                    dc,
                    zero,
                    limits,
                    UnifiedOptions {
                        enable_distance: true,
                        ..Default::default()
                    },
                );
                for (name, r) in [("rapide", &fast), ("générique", &generic)] {
                    assert_eq!(r.iteration, iter_max, "{name} ({i},{j})");
                    assert!(!r.ref_exhausted, "{name} ε {eps:e} ({i},{j}) marqué épuisé");
                }
            }
        }
        }
    }

    /// Verrou de bout de boucle : pour chaque famille à noyau statique, la
    /// boucle rapide rend bit pour bit (itération, z final, rebases, sauts
    /// BLA) ce que rend la boucle générique — atteinte en demandant la
    /// distance, qui désactive le dispatch rapide. Vues des presets QA.
    #[test]
    fn static_kernel_fast_path_matches_generic_loop() {
        use crate::fractal::perturbation::{effective_pixel_size, orbit::compute_reference_orbit};
        let (width, height) = (40u32, 40u32);
        let views = [
            (FractalType::BurningShip, -1.7492060, -0.0286762, 2000u32),
            (FractalType::Tricorn, -0.7, 0.15, 1500),
        ];
        // Plusieurs échelles par famille : au moins une doit montrer de la
        // structure (les vues profondes des presets sont uniformes à 40²).
        for (ty, cx, cy, iter_max) in views {
            let mut family_distinct = 0usize;
            let centers = [
                (cx, cy),
                (-0.5, 0.05),
                (0.2, 0.3),
                (-1.0, 0.05),
                (0.0, 0.6),
                (-0.1, -0.7),
            ];
            for (cx, cy) in centers {
            for zoom in [30.0f64, 1e3, 1e6] {
            let mut params = default_params_for_type(ty, width, height);
            params.center_x = cx;
            params.center_y = cy;
            let span = 4.0 / zoom;
            params.span_x = span;
            params.span_y = span;
            params.iteration_max = iter_max;
            params.bailout = 25.0;
            params.engine.algorithm_mode = AlgorithmMode::Perturbation;
            // Pas d'orbite exploitable à cette échelle (référence qui
            // s'évade d'emblée) : échelle suivante.
            let Some((orbit, _, _)) = compute_reference_orbit(&params, None, true) else {
                continue;
            };
            if orbit.z_ref_f64.len() < 16 {
                continue;
            }
            let formula = compile_formula(ty, 2.0).unwrap();
            let c_norm = effective_pixel_size(&params)
                * ((width as f64).powi(2) + (height as f64).powi(2)).sqrt();
            let limits = PixelLoopLimits {
                iteration_max: iter_max,
                bailout: 25.0,
                max_perturb_iterations: iter_max,
                max_bla_steps: iter_max,
            };
            let mut distinct = std::collections::BTreeSet::new();
            for eps in [6e-8f64, 1.0 / (1u64 << 53) as f64] {
                let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, eps)
                    .expect("table BLA");
                let bla = &tables[0];
                for j in 0..height {
                    for i in 0..width {
                        let dc = Complex64::new(
                            ((i as f64 + 0.5) / width as f64 - 0.5) * span,
                            ((j as f64 + 0.5) / height as f64 - 0.5) * span,
                        );
                        let zero = Complex64::new(0.0, 0.0);
                        let fast = iterate_pixel_unified_static_kernel(
                            &orbit,
                            bla,
                            &formula.phases[0],
                            dc,
                            zero,
                            limits,
                        )
                        .expect("noyau statique attendu");
                        let generic = iterate_pixel_unified_single_phase(
                            &orbit,
                            bla,
                            &formula.phases[0],
                            orbit.cref,
                            dc,
                            zero,
                            limits,
                            UnifiedOptions {
                                enable_distance: true,
                                ..Default::default()
                            },
                        );
                        assert!(
                            fast.iteration == generic.iteration
                                && bits_eq(fast.z_final, generic.z_final)
                                && fast.rebase_count == generic.rebase_count
                                && fast.bla_steps == generic.bla_steps
                                && fast.ref_exhausted == generic.ref_exhausted,
                            "{ty:?} ε {eps:e} pixel ({i},{j}) : rapide ({}, {:?}, rb {}, bla {}) \
                             ≠ générique ({}, {:?}, rb {}, bla {})",
                            fast.iteration,
                            fast.z_final,
                            fast.rebase_count,
                            fast.bla_steps,
                            generic.iteration,
                            generic.z_final,
                            generic.rebase_count,
                            generic.bla_steps
                        );
                        distinct.insert(fast.iteration);
                    }
                }
            }
            family_distinct = family_distinct.max(distinct.len());
            }
            }
            assert!(family_distinct > 8, "{ty:?} : vues uniformes ({family_distinct}), test vide");
        }
    }

    /// Verrou du fast-path Julia : la boucle inline (δ₀ ≠ 0, dc = 0) rend,
    /// bit pour bit, ce que rend la boucle générique `DeltaState`. Celle-ci est
    /// atteinte ici en demandant la distance (`enable_distance` désactive le
    /// dispatch rapide ; son pas propage la dérivée mais calcule le même δ,
    /// cf. `step_delta_only_is_bit_identical_to_step`). Deux tables BLA :
    /// ε large (sauts exercés) et ε de production.
    #[test]
    fn julia_fast_path_matches_generic_loop() {
        use crate::fractal::perturbation::{effective_pixel_size, orbit::compute_reference_orbit};
        let (width, height) = (48u32, 48u32);
        // Vue centrée sur le point fixe RÉPULSIF z* = (1 + √(1−4c))/2 : il est
        // sur l'ensemble de Julia, donc la vue a de la structure à tout zoom,
        // et l'orbite de référence finit par s'en échapper (rebases exercés).
        let seed = Complex64::new(-0.8, 0.156);
        let fixed = (Complex64::new(1.0, 0.0) + (Complex64::new(1.0, 0.0) - seed * 4.0).sqrt()) * 0.5;
        // Troisième vue : centre 0 (disque de Siegel), longue et lisse — c'est
        // elle qui exerce les sauts BLA.
        let origin = Complex64::new(0.0, 0.0);
        let mut total_jumps = 0u64;
        let mut max_distinct = 0usize;
        for (center, zoom, iter_max) in
            [(fixed, 1e10f64, 3000u32), (fixed, 1e6, 800), (origin, 1e10, 3000)]
        {
            let mut params = default_params_for_type(FractalType::Julia, width, height);
            params.center_x = center.re;
            params.center_y = center.im;
            params.seed = seed;
            let span = 4.0 / zoom;
            params.span_x = span;
            params.span_y = span;
            params.iteration_max = iter_max;
            params.bailout = 25.0;
            params.engine.algorithm_mode = AlgorithmMode::Perturbation;
            let (orbit, _, _) =
                compute_reference_orbit(&params, None, true).expect("orbite Julia");
            let formula = compile_formula(FractalType::Julia, 2.0).unwrap();
            let c_norm = effective_pixel_size(&params)
                * ((width as f64).powi(2) + (height as f64).powi(2)).sqrt();
            let limits = PixelLoopLimits {
                iteration_max: iter_max,
                bailout: 25.0,
                max_perturb_iterations: iter_max,
                max_bla_steps: iter_max,
            };
            let mut jumps = 0u64;
            let mut distinct = std::collections::BTreeSet::new();
            for eps in [6e-8f64, 1.0 / (1u64 << 53) as f64] {
                let tables =
                    build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, eps)
                        .expect("table BLA Julia");
                let bla = &tables[0];
                for j in 0..height {
                    for i in 0..width {
                        let d0 = Complex64::new(
                            ((i as f64 + 0.5) / width as f64 - 0.5) * span,
                            ((j as f64 + 0.5) / height as f64 - 0.5) * span,
                        );
                        let fast = iterate_pixel_unified_julia(&orbit, bla, d0, limits);
                        let generic = iterate_pixel_unified_single_phase(
                            &orbit,
                            bla,
                            &formula.phases[0],
                            params.seed,
                            Complex64::new(0.0, 0.0),
                            d0,
                            limits,
                            UnifiedOptions {
                                is_julia: true,
                                enable_distance: true,
                                ..Default::default()
                            },
                        );
                        assert!(
                            fast.iteration == generic.iteration
                                && fast.z_final.re.to_bits() == generic.z_final.re.to_bits()
                                && fast.z_final.im.to_bits() == generic.z_final.im.to_bits()
                                && fast.rebase_count == generic.rebase_count
                                && fast.bla_steps == generic.bla_steps
                                && fast.ref_exhausted == generic.ref_exhausted,
                            "zoom {zoom:e} ε {eps:e} pixel ({i},{j}) : fast ({}, {:?}, rb {}, bla {}) \
                             ≠ générique ({}, {:?}, rb {}, bla {})",
                            fast.iteration,
                            fast.z_final,
                            fast.rebase_count,
                            fast.bla_steps,
                            generic.iteration,
                            generic.z_final,
                            generic.rebase_count,
                            generic.bla_steps
                        );
                        jumps += fast.bla_steps as u64;
                        distinct.insert(fast.iteration);
                    }
                }
            }
            total_jumps += jumps;
            max_distinct = max_distinct.max(distinct.len());
        }
        // Anti-vacuité : au moins une vue structurée, et la BLA exercée.
        assert!(max_distinct > 8, "aucune vue structurée ({max_distinct} comptes distincts)");
        assert!(total_jumps > 0, "aucun saut BLA exercé");
    }

    /// **Détecteur de fiabilité Julia / Burning Ship / Tricorn : la boucle
    /// suivie est la MÊME boucle** (monomorphisée avec un `ShadowTracker`) —
    /// itérations, z final, rebases et sauts BLA bit-identiques à la boucle de
    /// production non suivie, sur des vues structurées, deux tables BLA
    /// (ε = 6e-8 : sauts exercés ; 2⁻⁵³ : production). Le traqueur doit rester
    /// sobre à ces zooms faibles (< 5 % de pixels emballés).
    #[test]
    fn tracked_family_loops_are_bit_identical() {
        use crate::fractal::perturbation::{effective_pixel_size, orbit::compute_reference_orbit};
        let (width, height) = (40u32, 40u32);
        let seed = Complex64::new(-0.8, 0.156);
        let fixed =
            (Complex64::new(1.0, 0.0) + (Complex64::new(1.0, 0.0) - seed * 4.0).sqrt()) * 0.5;
        let views = [
            (FractalType::BurningShip, Complex64::new(-1.7492060, -0.0286762), 1e3f64, 2000u32),
            (FractalType::BurningShip, Complex64::new(-0.5, 0.05), 1e3, 2000),
            (FractalType::Tricorn, Complex64::new(-0.7, 0.15), 1e3, 1500),
            (FractalType::Tricorn, Complex64::new(-0.1, -0.7), 1e3, 1500),
            (FractalType::Julia, fixed, 1e6, 800),
            (FractalType::Julia, Complex64::new(0.0, 0.0), 1e10, 3000),
        ];
        let (mut total, mut flagged, mut jumps, mut views_run) = (0u32, 0u32, 0u64, 0u32);
        for (ty, center, zoom, iter_max) in views {
            let is_julia = ty == FractalType::Julia;
            let mut params = default_params_for_type(ty, width, height);
            params.center_x = center.re;
            params.center_y = center.im;
            params.seed = if is_julia { seed } else { Complex64::new(0.0, 0.0) };
            let span = 4.0 / zoom;
            params.span_x = span;
            params.span_y = span;
            params.iteration_max = iter_max;
            params.bailout = 25.0;
            params.engine.algorithm_mode = AlgorithmMode::Perturbation;
            let Some((orbit, _, _)) = compute_reference_orbit(&params, None, true) else {
                continue;
            };
            if orbit.z_ref_f64.len() < 16 {
                continue;
            }
            views_run += 1;
            let formula = compile_formula(ty, 2.0).unwrap();
            let c_norm = effective_pixel_size(&params)
                * ((width as f64).powi(2) + (height as f64).powi(2)).sqrt();
            let limits = PixelLoopLimits {
                iteration_max: iter_max,
                bailout: 25.0,
                max_perturb_iterations: iter_max,
                max_bla_steps: iter_max,
            };
            for eps in [6e-8f64, 1.0 / (1u64 << 53) as f64] {
                let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, eps)
                    .expect("table BLA");
                let bla = &tables[0];
                for j in 0..height {
                    for i in 0..width {
                        let off = Complex64::new(
                            ((i as f64 + 0.5) / width as f64 - 0.5) * span,
                            ((j as f64 + 0.5) / height as f64 - 0.5) * span,
                        );
                        let zero = Complex64::new(0.0, 0.0);
                        let (dc, d0) = if is_julia { (zero, off) } else { (off, zero) };
                        let plain = if is_julia {
                            iterate_pixel_unified_julia(&orbit, bla, d0, limits)
                        } else {
                            iterate_pixel_unified_static_kernel(
                                &orbit,
                                bla,
                                &formula.phases[0],
                                dc,
                                d0,
                                limits,
                            )
                            .expect("noyau statique")
                        };
                        let (tracked, tracker) = iterate_pixel_unified_family_tracked(
                            &orbit,
                            bla,
                            &formula.phases[0],
                            is_julia,
                            dc,
                            d0,
                            limits,
                            eps,
                        )
                        .expect("noyau suivi");
                        assert!(
                            plain.iteration == tracked.iteration
                                && bits_eq(plain.z_final, tracked.z_final)
                                && plain.rebase_count == tracked.rebase_count
                                && plain.bla_steps == tracked.bla_steps
                                && plain.ref_exhausted == tracked.ref_exhausted,
                            "{ty:?} zoom {zoom:e} ε {eps:e} pixel ({i},{j}) : suivi ≠ non suivi"
                        );
                        if eps < 1e-10 {
                            total += 1;
                            flagged += (!(tracker.error_bound() < 1e30)) as u32;
                        }
                        jumps += plain.bla_steps as u64;
                    }
                }
            }
        }
        assert!(views_run >= 4, "vues exercées : {views_run}");
        assert!(jumps > 0, "aucun saut BLA exercé");
        assert!(flagged * 20 < total, "traqueur trop bavard : {flagged}/{total}");
    }

    /// **Julia : le rebase est relatif à `Z[0]`, pas à 0.** La référence Julia
    /// part du centre de la vue ; rebaser `δ := z` (convention Mandelbrot,
    /// `Z[0] = 0`) faisait repartir le pixel de `Z[0] + z`. Mesuré avant le
    /// correctif (2026-11-06, `fractall-quality compare` 64², centre de bord
    /// ≠ 0) : 92 à 99 % de pixels ≠ GMP pur de 1e4 à 1e13. Juge : itération
    /// f64 DIRECTE à zoom 1e5 (bien conditionnée à ce zoom, comptes ≤ 800),
    /// fast-path ET boucle générique, avec rebases exercés.
    #[test]
    fn julia_rebase_is_relative_to_reference_origin() {
        use crate::fractal::perturbation::{effective_pixel_size, orbit::compute_reference_orbit};
        let (width, height, iter_max) = (48u32, 48u32, 800u32);
        let seed = Complex64::new(-0.8, 0.156);
        let center =
            (Complex64::new(1.0, 0.0) + (Complex64::new(1.0, 0.0) - seed * 4.0).sqrt()) * 0.5;
        let zoom = 1e5f64;
        let mut params = default_params_for_type(FractalType::Julia, width, height);
        params.center_x = center.re;
        params.center_y = center.im;
        params.seed = seed;
        let span = 4.0 / zoom;
        params.span_x = span;
        params.span_y = span;
        params.iteration_max = iter_max;
        params.bailout = 25.0;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&params, None, true).expect("orbite Julia");
        assert!(orbit.z_ref_f64[0].norm() > 0.5, "la référence doit partir d'un Z[0] ≠ 0");
        let formula = compile_formula(FractalType::Julia, 2.0).unwrap();
        let c_norm = effective_pixel_size(&params)
            * ((width as f64).powi(2) + (height as f64).powi(2)).sqrt();
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 1.0 / (1u64 << 53) as f64)
            .expect("table BLA Julia");
        let limits = PixelLoopLimits {
            iteration_max: iter_max,
            bailout: 25.0,
            max_perturb_iterations: iter_max,
            max_bla_steps: iter_max,
        };
        let (mut wrong_fast, mut wrong_generic, mut rebases) = (0u32, 0u32, 0u64);
        let (mut wrong_exp, mut exp_rebases) = (0u32, 0u64);
        for j in 0..height {
            for i in 0..width {
                let d0 = Complex64::new(
                    ((i as f64 + 0.5) / width as f64 - 0.5) * span,
                    ((j as f64 + 0.5) / height as f64 - 0.5) * span,
                );
                let mut z = center + d0;
                let mut n = 0u32;
                while n < iter_max && z.norm_sqr() < 625.0 {
                    z = z * z + seed;
                    n += 1;
                }
                let fast = iterate_pixel_unified_julia(&orbit, &tables[0], d0, limits);
                let generic = iterate_pixel_unified_single_phase(
                    &orbit,
                    &tables[0],
                    &formula.phases[0],
                    seed,
                    Complex64::new(0.0, 0.0),
                    d0,
                    limits,
                    UnifiedOptions { is_julia: true, enable_distance: true, ..Default::default() },
                );
                // Tier exp (boucle HP ComplexExp, sans BLA) : même correctif.
                let exp = crate::fractal::bytecode::pixel_loop_exp::iterate_pixel_unified_exp(
                    &orbit,
                    &tables[0],
                    None,
                    &formula,
                    seed,
                    crate::fractal::perturbation::types::ComplexExp::zero(),
                    crate::fractal::perturbation::types::ComplexExp::from_complex64(d0),
                    limits,
                );
                wrong_fast += (fast.iteration != n) as u32;
                wrong_generic += (generic.iteration != n) as u32;
                wrong_exp += (exp.iteration != n) as u32;
                rebases += fast.rebase_count as u64;
                exp_rebases += exp.rebase_count as u64;
            }
        }
        assert!(rebases > 0 && exp_rebases > 0, "aucun rebase exercé");
        let total = width * height;
        assert!(wrong_exp * 100 <= total, "tier exp : {wrong_exp}/{total} pixels ≠ f64 direct");
        // Résidu toléré : plancher f64 du juge direct sur les pixels chaotiques.
        assert!(wrong_fast * 100 <= total, "fast-path : {wrong_fast}/{total} pixels ≠ f64 direct");
        assert!(wrong_generic * 100 <= total, "générique : {wrong_generic}/{total} pixels ≠ f64 direct");
    }

    /// Verrou anti-régression du guard BLA over-skip (Julia siegel disk).
    ///
    /// Scène : Julia c=-0.8+0.156i, centre (0,0), zoom 1e10 — l'orbite de
    /// référence (critique) est bornée, mais les pixels s'échappent vers
    /// l'iter ~254. Un pas BLA multi-étapes linéarisé autour de la référence
    /// bornée peut sauter PAR-DESSUS l'évasion propre du pixel et rapporter
    /// l'iter d'escape jusqu'à `l-1` trop tard (bug : tous les pixels
    /// escapaient uniformément +2 vs le GMP/f64 pur — `fractall-quality`
    /// preset `julia-siegel-disk` FAIL max_diff=2).
    ///
    /// Le guard rejette ces sauts et single-steppe → l'escape perturbation+BLA
    /// doit matcher l'itération f64 directe (même précision, path indépendant
    /// de la BLA). On vérifie que le biais moyen d'iter est ~0, pas +2.
    #[test]
    fn bla_no_overskip_past_escape_julia_siegel() {
        use crate::fractal::perturbation::{effective_pixel_size, orbit::compute_reference_orbit};

        let width = 96u32;
        let height = 96u32;
        let iter_max = 3000u32;
        let (sx, sy) = (-0.8f64, 0.156f64);
        let zoom = 1e10f64;
        let bailout = 25.0f64;
        let bailout_sqr = bailout * bailout;

        let mut params = default_params_for_type(FractalType::Julia, width, height);
        params.center_x = 0.0;
        params.center_y = 0.0;
        params.seed = Complex64::new(sx, sy);
        let span_x = 4.0 / zoom;
        let span_y = span_x * height as f64 / width as f64;
        params.span_x = span_x;
        params.span_y = span_y;
        params.iteration_max = iter_max;
        params.bailout = bailout;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;

        let (orbit, _, _) =
            compute_reference_orbit(&params, None, true).expect("compute_reference_orbit (Julia)");
        let formula = compile_formula(FractalType::Julia, 2.0).unwrap();
        let c_norm = effective_pixel_size(&params)
            * ((width as f64).powi(2) + (height as f64).powi(2)).sqrt();
        let tables =
            build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, params.perturbation.bla_threshold)
                .expect("BLA table (Julia)");
        let bla = &tables[0];

        let options = UnifiedOptions {
            is_julia: true,
            ..Default::default()
        };
        let seed = Complex64::new(sx, sy);

        // Escape f64 direct (référence : z_{n+1} = z_n² + seed, z_0 = pixel).
        let plain_escape = |z0x: f64, z0y: f64| -> Option<u32> {
            let (mut zx, mut zy) = (z0x, z0y);
            let mut i = 0u32;
            while i < iter_max {
                if zx * zx + zy * zy >= bailout_sqr {
                    return Some(i);
                }
                let nzx = zx * zx - zy * zy + sx;
                let nzy = 2.0 * zx * zy + sy;
                zx = nzx;
                zy = nzy;
                i += 1;
            }
            None
        };

        let mut sum_signed = 0i64;
        let mut sum_abs = 0i64;
        let mut escaped = 0i64;
        let mut worst = 0u32;
        for j in 0..height {
            for i in 0..width {
                let dx = ((i as f64 + 0.5) / width as f64 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / height as f64 - 0.5) * span_y;
                // Julia : delta_init = pixel − centre (= pixel, centre=0), c_ref = seed, dc = 0.
                let delta_init = Complex64::new(dx, dy);
                let res = iterate_pixel_unified_full(
                    &orbit,
                    bla,
                    &formula,
                    seed,
                    Complex64::new(0.0, 0.0),
                    delta_init,
                    PixelLoopLimits::uncapped(iter_max, bailout),
                    options,
                );
                if let Some(plain) = plain_escape(dx, dy) {
                    if res.iteration < iter_max {
                        let d = res.iteration as i64 - plain as i64;
                        sum_signed += d;
                        sum_abs += d.abs();
                        worst = worst.max(d.unsigned_abs() as u32);
                        escaped += 1;
                    }
                }
            }
        }

        assert!(escaped > 500, "trop peu de pixels échappés ({escaped})");
        let mean_signed = sum_signed as f64 / escaped as f64;
        let mean_abs = sum_abs as f64 / escaped as f64;
        eprintln!(
            "[julia-siegel guard] escaped={escaped} mean_signed={mean_signed:.4} mean_abs={mean_abs:.4} worst={worst}"
        );
        // Avant le guard : tous les pixels escapaient uniformément +2 → mean≈2.
        // Après : le path BLA suit le f64 direct au pixel près (biais ~0).
        assert!(
            mean_signed.abs() < 0.5,
            "biais d'iter d'escape BLA vs f64 direct = {mean_signed:.4} (le guard anti-over-skip a régressé ?)"
        );
        assert!(
            mean_abs < 0.5,
            "erreur moyenne d'iter BLA vs f64 direct = {mean_abs:.4} (over-skip BLA)"
        );
    }
}
