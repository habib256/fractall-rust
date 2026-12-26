//! Pixel loop unifié extended-precision (ComplexExp) pour deep zoom > 1e15.
//!
//! Mirror de `pixel_loop.rs::iterate_pixel_unified` mais avec `delta` en
//! `ComplexExp` (mantissa + exponent) au lieu de `Complex64`. La reference
//! orbit reste en `Complex64` (les valeurs sont O(1), pas d'underflow).
//!
//! Choix d'implémentation pour la précision :
//! - `delta` et `dc` : `ComplexExp` (préservent les magnitudes < 1e-308)
//! - `z_ref` : `Complex64` (valeurs bornées, suffit)
//! - `BLA mat2 A, B` : `Mat2<f64>` (coefficients O(1) à profondeur raisonnable)
//! - Bailout check : convertit `z_ref + delta_approx` en `f64` (Z domine)
//! - Rebase check : compare via `f64` (les magnitudes après cancellation
//!   restent dans la range f64 normale dès qu'on est en zone d'évasion)
//!
//! Limitation : la BLA est construite en f64 ; à très deep zoom (> ~1e150),
//! les coefficients A peuvent devenir mal conditionnés. Pour ces zooms,
//! l'orbite référence f64 underflow aussi → fallback sur le path GMP legacy
//! reste actif (gated par `pixel_size < 1e-150` dans le dispatcher).

use super::reliability::{NoObserve, ShadowTrackerExp, StepObserverExp};
use num_complex::Complex64;

use super::bla_dual::{BlaTableUnified, ALIGN_MASK};
use super::bla_dual_exp::BlaTableUnifiedExp;
use super::{Formula, Op, Phase};
use crate::fractal::perturbation::counter::PixelCounter;
use crate::fractal::perturbation::orbit::ReferenceOrbit;
use crate::fractal::perturbation::types::{ComplexExp, FloatExp};

/// Path atom-tronqué (troncature réf + variant HP ComplexExp) : **ON par défaut**
/// (`FRACTALL_ATOM_PERIOD=0` force OFF). Délègue au flag canonique de `delta`
/// pour rester cohérent avec les 2 autres portes (delta::atom_hp_enabled +
/// orbit::atom_period_enabled). Cf. `delta::atom_hp_enabled` pour le pourquoi.
fn atom_hp_enabled() -> bool {
    crate::fractal::perturbation::delta::atom_hp_enabled()
}

/// DEBUG uniquement : `FRACTALL_ATOM_NOBLA=1` désactive le skip BLA dans le path
/// HP (pas directs purs) pour isoler la correction BLA de la boucle directe.
fn atom_nobla_debug() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("FRACTALL_ATOM_NOBLA").ok().as_deref() == Some("1"))
}

/// `x + x` en FloatExp, sans passer par l'add générique : pour une mantisse
/// normalisée `m ∈ ±[0.5, 1)`, `add` calcule `new(m + m·2⁰, e)` = `2m` exact,
/// renormalisé en `(m, e + 1)`. Toute autre représentation (zéro, mantisse
/// non normalisée — p. ex. un `from_gmp` arrondi à 1.0) passe par l'add
/// d'origine. **Bit-identique** (verrou `double_fexp_matches_add`).
#[inline(always)]
fn double_fexp(x: FloatExp) -> FloatExp {
    let a = x.mantissa.abs();
    if (0.5..1.0).contains(&a) {
        FloatExp {
            mantissa: x.mantissa,
            exponent: x.exponent + 1,
        }
    } else {
        x + x
    }
}

/// Vrai si `two_z_delta.add(δ²) == two_z_delta` bit à bit, décidé SANS
/// calculer δ² : borne sup de l'exposant de δ², et l'add FloatExp renvoie
/// `self` dès que l'écart d'exposants est ≥ 54. Borne : chaque produit de
/// mantisses ∈ [0.25, 1] (1 inclus : mantisse non normalisée ±1.0 possible
/// après un rebase qui recopie une valeur de réf) se renormalise à au plus
/// `e₁+e₂+1`, la somme ajoute au plus 1 ⇒ `2·max(exp δ) + 2` (le path exp f64
/// prend +1, ses δ étant toujours normalisés). Les deux composantes de 2Zδ
/// doivent être non nulles (l'add d'un zéro renverrait l'autre opérande).
#[inline(always)]
fn skip_delta_sq(delta: ComplexExp, two_z_delta: ComplexExp) -> bool {
    let dsq_exp_ub = 2 * delta.re.exponent.max(delta.im.exponent) + 2;
    two_z_delta.re.mantissa != 0.0
        && two_z_delta.im.mantissa != 0.0
        && two_z_delta.re.exponent.min(two_z_delta.im.exponent) - dsq_exp_ub >= 54
}

/// Phase Mandelbrot = exactement [Sqr, Add]. Détection au runtime pour
/// activer le path spécialisé qui évite le dispatch opcode et l'update
/// wasted de `z_ref` dans DeltaStateExp.
#[inline]
pub(super) fn phase_is_mandelbrot(phase: &Phase) -> bool {
    phase.ops.len() == 2 && matches!(phase.ops[0], Op::Sqr) && matches!(phase.ops[1], Op::Add)
}

/// Résultat du pixel loop extended-precision.
pub struct UnifiedPixelResultExp {
    pub iteration: u32,
    pub z_final: Complex64,
    pub rebase_count: u32,
    pub bla_steps: u32,
    /// `true` si la boucle a quitté parce que l'orbite référence s'est
    /// épuisée avant `iteration_max` (centre escape-time, non-périodique).
    /// L'iteration count retourné est non fiable : le caller doit
    /// re-rendre via `iterate_pixel_gmp` pour obtenir le vrai iter
    /// d'évasion par pixel (cf. fix e113.toml uniforme).
    pub ref_exhausted: bool,
}

/// Pixel loop unifié extended-precision. Signature mirror de
/// `iterate_pixel_unified` (pixel_loop.rs) mais accepte `dc` et
/// `delta_initial` en `ComplexExp`.
///
/// `bla_exp` : table BLA FloatExp, `Some` uniquement quand
/// `FRACTALL_ATOM_PERIOD=1` (path atom-tronqué HP). `None` sinon — le path
/// f64 par défaut n'y touche jamais.
#[allow(clippy::too_many_arguments)]
pub fn iterate_pixel_unified_exp(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    bla_exp: Option<&BlaTableUnifiedExp>,
    formula: &Formula,
    c_ref: Complex64,
    dc: ComplexExp,
    delta_initial: ComplexExp,
    limits: crate::fractal::bytecode::pixel_loop::PixelLoopLimits,
) -> UnifiedPixelResultExp {
    let origin_nonzero = ref_orbit
        .z_ref
        .first()
        .is_some_and(|z| z.re.mantissa != 0.0 || z.im.mantissa != 0.0);
    if formula.phases.len() > 1 || !phase_is_mandelbrot(&formula.phases[0]) || origin_nonzero {
        let tables = bla_exp.map_or(&[][..], std::slice::from_ref);
        let px = super::pixel_loop_exp_family::ExpPixel { c_ref, dc, delta0: delta_initial };
        return super::pixel_loop_exp_family::iterate(ref_orbit, tables, formula, px, limits);
    }
    let crate::fractal::bytecode::pixel_loop::PixelLoopLimits {
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
    } = limits;
    // Path atom-tronqué (`FRACTALL_ATOM_PERIOD`) : variant HP ComplexExp
    // ref + BLA FloatExp (réf f64/BLA f64 zéroent les grazes ~1e-8000).
    if atom_hp_enabled() {
        return iterate_pixel_unified_exp_mandelbrot_hp(
            ref_orbit,
            bla_exp,
            dc,
            delta_initial,
            iteration_max,
            bailout,
            max_perturb_iterations,
            max_bla_steps,
        );
    }
    iterate_pixel_unified_exp_mandelbrot(
        ref_orbit,
        bla,
        dc,
        delta_initial,
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
    )
}

/// Mirror exact de la boucle générique mais avec le pas perturbation
/// hardcoded Mandelbrot. Reste à l'identique : BLA lookup, bailout check,
/// rebase F3 strict, period clamp.
fn iterate_pixel_unified_exp_mandelbrot(
    ref_orbit: &ReferenceOrbit,
    bla: &BlaTableUnified,
    dc: ComplexExp,
    delta_initial: ComplexExp,
    iteration_max: u32,
    bailout: f64,
    max_perturb_iterations: u32,
    max_bla_steps: u32,
) -> UnifiedPixelResultExp {
    let bailout_sqr = bailout * bailout;
    let ref_len = ref_orbit.z_ref_f64.len();
    if ref_len < 2 {
        return UnifiedPixelResultExp {
            iteration: 0,
            z_final: Complex64::new(0.0, 0.0),
            rebase_count: 0,
            bla_steps: 0,
            ref_exhausted: false,
        };
    }
    // Référence escape-time (non-périodique) tronquée à l'évasion : PAS de
    // fallback GMP. On rebase au bout de la référence (F3 `hybrid.cc:301` :
    // `m + 1 == size` ⇒ rebase z=Z+δ, m=0), ce qui permet aux pixels qui
    // survivent à la référence de continuer sur le path perturbation rapide.
    // (Ancien gate `ref_truncated` → exhausted → GMP par-pixel = ~50× plus lent,
    // cf. G2.) L'image uniforme e113 d'avant venait de l'ABSENCE de rebase au
    // bout, pas de la troncature elle-même.

    let mut delta = delta_initial;
    let mut c = PixelCounter::new();
    let mut rebase_count = 0u32;
    let mut bla_steps = 0u32;
    let mut iters_ptb = 0u32;
    let ref_exhausted_flag = false;
    const REDUCE_INTERVAL: u32 = 250;

    let bailout_sqr_fexp = FloatExp::from_f64(bailout_sqr);
    // Cache tête-de-boucle (mirror `pixel_loop.rs`, style chaînage MipLA) : le
    // bas de boucle et la garde anti-over-skip calculent déjà `Z[m']+δ'` et sa
    // norme FloatExp — les réutiliser évite load + 2 from_f64 + 2 add + 2 sqr
    // redondants par itération. Bit-identique SAUF si `delta.reduce()` vient de
    // tirer (représentation renormalisée → décisions d'exposant possiblement
    // différentes) : dans ce cas on recalcule depuis le δ réduit, comme la
    // tête d'origine.
    let mut z_m = ref_orbit.z_ref_f64[0];
    // Tête `z = Z[m] + δ` : seule sa NORME est consommée (test de bailout).
    // Les composantes restent locales à chaque recalcul.
    let mut z_abs_norm_sqr = {
        let re = FloatExp::from_f64(z_m.re) + delta.re;
        let im = FloatExp::from_f64(z_m.im) + delta.im;
        re.sqr() + im.sqr()
    };
    let mut delta_norm_sqr_fexp = delta.norm_sqr_fexp();

    while c.keep_iterating(iteration_max)
        && (max_perturb_iterations == 0 || iters_ptb < max_perturb_iterations)
        && (max_bla_steps == 0 || bla_steps < max_bla_steps)
    {
        // Bailout en FloatExp pour préserver la différentiation pixel-à-pixel
        // au-delà de 2^1023 (où to_complex64_approx sature à inf et tous les
        // pixels bailent au même iter, cf. floral_fantasy).
        if !(z_abs_norm_sqr < bailout_sqr_fexp) {
            let delta_approx = delta.to_complex64_approx();
            return UnifiedPixelResultExp {
                iteration: c.n(),
                z_final: z_m + delta_approx,
                rebase_count,
                bla_steps,
                ref_exhausted: false,
            };
        }

        if let Some(node) = bla.lookup_fexp(c.m_usize(), delta_norm_sqr_fexp) {
            let cand_c = c.after_jump(node.l);
            if cand_c.n() <= iteration_max && cand_c.m_usize() < ref_len {
                let a = node.a;
                let b = node.b;
                let new_re =
                    (a.m00 * delta.re) + (a.m01 * delta.im) + (b.m00 * dc.re) + (b.m01 * dc.im);
                let new_im =
                    (a.m10 * delta.re) + (a.m11 * delta.im) + (b.m10 * dc.re) + (b.m11 * dc.im);
                let cand = ComplexExp {
                    re: new_re,
                    im: new_im,
                };
                // Garde anti-over-skip BLA (mirror `pixel_loop.rs`) : un saut
                // l ≥ 2 dont le point d'arrivée `Z[m']+δ'` est déjà échappé
                // rapporterait l'iter d'évasion trop tard. Test en FloatExp
                // (cohérent avec le bailout ci-dessus, survit à > 2^1023).
                // z_end calculé sans condition : cache de la tête suivante.
                let ze_m = ref_orbit.z_ref_f64[cand_c.m_usize()];
                let z_end_re = FloatExp::from_f64(ze_m.re) + cand.re;
                let z_end_im = FloatExp::from_f64(ze_m.im) + cand.im;
                let z_end_norm_sqr = z_end_re.sqr() + z_end_im.sqr();
                let overshoots_escape = node.l >= 2 && !(z_end_norm_sqr < bailout_sqr_fexp);
                if !overshoots_escape {
                    delta = cand;
                    c = cand_c;
                    bla_steps += 1;
                    z_m = ze_m;
                    if c.n() % REDUCE_INTERVAL == 0 {
                        delta.reduce();
                        // δ renormalisé : recalcul de tête sur la représentation
                        // réduite (bit-identité avec la tête d'origine).
                        let re = FloatExp::from_f64(z_m.re) + delta.re;
                        let im = FloatExp::from_f64(z_m.im) + delta.im;
                        z_abs_norm_sqr = re.sqr() + im.sqr();
                    } else {
                        z_abs_norm_sqr = z_end_norm_sqr;
                    }
                    delta_norm_sqr_fexp = delta.norm_sqr_fexp();
                    continue;
                }
            }
        }

        // Pas perturbation Mandelbrot : δ' = 2·Z·δ + δ² + dc
        // Inline complet, pas de DeltaStateExp à allouer/lire/écrire.
        let two_z = z_m + z_m;
        let two_z_delta = delta.mul_complex64(two_z);
        // δ² est droppé par l'add dès que |2Zδ| ≫ |δ²| (l'add FloatExp renvoie
        // `self` inchangé quand `exp(self) - exp(rhs) >= 54`). À deep zoom δ est
        // minuscule ⇒ vrai sur la quasi-totalité des pas directs ; on saute alors
        // le calcul de δ² (6 frexp du `mul` + 2 des adds), **bit-identique**.
        // Condition conservatrice SANS calculer δ² : borne sup de son exposant =
        // `2·max(exp δ.re, exp δ.im) + 1` (produit + report), comparée aux deux
        // composantes NON NULLES de 2Zδ. Si l'une est nulle (Z=0 à l'itér. 0),
        // l'add ne dropperait pas δ² → on ne saute pas.
        let dsq_exp_ub = 2 * delta.re.exponent.max(delta.im.exponent) + 1;
        let skip_dsq = two_z_delta.re.mantissa != 0.0
            && two_z_delta.im.mantissa != 0.0
            && two_z_delta.re.exponent.min(two_z_delta.im.exponent) - dsq_exp_ub >= 54;
        delta = if skip_dsq {
            two_z_delta.add(dc)
        } else {
            let delta_sq = delta.mul(delta);
            two_z_delta.add(delta_sq).add(dc)
        };
        c.step();
        iters_ptb += 1;

        let delta_approx = delta.to_complex64_approx();
        if !delta_approx.re.is_finite() || !delta_approx.im.is_finite() {
            return UnifiedPixelResultExp {
                iteration: c.n(),
                z_final: ref_orbit.z_ref_f64[c.m().min((ref_len - 1) as u32) as usize]
                    + delta_approx,
                rebase_count,
                bla_steps,
                ref_exhausted: false,
            };
        }

        if c.n() % REDUCE_INTERVAL == 0 {
            delta.reduce();
        }

        // Rebase F3 : |Z[m+1] + δ|² < |δ|² OR fin d'orbite. Pour les orbites
        // périodiques (centre intérieur), on cycle m via modulo (la cycle
        // commence à cycle_start > 0, donc rebaser vers m=0 re-traverserait
        // la queue pré-cycle → uniformisation). Sinon (orbite tronquée par
        // escape), on flag exhaustion : rebaser blind collerait tous les
        // pixels au même état (cf. e113.toml uniforme).
        // Rebase F3 (`hybrid.cc:296-307`) : `|Z[m]+δ|² < |δ|²` OU bout de
        // référence ⇒ z := Z[m]+δ, m := 0. En FloatExp pour ne pas saturer en
        // f64 deep zoom (cf. floral_fantasy). Pour les orbites PÉRIODIQUES on
        // garde l'optimisation `wrap_periodic` (cycle m sans recomputer la
        // queue) au lieu de rebaser à 0.
        // ⚠️ Après le pas, `m` peut valoir `ref_len` (un cran après le dernier
        // index) : NE PAS lire `z_ref[m]` sans garde (panic OOB). On clamp à
        // `ref_len-1` ; la branche périodique passe par `wrap_periodic` (ignore
        // z_curr), l'escape-time au bout rebase avec la dernière valeur valide.
        let end_of_ref = c.m_usize() + 1 >= ref_len;
        let m_read = c.m_usize().min(ref_len - 1);
        let z_m_new = ref_orbit.z_ref_f64[m_read];
        let z_curr_re = FloatExp::from_f64(z_m_new.re) + delta.re;
        let z_curr_im = FloatExp::from_f64(z_m_new.im) + delta.im;
        let z_curr_norm_sqr_fexp = z_curr_re.sqr() + z_curr_im.sqr();
        delta_norm_sqr_fexp = delta.norm_sqr_fexp();
        if end_of_ref {
            if let Some(m_wrapped) = ref_orbit.wrap_periodic(c.m()) {
                c.set_ref_index(m_wrapped);
            } else {
                // Escape-time : rebase au bout (F3) au lieu d'abandonner.
                delta = ComplexExp {
                    re: z_curr_re,
                    im: z_curr_im,
                };
                c.rebase();
                rebase_count += 1;
                delta_norm_sqr_fexp = z_curr_norm_sqr_fexp;
            }
            // m (et éventuellement δ) a changé : recalcul de tête (froid).
            z_m = ref_orbit.z_ref_f64[c.m_usize()];
            let re = FloatExp::from_f64(z_m.re) + delta.re;
            let im = FloatExp::from_f64(z_m.im) + delta.im;
            z_abs_norm_sqr = re.sqr() + im.sqr();
        } else if z_curr_norm_sqr_fexp < delta_norm_sqr_fexp {
            delta = ComplexExp {
                re: z_curr_re,
                im: z_curr_im,
            };
            c.rebase();
            rebase_count += 1;
            // |δ_nouveau|² = |z_curr|², déjà calculé.
            delta_norm_sqr_fexp = z_curr_norm_sqr_fexp;
            z_m = ref_orbit.z_ref_f64[0];
            let re = FloatExp::from_f64(z_m.re) + delta.re;
            let im = FloatExp::from_f64(z_m.im) + delta.im;
            z_abs_norm_sqr = re.sqr() + im.sqr();
        } else {
            // Pas de rebase : la tête suivante lit exactement z_curr.
            z_m = z_m_new;
            z_abs_norm_sqr = z_curr_norm_sqr_fexp;
        }
    }

    let final_m = c.m().min((ref_len - 1) as u32);
    let delta_approx = delta.to_complex64_approx();
    UnifiedPixelResultExp {
        iteration: c.n(),
        z_final: ref_orbit.z_ref_f64[final_m as usize] + delta_approx,
        rebase_count,
        bla_steps,
        ref_exhausted: ref_exhausted_flag,
    }
}

/// Variant HAUTE PRÉCISION du pixel loop Mandelbrot pour le path atom-tronqué
/// (référence périodique / graze deep zoom). Diffère du path f64 rapide :
/// - **référence lue en `ComplexExp`** (`ref_orbit.z_ref`) : les valeurs de
///   graze ~1e-8000 (où l'orbite frôle 0 à la fermeture de période) underflow
///   à 0 en `Complex64` → tue la reconstruction de l'évasion. F3 garde la réf
///   en `floatexp` pour la même raison.
/// - **pas de BLA** : la BLA `mat2<f64>` overflow (`A=∏2Z` ~1e444/période) sur
///   ces réfs. On fait des pas directs `δ'=2Zδ+δ²+dc` en `ComplexExp`.
/// Le rebase-at-end / `|Z+δ|<|δ|` est identique (mais en ComplexExp).
///
/// Avec un `bla_exp: Some(&BlaTableUnifiedExp)` (FloatExp), on skip des
/// itérations exactement comme le sibling f64 `iterate_pixel_unified_exp_mandelbrot`
/// (lookup+skip `δ := A·δ + B·dc`), mais les coefficients A/B sont en FloatExp
/// donc ne under/overflow pas sur les réfs graze deep zoom. `None` ⇒ pas de
/// skip (mode correctness-reference lent).
#[allow(clippy::too_many_arguments)]
fn iterate_pixel_unified_exp_mandelbrot_hp(
    ref_orbit: &ReferenceOrbit,
    bla_exp: Option<&BlaTableUnifiedExp>,
    dc: ComplexExp,
    delta_initial: ComplexExp,
    iteration_max: u32,
    bailout: f64,
    max_perturb_iterations: u32,
    max_bla_steps: u32,
) -> UnifiedPixelResultExp {
    iterate_pixel_unified_exp_mandelbrot_hp_impl(
        ref_orbit,
        bla_exp,
        dc,
        delta_initial,
        iteration_max,
        bailout,
        max_perturb_iterations,
        max_bla_steps,
        &mut NoObserve,
    )
}

/// Variante du path HP avec **détecteur de fiabilité** (G9.6, tier exp) :
/// MÊME boucle monomorphisée avec un [`ShadowTrackerExp`] (résultat
/// bit-identique), plus la borne d'erreur finale pour le test d'emballement.
#[allow(clippy::too_many_arguments)]
pub fn iterate_pixel_unified_exp_mandelbrot_hp_tracked(
    ref_orbit: &ReferenceOrbit,
    bla_exp: Option<&BlaTableUnifiedExp>,
    dc: ComplexExp,
    delta_initial: ComplexExp,
    limits: crate::fractal::bytecode::pixel_loop::PixelLoopLimits,
    bla_epsilon: f64,
) -> (UnifiedPixelResultExp, ShadowTrackerExp) {
    let mut tracker = ShadowTrackerExp::new(dc, bla_epsilon);
    let res = iterate_pixel_unified_exp_mandelbrot_hp_impl(
        ref_orbit,
        bla_exp,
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

/// Copie locale de l'observateur, réécrite au drop (cf. `pixel_loop.rs` :
/// derrière `&mut`, LLVM le garderait en mémoire dans la chaîne chaude).
struct ObsGuardExp<'a, O: StepObserverExp> {
    local: O,
    out: &'a mut O,
}

impl<O: StepObserverExp> Drop for ObsGuardExp<'_, O> {
    #[inline(always)]
    fn drop(&mut self) {
        *self.out = self.local;
    }
}

#[allow(clippy::too_many_arguments)]
fn iterate_pixel_unified_exp_mandelbrot_hp_impl<O: StepObserverExp>(
    ref_orbit: &ReferenceOrbit,
    bla_exp: Option<&BlaTableUnifiedExp>,
    dc: ComplexExp,
    delta_initial: ComplexExp,
    iteration_max: u32,
    bailout: f64,
    max_perturb_iterations: u32,
    max_bla_steps: u32,
    obs_out: &mut O,
) -> UnifiedPixelResultExp {
    let mut obs_guard = ObsGuardExp {
        local: *obs_out,
        out: obs_out,
    };
    let obs = &mut obs_guard.local;
    let bailout_sqr = bailout * bailout;
    let ref_len = ref_orbit.z_ref.len();
    // `z_ref` (ComplexExp) et `z_ref_f64` sont poussés ensemble → même longueur.
    // Garde défensive : réf trop courte ou incohérente ⇒ résultat trivial.
    if ref_len < 2 || ref_orbit.z_ref_f64.len() != ref_len {
        return UnifiedPixelResultExp {
            iteration: 0,
            z_final: Complex64::new(0.0, 0.0),
            rebase_count: 0,
            bla_steps: 0,
            ref_exhausted: false,
        };
    }
    let bailout_sqr_fexp = FloatExp::from_f64(bailout_sqr);
    let use_bla = !atom_nobla_debug();
    let mut delta = delta_initial;
    let mut c = PixelCounter::new();
    let mut rebase_count = 0u32;
    let mut bla_steps = 0u32;
    let mut iters_ptb = 0u32;
    const REDUCE_INTERVAL: u32 = 250;
    // Structure de boucle F3 (`hybrid.cc:287-345`) : le **rebase** (`|Z+δ|²<|δ|²`
    // OU bout de référence) est testé au DÉBUT de chaque itération, AVANT le
    // lookup BLA. Un skip BLA repasse alors par le rebase avant le prochain
    // lookup. ⚠️ Sans ce placement (rebase seulement APRÈS un pas direct, `continue`
    // après un skip), un skip qui atterrit exactement à `ref_len-1` saute le
    // rebase-at-end → un pas direct parasite par-dessus le graze (δ→δ²) → off-by-one
    // à la fermeture de période → escape décalé de ~1 période (cf. e8000 : Δ~20000).
    while c.keep_iterating(iteration_max)
        && (max_perturb_iterations == 0 || iters_ptb < max_perturb_iterations)
        && (max_bla_steps == 0 || bla_steps < max_bla_steps)
    {
        // 1. Rebase (F3 hybrid.cc:296) — AVANT le lookup. Pour les orbites
        //    périodiques (cycle_period>0) on garde `wrap_periodic` (cycle m sans
        //    toucher δ) ; sinon rebase-to-0 (`δ := Z[m]+δ, m := 0`).
        let end_of_ref = c.m_usize() + 1 >= ref_len;
        let z_m0 = ref_orbit.z_ref[c.m_usize()];
        let z_curr = z_m0.add(delta);
        // Normes du test de rebase, gardées pour la suite du tour (G14.2) :
        // sans rebase ni bout de réf, `m` et `δ` sont inchangés, donc le
        // `z_abs = Z[m]+δ` du bailout EST `z_curr` (mêmes opérandes, même
        // opération ⇒ mêmes bits) et la norme de δ du lookup BLA est
        // `delta_norm` — deux normes FloatExp et un add complexe épargnés.
        let (rebase_mid, z_curr_norm, delta_norm) = if end_of_ref {
            (false, FloatExp::zero(), FloatExp::zero())
        } else {
            let zc = z_curr.norm_sqr_fexp();
            let dn = delta.norm_sqr_fexp();
            (zc < dn, zc, dn)
        };
        let unchanged = !end_of_ref && !rebase_mid;
        if end_of_ref {
            if let Some(m_wrapped) = ref_orbit.wrap_periodic(c.m()) {
                c.set_ref_index(m_wrapped);
            } else {
                obs.rebase(z_m0, z_curr);
                delta = z_curr;
                c.rebase();
                rebase_count += 1;
            }
        } else if rebase_mid {
            obs.rebase(z_m0, z_curr);
            delta = z_curr;
            c.rebase();
            rebase_count += 1;
        }

        // 2. Bailout : |Z[m] + δ|² (état POST-rebase, F3 `Zz2 < ER2`).
        let (z_m, z_abs, z_abs_norm) = if unchanged {
            (z_m0, z_curr, z_curr_norm)
        } else {
            let z_m = ref_orbit.z_ref[c.m_usize()];
            let z_abs = z_m.add(delta);
            (z_m, z_abs, z_abs.norm_sqr_fexp())
        };
        if !(z_abs_norm < bailout_sqr_fexp) {
            let delta_approx = delta.to_complex64_approx();
            return UnifiedPixelResultExp {
                iteration: c.n(),
                z_final: ref_orbit.z_ref_f64[c.m_usize()] + delta_approx,
                rebase_count,
                bla_steps,
                ref_exhausted: false,
            };
        }

        // 3. BLA lookup+skip FloatExp (mirror du sibling f64). δ := A·δ + B·dc,
        //    A/B mat2 FloatExp → pas d'under/overflow des coefs sur réf graze.
        //    DEBUG: `FRACTALL_ATOM_NOBLA=1` désactive le skip (path direct pur).
        if use_bla {
            if let Some(bla) = bla_exp {
                // Rejet rapide des index non alignés AVANT le calcul de norme
                // (aucun niveau consultable : cf. `ALIGN_MASK`).
                let m_idx = c.m_usize();
                let node = if m_idx & ALIGN_MASK != 0 {
                    None
                } else {
                    let delta_norm_sqr_fexp = if unchanged {
                        delta_norm
                    } else if rebase_mid {
                        // δ := z_curr ⇒ |δ|² = |z_curr|², déjà calculée.
                        z_curr_norm
                    } else {
                        delta.norm_sqr_fexp()
                    };
                    bla.lookup_fexp(m_idx, delta_norm_sqr_fexp)
                };
                if let Some(node) = node {
                    let cand_c = c.after_jump(node.l);
                    if cand_c.n() <= iteration_max && cand_c.m_usize() < ref_len {
                        let a = node.a;
                        let b = node.b;
                        let new_re =
                            a.m00 * delta.re + a.m01 * delta.im + b.m00 * dc.re + b.m01 * dc.im;
                        let new_im =
                            a.m10 * delta.re + a.m11 * delta.im + b.m10 * dc.re + b.m11 * dc.im;
                        let cand = ComplexExp {
                            re: new_re,
                            im: new_im,
                        };
                        // Garde anti-over-skip BLA (mirror `pixel_loop.rs`) : rejeter
                        // un saut l ≥ 2 dont l'endpoint `Z[m']+δ'` est déjà échappé.
                        // Test en ComplexExp/FloatExp (réf `z_ref` HP, cohérent avec
                        // le bailout POST-rebase ci-dessus).
                        let overshoots_escape = node.l >= 2 && {
                            let z_end = ref_orbit.z_ref[cand_c.m_usize()].add(cand);
                            !(z_end.norm_sqr_fexp() < bailout_sqr_fexp)
                        };
                        if !overshoots_escape {
                            obs.bla(&a, &b, delta, dc, node.l);
                            delta = cand;
                            c = cand_c;
                            bla_steps += 1;
                            if c.n() % REDUCE_INTERVAL == 0 {
                                delta.reduce();
                            }
                            continue;
                        }
                    }
                }
            }
        }

        // 4. Pas perturbation Mandelbrot direct : δ' = 2·Z·δ + δ² + dc (ComplexExp).
        //    (Le rebase du prochain tour de boucle traite `|Z+δ|<|δ|`/bout de réf.)
        let two_z = ComplexExp {
            re: double_fexp(z_m.re),
            im: double_fexp(z_m.im),
        };
        let two_z_delta = delta.mul(two_z);
        obs.direct(z_abs, two_z_delta, delta);
        // δ² absorbé par l'add dès que |2Zδ| ≫ |δ²| (mirror du saut de δ² du
        // path exp f64, cf. `iterate_pixel_unified_exp_mandelbrot`) :
        // **bit-identique**, l'add FloatExp renvoyant `self` inchangé quand
        // l'écart d'exposants est ≥ 54 (borne sup d'exposant de δ² sans le
        // calculer : `2·max(exp δ) + 1`).
        delta = if skip_delta_sq(delta, two_z_delta) {
            two_z_delta.add(dc)
        } else {
            let delta_sq = delta.mul(delta);
            two_z_delta.add(delta_sq).add(dc)
        };
        c.step();
        iters_ptb += 1;

        if c.n() % REDUCE_INTERVAL == 0 {
            delta.reduce();
        }
    }

    let final_m = c.m().min((ref_len - 1) as u32);
    let delta_approx = delta.to_complex64_approx();
    UnifiedPixelResultExp {
        iteration: c.n(),
        z_final: ref_orbit.z_ref_f64[final_m as usize] + delta_approx,
        rebase_count,
        bla_steps,
        ref_exhausted: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::bytecode::{build_bla_table_for_formula, compile_formula};
    use crate::fractal::perturbation::orbit::compute_reference_orbit;
    use crate::fractal::{default_params_for_type, AlgorithmMode, FractalType};

    fn same_fexp(a: FloatExp, b: FloatExp) -> bool {
        a.mantissa.to_bits() == b.mantissa.to_bits() && a.exponent == b.exponent
    }

    /// Valeurs FloatExp de test : normalisées, zéros signés, mantisses non
    /// normalisées (±1.0, comme un `from_gmp` arrondi), exposants extrêmes.
    fn fexp_samples() -> Vec<FloatExp> {
        let mut v = vec![
            FloatExp::zero(),
            FloatExp { mantissa: -0.0, exponent: 0 },
            FloatExp { mantissa: 1.0, exponent: -3000 },
            FloatExp { mantissa: -1.0, exponent: 17 },
        ];
        let mut x = 0.123_456_789f64;
        for k in 0..400 {
            x = (x * 3.7 + 0.31).fract();
            let m = if k % 2 == 0 { x } else { -x };
            v.push(FloatExp::new(m, (k as i32 - 200) * 37));
        }
        v
    }

    #[test]
    fn double_fexp_matches_add() {
        for x in fexp_samples() {
            assert!(same_fexp(double_fexp(x), x + x), "{x:?}");
        }
    }

    /// Quand `skip_delta_sq` dit vrai, l'add de δ² est bien un no-op bit à bit.
    #[test]
    fn skip_delta_sq_is_exact() {
        let s = fexp_samples();
        let mut skipped = 0;
        for (i, &a) in s.iter().enumerate() {
            for (j, &b) in s.iter().enumerate().step_by(7) {
                let delta = ComplexExp { re: a, im: b };
                for &(zr, zi) in &[(s[(i + 3) % s.len()], s[(j + 5) % s.len()])] {
                    let tzd = ComplexExp { re: zr, im: zi };
                    if skip_delta_sq(delta, tzd) {
                        skipped += 1;
                        let full = tzd.add(delta.mul(delta));
                        assert!(same_fexp(full.re, tzd.re) && same_fexp(full.im, tzd.im));
                    }
                }
            }
        }
        assert!(skipped > 100, "test vacant ({skipped})");
    }

    fn make_ref_orbit(center_x: f64, center_y: f64, zoom: f64, iter_max: u32) -> ReferenceOrbit {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 160, 100);
        params.center_x = center_x;
        params.center_y = center_y;
        let span_x = 4.0 / zoom;
        params.span_x = span_x;
        params.span_y = span_x * 100.0 / 160.0;
        params.iteration_max = iter_max;
        params.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&params, None, true).expect("ref orbit");
        orbit
    }

    /// À zoom 1e6, le pixel loop ComplexExp doit donner les mêmes
    /// classifications que la version f64 (iterate_pixel_unified) et que
    /// l'itération directe.
    #[test]
    fn unified_exp_matches_f64_at_zoom_1e6() {
        let iter_max = 1500u32;
        let cx = -1.7693831791955;
        let cy = 0.004236847918736;
        let zoom = 1e6;
        let span_x = 4.0 / zoom;
        let span_y = span_x * 100.0 / 160.0;
        let orbit = make_ref_orbit(cx, cy, zoom, iter_max);
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables =
            build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8).expect("BLA");
        let bla = &tables[0];

        let mut mismatches = 0usize;
        let mut total = 0usize;
        for i in (0..160).step_by(16) {
            for j in (0..100).step_by(10) {
                let dx = ((i as f64 + 0.5) / 160.0 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / 100.0 - 0.5) * span_y;
                let dc_exp = ComplexExp::from_complex64(Complex64::new(dx, dy));
                let res = iterate_pixel_unified_exp(
                    &orbit,
                    bla,
                    None,
                    &formula,
                    orbit.cref,
                    dc_exp,
                    ComplexExp::zero(),
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits {
                        iteration_max: iter_max,
                        bailout: 4.0,
                        max_perturb_iterations: 0,
                        max_bla_steps: 0,
                    },
                );
                let escaped_exp = res.iteration < iter_max;

                let c_abs = Complex64::new(cx + dx, cy + dy);
                let mut z = Complex64::new(0.0, 0.0);
                let mut nn = 0u32;
                while nn < iter_max && z.norm_sqr() < 16.0 {
                    z = z * z + c_abs;
                    nn += 1;
                }
                let escaped_direct = nn < iter_max;
                if escaped_exp != escaped_direct {
                    mismatches += 1;
                }
                total += 1;
            }
        }
        assert_eq!(mismatches, 0, "exp doit classifier comme direct à zoom 1e6");
        let _ = total;
    }

    /// Test deep zoom : zoom 1e20. À cette profondeur, dc_f64 underflowerait
    /// (~ 1e-20 / 160 = 1e-22, encore OK f64 mais le delta après quelques
    /// itérations en δ² serait ~1e-44 puis 1e-88 etc.). L'exp version
    /// préserve la magnitude via l'exponent séparé.
    ///
    /// On ne peut pas comparer à f64 direct (qui pète à ce zoom), donc on
    /// vérifie juste que le pixel loop termine sans NaN/Inf et produit un
    /// résultat (escape ou intérieur) plausible.
    #[test]
    fn unified_exp_zoom_1e20_terminates() {
        let iter_max = 2000u32;
        let cx = -1.7693831791955;
        let cy = 0.004236847918736;
        // Pour zoom 1e20, on a besoin d'une vraie référence HP. Sans ça
        // le ref center fait perdre toute la précision avant même de
        // commencer. Skip le test si la fonction make_ref_orbit ne peut
        // pas générer une orbite suffisamment précise.
        let zoom = 1e20;
        let orbit = make_ref_orbit(cx, cy, zoom, iter_max);
        if orbit.z_ref_f64.len() < 10 {
            eprintln!("orbite trop courte à zoom 1e20, skip");
            return;
        }
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let c_norm = (orbit.cref.re * orbit.cref.re + orbit.cref.im * orbit.cref.im).sqrt();
        let tables =
            build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8).expect("BLA");
        let bla = &tables[0];

        let dc_exp = ComplexExp {
            re: FloatExp::new(1.0, -70),
            im: FloatExp::new(2.0, -70),
        };
        let res = iterate_pixel_unified_exp(
            &orbit,
            bla,
            None,
            &formula,
            orbit.cref,
            dc_exp,
            ComplexExp::zero(),
            crate::fractal::bytecode::pixel_loop::PixelLoopLimits {
                iteration_max: iter_max,
                bailout: 4.0,
                max_perturb_iterations: 0,
                max_bla_steps: 0,
            },
        );
        // Pas de NaN, pas d'Inf.
        assert!(res.z_final.re.is_finite() && res.z_final.im.is_finite());
        // Le résultat est soit dans le set (n == iter_max) soit échappé
        // à un n < iter_max. Pas besoin de valeur précise — juste vivacité.
        eprintln!(
            "exp zoom 1e20 : n={} (max {}), z={:?}, rebases={}",
            res.iteration, iter_max, res.z_final, res.rebase_count
        );
    }

    /// Verrou over-skip BLA côté PATH EXP (mirror du sibling f64
    /// `bla_no_overskip_past_escape_julia_siegel`). Julia c=-0.8+0.156i : la
    /// référence (critique, centre 0,0) est BORNÉE (siegel) mais les pixels
    /// s'échappent → un saut BLA `l≥2` linéarisé autour de la réf bornée peut
    /// sauter par-dessus l'évasion propre du pixel et rapporter l'iter d'escape
    /// jusqu'à `l-1` trop tard. Le path exp partageait ce bloc SANS le guard
    /// (bug latent : exp seulement > 1e278 en prod, mais reproductible en
    /// forçant le path ; div_ratio 1.0, +2 uniforme sans le guard). Avec le
    /// guard, le path BLA suit le f64 direct au pixel près (biais ~0).
    #[test]
    fn exp_bla_no_overskip_past_escape_julia_siegel() {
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
            compute_reference_orbit(&params, None, true).expect("ref orbit (Julia)");
        let formula = compile_formula(FractalType::Julia, 2.0).unwrap();
        let c_norm = crate::fractal::perturbation::effective_pixel_size(&params)
            * ((width as f64).powi(2) + (height as f64).powi(2)).sqrt();
        let tables = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_norm, 6e-8)
            .expect("BLA (Julia)");
        let bla = &tables[0];

        let seed = Complex64::new(sx, sy);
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
        for j in 0..height {
            for i in 0..width {
                let dx = ((i as f64 + 0.5) / width as f64 - 0.5) * span_x;
                let dy = ((j as f64 + 0.5) / height as f64 - 0.5) * span_y;
                // Julia : delta_init = pixel, c_ref = seed, dc = 0.
                let delta_init = ComplexExp::from_complex64(Complex64::new(dx, dy));
                let res = iterate_pixel_unified_exp(
                    &orbit,
                    bla,
                    None,
                    &formula,
                    seed,
                    ComplexExp::zero(),
                    delta_init,
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits {
                        iteration_max: iter_max,
                        bailout,
                        max_perturb_iterations: 0,
                        max_bla_steps: 0,
                    },
                );
                if let Some(plain) = plain_escape(dx, dy) {
                    if res.iteration < iter_max {
                        let d = res.iteration as i64 - plain as i64;
                        sum_signed += d;
                        sum_abs += d.abs();
                        escaped += 1;
                    }
                }
            }
        }

        assert!(escaped > 500, "trop peu de pixels échappés ({escaped})");
        let mean_signed = sum_signed as f64 / escaped as f64;
        let mean_abs = sum_abs as f64 / escaped as f64;
        assert!(
            mean_signed.abs() < 0.5,
            "biais d'iter escape BLA exp vs f64 direct = {mean_signed:.4} (over-skip non gardé côté exp ?)"
        );
        assert!(
            mean_abs < 0.5,
            "erreur moyenne iter BLA exp vs f64 direct = {mean_abs:.4} (over-skip BLA exp)"
        );
    }
}
