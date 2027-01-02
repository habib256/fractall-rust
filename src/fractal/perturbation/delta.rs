use crate::fractal::bytecode::bla_quad::QuadTable;
use crate::fractal::bytecode::interp_batch::PhaseShape;
use num_complex::Complex64;
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::fractal::bytecode::bla_dual::BlaTableUnified;
use crate::fractal::bytecode::bla_dual_exp::BlaTableUnifiedExp;
use crate::fractal::bytecode::pixel_loop_exp::iterate_pixel_unified_exp;
use crate::fractal::bytecode::{build_bla_table_for_formula, Formula};
use crate::fractal::perturbation::bla::LazyBlaTable;
use crate::fractal::perturbation::orbit::{HybridBlaReferences, ReferenceOrbit};
use crate::fractal::perturbation::pixel_math::{
    compute_adaptive_glitch_tolerance, compute_smooth_iteration,
};
use crate::fractal::perturbation::series::{
    compute_series_skip, estimate_series_error, should_use_series, SeriesConfig, SeriesTable,
};
use crate::fractal::perturbation::types::{ComplexExp, DeltaResult, FloatExp};
use crate::fractal::{FractalParams, FractalType};

/// Compute adaptive batch size based on fractal power.
/// Inspired by rust-fractal-core's `iterations_before_check = 400 / power`.
/// For standard Mandelbrot (power=2): 200 iterations per batch.
/// For higher powers: smaller batches to check escape more frequently.
#[inline]
fn adaptive_batch_size(power: f64) -> u32 {
    if power <= 0.0 || !power.is_finite() {
        return 256;
    }
    (400.0 / power).round().clamp(64.0, 512.0) as u32
}

/// Troncature atom-domain de la référence : **ON par défaut**
/// (`FRACTALL_ATOM_PERIOD=0` force OFF pour debug/comparaison). Const pour la
/// durée du process (lu une fois). Mandelbrot uniquement, dès que la
/// perturbation est le path réel (`ATOM_PERIOD_PIXEL_SIZE_THRESHOLD`).
/// Deep (>1e280) : path HP ComplexExp + BLA FloatExp. Mid-range (1e13–1e280) :
/// réf tronquée cyclée par rebase-at-end du pixel
/// loop f64 (`ReferenceOrbit::atom_truncated`, extension 2026-07-12, G2).
///
/// **Pourquoi ON par défaut** (validation corpus 2026-07-11 vs F3 EXR) : le path
/// deep-interior par défaut (réf pleine + rebase-at-end) DIVERGE massivement de
/// F3 — ex. wfs_mb rendu **tout noir** (inside_mm 65479/65536), wfs4/wfs2/
/// wfs_extended/e1121/e1200/olbaid5/triangle rel Δ 0.03–1.3 %. La troncature
/// atom-domain (port F3, réf ComplexExp + BLA FloatExp) matche F3 à ~1e-4 rel
/// (inside_mm 0–12) ET rend 2–16× plus vite (wfs_mb 79→5 s). Aucune régression
/// sur les cas escape-time (e8000/e1000/e401 identiques). Cf. TODO G2.
pub(crate) fn atom_hp_enabled() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("FRACTALL_ATOM_PERIOD").ok().as_deref() != Some("0"))
}

// Cache de la BlaTableUnified partagé entre workers rayon.
//
// La table BLA (O(M) nœuds pour une orbite de M itérations) est CONSTRUITE UNE
// SEULE FOIS par render puis partagée en lecture seule via `Arc`. Avant, chaque
// worker rayon la reconstruisait dans son thread-local (16 builds redondants +
// 16 copies en RAM). Sur les deep zooms à longue orbite (dragon : 4 M nœuds,
// build ~1.2 s contendu × 16) ça dominait la phase pixel et saturait la bande
// passante mémoire. Désormais :
//   - `GLOBAL_BLA` (Mutex) : tables partagées, remplies par
//     `prewarm_bla_entry` AVANT toute boucle pixel. Le build ne tourne JAMAIS
//     sous ce verrou (cf. `get_or_build_bla_entry`).
//   - `BLA_UNIFIED_CACHE` (thread-local) : cache l'`Arc` pour que l'accès
//     par-pixel reste lock-free (pas de lock global dans la hot-loop).
// Clé d'invalidation : identité de l'orbite (cf. `OrbitIdentity` : ptr + len +
// EMPREINTE de contenu) + type / power / seuil BLA / tier dd + rayon `c_norm`.
//
// Le thread-local tient un `Rc` (poignée locale) autour de l'`Arc` partagé :
// le clone par pixel est un incrément NON atomique dans la mémoire du thread.
// Cloner l'`Arc` lui-même à chaque pixel faisait rebondir la ligne de cache du
// compteur entre tous les workers (visible au profil sur les vues peu chères).
type BlaEntryHandle = Rc<Arc<BlaUnifiedCacheEntry>>;

thread_local! {
    static BLA_UNIFIED_CACHE: RefCell<Option<BlaEntryHandle>> = const { RefCell::new(None) };
}

/// Dernière table construite (gardée en vie), et les précédentes tant qu'un
/// rendu en cours les tient : deux rendus simultanés (vue principale et preview
/// Julia) ne se reconstruisent pas mutuellement leur table.
struct GlobalBla {
    last: Option<Arc<BlaUnifiedCacheEntry>>,
    alive: Vec<Weak<BlaUnifiedCacheEntry>>,
}

impl GlobalBla {
    fn find(
        &self,
        orbit: &OrbitIdentity,
        c_norm: f64,
        params: &FractalParams,
    ) -> Option<Arc<BlaUnifiedCacheEntry>> {
        let hit = |e: &Arc<BlaUnifiedCacheEntry>| e.matches(orbit, c_norm, params);
        self.last
            .clone()
            .filter(hit)
            .or_else(|| self.alive.iter().filter_map(Weak::upgrade).find(hit))
    }

    fn insert(&mut self, entry: &Arc<BlaUnifiedCacheEntry>) {
        self.alive.retain(|w| w.strong_count() > 0);
        self.alive.push(Arc::downgrade(entry));
        self.last = Some(Arc::clone(entry));
    }
}

static GLOBAL_BLA: Mutex<GlobalBla> = Mutex::new(GlobalBla { last: None, alive: Vec::new() });

struct BlaUnifiedCacheEntry {
    orbit: OrbitIdentity,
    /// Rayon de validité (max |δc| de la vue) avec lequel les tables ont été
    /// bâties. Dans la clé : une orbite RÉUTILISÉE pour une vue plus large
    /// (zoom arrière, redimensionnement) garderait sinon des rayons de merge
    /// calculés pour un |δc| plus petit — sur-permissifs, donc over-skip.
    c_norm: f64,
    /// Empreinte de la formule hybride / à opcodes (0 = formule simple). Dans
    /// la clé : `[M,M]` et `[M]` ont la MÊME orbite primaire, donc la même
    /// identité d'orbite — sans cette empreinte un Mandelbrot nu pouvait
    /// recevoir l'entrée (et la formule à deux phases) du rendu hybride
    /// précédent.
    formula_key: u64,
    fractal_type: FractalType,
    multibrot_power: f64,
    bla_threshold: f64,
    formula: Formula,
    tables: Vec<BlaTableUnified>,
    /// Table BLA **double-double** (tier dd) — construite quand `use_dd_tier` et
    /// orbite dd disponible. `None` sinon. Permet au `pixel_loop_dd` de skipper
    /// des itérations en ~106 b sans réintroduire le plancher f64.
    use_dd_tier: bool,
    dd_table: Option<crate::fractal::bytecode::bla_dd::BlaTableDd>,
    /// Sauts du second ordre des voies f64 (`z² + c`).
    quad: Option<QuadTable<Complex64>>,
    /// Table BLA **FloatExp** (mantisse + exposant) — construite UNIQUEMENT quand
    /// `FRACTALL_ATOM_PERIOD=1` (path atom-tronqué HP, Mandelbrot). `None` sinon.
    /// Permet au `iterate_pixel_unified_exp_mandelbrot_hp` de skipper des
    /// itérations sans under/overflow des coefficients A/B sur réf graze deep
    /// zoom (~1e-8000). Une entrée par phase (mono-phase ⇒ Vec de 1).
    bla_exp: Option<Vec<BlaTableUnifiedExp>>,
    /// Table **Harmonic MLA** (Imagina, prototype G8.2) — construite UNIQUEMENT
    /// quand `harmonic_route_active` (gate `FRACTALL_HARMONIC_LA=1`, Mandelbrot
    /// f64 pur). `None` sinon. Même pattern de cache que la table BLA : un
    /// build par render, partagé entre workers via l'`Arc` de l'entrée.
    harmonic: Option<Arc<crate::fractal::bytecode::harmonic_mla::HarmonicMlaTable>>,
}

impl BlaUnifiedCacheEntry {
    /// Vrai si l'entrée correspond au render courant (même orbite, même rayon
    /// de vue, mêmes params BLA).
    fn matches(&self, orbit: &OrbitIdentity, c_norm: f64, params: &FractalParams) -> bool {
        self.orbit == *orbit
            && self.c_norm.to_bits() == c_norm.to_bits()
            && self.formula_key == hybrid_formula_key(params)
            && self.fractal_type == params.fractal_type
            && (self.multibrot_power - params.formula.multibrot_power).abs() <= 1e-12
            && (self.bla_threshold - params.perturbation.bla_threshold).abs() <= 1e-20
            && self.use_dd_tier == params.engine.use_dd_tier
    }
}

/// Empreinte de la formule hybride/opcodes des paramètres ; 0 pour une
/// formule simple (deux tests d'`Option`, rien d'autre sur le chemin par
/// pixel). FNV-1a sur le texte des opcodes ou la suite des types de phase.
fn hybrid_formula_key(params: &FractalParams) -> u64 {
    if !params.is_hybrid_formula() {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    if let Some(text) = params.formula.hybrid_opcodes.as_deref() {
        eat(b"opcodes:");
        eat(text.as_bytes());
    }
    if let Some(phases) = params.formula.hybrid_phases.as_deref() {
        eat(b"phases:");
        for ty in phases {
            eat(format!("{ty:?},").as_bytes());
        }
    }
    eat(&params.formula.multibrot_power.to_bits().to_le_bytes());
    h | 1
}

/// Rayon de validité BLA = max |δc| sur l'image (F3 `engine.cc:282` :
/// `c = pixel_spacing · pixel_precision` ≈ diagonale image en espace-c),
/// et NON `|cref|`. pixel_spacing = 4/zoom/height (HP-aware via
/// `effective_pixel_size`). Facteur **σ₁(K)** (G4, ex-P1.6.b-bis) : quand la
/// transform pixel→c est non-conforme (K skewé produit par le nucleus finder
/// hybride, jalon 5f), la grille de δc est étirée d'un facteur σ₁ ≥ 1 — sans
/// lui, max |δc| est sous-estimé → rayons de merge sur-permissifs → over-skip
/// BLA. σ₁ = 1 (rotation pure / pas de transform) → no-op bit-identique.
pub(crate) fn bla_c_norm(params: &FractalParams) -> f64 {
    bla_c_norm_for(
        params,
        crate::fractal::perturbation::effective_pixel_size(params),
    )
}

/// [`bla_c_norm`] quand l'appelant tient déjà `effective_pixel_size(params)`
/// (chemin par pixel : une seule évaluation au lieu de deux).
#[inline]
fn bla_c_norm_for(params: &FractalParams, pixel_spacing: f64) -> f64 {
    pixel_spacing * bla_radius_px(params)
}

/// max |δc| majoré, en pixels : la diagonale entière (deux fois l'écart au
/// centre), étirée par σ₁(K) — davantage si la référence est un noyau à plus
/// d'une demi-diagonale du centre de vue.
pub(crate) fn bla_c_norm_fexp(params: &FractalParams) -> FloatExp {
    let (sx, sy) = crate::fractal::perturbation::effective_spans_fexp(params);
    let side = |s: FloatExp, n: u32| s.abs().div(FloatExp::from_f64(n.max(1) as f64));
    side(sx, params.width).max(side(sy, params.height)) * bla_radius_px(params)
}

/// Rayon de [`bla_c_norm`] en pixels.
fn bla_radius_px(params: &FractalParams) -> f64 {
    let diag_px = ((params.width as f64).powi(2) + (params.height as f64).powi(2)).sqrt();
    let radius = diag_px * params.transform_sigma1();
    radius.max(0.5 * radius + params.sampling.reference_distance_px)
}

/// Harmonic LA est-elle moins chère que la BLA sur cette vue ? 64 pixels menés par
/// les deux boucles ; le coût vient du NOMBRE de pas, jamais du temps écoulé :
/// le choix ne dépend ni de la machine ni de sa charge.
fn harmonic_beats_bla(
    params: &FractalParams,
    ref_orbit: &ReferenceOrbit,
    table: &crate::fractal::bytecode::harmonic_mla::HarmonicMlaTable,
    bla: &BlaTableUnified,
    quad: Option<&QuadTable<Complex64>>,
) -> bool {
    use crate::fractal::bytecode::{harmonic_mla, pixel_loop, pixel_loop_lanes as lanes, reliability::StepCount};
    use rayon::prelude::*;
    const SIDE: usize = 8;
    let (sx, sy) = crate::fractal::perturbation::effective_spans_fexp(params);
    let (sx, sy) = (sx.to_f64(), sy.to_f64());
    let (a, b, c, d) = params.transform_matrix().unwrap_or((1.0, 0.0, 0.0, 1.0));
    let at = |k: usize, span: f64| ((k as f64 + 0.5) / SIDE as f64 - 0.5) * span;
    let limits = pixel_loop::PixelLoopLimits::uncapped(params.iteration_max, params.bailout);
    // La concurrente : les voies, si elles savent lire cette orbite.
    let jumps = quad.map_or(lanes::Jumps::Linear(bla), lanes::Jumps::Quad);
    let in_lanes = lanes::LaneReference::new(ref_orbit, jumps);
    let (la, mip) = (0..SIDE * SIDE)
        .into_par_iter()
        .map(|k| {
            let (x, y) = (at(k % SIDE, sx), at(k / SIDE, sy));
            let dc = Complex64::new(a * x + b * y, c * x + d * y);
            let mut n = (StepCount::default(), StepCount::default());
            harmonic_mla::count_steps(ref_orbit, table, dc, params.iteration_max, params.bailout, &mut n.0);
            match &in_lanes {
                Some(r) => n.1 = lanes::count_steps(r, jumps, dc, limits),
                None => pixel_loop::count_steps(ref_orbit, bla, dc, limits, &mut n.1),
            }
            n
        })
        .reduce(Default::default, |p, q| (p.0.plus(q.0), p.1.plus(q.1)));
    if crate::fractal::perturbation::perf_enabled() {
        eprintln!("[HARMONIC-TRIAL] la={la:?} bla={mip:?}");
    }
    cheaper_by_steps(la, mip)
}

/// Prix (ns·fil, tous les fils pris) d'un pas direct et d'un saut : 14 et 28 pour
/// Harmonic LA, un pixel à la fois ; 5 et 51 pour la BLA en voies. Ajustés sur
/// seize vues du corpus à 960×540 (2026-12-26), à 20 % près sur presque toutes.
fn cheaper_by_steps(
    la: crate::fractal::bytecode::reliability::StepCount,
    bla: crate::fractal::bytecode::reliability::StepCount,
) -> bool {
    14 * la.direct + 28 * la.jumps < 5 * bla.direct + 51 * bla.jumps
}

/// Construit l'entrée cache BLA (table unifiée + éventuelle table dd) pour ce
/// render. Coûteux (O(M) en taille d'orbite) — appelé UNE fois par render, sous
/// le lock global (cf. `get_or_build_bla_entry`).
fn build_bla_entry(
    params: &FractalParams,
    ref_orbit: &ReferenceOrbit,
    c_norm: f64,
    orbit: OrbitIdentity,
    formula: &Formula,
) -> Option<Arc<BlaUnifiedCacheEntry>> {
    // Epsilon de validité BLA = précision machine du **type de coefficient**.
    // F3 (`engine.cc:283`) hardcode `e = 1/2²⁴` avec un FIXME explicite
    // (« hardcoded 24 is not enough in all circumstances ») PARCE QUE ses
    // coefficients BLA sont en mantisse `float` (24 b) : `e = 2^-(mantissa_bits)`.
    // Nos tables mat2 sont en **f64 (53 b de mantisse)** → l'epsilon fidèle est
    // `2⁻⁵³`, PAS le `bla_threshold` par défaut (2⁻²⁴, hérité tel quel du FIXME
    // F3 mais calibré pour f32). Avec 2⁻²⁴ la BLA introduit une erreur relative
    // ~2⁻²⁵ par saut accepté (le terme δ² droppé, borné par r = ε·|Z|) qui,
    // accumulée sur les scènes ultra-sensibles (Lyapunov élevé), sature bien
    // avant le plancher f64 : mandelbrot-e30 en f64 pur FAIL div 0.036 vs GMP,
    // e15/e20 WARN (max_diff 349/415). À 2⁻⁵³ ces mêmes vues redeviennent
    // **pixel-exactes GMP** (e15/e20 max_diff=0) et e30 tombe à div 3e-4 (=
    // niveau du pas direct sans BLA / du kernel GPU f64). Coût : rayons plus
    // petits → moins de skips longs (BLA moins agressive) mais correcte.
    // NB : le tier **exp** (FloatExp, `bla_exp` plus bas) est passé à 2⁻⁵³
    // AUSSI le 2026-11-05 (`EXP_BLA_EPSILON`). L'ancienne « réfutation 2× »
    // (e1000 pixel-identique, liiiines inchangé) était juste sur ces deux cas
    // mais fausse en général : jugé contre le tier dd (== GMP pur), 2⁻²⁴
    // laissait des pixels faux sur 21/32 cas profonds (safari 80, e634 66…)
    // que 2⁻⁵³ corrige. liiiines/e318 relèvent d'une autre cause (plancher δ,
    // détecteur de fiabilité). Le dd a son 2⁻⁸⁰.
    const F64_BLA_EPSILON: f64 = 1.0 / (1u64 << 53) as f64; // 2⁻⁵³ ≈ 1.11e-16
                                                            // G4 jalon 5b : pour un hybride multi-phase, `tables[p]` est bâtie CYCLÉE
                                                            // sur la réf de phase p (F3 `hybrid_blas` : `blasR2calc(Z[phase], opss, …,
                                                            // phase)`) — le single-step à l'index i utilise `phases[(p+i) % N]`, la
                                                            // même séquence que l'itération de `refs[p]`. Consommées par
                                                            // `iterate_pixel_unified{,_exp}_multi_phase` (`tables[phase].lookup`).
    let n_phases = formula.phases.len();
    let tables = if n_phases > 1 {
        if ref_orbit.hybrid_phase_refs.len() + 1 != n_phases {
            return None; // réfs par phase manquantes (défensif, cf. jalon 5a)
        }
        (0..n_phases)
            .map(|p| {
                let orbit_p = if p == 0 {
                    ref_orbit
                } else {
                    &ref_orbit.hybrid_phase_refs[p - 1]
                };
                crate::fractal::bytecode::bla_dual::BlaTableUnified::build_cycled(
                    &orbit_p.z_ref_f64,
                    formula,
                    p,
                    c_norm,
                    F64_BLA_EPSILON,
                )
            })
            .collect()
    } else {
        build_bla_table_for_formula(formula, &ref_orbit.z_ref_f64, c_norm, F64_BLA_EPSILON)?
    };
    // Table BLA dd (tier dd Mandelbrot) : coefficients ~106 b depuis l'orbite dd.
    // **Epsilon = 2⁻⁸⁰** (calibré empiriquement 2026-07-15, ex-2⁻¹⁰⁶), PAS
    // `bla_threshold` (2⁻²⁴, tuné f32) : avec 2⁻²⁴ la BLA introduirait une
    // erreur ~24 b qui masquerait la précision dd (div_ratio au plancher f64,
    // cf. TODO G-dd). L'erreur relative par saut accepté est ~ε/2 quelle que
    // soit sa longueur (le terme δ² droppé est borné par le rayon r = ε·|Z|) ;
    // 2⁻⁸⁰ reste ≫ sous le bruit f64 (2⁻⁵²) qui motive le tier dd, tout en
    // élargissant les rayons de 2²⁶ vs l'epsilon machine dd. Bissection QA
    // (presets dd 96², max_diff vs GMP pur) : 2⁻¹⁰⁶/2⁻⁸⁰/2⁻⁷² exacts partout,
    // **2⁻⁶⁴ casse e30 (max_diff=14)** → 2⁻⁸⁰ = 16 bits de marge sous la
    // falaise observée. Gains : e100 744→500 ms, e30 4.8→4.1 s ; presets
    // peu profonds (seahorse/misiurewicz/minibrot) inchangés (leurs δ
    // relatifs restent au-dessus des rayons, avant comme après).
    let dd_table = if params.engine.use_dd_tier
        && crate::fractal::wisdom::dd_tier_applicable(params)
        && ref_orbit.has_dd()
    {
        use crate::fractal::bytecode::bla_dd::DD_BLA_EPSILON;
        Some(
            crate::fractal::bytecode::bla_dd::BlaTableDd::build_mandelbrot(
                &ref_orbit.z_ref_dd,
                c_norm,
                DD_BLA_EPSILON,
            ),
        )
    } else {
        None
    };
    // Table BLA FloatExp (path atom-tronqué HP, défaut au-delà de ~1e280).
    // Construite depuis `ref_orbit.z_ref` (ComplexExp) — préserve les grazes
    // ~1e-8000. c_norm recalculé en FloatExp via les spans HP (le c_norm f64
    // underflow à 0 en deep zoom).
    //
    // ⚠️ Epsilon **2⁻⁵³** (`EXP_BLA_EPSILON`, 2026-11-05) et non plus
    // `bla_threshold` = 2⁻²⁴. L'ancienne conclusion « 2⁻⁵³ réfuté 2×, zéro gain
    // de correction » était FAUSSE : elle comparait l'exp à lui-même faute de
    // juge fiable aux grandes profondeurs. Contre le tier dd (lui-même == GMP
    // pur, vérifié e318), sur 32 cas profonds du corpus à 96² : ε = 2⁻²⁴ →
    // pixels faux sur 21 cas (safari 80, e634 66, e890 57, olbaid3 47…) ;
    // ε = 2⁻⁵³ → résidu ≤ 9 px hors plancher δ (e318/liiiines, traités par le
    // détecteur de fiabilité). Coût mesuré ≈ +5 % cumulé.
    //
    // ⚠️ PERF : `bla_exp` n'est LU que par le path pixel `use_exp_path`
    // (`try_bytecode_unified_path`, `pixel_size < pixel_size_exp_threshold()`,
    // 1e-280). Aux zooms f64 (~1e13 … 1e280) le pixel loop f64 lit `tables`
    // et JAMAIS `bla_exp` → le construire est du poids mort (build FloatExp
    // O(M) sur toute l'orbite, ~10× le build f64 : glitch_test_2 250 k iters
    // = 0.14 s gaspillés). On le gate sur la MÊME condition que son unique
    // consommateur pour ne le matérialiser que quand le path exp sera pris.
    let exp_path_active =
        crate::fractal::perturbation::effective_pixel_size(params) < pixel_size_exp_threshold();
    let bla_exp = if exp_path_active
        && (atom_hp_enabled() || !crate::fractal::bytecode::pixel_loop_scaled::is_plain_mandelbrot(formula))
        && ref_orbit.z_ref.len() >= 2
    {
        let epsilon_fexp = FloatExp::from_f64(EXP_BLA_EPSILON);
        let c_norm_fexp = if Formula::is_julia_for(params.fractal_type) {
            // `dc = 0` pour tous les pixels : le terme B·dc n'existe pas.
            FloatExp::zero()
        } else {
            bla_c_norm_fexp(params)
        };
        Some(
            (0..n_phases)
                .map(|p| {
                    let orbit_p = if p == 0 { ref_orbit } else { &ref_orbit.hybrid_phase_refs[p - 1] };
                    BlaTableUnifiedExp::build_cycled(
                        &orbit_p.z_ref,
                        &formula.phases,
                        p,
                        c_norm_fexp,
                        epsilon_fexp,
                    )
                })
                .collect(),
        )
    } else {
        None
    };
    let quad = (crate::fractal::bytecode::pixel_loop_scaled::is_plain_mandelbrot(formula)
        && !exp_path_active
        && quad_enabled()
        && ref_orbit.z_ref_f64.first() == Some(&Complex64::new(0.0, 0.0)))
    .then(|| {
        let z = &ref_orbit.z_ref_f64;
        QuadTable::build(z.len(), |i| z[i] * 2.0, c_norm, F64_BLA_EPSILON)
    })
    .flatten();
    // Table Harmonic LA (G8.2 → routage wisdom G9.3). Construite ici (une fois
    // par render, hors verrou) quand harmonic est candidat ET que la
    // décision de routage est prise : Forced (gate env legacy) → toujours ;
    // **Auto (défaut)** → probe `detect_period0` + politique wisdom (classe
    // « période courte », gagne 1.7-5.9× ; cf. `route_harmonic_auto`). La
    // PRÉSENCE de la table dans l'entrée = le signal de routage per-pixel.
    let harmonic = if harmonic_route_active(params, ref_orbit) {
        use crate::fractal::bytecode::harmonic_mla as hla;
        let mode = hla::harmonic_mode();
        let route = match mode {
            hla::HarmonicMode::Forced(_) => true,
            hla::HarmonicMode::Auto => crate::fractal::wisdom::route_harmonic_auto(
                hla::detect_period0(&ref_orbit.z_ref_f64),
            ),
            hla::HarmonicMode::Off => false, // inatteignable (candidat None)
        };
        if route {
            let variant = hla::harmonic_variant().unwrap_or(hla::HarmonicVariant::Lla);
            let built = match variant {
                hla::HarmonicVariant::Lla => hla::build_harmonic_lla_table(&ref_orbit.z_ref_f64),
                hla::HarmonicVariant::Mla => hla::build_harmonic_mla_table(&ref_orbit.z_ref_f64),
            };
            // En Auto la période ne fait que présélectionner : un essai compte les
            // pas des deux boucles et garde la moins chère.
            let forced = matches!(mode, hla::HarmonicMode::Forced(_));
            built.filter(|t| forced || harmonic_beats_bla(params, ref_orbit, t, &tables[0], quad.as_ref())).map(|t| {
                // Log une-fois-par-table : toujours en Forced (outil d'A/B),
                // suivant FRACTALL_PERTURB_STATS en Auto (opt-out, comme les
                // autres lignes perf).
                if matches!(mode, hla::HarmonicMode::Forced(_))
                    || crate::fractal::perturbation::perf_enabled()
                {
                    eprintln!(
                        "[HARMONIC] mode={:?} variant={:?} stages={} steps={} orbit_len={} period0={}",
                        mode,
                        variant,
                        t.stages.len(),
                        t.steps.len(),
                        ref_orbit.z_ref_f64.len(),
                        t.period0
                    );
                }
                Arc::new(t)
            })
        } else {
            None
        }
    } else {
        None
    };
    Some(Arc::new(BlaUnifiedCacheEntry {
        orbit,
        c_norm,
        formula_key: hybrid_formula_key(params),
        fractal_type: params.fractal_type,
        multibrot_power: params.formula.multibrot_power,
        bla_threshold: params.perturbation.bla_threshold,
        formula: formula.clone(),
        tables,
        use_dd_tier: params.engine.use_dd_tier,
        dd_table,
        quad,
        bla_exp,
        harmonic,
    }))
}

/// Renvoie l'entrée cache BLA du render courant, en la construisant UNE seule
/// fois et en la partageant entre tous les workers rayon via `Arc`.
///
/// Chemin rapide : thread-local (lock-free, hot-loop par-pixel). Si absent ou
/// périmé, prend le lock global : le premier worker construit, les autres
/// attendent puis clonent l'`Arc` (un seul build, une seule table en RAM).
/// Identité de l'orbite pour la clé du cache BLA. Par défaut : (ptr, len) de
/// `z_ref_f64`. Quand une réf COMPRESSÉE existe (phase 2, gate
/// `FRACTALL_COMPRESS_REF=1` au build d'orbite) : (ptr, len logique) des
/// waypoints — identité STABLE à travers la libération des tableaux pleins
/// (cf. `mod.rs::strip_orbit_arrays_for_compress` : prewarm AVANT le strip,
/// lookups par-pixel APRÈS ; le buffer waypoints ne bouge pas tant que le
/// `ReferenceOrbit` n'est pas cloné, garanti par le strip via `Arc::try_unwrap`).
fn orbit_identity(ref_orbit: &ReferenceOrbit) -> OrbitIdentity {
    let (ptr, len) = match ref_orbit.compressed_f64.as_ref() {
        Some(c) if !c.waypoints.is_empty() => (c.waypoints.as_ptr() as usize, c.len as usize),
        _ => (
            ref_orbit.z_ref_f64.as_ptr() as usize,
            ref_orbit.z_ref_f64.len(),
        ),
    };
    // Empreinte de CONTENU, O(1) : l'adresse seule ne suffit pas — une orbite
    // libérée puis une autre de même longueur réallouée au même endroit
    // (rendus successifs sans cache : suite QA, keyframes vidéo au même
    // centre, GUI après un changement de type) donnerait la table BLA de
    // l'ANCIENNE orbite. Le centre + trois valeurs de l'orbite (début, milieu,
    // fin : deux orbites distinctes divergent en fin de course) lèvent
    // l'ambiguïté sans relire le tableau.
    let z = &ref_orbit.z_ref_f64;
    let mut fingerprint = ref_orbit.cref.re.to_bits().rotate_left(7)
        ^ ref_orbit.cref.im.to_bits().rotate_left(29)
        ^ ref_orbit.phase_offset as u64;
    if !z.is_empty() {
        for (k, idx) in [z.len() / 3, z.len() / 2, z.len() - 1].into_iter().enumerate() {
            let v = z[idx];
            fingerprint = fingerprint.rotate_left(13)
                ^ v.re.to_bits().wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ v.im.to_bits().rotate_left(17 + k as u32);
        }
    }
    OrbitIdentity {
        ptr,
        len,
        fingerprint,
    }
}

/// Identité d'une orbite pour la clé du cache BLA (cf. [`orbit_identity`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OrbitIdentity {
    ptr: usize,
    len: usize,
    fingerprint: u64,
}

/// Chemin rapide par pixel : l'entrée du thread si elle correspond au render.
#[inline]
fn cached_bla_entry(
    orbit: &OrbitIdentity,
    c_norm: f64,
    params: &FractalParams,
) -> Option<BlaEntryHandle> {
    BLA_UNIFIED_CACHE.with(|cell| {
        cell.borrow()
            .as_ref()
            .filter(|e| e.matches(orbit, c_norm, params))
            .cloned()
    })
}

/// `formula` : `None` = la compiler ici, SEULEMENT si le thread-local manque
/// (une fois par worker et par render) — le chemin par pixel n'alloue plus de
/// `Formula` pour la jeter.
fn get_or_build_bla_entry(
    params: &FractalParams,
    ref_orbit: &ReferenceOrbit,
    c_norm: f64,
    formula: Option<&Formula>,
) -> Option<BlaEntryHandle> {
    let orbit = orbit_identity(ref_orbit);

    // 1. Chemin rapide thread-local.
    if let Some(handle) = cached_bla_entry(&orbit, c_norm, params) {
        return Some(handle);
    }

    // 2. Cache global. ⚠️ Ne JAMAIS construire sous ce verrou : le build est
    //    parallèle, un worker rayon qui l'attend vole un pixel du même rendu,
    //    lequel redemande le verrou — tout le pool s'endort (blocage réel de la
    //    sonde d'itérations, verrou `parallel_bla_requests_never_deadlock`).
    //    Des workers arrivés ensemble sans préconstruction bâtissent chacun leur
    //    table (la première rangée gagne) : d'où `prewarm_bla_entry` avant
    //    chaque boucle pixel.
    let global = || GLOBAL_BLA.lock().unwrap_or_else(|p| p.into_inner());
    let cached = global().find(&orbit, c_norm, params);
    let arc = match cached {
        Some(e) => e,
        None => {
            let compiled;
            let formula = match formula {
                Some(f) => f,
                None => {
                    compiled = crate::fractal::bytecode::formula_for_params(params)?;
                    &compiled
                }
            };
            let built = build_bla_entry(params, ref_orbit, c_norm, orbit, formula)?;
            let mut guard = global();
            match guard.find(&orbit, c_norm, params) {
                Some(first) => first,
                None => {
                    guard.insert(&built);
                    built
                }
            }
        }
    };

    // 3. Peupler le thread-local pour les prochains pixels de ce worker.
    let handle: BlaEntryHandle = Rc::new(arc);
    BLA_UNIFIED_CACHE.with(|cell| *cell.borrow_mut() = Some(handle.clone()));
    Some(handle)
}

/// Pré-construit (et met en cache global) la table BLA du render AVANT la boucle
/// pixel parallèle, pendant que tous les cœurs rayon sont libres. Le build est
/// parallélisé (cf. `BlaTableUnified::build`) mais ce parallélisme n'a d'effet
/// que si des cœurs sont disponibles, et des workers sans table la bâtiraient
/// chacun de leur côté. En pré-chauffant depuis le thread séquentiel de `render_perturbation_with_cache`,
/// le build utilise tout le pool. No-op si le path bytecode ne s'applique pas
/// (le pixel loop construira comme avant). **Bit-identique** : même build, plus
/// tôt. `ref_orbit` DOIT être l'orbite que la boucle pixel utilisera (même ptr
/// `z_ref_f64` → hit cache), sinon simple rebuild sans régression.
pub fn prewarm_bla_entry(params: &FractalParams, ref_orbit: &ReferenceOrbit) {
    if !params.engine.use_bytecode_engine {
        return;
    }
    // G4 jalon 5b : la formule EFFECTIVE (hybride incluse) — le prewarm doit
    // couvrir le multi-phase, sinon les tables cyclées PAR PHASE (N × orbite
    // pleine, cf. build_bla_entry) se construisent, une fois par worker, pendant
    // la phase pixel, workers parqués → build SERIAL = ~tout le temps pixel
    // ([M,M] e50 96² : pixels 3.3 s ≈ le build ; prewarmé, le build est
    // parallèle et hors du chemin critique).
    let formula = match crate::fractal::bytecode::formula_for_params(params) {
        Some(f) => f,
        None => return,
    };
    let pixel_size = crate::fractal::perturbation::effective_pixel_size(params);
    if !(pixel_size > 0.0) {
        return;
    }
    // c_norm identique à `try_bytecode_unified_path` (rayon de validité BLA).
    let c_norm = bla_c_norm(params);
    let _ = get_or_build_bla_entry(params, ref_orbit, c_norm, Some(&formula));
}

/// Frame dd (`use_dd_tier`) itérée par tuiles en voies vectorielles
/// (`pixel_loop_dd::lanes`).
pub(crate) struct DdLanesFrame {
    z_ref: Vec<[f64; 4]>,
    /// `dc` sous le f64.
    deep: bool,
    first: crate::fractal::bytecode::pixel_loop_dd::lanes::DdTable,
    /// Table du second essai, bâtie ici : hors des tâches de tuile.
    fine: Arc<crate::fractal::bytecode::pixel_loop_dd::lanes::DdTable>,
    /// Table de la boucle mono-pixel, sans objet au second ordre : tout `dc` y passe
    /// par les voies.
    entry: Option<Arc<BlaUnifiedCacheEntry>>,
    limits: crate::fractal::bytecode::pixel_loop::PixelLoopLimits,
    params: FractalParams,
}

impl DdLanesFrame {
    /// `None` si l'orbite ou les réglages sortent du domaine des voies
    /// (chaque pixel passe alors par `iterate_pixel_with_dd`).
    pub(crate) fn new(params: &FractalParams, ref_orbit: &ReferenceOrbit) -> Option<Self> {
        use crate::fractal::bytecode::pixel_loop_dd::lanes;
        let limits = crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params);
        let c_max = bla_c_norm_fexp(params);
        let deep = quad_enabled();
        if !lanes::supported(ref_orbit, &[], &limits, deep) {
            return None;
        }
        let entry = if quad_enabled() {
            None
        } else {
            Some(Arc::clone(&*get_or_build_bla_entry(params, ref_orbit, bla_c_norm(params), None)?))
        };
        use crate::fractal::bytecode::bla_dd::{DD_BLA_EPSILON, DD_FINE_EPSILON};
        let build = |eps| lanes::DdTable::for_view(&ref_orbit.z_ref_dd, c_max, eps, quad_enabled());
        let (first, fine) = (build(DD_BLA_EPSILON), Arc::new(build(DD_FINE_EPSILON)));
        Some(Self {
            z_ref: lanes::plain_orbit(&ref_orbit.z_ref_dd),
            deep,
            first,
            fine,
            entry,
            limits,
            params: params.clone(),
        })
    }

    /// Pixels de `dcs` sur le fil appelant : `(itérations, z, borne dd)`.
    /// Un `dc` hors du domaine des voies fait passer le lot par la boucle
    /// mono-pixel.
    pub(crate) fn iterate(
        &self,
        ref_orbit: &ReferenceOrbit,
        dcs: &[crate::fractal::perturbation::dd::ComplexDDExp],
    ) -> Vec<(u32, Complex64, f32)> {
        use crate::fractal::bytecode::pixel_loop_dd as pdd;
        let table = self.entry.as_ref().and_then(|e| e.dd_table.as_ref());
        if pdd::lanes::supported(ref_orbit, dcs, &self.limits, self.deep) {
            let z = pdd::lanes::DdOrbit { plain: &self.z_ref, exact: &ref_orbit.z_ref_dd };
            let mut out = pdd::lanes::iterate(z, Some(&self.first), || Arc::clone(&self.fine), dcs, &self.limits, false, true);
            for (r, dc) in out.iter_mut().zip(dcs) {
                r.2 = r.2.max(dd_central_bound(&self.params, ref_orbit, dc, r.0, r.1));
            }
            return out;
        }
        dcs.iter()
            .map(|&dc| {
                let zero = crate::fractal::perturbation::dd::ComplexDDExp::ZERO;
                let (r, bound) = pdd::iterate_pixel_unified_ddexp_mandelbrot_tracked(
                    ref_orbit, table, dc, zero, self.limits, true,
                );
                (r.iteration, r.z_final, bound.max(dd_central_bound(&self.params, ref_orbit, &dc, r.iteration, r.z_final)))
            })
            .collect()
    }
}

/// Frame f64 Mandelbrot itérée par voies (`bytecode::pixel_loop_lanes`) : mêmes
/// bits que [`iterate_pixel_with_dd`] pixel par pixel.
pub(crate) struct F64LanesFrame {
    reference: crate::fractal::bytecode::pixel_loop_lanes::LaneReference,
    entry: Arc<BlaUnifiedCacheEntry>,
    limits: crate::fractal::bytecode::pixel_loop::PixelLoopLimits,
}

impl F64LanesFrame {
    /// `None` si le rendu ne passe pas par la boucle f64 Mandelbrot tracée
    /// (mêmes conditions que `try_bytecode_unified_path`).
    pub(crate) fn new(params: &FractalParams, ref_orbit: &ReferenceOrbit) -> Option<Self> {
        use crate::fractal::bytecode::{pixel_loop_lanes as lanes, reliability::reliability_mode};
        let c = &params.channels;
        let pixel_size = crate::fractal::perturbation::effective_pixel_size(params);
        let limits = crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params);
        let plain = params.fractal_type == FractalType::Mandelbrot
            && !params.is_hybrid_formula()
            && params.engine.use_bytecode_engine
            && !(c.enable_orbit_traps || c.enable_distance_estimation || c.enable_interior_detection)
            && !(crate::fractal::wisdom::dd_requested(params) && ref_orbit.has_dd())
            && pixel_size > 0.0
            && !crate::fractal::wisdom::wants_exp(pixel_size)
            && !compressed_ref_route_active(params, ref_orbit);
        if !plain || !f64_lanes_enabled() || !reliability_mode().tracks() || !lanes::limits_supported(&limits) {
            return None;
        }
        let entry = get_or_build_bla_entry(params, ref_orbit, bla_c_norm(params), None)?;
        if entry.harmonic.is_some() || !crate::fractal::bytecode::pixel_loop_scaled::is_plain_mandelbrot(&entry.formula) {
            return None;
        }
        let reference = lanes::LaneReference::new(ref_orbit, entry.lane_jumps())?;
        if crate::fractal::perturbation::perf_enabled() {
            let (sx, sy) = crate::fractal::perturbation::effective_spans_fexp(params);
            let (sx, sy) = (sx.to_f64(), sy.to_f64());
            let n = (0..64).fold(crate::fractal::bytecode::reliability::StepCount::default(), |n, k| {
                let at = |k: usize, s: f64| ((k as f64 + 0.5) / 8.0 - 0.5) * s;
                n.plus(lanes::count_steps(&reference, entry.lane_jumps(), Complex64::new(at(k % 8, sx), at(k / 8, sy)), limits))
            });
            eprintln!("[LANES] per pixel: direct={} jumps={} reference={}", n.direct / 64, n.jumps / 64, ref_orbit.z_ref_f64.len());
        }
        Some(Self { reference, entry: Arc::clone(&entry), limits })
    }

    /// `(itérations, z, borne, référence épuisée)` de chaque `dc`, sur le fil
    /// appelant. `None` : annulé.
    pub(crate) fn iterate(
        &self,
        params: &FractalParams,
        ref_orbit: &ReferenceOrbit,
        dcs: &[Complex64],
        blocks: &[crate::fractal::bytecode::trunk::Block<Complex64>],
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<Vec<(u32, Complex64, f32, bool)>> {
        let (table, eps) = (self.entry.lane_jumps(), F64_BLA_EPSILON_PIXEL);
        let all = crate::fractal::bytecode::pixel_loop_lanes::iterate(&self.reference, table, dcs, self.limits, eps, blocks, cancel)?;
        let judge = |(r, dc): (crate::fractal::bytecode::pixel_loop_lanes::LanePixel, &Complex64)| {
            let mut bound = exit_undetermined(r.bound, r.z, ref_orbit.cref + dc, params.bailout, PhaseShape::SQUARE);
            if dc.re == 0.0 && dc.im == 0.0 {
                bound = bound.max(central_bound(params, ref_orbit, r.iteration, r.z, U_F64));
            }
            (r.iteration, r.z, bound, r.exhausted)
        };
        Some(all.into_iter().zip(dcs).map(judge).collect())
    }
}

/// Frame Mandelbrot au-delà de 1e280 itérée par voies
/// (`bytecode::pixel_loop_lanes::exp`).
pub(crate) struct ExpLanesFrame {
    reference: crate::fractal::bytecode::pixel_loop_lanes::exp::ExpReference,
    limits: crate::fractal::bytecode::pixel_loop::PixelLoopLimits,
}

impl ExpLanesFrame {
    /// `None` si le rendu ne passe pas par la boucle exp Mandelbrot tracée.
    pub(crate) fn new(params: &FractalParams, ref_orbit: &ReferenceOrbit) -> Option<Self> {
        use crate::fractal::bytecode::{pixel_loop_lanes as lanes, reliability::reliability_tracks_exp};
        let c = &params.channels;
        let pixel_size = crate::fractal::perturbation::effective_pixel_size(params);
        let limits = crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params);
        let plain = params.fractal_type == FractalType::Mandelbrot
            && !params.is_hybrid_formula()
            && params.engine.use_bytecode_engine
            && params.seed == Complex64::new(0.0, 0.0)
            && !(c.enable_orbit_traps || c.enable_distance_estimation || c.enable_interior_detection)
            && !(crate::fractal::wisdom::dd_requested(params) && ref_orbit.has_dd())
            && crate::fractal::wisdom::wants_exp(pixel_size)
            && pixel_size < PIXEL_SIZE_EXP_THRESHOLD
            && atom_hp_enabled()
            && !compressed_ref_route_active(params, ref_orbit);
        if !plain
            || !f64_lanes_enabled()
            || !quad_enabled()
            || !reliability_tracks_exp()
            || !lanes::limits_supported(&limits)
        {
            return None;
        }
        let reference = lanes::exp::ExpReference::new(ref_orbit, bla_c_norm_fexp(params), EXP_BLA_EPSILON)?;
        Some(Self { reference, limits })
    }

    /// Cf. [`F64LanesFrame::iterate`].
    pub(crate) fn iterate(
        &self,
        params: &FractalParams,
        ref_orbit: &ReferenceOrbit,
        dcs: &[ComplexExp],
        blocks: &[crate::fractal::bytecode::trunk::Block<ComplexExp>],
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<Vec<(u32, Complex64, f32, bool)>> {
        let all = crate::fractal::bytecode::pixel_loop_lanes::exp::iterate(&self.reference, dcs, self.limits, blocks, cancel)?;
        let judge = |(r, dc): (crate::fractal::bytecode::pixel_loop_lanes::LanePixel, &ComplexExp)| {
            let c = ref_orbit.cref + dc.to_complex64_approx();
            let mut bound = exit_undetermined(r.bound, r.z, c, params.bailout, PhaseShape::SQUARE);
            if dc.re.mantissa == 0.0 && dc.im.mantissa == 0.0 {
                bound = bound.max(central_bound(params, ref_orbit, r.iteration, r.z, U_F64));
            }
            (r.iteration, r.z, bound, r.exhausted)
        };
        Some(all.into_iter().zip(dcs).map(judge).collect())
    }
}

/// Donne à `f` la table BLA f64 d'un rendu `z² + c` (`None` : pas de table).
/// À appeler hors de toute tâche rayon : elle peut être à bâtir.
pub(crate) fn with_square_table<R>(
    params: &FractalParams,
    ref_orbit: &ReferenceOrbit,
    f: impl FnOnce(Option<&BlaTableUnified>) -> R,
) -> R {
    let entry = get_or_build_bla_entry(params, ref_orbit, bla_c_norm(params), None);
    f(entry.as_ref().and_then(|e| e.tables.first()))
}

impl BlaUnifiedCacheEntry {
    fn lane_jumps(&self) -> crate::fractal::bytecode::pixel_loop_lanes::Jumps<'_> {
        use crate::fractal::bytecode::pixel_loop_lanes::Jumps;
        self.quad.as_ref().map_or(Jumps::Linear(&self.tables[0]), Jumps::Quad)
    }
}

/// `FRACTALL_BLA_ORDER` : `1` sauts linéaires partout, `2` du second ordre au plus
/// (A/B).
fn bla_order() -> u8 {
    static ORDER: OnceLock<u8> = OnceLock::new();
    *ORDER.get_or_init(|| std::env::var("FRACTALL_BLA_ORDER").ok().and_then(|v| v.parse().ok()).unwrap_or(u8::MAX))
}

pub(crate) fn quad_enabled() -> bool {
    bla_order() != 1
}

/// Sauts au-delà du second ordre ?
pub(crate) fn high_order_enabled() -> bool {
    bla_order() > 2
}

/// `FRACTALL_F64_LANES=0` : boucle mono-pixel (mêmes bits).
fn f64_lanes_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_F64_LANES").as_deref(), Ok("0") | Ok("off")))
}

/// `FRACTALL_TRUNK=0` : chaque pixel suit seul toute son orbite (mêmes comptes).
pub(crate) fn trunk_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_TRUNK").as_deref(), Ok("0") | Ok("off")))
}

/// Tier dd : [`central_bound`] pour un `dc` nul, 0 sinon.
pub(crate) fn dd_central_bound(
    params: &FractalParams,
    ref_orbit: &ReferenceOrbit,
    dc: &crate::fractal::perturbation::dd::ComplexDDExp,
    iteration: u32,
    z_final: Complex64,
) -> f32 {
    if dc.re.mantissa.hi != 0.0 || dc.im.mantissa.hi != 0.0 {
        return 0.0;
    }
    central_bound(params, ref_orbit, iteration, z_final, U_DD)
}

/// Tente le path bytecode unifié si toutes les conditions sont remplies.
/// Renvoie `Some(DeltaResult)` si le path a été appliqué, `None` sinon
/// (le caller fallback sur le path historique).
/// Seuils de basculement entre paths perturbation (utilisés par
/// `try_bytecode_unified_path` ET `bytecode_path_label` pour rester cohérents).
// Seuil de bascule f64 → ComplexExp pour le delta pixel.
//
// F3 (`wisdom`) utilise `double` jusqu'à ~1e300 (cf. fraktaler-3-analysis §12) :
// le delta est SUIVI séparément de z_ref, donc son itération `δ'=2Zδ+δ²+dc` est
// exacte en f64 tant que δ ne sous-déborde pas (~1e-308). L'addition z_ref+δ ne
// perd δ que quand |δ| < 2.2e-16·|z_ref|, i.e. quand δ est déjà négligeable pour
// la décision de bailout → aucune perte visible. Le ComplexExp (mantisse+exp,
// ~10-14× plus lent/op via frexp) n'est VRAIMENT nécessaire que quand δ lui-même
// sous-déborde f64 (zoom > ~1e308).
//
// L'ancien seuil 1e-13 était SUR-conservateur (hérité d'avant le fix rebase-at-end
// G2 + la tolérance period-detection resserrée) : il forçait ComplexExp dès 1e13,
// ~10-20× plus lent sur toute la tranche 1e13–1e300. Validé f64 ≡ GMP (max_diff 0,
// ou divergence IDENTIQUE au path exp sur les pixels de bord chaotique) sur
// seahorse 1e8 … e18, floral_fantasy 1e85 (l'ancien épouvantail « image uniforme »
// — désormais PASS max_diff=0), glitch_test_2 1e112, e113, dragon 1e191 (1 px/16384
// de bord diffère). **Gains 256²** : glitch_test_2 pixels 0.20→0.014 s
// (total 0.345→0.155), dragon pixels 3.66→0.18 s (total 7.0→3.48, passe DEVANT F3).
//
// Plancher 1e-280. f64 validé ≡ exp (pixel-identique) jusqu'à mitosis 1e270 ;
// **casse à safari 1e307** (3 % px : `δ ~ pixel_size` devient SUBNORMAL sous
// 2.2e-308 → mantisse f64 dégradée). Le path exp reste donc pour pixel_size
// < 1e-280 (δ sous-normal/underflow, zoom ≳ 1e280). Validation initiale à 1e-200
// (dragon 1e191) étendue à 1e-280 après avoir trouvé integral_of_ex2 1e202,
// virus 1e224, x 1e235, mitosis 1e270 bloqués sur le path exp lent (ratios
// 1.6-1.8× vs F3). Override : `FRACTALL_EXP_THRESHOLD`.
pub const PIXEL_SIZE_EXP_THRESHOLD: f64 = 1e-280;

/// Gate de la troncature atom-domain de la référence (cf. `orbit.rs`,
/// `atom_period_enabled`). La troncature fire dès que la perturbation est le
/// path réel (pixel_size < ~1e-13, zoom ≳ 1e13) : la réf est coupée à la
/// période atom (quasi-périodique à l'échelle de la vue) et le pixel loop
/// cycle par rebase-at-end F3 (`ReferenceOrbit::atom_truncated`). En deçà
/// (perturbation FORCÉE à shallow zoom), la vue couvre plusieurs atomes →
/// réf pleine. Étendu de 1e-280 (deep only, validé corpus 2026-07-11) au
/// mid-range le 2026-07-12 (G2 : glitch_test_2 réf intérieure 250 k iters →
/// période ~1143, orbite 0.226 → ~0.001 s).
pub const ATOM_PERIOD_PIXEL_SIZE_THRESHOLD: f64 = 1e-13;

/// Seuil effectif (overridable via `FRACTALL_EXP_THRESHOLD` pour expérimentation
/// A/B du path f64 vs exp). Défaut = `PIXEL_SIZE_EXP_THRESHOLD`.
#[inline]
pub fn pixel_size_exp_threshold() -> f64 {
    static T: OnceLock<f64> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("FRACTALL_EXP_THRESHOLD")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| *v > 0.0)
            .unwrap_or(PIXEL_SIZE_EXP_THRESHOLD)
    })
}

/// Renvoie le label du path bytecode qui sera emprunté par `try_bytecode_unified_path`.
/// Utilisé par la couche d'affichage perf pour étiqueter `[FRACTALL] path=...`
/// avec la valeur réellement prise. `None` si bytecode désactivé ou pas applicable.
pub fn bytecode_path_label(params: &FractalParams) -> Option<&'static str> {
    // Source unique de la sélection de tier : `wisdom::number_tier` (f64 / exp /
    // dd). Voir `fractal/wisdom.rs` pour la logique (dd demandé > exp > f64) et
    // la justification F3 (viabilité exposant/mantisse). Le label sert la ligne
    // `[FRACTALL] path=…`. `None` si le path bytecode ne s'applique pas.
    crate::fractal::wisdom::number_tier(params).map(|t| t.path_label())
}

/// Le routage COMPRESSÉ (PTWithCompression phase 2, `FRACTALL_COMPRESS_REF=1`)
/// est-il actif pour ce rendu ? Prédicat PARTAGÉ entre le dispatch par-pixel
/// (`try_bytecode_unified_path` → `iterate_pixel_unified_mandelbrot_compressed`)
/// et la libération des tableaux pleins (`mod.rs::strip_orbit_arrays_for_
/// compress`) — les deux DOIVENT rester cohérents : si le strip fire, chaque
/// pixel doit passer par le décompresseur (les tableaux sont vides).
///
/// Conditions statiques (gate env, Mandelbrot, tier wisdom F64 — qui couvre
/// `use_bytecode_engine`, formule single-phase, `pixel_size > 0` —, pas de
/// distance/interior/orbit_traps) : **`wisdom::variants`** (source unique,
/// G9.1). S'y ajoutent les conditions dépendantes de l'orbite construite :
/// - réf compressée construite (Mandelbrot seed=0, orbite GMP) ;
/// - `cycle_period == 0` (pas de wrap_periodic Brent — accès aléatoire) ;
/// - `phase_offset == 0` (pas de phase hybride — indexation décalée).
pub(crate) fn compressed_ref_route_active(params: &FractalParams, orbit: &ReferenceOrbit) -> bool {
    crate::fractal::wisdom::compression_active(params)
        && orbit.compressed_f64.as_ref().is_some_and(|c| c.len >= 2)
        && orbit.cycle_period == 0
        && orbit.phase_offset == 0
}

/// Le routage **Harmonic LA** (prototype G8.2, `FRACTALL_HARMONIC_LA` :
/// 1/lla → LLA, mla → MLA) est-il actif pour ce rendu ? Prédicat PARTAGÉ
/// entre le build de table (`build_bla_entry`), le dispatch par-pixel
/// (`try_bytecode_unified_path` → `iterate_pixel_harmonic_mla`, évaluateur
/// commun aux deux variantes) et le label perf (`mod.rs`,
/// `path=bytecode_f64_harmonic_{lla,mla}`).
///
/// Harmonic est-il CANDIDAT pour ce render ? Conditions statiques
/// (`wisdom::harmonic_candidate` : mode ≠ Off, compression inactive, Mandelbrot
/// seed=0, tier F64, flags purs) + conditions orbite :
/// - `cycle_period == 0` (pas de wrap_periodic Brent) et `phase_offset == 0` ;
/// - orbite ≥ 9 entrées (`referenceLength ≥ 8`, mirror Imagina `Prepare`) —
///   garantit que le build de table réussit quand le routage est actif.
///
/// **PER-RENDER uniquement** (build de l'entrée cache) — depuis le mode Auto
/// (G9.3) ce prédicat ne court-circuite plus sur un gate env : ne PAS l'appeler
/// par pixel (le dispatch pixel route sur `entry.harmonic`). La décision FINALE
/// en Auto ajoute le probe `period0` (cf. `build_bla_entry`).
fn harmonic_route_active(params: &FractalParams, orbit: &ReferenceOrbit) -> bool {
    crate::fractal::wisdom::harmonic_candidate(params).is_some()
        && orbit.cycle_period == 0
        && orbit.phase_offset == 0
        && orbit.z_ref_f64.len() >= 9
}

/// Le render courant a-t-il ROUTÉ harmonic ? (= une table Harmonic vit dans
/// l'entrée cache BLA de CETTE orbite, et les flags de coloring du render
/// restent compatibles). Consommé par le label `[FRACTALL] path=…` — reflète la
/// décision RÉELLE prise au build (candidat + probe Auto), contrairement à
/// `harmonic_route_active` qui n'est que le candidat.
pub(crate) fn harmonic_entry_active(params: &FractalParams, orbit: &ReferenceOrbit) -> bool {
    if params.channels.enable_orbit_traps
        || params.channels.enable_distance_estimation
        || params.channels.enable_interior_detection
    {
        return false;
    }
    let identity = orbit_identity(orbit);
    let c_norm = bla_c_norm(params);
    GLOBAL_BLA
        .lock()
        .ok()
        .and_then(|g| g.find(&identity, c_norm, params).map(|e| e.harmonic.is_some()))
        .unwrap_or(false)
}

/// Détermination de l'évasion aux tiers f64 et exp : le compte n'est sûr que si `|z_n|`
/// ET `|z_{n−1}|` restent du même côté de `R` à leur borne d'erreur près. Le
/// pas précédent se relit par `κ·|z_{n−1}|^d = |z_n − c|` (`shape` : la phase
/// du dernier pas ; un pliage ou une conjugaison conserve le module) et son
/// erreur vaut `E / dκ|z_{n−1}|^(d−1)` : resté juste SOUS le cercle, il fait
/// sortir un pas trop tard.
///
/// L'emballement seul (1e30) ne voit pas un pixel qui s'évade quand sa borne
/// décolle : une à cinq itérations d'écart sur ~3 % des vues de bord Burning
/// Ship profondes, sans avertissement (chasse du 2026-12-26). Coût : +5 à
/// +10 %. `FRACTALL_F64_MARGIN=0` ne garde que la bande [`CIRCLE_BAND`].
#[inline]
pub(crate) fn exit_undetermined(
    bound: f32,
    z_final: Complex64,
    c: Complex64,
    bailout: f64,
    shape: PhaseShape,
) -> f32 {
    let e = bound as f64;
    if !e.is_finite() {
        return bound;
    }
    let e = if f64_escape_margin_enabled() { MARGIN_SAFETY * e } else { e.min(CIRCLE_BAND) };
    let power = (z_final - c).norm() / shape.scale;
    let before = if shape.degree == 2 { power.sqrt() } else { power.powf(1.0 / shape.degree as f64) };
    let slope = shape.degree as f64 * shape.scale * power / before;
    let at = |r: f64, e: f64| (r - bailout).abs() <= e + 1e-14 * bailout;
    if at(z_final.norm(), e) || at(before, e / slope.max(1.0)) {
        f32::INFINITY
    } else {
        bound
    }
}

/// La borne est du premier ordre : juste à un petit facteur près.
const MARGIN_SAFETY: f64 = 4.0;

pub(crate) const CIRCLE_BAND: f64 = 1e-9;

/// `|z_n|` ou `|z_{n−1}|` à moins de `e` (plus l'arrondi f64) de `R` ?
#[inline]
pub(crate) fn on_escape_circle(e: f64, z_final: Complex64, c: Complex64, bailout: f64) -> bool {
    let at = |r: f64| (r - bailout).abs() <= e + 1e-14 * bailout;
    at(z_final.norm()) || at((z_final - c).norm().sqrt())
}

pub(crate) const EXP_BLA_EPSILON: f64 = 1.0 / (1u64 << 53) as f64;

/// Epsilon de la table BLA f64 (miroir de `F64_BLA_EPSILON` du build) : erreur
/// de troncature par saut, consommée par le détecteur de fiabilité.
const F64_BLA_EPSILON_PIXEL: f64 = 1.0 / (1u64 << 53) as f64;

fn try_bytecode_unified_path(
    params: &FractalParams,
    ref_orbit: &ReferenceOrbit,
    delta0: &ComplexExp,
    dc: &ComplexExp,
    dc_dd: Option<&crate::fractal::perturbation::dd::ComplexDDExp>,
) -> Option<DeltaResult> {
    // Le path bytecode supporte désormais distance/interior/orbit_traps
    // en perturbation via ddelta tracking (cf. UnifiedOptions).
    // G4 jalon 3 : hybrides multi-phase en perturbation. La boucle multi-phase
    // (`iterate_pixel_unified_multi_phase`) est f64 pas-directs SANS BLA + rebase
    // → couvre le range f64 (pixel ≥ ~1e-13, zoom ≲ 1e13). En deep exp/dd
    // (pixel < 1e-13) elle sous-déborde → non supporté ici (fallback
    // StandardF64/GMP par le caller). Routage : gate dd/exp sur single-phase,
    // route le f64-branch multi-phase vers `iterate_pixel_unified_full`.
    // Dispatch selon pixel_size (cf. l'explication AUTORITATIVE au-dessus de
    // `PIXEL_SIZE_EXP_THRESHOLD`, delta.rs:89) :
    // - pixel_size >= 1e-13 : path f64 (Complex64, rapide ~6 ns/iter).
    // - pixel_size  < 1e-13 : path ComplexExp. NÉCESSAIRE car en f64
    //   `z_ref + delta` collapse à `z_ref` dès `|delta| < 2.2e-16·|z_ref|`
    //   → bailout/rebase identiques pour tous les pixels → image uniforme.
    //   Coût : ~35 ns/iter (FloatExp normalise via frexp à chaque op).
    //   Profilé e50 (zoom 1e50) : ce path domine le temps deep zoom — fix
    //   perf = boucle interne f64-scaled ou float128 (TODO P1.6.d/e).
    // pixel_size HP-aware (cf. bytecode_path_label).
    let pixel_size = crate::fractal::perturbation::effective_pixel_size(params);
    if pixel_size <= 0.0 {
        return None;
    }
    // Split exp/f64 via la source unique wisdom (identique à `number_tier` /
    // `bytecode_path_label`). NB : si le tier dd est demandé mais que l'orbite
    // n'a pas la réf dd (`has_dd` faux plus bas), on retombe ici sur exp/f64
    // selon `pixel_size` — d'où le prédicat `wants_exp` indépendant du dd.
    let use_exp_path = crate::fractal::wisdom::wants_exp(pixel_size);

    // Table BLA du render : construite UNE fois, partagée entre workers via Arc
    // (cf. `get_or_build_bla_entry`). Rayon de validité : cf. `bla_c_norm`
    // (max |δc| sur l'image × σ₁(K), et NON `|cref|`).
    let c_ref = ref_orbit.cref;
    let c_norm = bla_c_norm_for(params, pixel_size);

    // Formule : pour un type simple elle est une fonction PURE de (type,
    // puissance), tous deux dans la clé de l'entrée → celle de l'entrée est la
    // bonne et rien n'est compilé par pixel. Un hybride (phases/opcodes, hors
    // clé) garde sa compilation fraîche, comme avant.
    let hybrid_formula = if params.is_hybrid_formula() {
        Some(crate::fractal::bytecode::formula_for_params(params)?)
    } else {
        None
    };
    let entry = get_or_build_bla_entry(params, ref_orbit, c_norm, hybrid_formula.as_ref())?;
    let formula: &Formula = hybrid_formula.as_ref().unwrap_or(&entry.formula);
    let multi_phase = formula.phases.len() > 1;
    let bla = &entry.tables[0];

    // Pour Julia : delta_init = pixel - cref (caller fournit delta0
    // non-zéro), c_for_add = seed (constant), dc_for_add = 0.
    // Pour Mandelbrot : delta_init = 0, c_for_add = cref, dc_for_add = dc.
    let is_julia = Formula::is_julia_for(params.fractal_type);

    // Dispatch pixel (dd / exp / f64) → `UnifiedPixelResult`. IIFE pour garder la
    // sémantique `return Some(...)` par branche ; `?` propage None (fallback).
    // Détecteur de fiabilité (G9.6) : renseigné par le fast-path f64
    // Mandelbrot tracké ci-dessous ; `0` (réputé fiable) sur les autres paths.
    let mut error_bound = 0.0f32; // borne finale, 0 = non suivi
    let result = (|| -> Option<crate::fractal::bytecode::pixel_loop::UnifiedPixelResult> {
        // ── Tier double-double (~106 b, opt-in `use_dd_tier`) ───────────────
        // Mandelbrot escape-time, orbite dd disponible. Route vers `pixel_loop_dd`
        // (pas directs dd + rebase, sans BLA) qui repousse le plancher de précision
        // f64 des points ultra-sensibles (spirales e30/e50, Misiurewicz — cf. G2).
        // Équivalent du float128 de F3. Indépendant de use_exp_path : le dd loop
        // fonctionne à tout zoom (la référence dd et le dc dd sont construits sans
        // gating de zoom), donc couvre aussi le range f64 (< 1e13, ex. seahorse).
        if !multi_phase && crate::fractal::wisdom::dd_requested(params) && ref_orbit.has_dd() {
            use crate::fractal::perturbation::dd::ComplexDDExp;
            // `dc` en dd : préfère le dc dd fourni par la boucle de rendu
            // (spans HP → 106 b) ; sinon convertit le ComplexExp (53 b).
            let dc_dd = dc_dd
                .copied()
                .unwrap_or_else(|| ComplexDDExp::from_complex_exp(*dc));
            let delta0_dd = ComplexDDExp::from_complex_exp(*delta0);
            // Détecteur de fiabilité au niveau dd : borne emballée ⇒ le pixel
            // repart en GMP par pixel (post de `render_perturbation_with_cache`).
            let (res_dd, bound_dd) =
                crate::fractal::bytecode::pixel_loop_dd::iterate_pixel_unified_ddexp_mandelbrot_tracked(
                    ref_orbit,
                    entry.dd_table.as_ref(),
                    dc_dd,
                    delta0_dd,
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
                    crate::fractal::bytecode::reliability::reliability_tracks_dd(),
                );
            error_bound = bound_dd;
            return Some(crate::fractal::bytecode::pixel_loop::UnifiedPixelResult {
                iteration: res_dd.iteration,
                z_final: res_dd.z_final,
                rebase_count: res_dd.rebase_count,
                bla_steps: res_dd.bla_steps,
                orbit: None,
                distance: None,
                is_interior: false,
                ref_exhausted: res_dd.ref_exhausted,
            });
        }

        // ── Tier exp hors Mandelbrot `z² + c` : Julia, familles, hybrides ──
        if use_exp_path
            && (is_julia || !crate::fractal::bytecode::pixel_loop_scaled::is_plain_mandelbrot(formula))
        {
            use crate::fractal::bytecode::pixel_loop_exp_family as family;
            if ref_orbit.hybrid_phase_refs.len() + 1 != formula.phases.len() {
                return None;
            }
            let (c, dc_add) = if is_julia {
                (params.seed, ComplexExp::zero())
            } else {
                (c_ref, *dc)
            };
            let px = family::ExpPixel { c_ref: c, dc: dc_add, delta0: *delta0 };
            let tables = entry.bla_exp.as_deref().unwrap_or(&[]);
            let limits = crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params);
            let tracks = crate::fractal::bytecode::reliability::reliability_tracks_exp()
                && if params.is_hybrid_formula() {
                    hybrid_tracking_enabled()
                } else {
                    family_tracking_enabled(params.fractal_type)
                };
            let tracked = if tracks {
                family::iterate_tracked(ref_orbit, tables, formula, px, limits, EXP_BLA_EPSILON)
            } else {
                None
            };
            let res = if let Some((res, tracker)) = tracked {
                let last = &formula.phases[res.iteration.saturating_sub(1) as usize % formula.phases.len()];
                let shape = crate::fractal::bytecode::interp_batch::phase_shape(last).unwrap_or(PhaseShape::SQUARE);
                let c_px = c + dc_add.to_complex64_approx();
                error_bound =
                    exit_undetermined(tracker.error_bound(), res.z_final, c_px, params.bailout, shape);
                res
            } else {
                family::iterate(ref_orbit, tables, formula, px, limits)
            };
            return Some(crate::fractal::bytecode::pixel_loop::UnifiedPixelResult {
                iteration: res.iteration,
                z_final: res.z_final,
                rebase_count: res.rebase_count,
                bla_steps: res.bla_steps,
                orbit: None,
                distance: None,
                is_interior: false,
                ref_exhausted: false,
            });
        }

        if use_exp_path {
            // Path ComplexExp pour deep zoom > 1e13.
            let (c_for_add, dc_for_add_exp) = (c_ref, *dc);
            // Table BLA FloatExp : `Some` uniquement en path atom-tronqué HP
            // (FRACTALL_ATOM_PERIOD=1). `None` sinon → path HP correctness-ref
            // lent (sans skip) / path exp f64 par défaut inchangé.
            let bla_exp = entry.bla_exp.as_ref().map(|v| &v[0]);
            // Détecteur de fiabilité, tier exp (G9.6) : mêmes conditions que le
            // path HP Mandelbrot de `iterate_pixel_unified_exp` (atom-tronqué,
            // défaut) ; boucle identique, borne d'erreur en FloatExp.
            if crate::fractal::bytecode::reliability::reliability_tracks_exp()
                && !is_julia
                && crate::fractal::perturbation::delta::atom_hp_enabled()
                && entry.formula.phases.len() == 1
                && entry.formula.phases[0].ops.len() == 2
                && matches!(
                    entry.formula.phases[0].ops[0],
                    crate::fractal::bytecode::Op::Sqr
                )
                && matches!(
                    entry.formula.phases[0].ops[1],
                    crate::fractal::bytecode::Op::Add
                )
            {
                let limits = crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params);
                // Boucle scaled tracée (défaut) : même résultat ET même borne.
                let (res_exp, tracker) = if crate::fractal::bytecode::pixel_loop_scaled::scaled_enabled() {
                    crate::fractal::bytecode::pixel_loop_scaled::iterate_pixel_scaled_exp_mandelbrot_tracked(
                        ref_orbit,
                        bla_exp,
                        dc_for_add_exp,
                        *delta0,
                        limits,
                        EXP_BLA_EPSILON,
                    )
                } else {
                    crate::fractal::bytecode::pixel_loop_exp::iterate_pixel_unified_exp_mandelbrot_hp_tracked(
                        ref_orbit,
                        bla_exp,
                        dc_for_add_exp,
                        *delta0,
                        limits,
                        EXP_BLA_EPSILON,
                    )
                };
                let c = c_ref + dc.to_complex64_approx();
                error_bound =
                    exit_undetermined(tracker.error_bound(), res_exp.z_final, c, params.bailout, PhaseShape::SQUARE);
                return Some(crate::fractal::bytecode::pixel_loop::UnifiedPixelResult {
                    iteration: res_exp.iteration,
                    z_final: res_exp.z_final,
                    rebase_count: res_exp.rebase_count,
                    bla_steps: res_exp.bla_steps,
                    orbit: None,
                    distance: None,
                    is_interior: false,
                    ref_exhausted: res_exp.ref_exhausted,
                });
            }
            // Même path HP Mandelbrot, δ en double mis à l'échelle
            // (`pixel_loop_scaled`, résultat identique à l'octet sur le corpus ;
            // défaut, `FRACTALL_EXP_SCALED=0` = boucle FloatExp).
            let scaled = crate::fractal::bytecode::pixel_loop_scaled::scaled_enabled()
                && !is_julia
                && atom_hp_enabled()
                && crate::fractal::bytecode::pixel_loop_scaled::is_plain_mandelbrot(&entry.formula);
            let res_exp = if scaled {
                crate::fractal::bytecode::pixel_loop_scaled::iterate_pixel_scaled_exp_mandelbrot(
                    ref_orbit,
                    bla_exp,
                    dc_for_add_exp,
                    *delta0,
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
                )
            } else {
                iterate_pixel_unified_exp(
                    ref_orbit,
                    bla,
                    bla_exp,
                    &entry.formula,
                    c_for_add,
                    dc_for_add_exp,
                    *delta0,
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
                )
            };
            // Conversion vers UnifiedPixelResult (même shape, juste typage).
            return Some(crate::fractal::bytecode::pixel_loop::UnifiedPixelResult {
                iteration: res_exp.iteration,
                z_final: res_exp.z_final,
                rebase_count: res_exp.rebase_count,
                bla_steps: res_exp.bla_steps,
                orbit: None,
                distance: None,
                is_interior: false,
                ref_exhausted: res_exp.ref_exhausted,
            });
        }

        // Path f64 standard (rapide).
        let delta_init = delta0.to_complex64_approx();
        let dc_approx = dc.to_complex64_approx();

        // ── Path HYBRIDE multi-phase (G4 jalons 3-4) ────────────────────────
        // Boucle multi-phase (cycle `phases[n % len]`, pas directs + rebase F3,
        // SANS BLA — la BLA est bâtie pour UNE phase). Deep zoom > 1e13
        // (`use_exp_path`) → ComplexExp (jalon 4) ; sinon f64 (jalon 3). Mêmes
        // `c_ref`/`dc` que le path f64 (pas seed/zero) — c'est ce qui a été
        // vérifié pixel-exact `[M,M]==[M]` en f64 ; l'exp mirror la même boucle.
        // Une formule à opcodes d'UNE phase passe aussi par cette boucle : son
        // rebase de fin de référence évite le repli `iterate_pixel_gmp`, qui
        // itère z² + c quelle que soit la formule.
        let mono_opcodes = hybrid_formula.is_some()
            && !use_exp_path
            && !is_julia
            && !params.channels.enable_orbit_traps
            && !params.channels.enable_distance_estimation
            && !params.channels.enable_interior_detection;
        if multi_phase || mono_opcodes {
            // G4 jalon 5 : les boucles multi-phase exigent les références PAR
            // PHASE (`hybrid_phase_refs`, construites par compute_reference_orbit
            // pour tout hybride). Garde défensive — inatteignable en pratique
            // (même build), mais un manque = désync phase/référence garantie.
            if ref_orbit.hybrid_phase_refs.len() + 1 != formula.phases.len() {
                return None;
            }
            // Jalon 5b : appel DIRECT des boucles multi-phase avec les tables
            // BLA PAR PHASE de l'entrée (`entry.tables[p]` = cyclée sur
            // refs[p], cf. build_bla_entry). Le dispatch générique
            // (`iterate_pixel_unified_full`/`_exp`) passe `&[]` (sans BLA)
            // pour les callers sans tables par phase.
            // Détecteur de fiabilité (2026-12-25) : même boucle avec traqueur.
            if crate::fractal::bytecode::reliability::reliability_mode().tracks()
                && hybrid_tracking_enabled()
            {
                if let Some((res, tracker)) =
                    crate::fractal::bytecode::pixel_loop::iterate_pixel_unified_multi_phase_tracked(
                        ref_orbit,
                        &entry.tables,
                        formula,
                        c_ref,
                        dc_approx,
                        delta_init,
                        crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
                        F64_BLA_EPSILON_PIXEL,
                    )
                {
                    // Phase du DERNIER pas : c'est elle qui relie `z_n` à `z_{n−1}`.
                    let last = &formula.phases[res.iteration.saturating_sub(1) as usize % formula.phases.len()];
                    let shape = crate::fractal::bytecode::interp_batch::phase_shape(last).unwrap_or(PhaseShape::SQUARE);
                    error_bound =
                        exit_undetermined(tracker.error_bound(), res.z_final, c_ref + dc_approx, params.bailout, shape);
                    return Some(res);
                }
            }
            let res = crate::fractal::bytecode::pixel_loop::iterate_pixel_unified_multi_phase(
                ref_orbit,
                &entry.tables,
                formula,
                c_ref,
                dc_approx,
                delta_init,
                crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
            );
            return Some(res);
        }

        // ── Path f64 COMPRESSÉ (FRACTALL_COMPRESS_REF=1, G8.2 phase 2) ─────
        // Réf lue via le décompresseur à waypoints (Imagina PTWithCompression)
        // au lieu de `z_ref_f64` — qui peut avoir été LIBÉRÉ (cf. mod.rs
        // `strip_orbit_arrays_for_compress`). Prédicat partagé avec le strip :
        // Mandelbrot f64 pur, sans features dual-numbers ni wrap périodique.
        // delta0 est structurellement 0 pour Mandelbrot (mêmes conditions que
        // le fast-path `iterate_pixel_unified_mandelbrot`).
        if compressed_ref_route_active(params, ref_orbit) {
            debug_assert!(delta_init.norm_sqr() == 0.0, "Mandelbrot ⇒ delta0 = 0");
            return Some(
                crate::fractal::bytecode::pixel_loop::iterate_pixel_unified_mandelbrot_compressed(
                    ref_orbit,
                    bla,
                    dc_approx,
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
                ),
            );
        }

        // ── Path f64 HARMONIC LA (routé par le wisdom, G9.3) ────────────────
        // Segments LA à longueur variable + descente d'étages (Imagina) au
        // lieu de la BLA mip 2^k. La PRÉSENCE de la table dans l'entrée cache
        // = la décision de routage prise au build (candidat wisdom + probe
        // period0 en Auto) — per-pixel on ne re-vérifie que les flags de
        // coloring, seuls params variables sans invalider l'entrée (le reste
        // — type/seed/tier/compress/conditions orbite — est soit dans la clé
        // du cache, soit constant process, soit encodé par ce code path f64).
        if let Some(harmonic) = entry.harmonic.as_ref() {
            if !params.channels.enable_orbit_traps
                && !params.channels.enable_distance_estimation
                && !params.channels.enable_interior_detection
            {
                debug_assert!(delta_init.norm_sqr() == 0.0, "Mandelbrot ⇒ delta0 = 0");
                // Détecteur de fiabilité (G9.6) : même boucle monomorphisée
                // avec traqueur ; un pixel à borne emballée rejoint
                // l'escalade dd comme ceux du fast-path BLA.
                if crate::fractal::bytecode::reliability::reliability_mode().tracks() {
                    let (res, tracker) =
                        crate::fractal::bytecode::harmonic_mla::iterate_pixel_harmonic_mla_tracked(
                            ref_orbit,
                            harmonic,
                            dc_approx,
                            params.iteration_max,
                            params.bailout,
                            params.perturbation.max_perturb_iterations,
                        );
                    let c = c_ref + dc_approx;
                    error_bound = exit_undetermined(tracker.error_bound(), res.z_final, c, params.bailout, PhaseShape::SQUARE);
                    return Some(res);
                }
                return Some(
                    crate::fractal::bytecode::harmonic_mla::iterate_pixel_harmonic_mla(
                        ref_orbit,
                        harmonic,
                        dc_approx,
                        params.iteration_max,
                        params.bailout,
                        params.perturbation.max_perturb_iterations,
                    ),
                );
            }
        }

        let (c_for_add, dc_for_add) = if is_julia {
            (
                Complex64::new(params.seed.re, params.seed.im),
                Complex64::new(0.0, 0.0),
            )
        } else {
            (c_ref, dc_approx)
        };

        // ── Fast-path f64 Mandelbrot + DÉTECTEUR DE FIABILITÉ (G9.6) ────────
        // Mêmes conditions que le dispatch interne de
        // `iterate_pixel_unified_single_phase` vers le fast-path Mandelbrot
        // (phase [Sqr, Add], sans features dual-numbers, Mandelbrot-like) :
        // la variante trackée monomorphise la MÊME boucle (résultat
        // bit-identique) et renvoie la borne d'erreur (test d'emballement). Hors de ces conditions, aucun suivi (`unreliable=false`).
        let reliability = crate::fractal::bytecode::reliability::reliability_mode();
        if reliability.tracks()
            && !is_julia
            && !params.channels.enable_orbit_traps
            && !params.channels.enable_distance_estimation
            && !params.channels.enable_interior_detection
            && delta_init.norm_sqr() == 0.0
            && entry.formula.phases.len() == 1
            && entry.formula.phases[0].ops.len() == 2
            && matches!(
                entry.formula.phases[0].ops[0],
                crate::fractal::bytecode::Op::Sqr
            )
            && matches!(
                entry.formula.phases[0].ops[1],
                crate::fractal::bytecode::Op::Add
            )
        {
            let (res, tracker) =
                crate::fractal::bytecode::pixel_loop::iterate_pixel_unified_mandelbrot_tracked(
                    ref_orbit,
                    bla,
                    dc_approx,
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
                    F64_BLA_EPSILON_PIXEL,
                );
            let c = c_ref + dc_approx;
            error_bound = exit_undetermined(tracker.error_bound(), res.z_final, c, params.bailout, PhaseShape::SQUARE);
            return Some(res);
        }

        // ── Même détecteur pour Julia / Burning Ship / Tricorn (2026-11-06) ──
        // Boucles rapides à noyau statique, monomorphisées avec le traqueur
        // (résultat bit-identique à la boucle non suivie). Les pixels flaggés
        // sont recalculés en GMP pur par l'appelant (pas de tier dd pour ces
        // familles). Actif par défaut, `FRACTALL_RELIABILITY_FAMILY=0` le coupe
        // (cf. `family_tracking_enabled`).
        if reliability.tracks()
            && family_tracking_enabled(params.fractal_type)
            && !params.channels.enable_orbit_traps
            && !params.channels.enable_distance_estimation
            && !params.channels.enable_interior_detection
            && !params.is_hybrid_formula()
            && entry.formula.phases.len() == 1
        {
            if let Some((res, tracker)) =
                crate::fractal::bytecode::pixel_loop::iterate_pixel_unified_family_tracked(
                    ref_orbit,
                    bla,
                    &entry.formula.phases[0],
                    is_julia,
                    dc_for_add,
                    delta_init,
                    crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
                    F64_BLA_EPSILON_PIXEL,
                )
            {
                let c = if is_julia { params.seed } else { c_ref + dc_approx };
                error_bound = exit_undetermined(tracker.error_bound(), res.z_final, c, params.bailout, PhaseShape::SQUARE);
                return Some(res);
            }
        }

        let options = crate::fractal::bytecode::pixel_loop::UnifiedOptions {
            orbit_trap: if params.channels.enable_orbit_traps {
                Some(params.channels.orbit_trap_type)
            } else {
                None
            },
            enable_distance: params.channels.enable_distance_estimation,
            enable_interior: params.channels.enable_interior_detection,
            interior_threshold: params.channels.interior_threshold,
            is_julia,
        };
        let pixel_result = crate::fractal::bytecode::pixel_loop::iterate_pixel_unified_full(
            ref_orbit,
            bla,
            &entry.formula,
            c_for_add,
            dc_for_add,
            delta_init,
            crate::fractal::bytecode::pixel_loop::PixelLoopLimits::from(params),
            options,
        );

        Some(pixel_result)
    })()?;

    // Note : quand l'orbite référence s'épuise avant `iteration_max` (centre
    // escape-time non-périodique), le bytecode pixel_loop flag désormais
    // `ref_exhausted=true` et break (au lieu de rebaser blind sur
    // `z_ref[end]` → uniformiserait tous les pixels post-escape, cf.
    // e113.toml). On propage en `glitched=true` ; le pipeline (mod.rs)
    // ré-itère ces pixels via `iterate_pixel_gmp` (GMP per-pixel) pour
    // obtenir le vrai escape iter par pixel. Pour la parité F3 stricte
    // (escape uniforme sur ces centres), l'utilisateur peut désactiver
    // le bytecode (`--no-bytecode`) ou utiliser `AlgorithmMode::ReferenceGmp`.

    // Convertir UnifiedPixelResult → DeltaResult attendu par le pipeline.
    let smooth_iteration = if result.iteration < params.iteration_max {
        // Smooth coloring standard : n + 1 - log2(log|z|)
        let z_norm_sqr = result.z_final.norm_sqr().max(1.0);
        let log_z = z_norm_sqr.ln() * 0.5;
        let nu = (log_z.ln() / std::f64::consts::LN_2).max(0.0);
        (result.iteration as f64 + 1.0 - nu).max(0.0)
    } else {
        result.iteration as f64
    };

    Some(DeltaResult {
        iteration: result.iteration,
        z_final: result.z_final,
        glitched: result.ref_exhausted,
        suspect: false,
        error_bound,
        distance: result.distance.unwrap_or(f64::INFINITY),
        is_interior: result.is_interior,
        phase_changed: false,
        smooth_iteration,
    })
}

/// Opt-in `FRACTALL_F64_MARGIN` (test de détermination à l'évasion au tier
/// f64), lu UNE fois. ⚠️ Ce site est sur le chemin par pixel : lue à chaque
/// pixel, la variable d'environnement coûtait ~250 ns/pixel (verrou global de
/// l'environnement, contention entre workers) — test5 256² : phase pixels
/// 1 ms → 17 ms, flake 5 → 28 ms.
#[inline]
/// Suivi de fiabilité des familles hors Mandelbrot (`FRACTALL_RELIABILITY_FAMILY`) :
/// - défaut : **Julia seulement** — l'étude du 2026-11-06 (sonde
///   `examples/probe_truth`, GMP 256 b == 512 b) y a mesuré 0,7 % de pixels
///   faux non signalés (jusqu'à 812 itérations d'écart), tous rattrapés ;
/// - **Burning Ship corrigé par défaut depuis le 2026-12-25** (`all` = défaut) :
///   bords 1e13 à 1e20 faux à 55-60 %, ramenés à quelques pixels par les étages
///   directs. Historique : pour ces deux familles la sonde
///   n'a trouvé AUCUN pixel faux adjudicable : scènes profondes de bord soit
///   à vérité GMP non convergée (12-70 % des pixels changent entre 256 et
///   512 b — chaos, le traqueur y flagge ~100 % et la correction est hors
///   budget), soit rendues en GMP plein cadre par le repli « référence
///   épuisée » (pas de boucle f64 à surveiller). Surcoût mesuré BS +1,5 %.
/// - `0` : aucun suivi (A/B).
///
/// **Tricorn : suivi par défaut depuis le 2026-11-19.** L'étude ci-dessus
/// ne regardait que des scènes PROFONDES ; l'axe `types` du harness juge une
/// vue de bord ×4096 (rendue par le path standard) : 2,5 % de pixels faux à
/// juge convergé (256 b ≡ 512 b), tous signalés par ce traqueur une fois la
/// vue recalculée en perturbation (85 signalés, 0 pixel faux restant).
/// Tricorn est anti-holomorphe mais sans pliage : pas de frontière hirsute,
/// contrairement à Burning Ship (98 % de pixels signalés sur son bord).
pub(crate) fn family_tracking_enabled(fractal_type: crate::fractal::FractalType) -> bool {
    use crate::fractal::FractalType;
    // (Julia, Tricorn, Burning Ship)
    static ON: OnceLock<(bool, bool, bool)> = OnceLock::new();
    let (julia, tricorn, others) = *ON.get_or_init(|| {
        family_scope(std::env::var("FRACTALL_RELIABILITY_FAMILY").ok().as_deref())
    });
    match fractal_type {
        FractalType::Julia => julia,
        FractalType::Tricorn => tricorn,
        _ => others,
    }
}

/// Hybrides et opcodes en perturbation (`FRACTALL_RELIABILITY_FAMILY`, même
/// interrupteur que les familles) : suivis par défaut, sauf `0`.
pub(crate) fn hybrid_tracking_enabled() -> bool {
    use crate::fractal::FractalType;
    family_tracking_enabled(FractalType::Tricorn)
}

/// `(Julia, Tricorn, autres)` suivis pour ce réglage de l'interrupteur.
fn family_scope(raw: Option<&str>) -> (bool, bool, bool) {
    match raw {
        Some("0") => (false, false, false),
        _ => (true, true, true),
    }
}

fn f64_escape_margin_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("FRACTALL_F64_MARGIN").map_or(true, |v| v.trim() != "0"))
}

fn rebase_stride() -> u32 {
    static STRIDE: OnceLock<u32> = OnceLock::new();
    *STRIDE.get_or_init(|| {
        let raw = std::env::var("FRACTALL_PERTURB_REBASE_STRIDE")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(1);
        raw.clamp(1, 64)
    })
}

/// Result of a fast f64 batch perturbation loop.
enum BatchResult {
    /// Batch completed, continue with BLA/next batch
    Continue,
    /// Pixel escaped
    Escaped { iteration: u32, z_final: Complex64 },
    /// Pixel glitched or NaN
    Glitched { iteration: u32, z_final: Complex64 },
    /// Rebasing needed: delta has grown larger than z_curr.
    /// The outer loop should set delta = z_curr and n = 0.
    NeedRebase { z_curr: Complex64 },
}

/// Fast scaled perturbation for Mandelbrot z²+c (and Julia).
///
/// Inspired by rust-fractal-core's scaled delta approach: uses ldexp/frexp scaling
/// to keep the delta mantissa in f64 range while tracking the exponent separately.
/// This avoids the overhead of full ComplexExp operations (mantissa+exponent) in the
/// inner loop while maintaining precision across a much wider range than plain f64.
///
/// The key insight from rust-fractal-core is:
///   scale_factor = 2^(delta.exponent)
///   scaled_delta = delta.mantissa (in f64)
///   z_curr = z_ref + scale_factor * scaled_delta
///
/// After each iteration, the scale_factor is updated via reduce() (re-normalize).
/// At extended iterations (where z_ref underflows f64), we fall back to ComplexExtended.
///
/// # When to use
/// - Mandelbrot or Julia (standard z²+c perturbation)
/// - NOT Burning Ship, Tricorn, or Multibrot (different formulas)
/// - NOT when distance estimation or interior detection is enabled
#[inline(never)]
fn fast_mandelbrot_batch_f64<const IS_JULIA: bool>(
    ref_orbit: &ReferenceOrbit,
    n: &mut u32,
    delta: &mut ComplexExp,
    dc_f64: Complex64,
    bailout_sqr: f64,
    glitch_tolerance_sqr: f64,
    max_iter: u32,
    _effective_len: u32,
    suspect: &mut bool,
    iters_ptb: &mut u32,
) -> BatchResult {
    // Adaptive batch size: 400/power for power=2 → 200
    const BATCH_SIZE: u32 = 200;

    // Scaled delta approach (inspired by rust-fractal-core):
    // Keep delta as mantissa * 2^exponent, but do arithmetic on mantissa only,
    // using scale_factor = 2^exponent to convert between delta and z_ref space.
    let mut d_re = delta.re.mantissa;
    let mut d_im = delta.im.mantissa;
    let delta_exp = delta.re.exponent.max(delta.im.exponent);
    let scale_factor = crate::fractal::perturbation::types::pow2i(delta_exp);

    // Scale dc into delta space: dc_scaled = dc * 2^(-delta_exp)
    let inv_scale = if delta_exp > -500 && delta_exp < 500 {
        crate::fractal::perturbation::types::pow2i(-delta_exp)
    } else {
        1.0
    };
    let dc_re_scaled = dc_f64.re * inv_scale;
    let dc_im_scaled = dc_f64.im * inv_scale;

    // If scale factor is degenerate, fall back to plain f64
    let use_scaling = scale_factor.is_finite()
        && scale_factor > 0.0
        && inv_scale.is_finite()
        && delta_exp.abs() < 500;

    if !use_scaling {
        // Fall back to plain f64 path (no scaling)
        d_re = delta.re.to_f64();
        d_im = delta.im.to_f64();
    }

    let dc_re = if use_scaling { dc_re_scaled } else { dc_f64.re };
    let dc_im = if use_scaling { dc_im_scaled } else { dc_f64.im };
    let sf = if use_scaling { scale_factor } else { 1.0 };

    let orbit_f64 = &ref_orbit.z_ref_f64;
    let phase_offset = ref_orbit.phase_offset as usize;

    let next_extended = {
        let idx = ref_orbit
            .extended_iterations
            .partition_point(|&iter| iter <= *n);
        ref_orbit
            .extended_iterations
            .get(idx)
            .copied()
            .unwrap_or(u32::MAX)
    };
    let batch_end = (*n + BATCH_SIZE).min(max_iter).min(next_extended);

    // Optimization from rust-fractal-core: when delta exponent is very negative (< -500),
    // the delta is so small that escape is impossible. Skip bailout/glitch/rebase checks
    // and just do the perturbation math for the entire batch. This is a significant
    // performance win for interior points at moderate zoom levels.
    if delta_exp < -500 && use_scaling {
        while *n < batch_end {
            let idx = *n as usize + phase_offset;
            if idx >= orbit_f64.len() {
                break;
            }
            let z_ref = orbit_f64[idx];

            let two_zr_re = 2.0 * z_ref.re * inv_scale;
            let two_zr_im = 2.0 * z_ref.im * inv_scale;
            let new_re = two_zr_re * d_re - two_zr_im * d_im + sf * (d_re * d_re - d_im * d_im);
            let new_im = two_zr_re * d_im + two_zr_im * d_re + sf * (2.0 * d_re * d_im);
            if IS_JULIA {
                d_re = new_re;
                d_im = new_im;
            } else {
                d_re = new_re + dc_re;
                d_im = new_im + dc_im;
            }
            *n += 1;
            *iters_ptb += 1;
        }
    } else {
        while *n < batch_end {
            let idx = *n as usize + phase_offset;
            if idx >= orbit_f64.len() {
                break;
            }
            let z_ref = orbit_f64[idx];

            // z_curr = z_ref + scale_factor * delta_mantissa
            let z_curr_re = z_ref.re + sf * d_re;
            let z_curr_im = z_ref.im + sf * d_im;
            let z_curr_norm_sqr = z_curr_re * z_curr_re + z_curr_im * z_curr_im;

            if z_curr_norm_sqr > bailout_sqr {
                *delta = if use_scaling {
                    ComplexExp {
                        re: FloatExp::new(d_re, delta_exp),
                        im: FloatExp::new(d_im, delta_exp),
                    }
                } else {
                    ComplexExp::from_complex64(Complex64::new(d_re, d_im))
                };
                return BatchResult::Escaped {
                    iteration: *n,
                    z_final: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            // Glitch check (scaled): |sf * delta|² > tolerance² * max(|z_ref|², 1e-6)
            let d_norm_sqr = (sf * d_re) * (sf * d_re) + (sf * d_im) * (sf * d_im);
            let z_ref_norm_sqr = (z_ref.re * z_ref.re + z_ref.im * z_ref.im).max(1e-6);
            if !d_norm_sqr.is_finite() || d_norm_sqr > glitch_tolerance_sqr * z_ref_norm_sqr {
                *delta = if use_scaling {
                    ComplexExp {
                        re: FloatExp::new(d_re, delta_exp),
                        im: FloatExp::new(d_im, delta_exp),
                    }
                } else {
                    ComplexExp::from_complex64(Complex64::new(d_re, d_im))
                };
                return BatchResult::Glitched {
                    iteration: *n,
                    z_final: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            // Rebasing check
            if z_curr_norm_sqr > 0.0 && d_norm_sqr > 0.0 && z_curr_norm_sqr < d_norm_sqr {
                *delta = ComplexExp::from_complex64(Complex64::new(z_curr_re, z_curr_im));
                return BatchResult::NeedRebase {
                    z_curr: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            // Perturbation step in scaled space:
            // delta' = 2*z_ref*delta + delta^2 * scale_factor + dc_scaled
            // (note: delta^2 needs to be multiplied by sf because delta is in scaled space)
            let two_zr_re = 2.0 * z_ref.re * inv_scale;
            let two_zr_im = 2.0 * z_ref.im * inv_scale;
            let new_re = two_zr_re * d_re - two_zr_im * d_im + sf * (d_re * d_re - d_im * d_im);
            let new_im = two_zr_re * d_im + two_zr_im * d_re + sf * (2.0 * d_re * d_im);
            if IS_JULIA {
                d_re = new_re;
                d_im = new_im;
            } else {
                d_re = new_re + dc_re;
                d_im = new_im + dc_im;
            }
            *n += 1;
            *iters_ptb += 1;

            if !d_re.is_finite() || !d_im.is_finite() {
                *delta = if use_scaling {
                    ComplexExp {
                        re: FloatExp::new(d_re, delta_exp),
                        im: FloatExp::new(d_im, delta_exp),
                    }
                } else {
                    ComplexExp::from_complex64(Complex64::new(d_re, d_im))
                };
                *suspect = true;
                return BatchResult::Glitched {
                    iteration: *n,
                    z_final: Complex64::new(d_re, d_im),
                };
            }
        }
    } // close else (escape-check-enabled path)

    // Write back delta from mantissa and normalize.
    // Periodic reduce() inspired by rust-fractal-core: re-normalize mantissa after
    // each batch to prevent gradual precision loss during long iteration sequences.
    *delta = if use_scaling {
        let mut d = ComplexExp {
            re: FloatExp::new(d_re, delta_exp),
            im: FloatExp::new(d_im, delta_exp),
        };
        d.reduce();
        d
    } else {
        ComplexExp::from_complex64(Complex64::new(d_re, d_im))
    };

    // Periodic re-normalization after batch (inspired by rust-fractal-core).
    // During long iteration sequences, floating-point mantissas can drift from
    // the canonical [0.5, 1.0) range, causing gradual precision loss.
    // Re-normalizing after each batch keeps mantissas well-conditioned.
    if *iters_ptb % 256 == 0 {
        delta.reduce();
    }

    // Extended iteration handling (inspired by rust-fractal-core):
    // If the batch ended at an extended iteration (where z_ref underflows f64),
    // perform one step using ComplexExtended arithmetic, then continue.
    // This avoids the overhead of re-entering the outer BLA loop just for one iteration.
    if *n == next_extended && *n < max_iter {
        let idx = *n as usize + phase_offset;
        if idx < ref_orbit.z_ref.len() {
            let z_ref_ext = ref_orbit.z_ref[idx];

            // Check bailout using extended arithmetic
            let z_curr = delta.add(z_ref_ext);
            let z_curr_norm_sqr = z_curr.norm_sqr_approx();

            if z_curr_norm_sqr > bailout_sqr {
                let z_curr_f64 = z_curr.to_complex64_approx();
                return BatchResult::Escaped {
                    iteration: *n,
                    z_final: z_curr_f64,
                };
            }

            // Rebasing check
            let delta_norm_sqr = delta.norm_sqr_approx();
            if z_curr_norm_sqr > 0.0 && delta_norm_sqr > 0.0 && z_curr_norm_sqr < delta_norm_sqr {
                *delta = ComplexExp::from_complex64(z_curr.to_complex64_approx());
                return BatchResult::NeedRebase {
                    z_curr: z_curr.to_complex64_approx(),
                };
            }

            // Perturbation step using ComplexExtended (full exponent tracking)
            let z_ref_2 = ComplexExp {
                re: FloatExp::new(z_ref_ext.re.mantissa * 2.0, z_ref_ext.re.exponent),
                im: FloatExp::new(z_ref_ext.im.mantissa * 2.0, z_ref_ext.im.exponent),
            };
            let linear = delta.mul(z_ref_2);
            let nonlinear = delta.mul(*delta);
            *delta = if IS_JULIA {
                linear.add(nonlinear)
            } else {
                linear.add(nonlinear).add(ComplexExp {
                    re: FloatExp::from_f64(dc_f64.re),
                    im: FloatExp::from_f64(dc_f64.im),
                })
            };
            delta.reduce();
            *n += 1;
            *iters_ptb += 1;
        }
    }

    BatchResult::Continue
}

/// Check if rebasing is beneficial using an improved heuristic.
///
/// Inspired by rust-fractal-core's rebasing strategy: instead of only checking
/// |z_curr| < |delta| (which can trigger premature rebasing when delta and z_ref
/// nearly cancel), also verify that the new delta (z_curr) has meaningfully smaller
/// norm. This avoids "ping-pong" rebasing where delta oscillates between two
/// similar-magnitude values.
///
/// The condition from rust-fractal-core is:
///   rebase when |z_curr|² < |delta|² * REBASE_THRESHOLD
/// where REBASE_THRESHOLD < 1.0 provides hysteresis.
///
/// Additionally, avoid rebasing when |z_ref| is very small (near a zero of the
/// reference orbit), as this is a natural behavior and not a glitch condition.
#[inline(always)]
pub fn should_rebase(z_curr_norm_sqr: f64, delta_norm_sqr: f64, z_ref_norm_sqr: f64) -> bool {
    // Hysteresis factor configurable via env. Defaults to 1.0 (F3-strict: z_curr < delta).
    // Valeurs <1.0 introduisent une marge anti-oscillation (style rust-fractal-core).
    static HYS: OnceLock<f64> = OnceLock::new();
    let hys = *HYS.get_or_init(|| {
        std::env::var("FRACTALL_REBASE_HYSTERESIS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(1.0)
            .clamp(0.01, 1.0)
    });

    if z_curr_norm_sqr <= 0.0 || delta_norm_sqr <= 0.0 {
        return false;
    }

    if z_ref_norm_sqr < 1e-20 {
        return false;
    }

    z_curr_norm_sqr < delta_norm_sqr * hys
}

/// Calcule diffabs(c, d) = |c + d| - |c| de manière stable.
///
/// Inspired by rust-fractal-core's `diff_abs()` function.
/// Used for Burning Ship perturbation where we need the variation of |x|.
///
/// This avoids catastrophic cancellation when computing `|a + b| - |a|`
/// for values where `|b| << |a|`.
#[inline]
pub fn diffabs(c: f64, d: f64) -> f64 {
    let cd = c + d;
    let c2d = 2.0 * c + d;
    if c >= 0.0 {
        if cd >= 0.0 {
            d
        } else {
            -c2d
        }
    } else {
        if cd > 0.0 {
            c2d
        } else {
            -d
        }
    }
}

/// Fast scaled perturbation for Burning Ship |(Re(z))|, |Im(z)|)² + c.
///
/// Inspired by rust-fractal-core's `perturb_function` for FRACTAL_TYPE=1 (Burning Ship).
/// Key technique: uses `diffabs()` to compute `|Z_ref + delta| - |Z_ref|` stably,
/// avoiding catastrophic cancellation in the absolute value computation.
///
/// The formula from rust-fractal-core:
///   delta_re' = (2*Z_re + d_re*sf) * d_re - (2*Z_im + d_im*sf) * d_im + dc_re
///   delta_im' = 2 * diffabs(Z_re*Z_im/sf, Z_re*d_im + d_re*(Z_im + d_im*sf))
///             + dc_im
#[inline(never)]
fn fast_burning_ship_batch_f64(
    ref_orbit: &ReferenceOrbit,
    n: &mut u32,
    delta: &mut ComplexExp,
    dc_f64: Complex64,
    bailout_sqr: f64,
    glitch_tolerance_sqr: f64,
    max_iter: u32,
    suspect: &mut bool,
    iters_ptb: &mut u32,
) -> BatchResult {
    // Adaptive batch size: 400/power for power=2 → 200
    const BATCH_SIZE: u32 = 200;

    let mut d_re = delta.re.mantissa;
    let mut d_im = delta.im.mantissa;
    let delta_exp = delta.re.exponent.max(delta.im.exponent);
    let sf = crate::fractal::perturbation::types::pow2i(delta_exp);
    let inv_sf = if delta_exp > -500 && delta_exp < 500 {
        crate::fractal::perturbation::types::pow2i(-delta_exp)
    } else {
        1.0
    };

    let use_scaling = sf.is_finite() && sf > 0.0 && inv_sf.is_finite() && delta_exp.abs() < 500;

    if !use_scaling {
        d_re = delta.re.to_f64();
        d_im = delta.im.to_f64();
    }

    let (dc_re, dc_im, scale, inv_scale) = if use_scaling {
        (dc_f64.re * inv_sf, dc_f64.im * inv_sf, sf, inv_sf)
    } else {
        (dc_f64.re, dc_f64.im, 1.0, 1.0)
    };

    let orbit_f64 = &ref_orbit.z_ref_f64;
    let phase_offset = ref_orbit.phase_offset as usize;

    let next_extended = {
        let idx = ref_orbit
            .extended_iterations
            .partition_point(|&iter| iter <= *n);
        ref_orbit
            .extended_iterations
            .get(idx)
            .copied()
            .unwrap_or(u32::MAX)
    };
    let batch_end = (*n + BATCH_SIZE).min(max_iter).min(next_extended);

    let make_delta = |d_re: f64, d_im: f64| -> ComplexExp {
        if use_scaling {
            ComplexExp {
                re: FloatExp::new(d_re, delta_exp),
                im: FloatExp::new(d_im, delta_exp),
            }
        } else {
            ComplexExp::from_complex64(Complex64::new(d_re, d_im))
        }
    };

    // Optimization from rust-fractal-core: when delta exponent is very negative (< -500),
    // the delta is so small that escape is impossible. Skip bailout/glitch/rebase checks
    // and just do the perturbation math for the entire batch.
    if delta_exp < -500 && use_scaling {
        while *n < batch_end {
            let idx = *n as usize + phase_offset;
            if idx >= orbit_f64.len() {
                break;
            }
            let z_ref = orbit_f64[idx];

            let temp_re = d_re;
            d_re = (2.0 * z_ref.re * inv_scale + temp_re * scale * inv_scale) * temp_re
                - (2.0 * z_ref.im * inv_scale + d_im * scale * inv_scale) * d_im
                + dc_re;
            d_im =
                2.0 * diffabs(
                    z_ref.re * z_ref.im * inv_scale,
                    z_ref.re * d_im + temp_re * (z_ref.im * inv_scale + d_im * scale * inv_scale),
                ) + dc_im;
            *n += 1;
            *iters_ptb += 1;
        }
    } else {
        while *n < batch_end {
            let idx = *n as usize + phase_offset;
            if idx >= orbit_f64.len() {
                break;
            }
            let z_ref = orbit_f64[idx];

            let z_curr_re = z_ref.re + scale * d_re;
            let z_curr_im = z_ref.im + scale * d_im;
            let z_curr_norm_sqr = z_curr_re * z_curr_re + z_curr_im * z_curr_im;

            if z_curr_norm_sqr > bailout_sqr {
                *delta = make_delta(d_re, d_im);
                return BatchResult::Escaped {
                    iteration: *n,
                    z_final: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            let d_norm_sqr = (scale * d_re) * (scale * d_re) + (scale * d_im) * (scale * d_im);
            let z_ref_norm_sqr = (z_ref.re * z_ref.re + z_ref.im * z_ref.im).max(1e-6);
            if !d_norm_sqr.is_finite() || d_norm_sqr > glitch_tolerance_sqr * z_ref_norm_sqr {
                *delta = make_delta(d_re, d_im);
                return BatchResult::Glitched {
                    iteration: *n,
                    z_final: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            if z_curr_norm_sqr > 0.0 && d_norm_sqr > 0.0 && z_curr_norm_sqr < d_norm_sqr {
                *delta = ComplexExp::from_complex64(Complex64::new(z_curr_re, z_curr_im));
                return BatchResult::NeedRebase {
                    z_curr: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            // Burning Ship perturbation formula from rust-fractal-core:
            // The key insight is using diffabs to stably compute |Z + delta| - |Z|
            let temp_re = d_re;
            d_re = (2.0 * z_ref.re * inv_scale + temp_re * scale * inv_scale) * temp_re
                - (2.0 * z_ref.im * inv_scale + d_im * scale * inv_scale) * d_im
                + dc_re;
            d_im =
                2.0 * diffabs(
                    z_ref.re * z_ref.im * inv_scale,
                    z_ref.re * d_im + temp_re * (z_ref.im * inv_scale + d_im * scale * inv_scale),
                ) + dc_im;

            *n += 1;
            *iters_ptb += 1;

            if !d_re.is_finite() || !d_im.is_finite() {
                *delta = make_delta(d_re, d_im);
                *suspect = true;
                return BatchResult::Glitched {
                    iteration: *n,
                    z_final: Complex64::new(d_re, d_im),
                };
            }
        }
    } // close else (escape-check-enabled path)

    // Periodic reduce() after batch: re-normalize mantissa to prevent precision drift.
    *delta = make_delta(d_re, d_im);
    // Periodic re-normalization after batch to prevent mantissa drift
    if *iters_ptb % 256 == 0 {
        delta.reduce();
    }
    BatchResult::Continue
}

/// Fast scaled perturbation for Tricorn: conj(z)² + c.
///
/// Inspired by rust-fractal-core's approach for non-conformal fractals.
/// For Tricorn, the perturbation formula is:
///   z_{n+1} = conj(Z_n + delta_n)² + C + dc
///   delta_{n+1} = z_{n+1} - Z_{n+1}
///
/// Since conjugation is non-conformal, we compute the full z_curr and subtract
/// the reference at the next iteration.
#[inline(never)]
fn fast_tricorn_batch_f64(
    ref_orbit: &ReferenceOrbit,
    n: &mut u32,
    delta: &mut ComplexExp,
    dc_f64: Complex64,
    bailout_sqr: f64,
    glitch_tolerance_sqr: f64,
    max_iter: u32,
    suspect: &mut bool,
    iters_ptb: &mut u32,
) -> BatchResult {
    // Adaptive batch size: 400/power for power=2 → 200
    const BATCH_SIZE: u32 = 200;

    let orbit_f64 = &ref_orbit.z_ref_f64;
    let phase_offset = ref_orbit.phase_offset as usize;
    let c_pixel = ref_orbit.cref + dc_f64;

    let next_extended = {
        let idx = ref_orbit
            .extended_iterations
            .partition_point(|&iter| iter <= *n);
        ref_orbit
            .extended_iterations
            .get(idx)
            .copied()
            .unwrap_or(u32::MAX)
    };
    let batch_end = (*n + BATCH_SIZE).min(max_iter).min(next_extended);

    // Check if delta is very small (optimization from rust-fractal-core).
    // For Tricorn, delta is tracked as z_curr - z_ref, not scaled mantissa,
    // so we check exponent of the initial delta.
    let delta_exp = delta.re.exponent.max(delta.im.exponent);

    // Optimization from rust-fractal-core: when delta exponent is very negative (< -500),
    // the delta is so small that escape is impossible. Skip bailout/glitch/rebase checks
    // and just do the perturbation math.
    if delta_exp < -500 {
        while *n < batch_end {
            let idx = *n as usize + phase_offset;
            if idx >= orbit_f64.len() {
                break;
            }
            let z_ref = orbit_f64[idx];
            let d_f64 = delta.to_complex64_approx();
            let z_curr_re = z_ref.re + d_f64.re;
            let z_curr_im = z_ref.im + d_f64.im;

            let z_next_re = z_curr_re * z_curr_re - z_curr_im * z_curr_im + c_pixel.re;
            let z_next_im = -2.0 * z_curr_re * z_curr_im + c_pixel.im;

            *n += 1;
            *iters_ptb += 1;

            let next_idx = *n as usize + phase_offset;
            if next_idx >= orbit_f64.len() {
                *delta = ComplexExp::from_complex64(Complex64::new(z_next_re, z_next_im));
                return BatchResult::NeedRebase {
                    z_curr: Complex64::new(z_next_re, z_next_im),
                };
            }
            let z_ref_next = orbit_f64[next_idx];
            *delta = ComplexExp::from_complex64(Complex64::new(
                z_next_re - z_ref_next.re,
                z_next_im - z_ref_next.im,
            ));
        }
    } else {
        while *n < batch_end {
            let idx = *n as usize + phase_offset;
            if idx >= orbit_f64.len() {
                break;
            }
            let z_ref = orbit_f64[idx];
            let delta_f64 = delta.to_complex64_approx();

            let z_curr_re = z_ref.re + delta_f64.re;
            let z_curr_im = z_ref.im + delta_f64.im;
            let z_curr_norm_sqr = z_curr_re * z_curr_re + z_curr_im * z_curr_im;

            if z_curr_norm_sqr > bailout_sqr {
                return BatchResult::Escaped {
                    iteration: *n,
                    z_final: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            let d_norm_sqr = delta_f64.norm_sqr();
            let z_ref_norm_sqr = (z_ref.re * z_ref.re + z_ref.im * z_ref.im).max(1e-6);
            if !d_norm_sqr.is_finite() || d_norm_sqr > glitch_tolerance_sqr * z_ref_norm_sqr {
                return BatchResult::Glitched {
                    iteration: *n,
                    z_final: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            if z_curr_norm_sqr > 0.0 && d_norm_sqr > 0.0 && z_curr_norm_sqr < d_norm_sqr {
                *delta = ComplexExp::from_complex64(Complex64::new(z_curr_re, z_curr_im));
                return BatchResult::NeedRebase {
                    z_curr: Complex64::new(z_curr_re, z_curr_im),
                };
            }

            // Tricorn: z' = conj(z)² + c
            // conj(z_curr) = (z_curr_re, -z_curr_im)
            // conj(z_curr)² = (z_curr_re² - z_curr_im², -2*z_curr_re*z_curr_im)
            let z_next_re = z_curr_re * z_curr_re - z_curr_im * z_curr_im + c_pixel.re;
            let z_next_im = -2.0 * z_curr_re * z_curr_im + c_pixel.im;

            *n += 1;
            *iters_ptb += 1;

            let next_idx = *n as usize + phase_offset;
            if next_idx >= orbit_f64.len() {
                // Rebase needed
                *delta = ComplexExp::from_complex64(Complex64::new(z_next_re, z_next_im));
                return BatchResult::NeedRebase {
                    z_curr: Complex64::new(z_next_re, z_next_im),
                };
            }
            let z_ref_next = orbit_f64[next_idx];
            *delta = ComplexExp::from_complex64(Complex64::new(
                z_next_re - z_ref_next.re,
                z_next_im - z_ref_next.im,
            ));

            let d = delta.to_complex64_approx();
            if !d.re.is_finite() || !d.im.is_finite() {
                *suspect = true;
                return BatchResult::Glitched {
                    iteration: *n,
                    z_final: Complex64::new(z_next_re, z_next_im),
                };
            }
        }
    } // close else (escape-check-enabled path)

    BatchResult::Continue
}

/// Generate Pascal's triangle coefficients (binomial coefficients) for Multibrot power.
///
/// Inspired by rust-fractal-core's `generate_pascal_coefficients()`.
/// For power d, generates [C(d,0), C(d,1), ..., C(d,d)] as f64.
/// Used in the perturbation formula for z^d + c where d > 2:
///   delta_{n+1} = sum_{k=1}^{d} C(d,k) * Z_ref^(d-k) * delta^k + dc
pub fn generate_pascal_coefficients(power: usize) -> Vec<f64> {
    let mut coeffs = vec![0.0f64; power + 1];
    coeffs[0] = 1.0;
    for i in 1..=power {
        coeffs[i] = coeffs[i - 1] * (power - i + 1) as f64 / i as f64;
    }
    coeffs
}

/// Fast scaled perturbation for Multibrot z^d + c with Pascal coefficients.
///
/// Inspired by rust-fractal-core's generic power perturbation using binomial expansion:
///   (Z + delta)^d = sum_{k=0}^{d} C(d,k) * Z^(d-k) * delta^k
///   delta_{n+1} = (Z + delta)^d - Z^d + dc
///               = sum_{k=1}^{d} C(d,k) * Z^(d-k) * delta^k + dc
///
/// For power 2: delta' = 2*Z*delta + delta² + dc (standard Mandelbrot)
/// For power 3: delta' = 3*Z²*delta + 3*Z*delta² + delta³ + dc
/// For power d: uses Pascal coefficients for the binomial expansion
///
/// Uses scaled delta approach (ldexp-based) like Mandelbrot/BurningShip batches
/// for better numerical stability. Previously used `to_complex64_approx()` per
/// iteration which was slow and imprecise at deep zooms.
#[inline(never)]
fn fast_multibrot_batch_f64(
    ref_orbit: &ReferenceOrbit,
    n: &mut u32,
    delta: &mut ComplexExp,
    dc_f64: Complex64,
    bailout_sqr: f64,
    glitch_tolerance_sqr: f64,
    max_iter: u32,
    power: usize,
    pascal: &[f64],
    suspect: &mut bool,
    iters_ptb: &mut u32,
) -> BatchResult {
    // Adaptive batch size based on fractal power (rust-fractal-core: 400/power)
    let batch_size = adaptive_batch_size(power as f64);

    // Scaled delta approach (inspired by rust-fractal-core):
    // scale_factor = 2^exponent, keep mantissa in f64 range
    let delta_exp = delta.re.exponent.max(delta.im.exponent);
    let scale_factor = crate::fractal::perturbation::types::pow2i(delta_exp);
    let inv_scale = if delta_exp > -500 && delta_exp < 500 {
        crate::fractal::perturbation::types::pow2i(-delta_exp)
    } else {
        1.0
    };

    let use_scaling = scale_factor.is_finite()
        && scale_factor > 0.0
        && inv_scale.is_finite()
        && delta_exp.abs() < 500;

    let mut d_re;
    let mut d_im;
    if use_scaling {
        d_re = delta.re.mantissa;
        d_im = delta.im.mantissa;
        // Scale to align exponents
        if delta.re.exponent != delta_exp {
            d_re *= crate::fractal::perturbation::types::pow2i(delta.re.exponent - delta_exp);
        }
        if delta.im.exponent != delta_exp {
            d_im *= crate::fractal::perturbation::types::pow2i(delta.im.exponent - delta_exp);
        }
    } else {
        d_re = delta.re.to_f64();
        d_im = delta.im.to_f64();
    }

    let sf = if use_scaling { scale_factor } else { 1.0 };

    let orbit_f64 = &ref_orbit.z_ref_f64;
    let phase_offset = ref_orbit.phase_offset as usize;

    let next_extended = {
        let idx = ref_orbit
            .extended_iterations
            .partition_point(|&iter| iter <= *n);
        ref_orbit
            .extended_iterations
            .get(idx)
            .copied()
            .unwrap_or(u32::MAX)
    };
    let batch_end = (*n + batch_size).min(max_iter).min(next_extended);

    let make_delta = |d_re: f64, d_im: f64| -> ComplexExp {
        if use_scaling {
            ComplexExp {
                re: FloatExp::new(d_re, delta_exp),
                im: FloatExp::new(d_im, delta_exp),
            }
        } else {
            ComplexExp::from_complex64(Complex64::new(d_re, d_im))
        }
    };

    while *n < batch_end {
        let idx = *n as usize + phase_offset;
        if idx >= orbit_f64.len() {
            break;
        }
        let z_ref = orbit_f64[idx];

        // z_curr = z_ref + scale_factor * delta_mantissa
        let z_curr_re = z_ref.re + sf * d_re;
        let z_curr_im = z_ref.im + sf * d_im;
        let z_curr_norm_sqr = z_curr_re * z_curr_re + z_curr_im * z_curr_im;

        if z_curr_norm_sqr > bailout_sqr {
            *delta = make_delta(d_re, d_im);
            return BatchResult::Escaped {
                iteration: *n,
                z_final: Complex64::new(z_curr_re, z_curr_im),
            };
        }

        let d_norm_sqr = (sf * d_re) * (sf * d_re) + (sf * d_im) * (sf * d_im);
        let z_ref_norm_sqr = (z_ref.re * z_ref.re + z_ref.im * z_ref.im).max(1e-6);
        if !d_norm_sqr.is_finite() || d_norm_sqr > glitch_tolerance_sqr * z_ref_norm_sqr {
            *delta = make_delta(d_re, d_im);
            return BatchResult::Glitched {
                iteration: *n,
                z_final: Complex64::new(z_curr_re, z_curr_im),
            };
        }

        if z_curr_norm_sqr > 0.0 && d_norm_sqr > 0.0 && z_curr_norm_sqr < d_norm_sqr {
            *delta = ComplexExp::from_complex64(Complex64::new(z_curr_re, z_curr_im));
            return BatchResult::NeedRebase {
                z_curr: Complex64::new(z_curr_re, z_curr_im),
            };
        }

        // Generic power perturbation using binomial expansion (rust-fractal-core approach):
        // delta' = delta * (C(d,1)*Z^(d-1) + delta * (C(d,2)*Z^(d-2) + ... + delta))
        // Work in scaled space: delta_f64 = sf * (d_re, d_im), z_ref in absolute space
        let delta_f64 = Complex64::new(sf * d_re, sf * d_im);
        let mut sum = Complex64::new(pascal[1], 0.0) * z_ref + delta_f64;
        let mut z_p = z_ref;
        for i in 2..power {
            sum = sum * delta_f64;
            z_p = z_p * z_ref;
            sum = sum + Complex64::new(pascal[i], 0.0) * z_p;
        }
        let new_delta = delta_f64 * sum + dc_f64;

        // Store result back in scaled space
        if use_scaling {
            d_re = new_delta.re * inv_scale;
            d_im = new_delta.im * inv_scale;
        } else {
            d_re = new_delta.re;
            d_im = new_delta.im;
        }
        *n += 1;
        *iters_ptb += 1;

        if !new_delta.re.is_finite() || !new_delta.im.is_finite() {
            *delta = make_delta(d_re, d_im);
            *suspect = true;
            return BatchResult::Glitched {
                iteration: *n,
                z_final: Complex64::new(z_curr_re, z_curr_im),
            };
        }
    }

    *delta = make_delta(d_re, d_im);
    // Periodic re-normalization after batch for Multibrot
    if *iters_ptb % 256 == 0 {
        delta.reduce();
    }
    BatchResult::Continue
}

/// Iterate a pixel using perturbation theory (Section 2 of deep zoom theory).
///
/// # Section 2: Perturbation
///
/// Low precision deltas relative to high precision orbit.
///
/// ## Formules mathématiques
///
/// - **Pixel orbit**: `Z_m + z_n` (où `Z_m` est l'orbite de référence haute précision, `z_n` le delta basse précision)
/// - **Point C du pixel**: `C + c` (où `C` est le centre, `c` l'offset du pixel)
/// - **Formule de perturbation**: `z_{n+1} = 2·Z_m·z_n + z_n² + c`
///
/// ## Initialisation
///
/// - `m` et `n` commencent à 0 (`m = 0`, `n = 0`)
/// - `z_0 = 0` (delta initial = 0 pour Mandelbrot)
///
/// **Note**: Dans le code, `m` et `n` sont représentés par une seule variable `n` qui est toujours
/// synchronisée (`m = n`). Pour Julia, l'initialisation diffère: `z_0 = c` (delta initial = offset du pixel).
///
/// ## Rebasing
///
/// Rebasing to avoid glitches: when `|Z_m + z_n| < |z_n|`, replace `z_n` with `Z_m + z_n`
/// and reset the reference iteration count `m` to 0.
///
/// ## Notation dans le code
///
/// **Important**: Dans le code, il n'y a qu'une seule variable `n` qui représente à la fois
/// `m` (l'index de l'orbite de référence) et `n` (l'itération du delta). Ils sont toujours
/// synchronisés (`m = n` dans notre implémentation).
///
/// - `Z_m` ↔ `ref_orbit.z_ref_f64[n]` (orbite de référence haute précision à l'itération `n`)
/// - `z_n` ↔ `delta` (delta de perturbation basse précision, type `ComplexExp`)
/// - `C` ↔ `ref_orbit.cref` (point de référence, centre de l'image)
/// - `c` ↔ `dc` (offset du pixel par rapport au centre, type `ComplexExp`)
/// - `m` et `n` ↔ `n` (une seule variable dans le code, toujours synchronisée)
///
/// # Arguments
///
/// * `params` - Paramètres de la fractale
/// * `ref_orbit` - Orbite de référence haute précision calculée au centre (ou référence de phase pour Hybrid BLA)
/// * `bla_table` - Table BLA (Bivariate Linear Approximation) pour sauter des itérations.
///   Approxime `l` itérations par `z_{n+l} = A_{n,l}·z_n + B_{n,l}·c` quand valide.
///   For Hybrid BLA: one BLA table per reference (one per phase).
/// * `series_table` - Table de séries pour approximation (optionnelle)
/// * `delta0` - Delta initial (`z_0`): `ComplexExp::zero()` pour Mandelbrot, `dc` pour Julia
/// * `dc` - Offset du pixel par rapport au centre (`c` dans la formule)
///
/// # Hybrid BLA
///
/// For a hybrid loop with multiple phases, this function is called with the reference
/// for the current phase. Rebasing switches to the reference for the current phase.
///
/// # Parameters
///
/// * `current_phase` - Current phase (for Hybrid BLA). Updated when rebasing occurs.
/// * `hybrid_refs` - Hybrid BLA references (for Hybrid BLA). Used to calculate new phase on rebasing.
/// Variante de `iterate_pixel` acceptant un `dc` **double-double** optionnel
/// (`dc_dd`), utilisé UNIQUEMENT par le tier dd (`use_dd_tier`) pour porter le
/// dc du pixel à ~106 bits (le `dc` ComplexExp est 53 b — plancher résiduel des
/// pixels de bord à grand |dc|, cf. TODO G2). `None` = comportement identique à
/// `iterate_pixel`.
pub struct PerturbPixelRequest<'a> {
    pub params: &'a FractalParams,
    pub ref_orbit: &'a ReferenceOrbit,
    /// Table conformale de `ref_orbit`, construite seulement si le repli
    /// legacy la lit (cf. [`LazyBlaTable`]).
    pub bla_table: &'a LazyBlaTable,
    pub series_table: Option<&'a SeriesTable>,
    pub delta0: ComplexExp,
    pub dc: ComplexExp,
    pub dc_dd: Option<crate::fractal::perturbation::dd::ComplexDDExp>,
    pub current_phase: Option<&'a mut u32>,
    pub hybrid_refs: Option<&'a HybridBlaReferences>,
}

impl<'a> PerturbPixelRequest<'a> {
    pub fn new(
        params: &'a FractalParams,
        ref_orbit: &'a ReferenceOrbit,
        bla_table: &'a LazyBlaTable,
        delta0: ComplexExp,
        dc: ComplexExp,
    ) -> Self {
        Self {
            params,
            ref_orbit,
            bla_table,
            series_table: None,
            delta0,
            dc,
            dc_dd: None,
            current_phase: None,
            hybrid_refs: None,
        }
    }

    pub fn with_series(mut self, series_table: Option<&'a SeriesTable>) -> Self {
        self.series_table = series_table;
        self
    }

    pub fn with_hybrid_state(
        mut self,
        current_phase: &'a mut u32,
        hybrid_refs: &'a HybridBlaReferences,
    ) -> Self {
        self.current_phase = Some(current_phase);
        self.hybrid_refs = Some(hybrid_refs);
        self
    }
}

const U_F64: f64 = 1.0 / (1u64 << 53) as f64;
pub(crate) const U_DD: f64 = U_F64 * U_F64;

/// Borne d'erreur du pixel posé SUR la référence (centre d'une image de
/// dimensions impaires). Son écart est nul : rien ne s'y arrondit, le traqueur
/// reste à 0 et le pixel recopie la pseudo-orbite de référence, fausse dès que
/// la vue est plus sensible que la marge de sa précision (Burning Ship 1e33 :
/// compte faux sans avertissement, chasse du 2026-12-26). On suit donc ici
/// l'arrondi de la référence, pas à pas, pour ce seul pixel. Au rebase de fin de
/// référence l'écart cesse d'être nul : le traqueur prend le relais, à condition
/// que l'erreur héritée soit sous l'arrondi `unit` qu'il y compte.
pub(crate) fn central_bound(
    params: &FractalParams,
    ref_orbit: &ReferenceOrbit,
    iteration: u32,
    z_final: Complex64,
    unit: f64,
) -> f32 {
    let z = &ref_orbit.z_ref_f64;
    if z.is_empty() {
        return f32::INFINITY; // orbite compressée : rien ne prouve ce pixel
    }
    let Some(formula) = crate::fractal::bytecode::formula_for_params(params) else { return 0.0 };
    let shapes: Option<Vec<PhaseShape>> =
        formula.phases.iter().map(crate::fractal::bytecode::interp_batch::phase_shape).collect();
    let Some(shapes) = shapes.filter(|s| !s.is_empty() && z.len() > 1) else { return 0.0 };
    let c = if Formula::is_julia_for(params.fractal_type) { params.seed } else { ref_orbit.cref };
    let prec = crate::fractal::perturbation::compute_perturbation_precision_bits(params);
    // Exposant étendu : la précision de l'orbite dépasse vite l'étendue du f64.
    let u = FloatExp::new(1.0, 2 - prec.min(1 << 30) as i32);
    let steps = (iteration as usize).min(z.len() - 1);
    let mut e = FloatExp::zero();
    for m in 0..steps {
        let s = &shapes[m % shapes.len()];
        let d = s.degree as f64 * s.scale;
        // `e.to_f64()` nul : absorbé par `|Z|` ou, à `Z = 0`, compté ci-dessous.
        let size = z[m].norm();
        let slope = if size > 1e-250 {
            FloatExp::from_f64(d * (size + e.to_f64()).powi(s.degree as i32 - 1))
        } else {
            // Retour près de 0, sous le f64 : un plancher y gonflerait l'erreur de
            // centaines de bits.
            let size = ref_orbit.z_ref.get(m).map_or(FloatExp::from_f64(size + f64::MIN_POSITIVE), |z| z.re.abs() + z.im.abs()) + e;
            (1..s.degree).fold(FloatExp::from_f64(d), |p, _| p * size)
        };
        e = e * slope + u * (z[m + 1].norm() + c.norm());
        if !(e.to_f64() < 1e30) {
            return f32::INFINITY;
        }
    }
    if iteration as usize > steps {
        if iteration >= params.iteration_max && central_trapped(ref_orbit, &shapes, c.norm(), u, params.bailout) {
            return 0.0;
        }
        // `Z` de fermeture de période : sous le f64 en vue profonde.
        let last = ref_orbit.z_ref.get(steps).map_or(FloatExp::from_f64(z[steps].norm()), |z| z.re.abs().max(z.im.abs()));
        return if e < last * unit { 0.0 } else { f32::INFINITY };
    }
    if iteration >= params.iteration_max {
        return 0.0;
    }
    let last = shapes[iteration.saturating_sub(1) as usize % shapes.len()];
    exit_undetermined(e.to_f64() as f32, z_final, c, params.bailout, last)
}

/// Le pixel posé sur une référence tronquée à sa période ne s'évade-t-il jamais ?
///
/// L'écart de `f^m(z)` à `Z[m]`, pour `|z| ≤ ρ`, arrondis de l'orbite compris, suit
/// `D' = d·s·(|Z| + D)^(d−1)·D + u·(|Z'| + |c|)` depuis `D₀ = ρ`. Si
/// `|Z[N]| + D_N ≤ ρ`, le disque revient dans lui-même à chaque période : l'orbite,
/// partie de 0, y reste. Sans cette preuve, un centre de vue tombé dans un minibrot
/// était itéré en GMP jusqu'au plafond, à des précisions croissantes.
fn central_trapped(ref_orbit: &ReferenceOrbit, shapes: &[PhaseShape], c_abs: f64, u: FloatExp, bailout: f64) -> bool {
    let z = &ref_orbit.z_ref;
    let n = z.len().saturating_sub(1);
    if !ref_orbit.atom_truncated || n < 2 || n % shapes.len() != 0 || z[0].re.mantissa != 0.0 || z[0].im.mantissa != 0.0 {
        return false;
    }
    let abs = |k: usize| z[k].re.abs() + z[k].im.abs();
    let reach = |rho: FloatExp| {
        let mut d = rho;
        for m in 0..n {
            let s = &shapes[m % shapes.len()];
            let size = z[m].norm_sqr_fexp().sqrt() + d;
            if !(size.to_f64() < 0.99 * bailout) {
                return None;
            }
            let slope = (1..s.degree).fold(FloatExp::from_f64(s.degree as f64 * s.scale), |p, _| p * size);
            d = (d * slope + u * (abs(m + 1) + FloatExp::from_f64(c_abs))) * (1.0 + 1e-14);
        }
        Some(d)
    };
    let Some(noise) = reach(FloatExp::zero()) else { return false };
    let rho = (abs(n) + noise) * 2.0;
    rho.mantissa == 0.0 || reach(rho).is_some_and(|d| abs(n) + d < rho)
}

pub fn iterate_pixel_with_dd(request: PerturbPixelRequest<'_>) -> DeltaResult {
    let PerturbPixelRequest {
        params,
        ref_orbit,
        bla_table,
        series_table,
        delta0,
        dc,
        dc_dd,
        mut current_phase,
        hybrid_refs,
    } = request;
    let rebase_stride = rebase_stride();

    // P3.1 : path bytecode unifié (BLA mat2 + delta-form + rebasing F3).
    // Supporte désormais distance/interior/orbit_traps via ddelta tracking.
    // Si activé et type supporté, dispatch vers le pixel loop unifié.
    if params.engine.use_bytecode_engine {
        if let Some(mut result) =
            try_bytecode_unified_path(params, ref_orbit, &delta0, &dc, dc_dd.as_ref())
        {
            let null = |c: &ComplexExp| c.re.mantissa == 0.0 && c.im.mantissa == 0.0;
            if null(&dc) && null(&delta0) {
                let unit = if crate::fractal::wisdom::dd_requested(params) && ref_orbit.has_dd() { U_DD } else { U_F64 };
                let own = central_bound(params, ref_orbit, result.iteration, result.z_final, unit);
                result.error_bound = result.error_bound.max(own);
            }
            return result;
        }
    }

    // Repli legacy : SEUL lecteur CPU de la table conformale — construite ici
    // à la première lecture (même orbite, mêmes paramètres que l'ancien build
    // eager du cache).
    let bla_table = bla_table.get(&ref_orbit.z_ref_f64);

    // Distance estimation et interior detection sont supportés par le
    // path bytecode (cf. dispatch ci-dessus). Si bytecode désactivé,
    // ces features ne sont plus disponibles en perturbation.
    if (params.channels.enable_distance_estimation || params.channels.enable_interior_detection)
        && !params.engine.use_bytecode_engine
    {
        eprintln!(
            "[WARN] distance_estimation/interior_detection require use_bytecode_engine \
             (pass --bytecode or drop --no-bytecode). Rendering without these features."
        );
    }

    // Standard path without dual numbers
    // Compteurs alignés C++ Fraktaler-3: iters_ptb (itérations perturbation), steps_bla (pas BLA).
    // Limites séparées max_perturb_iterations / max_bla_steps (0 = illimité).
    let mut n = 0u32;
    let mut iters_ptb = 1u32; // C++: iters_ptb = 1 au départ
    let mut steps_bla = 0u32; // C++: steps_bla = 0 au départ
    let mut delta = delta0;
    // Use z_ref_f64 for fast path iteration (z_ref is high-precision Vec<ComplexExp>)
    // Hybrid BLA: account for phase offset in effective length
    let effective_len = ref_orbit.effective_len() as u32;
    // Pour les orbites périodiques (centre intérieur), on laisse n cycler via modulo
    // — pas de cap à effective_len-1, sinon le pixel ne peut pas dépasser la fin
    // de l'orbite stockée (cf. glitch_test_1 sortait à n=15518 avant le fix cyclage).
    // Pour les autres cas (échappée ou non-périodique), on garde le cap original.
    let max_iter = if ref_orbit.cycle_period > 0 {
        params.iteration_max
    } else {
        params.iteration_max.min(effective_len.saturating_sub(1))
    };
    let bailout_sqr = params.bailout * params.bailout;
    let mut phase_changed = false;

    // Calculer le pixel_size pour la tolérance adaptative
    let pixel_size = params.span_x / params.width as f64;

    // DÉSACTIVÉ: Optimisation pour le centre exact qui causait des artefacts circulaires visibles.
    // La perturbation standard fonctionne correctement même au centre exact.
    // Variables conservées pour référence future mais non utilisées:
    // let dc_norm_sqr = dc.norm_sqr_approx();
    // let delta_norm_sqr_initial = delta.norm_sqr_approx();
    // let pixel_size_sqr = pixel_size * pixel_size;
    // let center_threshold = pixel_size_sqr * 0.01;
    // let delta_threshold = pixel_size_sqr * 1e-8;
    // let is_center_like = dc_norm_sqr < center_threshold && delta_norm_sqr_initial < delta_threshold;
    let adaptive_tolerance =
        compute_adaptive_glitch_tolerance(pixel_size, params.perturbation.glitch_tolerance);
    let glitch_tolerance_sqr = adaptive_tolerance * adaptive_tolerance;
    let is_julia = params.fractal_type == FractalType::Julia;
    let is_burning_ship = params.fractal_type == FractalType::BurningShip;
    let is_multibrot = params.fractal_type == FractalType::Multibrot;
    let is_tricorn = params.fractal_type == FractalType::Tricorn;
    let multibrot_power = params.formula.multibrot_power;
    let smooth_power = if is_multibrot {
        params.formula.multibrot_power
    } else {
        2.0
    };
    let series_config = SeriesConfig::from_params(params);
    let mut suspect = false;

    // Use high-precision orbit when pixel size is very small (deep zoom)
    // This helps avoid precision loss when z_ref values are at extreme ranges
    let use_high_precision = pixel_size < 1e-14;

    // Pre-cache dc as f64: loop invariant reused by tiled series validation,
    // series re-evaluation, and the main BLA/perturbation loop (especially the
    // non-conformal BLA hot path which previously reconverted dc on every step).
    let dc_f64 = dc.to_complex64_approx();

    // Try standalone series skip BEFORE BLA (if enabled and series table is available).
    // For Mandelbrot: the series variable is dc (pixel offset), since delta_0 = 0.
    // For Julia: the series variable is also dc (= delta_0), since delta_0 = dc.
    // In both cases, dc is the "small parameter" that the series is expanded in.
    //
    // Enhanced with per-pixel tiled validation (inspired by rust-fractal-core's
    // check_approximation() tiled mode): each pixel can skip a different number
    // of iterations based on its position in the image. Pixels near the center
    // can often skip more iterations than edge pixels.
    if let Some(table) = series_table {
        if params.perturbation.series_standalone && !is_burning_ship && !is_multibrot && !is_tricorn
        {
            // Compute per-pixel series skip using tiled validation if available
            let pixel_max_skip = if let Some(ref tiled) = table.tiled_validation {
                // Estimate pixel position from dc (reuse pre-cached dc_f64)
                let px = if params.span_x != 0.0 && params.span_x.is_finite() {
                    ((dc_f64.re / params.span_x + 0.5) * params.width as f64) as usize
                } else {
                    params.width as usize / 2
                };
                let py = if params.span_y != 0.0 && params.span_y.is_finite() {
                    ((dc_f64.im / params.span_y + 0.5) * params.height as f64) as usize
                } else {
                    params.height as usize / 2
                };
                tiled.valid_iteration_for_pixel(
                    px,
                    py,
                    params.width as usize,
                    params.height as usize,
                )
            } else {
                table.validated_skip
            };

            if let Some(skip_result) = compute_series_skip(table, dc, series_config.error_tolerance)
            {
                // Use the minimum of the computed skip and the per-pixel validated skip
                let effective_skip = if pixel_max_skip > 0 {
                    skip_result.skip_to.min(pixel_max_skip)
                } else {
                    skip_result.skip_to
                };
                if effective_skip >= 2 {
                    n = effective_skip as u32;
                    // Re-evaluate series at the effective skip point if it differs
                    if effective_skip == skip_result.skip_to {
                        delta = skip_result.delta;
                    } else {
                        // Re-evaluate the series at the clamped iteration (reuse dc_f64)
                        if effective_skip < table.coeffs.len() {
                            let coeffs = &table.coeffs[effective_skip];
                            let approx = dc_f64
                                * (coeffs.a
                                    + dc_f64
                                        * (coeffs.b + dc_f64 * (coeffs.c + dc_f64 * coeffs.d)));
                            delta = ComplexExp::from_complex64(approx);
                        } else {
                            delta = skip_result.delta;
                        }
                    }
                    if skip_result.estimated_error > series_config.error_tolerance * 0.5 {
                        suspect = true;
                    }
                }
            }
        }
    }

    // Determine if we can use the fast f64 batch path.
    // Conditions: not deep zoom needing high precision.
    // We now have fast batch paths for Mandelbrot, Julia, Burning Ship, Tricorn, and Multibrot.
    let can_use_fast_f64 = !use_high_precision;

    // Pre-compute Pascal coefficients for Multibrot (inspired by rust-fractal-core)
    let pascal = if is_multibrot {
        generate_pascal_coefficients(multibrot_power as usize)
    } else {
        Vec::new()
    };

    // Main iteration loop: BLA Table Lookup algorithm
    // Based on fraktaler-3 implementation with nested BLA loop for consecutive steps
    // For each iteration:
    // 1. Nested BLA loop: apply consecutive BLA steps until no more valid BLA is found
    //    - Check rebasing at each BLA iteration
    // 2. If no BLA was applied, do a perturbation iteration (fast f64 batch when possible)
    // 3. Check for rebasing opportunities after perturbation step
    // Limites séparées (C++: iters_ptb < PerturbIterations && steps_bla < BLASteps)
    let limit_ptb = params.perturbation.max_perturb_iterations;
    let limit_bla = params.perturbation.max_bla_steps;

    // BLA level hint: track last successful level to avoid scanning from the top each time.
    // As delta grows, the valid BLA level tends to decrease monotonically, so starting
    // the search near the last successful level amortizes to O(1).
    let mut last_nc_bla_level: usize = if bla_table.nc_num_levels() > 0 {
        bla_table.nc_num_levels() - 1
    } else {
        0
    };
    let mut last_conf_bla_level: usize = if bla_table.num_levels() > 0 {
        bla_table.num_levels() - 1
    } else {
        0
    };
    'outer: while n < max_iter
        && (limit_ptb == 0 || iters_ptb < limit_ptb)
        && (limit_bla == 0 || steps_bla < limit_bla)
    {
        // Nested BLA loop: apply consecutive BLA steps (like C++ do...while(b))
        // This allows multiple BLA steps to be applied in sequence, improving performance
        let mut bla_applied = false;
        // Cache de la norme carrée pour éviter les recalculs (optimisation 2)
        let mut delta_norm_sqr_cached = delta.norm_sqr_approx();
        // Cache de la conversion ComplexExp → Complex64 (optimisation 1)
        let mut delta_approx_cached = delta.to_complex64_approx();
        loop {
            // C++: break if limits exceeded (lines 293-294)
            if limit_ptb != 0 && iters_ptb >= limit_ptb {
                break;
            }
            if limit_bla != 0 && steps_bla >= limit_bla {
                break;
            }
            // Optimisation 4: Vérifier rebasing seulement si nécessaire (fin d'orbite effective)
            // Les autres vérifications de rebasing sont faites après application BLA pour améliorer les performances
            if n >= effective_len {
                // Cas orbite périodique : cycler n via modulo (orbite cyclique,
                // pas besoin de rebaser delta). Évite l'uniformisation pixel sur
                // centres intérieurs (cf. glitch_test_1 fix bytecode + legacy).
                if let Some(n_wrapped) = ref_orbit.wrap_periodic(n) {
                    n = n_wrapped;
                } else {
                    // Reached end of effective orbit: rebase F3 (orbite échappée)
                    let last_idx = effective_len.saturating_sub(1) as usize;
                    let z_ref = ref_orbit.get_z_ref_f64(last_idx as u32).unwrap_or_else(|| {
                        ref_orbit.z_ref_f64[ref_orbit.z_ref_f64.len().saturating_sub(1)]
                    });
                    // Utiliser le cache de delta_approx (optimisation 1)
                    let z_curr = z_ref + delta_approx_cached;
                    delta = ComplexExp::from_complex64(z_curr);
                    // Mettre à jour les caches après rebasing
                    delta_approx_cached = delta.to_complex64_approx();
                    delta_norm_sqr_cached = delta.norm_sqr_approx();

                    // Hybrid BLA: change phase on rebasing: phase = (phase + n) % cycle_period
                    if let Some(ref mut phase) = current_phase {
                        if let Some(refs) = hybrid_refs {
                            if refs.cycle_period > 0 {
                                **phase = (**phase + n) % refs.cycle_period;
                                phase_changed = true;
                            }
                        }
                    }
                    n = 0;
                }
                // Reset BLA level hints after rebase (delta is small again)
                last_nc_bla_level = if bla_table.nc_num_levels() > 0 {
                    bla_table.nc_num_levels() - 1
                } else {
                    0
                };
                last_conf_bla_level = if bla_table.num_levels() > 0 {
                    bla_table.num_levels() - 1
                } else {
                    0
                };
            }

            // Try to find and apply a BLA step
            let mut stepped = false;

            // Try non-conformal BLA first for Tricorn and Burning Ship.
            // Burning Ship uses non-conformal BLA (2×2 matrices) because the absolute
            // value operation makes the Jacobian anti-conformal in the 2nd/4th quadrant.
            // Complex multiplication cannot correctly compose these transformations
            // across BLA levels.
            if is_tricorn || is_burning_ship {
                if bla_table.nc_num_levels() > 0 {
                    {
                        // Utiliser le cache de delta_approx (optimisation 1)
                        let delta_vec = (delta_approx_cached.re, delta_approx_cached.im);
                        let delta_norm_sqr_check =
                            delta_vec.0 * delta_vec.0 + delta_vec.1 * delta_vec.1;

                        // BLA level hint: start from last successful level + 1 (clamped)
                        let start_nc_level = last_nc_bla_level.min(bla_table.nc_num_levels() - 1);
                        for level in (0..=start_nc_level).rev() {
                            if (n as usize) >= bla_table.nc_level_len(level) {
                                continue;
                            }
                            let node = bla_table.get_nc_node(level, n as usize).unwrap();

                            if delta_norm_sqr_check < node.validity_radius * node.validity_radius {
                                // Apply non-conformal BLA: z_{n+l} = A_{n,l}·z_n + B_{n,l}·c
                                // For non-conformal fractals (Tricorn), A and B are 2×2 real matrices
                                // instead of complex numbers, as angles are not preserved.
                                let dc_vec = (dc_f64.re, dc_f64.im);

                                // Linear term: A_{n,l}·z_n
                                let linear_vec = node.a.mul_vector(delta_vec.0, delta_vec.1);

                                // Add dc term: B_{n,l}·c
                                let dc_term_vec = node.b.mul_vector(dc_vec.0, dc_vec.1);

                                let next_vec =
                                    (linear_vec.0 + dc_term_vec.0, linear_vec.1 + dc_term_vec.1);

                                // Convert back to ComplexExp
                                delta = ComplexExp::from_complex64(Complex64::new(
                                    next_vec.0, next_vec.1,
                                ));
                                n += 1u32 << level; // Skip l = 2^level iterations
                                stepped = true;
                                bla_applied = true;
                                steps_bla += 1; // C++: steps_bla++ après chaque pas BLA
                                                // Update BLA level hint for next iteration
                                last_nc_bla_level = level;
                                // Mettre à jour les caches après application BLA
                                delta_approx_cached = delta.to_complex64_approx();
                                delta_norm_sqr_cached = delta.norm_sqr_approx();

                                // Rebasing post-BLA avec hysteresis via should_rebase().
                                if n < effective_len
                                    && (rebase_stride == 1 || (n % rebase_stride) == 0)
                                {
                                    let z_ref_check =
                                        ref_orbit.get_z_ref_f64(n).unwrap_or_else(|| {
                                            ref_orbit.z_ref_f64
                                                [ref_orbit.z_ref_f64.len().saturating_sub(1)]
                                        });
                                    let z_curr_check = z_ref_check + delta_approx_cached;
                                    let z_curr_norm_sqr_check = z_curr_check.norm_sqr();
                                    let z_ref_norm_sqr_check = z_ref_check.norm_sqr();

                                    if should_rebase(
                                        z_curr_norm_sqr_check,
                                        delta_norm_sqr_cached,
                                        z_ref_norm_sqr_check,
                                    ) {
                                        delta = ComplexExp::from_complex64(z_curr_check);
                                        delta_approx_cached = delta.to_complex64_approx();
                                        delta_norm_sqr_cached = delta.norm_sqr_approx();

                                        if let Some(ref mut phase) = current_phase {
                                            if let Some(refs) = hybrid_refs {
                                                if refs.cycle_period > 0 {
                                                    **phase = (**phase + n) % refs.cycle_period;
                                                    phase_changed = true;
                                                }
                                            }
                                        }
                                        n = 0;
                                        last_nc_bla_level = if bla_table.nc_num_levels() > 0 {
                                            bla_table.nc_num_levels() - 1
                                        } else {
                                            0
                                        };
                                        last_conf_bla_level = if bla_table.num_levels() > 0 {
                                            bla_table.num_levels() - 1
                                        } else {
                                            0
                                        };
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }

            // BLA Table Lookup:
            // Find the BLA starting from iteration m (n in our code) that has the largest skip l
            // satisfying |z| < R. If there is none, do a perturbation iteration.
            // Check for rebasing opportunities after each BLA application or perturbation step.
            //
            // Bivariate Linear Approximation (BLA):
            // Sometimes, l iterations starting at n can be approximated by bivariate linear function:
            // z_{n+l} = A_{n,l}·z_n + B_{n,l}·c
            // This is valid when the non-linear part of the full perturbation iterations is so small
            // that omitting it would cause fewer problems than the rounding error of the low precision data type.
            //
            // Note: BLA is automatically disabled for very deep zooms (>10^15) where f64 precision
            // is insufficient. In such cases, the BLA table will be empty and full GMP perturbation is used.
            //
            // Search strategy: iterate levels in reverse order (largest skip first) to find the largest
            // valid skip l = 2^level satisfying |z_n| < R_{n,l}.
            //
            // Optimization inspired by rust-fractal-core: track the last successful BLA level
            // and start searching from there instead of always from the top. When delta is growing
            // (which happens as perturbation proceeds), the valid level tends to decrease monotonically.
            // Conformal BLA: only for Mandelbrot/Julia/Multibrot (NOT Burning Ship or Tricorn).
            // Burning Ship and Tricorn use the non-conformal BLA path above.
            if !stepped && !is_burning_ship && !is_tricorn && bla_table.num_levels() > 0 {
                // Utiliser le cache de la norme au lieu de recalculer (optimisation 2)
                let delta_norm_sqr = delta_norm_sqr_cached;
                // Search from last successful level (BLA level hint) to lowest level
                let start_conf_level = last_conf_bla_level.min(bla_table.num_levels() - 1);
                for level in (0..=start_conf_level).rev() {
                    if (n as usize) >= bla_table.level_len(level) {
                        continue;
                    }
                    let node = bla_table.get_node(level, n as usize).unwrap();
                    // Single Step BLA validity condition: |z_n| < R_{n,l}
                    // Derived from: |z_n²| << |2·Z_n·z_n + c|
                    // Assuming negligibility of c: |z_n| << |2·Z_n| = |A_{n,1}|
                    // Therefore: |z_n| < R_{n,l} where R_{n,l} = ε·|A_{n,l}|
                    if delta_norm_sqr < node.validity_radius * node.validity_radius {
                        // Note: Burning Ship/Tricorn use the non-conformal BLA path,
                        // so work_delta == delta here (no sign transformation needed).
                        let work_delta = delta;

                        if should_use_series(series_config, delta_norm_sqr, node.validity_radius) {
                            // Use series approximation with higher-order terms
                            let delta_sq = work_delta.mul(work_delta);
                            let mut next_delta = work_delta.mul_complex64(node.a); // A_{n,l}·z_n
                            if !is_julia {
                                next_delta = next_delta.add(dc.mul_complex64(node.b));
                                // + B_{n,l}·c
                            }
                            // Terme quadratique (ordre 2): C·z_n²
                            next_delta = next_delta.add(delta_sq.mul_complex64(node.c));

                            // Termes d'ordre supérieur pour Multibrot (ordre 4-6)
                            if series_config.order >= 4 && is_multibrot {
                                // Terme cubique δ³
                                let delta_cube = delta_sq.mul(work_delta);
                                if node.d.norm() > 1e-20 {
                                    next_delta = next_delta.add(delta_cube.mul_complex64(node.d));
                                }

                                // Terme quartique δ⁴ (ordre 5-6)
                                if series_config.order >= 5 && node.e.norm() > 1e-20 {
                                    let delta_4 = delta_sq.mul(delta_sq);
                                    next_delta = next_delta.add(delta_4.mul_complex64(node.e));
                                }
                            }

                            let coeff_a_norm = node.a.norm();
                            let err = estimate_series_error(
                                delta_norm_sqr,
                                series_config.order,
                                level,
                                coeff_a_norm,
                            );
                            if err > series_config.error_tolerance {
                                suspect = true;
                            }
                            delta = next_delta;
                        } else {
                            // Apply BLA: z_{n+l} = A_{n,l}·z_n + B_{n,l}·c
                            let mut next_delta = work_delta.mul_complex64(node.a); // A_{n,l}·z_n
                            if !is_julia {
                                next_delta = next_delta.add(dc.mul_complex64(node.b));
                                // + B_{n,l}·c
                            }
                            delta = next_delta;
                        }
                        // Skip l = 2^level iterations: z_{n+l} has been computed
                        n += 1u32 << level;
                        stepped = true;
                        bla_applied = true;
                        steps_bla += 1; // C++: steps_bla++ après chaque pas BLA
                                        // Update BLA level hint for next iteration
                        last_conf_bla_level = level;
                        // Mettre à jour les caches après application BLA
                        delta_approx_cached = delta.to_complex64_approx();
                        delta_norm_sqr_cached = delta.norm_sqr_approx();

                        // Rebasing post-BLA avec hysteresis via should_rebase().
                        if n < effective_len && (rebase_stride == 1 || (n % rebase_stride) == 0) {
                            let z_ref_check = ref_orbit.get_z_ref_f64(n).unwrap_or_else(|| {
                                ref_orbit.z_ref_f64[ref_orbit.z_ref_f64.len().saturating_sub(1)]
                            });
                            let z_curr_check = z_ref_check + delta_approx_cached;
                            let z_curr_norm_sqr_check = z_curr_check.norm_sqr();
                            let z_ref_norm_sqr_check = z_ref_check.norm_sqr();

                            if should_rebase(
                                z_curr_norm_sqr_check,
                                delta_norm_sqr_cached,
                                z_ref_norm_sqr_check,
                            ) {
                                delta = ComplexExp::from_complex64(z_curr_check);
                                delta_approx_cached = delta.to_complex64_approx();
                                delta_norm_sqr_cached = delta.norm_sqr_approx();

                                if let Some(ref mut phase) = current_phase {
                                    if let Some(refs) = hybrid_refs {
                                        if refs.cycle_period > 0 {
                                            **phase = (**phase + n) % refs.cycle_period;
                                            phase_changed = true;
                                        }
                                    }
                                }
                                n = 0;
                                last_nc_bla_level = if bla_table.nc_num_levels() > 0 {
                                    bla_table.nc_num_levels() - 1
                                } else {
                                    0
                                };
                                last_conf_bla_level = if bla_table.num_levels() > 0 {
                                    bla_table.num_levels() - 1
                                } else {
                                    0
                                };
                            }
                        }
                        break; // Found a BLA step, continue nested loop to try another
                    }
                }
            }

            // If no BLA step was found, exit the nested loop
            if !stepped {
                break;
            }
        }

        // If no BLA was applied, do perturbation iteration(s)
        if !bla_applied {
            // Fast f64 batch path: processes up to 256 iterations using pure f64
            // arithmetic, avoiding ComplexExp overhead. Now supports Mandelbrot, Julia,
            // Burning Ship, Tricorn, and Multibrot (inspired by rust-fractal-core).
            if can_use_fast_f64 {
                let batch_result = if is_burning_ship {
                    fast_burning_ship_batch_f64(
                        ref_orbit,
                        &mut n,
                        &mut delta,
                        dc_f64,
                        bailout_sqr,
                        glitch_tolerance_sqr,
                        max_iter,
                        &mut suspect,
                        &mut iters_ptb,
                    )
                } else if is_tricorn {
                    fast_tricorn_batch_f64(
                        ref_orbit,
                        &mut n,
                        &mut delta,
                        dc_f64,
                        bailout_sqr,
                        glitch_tolerance_sqr,
                        max_iter,
                        &mut suspect,
                        &mut iters_ptb,
                    )
                } else if is_multibrot {
                    fast_multibrot_batch_f64(
                        ref_orbit,
                        &mut n,
                        &mut delta,
                        dc_f64,
                        bailout_sqr,
                        glitch_tolerance_sqr,
                        max_iter,
                        multibrot_power as usize,
                        &pascal,
                        &mut suspect,
                        &mut iters_ptb,
                    )
                } else {
                    if is_julia {
                        fast_mandelbrot_batch_f64::<true>(
                            ref_orbit,
                            &mut n,
                            &mut delta,
                            dc_f64,
                            bailout_sqr,
                            glitch_tolerance_sqr,
                            max_iter,
                            effective_len,
                            &mut suspect,
                            &mut iters_ptb,
                        )
                    } else {
                        fast_mandelbrot_batch_f64::<false>(
                            ref_orbit,
                            &mut n,
                            &mut delta,
                            dc_f64,
                            bailout_sqr,
                            glitch_tolerance_sqr,
                            max_iter,
                            effective_len,
                            &mut suspect,
                            &mut iters_ptb,
                        )
                    }
                };
                match batch_result {
                    BatchResult::Escaped { iteration, z_final } => {
                        return DeltaResult {
                            iteration,
                            z_final,
                            glitched: false,
                            suspect,
                            error_bound: 0.0,
                            distance: f64::INFINITY,
                            is_interior: false,
                            phase_changed,
                            smooth_iteration: compute_smooth_iteration(
                                iteration,
                                z_final,
                                params.bailout,
                                smooth_power,
                            ),
                        };
                    }
                    BatchResult::Glitched { iteration, z_final } => {
                        return DeltaResult {
                            iteration,
                            z_final,
                            glitched: true,
                            suspect,
                            error_bound: 0.0,
                            distance: f64::INFINITY,
                            is_interior: false,
                            phase_changed,
                            smooth_iteration: 0.0,
                        };
                    }
                    BatchResult::Continue => {
                        // Batch completed normally, update caches
                        // and fall through to rebasing/bailout/glitch checks below
                        delta_approx_cached = delta.to_complex64_approx();
                        delta_norm_sqr_cached = delta.norm_sqr_approx();
                    }
                    BatchResult::NeedRebase { z_curr } => {
                        // Rebasing: replace delta with z_curr and reset n to 0
                        delta = ComplexExp::from_complex64(z_curr);
                        delta_approx_cached = z_curr;
                        delta_norm_sqr_cached = z_curr.norm_sqr();
                        // Hybrid BLA: change phase on rebasing
                        if let Some(ref mut phase) = current_phase {
                            if let Some(refs) = hybrid_refs {
                                if refs.cycle_period > 0 {
                                    **phase = (**phase + n) % refs.cycle_period;
                                    phase_changed = true;
                                }
                            }
                        }
                        n = 0;
                        // Reset BLA level hints after rebase
                        last_nc_bla_level = if bla_table.nc_num_levels() > 0 {
                            bla_table.nc_num_levels() - 1
                        } else {
                            0
                        };
                        last_conf_bla_level = if bla_table.num_levels() > 0 {
                            bla_table.num_levels() - 1
                        } else {
                            0
                        };
                        continue 'outer;
                    }
                }
            } else {
                // Single-step paths for non-standard fractal types
                let z_ref = ref_orbit.get_z_ref_f64(n).unwrap_or_else(|| {
                    ref_orbit.z_ref_f64[ref_orbit.z_ref_f64.len().saturating_sub(1)]
                });

                if is_burning_ship {
                    let delta_approx = delta_approx_cached;
                    let z_curr = z_ref + delta_approx;

                    let ref_sign_re = if z_ref.re >= 0.0 { 1.0 } else { -1.0 };
                    let ref_sign_im = if z_ref.im >= 0.0 { 1.0 } else { -1.0 };
                    let curr_sign_re = if z_curr.re >= 0.0 { 1.0 } else { -1.0 };
                    let curr_sign_im = if z_curr.im >= 0.0 { 1.0 } else { -1.0 };

                    let quadrant_stable =
                        ref_sign_re == curr_sign_re && ref_sign_im == curr_sign_im;

                    if quadrant_stable {
                        let delta_diffabs_re = diffabs(z_ref.re, delta_approx.re);
                        let delta_diffabs_im = diffabs(z_ref.im, delta_approx.im);
                        let delta_diffabs = ComplexExp::from_complex64(Complex64::new(
                            delta_diffabs_re,
                            delta_diffabs_im,
                        ));
                        let z_abs = Complex64::new(z_ref.re.abs(), z_ref.im.abs());
                        let linear = delta_diffabs.mul_complex64(z_abs * 2.0);
                        let nonlinear = delta_diffabs.mul(delta_diffabs);
                        delta = linear.add(nonlinear).add(dc);
                    } else {
                        let re = z_curr.re.abs();
                        let im = z_curr.im.abs();
                        let mut z_temp = Complex64::new(re, im);
                        z_temp = z_temp * z_temp;
                        let c_pixel = ref_orbit.cref + dc_f64;
                        let z_next = z_temp + c_pixel;
                        let next_index = n + 1;
                        let z_ref_next = match ref_orbit.get_z_ref_f64(next_index) {
                            Some(z) => z,
                            None => break,
                        };
                        delta = ComplexExp::from_complex64(z_next - z_ref_next);
                    }
                    n += 1;
                } else if is_multibrot {
                    let d = multibrot_power;
                    let z_norm = z_ref.norm();
                    if z_norm > 1e-15 {
                        let a = z_ref.powf(d - 1.0) * d;
                        let linear = delta.mul_complex64(a);
                        let c_coeff = d * (d - 1.0) / 2.0;
                        let c = z_ref.powf(d - 2.0) * c_coeff;
                        let nonlinear = delta.mul(delta).mul_complex64(c);
                        delta = linear.add(nonlinear).add(dc);
                    } else {
                        delta = dc;
                    }
                    n += 1;
                } else if is_tricorn {
                    let coeffs = crate::fractal::perturbation::nonconformal::compute_tricorn_bla_coefficients(z_ref);
                    let delta_vec = (delta_approx_cached.re, delta_approx_cached.im);
                    let linear_vec = coeffs.a.mul_vector(delta_vec.0, delta_vec.1);
                    let delta_conj_sq_re = delta_vec.0 * delta_vec.0 - delta_vec.1 * delta_vec.1;
                    let delta_conj_sq_im = -2.0 * delta_vec.0 * delta_vec.1;
                    let dc_vec = (dc_f64.re, dc_f64.im);
                    let dc_term_vec = coeffs.b.mul_vector(dc_vec.0, dc_vec.1);
                    let next_vec = (
                        linear_vec.0 + delta_conj_sq_re + dc_term_vec.0,
                        linear_vec.1 + delta_conj_sq_im + dc_term_vec.1,
                    );
                    delta = ComplexExp::from_complex64(Complex64::new(next_vec.0, next_vec.1));
                    n += 1;
                } else if use_high_precision {
                    let z_ref_hp = ref_orbit.get_z_ref(n).unwrap_or_else(|| {
                        ref_orbit.z_ref[ref_orbit.z_ref.len().saturating_sub(1)]
                    });
                    let z_ref_2 = ComplexExp {
                        re: crate::fractal::perturbation::types::FloatExp::new(
                            z_ref_hp.re.mantissa * 2.0,
                            z_ref_hp.re.exponent,
                        ),
                        im: crate::fractal::perturbation::types::FloatExp::new(
                            z_ref_hp.im.mantissa * 2.0,
                            z_ref_hp.im.exponent,
                        ),
                    };
                    let linear = delta.mul(z_ref_2);
                    let nonlinear = delta.mul(delta);
                    delta = if is_julia {
                        linear.add(nonlinear)
                    } else {
                        linear.add(nonlinear).add(dc)
                    };
                    n += 1;
                } else {
                    // Fallback single-step (should rarely be reached for Mandelbrot/Julia
                    // since can_use_fast_f64 would be true)
                    let z_ref_2 = Complex64::new(z_ref.re * 2.0, z_ref.im * 2.0);
                    let linear = delta.mul_complex64(z_ref_2);
                    let nonlinear = delta.mul(delta);
                    delta = if is_julia {
                        linear.add(nonlinear)
                    } else {
                        linear.add(nonlinear).add(dc)
                    };
                    n += 1;
                }
                // Periodic reduce() to re-normalize mantissa and prevent gradual precision
                // loss during long iteration sequences. Inspired by rust-fractal-core which
                // calls reduce() every ~250 iterations to keep mantissas well-conditioned.
                if iters_ptb % 250 == 0 {
                    delta.reduce();
                }
                // Update caches after single-step perturbation
                delta_approx_cached = delta.to_complex64_approx();
                delta_norm_sqr_cached = delta.norm_sqr_approx();
                iters_ptb += 1;
            } // close else (single-step paths)
        }

        // Check rebasing after perturbation iteration
        // Note: Rebasing is also checked at the start of the BLA loop, but we check again here
        // after a perturbation step to ensure we catch all rebasing opportunities
        // For high-precision path, use ComplexExp for z_curr calculation
        let (z_curr, z_ref_norm_sqr) =
            if use_high_precision && !is_burning_ship && !is_multibrot && !is_tricorn {
                let z_ref_hp = ref_orbit
                    .get_z_ref(n)
                    .unwrap_or_else(|| ref_orbit.z_ref[ref_orbit.z_ref.len().saturating_sub(1)]);
                let z_curr_hp = z_ref_hp.add(delta);
                let z_curr = z_curr_hp.to_complex64_approx();
                let z_ref_norm = z_ref_hp.norm_sqr_approx();
                (z_curr, z_ref_norm)
            } else {
                let z_ref = ref_orbit.get_z_ref_f64(n).unwrap_or_else(|| {
                    ref_orbit.z_ref_f64[ref_orbit.z_ref_f64.len().saturating_sub(1)]
                });
                // Utiliser le cache de delta_approx (optimisation 1)
                let z_curr = z_ref + delta_approx_cached;
                (z_curr, z_ref.norm_sqr())
            };

        // ====================================================================================
        // Check for rebasing opportunities after each BLA application or perturbation step
        // ====================================================================================
        //
        // Rebasing to avoid glitches: when |Z_m + z_n| < |z_n|, replace z_n with Z_m + z_n
        // and reset the reference iteration count m to 0.
        //
        // This check is performed after each BLA application or perturbation iteration step
        // as specified in the BLA Table Lookup algorithm.
        //
        // Implémentation:
        // - z_curr = Z_m + z_n (où Z_m = z_ref[n] et z_n = delta)
        //   Note: Dans le code, m et n sont représentés par la même variable n (m = n toujours)
        // - Condition: |z_curr| < |delta| (équivalent à |Z_m + z_n| < |z_n|)
        // - Si la condition est vraie:
        //   * delta ← z_curr (replace z_n with Z_m + z_n)
        //   * n ← 0 (reset m to 0, car m = n dans notre implémentation)
        let z_curr_norm_sqr = z_curr.norm_sqr();
        // Recalculer delta_norm_sqr pour la vérification de rebasing
        let delta_norm_sqr_check = delta.norm_sqr_approx();

        // Improved rebasing check inspired by rust-fractal-core:
        // Use should_rebase() which adds hysteresis to prevent oscillating rebases
        // and avoids rebasing near reference orbit zeros.
        if should_rebase(z_curr_norm_sqr, delta_norm_sqr_check, z_ref_norm_sqr) {
            // Rebasing: replace z_n with Z_m + z_n and reset m to 0
            delta = ComplexExp::from_complex64(z_curr); // replace z_n with Z_m + z_n

            // Hybrid BLA: change phase on rebasing: phase = (phase + n) % cycle_period
            // This must be done for all rebasing, not just in the BLA loop
            if let Some(ref mut phase) = current_phase {
                if let Some(refs) = hybrid_refs {
                    if refs.cycle_period > 0 {
                        **phase = (**phase + n) % refs.cycle_period;
                        phase_changed = true;
                    }
                }
            }
            n = 0; // reset m to 0 (car m = n)
                   // Reset BLA level hints after rebase
            last_nc_bla_level = if bla_table.nc_num_levels() > 0 {
                bla_table.nc_num_levels() - 1
            } else {
                0
            };
            last_conf_bla_level = if bla_table.num_levels() > 0 {
                bla_table.num_levels() - 1
            } else {
                0
            };
            continue;
        }

        if !z_curr.re.is_finite() || !z_curr.im.is_finite() {
            return DeltaResult {
                iteration: n,
                z_final: z_curr,
                glitched: true,
                suspect,
                error_bound: 0.0,
                distance: f64::INFINITY,
                is_interior: false,
                phase_changed,
                smooth_iteration: 0.0,
            };
        }
        if z_curr.norm_sqr() > bailout_sqr {
            return DeltaResult {
                iteration: n,
                z_final: z_curr,
                glitched: false,
                suspect,
                error_bound: 0.0,
                distance: f64::INFINITY, // Distance estimation not computed for escaped points
                is_interior: false,
                phase_changed,
                smooth_iteration: compute_smooth_iteration(n, z_curr, params.bailout, smooth_power),
            };
        }

        // Pauldelbrot glitch criterion: |δ|² > G² · |Z_ref|²
        // Use max(|Z_ref|², 1e-6) instead of |Z_ref|² + 1.0 for proper scaling.
        // The +1.0 made detection too lenient when |Z_ref| < 1.
        let glitch_scale = z_ref_norm_sqr.max(1e-6);
        if !delta_norm_sqr_check.is_finite()
            || delta_norm_sqr_check > glitch_tolerance_sqr * glitch_scale
        {
            return DeltaResult {
                iteration: n,
                z_final: z_curr,
                glitched: true,
                suspect,
                error_bound: 0.0,
                distance: f64::INFINITY,
                is_interior: false,
                phase_changed,
                smooth_iteration: 0.0,
            };
        }
    }

    let effective_len = ref_orbit.effective_len() as u32;
    let final_index = n.min(effective_len.saturating_sub(1));
    let z_curr = if use_high_precision && !is_burning_ship && !is_multibrot && !is_tricorn {
        let z_ref_hp = ref_orbit
            .get_z_ref(final_index)
            .unwrap_or_else(|| ref_orbit.z_ref[ref_orbit.z_ref.len().saturating_sub(1)]);
        z_ref_hp.add(delta).to_complex64_approx()
    } else {
        let z_ref = ref_orbit
            .get_z_ref_f64(final_index)
            .unwrap_or_else(|| ref_orbit.z_ref_f64[ref_orbit.z_ref_f64.len().saturating_sub(1)]);
        z_ref + delta.to_complex64_approx()
    };
    // If the loop exited because we ran out of reference orbit (rather than hitting
    // the user's iteration cap), the pixel's true iteration count is unknown: all such
    // pixels would otherwise inherit z_ref[effective_len-1] + delta, producing identical
    // (iter, z) for an entire cluster. Mark as glitched so the downstream recovery
    // (secondary references / per-pixel GMP fallback) resolves them correctly.
    // See quality preset mandelbrot-e30 regression: centers outside the M-set produce
    // short non-periodic reference orbits that terminate before many surrounding pixels.
    let ref_exhausted = effective_len.saturating_sub(1) < params.iteration_max
        && n >= effective_len.saturating_sub(1);
    DeltaResult {
        iteration: final_index,
        z_final: z_curr,
        glitched: ref_exhausted,
        suspect,
        error_bound: 0.0,
        distance: f64::INFINITY, // Distance estimation not computed by default
        is_interior: false,      // Interior detection not computed by default
        phase_changed,
        smooth_iteration: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::definitions::default_params_for_type;
    use crate::fractal::{FractalParams, FractalType};

    /// Une borne qui chevauche le rayon d'évasion rend le compte INDÉTERMINÉ,
    /// même loin de l'emballement (wfs_mb exp : 2 pixels faux à borne finie).
    #[test]
    fn exit_undetermined_when_bound_straddles_bailout() {
        let flag = |e: f32, z: f64, c: f64, shape| {
            exit_undetermined(e, Complex64::new(z, 0.0), Complex64::new(c, 0.0), 25.0, shape).is_infinite()
        };
        let sq = PhaseShape::SQUARE;
        // Évadé de justesse, borne 2 ; franchement, borne 0,2 (× 4 < 1).
        assert!(flag(2.0, 26.0, 0.0, sq));
        assert!(!flag(0.2, 26.0, 0.0, sq));
        // Non évadé mais tout près ; borne déjà infinie.
        assert!(flag(0.5, 24.8, 0.0, sq));
        assert!(flag(f32::INFINITY, 100.0, 0.0, sq));
        // Pas PRÉCÉDENT juste sous le cercle : |z_{n−1}| = 24,999, erreur E / 2|z_{n−1}|.
        let z = 24.999f64 * 24.999 + 0.5;
        assert!(flag(0.02, z, 0.5, sq));
        assert!(!flag(0.002, z, 0.5, sq));
        // Même chose au degré 3.
        let cube = PhaseShape { degree: 3, scale: 1.0, products: 2 };
        let z = 24.999f64.powi(3) + 0.5;
        assert!(flag(1.0, z, 0.5, cube));
        assert!(!flag(0.1, z, 0.5, cube));
    }

    #[test]
    fn diffabs_stable_computation() {
        // When c >= 0 and c + d >= 0: result = d
        assert_eq!(diffabs(5.0, 1.0), 1.0);
        // When c >= 0 and c + d < 0: result = -(2c + d)
        assert_eq!(diffabs(1.0, -3.0), -(-1.0)); // |1-3|-|1| = 2-1 = 1, but diffabs gives -(2+(-3))=1
        assert_eq!(diffabs(1.0, -3.0), 1.0);
        // When c < 0 and c + d > 0: result = 2c + d
        assert_eq!(diffabs(-1.0, 3.0), 1.0); // |-1+3|-|-1| = 2-1 = 1
                                             // When c < 0 and c + d <= 0: result = -d
        assert_eq!(diffabs(-5.0, 1.0), -1.0); // |-5+1|-|-5| = 4-5 = -1
    }

    #[test]
    fn pascal_coefficients_power_2() {
        let pascal = generate_pascal_coefficients(2);
        assert_eq!(pascal.len(), 3);
        assert!((pascal[0] - 1.0).abs() < 1e-12);
        assert!((pascal[1] - 2.0).abs() < 1e-12);
        assert!((pascal[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn pascal_coefficients_power_3() {
        let pascal = generate_pascal_coefficients(3);
        assert_eq!(pascal.len(), 4);
        assert!((pascal[0] - 1.0).abs() < 1e-12); // C(3,0) = 1
        assert!((pascal[1] - 3.0).abs() < 1e-12); // C(3,1) = 3
        assert!((pascal[2] - 3.0).abs() < 1e-12); // C(3,2) = 3
        assert!((pascal[3] - 1.0).abs() < 1e-12); // C(3,3) = 1
    }

    #[test]
    fn pascal_coefficients_power_4() {
        let pascal = generate_pascal_coefficients(4);
        assert_eq!(pascal.len(), 5);
        assert!((pascal[0] - 1.0).abs() < 1e-12);
        assert!((pascal[1] - 4.0).abs() < 1e-12);
        assert!((pascal[2] - 6.0).abs() < 1e-12);
        assert!((pascal[3] - 4.0).abs() < 1e-12);
        assert!((pascal[4] - 1.0).abs() < 1e-12);
    }

    /// Pas par pixel mesurés sur le corpus : le modèle désigne la boucle qui
    /// gagne au chronomètre.
    #[test]
    fn step_model_picks_the_measured_winner() {
        use crate::fractal::bytecode::reliability::StepCount;
        let n = |direct, jumps| StepCount { direct, jumps };
        // LA gagne : flake, glitch_test_5, mitosis, test3.
        for (la, bla) in [((769, 55), (1042, 217)), ((118, 30), (684, 127)), ((364, 29), (485, 127)), ((637, 48), (841, 199))] {
            assert!(super::cheaper_by_steps(n(la.0, la.1), n(bla.0, bla.1)));
        }
        // La BLA gagne : dinosaur_fossils, leaded_glass, peanuts, test.
        for (la, bla) in [((746, 6), (656, 45)), ((5255, 29), (5454, 170)), ((2087, 39), (1643, 131)), ((209, 0), (209, 0))] {
            assert!(!super::cheaper_by_steps(n(la.0, la.1), n(bla.0, bla.1)));
        }
    }

    // Verrou G4 σ₁(K) : le rayon de validité BLA (max |δc| image) est étiré
    // par un K non-conforme. Sans transform / rotation pure → INCHANGÉ
    // (σ₁ = 1.0 exact, bit-identique aux goldens rotated) ; K skewé det=1 →
    // × σ₁ (sinon rayons sur-permissifs → over-skip).
    #[test]
    fn bla_c_norm_scales_with_sigma1_of_skewed_k() {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        params.span_x = 4e-5;
        params.span_y = 4e-5;
        let base = super::bla_c_norm(&params);
        assert!(base > 0.0);
        // Rotation pure : σ₁ = 1 exact → c_norm bit-identique.
        params.rotation = 33.0;
        assert_eq!(super::bla_c_norm(&params), base);
        // K skewé diag(2, 1/2) : c_norm exactement doublé.
        params.transform_k = Some([2.0, 0.0, 0.0, 0.5]);
        assert_eq!(super::bla_c_norm(&params), base * 2.0);
    }

    // Verrou perf (2026-07-11) : la table BLA FloatExp (`bla_exp`) n'est LUE que
    // par le path pixel exp (`use_exp_path`, `pixel_size < pixel_size_exp_threshold()`
    // = 1e-280). Aux zooms f64 (~1e13 … 1e280) le pixel loop lit `tables` et
    // JAMAIS `bla_exp` → la construire (build FloatExp O(M) sur toute l'orbite,
    // ~10× le build f64) était du poids mort (glitch_test_2 250 k iters : 0.14 s
    // gaspillés, ratio F3 2.74→1.89). On gate le build sur la même condition que
    // son unique consommateur. Ces tests verrouillent : None en f64, Some en exp.
    fn build_entry_for(params: &FractalParams) -> std::sync::Arc<BlaUnifiedCacheEntry> {
        let cache = crate::fractal::perturbation::orbit::compute_reference_orbit_cached(
            params, None, None, None, false,
        )
        .expect("orbite référence");
        let formula = crate::fractal::bytecode::compile_formula(
            params.fractal_type,
            params.formula.multibrot_power,
        )
        .expect("formule compilable");
        let pixel_size = crate::fractal::perturbation::effective_pixel_size(params);
        let diag_px = ((params.width as f64).powi(2) + (params.height as f64).powi(2)).sqrt();
        let c_norm = pixel_size * diag_px;
        // Appel DIRECT (pas via le cache global) → pas d'interférence entre tests.
        build_bla_entry(
            params,
            &cache.orbit,
            c_norm,
            super::orbit_identity(&cache.orbit),
            &formula,
        )
        .expect("entrée BLA")
    }

    /// Table demandée par des workers rayon sans préconstruction : le build est
    /// lui-même parallèle, un worker qui le tiendrait sous un verrou volerait un
    /// pixel redemandant ce verrou et tout le pool s'endormirait (blocage de la
    /// sonde d'itérations sur seahorse 1e7, ~5 % des lancements).
    #[test]
    fn parallel_bla_requests_never_deadlock() {
        use rayon::prelude::*;
        let mut params = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        params.center_x = -0.743643887037158704752191506114774;
        params.center_y = 0.131825904205311970493132056385139;
        params.span_x = 1e-7;
        params.span_y = 1e-7;
        params.iteration_max = 1000;
        params.engine.algorithm_mode = crate::fractal::AlgorithmMode::Perturbation;
        let mut cache = crate::fractal::perturbation::orbit::compute_reference_orbit_cached(
            &params, None, None, None, false,
        )
        .expect("orbite référence");
        // Orbite rallongée artificiellement au-delà du seuil de build parallèle.
        let orbit = &mut std::sync::Arc::get_mut(&mut cache).expect("cache non partagé").orbit;
        let z = orbit.z_ref_f64.clone();
        orbit.z_ref_f64 = z.iter().copied().cycle().take(150_000).collect();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
            for round in 0..40 {
                // Nouvelle clé à chaque tour : personne n'a la table.
                let c_norm = 1e-7 * (1.0 + round as f64);
                let ok = pool.install(|| {
                    (0..256).into_par_iter().all(|_| {
                        super::get_or_build_bla_entry(&params, &cache.orbit, c_norm, None).is_some()
                    })
                });
                assert!(ok);
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(40)).expect("pool rayon bloqué");
    }

    /// Verrou de la clé du cache BLA : l'ADRESSE de l'orbite ne suffit pas.
    /// (1) Même adresse, même longueur, contenu différent — une orbite libérée
    /// puis une autre réallouée au même endroit — ne doit PAS retrouver la
    /// table de l'ancienne. (2) Même orbite, vue plus large (`c_norm` plus
    /// grand) : les rayons de merge bâtis pour l'ancien |δc| seraient
    /// sur-permissifs → l'entrée ne correspond plus.
    #[test]
    fn bla_cache_key_follows_orbit_content_and_view_radius() {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        params.center_x = -0.75;
        params.center_y = 0.1;
        params.span_x = 1e-6;
        params.span_y = 1e-6;
        params.iteration_max = 400;
        params.engine.algorithm_mode = crate::fractal::AlgorithmMode::Perturbation;
        let mut cache = crate::fractal::perturbation::orbit::compute_reference_orbit_cached(
            &params, None, None, None, false,
        )
        .expect("orbite référence");
        let formula = crate::fractal::bytecode::formula_for_params(&params).expect("formule");
        let c_norm = super::bla_c_norm(&params);
        let id = super::orbit_identity(&cache.orbit);
        let entry =
            build_bla_entry(&params, &cache.orbit, c_norm, id, &formula).expect("entrée BLA");
        assert!(entry.matches(&id, c_norm, &params));

        // (2) vue élargie sur la même orbite.
        assert!(!entry.matches(&id, c_norm * 1.05, &params));

        // (3) même orbite primaire, formule hybride : `[M,M]` ne doit pas
        // retrouver l'entrée de `[M]` (ni l'inverse).
        let mut hybrid = params.clone();
        hybrid.formula.hybrid_phases =
            Some(vec![FractalType::Mandelbrot, FractalType::Mandelbrot]);
        assert!(!entry.matches(&id, c_norm, &hybrid));
        let mut opcodes = params.clone();
        opcodes.formula.hybrid_opcodes = Some("sqr rot{30} add".to_owned());
        assert!(!entry.matches(&id, c_norm, &opcodes));
        assert_ne!(super::hybrid_formula_key(&hybrid), super::hybrid_formula_key(&opcodes));
        assert_eq!(super::hybrid_formula_key(&params), 0);

        // (1) même tampon (ptr + len inchangés), dernière valeur modifiée.
        let orbit = std::sync::Arc::get_mut(&mut cache).expect("cache non partagé");
        let last = orbit.orbit.z_ref_f64.len() - 1;
        orbit.orbit.z_ref_f64[last].re += 1e-9;
        let id_aba = super::orbit_identity(&orbit.orbit);
        assert_eq!((id.ptr, id.len), (id_aba.ptr, id_aba.len), "même tampon");
        assert_ne!(id, id_aba, "l'empreinte de contenu doit distinguer");
        assert!(!entry.matches(&id_aba, c_norm, &params));
    }

    #[test]
    fn bla_exp_skipped_on_f64_path() {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        params.center_x = -0.5; // intérieur cardioïde → orbite bornée (≫2 nœuds)
        params.center_y = 0.0;
        params.span_x = 4e-5; // pixel_size ~6e-7 ≫ 1e-280 → path pixel f64
        params.span_y = 4e-5;
        params.iteration_max = 3000;
        let entry = build_entry_for(&params);
        assert!(
            entry.bla_exp.is_none(),
            "bla_exp ne doit PAS être construite sur le path f64 (poids mort, jamais lue)"
        );
    }

    #[test]
    fn bla_exp_built_on_exp_path() {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        params.center_x = -0.5;
        params.center_y = 0.0;
        // Spans HP < 1e-280 → pixel_size ~1.6e-302 → path pixel exp (lit bla_exp).
        params.center_x_hp = Some("-0.5".to_string());
        params.center_y_hp = Some("0.0".to_string());
        params.span_x_hp = Some("1e-300".to_string());
        params.span_y_hp = Some("1e-300".to_string());
        // À ce zoom le span f64 underflow à 0 → `effective_pixel_size` retombe
        // sur les spans HP (~1.6e-302 < 1e-280) et le path pixel exp est pris.
        params.span_x = 0.0;
        params.span_y = 0.0;
        params.iteration_max = 300;
        let entry = build_entry_for(&params);
        assert!(
            entry.bla_exp.is_some(),
            "bla_exp DOIT être construite quand le path exp la consommera"
        );
    }
}
