//! Wisdom auto-dispatch — sélection automatique de l'algorithme et du **tier
//! numérique** (f64 / ComplexExp / double-double) à partir des paramètres de
//! frame, sur le modèle du `wisdom_lookup` de Fraktaler-3 (`wisdom.cc:240`).
//!
//! # Modèle F3
//!
//! F3 filtre les types numériques par **viabilité** (statique) puis choisit le
//! plus rapide (mesuré). Un type de mantisse `M` bits et d'exposant `E` bits est
//! viable si :
//!
//! - `required_exponent + 16 < 2^E / 2` — la plage d'exposant couvre le zoom ;
//! - `required_precision < M` — la mantisse couvre la précision pixel.
//!
//! où (`render.cc:219`) `pixel_spacing = 4 / (zoom·height)`, et
//! `required_precision = max(|offset|/pixel_spacing, hypot(w,h))`. Pour un rendu
//! **centré** (notre cas : l'orbite référence EST le centre de vue) l'offset est
//! ~0, donc `required_precision ≈ log2(hypot(w,h))` — une dizaine de bits. La
//! conséquence, capitale, est que **la mantisse f64 (53 b) suffit toujours pour
//! une frame centrée** : F3 n'escalade que sur l'**exposant** (profondeur de
//! zoom), jamais sur la mantisse. C'est exactement ce que fait fractall.
//!
//! # Ce que ce module centralise
//!
//! Auparavant la sélection de tier était dupliquée (`bytecode_path_label` ET
//! `try_bytecode_unified_path`, `delta.rs`). Ce module en est désormais la
//! **source unique** ([`number_tier`], [`dd_requested`], [`wants_exp`]) et
//! calcule le [`WisdomPlan`] inspectable (exposant/précision requis, tier,
//! précision GMP de l'orbite) pour le log `[WISDOM]` (env `FRACTALL_WISDOM=1`).
//!
//! # Ce que ce module ne fait PAS (encore)
//!
//! Le tier **dd (~106 b, « float128 »)** reste piloté à la demande
//! (`params.use_dd_tier` / `--dd-tier`). La viabilité F3 ne le réclame jamais
//! pour une frame centrée (mantisse requise ~11 b) : le besoin dd vient d'une
//! **sensibilité/conditionnement par pixel** (amplification de Lyapunov sur des
//! spirales, cf. e13/e30/e50, TODO G3) qu'aucun détecteur cheap fiable ne capte
//! aujourd'hui (le proxy `cbits` a été réfuté sur données). L'auto-firing du dd
//! est donc explicitement hors périmètre ; ce module fournit le point d'accroche
//! (`required_precision` vs `tier.mantissa_bits()`) pour le brancher plus tard.

use std::sync::OnceLock;

// Décisions « expérience utilisateur » du sage (navigation GUI, itérations
// automatiques) : modules voisins, exposés ici pour que `wisdom` reste le
// point d'entrée unique des choix automatiques.
pub use crate::fractal::wisdom_iter::{
    assess_iterations, auto_iterations, auto_iterations_applicable, auto_iterations_with,
    predicted_change, starting_iterations, AutoIterError, AutoIterOptions, AutoIterResult,
    IterationAdvice, IterationStats, IterationVerdict,
};

use crate::fractal::bytecode::harmonic_mla::{harmonic_variant, HarmonicVariant};
use crate::fractal::perturbation::compress::compress_enabled;
use crate::fractal::perturbation::delta::pixel_size_exp_threshold;
use crate::fractal::perturbation::{
    compute_perturbation_precision_bits, effective_pixel_size, log2_zoom,
};
use crate::fractal::types::{FractalParams, FractalType, PlaneTransform};
use crate::fractal::view::f64_pixel_grid_collapses;
use crate::render::escape_time::{should_use_gmp_reference, should_use_perturbation};
use crate::render::output::{required_channels, ChannelRequirements};

/// Entrées de mapping pixel → plan complexe communes à tous les backends.
/// Les recopier depuis `FractalParams` dans chaque boucle a déjà fait perdre K
/// et le jitter aux fallbacks GMP ; le plan devient leur source unique.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingPlan {
    pub transform: Option<(f64, f64, f64, f64)>,
    pub aa_uniform: [f64; 2],
    pub aa_jitter: Option<(u64, f64)>,
}

pub fn sampling_plan(params: &FractalParams) -> SamplingPlan {
    SamplingPlan {
        transform: params.transform_matrix(),
        aa_uniform: params.sampling.aa_subpixel_offset,
        aa_jitter: params.sampling.aa_jitter,
    }
}

/// Algorithme de rendu escape-time sélectionné pour la frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    /// f64 standard (zooms faibles, pas de perturbation).
    StandardF64,
    /// Perturbation + BLA (tier numérique dans [`WisdomPlan::tier`]).
    Perturbation,
    /// GMP complet par pixel (garde-fou / types non perturbés profonds).
    ReferenceGmp,
}

/// Device d'exécution du rendu. La sélection d'algorithme en dépend (le seuil
/// d'activation perturbation GPU f32 est ~1e5 vs ~1e12 CPU f64). Aujourd'hui le
/// device est un INPUT (le caller `--gpu`/GUI choisit) ; l'auto-sélection par
/// benchmark machine est le jalon G9.5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu,
}

/// Variantes d'accélération du path perturbation CPU f64 — partie **statique**
/// (paramètres de frame + gates env) des prédicats de routage. Les conditions
/// dépendantes de l'orbite construite (réf compressée présente, `cycle_period`,
/// `phase_offset`, longueur) restent dans `delta.rs::{compressed_ref_route_
/// active, harmonic_route_active}`, qui composent CE prédicat — source unique,
/// pas de drift possible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Variants {
    /// Lecture de la référence via le décompresseur à waypoints
    /// (`FRACTALL_COMPRESS_REF=1`, G8.2 phase 2).
    pub compression: bool,
    /// Table Harmonic LA au lieu de la BLA mat2 (`FRACTALL_HARMONIC_LA`,
    /// prototype G8.2 — routage wisdom = jalon G9.3).
    pub harmonic: Option<HarmonicVariant>,
}

/// Tier numérique de la boucle pixel perturbation. Analogue du type numérique
/// choisi par `wisdom_lookup` de F3 (double → floatexp → float128).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumberTier {
    /// `Complex64` — 53 b mantisse, exposant f64 (~2^±1023). Le plus rapide.
    F64,
    /// `ComplexExp` — 53 b mantisse, exposant i32 (~2^±2^31). Deep zoom.
    Exp,
    /// `ComplexDDExp` double-double — ~106 b mantisse. Opt-in (sensibilité).
    Dd,
}

impl NumberTier {
    /// Label du path bytecode (aligné sur la sortie `[FRACTALL] path=…`).
    pub fn path_label(self) -> &'static str {
        match self {
            NumberTier::F64 => "bytecode_f64",
            NumberTier::Exp => "bytecode_exp",
            NumberTier::Dd => "bytecode_dd",
        }
    }

    /// Bits de mantisse effectifs du tier (viabilité F3 : `required_precision < M`).
    pub fn mantissa_bits(self) -> u32 {
        match self {
            NumberTier::F64 | NumberTier::Exp => 53,
            NumberTier::Dd => 106,
        }
    }
}

/// Plan complet inspectable pour une frame : algorithme + tier + les grandeurs
/// F3 qui les justifient. Produit par [`plan`] puis consommé par les frontières
/// CPU/GPU ; ses champs inspectables alimentent aussi diagnostics et statut GUI.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WisdomPlan {
    /// Device d'exécution (INPUT du plan aujourd'hui, cf. [`Device`]).
    pub device: Device,
    pub algorithm: Algorithm,
    /// Tier numérique perturbation, `None` si le path bytecode ne s'applique pas
    /// (type non compilable, multi-phase, `--no-bytecode`) ou hors perturbation.
    pub tier: Option<NumberTier>,
    /// Variantes d'accélération actives (partie statique, cf. [`Variants`]).
    pub variants: Variants,
    /// Débit effectif benché sur CETTE machine pour la technique du plan
    /// (iters/s, `fractall-cli --wisdom-bench`, G9.2). `None` si non mesuré —
    /// purement informatif aujourd'hui ; l'arbitrage device (G9.5) le
    /// consommera pour départager les techniques VIABLES, modèle F3
    /// `wisdom_lookup` (max vitesse).
    pub bench_iters_per_sec: Option<f64>,
    /// `pixel_spacing` effectif en espace-c (HP-aware ; peut être dénormal).
    pub pixel_size: f64,
    /// `~log2(zoom)` = exposant binaire requis (magnitude). `None` si dégénéré.
    pub required_exponent: Option<f64>,
    /// Mantisse requise F3 (frame centrée ≈ `log2(hypot(w,h))`).
    pub required_precision: u32,
    /// Précision GMP de l'orbite référence (`compute_perturbation_precision_bits`).
    pub reference_precision_bits: u32,
    /// Mapping pixel → c partagé par les chemins f64/exp/dd/GMP.
    pub sampling: SamplingPlan,
    /// Canaux que la colorisation demandera au backend choisi.
    pub required_channels: ChannelRequirements,
    /// Le dispatcher GPU sait produire la frame sans perdre de formule, de K
    /// dynamique, de tier ou de canal annexe.
    pub gpu_compatible: bool,
}

/// Le tier dd est-il **demandé** ? (`use_dd_tier` + Mandelbrot escape-time).
///
/// Prédicat statique partagé par [`number_tier`] et le dispatch d'exécution
/// (`try_bytecode_unified_path`). L'exécution effective exige EN PLUS que
/// l'orbite ait la référence dd calculée (`ReferenceOrbit::has_dd`) ; sinon on
/// retombe sur le split exp/f64 par `pixel_size`.
#[inline]
pub fn dd_requested(params: &FractalParams) -> bool {
    params.engine.use_dd_tier && dd_tier_applicable(params)
}

/// Le tier dd sait-il rendre cette formule ? Sa boucle et son orbite sont
/// `z² + c` codés en dur : Mandelbrot SEULEMENT, et pas une formule hybride
/// ou à opcodes — celles-ci portent `fractal_type == Mandelbrot` (convention
/// d'appel) sans être `z² + c`. Prédicat unique de TOUTE entrée dans le tier
/// dd (`--dd-tier`, escalade `[DD-ESCALATION]`, correction par pixel).
/// Trouvé par l'axe `truth` du harness (2026-11-06) : `--dd-tier` sur
/// `opcodes = "sqr rot{30} add"` rendait un Mandelbrot nu, 93 % de pixels
/// faux, sous le label `bytecode_dd`.
#[inline]
pub fn dd_tier_applicable(params: &FractalParams) -> bool {
    matches!(params.fractal_type, FractalType::Mandelbrot) && !params.is_hybrid_formula()
}

/// Faut-il le tier ComplexExp plutôt que f64 pour ce `pixel_size` ?
///
/// Seuil `pixel_size < 1e-280` (`PIXEL_SIZE_EXP_THRESHOLD`, override
/// `FRACTALL_EXP_THRESHOLD`). Correspond à la borne de **viabilité d'exposant**
/// F3 pour f64 : en deçà, `δ ~ pixel_size` devient sous-normal (< 2.2e-308) et
/// la mantisse f64 se dégrade (casse observée à safari 1e307). Empiriquement
/// plus conservateur que la borne théorique F3 (~2^1008 ≈ zoom 1e301) — on garde
/// le seuil calibré sur corpus.
#[inline]
pub fn wants_exp(pixel_size: f64) -> bool {
    pixel_size < pixel_size_exp_threshold()
}

/// Tier numérique du path bytecode pour cette frame, `None` si le path bytecode
/// ne s'applique pas (mêmes conditions que l'ancien `bytecode_path_label` :
/// `use_bytecode_engine`, formule compilable, single-phase, `pixel_size > 0`).
///
/// **Source unique** de la sélection de tier. Ordre (identique à F3
/// double→floatexp→float128, hoisté sur dd) : dd demandé > exp (deep) > f64.
pub fn number_tier(params: &FractalParams) -> Option<NumberTier> {
    if !params.engine.use_bytecode_engine {
        return None;
    }
    let formula =
        crate::fractal::bytecode::compile_formula(params.fractal_type, params.formula.multibrot_power)?;
    if formula.phases.len() != 1 {
        // Multi-phase pas encore porté sur le pixel_loop unifié.
        return None;
    }
    let pixel_size = effective_pixel_size(params);
    if pixel_size <= 0.0 {
        return None;
    }
    // Tier dd (~106 b) opt-in : couvre tout le range (le dd loop tourne sans
    // gating de zoom), donc hoisté avant le split exp/f64.
    if dd_requested(params) {
        return Some(NumberTier::Dd);
    }
    if wants_exp(pixel_size) {
        Some(NumberTier::Exp)
    } else {
        Some(NumberTier::F64)
    }
}

/// Mantisse requise F3-style pour une frame centrée : `ceil(log2(hypot(w,h)))`.
/// L'offset centre→réf est nul (l'orbite est construite au centre de vue), donc
/// le terme dominant est la diagonale image. Sert au log `[WISDOM]` et de point
/// d'accroche futur pour l'escalade dd (`required_precision > tier.mantissa`).
fn required_precision_bits(params: &FractalParams) -> u32 {
    let diag = ((params.width as f64).powi(2) + (params.height as f64).powi(2)).sqrt();
    if diag <= 1.0 {
        return 1;
    }
    diag.log2().ceil() as u32
}

/// La famille escape-time que le dispatcher unique route en perturbation.
/// Multibrot est volontairement exclu : `should_use_perturbation` l'accepte
/// mais le dispatcher CLI/GUI ne l'a jamais routé en perturbation (bytecode
/// f64/GMP, cf. table des types CLAUDE.md).
#[inline]
pub fn perturbation_family(t: FractalType) -> bool {
    matches!(
        t,
        FractalType::Mandelbrot
            | FractalType::Julia
            | FractalType::BurningShip
            | FractalType::Tricorn
    )
}

/// Sélectionne l'algorithme escape-time pour un device donné. **Source unique
/// consommée par les dispatchers** (G9.1) : `render/escape_time.rs` (CPU),
/// `GpuRenderer::render_dispatch` (GPU, seuil perturbation f32 ~1e5) et les
/// labels/passes GUI. Ordre Auto : perturbation d'abord, puis GMP, sinon f64.
/// Les types spéciaux (densité, vectoriel, Lyapunov…) ne passent pas par ici.
pub fn select_algorithm(params: &FractalParams, device: Device) -> Algorithm {
    use crate::fractal::types::AlgorithmMode;
    // G4 hybrides multi-phase. Perturbation multi-phase = pas-directs SANS BLA,
    // cyclant `phases[n % len]` + rebase F3 : f64 (`iterate_pixel_unified_multi_
    // phase`, jalon 3) OU ComplexExp (`iterate_pixel_unified_exp_multi_phase`,
    // jalon 4 — deep > 1e13). Viable dès que la perturbation l'est
    // (`should_use_perturbation`) ; le tier f64/exp est choisi par pixel dans
    // `try_bytecode_unified_path` (`wants_exp`). Hors zone perturbation :
    // StandardF64 (le noyau par lots cycle aussi les phases). GMP par pixel
    // seulement s'il est demandé (`iterate_formula_mpc`).
    if params.is_hybrid_formula() {
        if params.engine.algorithm_mode == crate::fractal::types::AlgorithmMode::ReferenceGmp {
            return Algorithm::ReferenceGmp;
        }
        // (Graine non nulle : même garde que plus bas — `Z[0] ≠ 0`.)
        if params.engine.algorithm_mode != crate::fractal::types::AlgorithmMode::StandardF64
            && should_use_perturbation(params, false)
            && params.seed.re == 0.0
            && params.seed.im == 0.0
        {
            return Algorithm::Perturbation;
        }
        return Algorithm::StandardF64;
    }
    if params.fractal_type == FractalType::Newton
        && params.engine.algorithm_mode == AlgorithmMode::Auto
    {
        // Newton utilise directement la coordonnée du pixel comme point de départ.
        // Le rendu MPC ne produit pas les canaux annexes du chemin scalaire.
        let scalar_channels = params.channels.enable_orbit_traps
            || params.channels.enable_distance_estimation
            || !required_channels(params).none();
        return if params.engine.use_gmp || (!scalar_channels
                && f64_pixel_grid_collapses(params)
                // Suivi : f64 tracé → dd → td → qd → GMP, ~×50 moins cher
                // que le GMP de chaque pixel.
                && !(params.engine.precision_bits <= 256
                    && crate::render::scalar_reliability::plan(params) == Some(true)))
        {
            Algorithm::ReferenceGmp
        } else {
            Algorithm::StandardF64
        };
    }
    // Perturbation viable : famille escape-time supportée + plan Mu (le delta
    // ne commute pas avec les transformations de plan). Miroir exact de l'ancien
    // inline du dispatcher CPU.
    //
    // Graine NON NULLE sur une famille Mandelbrot-like (z₀ = seed ≠ 0, cas
    // de métadonnées éditées) : la référence part alors de `Z[0] = seed` et
    // les boucles de ces familles rebasent comme si `Z[0] = 0` — même classe
    // que le défaut Julia fermé le 2026-11-06 (mesuré : 19 % de pixels faux
    // vs GMP pur, verrou `seeded_mandelbrot_is_never_rendered_by_perturbation`).
    // Seule Julia, dont le noyau rebase relativement à `Z[0]`, reste viable.
    let origin_ok = matches!(params.fractal_type, FractalType::Julia)
        || (params.seed.re == 0.0 && params.seed.im == 0.0);
    let perturbation_viable = perturbation_family(params.fractal_type)
        && params.plane_transform == PlaneTransform::Mu
        && origin_ok;
    // … et là où la perturbation aurait pris le relais du f64 (au-delà de
    // ~1e13), une graine non nulle va au GMP par pixel — pas au f64 standard,
    // dont la mantisse est épuisée bien avant le seuil GMP de 1e16.
    let seeded_needs_gmp = !origin_ok
        && perturbation_family(params.fractal_type)
        && should_use_perturbation(params, false);
    match params.engine.algorithm_mode {
        AlgorithmMode::ReferenceGmp => Algorithm::ReferenceGmp,
        AlgorithmMode::StandardF64 => Algorithm::StandardF64,
        AlgorithmMode::Perturbation => {
            if perturbation_viable {
                Algorithm::Perturbation
            } else if params.engine.use_gmp || seeded_needs_gmp {
                Algorithm::ReferenceGmp
            } else {
                Algorithm::StandardF64
            }
        }
        AlgorithmMode::Auto => {
            if perturbation_viable && should_use_perturbation(params, device == Device::Gpu) {
                Algorithm::Perturbation
            } else if seeded_needs_gmp
                || (should_use_gmp_reference(params)
                    && !crate::render::std_reliability::std_certifies_deep_view(params))
            {
                Algorithm::ReferenceGmp
            } else {
                Algorithm::StandardF64
            }
        }
    }
}

/// Gain de débit minimal pour préférer le GPU au CPU : marge anti-bruit +
/// amortissement du coût fixe (upload orbite/BLA, dispatch, readback). Le GPU
/// doit être FRANCHEMENT plus rapide, pas à égalité.
const GPU_SPEED_MARGIN: f64 = 1.25;

/// Plancher de `pixel_size` où le transport span hi/lo f32 du kernel GPU tient
/// (miroir de `gpu/mod.rs::GPU_SPAN_F32_MIN`). En deça (deep extrême), le kernel
/// GPU est incapable → CPU.
const GPU_SPAN_F32_MIN: f64 = 1e-37;

/// Plancher de span (min des deux axes) du kernel perturbation **f32 +
/// fiabilité** (`perturbation_f32.wgsl`, GPU sans `SHADER_F64`) : en deçà, δ
/// et |dz/dc| sortent de la plage f32 → l'hôte GPU renvoie `None`. Source
/// UNIQUE, lue par `gpu/mod.rs` et par l'arbitrage ([`gpu_perturb_bench_keys`]).
pub const GPU_F32_SPAN_MIN: f64 = 1e-28;

/// Paires (clé GPU, clé CPU de référence) à arbitrer pour CETTE frame, par
/// ordre de préférence (G14.5) ; la première paire dont les DEUX débits sont
/// benchés décide. `None` côté CPU = la clé de la technique CPU choisie
/// (tier). Dans la plage du kernel f32 (span ≥ [`GPU_F32_SPAN_MIN`],
/// Mandelbrot/Julia — les seuls types du kernel f32), `gpu_perturb_f32` mesure
/// le path GPU qu'une telle frame prend réellement (kernel f32 + correction CPU
/// sur Metal, kernel f64 ailleurs) et se compare à `cpu_perturb_f64_mid`,
/// benché sur la MÊME vue (le débit effectif dépend de la vue : comparer à la
/// clé e50 fausserait l'arbitrage d'un facteur ~7). Repli : `gpu_perturb_f64`
/// contre la clé du tier CPU (fichiers wisdom antérieurs, GPU f64). Hors de
/// cette plage : `gpu_perturb_f64` seule — absente sur un GPU sans
/// `SHADER_F64`, donc CPU.
pub fn gpu_perturb_bench_keys(
    params: &FractalParams,
) -> &'static [(
    crate::fractal::wisdom_bench::BenchKey,
    Option<crate::fractal::wisdom_bench::BenchKey>,
)] {
    use crate::fractal::wisdom_bench::BenchKey;
    let span = params.span_x.abs().min(params.span_y.abs());
    let f32_kernel_range = span >= GPU_F32_SPAN_MIN
        && matches!(params.fractal_type, FractalType::Mandelbrot | FractalType::Julia);
    if f32_kernel_range {
        &[
            (BenchKey::GpuPerturbF32, Some(BenchKey::CpuPerturbF64Mid)),
            (BenchKey::GpuPerturbF64, None),
        ]
    } else {
        &[(BenchKey::GpuPerturbF64, None)]
    }
}

/// **Auto-sélection du device (G9.5)** — CPU ou GPU par ARBITRAGE de débit
/// benché sur CETTE machine, sous contrainte STRICTE de correction.
///
/// Le GPU n'est **correct** que dans la plage perturbation, via le kernel f64
/// natif (`perturbation.wgsl`, SHADER_F64). En dessous du seuil perturbation
/// GPU (`should_use_perturbation(gpu)` faux), le GPU tomberait sur les shaders
/// **std f32** (mantisse 24 b → faux sur les fractales escape-time, leçon F3) :
/// l'auto ne l'y route **JAMAIS** (l'utilisateur garde `--gpu` comme override).
/// Au-delà de la plage de transport f32 hi/lo (`pixel_size < 1e-37`) le kernel
/// est incapable → CPU. Sinon on compare le débit benché du kernel GPU-perturb
/// au débit de la technique CPU choisie ; GPU seulement s'il gagne d'au moins
/// [`GPU_SPEED_MARGIN`] (sur GPU grand public f64 1:64 il perd → CPU ; sur GPU
/// pro f64 rapide il gagne → GPU). Sans bench GPU-perturb → conservateur (CPU).
/// Sur un GPU sans `SHADER_F64` (Metal), le kernel f32 + fiabilité couvre la
/// plage span ≥ [`GPU_F32_SPAN_MIN`] (Mandelbrot/Julia) : son débit benché
/// INCLUT la correction CPU des pixels non fiables (clé `gpu_perturb_f32`,
/// cf. [`gpu_perturb_bench_keys`]) — l'image routée est donc celle, jugée
/// contre GMP, de l'hôte GPU, pas celle du f32 brut.
///
/// `gpu_available` = GPU initialisé ET path requis supporté (SHADER_F64). Les
/// overrides `--gpu`/`--no-gpu` sont appliqués par le caller AUTOUR de l'auto.
pub fn select_device(params: &FractalParams, gpu_available: bool) -> Device {
    if !gpu_available || gpu_lacks_features(params) {
        return Device::Cpu;
    }
    // Correction : le GPU n'est viable que quand il rendrait en PERTURBATION
    // (kernel f64). Sinon (std f32) → faux → CPU.
    if select_algorithm(params, Device::Gpu) != Algorithm::Perturbation {
        return Device::Cpu;
    }
    // Plage de transport f32 hi/lo du span (au-delà, GPU incapable).
    if effective_pixel_size(params) < GPU_SPAN_F32_MIN {
        return Device::Cpu;
    }
    // Comparaison APPLES-TO-APPLES uniquement : on n'arbitre que si le CPU
    // aussi rendrait en PERTURBATION (même algorithme des deux côtés → débits
    // comparables). Là où le CPU utilise std-f64 (zoom ~1e5–1e12), comparer son
    // débit std au débit GPU-perturb serait invalide (algorithmes différents) ET
    // le CPU-std y est déjà rapide+correct → on reste CPU. L'auto-GPU se limite
    // donc à la plage deep both-perturbation (zoom 1e12 … 4e37).
    let cpu_algo = select_algorithm(params, Device::Cpu);
    if cpu_algo != Algorithm::Perturbation {
        return Device::Cpu;
    }
    use crate::fractal::wisdom_bench::{lookup_iters_per_sec, lookup_key_iters_per_sec};
    let tier_cpu_bench =
        || lookup_iters_per_sec(Device::Cpu, Algorithm::Perturbation, number_tier(params));
    let measured = gpu_perturb_bench_keys(params).iter().find_map(|&(gpu_key, cpu_key)| {
        let gpu = lookup_key_iters_per_sec(gpu_key)?;
        let cpu = match cpu_key {
            Some(k) => lookup_key_iters_per_sec(k)?,
            None => tier_cpu_bench()?,
        };
        Some((gpu, cpu))
    });
    arbitrate_device(measured.map(|m| m.0), measured.map(|m| m.1))
}

/// Vrai si le rendu demande des canaux/tiers que le GPU ne produit pas :
/// `GpuDispatchResult` n'a ni `distances` ni `orbits` (modes Distance*/
/// OrbitTraps/Wings retomberaient SILENCIEUSEMENT sur Smooth — classe
/// « colorisation unique », CLAUDE.md), et le kernel est f64 pur (un tier dd
/// demandé serait ignoré). Consommé par `select_device` ET `render_dispatch`.
pub fn gpu_lacks_features(params: &FractalParams) -> bool {
    use crate::fractal::OutColoringMode as M;
    params.engine.use_dd_tier
        || params.channels.enable_distance_estimation
        || params.channels.enable_orbit_traps
        || matches!(
            params.color.out_coloring_mode,
            M::Distance | M::DistanceAO | M::Distance3D | M::OrbitTraps | M::Wings
        )
}

/// Cœur pur de l'arbitrage débit (testable). GPU choisi seulement si son débit
/// benché dépasse celui du CPU d'au moins [`GPU_SPEED_MARGIN`]. Toute absence de
/// mesure (GPU non benché, technique CPU non benchée) → CPU (conservateur : on
/// ne route jamais le GPU sans PREUVE qu'il est plus rapide).
fn arbitrate_device(gpu_iters_per_sec: Option<f64>, cpu_iters_per_sec: Option<f64>) -> Device {
    match (gpu_iters_per_sec, cpu_iters_per_sec) {
        (Some(g), Some(c)) if c > 0.0 && g > c * GPU_SPEED_MARGIN => Device::Gpu,
        _ => Device::Cpu,
    }
}

/// Variantes d'accélération actives pour cette frame — partie **statique** des
/// prédicats de routage (gates env + type + tier + flags de coloring). Les
/// conditions dépendantes de l'orbite (réf compressée construite,
/// `cycle_period`, `phase_offset`, longueur) sont composées par-dessus dans
/// `delta.rs`. Fast-path Mandelbrot f64 pur uniquement (cf. doc des prédicats).
/// Éligibilité commune des variantes fast-path : Mandelbrot f64 pur (pas de
/// distance/interior/orbit_traps ; tier F64 couvre `use_bytecode_engine`,
/// formule single-phase, `pixel_size > 0`). ⚠️ Coûteux (`number_tier`
/// recompile la formule, `effective_pixel_size` peut parser les spans HP) —
/// les prédicats PER-PIXEL doivent court-circuiter AVANT d'y arriver (leçon
/// G9.1 : geomean quick 0.223→0.269 sans short-circuit).
fn variant_eligible(params: &FractalParams) -> bool {
    matches!(params.fractal_type, FractalType::Mandelbrot)
        && !params.channels.enable_orbit_traps
        && !params.channels.enable_distance_estimation
        && !params.channels.enable_interior_detection
        && number_tier(params) == Some(NumberTier::F64)
}

/// La variante COMPRESSION est-elle candidate ? Prédicat PER-PIXEL-safe : le
/// gate env (`FRACTALL_COMPRESS_REF`, off par défaut) court-circuite avant
/// l'éligibilité coûteuse.
pub fn compression_active(params: &FractalParams) -> bool {
    compress_enabled() && variant_eligible(params)
}

/// La variante HARMONIC est-elle candidate, et laquelle ? `None` = BLA.
/// **PER-RENDER uniquement** (build de l'entrée cache + label) : depuis le
/// mode Auto par défaut (G9.3), ce prédicat ne court-circuite plus — le path
/// per-pixel route sur la PRÉSENCE de la table dans l'entrée cache, pas sur ce
/// prédicat. Conditions : mode ≠ Off, compression INACTIVE (la table et la
/// queue directe lisent `z_ref_f64` PLEIN, que le strip compressé libère —
/// avertissement une-fois si un gate FORCÉ entre en conflit), Mandelbrot
/// seed=0 (la table suppose `Z[0]=0`, orbite critique), éligibilité commune.
/// La décision FINALE Auto (probe `period0`) est prise au build de l'entrée.
pub fn harmonic_candidate(params: &FractalParams) -> Option<HarmonicVariant> {
    use crate::fractal::bytecode::harmonic_mla::HarmonicMode;
    let mode = crate::fractal::bytecode::harmonic_mla::harmonic_mode();
    if mode == HarmonicMode::Off {
        return None;
    }
    if compress_enabled() {
        if matches!(mode, HarmonicMode::Forced(_)) {
            static WARNED: OnceLock<()> = OnceLock::new();
            WARNED.get_or_init(|| {
                eprintln!(
                    "[HARMONIC] FRACTALL_COMPRESS_REF actif — Harmonic MLA sauté \
                     (la table et la queue directe lisent z_ref_f64 plein)"
                );
            });
        }
        return None;
    }
    if params.seed.re != 0.0 || params.seed.im != 0.0 {
        return None;
    }
    // G4 : jamais candidat pour un hybride multi-phase — la table LLA/MLA est
    // dérivée de z²+c (dips de l'orbite z²+c), et le path pixel multi-phase ne
    // la consulte de toute façon pas. Évite un build O(M) inutile par render.
    if params.is_hybrid_formula() {
        return None;
    }
    if !variant_eligible(params) {
        return None;
    }
    harmonic_variant()
}

/// PRÉSÉLECTION du routage AUTO harmonic : depuis la boucle BLA par voies
/// (2026-12-26) la période ne suffit plus, un essai de 64 pixels tranche
/// (`delta::harmonic_beats_bla`) — LA gagne ×4 sur glitch_test_5 (p7) et perd
/// ×2,3 sur leaded_glass (p41). Historique du seuil (G9.3) : router quand la **période de
/// l'atome dominant** de la référence est courte. Calibration corpus 256²
/// (A/B pixels BLA vs LLA, 3 runs, 2026-07-15) : GAGNE pour period0 ≤ 78
/// (flake p28 5.9×, test3 p28 5.7×, glitch_test_5 p7 5.8×, mitosis p24 3.7×,
/// super_dense p9 **1.74× sur orbite 695 k** — la longueur d'orbite est HORS
/// de cause, seul period0 discrimine). Seuil 100 = milieu de la zone morte
/// mesurée [79, 111]. `period0 == 0` (pas de dip) = jamais routé.
///
/// **Le seuil est une frontière de CORRECTION, pas seulement de vitesse**
/// (adjugé vs GMP pur, 2026-07-16, /improve). L'ancienne borne haute était
/// posée sur un A/B de vitesse (e50 +34 %, e113 +13 %, dragon +59 % pour LLA) ;
/// le **fix epsilon 2⁻⁵³** (2026-07-15) a ralenti la BLA f64 ~4× et INVERSÉ ce
/// classement (LLA redevient plus rapide : e50 3.48×, e113 1.81×, dragon 1.14×
/// via l'axe `wisdom-optimality`). Mais l'adjudication GMP tranche : à ces
/// profondeurs long-période **la LLA est faster-but-WRONG**. À 96² vs GMP pur :
/// e50 → BLA **pixel-exact** (max_diff=0, div_ratio=0) alors que LLA **FAIL**
/// (max_diff=418, p99=53, div_ratio=**0.036** = 3.6 % de pixels systématiquement
/// faux) ; e113 → BLA div_ratio 0.00022 vs LLA 0.00119 (~5× plus divergent).
/// Router LLA au-delà de 100 échangerait donc de la vitesse contre de la
/// **correction** — refusé par le critère G9. Le seuil reste robuste aux futurs
/// changements de coût de la BLA (il n'est plus ancré sur son débit relatif).
pub const HARMONIC_AUTO_PERIOD0_MAX: u32 = 100;

pub fn route_harmonic_auto(period0: u32) -> bool {
    (1..=HARMONIC_AUTO_PERIOD0_MAX).contains(&period0)
}

pub fn variants(params: &FractalParams) -> Variants {
    Variants {
        compression: compression_active(params),
        harmonic: harmonic_candidate(params),
    }
}

/// Calcule le [`WisdomPlan`] complet pour une frame CPU (device par défaut des
/// paths de rendu actuels). Cf. [`plan_for`].
pub fn plan(params: &FractalParams) -> WisdomPlan {
    plan_for(params, Device::Cpu)
}

/// Plan auto complet, device compris. Les callers ne doivent pas sélectionner
/// le device puis recalculer séparément l'algorithme avec un état susceptible
/// d'avoir changé entre les deux décisions.
pub fn auto_plan(params: &FractalParams, gpu_available: bool) -> WisdomPlan {
    plan_for(params, select_device(params, gpu_available))
}

/// Calcule le [`WisdomPlan`] complet pour une frame sur un device donné —
/// device, algorithme, tier, variantes et les grandeurs F3 (exposant/précision
/// requis, précision GMP orbite). Le plan est ensuite encapsulé dans les types
/// de rendu spécialisés et consommé directement par leur dispatcher.
pub fn plan_for(params: &FractalParams, device: Device) -> WisdomPlan {
    let algorithm = select_algorithm(params, device);
    // Tier et variantes n'ont de sens que sur le path perturbation CPU (le
    // kernel GPU est f32, sans compression ni harmonic).
    let (tier, variants) = if algorithm == Algorithm::Perturbation && device == Device::Cpu {
        (number_tier(params), variants(params))
    } else {
        (None, Variants::default())
    };
    WisdomPlan {
        device,
        algorithm,
        tier,
        variants,
        // GPU-perturbation : la clé dépend de la plage de la frame (kernel f32
        // ou f64, cf. `gpu_perturb_bench_keys`) — même source que l'arbitrage.
        bench_iters_per_sec: if device == Device::Gpu && algorithm == Algorithm::Perturbation {
            gpu_perturb_bench_keys(params)
                .iter()
                .find_map(|&(k, _)| crate::fractal::wisdom_bench::lookup_key_iters_per_sec(k))
        } else {
            crate::fractal::wisdom_bench::lookup_iters_per_sec(device, algorithm, tier)
        },
        pixel_size: effective_pixel_size(params),
        required_exponent: log2_zoom(params),
        required_precision: required_precision_bits(params),
        reference_precision_bits: compute_perturbation_precision_bits(params),
        sampling: sampling_plan(params),
        required_channels: required_channels(params),
        gpu_compatible: !params.is_hybrid_formula()
            && !params.engine.find_nucleus
            && !gpu_lacks_features(params),
    }
}

/// Imprime le plan wisdom sur stderr si `FRACTALL_WISDOM=1` (diagnostic ; ne
/// remplace pas la ligne `[FRACTALL]` finale). Appelé sur le path perturbation.
/// `iter=` / `iter_src=` sont AJOUTÉS en fin de ligne : le parseur du harness
/// (`axes_perf.py::_RE_WISDOM`) ne lit que le préfixe, ne rien réordonner.
pub fn log_plan_if_enabled(params: &FractalParams) {
    if !matches!(
        std::env::var("FRACTALL_WISDOM").as_deref(),
        Ok("1" | "true")
    ) {
        return;
    }
    let p = plan(params);
    let tier = p.tier.map(|t| t.path_label()).unwrap_or("legacy");
    let variants = match (p.variants.compression, p.variants.harmonic) {
        (true, _) => "compress",
        (false, Some(HarmonicVariant::Lla)) => "harmonic_lla",
        (false, Some(HarmonicVariant::Mla)) => "harmonic_mla",
        (false, None) => "bla",
    };
    let bench = p
        .bench_iters_per_sec
        .map(|s| format!("{:.2e}", s))
        .unwrap_or_else(|| "-".into());
    eprintln!(
        "[WISDOM] type={:?} device={:?} algo={:?} tier={} variants={} bench={bench} req_exp={} req_prec={}b tier_mantissa={}b ref_prec={}b pixel_size={:.3e} iter={} iter_src={}",
        params.fractal_type,
        p.device,
        p.algorithm,
        tier,
        variants,
        p.required_exponent.map(|e| format!("{:.1}", e)).unwrap_or_else(|| "-".into()),
        p.required_precision,
        p.tier.map(|t| t.mantissa_bits()).unwrap_or(0),
        p.reference_precision_bits,
        p.pixel_size,
        params.iteration_max,
        iteration_source_label(),
    );
}

/// Provenance du plafond d'itérations du rendu, pour le log `[WISDOM]`
/// (champ `iter_src=`). Seul l'appelant (CLI) sait si `iteration_max` vient
/// de l'utilisateur, d'une source (`--toml` / `--from-png`), du défaut du type
/// ou de la sonde automatique ([`auto_iterations_with`]) : il le déclare une
/// fois par [`set_iteration_source`] — aucun champ `FractalParams` ajouté.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IterationSource {
    /// `--iterations N` explicite.
    User,
    /// Valeur fournie par `--toml` / `--from-png`.
    Source,
    /// Défaut du type (type sans sonde automatique).
    Default,
    /// Choisi par la sonde automatique (`wisdom_iter`).
    Auto,
}

impl IterationSource {
    /// Valeur du champ `iter_src=` du log `[WISDOM]`.
    pub fn label(self) -> &'static str {
        match self {
            IterationSource::User => "user",
            IterationSource::Source => "source",
            IterationSource::Default => "default",
            IterationSource::Auto => "auto",
        }
    }

    fn code(self) -> u8 {
        match self {
            IterationSource::User => 1,
            IterationSource::Source => 2,
            IterationSource::Default => 3,
            IterationSource::Auto => 4,
        }
    }
}

/// 0 = non déclaré (GUI, quality, tests) → `iter_src=-`.
static ITERATION_SOURCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Déclare, pour tout le processus, la provenance du plafond d'itérations
/// écrite par le log `[WISDOM]` (CLI). Sans appel : `iter_src=-`.
pub fn set_iteration_source(source: IterationSource) {
    ITERATION_SOURCE.store(source.code(), std::sync::atomic::Ordering::Relaxed);
}

fn iteration_source_label() -> &'static str {
    let code = ITERATION_SOURCE.load(std::sync::atomic::Ordering::Relaxed);
    [
        IterationSource::User,
        IterationSource::Source,
        IterationSource::Default,
        IterationSource::Auto,
    ]
    .into_iter()
    .find(|s| s.code() == code)
    .map_or("-", IterationSource::label)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::default_params_for_type;
    use crate::fractal::types::AlgorithmMode;

    /// Frame Mandelbrot centrée à un zoom donné (span = 4/zoom sur les deux axes).
    fn frame(zoom: f64) -> FractalParams {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 256, 256);
        p.center_x = -0.75;
        p.center_y = 0.0;
        p.span_x = 4.0 / zoom;
        p.span_y = 4.0 / zoom;
        p.engine.algorithm_mode = AlgorithmMode::Auto;
        p
    }

    #[test]
    fn tier_matches_legacy_thresholds_across_zoom_sweep() {
        // La sélection de tier via `number_tier` doit reproduire EXACTEMENT
        // l'ancienne logique dupliquée : dd demandé > exp (pixel<1e-280) > f64.
        for exp in [2, 6, 12, 13, 20, 50, 100, 200, 279] {
            let z = 10f64.powi(exp);
            let p = frame(z);
            let pixel_size = effective_pixel_size(&p);
            let expected = if pixel_size < pixel_size_exp_threshold() {
                NumberTier::Exp
            } else {
                NumberTier::F64
            };
            assert_eq!(
                number_tier(&p),
                Some(expected),
                "zoom 1e{exp} pixel_size={pixel_size:e}"
            );
        }
    }

    #[test]
    fn dd_requested_hoists_over_exp_and_f64() {
        // `use_dd_tier` sur Mandelbrot force le tier dd à tout zoom (hoisté).
        for exp in [8, 12, 50] {
            let mut p = frame(10f64.powi(exp));
            p.engine.use_dd_tier = true;
            assert_eq!(number_tier(&p), Some(NumberTier::Dd), "zoom 1e{exp}");
        }
        // dd non réclamé pour un type non-Mandelbrot même si use_dd_tier.
        let mut p = frame(1e8);
        p.fractal_type = FractalType::BurningShip;
        p.engine.use_dd_tier = true;
        assert!(!dd_requested(&p));
        assert_eq!(number_tier(&p), Some(NumberTier::F64));
        // Ni pour une formule hybride ou à opcodes : elle porte
        // `fractal_type == Mandelbrot` sans être z²+c (bug `--dd-tier` +
        // `--opcodes` : 93 % de pixels faux sous le label `bytecode_dd`).
        let mut h = default_params_for_type(FractalType::Mandelbrot, 64, 64);
        h.engine.use_dd_tier = true;
        assert!(dd_requested(&h), "Mandelbrot nu : dd demandé");
        h.formula.hybrid_opcodes = Some("sqr rot{30} add".to_owned());
        assert!(!dd_requested(&h) && !dd_tier_applicable(&h));
        h.formula.hybrid_opcodes = None;
        h.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
        assert!(!dd_requested(&h) && !dd_tier_applicable(&h));
    }

    #[test]
    fn no_bytecode_engine_yields_no_tier() {
        let mut p = frame(1e20);
        p.engine.use_bytecode_engine = false;
        assert_eq!(number_tier(&p), None);
    }

    #[test]
    fn algorithm_follows_perturbation_gate() {
        // Shallow → f64 ; deep (> ~1e12) → perturbation.
        assert_eq!(plan(&frame(1e3)).algorithm, Algorithm::StandardF64);
        assert_eq!(plan(&frame(1e14)).algorithm, Algorithm::Perturbation);
        // Forcé.
        let mut p = frame(1e3);
        p.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
        assert_eq!(plan(&p).algorithm, Algorithm::ReferenceGmp);
    }

    #[test]
    fn gpu_device_lowers_perturbation_threshold() {
        // Même frame 1e8 : CPU (seuil ~1e12) → f64 ; GPU f32 (seuil ~1e5) →
        // perturbation. C'est l'ancien `use_perturbation` inline de
        // `render_dispatch`, désormais servi par la même fonction wisdom.
        let p = frame(1e8);
        assert_eq!(select_algorithm(&p, Device::Cpu), Algorithm::StandardF64);
        assert_eq!(select_algorithm(&p, Device::Gpu), Algorithm::Perturbation);
        assert_eq!(plan_for(&p, Device::Gpu).device, Device::Gpu);
        // Le tier/variantes ne s'appliquent qu'au path perturbation CPU.
        assert_eq!(plan_for(&p, Device::Gpu).tier, None);
    }

    #[test]
    fn select_device_no_gpu_is_cpu() {
        // GPU indisponible → toujours CPU, quel que soit le zoom.
        assert_eq!(select_device(&frame(1e8), false), Device::Cpu);
        assert_eq!(select_device(&frame(1e30), false), Device::Cpu);
        let p = frame(1e30);
        let render_plan = auto_plan(&p, false);
        assert_eq!(render_plan.device, Device::Cpu);
        assert_eq!(render_plan.algorithm, select_algorithm(&p, Device::Cpu));
    }

    #[test]
    fn select_device_shallow_never_gpu_f32() {
        // Zoom faible (< seuil perturbation GPU 1e5) : le GPU tomberait sur les
        // shaders std f32 (24 b, FAUX) → l'auto ne route JAMAIS le GPU, même
        // disponible. Verrou du garde-fou correction G9.5.
        let p = frame(1e2);
        assert_eq!(select_algorithm(&p, Device::Gpu), Algorithm::StandardF64);
        assert_eq!(select_device(&p, true), Device::Cpu);
    }

    /// Verrou 2026-08-23 : canaux distances/orbites ou tier dd → jamais GPU
    /// (GpuDispatchResult ne les produit pas : Smooth silencieux / dd ignoré).
    #[test]
    fn select_device_never_gpu_when_features_missing() {
        use crate::fractal::OutColoringMode as M;
        let base = frame(1e30);
        assert!(!gpu_lacks_features(&base));
        let mut dd = base.clone();
        dd.engine.use_dd_tier = true;
        assert!(gpu_lacks_features(&dd));
        assert_eq!(select_device(&dd, true), Device::Cpu);
        for mode in [
            M::Distance,
            M::DistanceAO,
            M::Distance3D,
            M::OrbitTraps,
            M::Wings,
        ] {
            let mut p = base.clone();
            p.color.out_coloring_mode = mode;
            assert!(gpu_lacks_features(&p), "{mode:?}");
            assert_eq!(select_device(&p, true), Device::Cpu);
        }
        let mut de = base.clone();
        de.channels.enable_distance_estimation = true;
        assert_eq!(select_device(&de, true), Device::Cpu);
    }

    #[test]
    fn select_device_deep_extreme_beyond_f32_transport_is_cpu() {
        // Au-delà de la plage de transport span f32 (pixel_size < 1e-37) le
        // kernel GPU est incapable → CPU même si perturbation.
        let p = frame(1e40); // pixel_size ~ 4e-40 < 1e-37
        assert_eq!(select_device(&p, true), Device::Cpu);
    }

    #[test]
    fn select_device_cpu_std_range_is_cpu_deterministic() {
        // Zoom ~1e5–1e12 : le GPU rendrait en perturbation (viable) MAIS le CPU
        // en std-f64 → comparaison inter-algorithmes invalide → l'auto reste CPU
        // (le CPU-std y est rapide+correct). DÉTERMINISTE : retourne avant tout
        // lookup du wisdom.toml machine (donc indépendant de la machine de test).
        assert_eq!(
            select_algorithm(&frame(1e8), Device::Cpu),
            Algorithm::StandardF64
        );
        assert_eq!(
            select_algorithm(&frame(1e8), Device::Gpu),
            Algorithm::Perturbation
        );
        assert_eq!(select_device(&frame(1e8), true), Device::Cpu);
    }

    #[test]
    fn gpu_perturb_bench_keys_follow_f32_kernel_range() {
        // G14.5 : la clé `gpu_perturb_f32` n'est consultée QUE dans la plage
        // du kernel f32 (span ≥ 1e-28, Mandelbrot/Julia) ; au-delà, ou pour
        // Burning Ship (absent du kernel f32), seule `gpu_perturb_f64` compte
        // — absente sur Metal → CPU, jamais un dispatch GPU voué au repli.
        use crate::fractal::wisdom_bench::BenchKey;
        let f32_pair = (BenchKey::GpuPerturbF32, Some(BenchKey::CpuPerturbF64Mid));
        let f64_pair = (BenchKey::GpuPerturbF64, None);
        assert_eq!(gpu_perturb_bench_keys(&frame(1e20)), &[f32_pair, f64_pair]);
        let mut julia = frame(1e20);
        julia.fractal_type = FractalType::Julia;
        assert_eq!(gpu_perturb_bench_keys(&julia)[0], f32_pair);
        // span 4e-30 < 1e-28 : hors kernel f32.
        assert_eq!(gpu_perturb_bench_keys(&frame(1e30)), &[f64_pair]);
        let mut bs = frame(1e20);
        bs.fractal_type = FractalType::BurningShip;
        assert_eq!(gpu_perturb_bench_keys(&bs), &[f64_pair]);
    }

    #[test]
    fn arbitrate_device_routes_gpu_only_when_clearly_faster() {
        // Cœur pur de l'arbitrage : GPU choisi seulement au-delà de la marge.
        assert_eq!(arbitrate_device(Some(3.0e11), Some(1.0e11)), Device::Gpu); // 3× → GPU
        assert_eq!(arbitrate_device(Some(1.1e11), Some(1.0e11)), Device::Cpu); // +10% < marge
        assert_eq!(arbitrate_device(Some(5.0e10), Some(1.0e11)), Device::Cpu); // GPU plus lent
        assert_eq!(arbitrate_device(None, Some(1.0e11)), Device::Cpu); // GPU non benché
        assert_eq!(arbitrate_device(Some(1.0e11), None), Device::Cpu); // CPU non benché
        assert_eq!(arbitrate_device(None, None), Device::Cpu);
    }

    #[test]
    fn forced_perturbation_falls_back_outside_family() {
        // Mode Perturbation forcé sur un type hors famille escape-time
        // perturbation → fallback f64/GMP (miroir du dispatcher historique).
        let mut p = frame(1e14);
        p.fractal_type = FractalType::Newton;
        p.engine.algorithm_mode = AlgorithmMode::Perturbation;
        assert_eq!(select_algorithm(&p, Device::Cpu), Algorithm::StandardF64);
        p.engine.use_gmp = true;
        assert_eq!(select_algorithm(&p, Device::Cpu), Algorithm::ReferenceGmp);
    }

    #[test]
    fn variants_default_compression_off_harmonic_auto_candidate() {
        // Sans env : compression OFF (gate opt-in) ; harmonic CANDIDAT LLA
        // (mode Auto par défaut, G9.3) sur une frame Mandelbrot f64 pure —
        // la décision finale (probe period0) est prise au build de l'entrée
        // cache, candidat ≠ routé.
        let p = frame(1e14);
        let v = variants(&p);
        assert!(!v.compression);
        assert_eq!(v.harmonic, Some(HarmonicVariant::Lla));
        // Hors éligibilité (Julia = seed ≠ 0 attendu par la table) : aucun
        // candidat même en Auto.
        let mut julia = frame(1e14);
        julia.fractal_type = FractalType::Julia;
        julia.seed.re = -0.8;
        julia.seed.im = 0.156;
        assert_eq!(variants(&julia).harmonic, None);
        // Flags de coloring impurs : pas de variante.
        let mut traps = frame(1e14);
        traps.channels.enable_distance_estimation = true;
        assert_eq!(variants(&traps), Variants::default());
    }

    #[test]
    fn route_harmonic_auto_calibrated_thresholds() {
        // Bornes de la politique (calibration corpus 2026-07-15) : period0=0
        // (pas de dip) jamais routé ; gagnants mesurés ≤ 78 routés ; perdants
        // ≥ 112 refusés — frontière de CORRECTION adjugée vs GMP (2026-07-16) :
        // au-delà, la LLA est faster-but-wrong (e50 LLA div_ratio 0.036 / FAIL
        // vs BLA pixel-exact). NE PAS relever pour capter le speedup LLA post
        // fix-epsilon : ce serait de la vitesse au prix de la correction (G9).
        assert!(!route_harmonic_auto(0));
        assert!(route_harmonic_auto(1));
        assert!(route_harmonic_auto(9)); // super_dense (orbite 695 k, 1.74×)
        assert!(route_harmonic_auto(78)); // dinosaur_fossils (1.2×)
        assert!(route_harmonic_auto(HARMONIC_AUTO_PERIOD0_MAX));
        assert!(!route_harmonic_auto(HARMONIC_AUTO_PERIOD0_MAX + 1));
        assert!(!route_harmonic_auto(112)); // e50 : LLA FAIL vs GMP (div 0.036)
        assert!(!route_harmonic_auto(3164)); // dragon : period0 ≫ 100
    }

    #[test]
    fn required_precision_is_small_for_centered_frames() {
        // La conséquence F3 clé : mantisse requise ≪ 53 b → f64 toujours viable
        // sur la mantisse ; l'escalade se fait sur l'exposant (exp), pas dd.
        let p = frame(1e50);
        let plan = plan(&p);
        assert!(
            plan.required_precision < 20,
            "required_precision={} devrait être ~log2(diag) ≪ 53",
            plan.required_precision
        );
    }

    #[test]
    fn plan_carries_sampling_and_channel_contract() {
        use crate::fractal::OutColoringMode;

        let mut p = frame(1e14);
        p.transform_k = Some([1.5, 0.25, -0.5, 0.75]);
        p.sampling.aa_subpixel_offset = [0.125, -0.25];
        p.sampling.aa_jitter = Some((7, 0.8));
        p.color.out_coloring_mode = OutColoringMode::Distance;

        let render_plan = plan(&p);
        assert_eq!(render_plan.sampling.transform, p.transform_matrix());
        assert_eq!(render_plan.sampling.aa_uniform, [0.125, -0.25]);
        assert_eq!(render_plan.sampling.aa_jitter, Some((7, 0.8)));
        assert!(render_plan.required_channels.distances);
        assert!(!render_plan.required_channels.orbits);
        assert!(!render_plan.gpu_compatible, "GPU ne produit pas distances");
    }
}
