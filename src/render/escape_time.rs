use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use num_complex::Complex64;
use rug::Float;

use crate::fractal::gmp::{complex_from_xy, complex_to_complex64, iterate_formula_mpc, iterate_point_mpc, MpcParams};
use crate::fractal::iterations::{iterate_point_with_formula, standard_formula};
use crate::fractal::lyapunov::{render_lyapunov_cancellable, render_lyapunov_mpc_cancellable};
use crate::fractal::orbit_traps::OrbitData;
use crate::fractal::perturbation::{
    perf_enabled, print_fractall_summary, render_perturbation_with_cache, ReferenceOrbitCache,
};
use crate::fractal::wisdom;
use crate::fractal::xaos::XaosMap;
use crate::fractal::{render_dragon, render_von_koch};
use crate::fractal::{FractalParams, FractalResult, FractalType, OutColoringMode, PlaneTransform};
use crate::render::output::RenderOutput;
use crate::render::request::RenderRequest;
use crate::render::tiles::{self, TileGrid, TileOpts, TileUpdate};

pub fn special_view_needs_mpc(params: &FractalParams) -> bool {
    params.engine.use_gmp || crate::fractal::view::f64_pixel_grid_collapses(params)
}

/// Calcule la matrice d'itérations et la matrice des valeurs finales de z
/// pour une fractale escape-time (ou algorithme spécial).
///
/// Retourne un `RenderOutput` complet (iterations, zs + canaux annexes
/// orbits/distances quand le path les produit) — ne JAMAIS re-projeter sur un
/// tuple partiel : jeter un canal fait retomber les modes
/// Distance*/OrbitTraps/Wings silencieusement sur Smooth (classe G5).
///
/// Le calcul est parallélisé sur plusieurs cœurs CPU avec rayon.
///
/// **Chemin de rendu UNIQUE** : cette fonction (utilisée par le CLI) délègue au
/// même dispatcher que la GUI, `render_request`. Il
/// n'y a donc plus qu'UNE seule implémentation de la sélection
/// type→algorithme (perturbation / GMP / f64 / spéciaux). Le CLI = rendu unique
/// plein cadre (pas de cancel, pas de reuse, pas de cache). Cf. CLAUDE.md
/// §« Chemin de rendu unique CLI ↔ GUI ».
#[allow(dead_code)] // utilisé par le bin fractall-cli (main.rs), pas par gui/quality
pub fn render_escape_time(params: &FractalParams) -> RenderOutput {
    let mut orbit_cache: Option<Arc<ReferenceOrbitCache>> = None;
    let cancel = Arc::new(AtomicBool::new(false));
    render_request(RenderRequest::new(params, &cancel), &mut orbit_cache).unwrap_or_default()
}

struct ReuseData<'a> {
    iterations: &'a [u32],
    zs: &'a [Complex64],
    width: u32,
    ratio: u32,
}

fn build_reuse<'a>(
    params: &FractalParams,
    reuse: Option<(&'a [u32], &'a [Complex64], u32, u32)>,
) -> Option<ReuseData<'a>> {
    // Coarse pixel centers are offset from the fine samples selected by the reuse
    // mask. Even a small displacement can put a Newton sample in another basin.
    if params.fractal_type == FractalType::Newton {
        return None;
    }
    // Disable pixel reuse for coloring modes that need per-pixel orbit/distance data,
    // since reused pixels don't carry this data and would create checkerboard artifacts.
    let needs_extra_data = matches!(
        params.color.out_coloring_mode,
        OutColoringMode::Distance
            | OutColoringMode::DistanceAO
            | OutColoringMode::Distance3D
            | OutColoringMode::OrbitTraps
            | OutColoringMode::Wings
    );
    if needs_extra_data {
        return None;
    }
    let (iterations, zs, width, height) = reuse?;
    if width == 0 || height == 0 {
        return None;
    }
    let expected_len = (width * height) as usize;
    if iterations.len() != expected_len || zs.len() != expected_len {
        return None;
    }
    if params.width % width != 0 || params.height % height != 0 {
        return None;
    }
    let ratio_x = params.width / width;
    let ratio_y = params.height / height;
    if ratio_x < 2 || ratio_y < 2 || ratio_x != ratio_y {
        return None;
    }
    Some(ReuseData {
        iterations,
        zs,
        width,
        ratio: ratio_x,
    })
}

/// Version annulable du rendu escape-time avec réutilisation d'une passe précédente.
/// Les points déjà calculés sont réutilisés quand les résolutions s'alignent.
/// Retourne un `RenderOutput` : `orbits` rempli par le path f64 si
/// `enable_orbit_traps`, `distances` par les paths f64/perturbation si
/// `enable_distance_estimation` — un canal non produit est un Vec VIDE
/// (cf. `render::output`, la colorisation vérifiée en dépend).
///
/// **Dispatcher de rendu UNIQUE** partagé par le CLI (`render_escape_time`) et la
/// GUI (chaque passe progressive). Toute sélection type→algorithme passe par ici
/// — il n'existe plus de logique de dispatch dupliquée ailleurs.
///
/// `orbit_cache` est un in/out : en entrée l'orbite référence réutilisable (passe
/// précédente / re-pan), en sortie l'orbite mise à jour (renseignée uniquement
/// par le path perturbation). Le CLI passe `&mut None` (rendu unique).
///
/// `xaos` (G10.4) : mapping inter-frame optionnel (colonnes/lignes de la frame
/// précédente réutilisables) — les pixels mappés sont copiés au lieu d'être
/// calculés. Construit par la GUI via `fractal::xaos::build_map` (gates +
/// fingerprint validés là-bas) ; CLI/quality passent `None`.
///
/// `tiles` (G10.5) : options de la file de tuiles priorité-centre (point de
/// priorité normalisé + sink de streaming intra-passe). `None` (CLI/quality)
/// ⇒ priorité centre, pas de streaming — mêmes pixels dans tous les cas
/// (l'ordre d'exécution ne change pas les valeurs calculées).
/// Point d'entrée typé du dispatcher. Les champs nommés de [`RenderRequest`]
/// empêchent d'intervertir reuse progressif, mapping XaoS et options de tuiles.
pub fn render_request(
    request: RenderRequest<'_>,
    orbit_cache: &mut Option<Arc<ReferenceOrbitCache>>,
) -> Option<RenderOutput> {
    crate::fractal::gmp_kernels::tune();
    crate::fractal::work::take();
    let RenderRequest {
        params,
        cancel,
        compact_orbits,
        progressive_reuse,
        xaos,
        tiles,
        plan,
    } = request;
    let reuse = progressive_reuse.map(|r| (r.iterations, r.zs, r.width, r.height));
    // Garde-fou : un mapping construit pour d'autres dimensions serait indexé
    // hors bornes par les boucles pixel → on l'ignore (rendu complet).
    let xaos = xaos.filter(|m| {
        m.src_col.len() == params.width as usize && m.src_row.len() == params.height as usize
    });
    // INVARIANT G10.4b : écho XaoS et réutilisation basse-résolution inter-passes
    // sont mutuellement EXCLUSIFS. Le `reuse` copie le pixel grossier dont le
    // centre est décalé de (ratio−1)/2 px cible ((i/r + 0.5)/(n/r) ≠ (i+0.5)/n) —
    // une approximation acceptable pour accélérer une passe, mais qui
    // contaminerait les colonnes/lignes que le map XaoS déclare FRAÎCHES
    // (col_err = 0, col_exact = true). Le raffinement union fait confiance à
    // ces axes : les pixels frais doivent être réellement calculés. L'écho
    // remplit déjà le rôle d'accélérateur quand un map est présent.
    let reuse = if xaos.is_some() { None } else { reuse };
    // Path perturbation unifié : passe par `render_perturbation_with_cache` (le
    // même coeur que le CLI et la GUI), en threadant le cache d'orbite.
    let mut run_perturbation = |reuse: Option<(&[u32], &[Complex64], u32, u32)>| {
        let (res, cache) = render_perturbation_with_cache(
            params,
            cancel,
            reuse,
            orbit_cache.as_ref(),
            xaos,
            tiles,
        )?;
        *orbit_cache = Some(cache);
        Some(RenderOutput {
            density: None,
            iterations: res.0,
            zs: res.1,
            orbits: Vec::new(),
            distances: res.2,
        })
    };
    // Vérifier l'annulation avant de commencer
    if cancel.load(Ordering::Relaxed) {
        return None;
    }

    // Dispatch vers les algorithmes spéciaux (pas d'orbites ni distances).
    match params.fractal_type {
        FractalType::VonKoch => {
            let (i, z) = render_von_koch(params);
            return Some(RenderOutput::without_extras(i, z));
        }
        FractalType::Dragon => {
            let (i, z) = render_dragon(params);
            return Some(RenderOutput::without_extras(i, z));
        }
        FractalType::Buddhabrot | FractalType::Nebulabrot | FractalType::AntiBuddhabrot => {
            let mut session = crate::fractal::density::DensitySession::new(params, special_view_needs_mpc(params)).ok()?;
            session.accumulate(session.initial_budget(), None, cancel).ok()?;
            if cancel.load(Ordering::Relaxed) { return None; }
            return Some(RenderOutput { density: Some(session.output), ..Default::default() });
        }
        FractalType::Lyapunov => {
            use crate::fractal::AlgorithmMode;
            let use_mpc = match params.engine.algorithm_mode {
                AlgorithmMode::StandardF64 => false,
                AlgorithmMode::ReferenceGmp => true,
                _ => special_view_needs_mpc(params),
            };
            return if use_mpc {
                render_lyapunov_mpc_cancellable(params, cancel)
                    .map(|(i, z)| RenderOutput::without_extras(i, z))
            } else {
                render_lyapunov_cancellable(params, cancel)
                    .map(|(i, z)| RenderOutput::without_extras(i, z))
            };
        }


        _ => {}
    }

    // Canaux annexes : le rendu de production sans eux (lots, suivi,
    // correction, perturbation), puis leur passe de rejeu. Le flux de tuiles
    // est muet : une tuile sans canal s'afficherait dans un autre mode.
    if let Some((plain, algorithm)) = deferred_channels(params, compact_orbits) {
        let quiet = tiles.map(|t| TileOpts { priority: t.priority, progress: t.progress, sink: None });
        let mut request = RenderRequest::new(&plain, cancel);
        request.xaos = xaos;
        request.tiles = quiet.as_ref();
        let mut out = render_request(request, orbit_cache)?;
        super::channels::fill(params, &mut out, xaos.is_some(), algorithm, cancel, orbit_cache)?;
        return Some(out);
    }

    if params.fractal_type == FractalType::Newton
        || wisdom::perturbation_family(params.fractal_type)
    {
        // Sélection wisdom (source UNIQUE, G9.1) : le plan est l'INPUT du
        // dispatcher — la même fonction est consommée par le dispatch GPU
        // (`GpuRenderer::render_dispatch`, device Gpu) et les labels/passes
        // GUI. Couvre les modes forcés, le fallback plane_transform ≠ Mu et
        // l'Auto (perturbation > ~1e12, GMP > 1e16, sinon f64).
        let plan = plan
            .unwrap_or_else(|| crate::render::CpuRenderPlan::for_params(params))
            .wisdom();
        match plan.algorithm {
            wisdom::Algorithm::Perturbation => {
                return run_perturbation(reuse);
            }
            wisdom::Algorithm::ReferenceGmp => {
                let reuse = build_reuse(params, reuse);
                return render_escape_time_gmp_cancellable_with_reuse(
                    params, cancel, reuse, xaos, tiles,
                );
            }
            wisdom::Algorithm::StandardF64 => {
                let reuse = build_reuse(params, reuse);
                return render_escape_time_f64_cancellable_with_reuse(
                    params,
                    cancel,
                    reuse,
                    xaos,
                    tiles,
                    compact_orbits,
                    Some(orbit_cache),
                );
            }
        }
    }

    let reuse = build_reuse(params, reuse);
    if params.engine.use_gmp {
        return render_escape_time_gmp_cancellable_with_reuse(params, cancel, reuse, xaos, tiles);
    }
    render_escape_time_f64_cancellable_with_reuse(params, cancel, reuse, xaos, tiles, compact_orbits, None)
}

/// Rendu sans canal et son algorithme, si les canaux demandés se calculent
/// après coup (`render::channels`).
fn deferred_channels(params: &FractalParams, compact: bool) -> Option<(FractalParams, wisdom::Algorithm)> {
    if !params.channels.enable_orbit_traps && !params.channels.enable_distance_estimation {
        return None;
    }
    let mut plain = params.clone();
    plain.channels.enable_orbit_traps = false;
    plain.channels.enable_distance_estimation = false;
    let algorithm = if params.fractal_type == FractalType::Newton || wisdom::perturbation_family(params.fractal_type) {
        crate::render::CpuRenderPlan::for_params(&plain).wisdom().algorithm
    } else if params.engine.use_gmp {
        wisdom::Algorithm::ReferenceGmp
    } else {
        wisdom::Algorithm::StandardF64
    };
    super::channels::can_defer(params, compact, algorithm).then_some((plain, algorithm))
}

/// Calcule le niveau de zoom à partir des paramètres.
/// Le zoom est calculé comme base_range / pixel_size où base_range = 4.0 (plage standard Mandelbrot).
fn compute_zoom(params: &FractalParams) -> Option<f64> {
    if params.width == 0 || params.height == 0 {
        return None;
    }
    // Use max of both axes to correctly handle non-square images
    let pixel_size =
        (params.span_x.abs() / params.width as f64).max(params.span_y.abs() / params.height as f64);
    if !pixel_size.is_finite() || pixel_size <= 0.0 {
        return None;
    }
    let base_range = 4.0;
    let zoom = base_range / pixel_size;
    if !zoom.is_finite() || zoom <= 1.0 {
        return None;
    }
    Some(zoom)
}

/// Détermine si on doit utiliser GMP reference basé sur le niveau de zoom.
/// Pour des zooms de e1 à e16 (10^1 à 10^16), on utilise CPU f64.
/// Au-delà de 10^16, on bascule sur GMP reference.
pub fn should_use_gmp_reference(params: &FractalParams) -> bool {
    let zoom = match compute_zoom(params) {
        Some(z) => z,
        None => return false,
    };
    // Seuil: zoom > 10^16 → GMP reference
    zoom > 1e16
}

pub fn should_use_perturbation(params: &FractalParams, gpu_f32: bool) -> bool {
    if params.width == 0 || params.height == 0 {
        return false;
    }
    // Disable perturbation for non-Mu plane transforms
    // Perturbation relies on delta-based calculations that don't work correctly with plane transforms
    if params.plane_transform != PlaneTransform::Mu {
        return false;
    }
    if !matches!(
        params.fractal_type,
        FractalType::Mandelbrot
            | FractalType::Julia
            | FractalType::BurningShip
            | FractalType::Tricorn
            | FractalType::Multibrot
    ) {
        return false;
    }
    // Use max of both axes to correctly handle non-square images
    let pixel_size =
        (params.span_x.abs() / params.width as f64).max(params.span_y.abs() / params.height as f64);

    if gpu_f32 {
        // En mode GPU fp32: basculer sur perturbation pour zoom > e5 (pixel_size < 1e-5)
        const GPU_PERTURBATION_THRESHOLD: f64 = 1e-5;
        return pixel_size < GPU_PERTURBATION_THRESHOLD;
    } else {
        // En mode CPU fp64: basculer sur perturbation dès zoom > ~1e12 (pixel_size < 1e-12)
        // Pour les zooms très profonds (>1e15), la référence GMP est utilisée automatiquement
        // par should_use_gmp_reference() dans le pipeline de perturbation.
        const CPU_PERTURBATION_THRESHOLD: f64 = 1e-12;
        return pixel_size < CPU_PERTURBATION_THRESHOLD;
    }
}

#[allow(dead_code)]
fn render_escape_time_f64_cancellable(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
) -> Option<RenderOutput> {
    render_escape_time_f64_cancellable_with_reuse(params, cancel, None, None, None, false, None)
}

/// Phases à itérer par lots sur le path f64 standard, ou `None` quand le
/// chemin scalaire (`iterate_point`) doit rester : moteur bytecode coupé,
/// formule non compilable, ou canal annexe demandé
/// (orbit traps / distance / intérieur — ils suivent `dz` point par point).
/// `FRACTALL_STD_BATCH=0` force le scalaire (A/B).
pub(crate) fn batch_phase_for(params: &FractalParams) -> Option<Vec<crate::fractal::bytecode::Phase>> {
    if !std_batch_enabled() {
        return None;
    }
    if !params.engine.use_bytecode_engine
        || params.channels.enable_orbit_traps
        || params.channels.enable_distance_estimation
        || params.channels.enable_interior_detection
    {
        return None;
    }
    crate::fractal::bytecode::formula_for_params(params).map(|f| f.phases)
}

/// Noyaux par voies (bytecode et types hors bytecode) actifs ? Lu une fois.
fn std_batch_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("FRACTALL_STD_BATCH").as_deref() != Ok("0"))
}

/// Résultats f64 d'un pixel sur [`Coarse::STEP`]², à la place de tous : presque
/// tous sont faux, la correction les referait.
struct Coarse {
    wide: usize,
    pixels: Vec<(u32, Complex64)>,
}

impl Coarse {
    const STEP: usize = 16;
    /// Part de pixels signalés à partir de laquelle l'étage f64 est sauté. Les
    /// étages qui suivent coûtent jusqu'à dix fois plus par pixel.
    const USELESS: f64 = 0.9;

    /// `None` : l'étage f64 sert. `iterate` : compte, `z`, « non fiable ».
    fn instead_of_f64(
        width: usize,
        height: usize,
        iterate: impl Fn(&[(usize, usize)]) -> Vec<(u32, Complex64, bool)> + Sync,
    ) -> Option<Self> {
        if width * height < 128 * Self::STEP * Self::STEP {
            return None;
        }
        let (wide, high) = (width.div_ceil(Self::STEP), height.div_ceil(Self::STEP));
        let mid = |k: usize, n: usize| (k * Self::STEP + Self::STEP / 2).min(n - 1);
        let cells: Vec<_> = (0..wide * high).map(|k| (mid(k % wide, width), mid(k / wide, height))).collect();
        let all: Vec<_> = cells.par_chunks(64).flat_map_iter(&iterate).collect();
        let wrong = all.iter().filter(|r| r.2).count();
        (wrong as f64 >= Self::USELESS * all.len() as f64)
            .then(|| Coarse { wide, pixels: all.into_iter().map(|r| (r.0, r.1)).collect() })
    }

    /// Valeur provisoire du pixel : celle de son carreau.
    fn at(&self, i: usize, j: usize) -> (u32, Complex64) {
        self.pixels[j / Self::STEP * self.wide + i / Self::STEP]
    }
}

/// Itère un lot de points par le noyau en voies : compte, `z`, « non fiable ».
fn iterate_lot(
    params: &FractalParams,
    phase: &[crate::fractal::bytecode::Phase],
    is_julia: bool,
    tracked: bool,
    points: &[Complex64],
    errors: &[f64],
    cap: u32,
) -> Vec<(u32, Complex64, bool)> {
    use crate::fractal::bytecode::interp_batch as lanes;
    let n = points.len();
    let (mut it, mut z, mut bad) = (vec![0u32; n], vec![Complex64::new(0.0, 0.0); n], vec![false; n]);
    let (seed, bailout) = (params.seed, params.bailout);
    if tracked {
        lanes::iterate_bytecode_f64_batch_tracked(
            phase, points, seed, is_julia, cap, bailout, &mut it, &mut z, &mut bad, errors,
        );
    } else {
        lanes::iterate_bytecode_f64_batch(phase, points, seed, is_julia, cap, bailout, &mut it, &mut z);
    }
    it.into_iter().zip(z).zip(bad).map(|((it, z), bad)| (it, z, bad)).collect()
}

fn render_escape_time_f64_cancellable_with_reuse(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    reuse: Option<ReuseData<'_>>,
    xaos: Option<&XaosMap>,
    tiles: Option<&TileOpts>,
    compact_orbits: bool,
    // Cache d'orbite du dispatcher : la correction de fiabilité par
    // perturbation y lit / range sa référence (cf. `std_reliability::correct_std_pixels_cached`).
    orbit_cache: Option<&mut Option<Arc<ReferenceOrbitCache>>>,
) -> Option<RenderOutput> {
    let width = params.width as usize;
    let height = params.height as usize;
    let n = width * height;
    let mut iterations = vec![0u32; n];
    let mut zs = vec![Complex64::new(0.0, 0.0); n];
    let need_orbits = params.channels.enable_orbit_traps;
    let need_distances = params.channels.enable_distance_estimation;
    let mut orbits: Vec<Option<OrbitData>> = if need_orbits { vec![None; n] } else { Vec::new() };
    let mut distances = if need_distances { vec![f64::INFINITY; n] } else { Vec::new() };

    if width == 0 || height == 0 {
        return Some(RenderOutput::without_extras(iterations, zs));
    }

    // Diagnostic `[FRACTALL] path=std_f64 …` (même format que la perturbation,
    // consommé par l'axe profil du harness : sans lui un cas f64 standard
    // sortait `path=?` — on ne peut pas optimiser un path qu'on ne nomme pas).
    let t_render = std::time::Instant::now();
    // Pré-calcul de la matrice de rotation (None si rotation == 0 → no-op).
    let rot = params.transform_matrix();
    // Offset sous-pixel AA per-frame (unités de pixel, [0,0] hors AA).
    let [aa_dx, aa_dy] = params.sampling.aa_subpixel_offset;
    // AA par pixel (Cranley-Patterson F3) : prioritaire sur l'offset uniforme.
    // `None` hors AA → branche bit-identique. Largeur globale pour le hash pixel.
    let aa_jit = params.sampling.aa_jitter;
    let img_w = params.width as usize;

    // Noyau par LOTS (voies entrelacées, bit-identique au scalaire — cf.
    // `bytecode::interp_batch`) : la formule est compilée UNE fois ici, pas
    // deux fois par pixel comme le faisait `iterate_point`, et les points à
    // calculer d'une tuile sont itérés de front. Conditions : moteur bytecode,
    // formule mono-phase, aucun canal annexe (orbit traps / distance /
    // intérieur suivent dz point par point). Sinon : chemin scalaire inchangé.
    let batch_phase = batch_phase_for(params);
    // Traqueur de borne d'erreur du noyau par lots + correction des seuls
    // pixels signalés (chantier de correction n° 1, `render::std_reliability`).
    let tracking = batch_phase
        .as_ref()
        .and_then(|phase| crate::render::std_reliability::std_tracking_plan(params, phase));
    let flagged_all: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    // Types à boucle scalaire suivie (Barnsley — `render::scalar_reliability`).
    let scalar_track = if batch_phase.is_none() && !need_orbits && !need_distances {
        crate::render::scalar_reliability::plan(params)
    } else {
        None
    };
    let tracks_plane =
        (tracking.is_some() || scalar_track.is_some()) && params.plane_transform != PlaneTransform::Mu;
    // Même traitement par voies pour les types hors bytecode qui ont un noyau
    // (`render::scalar_batch`, bit-identique aux boucles scalaires).
    let scalar_batch =
        batch_phase.is_none() && std_batch_enabled() && crate::render::scalar_batch::supported(params);
    let batched = batch_phase.is_some() || scalar_batch;
    // Chemin scalaire restant (hybrides, canaux annexes, types hors bytecode) :
    // formule compilée une fois aussi.
    let scalar_formula = standard_formula(params);
    let is_julia = crate::fractal::bytecode::Formula::is_julia_for(params.fractal_type);
    // Points intérieurs : prouvés par blocs au lieu d'être itérés.
    use crate::fractal::bytecode::interior;
    let interior_map = interior::Map::of(params)
        .filter(|_| batch_phase.is_some() && params.iteration_max >= interior::MIN_ITERATIONS && interior::enabled());

    // Point f64 d'un pixel (plan compris) et erreur de la transformation de plan.
    let point_of = |i: usize, j: usize| {
        // AA par pixel (décorrélé) : prioritaire sur l'offset uniforme.
        let (jx, jy) = match aa_jit {
            Some((k, scale)) => crate::fractal::jitter::pixel_offset(img_w, i, j, k, scale),
            None => (aa_dx, aa_dy),
        };
        let dx = ((i as f64 + 0.5 + jx) / params.width as f64 - 0.5) * params.span_x;
        let dy = ((j as f64 + 0.5 + jy) / params.height as f64 - 0.5) * params.span_y;
        let (dx, dy) = match rot {
            Some((a, b, c, d)) => (a * dx + b * dy, c * dx + d * dy),
            None => (dx, dy),
        };
        let at = Complex64::new(params.center_x + dx, params.center_y + dy);
        let err = if tracks_plane { crate::render::std_reliability::plane_error(params.plane_transform, at) } else { 0.0 };
        (params.plane_transform.transform(at), err)
    };
    // Itère des pixels par lots ; les erreurs de plan ne sont lues que suivies.
    let iterate_cells = |cells: &[(usize, usize)]| {
        let (points, errors): (Vec<_>, Vec<_>) = cells.iter().map(|&(i, j)| point_of(i, j)).unzip();
        let errors = if tracks_plane { &errors[..] } else { &[] };
        match batch_phase.as_ref() {
            Some(phase) => iterate_lot(params, phase, is_julia, tracking.is_some(), &points, errors, params.iteration_max),
            None => crate::render::scalar_batch::iterate(params, &points, errors),
        }
    };
    // Un pixel signalé sera refait : inutile de le mener au bout en f64.
    let stop_flagged = scalar_track == Some(true) && crate::render::scalar_reliability::restarts_from_scratch(params);
    let corrected_directly = scalar_track == Some(true)
        || matches!(tracking, Some((crate::render::std_reliability::StdCorrection::GmpCapped, true)));
    let sink = tiles.and_then(|t| t.sink);
    let coarse = (batched && corrected_directly && xaos.is_none() && reuse.is_none() && sink.is_none())
        .then(|| Coarse::instead_of_f64(width, height, iterate_cells))
        .flatten();

    // G10.5 : file de tuiles priorité-centre (curseur en GUI). Les buffers
    // sont découpés en segments disjoints par tuile ; l'ordre d'exécution ne
    // change pas les valeurs (pixels indépendants).
    let priority = tiles.map(|t| t.priority).unwrap_or((0.5, 0.5));
    let grid = TileGrid::new(width, height, priority);
    let it_g = grid.split(&mut iterations);
    let zs_g = grid.split(&mut zs);
    let mut orb_g = need_orbits.then(|| grid.split(&mut orbits)).into_iter().flatten();
    let mut dist_g = need_distances.then(|| grid.split(&mut distances)).into_iter().flatten();
    let slots: Vec<_> = it_g
        .into_iter()
        .zip(zs_g)
        .map(|(it, z)| {
            let orb = orb_g.next().unwrap_or_default();
            let dist = dist_g.next().unwrap_or_default();
            std::sync::Mutex::new(Some((it, z, orb, dist)))
        })
        .collect();

    let completed =
        tiles::run_prioritized(&grid.order, &slots, cancel.as_ref(), &|id, tile_bufs| {
            let (mut it_rows, mut z_rows, mut orb_rows, mut dist_rows) = tile_bufs;
            let (x0, y0, tw, th) = grid.rect(id);
            if let Some(coarse) = &coarse {
                for dj in 0..th {
                    for di in 0..tw {
                        (it_rows[dj][di], z_rows[dj][di]) = coarse.at(x0 + di, y0 + dj);
                    }
                }
                if let Some(report) = tiles.and_then(|t| t.progress) {
                    report(tw * th);
                }
                return;
            }
            // Points de la tuile à itérer par lot + leur case (ligne, colonne).
            let mut batch_points: Vec<Complex64> = Vec::new();
            let mut batch_cells: Vec<(u32, u32)> = Vec::new();
            // Erreur de la transformation de plan (vide si Mu ou sans suivi).
            let mut batch_err: Vec<f64> = Vec::new();
            let mut scalar_flagged: Vec<usize> = Vec::new();
            if batched {
                batch_points.reserve(tw * th);
                batch_cells.reserve(tw * th);
            }
            for dj in 0..th {
                let j = y0 + dj;
                let iter_row = &mut it_rows[dj];
                let z_row = &mut z_rows[dj];
                let mut orbit_row = orb_rows.get_mut(dj);
                let mut dist_row = dist_rows.get_mut(dj);
                for di in 0..tw {
                    let i = x0 + di;
                    let iter = &mut iter_row[di];
                    let z = &mut z_row[di];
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
                    if let Some(reuse) = reuse.as_ref() {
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
                    let (z_pixel, plane_err) = point_of(i, j);
                    if tracks_plane {
                        batch_err.push(plane_err);
                    }
                    if batched {
                        batch_points.push(z_pixel);
                        batch_cells.push((dj as u32, di as u32));
                        continue;
                    }
                    if scalar_track.is_some() {
                        let (iteration, z_final, unreliable) =
                            crate::render::scalar_reliability::iterate_tracked_at(params, z_pixel, plane_err);
                        *iter = iteration;
                        *z = z_final;
                        if unreliable {
                            scalar_flagged.push(j * width + i);
                        }
                        continue;
                    }
                    let FractalResult {
                        iteration,
                        z: z_final,
                        orbit,
                        distance,
                    } = iterate_point_with_formula(
                        params,
                        scalar_formula.as_ref(),
                        z_pixel,
                    );
                    *iter = iteration;
                    *z = z_final;
                    if let Some(row) = orbit_row.as_deref_mut() {
                        row[di] = if compact_orbits {
                            orbit.filter(|_| iteration < params.iteration_max)
                                .map(OrbitData::reduce_for_color)
                        } else {
                            orbit
                        };
                    }
                    if let Some(row) = dist_row.as_deref_mut() {
                        row[di] = distance.unwrap_or(f64::INFINITY);
                    }
                }
            }
            if scalar_batch {
                let res = crate::render::scalar_batch::iterate_until_flagged(params, &batch_points, &batch_err, stop_flagged);
                for (&(dj, di), (it, z, unreliable)) in batch_cells.iter().zip(res) {
                    it_rows[dj as usize][di as usize] = it;
                    z_rows[dj as usize][di as usize] = z;
                    if unreliable && scalar_track.is_some() {
                        scalar_flagged.push((y0 + dj as usize) * width + x0 + di as usize);
                    }
                }
            }
            if !scalar_flagged.is_empty() {
                flagged_all
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(scalar_flagged);
            }
            if let Some(phase) = batch_phase.as_ref() {
                let run = |points: &[Complex64], errors: &[f64], cap: u32| {
                    iterate_lot(params, phase, is_julia, tracking.is_some(), points, errors, cap)
                };
                let results = match interior_map {
                    Some(map) => interior::settle(map, &batch_points, &batch_cells, &batch_err, params.iteration_max, run),
                    None => run(&batch_points, &batch_err, params.iteration_max),
                };
                let mut flagged = Vec::new();
                for (&(dj, di), (it, z, unreliable)) in batch_cells.iter().zip(results) {
                    it_rows[dj as usize][di as usize] = it;
                    z_rows[dj as usize][di as usize] = z;
                    if unreliable {
                        flagged.push((y0 + dj as usize) * width + x0 + di as usize);
                    }
                }
                if !flagged.is_empty() {
                    flagged_all.lock().unwrap_or_else(|e| e.into_inner()).extend(flagged);
                }
            }
            if let Some(report) = tiles.and_then(|t| t.progress) {
                report(tw * th);
            }
            if let Some(sink) = sink {
                sink(TileUpdate {
                    x0,
                    y0,
                    w: tw,
                    h: th,
                    iterations: tiles::collect_rows(&it_rows),
                    zs: tiles::collect_rows(&z_rows),
                    distances: if need_distances {
                        tiles::collect_rows(&dist_rows)
                    } else {
                        Vec::new()
                    },
                });
            }
        });
    drop(slots);

    if !completed {
        None
    } else {
        if coarse.is_some() {
            *flagged_all.lock().unwrap_or_else(|e| e.into_inner()) = (0..n).collect();
        }
        let mut left_out = Vec::new();
        if let Some(escalate) = scalar_track {
            let mut flagged = std::mem::take(&mut *flagged_all.lock().unwrap_or_else(|e| e.into_inner()));
            flagged.sort_unstable();
            if escalate {
                crate::render::scalar_reliability::correct(
                    params,
                    cancel.as_ref(),
                    &flagged,
                    &mut iterations,
                    &mut zs,
                    coarse.is_some().then_some(&mut left_out),
                    stop_flagged.then_some(&|px: &[usize]| {
                        iterate_cells(&px.iter().map(|&i| (i % width, i / width)).collect::<Vec<_>>())
                    }),
                )?;
            } else if perf_enabled() {
                eprintln!(
                    "[RELIABILITY-SCALAR] flagged={} ({:.3} %) observe-only",
                    flagged.len(),
                    100.0 * flagged.len() as f64 / n.max(1) as f64
                );
            }
        }
        if let Some((correction, escalate)) = tracking {
            let mut flagged = flagged_all.into_inner().unwrap_or_else(|e| e.into_inner());
            flagged.sort_unstable();
            if escalate {
                crate::render::std_reliability::correct_std_pixels_cached(
                    params,
                    correction,
                    cancel.as_ref(),
                    &flagged,
                    &mut iterations,
                    &mut zs,
                    orbit_cache,
                    coarse.is_some().then_some(&mut left_out),
                )?;
            } else if perf_enabled() {
                eprintln!(
                    "[RELIABILITY-STD] flagged={} ({:.3} %) observe-only",
                    flagged.len(),
                    100.0 * flagged.len() as f64 / n.max(1) as f64
                );
            }
        }
        // Pixels qu'aucun étage n'a garantis : leur valeur f64, due après tout.
        let late: Vec<_> = left_out
            .par_chunks(256)
            .map(|px| iterate_cells(&px.iter().map(|&i| (i % width, i / width)).collect::<Vec<_>>()))
            .collect();
        for (&i, (it, z, _)) in left_out.iter().zip(late.iter().flatten()) {
            (iterations[i], zs[i]) = (*it, *z);
        }
        if perf_enabled() {
            let dt = t_render.elapsed();
            print_fractall_summary(
                "std_f64",
                params.fractal_type,
                53,
                params.iteration_max,
                &iterations,
                n,
                dt,
                dt,
            );
        }
        Some(RenderOutput {
            density: None,
            iterations,
            zs,
            orbits,
            distances,
        })
    }
}

#[allow(dead_code)]
fn render_escape_time_gmp_cancellable(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
) -> Option<RenderOutput> {
    render_escape_time_gmp_cancellable_with_reuse(params, cancel, None, None, None)
}

fn render_escape_time_gmp_cancellable_with_reuse(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    reuse: Option<ReuseData<'_>>,
    xaos: Option<&XaosMap>,
    tiles: Option<&TileOpts>,
) -> Option<RenderOutput> {
    let width = params.width as usize;
    let height = params.height as usize;
    let n = width * height;
    let mut iterations = vec![0u32; n];
    let mut zs = vec![Complex64::new(0.0, 0.0); n];

    if width == 0 || height == 0 {
        return Some(RenderOutput::without_extras(iterations, zs));
    }

    let gmp = MpcParams::from_params(params);
    let hybrid = crate::fractal::bytecode::hybrid_formula(params);
    let prec = gmp.prec;
    let t_render = std::time::Instant::now();

    // IMPORTANT: Utiliser les String haute précision si disponibles pour préserver la précision GMP
    // aux zooms profonds (>e16). Sinon fallback sur f64 pour compatibilité.
    let center_x = if let Some(ref cx_hp) = params.center_x_hp {
        match Float::parse(cx_hp) {
            Ok(parse_result) => Float::with_val(prec, parse_result),
            Err(_) => {
                eprintln!("[PRECISION WARNING] Failed to parse center_x_hp, using f64 fallback");
                Float::with_val(prec, params.center_x)
            }
        }
    } else {
        Float::with_val(prec, params.center_x)
    };

    let center_y = if let Some(ref cy_hp) = params.center_y_hp {
        match Float::parse(cy_hp) {
            Ok(parse_result) => Float::with_val(prec, parse_result),
            Err(_) => {
                eprintln!("[PRECISION WARNING] Failed to parse center_y_hp, using f64 fallback");
                Float::with_val(prec, params.center_y)
            }
        }
    } else {
        Float::with_val(prec, params.center_y)
    };

    let span_x = if let Some(ref sx_hp) = params.span_x_hp {
        match Float::parse(sx_hp) {
            Ok(parse_result) => Float::with_val(prec, parse_result),
            Err(_) => {
                eprintln!("[PRECISION WARNING] Failed to parse span_x_hp, using f64 fallback");
                Float::with_val(prec, params.span_x)
            }
        }
    } else {
        Float::with_val(prec, params.span_x)
    };

    let span_y = if let Some(ref sy_hp) = params.span_y_hp {
        match Float::parse(sy_hp) {
            Ok(parse_result) => Float::with_val(prec, parse_result),
            Err(_) => {
                eprintln!("[PRECISION WARNING] Failed to parse span_y_hp, using f64 fallback");
                Float::with_val(prec, params.span_y)
            }
        }
    } else {
        Float::with_val(prec, params.span_y)
    };

    let width_f = Float::with_val(prec, params.width);
    let height_f = Float::with_val(prec, params.height);
    let half = Float::with_val(prec, 0.5);
    // Rotation : appliquée au delta pixel→centre avant d'ajouter center_x/y.
    let rot = params.transform_matrix();
    // Offset sous-pixel AA per-frame (unités de pixel, [0,0] hors AA).
    let [aa_dx, aa_dy] = params.sampling.aa_subpixel_offset;
    // AA par pixel (Cranley-Patterson F3) : prioritaire sur l'offset uniforme.
    let aa_jit = params.sampling.aa_jitter;
    let img_w = params.width as usize;

    // G10.5 : file de tuiles priorité-centre. Les pixels GMP sont lourds
    // (100 µs–ms) → poll d'annulation par ligne de tuile en plus du poll par
    // tuile de l'exécuteur.
    let priority = tiles.map(|t| t.priority).unwrap_or((0.5, 0.5));
    let sink = tiles.and_then(|t| t.sink);
    let grid = TileGrid::new(width, height, priority);
    let it_g = grid.split(&mut iterations);
    let zs_g = grid.split(&mut zs);
    let slots: Vec<_> = it_g
        .into_iter()
        .zip(zs_g)
        .map(|(it, z)| std::sync::Mutex::new(Some((it, z))))
        .collect();

    let completed =
        tiles::run_prioritized(&grid.order, &slots, cancel.as_ref(), &|id, tile_bufs| {
            let (mut it_rows, mut z_rows) = tile_bufs;
            let (x0, y0, tw, th) = grid.rect(id);
            for dj in 0..th {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                let j = y0 + dj;
                let mut j_f = Float::with_val(prec, j as u32);
                j_f += &half;
                if aa_dy != 0.0 {
                    j_f += aa_dy;
                }
                let mut y_ratio = j_f;
                y_ratio /= &height_f;
                y_ratio -= &half;
                let mut dy = span_y.clone();
                dy *= &y_ratio;
                let iter_row = &mut it_rows[dj];
                let z_row = &mut z_rows[dj];
                for di in 0..tw {
                    let i = x0 + di;
                    let iter = &mut iter_row[di];
                    let z = &mut z_row[di];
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
                    if let Some(reuse) = reuse.as_ref() {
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
                    let mut i_f = Float::with_val(prec, i as u32);
                    i_f += &half;
                    // AA par pixel : jx sur i_f, dy recomputé (jy dépend de i aussi).
                    // Hors AA per-pixel, `dy_ref` = le `dy` de la boucle externe →
                    // arithmétique GMP bit-identique.
                    let dy_pp;
                    let dy_ref: &Float = if let Some((k, scale)) = aa_jit {
                        let (jx, jy) = crate::fractal::jitter::pixel_offset(img_w, i, j, k, scale);
                        i_f += jx;
                        let mut jf = Float::with_val(prec, j as u32);
                        jf += &half;
                        jf += jy;
                        jf /= &height_f;
                        jf -= &half;
                        let mut d = span_y.clone();
                        d *= &jf;
                        dy_pp = d;
                        &dy_pp
                    } else {
                        if aa_dx != 0.0 {
                            i_f += aa_dx;
                        }
                        &dy
                    };
                    let mut x_ratio = i_f;
                    x_ratio /= &width_f;
                    x_ratio -= &half;
                    let mut dx = span_x.clone();
                    dx *= &x_ratio;
                    let (xg, yg) = match rot {
                        Some((a, b, c, d)) => {
                            let dx_r =
                                Float::with_val(prec, &dx * a) + Float::with_val(prec, dy_ref * b);
                            let dy_r =
                                Float::with_val(prec, &dx * c) + Float::with_val(prec, dy_ref * d);
                            (
                                Float::with_val(prec, &dx_r + &center_x),
                                Float::with_val(prec, &dy_r + &center_y),
                            )
                        }
                        None => (
                            Float::with_val(prec, &dx + &center_x),
                            Float::with_val(prec, dy_ref + &center_y),
                        ),
                    };
                    // IMPORTANT: Utiliser la version GMP de plane_transform pour éviter la perte de précision
                    // aux zooms profonds (>e16). La conversion GMP → f64 → GMP perdait toute la précision.
                    let z_gmp = complex_from_xy(prec, xg, yg);
                    let z_transformed = params.plane_transform.transform_gmp(&z_gmp, prec);
                    let z_pixel = z_transformed;
                    let (iter_val, z_final) = match hybrid.as_ref() {
                        Some(f) => iterate_formula_mpc(&gmp, f, &z_pixel),
                        None => iterate_point_mpc(&gmp, &z_pixel),
                    };
                    *iter = iter_val;
                    *z = complex_to_complex64(&z_final);
                }
            }
            if let Some(report) = tiles.and_then(|t| t.progress) {
                report(tw * th);
            }
            if let Some(sink) = sink {
                sink(TileUpdate {
                    x0,
                    y0,
                    w: tw,
                    h: th,
                    iterations: tiles::collect_rows(&it_rows),
                    zs: tiles::collect_rows(&z_rows),
                    distances: Vec::new(),
                });
            }
        });
    drop(slots);

    // Re-check : un cancel observé DANS une tuile (early-return par ligne)
    // peut ne pas être vu par l'exécuteur si la file était déjà vide.
    if !completed || cancel.load(Ordering::Relaxed) {
        None
    } else {
        if perf_enabled() {
            let dt = t_render.elapsed();
            print_fractall_summary(
                "std_gmp",
                params.fractal_type,
                prec,
                params.iteration_max,
                &iterations,
                n,
                dt,
                dt,
            );
        }
        // Le path GMP par-pixel ne produit ni orbites ni distances.
        Some(RenderOutput::without_extras(iterations, zs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::default_params_for_type;

    fn small_mandelbrot(width: u32, height: u32) -> FractalParams {
        let mut p = default_params_for_type(FractalType::Mandelbrot, width, height);
        p.iteration_max = 200;
        // Vue au bord du set : mélange intérieur/extérieur (tuiles hétérogènes).
        p.center_x = -0.7435;
        p.center_y = 0.1314;
        p.span_x = 0.05;
        p.span_y = 0.05 * height as f64 / width as f64;
        p
    }

    fn render_with_tiles(params: &FractalParams, tiles: Option<&TileOpts>) -> RenderOutput {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut cache: Option<Arc<ReferenceOrbitCache>> = None;
        let mut request = RenderRequest::new(params, &cancel);
        if let Some(tiles) = tiles {
            request = request.with_tiles(tiles);
        }
        render_request(request, &mut cache).expect("rendu non annulé")
    }

    #[test]
    fn progressive_newton_matches_direct_pixel_centers() {
        use crate::fractal::AlgorithmMode;

        let cancel = Arc::new(AtomicBool::new(false));
        for mode in [AlgorithmMode::StandardF64, AlgorithmMode::ReferenceGmp] {
            for jitter in [None, Some((2, 0.7))] {
                let mut p = default_params_for_type(FractalType::Newton, 24, 16);
                p.engine.algorithm_mode = mode;
                p.iteration_max = 30;
                p.sampling.aa_jitter = jitter;
                let mut coarse_params = p.clone();
                coarse_params.width /= 2;
                coarse_params.height /= 2;
                let coarse = render_with_tiles(&coarse_params, None);
                let direct = render_with_tiles(&p, None);
                let reuse = (
                    coarse.iterations.as_slice(),
                    coarse.zs.as_slice(),
                    coarse_params.width,
                    coarse_params.height,
                );
                let request = RenderRequest::new(&p, &cancel).with_progressive_reuse(reuse.into());
                let progressive = render_request(request, &mut None).unwrap();
                assert_eq!(progressive.iterations, direct.iterations);
                assert_eq!(progressive.zs, direct.zs);
            }
        }
    }

    #[test]
    fn resolved_wisdom_plan_preserves_render_output() {
        let params = small_mandelbrot(24, 16);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut automatic_cache = None;
        let automatic =
            render_request(RenderRequest::new(&params, &cancel), &mut automatic_cache).unwrap();

        let mut planned_cache = None;
        let planned = render_request(
            RenderRequest::new(&params, &cancel)
                .with_plan(crate::render::CpuRenderPlan::for_params(&params)),
            &mut planned_cache,
        )
        .unwrap();

        assert_eq!(planned.iterations, automatic.iterations);
        assert_eq!(planned.zs, automatic.zs);
        assert_eq!(planned.distances, automatic.distances);
        assert_eq!(planned.orbits.len(), automatic.orbits.len());
    }

    /// G5 : les wrappers synchrones MPC morts peuvent disparaître, mais les
    /// quatre types spéciaux doivent rester routés par le dispatcher GUI/CLI.
    #[test]
    fn density_and_lyapunov_types_remain_dispatchable() {
        for fractal_type in [
            FractalType::Buddhabrot,
            FractalType::Nebulabrot,
            FractalType::AntiBuddhabrot,
            FractalType::Lyapunov,
        ] {
            let mut p = default_params_for_type(fractal_type, 4, 3);
            p.iteration_max = 8;
            p.engine.use_gmp = false;
            let out = render_with_tiles(&p, None);
            if crate::fractal::density::is_density(fractal_type) {
                assert_eq!(out.density.as_ref().unwrap().channels[0].len(),12);
                assert!(out.iterations.is_empty() && out.zs.is_empty());
            } else {
                assert_eq!(out.iterations.len(),12); assert_eq!(out.zs.len(),12);
            }
        }
    }

    #[test]
    fn lyapunov_dispatch_honors_forced_precision() {
        use crate::fractal::AlgorithmMode;
        let mut p = default_params_for_type(FractalType::Lyapunov, 8, 6);
        p.iteration_max = 200;
        let cancel = Arc::new(AtomicBool::new(false));
        let (_, standard) = render_lyapunov_cancellable(&p, &cancel).unwrap();
        let (_, reference) = render_lyapunov_mpc_cancellable(&p, &cancel).unwrap();
        assert_ne!(standard, reference);

        p.engine.use_gmp = false;
        p.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
        assert_eq!(render_with_tiles(&p, None).zs, reference);
        p.engine.use_gmp = true;
        p.engine.algorithm_mode = AlgorithmMode::StandardF64;
        assert_eq!(render_with_tiles(&p, None).zs, standard);
    }

    #[test]
    fn newton_auto_preserves_pixels_on_a_deep_bailout_boundary() {
        use crate::fractal::{AlgorithmMode, ViewHp};
        let mut p = default_params_for_type(FractalType::Newton, 32, 8);
        p.iteration_max = 1;
        p.engine.precision_bits = 128;
        for zoom in ["1e100", "1e400"] {
            ViewHp::from_center_and_zoom("4", "0", zoom, 32, 8, 128)
                .unwrap()
                .write_to_params(&mut p);
            p.engine.algorithm_mode = AlgorithmMode::Auto;
            let auto = render_with_tiles(&p, None);
            assert!(auto.iterations.chunks_exact(32).all(|row| {
                row[..16].iter().all(|&n| n == 1) && row[16..].iter().all(|&n| n == 0)
            }));
            p.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
            let reference = render_with_tiles(&p, None);
            assert_eq!(auto.iterations, reference.iterations);
            assert_eq!(auto.zs, reference.zs);
            p.engine.algorithm_mode = AlgorithmMode::StandardF64;
            assert!(render_with_tiles(&p, None).iterations.iter().all(|&n| n == 0));
        }
    }

    #[test]
    fn newton_auto_resolves_pixels_near_a_change_of_ulp() {
        use crate::fractal::{AlgorithmMode, ViewHp};

        let mut params = default_params_for_type(FractalType::Newton, 8, 4);
        params.iteration_max = 1;
        ViewHp::from_center_and_zoom("-4", "0", "2e15", 8, 4, 128)
            .unwrap()
            .write_to_params(&mut params);
        params.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
        let reference = render_with_tiles(&params, None);
        for row in reference.iterations.chunks_exact(8) {
            assert_eq!(row, [0, 0, 0, 0, 1, 1, 1, 1]);
        }
        params.engine.algorithm_mode = AlgorithmMode::Auto;
        let auto = render_with_tiles(&params, None);
        assert_eq!(auto.iterations, reference.iterations);
        assert_eq!(auto.zs, reference.zs);
    }

    /// G5 `RenderOutput` : sémantique des canaux — un canal non demandé est
    /// ABSENT (Vec vide, « non produit »), un canal demandé a exactement
    /// width×height entrées. La colorisation vérifiée
    /// (`io::png::colorize_output`) distingue « produit » de « jeté » sur ce
    /// contrat.
    #[test]
    fn channels_absent_unless_produced() {
        let mut p = small_mandelbrot(24, 16);
        let n = 24 * 16;
        let out = render_with_tiles(&p, None);
        assert_eq!(out.iterations.len(), n);
        assert_eq!(out.zs.len(), n);
        assert!(out.orbits.is_empty(), "orbits non demandées ⇒ canal absent");
        assert!(
            out.distances.is_empty(),
            "distances non demandées ⇒ canal absent"
        );

        p.channels.enable_orbit_traps = true;
        p.channels.enable_distance_estimation = true;
        let out = render_with_tiles(&p, None);
        assert_eq!(out.orbits.len(), n, "orbits demandées ⇒ canal complet");
        assert_eq!(
            out.distances.len(),
            n,
            "distances demandées ⇒ canal complet"
        );
    }

    #[test]
    fn compact_orbits_recolor_like_complete_trajectories() {
        use crate::fractal::OutColoringMode;
        use crate::io::png::colorize_output;
        let mut p = small_mandelbrot(53, 31);
        p.channels.enable_orbit_traps = true;
        let cancel = Arc::new(AtomicBool::new(false));
        let full = render_with_tiles(&p, None);
        let reduced = render_request(
            RenderRequest::new(&p, &cancel).with_compact_orbits(),
            &mut None,
        ).unwrap();
        assert!(full.orbits.iter().flatten().any(|o| o.points.len() > 5));
        assert!(reduced.orbits.iter().flatten().any(|o| !o.is_empty()));
        assert!(reduced.orbits.iter().flatten().all(|o| o.points.capacity() == 0));
        for mode in [OutColoringMode::OrbitTraps, OutColoringMode::Wings] {
            p.color.out_coloring_mode = mode;
            assert_eq!(colorize_output(&p, &full).unwrap(), colorize_output(&p, &reduced).unwrap());
        }
    }

    /// Bord où le f64 est faux presque partout : l'étage sauté ne change aucun
    /// compte (un flux de tuiles, lui, le garde).
    #[test]
    fn skipping_the_f64_stage_changes_no_count() {
        use crate::fractal::{default_params_for_type, FractalType};
        for (ft, x, y) in [(FractalType::BurningShip, -0.857635498046875, -0.591802978515625), (FractalType::Multibrot, -0.484954833984375, -0.594500732421875)] {
            let mut p = default_params_for_type(ft, 256, 144);
            (p.center_x, p.center_y, p.span_x, p.span_y) = (x, y, 4e-9, 2.25e-9);
            p.iteration_max = 1200;
            let sink = |_: TileUpdate| {};
            let opts = TileOpts { progress: None, priority: (0.5, 0.5), sink: Some(&sink) };
            let (skipped, kept) = (render_with_tiles(&p, None), render_with_tiles(&p, Some(&opts)));
            assert!(skipped.iterations.iter().filter(|&&n| n < 1200).count() > 1000, "{ft:?}");
            assert_eq!(skipped.iterations, kept.iterations, "{ft:?}");
        }
    }

    /// G10.5 : l'ordre des tuiles ne change pas les pixels — un rendu avec
    /// priorité coin == priorité centre == sans opts, bit-exact. Dimensions
    /// non multiples de la tuile pour couvrir les bords.
    #[test]
    fn tiled_render_identical_across_priorities() {
        let params = small_mandelbrot(97, 61);
        let base = render_with_tiles(&params, None);
        for prio in [(0.0, 0.0), (1.0, 1.0), (0.13, 0.87)] {
            let opts = TileOpts {
            progress: None,
                priority: prio,
                sink: None,
            };
            let r = render_with_tiles(&params, Some(&opts));
            assert_eq!(
                base.iterations, r.iterations,
                "iterations divergent (priorité {prio:?})"
            );
            assert_eq!(base.zs, r.zs, "zs divergent (priorité {prio:?})");
        }
    }

    /// G6 — AA par pixel (Cranley-Patterson F3) : l'offset `aa_jitter` traverse
    /// bien le mapping pixel→c du path de rendu, est déterministe, décale
    /// réellement l'échantillonnage (≠ rendu non-jitteré), et VARIE par pixel
    /// (≠ un simple offset uniforme de grille — la signature de la décorrélation
    /// spatiale). Verrou du câblage render-level ; le math est verrouillé dans
    /// `fractal::jitter`.
    #[test]
    fn aa_jitter_flows_through_and_is_deterministic() {
        let mut base_p = small_mandelbrot(80, 64);
        base_p.sampling.aa_jitter = None;
        let base = render_with_tiles(&base_p, None);

        // Déterministe : même sample rendu deux fois → bit-identique.
        let mut p = base_p.clone();
        p.sampling.aa_jitter = Some((1, 1.0));
        let a = render_with_tiles(&p, None);
        let a2 = render_with_tiles(&p, None);
        assert_eq!(
            a.iterations, a2.iterations,
            "AA par pixel non déterministe (iterations)"
        );
        assert_eq!(a.zs, a2.zs, "AA par pixel non déterministe (zs)");

        // L'offset décale l'échantillonnage → diffère du rendu non-jitteré.
        assert_ne!(
            base.iterations, a.iterations,
            "aa_jitter n'a rien décalé (offset ignoré ?)"
        );

        // Décorrélation spatiale : un offset UNIFORME de grille (aa_subpixel_offset)
        // décalerait tous les pixels du même vecteur ; la version par pixel produit
        // un motif différent d'un décalage uniforme équivalent.
        let mut u = base_p.clone();
        let (ux, uy) = crate::fractal::jitter::pixel_offset(80, 40, 32, 1, 1.0);
        u.sampling.aa_subpixel_offset = [ux, uy];
        let uniform = render_with_tiles(&u, None);
        assert_ne!(
            uniform.iterations, a.iterations,
            "AA par pixel identique à un offset uniforme (décorrélation absente ?)"
        );

        // Deux samples différents → motifs différents (k traverse Halton).
        let mut p2 = base_p.clone();
        p2.sampling.aa_jitter = Some((2, 1.0));
        let b = render_with_tiles(&p2, None);
        assert_ne!(
            a.iterations, b.iterations,
            "samples k=1 et k=2 identiques (k ignoré ?)"
        );
    }

    /// G10.5 : le sink reçoit chaque pixel exactement une fois, avec les mêmes
    /// valeurs que le buffer final.
    #[test]
    fn tile_sink_covers_every_pixel_once_with_final_values() {
        let params = small_mandelbrot(97, 61);
        let n = (params.width * params.height) as usize;
        let collected: std::sync::Mutex<Vec<TileUpdate>> = std::sync::Mutex::new(Vec::new());
        let sink = |u: TileUpdate| {
            collected.lock().unwrap().push(u);
        };
        let opts = TileOpts {
            progress: None,
            priority: (0.5, 0.5),
            sink: Some(&sink),
        };
        let out = render_with_tiles(&params, Some(&opts));
        let (iters, zs) = (out.iterations, out.zs);

        let mut seen = vec![0u8; n];
        let w = params.width as usize;
        for u in collected.lock().unwrap().iter() {
            assert_eq!(u.iterations.len(), u.w * u.h);
            assert_eq!(u.zs.len(), u.w * u.h);
            for dj in 0..u.h {
                for di in 0..u.w {
                    let idx = (u.y0 + dj) * w + u.x0 + di;
                    seen[idx] += 1;
                    assert_eq!(u.iterations[dj * u.w + di], iters[idx]);
                    assert_eq!(u.zs[dj * u.w + di], zs[idx]);
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "couverture sink non exacte");
    }
    /// G10.5 — diagnostic (non-CI) : la zone prioritaire (quart d'image autour
    /// du point) est complète bien avant la fin du rendu. Mesure le ratio
    /// t(zone prioritaire)/t(total) avec priorité coin haut-gauche.
    /// `cargo test --release --bin fractall-cli tile_priority_first_paint_diagnostic -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn tile_priority_first_paint_diagnostic() {
        let mut params = small_mandelbrot(768, 576);
        params.iteration_max = 20_000;
        let t0 = std::time::Instant::now();
        let events: std::sync::Mutex<Vec<(f64, usize, usize)>> = std::sync::Mutex::new(Vec::new());
        let sink = |u: TileUpdate| {
            events.lock().unwrap().push((
                t0.elapsed().as_secs_f64(),
                u.x0 + u.w / 2,
                u.y0 + u.h / 2,
            ));
        };
        let prio = (0.0f64, 0.0f64);
        let opts = TileOpts {
            progress: None,
            priority: prio,
            sink: Some(&sink),
        };
        let _ = render_with_tiles(&params, Some(&opts));
        let total = t0.elapsed().as_secs_f64();
        let (w, h) = (params.width as f64, params.height as f64);
        let radius = 0.25 * w.hypot(h);
        let t_zone = events
            .lock()
            .unwrap()
            .iter()
            .filter(|(_, cx, cy)| {
                let dx = *cx as f64 - prio.0 * w;
                let dy = *cy as f64 - prio.1 * h;
                (dx * dx + dy * dy).sqrt() <= radius
            })
            .map(|(t, _, _)| *t)
            .fold(0.0f64, f64::max);
        println!(
            "[G10.5] zone prioritaire (r={radius:.0}px autour du coin) complète à {t_zone:.3}s / total {total:.3}s = {:.0}%",
            100.0 * t_zone / total
        );
        assert!(t_zone <= total);
    }
}
