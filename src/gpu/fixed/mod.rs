//! Étages directs en virgule fixe sur la carte graphique (2026-12-26).
//!
//! Le bord chaotique d'une famille à pliage exige des centaines de bits par
//! pixel : c'est le calcul le plus long de l'application, et il est tout entier
//! en ENTIERS. La carte rend donc les mêmes chiffres que le processeur, 13 à 18
//! fois plus vite que ses seize fils (RTX 4060 Ti contre i7-10700F).
//!
//! La garantie est celle de `bytecode::direct_fixed` : la borne d'erreur suit
//! l'orbite (f32 arrondis vers le haut), et c'est l'hôte, en f64, qui juge une
//! évasion. Un pixel que la carte ne tranche pas est refait par le processeur.
//! À chaque appel un échantillon est comparé au processeur : au premier
//! désaccord la carte n'est plus utilisée.
//!
//! Rien n'est allumé sans [`allow`] : les binaires le font (sauf `--no-gpu`),
//! les tests et les juges restent sur le processeur.

mod blocks;
mod wgsl;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use num_complex::Complex64;

use crate::fractal::bytecode::direct_dd::{DirectDdResult, E_MAX, NORM_REL};
use crate::fractal::bytecode::direct_fixed::{self as fx, Map};
use crate::fractal::perturbation::perf_enabled;

/// Pixels en dessous desquels une carte ordinaire n'est pas pleine.
const FULL_LOAD: f64 = 2048.0;
/// Largeurs qui ont un noyau. Au-delà de [`UNROLLED`], le noyau déroulé déborde des
/// registres et met des secondes à compiler : produit par tuiles (`blocks`), que les
/// multiples de 12 moins un remplissent au mieux.
const LEVELS: [usize; 17] = [250, 215, 191, 167, 143, 119, 98, 80, 66, 54, 44, 36, 28, 22, 18, 13, 9];
const SHORTEST: usize = 5;
const UNROLLED: usize = 98;
/// Largeur à partir de laquelle Barnsley va par sauts (en dessous, aussi vite déroulé).
const JUMPS_FROM: usize = 28;
/// Noyau de la racine : une dizaine de produits par pas, trop long à compiler
/// au-delà.
const ROOT_WIDEST: usize = 28;
/// Durée visée d'un envoi : la carte affiche aussi le bureau.
const TARGET: Duration = Duration::from_millis(8);
/// Pas entre deux lectures de la carte.
const ROUND: u32 = 128;
/// Pixels en vol au plus, et octets d'un tampon de chiffres. Au-delà de ~170 Mio
/// la carte (RTX 4060 Ti, 16 Gio) tombe d'un coup à un dixième de sa vitesse :
/// 737 000 pixels à 98 chiffres, 87 s par lots de 196 Mio, 7 s par lots de 128 ; à
/// 118 chiffres 20 s par lots de 128, 2,5 s par lots de 64.
const MAX_SLOTS: usize = 1 << 18;
const MAX_BYTES: usize = 64 << 20;
/// Travail (ns·fil) sous lequel réveiller la carte ne vaut pas la peine, la
/// première fois puis ensuite.
const WORTH_START: f64 = 1.2e10;
const WORTH: f64 = 3e9;
/// Pixels en dessous desquels le processeur finit avant : la carte met autant de
/// temps pour un pixel que pour mille (points d'équilibre mesurés : 117 pixels à
/// 18 chiffres, 155 à 36).
const FEWEST: usize = 192;
/// Avantage que la carte doit avoir montré pour que son travail compte moins.
const EDGE: f64 = 6.0;
/// Pixels comparés au processeur à chaque appel.
const CHECKED: usize = 48;

static ALLOWED: AtomicBool = AtomicBool::new(false);
/// Panne ou désaccord : plus jamais la carte dans ce processus.
static BROKEN: AtomicBool = AtomicBool::new(false);
/// Carte plus lente que le processeur (puce intégrée) : inutile, sans être fausse.
static SLOW: AtomicBool = AtomicBool::new(false);
/// Carte mesurée [`EDGE`] fois plus rapide que le processeur, au moins.
static FAST: AtomicBool = AtomicBool::new(false);
static ENGINE: OnceLock<Option<Mutex<Engine>>> = OnceLock::new();

/// `FRACTALL_GPU_FIXED`, lu une fois : `0` coupe la carte, `all` l'emploie même
/// pour un travail minuscule (vérification).
fn mode() -> &'static str {
    static MODE: OnceLock<String> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("FRACTALL_GPU_FIXED").unwrap_or_default())
}

/// Autorise l'usage de la carte (`FRACTALL_GPU_FIXED=0` l'emporte).
pub fn allow(on: bool) {
    ALLOWED.store(on && !matches!(mode(), "0" | "off"), Ordering::Relaxed);
}

/// Part du prix du processeur que coûte un étage mené par la carte.
pub(crate) fn price() -> f64 {
    if FAST.load(Ordering::Relaxed) && !SLOW.load(Ordering::Relaxed) { 1.0 / EDGE } else { 1.0 }
}

/// La carte peut-elle servir `map` à `width` chiffres pour ces pixels et ce travail
/// (ns·fil, modèle de `long_stages`) ?
pub(crate) fn worth(map: Map, width: usize, pixels: usize, work: f64) -> bool {
    let start = if ENGINE.get().is_some() { WORTH } else { WORTH_START };
    ALLOWED.load(Ordering::Relaxed)
        && !BROKEN.load(Ordering::Relaxed)
        && !SLOW.load(Ordering::Relaxed)
        && ((work >= start && pixels >= FEWEST) || mode() == "all")
        && width <= widest(map)
        && wgsl::supported(map)
}

/// Plus grande largeur que la carte mène bien.
fn widest(map: Map) -> usize {
    match map {
        Map::HalfPower(_) => ROOT_WIDEST,
        _ if blocks::supported(map) => LEVELS[0],
        _ => UNROLLED,
    }
}

/// Pixels par envoi. (Barnsley par sauts : les puissances de `c` prennent la place.)
fn batch(map: Map, width: usize, max_bytes: usize) -> usize {
    if jumps(map, width) {
        return max_bytes / (8 * width * blocks::JUMP as usize);
    }
    MAX_SLOTS.min(max_bytes / (8 * width)) / if width > UNROLLED { 2 } else { 1 }
}

/// Barnsley par sauts à partir de `width` chiffres ?
fn jumps(map: Map, width: usize) -> bool {
    matches!(map, Map::Barnsley) && width >= JUMPS_FROM
}

/// La carte répond-elle ? (La démarre au premier appel.) Sans elle `worth` ne le
/// sait qu'après un essai.
pub(crate) fn ready() -> bool {
    ENGINE.get_or_init(|| start().map(Mutex::new)).is_some()
}

/// Compile de front les noyaux de toutes ces largeurs : l'une après l'autre,
/// chacune attendait la sienne (jusqu'à 4 s la première fois sur une machine).
pub(crate) fn prepare(map: Map, widths: &[usize]) {
    let mut all: Vec<usize> = widths.iter().flat_map(|&w| levels(w)).collect();
    all.sort_unstable();
    all.dedup();
    if let Some(mut engine) = ENGINE.get_or_init(|| start().map(Mutex::new)).as_ref().and_then(|e| e.try_lock().ok()) {
        let _ = engine.compile(map, &all);
    }
}

/// Pixels par envoi à `width` chiffres.
pub(crate) fn slots(map: Map, width: usize) -> usize {
    let most = ENGINE.get().and_then(|e| e.as_ref()?.try_lock().ok().map(|e| e.max_bytes)).unwrap_or(MAX_BYTES / 2);
    batch(map, width, most)
}

/// Produit par tuiles ?
fn tiled(map: Map, n: usize) -> bool {
    (n > UNROLLED && blocks::supported(map)) || jumps(map, n)
}

fn source(map: Map, n: usize) -> Option<String> {
    if tiled(map, n) { Some(blocks::shader(map, n)) } else { wgsl::shader(map, n) }
}

struct Engine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    max_bytes: usize,
    pipelines: HashMap<(String, usize), Arc<wgpu::ComputePipeline>>,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    slots: u32,
    lo: u32,
    steps: u32,
    itmax: u32,
    count: u32,
    limit: i32,
    drop: i32,
    near2: f32,
    /// z part du point (Julia, Barnsley), et la constante est la graine.
    from_point: u32,
    julia: u32,
    /// Début des ordonnées et de la graine dans la table des nombres.
    ys: u32,
    others: u32,
    first: u32,
    /// Pas au plus d'un saut, et puissances de `c` à calculer.
    jump: u32,
    build: u32,
    pad: u32,
}

/// Points d'un étage : tables d'abscisses et d'ordonnées (une par colonne et par
/// ligne, ou une par pixel), et la place de chacun. Les absents ne servent pas.
#[derive(Clone, Copy)]
pub(crate) struct Points<'a> {
    pub xs: &'a [Option<Vec<i64>>],
    pub ys: &'a [Option<Vec<i64>>],
    pub at: &'a [(u32, u32)],
}

impl<'a> Points<'a> {
    pub fn get(&self, k: usize) -> Vec2<'a> {
        let (i, j) = self.at[k];
        (self.xs[i as usize].as_deref().unwrap_or(&[]), self.ys[j as usize].as_deref().unwrap_or(&[]))
    }
}

fn start() -> Option<Engine> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: super::select_backends_for_platform(),
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    // Une carte émulée (llvmpipe) ou sans entiers de 64 bits n'apporte rien.
    let real = !matches!(adapter.get_info().device_type, wgpu::DeviceType::Cpu);
    if !real || !adapter.features().contains(wgpu::Features::SHADER_INT64) {
        return None;
    }
    let max_bytes = (adapter.limits().max_storage_buffer_binding_size as usize).min(MAX_BYTES);
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("fixed-point"),
        required_features: wgpu::Features::SHADER_INT64,
        required_limits: wgpu::Limits {
            max_storage_buffer_binding_size: max_bytes as _,
            max_buffer_size: max_bytes as u64,
            max_compute_workgroup_storage_size: adapter.limits().max_compute_workgroup_storage_size,
            ..Default::default()
        },
        ..Default::default()
    }))
    .ok()?;
    // (Le défaut de wgpu est une panique.)
    device.on_uncaptured_error(Arc::new(|e: wgpu::Error| give_up(&format!("{e}"))));
    Some(Engine { device, queue, max_bytes, pipelines: HashMap::new() })
}

fn give_up(why: &str) {
    if !BROKEN.swap(true, Ordering::Relaxed) {
        let why: String = why.chars().take(300).collect();
        eprintln!("[GPU-FIXED] disabled, the processor takes over: {why}");
    }
}

/// [`fx::iterate_wide`] sur la carte. `None` : elle n'est pas disponible, ou
/// `cancel` ; rien n'est alors calculé. `cpu_ns` : prix d'une itération pour tout
/// le processeur.
#[allow(clippy::too_many_arguments)]
pub(crate) fn iterate_wide<'a>(
    map: Map<'a>,
    width: usize,
    points: Points<'a>,
    other: Vec2<'a>,
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    cpu_ns: f64,
    cancel: &AtomicBool,
) -> Option<Vec<DirectDdResult>> {
    let len = points.at.len();
    if !map.supported(bailout) || len == 0 {
        return None;
    }
    // `try_lock` : attendre bloquerait un fil rayon sur un autre rendu.
    let mut engine = ENGINE.get_or_init(|| start().map(Mutex::new)).as_ref()?.try_lock().ok()?;
    let job = Job { map, width, points, other, julia, iteration_max, bailout };
    let t = Instant::now();
    let levels = levels(width);
    engine.compile(map, &levels)?;
    let compiled = t.elapsed();
    let slots = batch(map, width, engine.max_bytes);
    // L'échantillon de contrôle, pendant que la carte travaille.
    let checked: Vec<usize> = (0..len).step_by((len / CHECKED).max(1)).collect();
    let on_cpu = |picked: &[usize]| {
        let at = |k: usize| points.get(picked[k]);
        fx::iterate_wide(map, width, picked.len(), &at, other, julia, iteration_max, bailout, cancel)
    };
    let run = || {
        let mut out: Vec<Option<DirectDdResult>> = Vec::with_capacity(len);
        for first in (0..len).step_by(slots) {
            out.extend(engine.run(&job, &levels, first..(first + slots).min(len), cancel)?);
        }
        Some((out, (t.elapsed() - compiled).as_secs_f64()))
    };
    let (ran, check) = std::thread::scope(|s| {
        let check = s.spawn(|| on_cpu(&checked));
        (run(), check.join())
    });
    drop(engine);
    let ((mut out, took), Ok(check)) = (ran?, check) else { return None };
    let done: u64 = out.iter().flatten().map(|r| r.iteration as u64).sum();
    // (Sur un travail minuscule la mesure ne dit rien, et peu de pixels ne remplissent
    // pas la carte : elle en mènerait davantage dans le même temps.)
    let filled = (len as f64 / FULL_LOAD).min(1.0);
    let cpu_time = done as f64 * cpu_ns * 1e-9;
    if took * filled * EDGE < cpu_time {
        FAST.store(true, Ordering::Relaxed);
    }
    if took > 0.2 && took * filled > cpu_time {
        SLOW.store(true, Ordering::Relaxed);
        if perf_enabled() {
            eprintln!("[GPU-FIXED] slower than the processor: not used any more");
        }
    }
    // Pixels laissés par la carte.
    let left: Vec<usize> = (0..len).filter(|&k| out[k].is_none() && checked.binary_search(&k).is_err()).collect();
    let redone = on_cpu(&left);
    if cancel.load(Ordering::Relaxed) || BROKEN.load(Ordering::Relaxed) {
        return None;
    }
    for (&k, r) in left.iter().zip(&redone).chain(checked.iter().zip(&check)) {
        match out[k] {
            None => out[k] = Some(*r),
            Some(g) if g.reliable && r.reliable && g.iteration != r.iteration => {
                give_up(&format!("pixel count {} instead of {}", g.iteration, r.iteration));
                return None;
            }
            _ => {}
        }
    }
    if perf_enabled() {
        eprintln!(
            "[GPU-FIXED] digits={width} px={len} left={} compile={:.3}s total={:.3}s",
            left.len(),
            compiled.as_secs_f64(),
            t.elapsed().as_secs_f64()
        );
    }
    out.into_iter().collect()
}

/// Paliers à partir de `width` : chacun au moins 15 % plus court.
fn levels(width: usize) -> Vec<usize> {
    let mut all = vec![width];
    for w in LEVELS.into_iter().chain([SHORTEST]) {
        if 100 * w <= 85 * all[all.len() - 1] {
            all.push(w);
        }
    }
    all
}

struct Job<'a> {
    map: Map<'a>,
    width: usize,
    points: Points<'a>,
    other: Vec2<'a>,
    julia: bool,
    iteration_max: u32,
    bailout: f64,
}

/// Verdict de l'hôte sur un pixel arrêté.
enum Verdict {
    Done(DirectDdResult),
    /// Encore dans le cercle, borne petite : l'orbite reprend.
    Resume,
    Undecided,
}

impl Job<'_> {
    /// Mêmes tests que `direct_fixed::drive`, sur `|z|` et la borne en f64.
    fn judge(&self, st: u32, r: &[u32], n: usize) -> Verdict {
        let digits = |k: usize| {
            let d = |i: usize| r[k + i] as i32 as f64;
            let w = 1.0 / (1u64 << 28) as f64;
            d(0) + w * (d(1) + w * d(2))
        };
        let (x, y) = (digits(3), digits(6));
        let err = f32::from_bits(r[1]) as f64 * 2f64.powi((r[2] as i32 - fx::frac_bits(n) as i32).clamp(-1000, 1000));
        let result = |reliable| Verdict::Done(DirectDdResult { iteration: r[0], z: Complex64::new(x, y), reliable });
        let (norm, tail) = (x.hypot(y), 2f64.powi(-56));
        // Un arrêt pour jugement PILE au plafond n'a plus de pas à faire : repris, il
        // rendait un compte de plafond + 1.
        if st == wgsl::CAP || (r[0] >= self.iteration_max && st != wgsl::UNDECIDED) {
            result(true)
        } else if st == wgsl::UNDECIDED || !err.is_finite() {
            Verdict::Undecided
        } else if norm * (1.0 - NORM_REL) - tail - err >= self.bailout {
            result(err < E_MAX.max(0.01 * norm))
        } else if err >= 0.98 * E_MAX {
            // (Le noyau s'arrête à 0,99·E_MAX.)
            result(false)
        } else if norm * (1.0 + NORM_REL) + tail + err >= self.bailout || st != wgsl::JUDGE + self.last_phase() {
            // Le cercle passe à moins de l'erreur, ou l'arrêt est au milieu d'un
            // cycle de phases.
            Verdict::Undecided
        } else {
            Verdict::Resume
        }
    }

    /// La racine ne part pas de 0 : premier pas fait d'office, z = c.
    fn first_step(&self) -> bool {
        let nil = |v: Vec2| v.0.iter().chain(v.1).all(|&d| d == 0);
        matches!(self.map, Map::HalfPower(_)) && !self.julia && nil(self.other)
    }

    /// L'orbite part-elle du point du pixel ?
    fn from_point(&self) -> bool {
        self.julia || matches!(self.map, Map::Barnsley) || self.first_step()
    }

    fn last_phase(&self) -> u32 {
        if let Map::Phases(p) = self.map { p.len() as u32 - 1 } else { 0 }
    }

    /// Le départ est-il à juger par l'hôte (déjà sur le cercle ou dehors, ou
    /// exactement sur l'axe où la carte change de branche) ?
    fn odd_start(&self, (x, y): (&[i64], &[i64])) -> bool {
        let f = |a: &[i64]| a[a.len() - 1] as f64 + a[a.len() - 2] as f64 / (1u64 << 28) as f64;
        let axis = match self.map {
            Map::Phases(_) => false,
            Map::Barnsley => x.iter().all(|&d| d == 0),
            Map::HalfPower(_) => y.iter().all(|&d| d == 0),
        };
        axis || f(x).hypot(f(y)) >= self.bailout - 1e-2
    }
}

impl Engine {
    /// Noyaux manquants, compilés de front (le pilote les garde sur disque).
    fn compile(&mut self, map: Map, levels: &[usize]) -> Option<()> {
        let key = wgsl::key(map);
        let missing: Vec<usize> =
            levels.iter().copied().filter(|&n| !self.pipelines.contains_key(&(key.clone(), n))).collect();
        let sources: Vec<String> = missing.iter().map(|&n| source(map, n)).collect::<Option<_>>()?;
        let device = &self.device;
        // Fils à part : un fil rayon volerait un pixel qui demande la carte.
        let built: Vec<_> = std::thread::scope(|s| {
            let all: Vec<_> = sources
                .into_iter()
                .map(|source| {
                    s.spawn(move || {
                        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("fixed-point"),
                            source: wgpu::ShaderSource::Wgsl(source.into()),
                        });
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("fixed-point"),
                            layout: None,
                            module: &module,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
                            cache: None,
                        })
                    })
                })
                .collect();
            all.into_iter().map(|h| h.join().ok()).collect()
        });
        for (n, p) in missing.into_iter().zip(built) {
            self.pipelines.insert((key.clone(), n), Arc::new(p?));
        }
        (!BROKEN.load(Ordering::Relaxed)).then_some(())
    }

    /// `len` points à partir de `first`, tous paliers. Un pixel `None` revient
    /// au processeur.
    fn run(
        &self,
        job: &Job,
        levels: &[usize],
        range: std::ops::Range<usize>,
        cancel: &AtomicBool,
    ) -> Option<Vec<Option<DirectDdResult>>> {
        let (device, w, began) = (&self.device, job.width, Instant::now());
        let (points, len) = (Points { at: &job.points.at[range.clone()], ..job.points }, range.len());
        let mut out = vec![None; len];
        let buffer = |bytes: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fixed-point"),
                size: (bytes as u64).max(256).next_multiple_of(16),
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        // Abscisses, ordonnées, graine : `w` chiffres chacune.
        let (nx, ny) = (points.xs.len(), points.ys.len());
        let mut table = vec![0i32; w * (nx + ny + 2)];
        let other = [Some(job.other.0), Some(job.other.1)];
        let numbers = points.xs.iter().chain(points.ys).map(|v| v.as_deref()).chain(other);
        for (to, from) in table.chunks_exact_mut(w).zip(numbers) {
            for (t, &d) in to.iter_mut().zip(from.unwrap_or(&[])) {
                *t = d as i32;
            }
        }
        if 4 * table.len() > self.max_bytes {
            return None;
        }
        let (zs, cs) = (buffer(8 * w * len, U::STORAGE), buffer(4 * table.len(), U::STORAGE | U::COPY_DST));
        let at = buffer(8 * len, U::STORAGE | U::COPY_DST);
        let spots: Vec<[u32; 2]> = points.at.iter().map(|p| [p.0, p.1]).collect();
        self.queue.write_buffer(&cs, 0, bytemuck::cast_slice(&table));
        self.queue.write_buffer(&at, 0, bytemuck::cast_slice(&spots));
        let list = buffer(4 * len, U::STORAGE | U::COPY_DST);
        let state = buffer(16 * len, U::STORAGE | U::COPY_DST);
        let words = 1 + wgsl::DETAIL;
        let report = buffer(4 * words * len, U::STORAGE | U::COPY_SRC);
        let back = buffer(4 * words * len, U::MAP_READ | U::COPY_DST);
        // Puissances de `c` (Barnsley par sauts).
        let pw = buffer(if jumps(job.map, w) { 8 * w * len * blocks::JUMP as usize } else { 0 }, U::STORAGE);
        // Premier envoi d'une salve, puis les suivants.
        let uniforms = [0; 2].map(|_| buffer(std::mem::size_of::<Params>(), U::UNIFORM | U::COPY_DST));

        // Départ tronqué : deux unités.
        let begin = [2f32.to_bits(), 0u32, job.first_step() as u32, wgsl::START];
        self.queue.write_buffer(&state, 0, bytemuck::cast_slice(&vec![begin; len]));

        let key = wgsl::key(job.map);
        let stages: Vec<_> = levels
            .iter()
            .map(|&n| {
                let pipeline = self.pipelines.get(&(key.clone(), n))?.clone();
                let groups = uniforms.each_ref().map(|uniform| {
                    let all = [uniform, &zs, &cs, &list, &state, &report, &at, &pw];
                    let entries: Vec<_> = all[..if jumps(job.map, n) { 8 } else { 7 }]
                        .iter()
                        .enumerate()
                        .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
                        .collect();
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("fixed-point"),
                        layout: &pipeline.get_bind_group_layout(0),
                        entries: &entries,
                    })
                });
                Some((pipeline, groups, if tiled(job.map, n) { blocks::pixels(job.map, n) } else { wgsl::GROUP }))
            })
            .collect::<Option<_>>()?;

        let mut pending: Vec<Vec<u32>> = vec![Vec::new(); levels.len()];
        let from_point = job.from_point();
        let start = |k: u32| if from_point { points.get(k as usize) } else { job.other };
        pending[0] = (0..len as u32).filter(|&k| !job.odd_start(start(k))).collect();
        // Vitesse inconnue : un envoi minuscule d'abord, seul.
        let mut steps = vec![2u32; levels.len()];
        let near = (job.bailout - 2.0 * E_MAX).max(0.0);
        let mut build = jumps(job.map, w);
        let (mut busy, mut sent) = (Duration::ZERO, 0u32);
        // Le palier le plus chargé d'abord : la carte veut des milliers d'orbites.
        while let Some(l) = (0..levels.len()).filter(|&l| !pending[l].is_empty()).max_by_key(|&l| (pending[l].len(), levels.len() - l)) {
            if cancel.load(Ordering::Relaxed) || BROKEN.load(Ordering::Relaxed) {
                return None;
            }
            let (now, n) = (std::mem::take(&mut pending[l]), levels[l]);
            let drop = levels.get(l + 1).map(|&next| 28 * (n - next) as i32);
            let params = Params {
                slots: len as u32,
                lo: (w - n) as u32,
                steps: steps[l],
                itmax: job.iteration_max,
                count: now.len() as u32,
                limit: drop.map_or(i32::MAX, |d| d + 24),
                drop: drop.unwrap_or(0),
                near2: (near * near * (1.0 - 4e-6)) as f32,
                from_point: from_point as u32,
                julia: job.julia as u32,
                ys: (w * nx) as u32,
                others: (w * (nx + ny)) as u32,
                first: 1,
                jump: blocks::JUMP,
                build: std::mem::take(&mut build) as u32,
                pad: 0,
            };
            self.queue.write_buffer(&uniforms[0], 0, bytemuck::bytes_of(&params));
            self.queue.write_buffer(&uniforms[1], 0, bytemuck::bytes_of(&Params { first: 0, build: 0, ..params }));
            // Assez de pas entre deux lectures pour qu'elles ne pèsent rien, assez
            // peu pour que les orbites finies ne tiennent pas la place.
            let burst = if steps[l] <= 2 { 1 } else { (ROUND / steps[l]).clamp(1, 16) };
            self.queue.write_buffer(&list, 0, bytemuck::cast_slice(&now));
            let mut encoder = device.create_command_encoder(&Default::default());
            for k in 0..burst {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&stages[l].0);
                pass.set_bind_group(0, &stages[l].1[(k > 0) as usize], &[]);
                pass.dispatch_workgroups(now.len().div_ceil(stages[l].2) as u32, 1, 1);
            }
            let bytes = (4 * words * now.len()) as u64;
            encoder.copy_buffer_to_buffer(&report, 0, &back, 0, bytes);
            let t = Instant::now();
            self.queue.submit([encoder.finish()]);
            let slice = back.slice(..bytes);
            slice.map_async(wgpu::MapMode::Read, |_| ());
            let wait = wgpu::PollType::Wait { submission_index: None, timeout: Some(Duration::from_secs(20)) };
            if device.poll(wait).is_err() {
                give_up("no answer");
                return None;
            }
            busy += t.elapsed();
            sent += burst;
            let ratio = TARGET.as_secs_f64() * burst as f64 / t.elapsed().as_secs_f64().max(1e-5);
            steps[l] = (steps[l] as f64 * ratio.clamp(0.1, 4.0)).clamp(1.0, 1024.0) as u32;
            let Ok(view) = slice.get_mapped_range() else {
                give_up("unreadable buffer");
                return None;
            };
            let (states, details) = bytemuck::cast_slice::<u8, u32>(&view).split_at(now.len());
            for (i, (&k, &st)) in now.iter().zip(states).enumerate() {
                match st {
                    wgsl::RUNNING => pending[l].push(k),
                    wgsl::DROP => pending[l + 1].push(k),
                    _ => match job.judge(st, &details[wgsl::DETAIL * i..][..wgsl::DETAIL], n) {
                        Verdict::Done(r) => out[k as usize] = Some(r),
                        Verdict::Resume => pending[l].push(k),
                        Verdict::Undecided => {}
                    },
                }
            }
            std::mem::drop(view);
            back.unmap();
        }
        if perf_enabled() {
            eprintln!("[GPU-FIXED] {len} px : {sent} sends, busy {:.3}s of {:.3}s", busy.as_secs_f64(), began.elapsed().as_secs_f64());
        }
        Some(out)
    }
}

/// Partie réelle et partie imaginaire.
type Vec2<'a> = (&'a [i64], &'a [i64]);

#[cfg(test)]
mod tests;
