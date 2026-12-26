#[cfg(test)]
mod bytecode_kernel_test;
pub mod fixed;

use std::num::NonZeroU64;
use std::sync::mpsc::RecvTimeoutError;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use num_complex::Complex64;
use rayon::prelude::*;
use wgpu::util::DeviceExt;

use crate::fractal::gmp::{complex_from_xy, complex_to_complex64, iterate_point_mpc, MpcParams};
use crate::fractal::perturbation::orbit::{compute_reference_orbit_cached, ReferenceOrbitCache};
use crate::fractal::perturbation::{
    compute_perturbation_precision_bits, DcGmpContext,
};
use crate::fractal::{FractalParams, FractalType};

const WORKGROUP_SIZE: u32 = 16;
const MAX_LEVELS: usize = 17;

/// Résultat du dispatch GPU unifié (cf. [`GpuRenderer::render_dispatch`]).
pub struct GpuDispatchResult {
    pub iterations: Vec<u32>,
    pub zs: Vec<Complex64>,
    /// Cache d'orbite référence (perturbation uniquement) à re-threader entre
    /// passes. Lu par la GUI (passes progressives) ; le CLI (rendu unique) l'ignore.
    #[allow(dead_code)]
    pub orbit_cache: Option<Arc<ReferenceOrbitCache>>,
    /// `true` si le path perturbation a été utilisé (sinon shader f32 standard).
    /// Lu par le CLI/GUI (affichage du mode) ; pas par fractall-quality.
    #[allow(dead_code)]
    pub used_perturbation: bool,
}

/// Ventilation du dernier rendu perturbation GPU (G14.5, mesure Metal) :
/// lue par `fractall-quality gpu-bench` pour séparer le temps GPU, le
/// recalcul CPU des pixels non fiables et le repli plein cadre. Pure
/// observation — n'influence aucun choix de rendu.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuPerturbTimings {
    /// Kernel f32 + traqueur (`perturbation_f32.wgsl`) plutôt que f64 natif.
    pub kernel_f32: bool,
    /// Orbite référence + BLA (cache inclus).
    pub ref_s: f64,
    /// Préparation hôte + upload (buffers orbite/BLA/sortie/params).
    pub upload_s: f64,
    /// Soumission → buffer de readback mappé (kernel + copie device).
    pub gpu_s: f64,
    /// Lecture du buffer mappé → Vec hôte.
    pub readback_s: f64,
    /// Recalcul CPU des pixels `flags = 2` (et glitchs GMP `flags = 1`).
    pub cpu_fix_s: f64,
    /// Pixels `flags = 2` renvoyés au CPU.
    pub unreliable: usize,
    pub pixels: usize,
    /// Frame abandonnée (fraction non fiable > seuil) → `None` → CPU plein cadre.
    pub fell_back: bool,
}

fn env_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Sélectionne les backends wgpu appropriés selon l'OS détecté.
///
/// - macOS : Metal (requis pour macOS)
/// - Linux : Vulkan et OpenGL (Vulkan prioritaire pour NVIDIA)
/// - Windows : DirectX12 et Vulkan
/// - Autres : Tous les backends disponibles
fn select_backends_for_platform() -> wgpu::Backends {
    match std::env::consts::OS {
        "macos" => wgpu::Backends::METAL,
        "linux" => wgpu::Backends::VULKAN | wgpu::Backends::GL,
        "windows" => wgpu::Backends::DX12 | wgpu::Backends::VULKAN,
        _ => wgpu::Backends::all(), // Fallback pour autres OS
    }
}

/// Cache pour les buffers GPU de perturbation.
/// Permet d'éviter de re-uploader les données d'orbite quand elles n'ont pas changé.
struct PerturbationBufferCache {
    /// Buffer contenant l'orbite de référence z_ref
    zref_buffer: wgpu::Buffer,
    /// Buffer contenant les noeuds BLA aplatis
    bla_buffer: wgpu::Buffer,
    /// Buffer contenant les métadonnées BLA
    meta_buffer: wgpu::Buffer,
    /// Identifiant unique de l'orbite (center_x_gmp + center_y_gmp + iteration_max)
    orbit_id: String,
    /// Buffers au layout f32 (kernel `perturbation_f32.wgsl`) plutôt que f64.
    f32_layout: bool,
}

impl PerturbationBufferCache {
    /// Génère un identifiant unique pour une orbite basé sur le cache.
    fn generate_orbit_id(cache: &ReferenceOrbitCache) -> String {
        format!(
            "{}_{}_{}_{:?}",
            cache.center_x_gmp, cache.center_y_gmp, cache.iteration_max, cache.fractal_type
        )
    }
}

pub struct GpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline_f32: wgpu::ComputePipeline,
    #[allow(dead_code)]
    pipeline_f64: Option<PipelinesF64>,
    pipeline_julia_f32: wgpu::ComputePipeline,
    pipeline_burning_ship_f32: wgpu::ComputePipeline,
    pipeline_perturbation: Option<wgpu::ComputePipeline>,
    /// Kernel perturbation à mantisse f32 + détecteur de fiabilité (G9.6,
    /// `perturbation_f32.wgsl`) : créé quand `SHADER_F64` manque (Metal), ou
    /// forcé par `FRACTALL_GPU_PERTURB_F32=1` (tests/QA sur GPU f64).
    pipeline_perturbation_f32: Option<wgpu::ComputePipeline>,
    /// Pipeline bytecode unifié (P3.1 #7). Remplace les 3 shaders dupliqués
    /// mandelbrot_f32/julia_f32/burning_ship_f32 pour les types supportés
    /// par `bytecode::compile_formula`. Activé via `use_bytecode_engine`.
    pipeline_bytecode: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    bind_group_layout_f64: Option<wgpu::BindGroupLayout>,
    bind_group_layout_perturb: wgpu::BindGroupLayout,
    /// Bind group layout pour le pipeline bytecode (3 bindings : Params,
    /// output, bytecode storage buffer).
    bind_group_layout_bytecode: wgpu::BindGroupLayout,
    #[allow(dead_code)]
    supports_f64: bool,
    /// Cache des buffers GPU pour la perturbation (zref, bla, meta)
    /// Utilise Mutex pour permettre l'accès mutable depuis &self (interior mutability)
    perturbation_cache: Mutex<Option<PerturbationBufferCache>>,
    /// Ventilation du dernier rendu perturbation (diagnostic, G14.5).
    last_perturb_timings: Mutex<Option<GpuPerturbTimings>>,
    adapter_label: String,
}

impl GpuRenderer {
    /// Ventilation du dernier rendu perturbation GPU (consommée et remise à
    /// `None`) — `None` si le dernier dispatch n'est pas allé jusqu'au kernel.
    pub fn take_last_perturb_timings(&self) -> Option<GpuPerturbTimings> {
        self.last_perturb_timings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }

    /// Nom de l'adaptateur wgpu (ex. « Apple M4 (Metal) »).
    pub fn adapter_label(&self) -> &str {
        &self.adapter_label
    }

    /// `true` si le kernel perturbation disponible est le f32 + fiabilité
    /// (pas de `SHADER_F64`, ou forcé par `FRACTALL_GPU_PERTURB_F32`).
    pub fn perturbation_kernel_is_f32(&self) -> bool {
        match (&self.pipeline_perturbation, &self.pipeline_perturbation_f32) {
            (Some(_), _) if !env_flag("FRACTALL_GPU_PERTURB_F32") => false,
            (_, Some(_)) => true,
            _ => false,
        }
    }

    pub fn new() -> Option<Self> {
        // Capturer les panics de wgpu lors de l'initialisation EGL
        // pour permettre à l'application de démarrer sans GPU
        std::panic::catch_unwind(|| {
            pollster::block_on(async {
                // Sélectionner les backends appropriés selon l'OS
                let backends = select_backends_for_platform();
                let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends,
                    flags: wgpu::InstanceFlags::default(),
                    memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                    backend_options: wgpu::BackendOptions::default(),
                    display: None,
                });
                let adapter = instance
                    .request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                        apply_limit_buckets: false,
                    })
                    .await
                    .ok()?;

                // Afficher les infos de l'adaptateur GPU
                let info = adapter.get_info();
                // Sur Apple Silicon, info.name contient le CPU/GPU unifié (ex: "Apple M1")
                // et info.backend contient le backend (Metal)
                eprintln!("[GPU] {} ({:?})", info.name, info.backend);
                let adapter_label = format!("{} ({:?})", info.name, info.backend);

                // SHADER_F64 requis par le kernel perturbation (f64 natif — le
                // double-float 2×f32 est non-sound sur la stack WGSL→SPIR-V,
                // cf. perturbation.wgsl + `df64_gpu_probe`). Absent (ex. Metal) →
                // pipeline perturbation non créée → fallback CPU. Les shaders
                // std f32 restent inconditionnels.
                let supports_f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
                let required_features = if supports_f64 {
                    wgpu::Features::SHADER_F64
                } else {
                    wgpu::Features::empty()
                };

                let (device, queue) = adapter
                    .request_device(&wgpu::DeviceDescriptor {
                        label: Some("gpu-device"),
                        required_features,
                        required_limits: wgpu::Limits::default(),
                        experimental_features: wgpu::ExperimentalFeatures::default(),
                        memory_hints: wgpu::MemoryHints::default(),
                        trace: wgpu::Trace::Off,
                    })
                    .await
                    .ok()?;

                let bind_group_layout =
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("mandelbrot-bind-group-layout"),
                        entries: &[
                            wgpu::BindGroupLayoutEntry {
                                binding: 0,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Uniform,
                                    has_dynamic_offset: false,
                                    min_binding_size: NonZeroU64::new(
                                        std::mem::size_of::<ParamsF32>() as u64,
                                    ),
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 1,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                        ],
                    });

                let pipeline_layout =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("mandelbrot-pipeline-layout"),
                        bind_group_layouts: &[Some(&bind_group_layout)],
                        immediate_size: 0,
                    });

                // Ne plus créer les layouts f64 car on utilise uniquement f32
                let bind_group_layout_f64: Option<wgpu::BindGroupLayout> = None;
                let _pipeline_layout_f64: Option<wgpu::PipelineLayout> = None;

                let shader_f32 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("mandelbrot-f32"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("mandelbrot_f32.wgsl").into()),
                });

                let pipeline_f32 =
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("mandelbrot-pipeline-f32"),
                        layout: Some(&pipeline_layout),
                        module: &shader_f32,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });

                let shader_julia_f32 = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("julia-f32"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("julia_f32.wgsl").into()),
                });

                let pipeline_julia_f32 =
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("julia-pipeline-f32"),
                        layout: Some(&pipeline_layout),
                        module: &shader_julia_f32,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });

                let shader_burning_ship_f32 =
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("burning-ship-f32"),
                        source: wgpu::ShaderSource::Wgsl(
                            include_str!("burning_ship_f32.wgsl").into(),
                        ),
                    });

                let pipeline_burning_ship_f32 =
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("burning-ship-pipeline-f32"),
                        layout: Some(&pipeline_layout),
                        module: &shader_burning_ship_f32,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });

                // Ne plus créer les pipelines f64 car on utilise uniquement f32
                let pipeline_f64: Option<PipelinesF64> = None;

                let bind_group_layout_perturb =
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("perturbation-bind-group-layout"),
                        entries: &[
                            wgpu::BindGroupLayoutEntry {
                                binding: 0,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Uniform,
                                    has_dynamic_offset: false,
                                    min_binding_size: NonZeroU64::new(std::mem::size_of::<
                                        PerturbParams,
                                    >(
                                    )
                                        as u64),
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 1,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 2,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 3,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 4,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 5,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                        ],
                    });

                let pipeline_layout_perturb =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("perturbation-pipeline-layout"),
                        bind_group_layouts: &[Some(&bind_group_layout_perturb)],
                        immediate_size: 0,
                    });

                // Kernel f64 natif : compilable uniquement avec SHADER_F64
                // (sinon None → render_perturbation_with_cache renvoie None →
                // fallback CPU via le dispatcher unique).
                let pipeline_perturbation = if supports_f64 {
                    let shader_perturb =
                        device.create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("perturbation-shader"),
                            source: wgpu::ShaderSource::Wgsl(
                                include_str!("perturbation.wgsl").into(),
                            ),
                        });
                    Some(
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("perturbation-pipeline"),
                            layout: Some(&pipeline_layout_perturb),
                            module: &shader_perturb,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            cache: None,
                        }),
                    )
                } else {
                    None
                };
                let pipeline_perturbation_f32 = if !supports_f64
                    || env_flag("FRACTALL_GPU_PERTURB_F32")
                {
                    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("perturbation-f32-shader"),
                        source: wgpu::ShaderSource::Wgsl(
                            include_str!("perturbation_f32.wgsl").into(),
                        ),
                    });
                    Some(
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("perturbation-f32-pipeline"),
                            layout: Some(&pipeline_layout_perturb),
                            module: &shader,
                            entry_point: Some("main"),
                            compilation_options: wgpu::PipelineCompilationOptions::default(),
                            cache: None,
                        }),
                    )
                } else {
                    None
                };

                // Pipeline bytecode unifié (P3.1 #7).
                // Layout : 3 bindings — uniform Params, storage out_pixels,
                // storage bytecode (u32 array).
                let bind_group_layout_bytecode =
                    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                        label: Some("bytecode-bind-group-layout"),
                        entries: &[
                            wgpu::BindGroupLayoutEntry {
                                binding: 0,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Uniform,
                                    has_dynamic_offset: false,
                                    min_binding_size: NonZeroU64::new(std::mem::size_of::<
                                        ParamsBytecode,
                                    >(
                                    )
                                        as u64),
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 1,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                            wgpu::BindGroupLayoutEntry {
                                binding: 2,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            },
                        ],
                    });
                let pipeline_layout_bytecode =
                    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("bytecode-pipeline-layout"),
                        bind_group_layouts: &[Some(&bind_group_layout_bytecode)],
                        immediate_size: 0,
                    });
                let shader_bytecode = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("bytecode-kernel"),
                    source: wgpu::ShaderSource::Wgsl(include_str!("bytecode_kernel.wgsl").into()),
                });
                let pipeline_bytecode =
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("bytecode-pipeline"),
                        layout: Some(&pipeline_layout_bytecode),
                        module: &shader_bytecode,
                        entry_point: Some("main"),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    });

                Some(Self {
                    device,
                    queue,
                    pipeline_f32,
                    pipeline_f64,
                    pipeline_julia_f32,
                    pipeline_burning_ship_f32,
                    pipeline_perturbation,
                    pipeline_perturbation_f32,
                    pipeline_bytecode,
                    bind_group_layout,
                    bind_group_layout_f64,
                    bind_group_layout_perturb,
                    bind_group_layout_bytecode,
                    supports_f64,
                    perturbation_cache: Mutex::new(None),
                    last_perturb_timings: Mutex::new(None),
                    adapter_label,
                })
            })
        })
        .ok()
        .flatten()
    }

    pub fn render_mandelbrot(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        // Toujours utiliser f32 en mode GPU
        self.render_mandelbrot_f32(params, cancel)
    }

    pub fn render_julia(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        // Toujours utiliser f32 en mode GPU
        self.render_julia_f32(params, cancel)
    }

    pub fn render_burning_ship(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        // Toujours utiliser f32 en mode GPU
        self.render_burning_ship_f32(params, cancel)
    }

    /// Lu par le CLI/GUI (affichage) ; pas par fractall-quality.
    #[allow(dead_code)]
    pub fn precision_label(&self) -> &'static str {
        // Toujours utiliser f32 en mode GPU
        "f32"
    }

    /// Dispatch GPU unifié — point d'entrée unique partagé par le CLI (`main.rs`)
    /// et le thread de rendu GUI (avant : logique dupliquée des deux côtés).
    /// Consomme le plan GPU déjà résolu, puis thread l'orbite référence
    /// (`reuse`/`orbit_cache`) sur le path perturbation. Renvoie `None` quand
    /// le GPU ne peut pas rendre
    /// cette config (type non supporté, etc.) → le caller fait le fallback CPU
    /// via le dispatcher unique (`render_escape_time*`).
    pub fn render_dispatch(
        &self,
        plan: crate::render::GpuRenderPlan,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
        reuse: Option<(&[u32], &[Complex64], u32, u32)>,
        orbit_cache: Option<&Arc<ReferenceOrbitCache>>,
    ) -> Option<GpuDispatchResult> {
        use crate::fractal::wisdom;
        let render_plan = plan.wisdom();
        // G4 jalon 2 : le GPU ne cycle pas les phases (shaders/kernel mono-
        // formule) → aucun path GPU pour un hybride. `None` → fallback CPU
        // (f64 standard, seul path multi-phase). Empêche `--gpu`/GUI de rendre
        // un hybride en base-type faux.
        // Nucleus finder : la référence est déplacée par Newton et le kernel
        // calcule `center − cref` en f64 — au-delà de ~1e16 l'offset est sous
        // l'ulp (recentrage silencieux ≠ CPU, ou frame vide) ; de plus la
        // matrice K du nucleus (dans le cache) n'est appliquée qu'au mapping
        // CPU. → fallback CPU (bug 2026-08-23).
        // Canaux distances/orbites ou tier dd demandés : le GPU ne les produit
        // pas → fallback CPU plutôt qu'une image plausible mais fausse.
        if !render_plan.gpu_compatible {
            return None;
        }
        // Sélection wisdom (source unique, G9.1) — device Gpu : seuil
        // d'activation perturbation f32 (~1e5) au lieu du seuil CPU (~1e12).
        let use_perturbation = render_plan.algorithm == wisdom::Algorithm::Perturbation;

        // L'AA par pixel est câblé dans le kernel bytecode et le kernel de
        // perturbation. Les anciens shaders dédiés ne transportent pas encore
        // le sample : retomber sur le CPU plutôt que produire N passes égales.
        if params.sampling.aa_jitter.is_some()
            && !use_perturbation
            && (!params.engine.use_bytecode_engine
                || !matches!(params.plane_transform, crate::fractal::PlaneTransform::Mu))
        {
            return None;
        }

        let std_result = |r: Option<(Vec<u32>, Vec<Complex64>)>| {
            r.map(|(iterations, zs)| GpuDispatchResult {
                iterations,
                zs,
                orbit_cache: None,
                used_perturbation: false,
            })
        };

        match params.fractal_type {
            FractalType::Mandelbrot | FractalType::Julia | FractalType::BurningShip
                if use_perturbation =>
            {
                self.render_perturbation_with_cache(params, cancel, reuse, orbit_cache)
                    .map(|((iterations, zs), cache)| GpuDispatchResult {
                        iterations,
                        zs,
                        orbit_cache: Some(cache),
                        used_perturbation: true,
                    })
            }
            FractalType::Mandelbrot => std_result(self.render_mandelbrot(params, cancel)),
            FractalType::Julia => std_result(self.render_julia(params, cancel)),
            FractalType::BurningShip => std_result(self.render_burning_ship(params, cancel)),
            _ => None,
        }
    }

    /// Render perturbation with optional orbit cache support.
    /// Returns the result and the updated cache for reuse in subsequent frames.
    /// Uses GPU buffer caching to avoid re-uploading orbit data when unchanged.
    pub fn render_perturbation_with_cache(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
        reuse: Option<(&[u32], &[Complex64], u32, u32)>,
        orbit_cache: Option<&Arc<ReferenceOrbitCache>>,
    ) -> Option<((Vec<u32>, Vec<Complex64>), Arc<ReferenceOrbitCache>)> {
        let stats = env_flag("FRACTALL_GPU_PERTURB_STATS") || env_flag("FRACTALL_PERTURB_STATS");
        let t_all = Instant::now();
        let _ = self.take_last_perturb_timings();
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        // Choix du kernel : f64 natif si disponible ; sinon (Metal, pas de
        // SHADER_F64) — ou forcé par `FRACTALL_GPU_PERTURB_F32` — le kernel
        // à mantisse f32 + détecteur de fiabilité (G9.6), dont les pixels
        // non fiables sont recalculés sur le CPU plus bas. Aucun des deux →
        // fallback CPU via le dispatcher unique.
        let force_f32 = env_flag("FRACTALL_GPU_PERTURB_F32");
        let (pipeline_perturbation, use_f32) = match (
            self.pipeline_perturbation.as_ref(),
            self.pipeline_perturbation_f32.as_ref(),
        ) {
            (Some(p64), _) if !force_f32 => (p64, false),
            (_, Some(p32)) => (p32, true),
            (Some(p64), None) => (p64, false),
            (None, None) => return None,
        };
        let supports = if use_f32 {
            // Le traqueur f32 est écrit pour z²+c (Mandelbrot/Julia).
            matches!(params.fractal_type, FractalType::Mandelbrot | FractalType::Julia)
        } else {
            matches!(
                params.fractal_type,
                FractalType::Mandelbrot | FractalType::Julia | FractalType::BurningShip
            )
        };
        if !supports {
            return None;
        }
        // Kernel f32 : δ ~ pixel doit rester un f32 NORMAL et |dz/dc| sous
        // f32::MAX — au-delà, fallback CPU.
        use crate::fractal::wisdom::GPU_F32_SPAN_MIN;
        if use_f32 && !(params.span_x.abs().min(params.span_y.abs()) >= GPU_F32_SPAN_MIN) {
            if stats {
                eprintln!(
                    "[GPU PERTURB] fallback CPU: kernel f32, span {:.3e} < {:.0e}",
                    params.span_x.abs().min(params.span_y.abs()),
                    GPU_F32_SPAN_MIN,
                );
            }
            return None;
        }
        // Le shader perturbation GPU n'applique pas la transformation K (rotation
        // /skew) au mapping pixel→c. Plutôt que de rendre une vue non-tournée en
        // silence, on retombe sur le CPU (qui gère K). Le path bytecode GPU, lui,
        // applique K (cf. ParamsBytecode / bytecode_kernel.wgsl).
        if params.transform_matrix().is_some() {
            return None;
        }
        // Transport span/offset en paires f32 hi/lo : sous le normal f32
        // (~1.2e-38) le hi dénormalise et le mapping pixel→c perd sa mantisse.
        // Au-delà (zoom ≳ 4e37, HP spans inclus : span f64 underflow → 0.0),
        // fallback CPU. Étendre = passer span/offset en f64 (TODO G9.4 HDR).
        const GPU_SPAN_F32_MIN: f64 = 1e-37;
        if !(params.span_x.abs().min(params.span_y.abs()) >= GPU_SPAN_F32_MIN) {
            if stats {
                eprintln!(
                    "[GPU PERTURB] fallback CPU: span below f32 normal range (span_x={:.3e} span_y={:.3e} < {:.0e})",
                    params.span_x, params.span_y, GPU_SPAN_F32_MIN,
                );
            }
            return None;
        }

        let mut orbit_params = params.clone();
        orbit_params.engine.precision_bits = compute_perturbation_precision_bits(params);

        // Use cached orbit/BLA or compute fresh
        let t_ref = Instant::now();
        let cache =
            compute_reference_orbit_cached(&orbit_params, Some(cancel), orbit_cache, None, false)?;
        let dt_ref = t_ref.elapsed();
        let t_upload = Instant::now();
        let ref_orbit = &cache.orbit;
        let supports_bla = matches!(
            params.fractal_type,
            FractalType::Mandelbrot | FractalType::Julia
        );
        // Le path CPU bytecode saute la BlaTable conformale au-delà de ~1 M
        // itérations (mémoire, cf. `compute_reference_orbit_cached`). Le shader
        // perturbation GPU (legacy) en a besoin : si la table cachée est vide
        // alors qu'on en veut une, on la reconstruit localement depuis l'orbite.
        // Rare (GPU perturbation > 1 M iters est hors du régime f32 viable), donc
        // pas de coût sur l'usage GPU nominal.
        let rebuilt_bla;
        let bla_table = if supports_bla && cache.bla_table().num_levels() == 0 {
            rebuilt_bla = crate::fractal::perturbation::bla::build_bla_table(
                &ref_orbit.z_ref_f64,
                &orbit_params,
                ref_orbit.cref,
            );
            &rebuilt_bla
        } else {
            cache.bla_table()
        };
        let bla_levels = if supports_bla && !env_flag("FRACTALL_GPU_NO_BLA") {
            bla_table.num_levels().min(MAX_LEVELS)
        } else {
            0
        };

        // Check if we can reuse GPU buffers from the cache
        let current_orbit_id = PerturbationBufferCache::generate_orbit_id(&cache);

        // Prepare buffer data outside the lock
        // The BLA table is already flattened; we just need to compute per-level offsets/lengths
        // for the GPU uniform and convert nodes to f32.
        let mut level_offsets = [0u32; MAX_LEVELS];
        let mut level_lengths = [0u32; MAX_LEVELS];
        for idx in 0..bla_table.num_levels().min(MAX_LEVELS) {
            level_offsets[idx] = bla_table.level_offsets[idx] as u32;
            level_lengths[idx] = bla_table.level_lengths[idx] as u32;
        }
        let flattened: Vec<BlaNode> = bla_table
            .nodes
            .iter()
            .map(|node| BlaNode {
                a: [node.a.re, node.a.im],
                b: [node.b.re, node.b.im],
                c: [node.c.re, node.c.im],
                validity: node.validity_radius,
                _pad: 0.0,
            })
            .collect();

        let z_ref_data: Vec<ZRef> = ref_orbit
            .z_ref_f64
            .iter()
            .map(|z| ZRef { re: z.re, im: z.im })
            .collect();
        // Layout f32 (kernel `perturbation_f32.wgsl`) : mêmes données arrondies.
        let (flattened_f32, z_ref_f32): (Vec<BlaNodeF32>, Vec<ZRefF32>) = if use_f32 {
            (
                flattened
                    .iter()
                    .map(|n| BlaNodeF32 {
                        a: [n.a[0] as f32, n.a[1] as f32],
                        b: [n.b[0] as f32, n.b[1] as f32],
                        c: [n.c[0] as f32, n.c[1] as f32],
                        validity: n.validity as f32,
                        _pad: 0.0,
                    })
                    .collect(),
                z_ref_data
                    .iter()
                    .map(|z| ZRefF32 {
                        re: z.re as f32,
                        im: z.im as f32,
                    })
                    .collect(),
            )
        } else {
            (Vec::new(), Vec::new())
        };

        // Access the cache with interior mutability via Mutex.
        // Recover from poison if another thread panicked (e.g. device lost) to avoid double panic.
        let mut cache_guard = self
            .perturbation_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // Check if we can reuse existing buffers
        let can_reuse = cache_guard
            .as_ref()
            .map(|c| c.orbit_id == current_orbit_id && c.f32_layout == use_f32)
            .unwrap_or(false);

        if !can_reuse {
            // Need to create new buffers
            let zref_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("perturb-zref-cached"),
                    contents: if use_f32 {
                        bytemuck::cast_slice(&z_ref_f32)
                    } else {
                        bytemuck::cast_slice(&z_ref_data)
                    },
                    usage: wgpu::BufferUsages::STORAGE,
                });

            // wgpu n'accepte pas les buffers de taille zéro dans un bind group
            let bla_contents: Vec<BlaNode> = if flattened.is_empty() {
                vec![BlaNode::zeroed()]
            } else {
                flattened
            };
            let bla_contents_f32: Vec<BlaNodeF32> = if flattened_f32.is_empty() {
                vec![BlaNodeF32::zeroed()]
            } else {
                flattened_f32
            };
            let bla_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("perturb-bla-nodes-cached"),
                    contents: if use_f32 {
                        bytemuck::cast_slice(&bla_contents_f32)
                    } else {
                        bytemuck::cast_slice(&bla_contents)
                    },
                    usage: wgpu::BufferUsages::STORAGE,
                });

            let meta_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("perturb-bla-meta-cached"),
                    contents: bytemuck::bytes_of(&BlaMeta {
                        level_offsets,
                        level_lengths,
                        _pad: [0; 2],
                    }),
                    usage: wgpu::BufferUsages::STORAGE,
                });

            // Store in cache for next frame
            *cache_guard = Some(PerturbationBufferCache {
                zref_buffer,
                bla_buffer,
                meta_buffer,
                orbit_id: current_orbit_id,
                f32_layout: use_f32,
            });
        }

        // Get references to cached buffers
        let cached = cache_guard.as_ref().unwrap();
        let zref_buffer = &cached.zref_buffer;
        let bla_buffer = &cached.bla_buffer;
        let meta_buffer = &cached.meta_buffer;

        // Réf tronquée (G9.4b) : le kernel gère le wrap périodique
        // (`cycle_period > 0`) et le rebase-at-end atom-domain
        // (`atom_truncated`), mirror CPU `pixel_loop.rs`. Seule la troncature
        // par ESCAPE (centre escape-time, ni cycle ni atom) reste un fallback
        // CPU : ces pixels exigent la ré-itération per-pixel GMP que le GPU
        // n'a pas. L'ancien clamp `iter_max = min(iter_max, ref_len-1)`
        // faussait les comptes d'itération (pixels tardifs "intérieurs").
        let ref_len = ref_orbit.z_ref_f64.len() as u32;
        let ref_truncated = ref_len.saturating_sub(1) < params.iteration_max;
        if ref_truncated && ref_orbit.cycle_period == 0 && !ref_orbit.atom_truncated {
            if stats {
                eprintln!(
                    "[GPU PERTURB] fallback CPU: reference truncated by escape (ref_len={} < iter_max={})",
                    ref_len, params.iteration_max,
                );
            }
            return None;
        }
        let iter_max = params.iteration_max;

        let width = params.width as usize;
        let height = params.height as usize;
        if width == 0 || height == 0 {
            return Some(((Vec::new(), Vec::new()), cache));
        }

        let output_count = width * height;
        let output_size = (output_count * std::mem::size_of::<PixelOut>()) as u64;

        // Réutiliser les pixels alignés de la passe précédente.
        // build_reuse() valide l'alignement et désactive le reuse pour les modes distance/orbit.
        let reuse = build_reuse(params, reuse);
        let mut mask: Vec<u32> = vec![1u32; output_count];
        let mut initial_output = vec![
            PixelOut {
                iter: 0,
                z_re: 0.0,
                z_im: 0.0,
                flags: 0,
            };
            output_count
        ];
        if let Some(reuse) = reuse.as_ref() {
            let ratio = reuse.ratio as usize;
            for y in 0..height {
                if y % ratio != 0 {
                    continue;
                }
                let src_y = y / ratio;
                for x in 0..width {
                    if x % ratio != 0 {
                        continue;
                    }
                    let src_x = x / ratio;
                    let src_idx = src_y * reuse.width as usize + src_x;
                    if src_idx < reuse.iterations.len() {
                        let dst_idx = y * width + x;
                        mask[dst_idx] = 0;
                        initial_output[dst_idx] = PixelOut {
                            iter: reuse.iterations[src_idx],
                            z_re: reuse.zs[src_idx].re as f32,
                            z_im: reuse.zs[src_idx].im as f32,
                            flags: 0,
                        };
                    }
                }
            }
        }
        if stats && reuse.is_some() {
            let mut zero_count = 0usize;
            let mut min_x = width;
            let mut min_y = height;
            let mut max_x = 0usize;
            let mut max_y = 0usize;
            for (idx, &m) in mask.iter().enumerate() {
                if m == 0 {
                    zero_count += 1;
                    let x = idx % width;
                    let y = idx / width;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
            eprintln!(
                "[GPU PERTURB] reuse_enabled=1 mask_zero={} bbox=({},{})-({},{})",
                zero_count, min_x, min_y, max_x, max_y
            );
        }

        let output_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("perturb-output"),
                contents: bytemuck::cast_slice(&initial_output),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("perturb-readback"),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let span_x = params.span_x;
        let span_y = params.span_y;
        let center_x = params.center_x;
        let center_y = params.center_y;

        let params_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("perturb-params"),
                contents: bytemuck::bytes_of(&{
                    let (offset_x_hi, offset_x_lo) = df_split(center_x - ref_orbit.cref.re);
                    let (offset_y_hi, offset_y_lo) = df_split(center_y - ref_orbit.cref.im);
                    let (span_x_hi, span_x_lo) = df_split(span_x);
                    let (span_y_hi, span_y_lo) = df_split(span_y);
                    PerturbParams {
                        offset_x_hi,
                        offset_x_lo,
                        offset_y_hi,
                        offset_y_lo,
                        span_x_hi,
                        span_x_lo,
                        span_y_hi,
                        span_y_lo,
                        width: params.width,
                        height: params.height,
                        iter_max,
                        bailout: params.bailout as f32,
                        bla_levels: bla_levels as u32,
                        fractal_kind: match params.fractal_type {
                            FractalType::Mandelbrot => 0,
                            FractalType::Julia => 1,
                            FractalType::BurningShip => 2,
                            _ => 0,
                        },
                        ref_len,
                        series_order: params.perturbation.series_order as u32,
                        series_threshold: params.perturbation.series_threshold as f32,
                        cycle_start: ref_orbit.cycle_start,
                        cycle_period: ref_orbit.cycle_period,
                        atom_truncated: ref_orbit.atom_truncated as u32,
                        aa_sample: params.sampling.aa_jitter.map_or(0, |(k, _)| k as u32),
                        aa_scale: params.sampling.aa_jitter.map_or(0.0, |(_, scale)| scale as f32),
                        runaway: crate::fractal::bytecode::reliability::reliability_runaway() as f32,
                        bla_epsilon: params.perturbation.bla_threshold as f32,
                    }
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let mask_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("perturb-reuse-mask"),
                contents: bytemuck::cast_slice(&mask),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("perturb-bind-group"),
            layout: &self.bind_group_layout_perturb,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: meta_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: bla_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: zref_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: mask_buffer.as_entire_binding(),
                },
            ],
        });

        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }

        let t_gpu = Instant::now();
        let upload_s = t_upload.elapsed().as_secs_f64();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("perturb-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("perturb-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline_perturbation);
            pass.set_bind_group(0, &bind_group, &[]);
            let dispatch_x = (params.width + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            let dispatch_y = (params.height + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback_buffer, 0, output_size);
        self.queue.submit(Some(encoder.finish()));

        // Improved GPU readback with channel notification instead of busy-wait
        let buffer_slice = readback_buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        buffer_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Poll);

        loop {
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(result) => {
                    result.ok()?;
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        readback_buffer.unmap();
                        return None;
                    }
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return None;
                }
            }
        }

        let gpu_s = t_gpu.elapsed().as_secs_f64();
        let t_readback = Instant::now();
        let data = buffer_slice.get_mapped_range().ok()?;
        let pixels: &[PixelOut] = bytemuck::cast_slice(&data);
        let mut iterations = Vec::with_capacity(output_count);
        let mut zs = Vec::with_capacity(output_count);
        let mut glitch_mask = vec![false; output_count];
        // Kernel f32 (G9.6) : `flags == 2` = test de shadowing échoué → pixel
        // recalculé sur le CPU (distinct des glitchs `flags == 1`, réf épuisée).
        let mut unreliable_gpu: Vec<usize> = Vec::new();

        // Stats de diagnostic: détecter les zones non calculées (iter=0, flags=0, z=0)
        let mut count_iter0 = 0usize;
        let mut count_flags = 0usize;
        let mut count_z0 = 0usize;
        let mut count_unwritten = 0usize;
        let mut min_x = width;
        let mut min_y = height;
        let mut max_x = 0usize;
        let mut max_y = 0usize;

        // Échantillonner quelques pixels pour vérifier la variation
        let sample_indices = if stats && output_count > 100 {
            vec![
                0,
                output_count / 4,
                output_count / 2,
                3 * output_count / 4,
                output_count - 1,
            ]
        } else {
            vec![]
        };

        for (idx, p) in pixels.iter().enumerate() {
            if p.flags == 2 {
                unreliable_gpu.push(idx);
            } else if p.flags != 0 {
                glitch_mask[idx] = true;
            }
            iterations.push(p.iter);
            zs.push(Complex64::new(p.z_re as f64, p.z_im as f64));

            if stats && sample_indices.contains(&idx) {
                let x = idx % width;
                let y = idx / width;
                eprintln!(
                    "[GPU PERTURB] sample pixel({},{}) idx={} iter={} z=({:.6e},{:.6e})",
                    x, y, idx, p.iter, p.z_re as f64, p.z_im as f64
                );
            }

            if stats {
                if p.iter == 0 {
                    count_iter0 += 1;
                }
                if p.flags != 0 {
                    count_flags += 1;
                }
                if p.z_re == 0.0 && p.z_im == 0.0 {
                    count_z0 += 1;
                }
                if p.iter == 0 && p.flags == 0 && p.z_re == 0.0 && p.z_im == 0.0 {
                    count_unwritten += 1;
                    let x = idx % width;
                    let y = idx / width;
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        drop(data);
        readback_buffer.unmap();
        let readback_s = t_readback.elapsed().as_secs_f64();
        let t_fix = Instant::now();
        let mut timings = GpuPerturbTimings {
            kernel_f32: use_f32,
            ref_s: dt_ref.as_secs_f64(),
            upload_s,
            gpu_s,
            readback_s,
            cpu_fix_s: 0.0,
            unreliable: unreliable_gpu.len(),
            pixels: output_count,
            fell_back: false,
        };

        let dt_gpu = t_gpu.elapsed();
        if stats {
            // Analyser la distribution des itérations pour détecter des zones uniformes
            let mut iter_counts = std::collections::HashMap::new();
            for &iter_val in &iterations {
                *iter_counts.entry(iter_val).or_insert(0) += 1;
            }
            let max_iter_count = iter_counts.values().max().copied().unwrap_or(0);
            let most_common_iter = iter_counts
                .iter()
                .max_by_key(|(_, &count)| count)
                .map(|(iter, _)| *iter)
                .unwrap_or(0);

            // Échantillonner quelques pixels au centre pour voir leurs valeurs
            let center_x = width / 2;
            let center_y = height / 2;
            let center_idx = center_y * width + center_x;
            let center_iter = if center_idx < iterations.len() {
                iterations[center_idx]
            } else {
                0
            };
            let center_z_re = if center_idx < zs.len() {
                zs[center_idx].re
            } else {
                0.0
            };
            let center_z_im = if center_idx < zs.len() {
                zs[center_idx].im
            } else {
                0.0
            };

            eprintln!(
                "[GPU PERTURB] {}x{} reuse={} ref={:.3}s gpu+readback={:.3}s iter0={} flags!=0={} z0={} unwritten={} bbox=({},{})-({},{}) total={:.3}s",
                params.width,
                params.height,
                reuse.is_some() as u8,
                dt_ref.as_secs_f64(),
                dt_gpu.as_secs_f64(),
                count_iter0,
                count_flags,
                count_z0,
                count_unwritten,
                min_x,
                min_y,
                max_x,
                max_y,
                t_all.elapsed().as_secs_f64(),
            );
            eprintln!(
                "[GPU PERTURB] stats: max_iter_count={} (iter={}), center({},{}) iter={} z=({:.6e},{:.6e})",
                max_iter_count, most_common_iter, center_x, center_y, center_iter, center_z_re, center_z_im
            );
        }

        // Aucune inférence de glitch par voisinage : le kernel est un portage
        // strict de la boucle pixel F3 (rebasing), il signale lui-même les seuls
        // pixels à corriger. Comparer un pixel à ses voisins confond le détail
        // fractal fin avec une erreur — même raisonnement que côté CPU.

        let glitched_indices: Vec<u32> = glitch_mask
            .iter()
            .enumerate()
            .filter_map(|(idx, flagged)| if *flagged { Some(idx as u32) } else { None })
            .collect();

        // Fallback complet vers GMP si trop de glitches (>30% des pixels)
        // Augmenté de 10% à 30% pour éviter de recalculer toute l'image trop souvent.
        // La correction individuelle avec perturbation GMP est maintenant plus efficace.
        let total_pixels = output_count as f64;
        let glitch_ratio = glitched_indices.len() as f64 / total_pixels;
        const GLITCH_FALLBACK_THRESHOLD: f64 = 0.30; // 30%

        if glitch_ratio > GLITCH_FALLBACK_THRESHOLD {
            // Trop de glitches: recalculer tous les pixels en GMP
            let gmp_params = MpcParams::from_params(&orbit_params);
            let prec = compute_perturbation_precision_bits(params);
            let width_u32 = params.width;

            // Pre-compute shared GMP constants for dc computation
            let center_x_gmp = if let Some(ref cx_hp) = params.center_x_hp {
                match rug::Float::parse(cx_hp) {
                    Ok(parse_result) => rug::Float::with_val(prec, parse_result),
                    Err(_) => rug::Float::with_val(prec, params.center_x),
                }
            } else {
                rug::Float::with_val(prec, params.center_x)
            };
            let center_y_gmp = if let Some(ref cy_hp) = params.center_y_hp {
                match rug::Float::parse(cy_hp) {
                    Ok(parse_result) => rug::Float::with_val(prec, parse_result),
                    Err(_) => rug::Float::with_val(prec, params.center_y),
                }
            } else {
                rug::Float::with_val(prec, params.center_y)
            };
            let dc_ctx = DcGmpContext::new(params, prec);

            // Recalculer tous les pixels en GMP (comme fallback CPU)
            let width_usize = width_u32 as usize;
            let all_corrections: Vec<_> = (0..output_count)
                .par_bridge()
                .map(|idx| {
                    let i = idx % width_usize;
                    let j = idx / width_usize;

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

            // Remplacer tous les résultats
            for (idx, iter_val, z_final) in all_corrections {
                iterations[idx] = iter_val;
                zs[idx] = z_final;
            }

            if stats {
                eprintln!(
                    "[GPU PERTURB] fallback_gmp: glitch_ratio={:.3} > {:.3}, recomputed {} pixels",
                    glitch_ratio, GLITCH_FALLBACK_THRESHOLD, output_count
                );
            }

            return Some(((iterations, zs), cache));
        }

        // Parallel glitch correction using Rayon
        if !glitched_indices.is_empty() {
            let gmp_params = MpcParams::from_params(&orbit_params);
            let prec = gmp_params.prec;
            let width = params.width;

            // Hoist center GMP parsing outside the parallel closure
            let center_x_gmp = if let Some(ref cx_hp) = params.center_x_hp {
                match rug::Float::parse(cx_hp) {
                    Ok(parse_result) => rug::Float::with_val(prec, parse_result),
                    Err(_) => rug::Float::with_val(prec, params.center_x),
                }
            } else {
                rug::Float::with_val(prec, params.center_x)
            };
            let center_y_gmp = if let Some(ref cy_hp) = params.center_y_hp {
                match rug::Float::parse(cy_hp) {
                    Ok(parse_result) => rug::Float::with_val(prec, parse_result),
                    Err(_) => rug::Float::with_val(prec, params.center_y),
                }
            } else {
                rug::Float::with_val(prec, params.center_y)
            };

            // Pre-compute shared GMP constants for dc computation
            let dc_ctx = DcGmpContext::new(params, prec);

            let corrections: Vec<_> = glitched_indices
                .par_iter()
                .map(|&idx| {
                    let i = (idx % width) as usize;
                    let j = (idx / width) as usize;

                    let dc_gmp = dc_ctx.compute_dc(i, j);

                    let mut z_pixel_re = center_x_gmp.clone();
                    z_pixel_re += dc_gmp.real();
                    let mut z_pixel_im = center_y_gmp.clone();
                    z_pixel_im += dc_gmp.imag();
                    let z_pixel = complex_from_xy(prec, z_pixel_re, z_pixel_im);
                    let (iter_val, z_final) = iterate_point_mpc(&gmp_params, &z_pixel);
                    (idx as usize, iter_val, complex_to_complex64(&z_final))
                })
                .collect();

            // Apply corrections
            for (idx, iter_val, z_final) in corrections {
                iterations[idx] = iter_val;
                zs[idx] = z_final;
            }
        }

        // Kernel f32 (G9.6) : pixels non fiables recalculés sur le CPU
        // (perturbation f64, escalade GMP si le f64 doute aussi). Au-delà
        // d'une fraction élevée, le GPU n'a rien économisé : la frame entière
        // repart au CPU (`None` → dispatcher unique), plus simple et pas plus
        // lent qu'un recalcul pixel par pixel.
        // Diagnostic (G14.5) : `FRACTALL_GPU_F32_RAW=1` garde les valeurs GPU
        // brutes des pixels flaggés (ni correction ni repli) — mesure de la
        // justesse du détecteur contre le juge GMP, jamais pour un rendu.
        if !unreliable_gpu.is_empty() && env_flag("FRACTALL_GPU_F32_RAW") {
            unreliable_gpu.clear();
        }
        if !unreliable_gpu.is_empty() {
            let ratio = unreliable_gpu.len() as f64 / total_pixels;
            if stats {
                eprintln!(
                    "[GPU PERTURB] f32: {} unreliable px ({:.3}%) → CPU",
                    unreliable_gpu.len(),
                    100.0 * ratio
                );
            }
            if ratio > gpu_f32_cpu_fallback_ratio(params) {
                timings.fell_back = true;
                self.record_perturb_timings(timings);
                return None;
            }
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            let fixed = crate::fractal::perturbation::recompute_pixels_cpu(
                &orbit_params,
                &cache,
                &unreliable_gpu,
            );
            for (idx, iter_val, z_final) in fixed {
                iterations[idx] = iter_val;
                zs[idx] = z_final;
            }
        }
        timings.cpu_fix_s = t_fix.elapsed().as_secs_f64();
        self.record_perturb_timings(timings);

        Some(((iterations, zs), cache))
    }

    fn record_perturb_timings(&self, t: GpuPerturbTimings) {
        *self
            .last_perturb_timings
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(t);
    }

    fn render_mandelbrot_f32(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        // P3.1 #7 : si bytecode activé et type supporté, dispatch vers le
        // pipeline bytecode unifié au lieu du shader Mandelbrot dédié.
        if let Some(result) = self.try_render_bytecode(params, cancel, false) {
            return Some(result);
        }
        self.render_escape_f32(
            params,
            cancel,
            &self.pipeline_f32,
            ParamsF32::from_params(params, None),
            "mandelbrot",
        )
    }

    /// Tente de rendre via le pipeline bytecode unifié. Renvoie `None` si
    /// les conditions ne sont pas remplies (type non supporté, bytecode
    /// désactivé, plane transform non triviale) — le caller fallback sur
    /// le shader dédié.
    fn try_render_bytecode(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
        is_julia: bool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        use crate::fractal::bytecode::compile_formula;
        use crate::fractal::PlaneTransform;
        if !params.engine.use_bytecode_engine {
            return None;
        }
        // Plane transform non triviale n'est pas (encore) gérée par le shader
        // bytecode → fallback sur les shaders dédiés qui l'implémentent.
        if !matches!(params.plane_transform, PlaneTransform::Mu) {
            return None;
        }
        let formula = compile_formula(params.fractal_type, params.formula.multibrot_power)?;
        // Multi-phase pas (encore) supporté dans le shader bytecode.
        if formula.phases.len() != 1 {
            return None;
        }
        // Op::Rot porte un payload (cos, sin) en f64 qu'on ne sait pas
        // encoder dans le buffer u32 actuel. Si la formule en contient,
        // on retombe sur le path CPU (qui gère Op::Rot).
        if formula.phases[0]
            .ops
            .iter()
            .any(|op| matches!(op, crate::fractal::bytecode::Op::Rot { .. }))
        {
            return None;
        }
        // Encoder les opcodes en u32 (mêmes tags que `bytecode_kernel.wgsl`).
        let bytecode: Vec<u32> = formula.phases[0]
            .ops
            .iter()
            .map(|op| op.opcode_tag())
            .collect();
        self.render_bytecode_f32(params, cancel, is_julia, &bytecode)
    }

    fn render_bytecode_f32(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
        is_julia: bool,
        bytecode: &[u32],
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        let width = params.width as usize;
        let height = params.height as usize;
        if width == 0 || height == 0 || bytecode.is_empty() {
            return Some((Vec::new(), Vec::new()));
        }
        let output_count = width * height;
        let output_size = (output_count * std::mem::size_of::<PixelOut>()) as u64;

        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bytecode-output"),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bytecode-readback"),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params_value = ParamsBytecode::from_params(params, is_julia, bytecode.len() as u32);
        let params_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bytecode-params"),
                contents: bytemuck::bytes_of(&params_value),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bytecode_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bytecode-ops"),
                contents: bytemuck::cast_slice(bytecode),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bytecode-bind-group"),
            layout: &self.bind_group_layout_bytecode,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: bytecode_buffer.as_entire_binding(),
                },
            ],
        });

        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bytecode-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bytecode-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline_bytecode);
            pass.set_bind_group(0, &bind_group, &[]);
            let dispatch_x = (params.width + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            let dispatch_y = (params.height + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback_buffer, 0, output_size);
        self.queue.submit(Some(encoder.finish()));

        let buffer_slice = readback_buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        buffer_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Poll);
        loop {
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(result) => {
                    result.ok()?;
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        readback_buffer.unmap();
                        return None;
                    }
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
                Err(RecvTimeoutError::Disconnected) => return None,
            }
        }
        let data = buffer_slice.get_mapped_range().ok()?;
        let pixels: &[PixelOut] = bytemuck::cast_slice(&data);
        let mut iterations = Vec::with_capacity(output_count);
        let mut zs = Vec::with_capacity(output_count);
        for p in pixels {
            iterations.push(p.iter);
            zs.push(Complex64::new(p.z_re as f64, p.z_im as f64));
        }
        drop(data);
        readback_buffer.unmap();
        Some((iterations, zs))
    }

    #[allow(dead_code)]
    fn render_mandelbrot_f64(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        let pipelines = self.pipeline_f64.as_ref()?;
        self.render_escape_f64(
            params,
            cancel,
            &pipelines.mandelbrot,
            ParamsF64::from_params(params, None),
            "mandelbrot",
        )
    }

    fn render_julia_f32(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        if let Some(result) = self.try_render_bytecode(params, cancel, true) {
            return Some(result);
        }
        self.render_escape_f32(
            params,
            cancel,
            &self.pipeline_julia_f32,
            ParamsF32::from_params(params, Some(params.seed)),
            "julia",
        )
    }

    fn render_burning_ship_f32(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        if let Some(result) = self.try_render_bytecode(params, cancel, false) {
            return Some(result);
        }
        self.render_escape_f32(
            params,
            cancel,
            &self.pipeline_burning_ship_f32,
            ParamsF32::from_params(params, None),
            "burning-ship",
        )
    }

    #[allow(dead_code)]
    fn render_julia_f64(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        let pipelines = self.pipeline_f64.as_ref()?;
        self.render_escape_f64(
            params,
            cancel,
            &pipelines.julia,
            ParamsF64::from_params(params, Some(params.seed)),
            "julia",
        )
    }

    #[allow(dead_code)]
    fn render_burning_ship_f64(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        let pipelines = self.pipeline_f64.as_ref()?;
        self.render_escape_f64(
            params,
            cancel,
            &pipelines.burning_ship,
            ParamsF64::from_params(params, None),
            "burning-ship",
        )
    }

    fn render_escape_f32(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
        pipeline: &wgpu::ComputePipeline,
        params_value: ParamsF32,
        label: &str,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        // Les shaders f32 dédiés (`*_f32.wgsl`) n'appliquent pas K (rotation/skew)
        // au mapping pixel→c — seul le path bytecode le fait. Ce path n'est
        // atteint que quand le bytecode échoue (ex. plane ≠ Mu). Si une transform
        // est active, retomber sur le CPU plutôt que rendre une vue non-tournée.
        if params.transform_matrix().is_some() {
            return None;
        }
        let width = params.width as usize;
        let height = params.height as usize;
        if width == 0 || height == 0 {
            return Some((Vec::new(), Vec::new()));
        }
        let output_count = width * height;
        let output_size = (output_count * std::mem::size_of::<PixelOut>()) as u64;

        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-output-f32")),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-readback-f32")),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{label}-params-f32")),
                contents: bytemuck::bytes_of(&params_value),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}-bind-group-f32")),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&format!("{label}-encoder-f32")),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("{label}-pass-f32")),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let dispatch_x = (params.width + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            let dispatch_y = (params.height + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback_buffer, 0, output_size);
        self.queue.submit(Some(encoder.finish()));

        // Improved GPU readback with channel notification
        let buffer_slice = readback_buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        buffer_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Poll);

        loop {
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(result) => {
                    result.ok()?;
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        readback_buffer.unmap();
                        return None;
                    }
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return None;
                }
            }
        }

        let data = buffer_slice.get_mapped_range().ok()?;
        let pixels: &[PixelOut] = bytemuck::cast_slice(&data);
        let mut iterations = Vec::with_capacity(output_count);
        let mut zs = Vec::with_capacity(output_count);
        for p in pixels {
            iterations.push(p.iter);
            zs.push(Complex64::new(p.z_re as f64, p.z_im as f64));
        }
        drop(data);
        readback_buffer.unmap();

        Some((iterations, zs))
    }

    #[allow(dead_code)]
    fn render_escape_f64(
        &self,
        params: &FractalParams,
        cancel: &std::sync::atomic::AtomicBool,
        pipeline: &wgpu::ComputePipeline,
        params_value: ParamsF64,
        label: &str,
    ) -> Option<(Vec<u32>, Vec<Complex64>)> {
        let width = params.width as usize;
        let height = params.height as usize;
        if width == 0 || height == 0 {
            return Some((Vec::new(), Vec::new()));
        }
        let output_count = width * height;
        let output_size = (output_count * std::mem::size_of::<PixelOut>()) as u64;

        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-output-f64")),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{label}-readback-f64")),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let params_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{label}-params-f64")),
                contents: bytemuck::bytes_of(&params_value),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let bind_group_layout_f64 = self.bind_group_layout_f64.as_ref()?;
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&format!("{label}-bind-group-f64")),
            layout: bind_group_layout_f64,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
            ],
        });

        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&format!("{label}-encoder-f64")),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("{label}-pass-f64")),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let dispatch_x = (params.width + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            let dispatch_y = (params.height + WORKGROUP_SIZE - 1) / WORKGROUP_SIZE;
            pass.dispatch_workgroups(dispatch_x, dispatch_y, 1);
        }

        encoder.copy_buffer_to_buffer(&output_buffer, 0, &readback_buffer, 0, output_size);
        self.queue.submit(Some(encoder.finish()));

        // Improved GPU readback with channel notification
        let buffer_slice = readback_buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        buffer_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::Poll);

        loop {
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(result) => {
                    result.ok()?;
                    break;
                }
                Err(RecvTimeoutError::Timeout) => {
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        readback_buffer.unmap();
                        return None;
                    }
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return None;
                }
            }
        }

        let data = buffer_slice.get_mapped_range().ok()?;
        let pixels: &[PixelOut] = bytemuck::cast_slice(&data);
        let mut iterations = Vec::with_capacity(output_count);
        let mut zs = Vec::with_capacity(output_count);
        for p in pixels {
            iterations.push(p.iter);
            zs.push(Complex64::new(p.z_re as f64, p.z_im as f64));
        }
        drop(data);
        readback_buffer.unmap();

        Some((iterations, zs))
    }
}

#[allow(dead_code)]
struct PipelinesF64 {
    mandelbrot: wgpu::ComputePipeline,
    julia: wgpu::ComputePipeline,
    burning_ship: wgpu::ComputePipeline,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsF32 {
    center_x: f32,
    center_y: f32,
    span_x: f32,
    span_y: f32,
    seed_re: f32,
    seed_im: f32,
    width: u32,
    height: u32,
    iter_max: u32,
    plane_transform: u32,
    bailout: f32,
    aa_sample: u32,
    aa_scale: f32,
    _pad2: f32,
    _pad3: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsF64 {
    center_x: f64,
    center_y: f64,
    span_x: f64,
    span_y: f64,
    seed_re: f64,
    seed_im: f64,
    width: u32,
    height: u32,
    iter_max: u32,
    _pad: u32,
    bailout: f64,
    _pad2: f64,
}

/// Params uniform pour le bytecode kernel. Doit matcher la struct `Params`
/// déclarée dans `bytecode_kernel.wgsl`. 12 fields × 4 bytes = 48 bytes
/// (16-byte aligned, OK pour uniform).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ParamsBytecode {
    center_x: f32,
    center_y: f32,
    span_x: f32,
    span_y: f32,
    seed_re: f32,
    seed_im: f32,
    width: u32,
    height: u32,
    iter_max: u32,
    bailout: f32,
    is_julia: u32,
    bytecode_len: u32,
    // Matrice de transformation K (row-major) appliquée au delta pixel→centre
    // avant l'ajout du centre : `c = center + K·((f-0.5)·span)`. Identité si pas
    // de rotation/transform. Aligné CPU `transform_matrix()` et F3 `c = K·c+off`.
    k00: f32,
    k01: f32,
    k10: f32,
    k11: f32,
    aa_sample: u32,
    aa_scale: f32,
    _pad: [u32; 2],
}

impl ParamsBytecode {
    fn from_params(params: &FractalParams, is_julia: bool, bytecode_len: u32) -> Self {
        let (k00, k01, k10, k11) = params
            .transform_matrix()
            .map(|(a, b, c, d)| (a as f32, b as f32, c as f32, d as f32))
            .unwrap_or((1.0, 0.0, 0.0, 1.0));
        Self {
            center_x: params.center_x as f32,
            center_y: params.center_y as f32,
            span_x: params.span_x as f32,
            span_y: params.span_y as f32,
            seed_re: params.seed.re as f32,
            seed_im: params.seed.im as f32,
            width: params.width,
            height: params.height,
            iter_max: params.iteration_max,
            bailout: params.bailout as f32,
            is_julia: if is_julia { 1 } else { 0 },
            bytecode_len,
            k00,
            k01,
            k10,
            k11,
            aa_sample: params.sampling.aa_jitter.map_or(0, |(k, _)| k as u32),
            aa_scale: params.sampling.aa_jitter.map_or(0.0, |(_, scale)| scale as f32),
            _pad: [0; 2],
        }
    }
}

impl ParamsF32 {
    fn from_params(params: &FractalParams, seed: Option<Complex64>) -> Self {
        let seed = seed.unwrap_or(Complex64::new(0.0, 0.0));
        Self {
            center_x: params.center_x as f32,
            center_y: params.center_y as f32,
            span_x: params.span_x as f32,
            span_y: params.span_y as f32,
            seed_re: seed.re as f32,
            seed_im: seed.im as f32,
            width: params.width,
            height: params.height,
            iter_max: params.iteration_max,
            plane_transform: params.plane_transform.id() as u32,
            bailout: params.bailout as f32,
            aa_sample: params.sampling.aa_jitter.map_or(0, |(k, _)| k as u32),
            aa_scale: params.sampling.aa_jitter.map_or(0.0, |(_, scale)| scale as f32),
            _pad2: 0.0,
            _pad3: [0; 4],
        }
    }
}

impl ParamsF64 {
    #[allow(dead_code)]
    fn from_params(params: &FractalParams, seed: Option<Complex64>) -> Self {
        let seed = seed.unwrap_or(Complex64::new(0.0, 0.0));
        Self {
            center_x: params.center_x,
            center_y: params.center_y,
            span_x: params.span_x,
            span_y: params.span_y,
            seed_re: seed.re,
            seed_im: seed.im,
            width: params.width,
            height: params.height,
            iter_max: params.iteration_max,
            _pad: 0,
            bailout: params.bailout,
            _pad2: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PixelOut {
    iter: u32,
    z_re: f32,
    z_im: f32,
    flags: u32,
}

/// Kernel f32 (G9.6) : fraction de pixels non fiables au-delà de laquelle la
/// frame est rendue entièrement sur le CPU plutôt que corrigée pixel à pixel,
/// quand le CPU rendrait cette frame en std f64 (zoom < ~1e12-13). Un pixel
/// flaggé y coûte ~4× un pixel moyen du CPU std (correction perturbation +
/// escalade GMP) : point mort ~25 %. Mesuré Apple M4, seahorse 1e8 (30 %
/// flaggés) : correction 0.75-0.83× le CPU seul, repli 0.9-1.1×.
const GPU_F32_CPU_FALLBACK_RATIO_VS_STD: f64 = 0.25;

/// Idem quand le CPU rendrait la frame en PERTURBATION (seule plage où l'Auto
/// route le GPU, `wisdom::select_device`). Le repli jette le travail GPU ET
/// l'orbite puis paie le plein cadre : 0.93-0.95× le CPU seul (spirale e30
/// dézoomée 1e16/1e20/1e25, 27-42 % flaggés). La correction coûte ~1.5-1.8×
/// un pixel moyen du CPU perturbation (point mort ~55 %) : GPU + correction
/// = 2.2-2.3× (27 %), 1.65-1.7× (34 %), 1.3× (42 %) le CPU seul, 512²/1024²,
/// min de 5 (`gpu-bench`, G14.5) ; images identiques au CPU, PASS vs GMP.
const GPU_F32_CPU_FALLBACK_RATIO_VS_PERTURB: f64 = 0.45;

/// Seuil effectif pour cette frame ; `FRACTALL_GPU_F32_FALLBACK_RATIO` le
/// surcharge (A/B de mesure G14.5 : 1.0 = toujours corriger pixel à pixel).
fn gpu_f32_cpu_fallback_ratio(params: &FractalParams) -> f64 {
    use crate::fractal::wisdom::{select_algorithm, Algorithm, Device};
    let default = if select_algorithm(params, Device::Cpu) == Algorithm::Perturbation {
        GPU_F32_CPU_FALLBACK_RATIO_VS_PERTURB
    } else {
        GPU_F32_CPU_FALLBACK_RATIO_VS_STD
    };
    std::env::var("FRACTALL_GPU_F32_FALLBACK_RATIO")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

/// Z de référence arrondi f32 (kernel `perturbation_f32.wgsl`, vec2<f32>).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ZRefF32 {
    re: f32,
    im: f32,
}

/// Nœud BLA conforme arrondi f32 (kernel `perturbation_f32.wgsl`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlaNodeF32 {
    a: [f32; 2],
    b: [f32; 2],
    c: [f32; 2],
    validity: f32,
    _pad: f32,
}

/// Z de référence f64 natif (kernel SHADER_F64, layout vec2<f64>).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ZRef {
    re: f64,
    im: f64,
}

/// Split double-float d'un f64 : `hi` = arrondi f32, `lo` = résidu. Utilisé
/// pour passer span/offset au kernel via l'uniform buffer (reconstruction
/// `f64(hi)+f64(lo)`, évite les f64 en uniform).
#[inline]
fn df_split(v: f64) -> (f32, f32) {
    let hi = v as f32;
    let lo = (v - hi as f64) as f32;
    (hi, lo)
}

/// Nœud BLA f64 natif — layout WGSL : vec2<f64> (align 16) ×3 + validity +
/// pad = 64 octets.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlaNode {
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    validity: f64,
    _pad: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlaMeta {
    level_offsets: [u32; MAX_LEVELS],
    level_lengths: [u32; MAX_LEVELS],
    _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PerturbParams {
    /// Offset `center − cref` en df64, calculé en f64 côté host (soustraction
    /// catastrophique en f32 : les deux sont O(1), la différence est minuscule).
    offset_x_hi: f32,
    offset_x_lo: f32,
    offset_y_hi: f32,
    offset_y_lo: f32,
    span_x_hi: f32,
    span_x_lo: f32,
    span_y_hi: f32,
    span_y_lo: f32,
    width: u32,
    height: u32,
    iter_max: u32,
    bailout: f32,
    bla_levels: u32,
    fractal_kind: u32,
    ref_len: u32,
    series_order: u32,
    series_threshold: f32,
    /// Réf tronquée (G9.4b) : cycle Brent's + flag atom-domain, consommés par
    /// le handling fin-de-référence du kernel (mirror CPU `pixel_loop.rs`).
    cycle_start: u32,
    cycle_period: u32,
    atom_truncated: u32,
    aa_sample: u32,
    aa_scale: f32,
    /// Kernel f32 (G9.6) : seuil d'emballement de la borne d'erreur et
    /// epsilon de validité BLA. Ignorés (padding) par le kernel f64.
    runaway: f32,
    bla_epsilon: f32,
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

#[cfg(test)]
mod fallback_ratio_tests {
    use super::*;

    fn frame(zoom: f64) -> FractalParams {
        let mut p = crate::fractal::default_params_for_type(FractalType::Mandelbrot, 256, 256);
        p.center_x = -0.75;
        p.span_x = 4.0 / zoom;
        p.span_y = 4.0 / zoom;
        p
    }

    /// G14.5 : le seuil de repli plein cadre dépend du chemin CPU concurrent
    /// (std f64 → 0.25, perturbation → 0.45), cf. constantes.
    #[test]
    fn fallback_ratio_follows_cpu_competitor() {
        if std::env::var_os("FRACTALL_GPU_F32_FALLBACK_RATIO").is_some() {
            return;
        }
        assert_eq!(gpu_f32_cpu_fallback_ratio(&frame(1e8)), GPU_F32_CPU_FALLBACK_RATIO_VS_STD);
        assert_eq!(
            gpu_f32_cpu_fallback_ratio(&frame(1e20)),
            GPU_F32_CPU_FALLBACK_RATIO_VS_PERTURB
        );
    }
}
