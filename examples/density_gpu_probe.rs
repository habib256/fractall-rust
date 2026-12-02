//! Conditional GPU experiment: uniform only, no MPC, no active-session migration.
use rayon::prelude::*;
use std::{
    sync::atomic::{AtomicU32, Ordering},
    time::Instant,
};
use wgpu::util::DeviceExt;
fn points(n: usize, seed: u32) -> Vec<[f32; 2]> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.0
    };
    (0..n)
        .map(|_| [-2.5 + 4.0 * next(), -1.5 + 3.0 * next()])
        .collect()
}
fn cpu(points: &[[f32; 2]], cfg: &[f32]) -> Vec<u32> {
    let (w, h) = (cfg[4] as usize, cfg[5] as usize);
    let family = cfg[7] as u32;
    let bins: Vec<_> = (0..w * h * if family == 1 { 3 } else { 1 })
        .map(|_| AtomicU32::new(0))
        .collect();
    points.par_iter().for_each(|c| {
        let c = num_complex::Complex64::new(c[0] as f64, c[1] as f64);
        let mut z = num_complex::Complex64::default();
        let mut path = Vec::new();
        let mut escaped = false;
        for _ in 0..cfg[6] as usize {
            z = z * z + c;
            path.push(z);
            if z.norm_sqr() > 16.0 {
                escaped = true;
                break;
            }
        }
        if (family == 2 && escaped) || (family != 2 && !escaped) {
            return;
        }
        let count = path.len();
        for z in path {
            let x = (z.re - cfg[0] as f64) / cfg[2] as f64 + 0.5;
            let y = (z.im - cfg[1] as f64) / cfg[3] as f64 + 0.5;
            if (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y) {
                let index = (y * h as f64) as usize * w + (x * w as f64) as usize;
                if family == 1 {
                    for (channel, cap) in [20, 60, 120].into_iter().enumerate() {
                        if count <= cap {
                            bins[channel * w * h + index].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                } else {
                    bins[index].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    });
    bins.into_iter().map(|b| b.into_inner()).collect()
}
fn main() {
    if let Err(e) = pollster::block_on(run()) {
        println!("GPU not integrated: {e}");
    }
}
async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let startup = Instant::now();
    let instance = wgpu::Instance::default();
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        })
        .await?;
    let info = adapter.get_info();
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor::default())
        .await?;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("density-prototype"),
        source: wgpu::ShaderSource::Wgsl(include_str!("density_uniform_probe.wgsl").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    println!(
        "adapter={} kind={:?} startup_seconds={:.6}",
        info.name,
        info.device_type,
        startup.elapsed().as_secs_f64()
    );
    for family in 0..3 {
        for zoom in [1.0f32, 8.0, 40.0, 300.0] {
            for seed in 0..5 {
                let start = Instant::now();
                let points = points(200000, seed);
                let generation = start.elapsed().as_secs_f64();
                let cfg = [
                    if zoom == 1.0 { -0.5 } else { -0.745 },
                    if zoom == 1.0 { 0.0 } else { 0.1 },
                    4.0 / zoom,
                    3.0 / zoom,
                    96.0,
                    72.0,
                    120.0,
                    family as f32,
                ];
                let t = Instant::now();
                let reference = cpu(&points, &cfg);
                let cpu_seconds = generation + t.elapsed().as_secs_f64();
                let t = Instant::now();
                let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&points),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let config = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&cfg),
                    usage: wgpu::BufferUsages::STORAGE,
                });
                let size = (reference.len() * 4) as u64;
                let output = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                let read = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &pipeline.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: input.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: output.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: config.as_entire_binding(),
                        },
                    ],
                });
                let mut encoder = device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&pipeline);
                    pass.set_bind_group(0, &bind, &[]);
                    pass.dispatch_workgroups((points.len() as u32).div_ceil(64), 1, 1);
                }
                encoder.copy_buffer_to_buffer(&output, 0, &read, 0, size);
                queue.submit(Some(encoder.finish()));
                let slice = read.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                device.poll(wgpu::PollType::wait_indefinitely())?;
                rx.recv()??;
                let mapped = slice.get_mapped_range()?;
                let actual: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
                let gpu_seconds = generation + t.elapsed().as_secs_f64();
                let a = actual.iter().map(|n| *n as f64).sum::<f64>();
                let b = reference.iter().map(|n| *n as f64).sum::<f64>();
                let l1 = actual
                    .iter()
                    .zip(&reference)
                    .map(|(x, y)| (*x as f64 / a.max(1.0) - *y as f64 / b.max(1.0)).abs())
                    .sum::<f64>();
                println!("family={family} zoom={zoom} seed={seed} cpu_seconds={cpu_seconds:.6} gpu_seconds={gpu_seconds:.6} speedup={:.3} normalized_l1={l1:.6}",cpu_seconds/gpu_seconds);
            }
        }
    }
    Ok(())
}
