//! Reproducible kernel measurements; experimental local accumulation is not a render backend.
use super::*;
use std::time::Instant;

pub fn profile_kernels(params: &FractalParams, samples: usize) -> serde_json::Value {
    let spec = OrbitSpec {
        iter_max: params.iteration_max,
        bailout_sq: params.bailout * params.bailout,
        nan_counts_as_escape: true,
        keep_escaped: params.fractal_type != crate::fractal::FractalType::AntiBuddhabrot,
    };
    let sampler = F64Sampler::new(params);
    let t = Instant::now();
    let trajectories: Vec<_> = (0..samples)
        .into_par_iter()
        .map(|i| {
            let mut rng = ChainRng::new(params.density.seed.wrapping_add(i as u64));
            let c = sampler.uniform_chain(&mut rng);
            let mut path = Trajectory::new();
            let trace = sampler.trace(&c, &spec, &mut path);
            if !trace.kept {
                path.clear();
            }
            (path, trace.escape_iter)
        })
        .collect();
    let orbit_and_projection = t.elapsed().as_secs_f64();
    let channels = if params.fractal_type == crate::fractal::FractalType::Nebulabrot {
        3
    } else {
        1
    };
    let mask = |count: u32| {
        if channels == 1 {
            1
        } else {
            params
                .density
                .nebula_thresholds
                .iter()
                .enumerate()
                .fold(0, |m, (i, cap)| m | if count <= *cap { 1 << i } else { 0 })
        }
    };
    let w = params.width as usize;
    let h = params.height as usize;
    let n = w * h;
    let world: Vec<_> = trajectories
        .iter()
        .flat_map(|(path, _)| path.points().iter())
        .map(|p| {
            Complex64::new(
                (p.0 / w as f64 - 0.5) * params.span_x + params.center_x,
                (p.1 / h as f64 - 0.5) * params.span_y + params.center_y,
            )
        })
        .collect();
    let t = Instant::now();
    let projected: f64 = world
        .par_iter()
        .map(|world| {
            let p = sampler.project(std::hint::black_box(*world));
            std::hint::black_box(p.0 + p.1)
        })
        .sum();
    std::hint::black_box(projected);
    let projection_only = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut atomic = Density::new(channels, w, h);
    atomic.locals.clear(); // plans partagés : l'objet de cette mesure
    trajectories
        .par_iter()
        .for_each(|(path, count)| atomic.splat(path, WEIGHT_SCALE, mask(*count), 0));
    let atomic_seconds = t.elapsed().as_secs_f64();
    let reference: Vec<Vec<u64>> = atomic
        .channels
        .iter()
        .map(|p| p.iter().map(|v| v.load(Ordering::Relaxed)).collect())
        .collect();
    let blocks = 32usize;
    let extra = (blocks + 1) * (n * channels + 192) * 8;
    let mut local_seconds = None;
    let mut equal = None;
    if extra <= 256 * 1024 * 1024 {
        let t = Instant::now();
        let local: Vec<_> = trajectories
            .par_chunks(trajectories.len().div_ceil(blocks).max(1))
            .map(|paths| {
                let mut bins = vec![vec![0u64; n]; channels];
                let mut coarse = vec![0u64; 192];
                for (path, count) in paths {
                    let mask = mask(*count);
                    for (x, y) in path.points().iter() {
                        if !(x >= 0.0 && y >= 0.0 && x < w as f64 && y < h as f64) {
                            continue;
                        }
                        let index = y as usize * w + x as usize;
                        coarse
                            [(y as usize * 12 / h).min(11) * 16 + (x as usize * 16 / w).min(15)] +=
                            WEIGHT_SCALE;
                        for (c, b) in bins.iter_mut().enumerate() {
                            if mask & (1 << c) != 0 {
                                b[index] += WEIGHT_SCALE;
                            }
                        }
                    }
                }
                (bins, coarse)
            })
            .collect();
        let mut merged = vec![vec![0u64; n]; channels];
        let mut coarse = vec![0u64; 192];
        for (bins, group) in local {
            for (dst, src) in merged.iter_mut().zip(bins) {
                for (a, b) in dst.iter_mut().zip(src) {
                    *a = a.checked_add(b).unwrap();
                }
            }
            for (a, b) in coarse.iter_mut().zip(group) {
                *a += b;
            }
        }
        std::hint::black_box(coarse);
        local_seconds = Some(t.elapsed().as_secs_f64());
        equal = Some(merged == reference);
    }
    // Eight interleaved f64 orbits: experiment only, no mutation of an active session.
    let t = Instant::now();
    let grouped: Vec<_> = (0..samples.div_ceil(8))
        .into_par_iter()
        .flat_map_iter(|block| {
            let count = (samples - block * 8).min(8);
            let points: Vec<_> = (0..count)
                .map(|lane| {
                    let mut rng =
                        ChainRng::new(params.density.seed.wrapping_add((block * 8 + lane) as u64));
                    sampler.uniform_chain(&mut rng)
                })
                .collect();
            let mut zs = vec![Complex64::default(); count];
            let mut paths = vec![Trajectory::new(); count];
            let mut depths = vec![0; count];
            let mut active = vec![true; count];
            let mut escaped = vec![false; count];
            for iteration in 0..spec.iter_max {
                if !active.iter().any(|a| *a) {
                    break;
                }
                for lane in 0..count {
                    if active[lane] {
                        zs[lane] = zs[lane] * zs[lane] + points[lane];
                        if !zs[lane].re.is_finite() || !zs[lane].im.is_finite() {
                            active[lane] = false;
                            escaped[lane] = true;
                            continue;
                        }
                        paths[lane].push(sampler.project(zs[lane]));
                        if zs[lane].norm_sqr() > spec.bailout_sq {
                            active[lane] = false;
                            escaped[lane] = true;
                            depths[lane] = iteration + 1;
                        }
                    }
                }
            }
            paths
                .into_iter()
                .enumerate()
                .map(|(lane, mut path)| {
                    if escaped[lane] != spec.keep_escaped {
                        path.clear();
                    }
                    (path, depths[lane])
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let grouped_orbit_seconds = t.elapsed().as_secs_f64();
    let grouped_equal = grouped == trajectories;
    let output = DensityOutput {
        width: params.width,
        height: params.height,
        channels: reference,
        counters: Default::default(),
        groups: vec![vec![0; 192]; 4],
        identity: String::new(),
    };
    let t = Instant::now();
    std::hint::black_box(output.colorize(params).unwrap());
    let colorization = t.elapsed().as_secs_f64();
    let mut warm = params.clone();
    warm.density.regime = DensityRegime::Metropolis;
    let t = Instant::now();
    let mut session = DensitySession::new(&warm, false).unwrap();
    session
        .accumulate(1, None, &Arc::new(AtomicBool::new(false)))
        .unwrap();
    let warmup = t.elapsed().as_secs_f64();
    serde_json::json!({"orbit_and_projection_seconds":orbit_and_projection,"projection_only_seconds":projection_only,"atomic_deposit_seconds":atomic_seconds,
        "local_deposit_and_merge_seconds":local_seconds,"local_extra_bytes":extra,"local_histograms_equal":equal,"warmup_plus_one_proposal_seconds":warmup,
        "grouped_orbit_seconds":grouped_orbit_seconds,"grouped_trajectories_equal":grouped_equal,"colorization_seconds":colorization,"local_total_speedup":local_seconds.map(|s|(orbit_and_projection+atomic_seconds)/(orbit_and_projection+s))})
}

#[cfg(test)]
mod tests {
    #[test]
    fn uniform_gpu_prototype_shader_validates() {
        let module = naga::front::wgsl::parse_str(include_str!(
            "../../../examples/density_uniform_probe.wgsl"
        ))
        .unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}
