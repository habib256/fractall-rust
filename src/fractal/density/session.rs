//! Transactional, thread-independent CPU density accumulation.
use super::*;
use crate::fractal::FractalType;
use serde::{Deserialize, Serialize};

const POPULATION: usize = 128;
const BATCH: u64 = 1024;

pub fn is_density(t: FractalType) -> bool {
    matches!(
        t,
        FractalType::Buddhabrot | FractalType::Nebulabrot | FractalType::AntiBuddhabrot
    )
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DensityCounters {
    pub warmup: u64,
    pub proposals: u64,
    pub accepted: u64,
    pub useful: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DensityOutput {
    pub width: u32,
    pub height: u32,
    pub channels: Vec<Vec<u64>>,
    pub counters: DensityCounters,
    pub groups: Vec<Vec<u64>>,
    /// Calculation identity excludes presentation and additional budget.
    pub identity: String,
}

/// Exact 99.9th percentile over nonzero masses. The desired value is among
/// the largest ceil(pixel_count / 1000) + 1 samples even if every bin is
/// occupied. Periodically discard the smaller values instead of allocating
/// a second full plane. Retain duplicates at the selection boundary.
fn exposure_reference(plane: &[u64]) -> f64 {
    let keep = plane.len().div_ceil(1000) + 1;
    let limit = (keep * 2).max(8192).min(plane.len());
    let mut top = Vec::with_capacity(limit);
    let mut cutoff = 0;
    let mut count = 0usize;
    for &mass in plane {
        if mass == 0 {
            continue;
        }
        count += 1;
        // Already holding at least `keep` values at or above this cutoff.
        if mass <= cutoff {
            continue;
        }
        if top.len() == limit {
            let start = limit - keep;
            cutoff = *top.select_nth_unstable(start).1;
            top.copy_within(start.., 0);
            top.truncate(keep);
        }
        top.push(mass);
    }
    if count == 0 {
        return 1.0;
    }
    // Preserve the original floating-point rank calculation exactly.
    let rank = ((count - 1) as f64 * 0.999) as usize;
    let discarded = count - top.len();
    *top.select_nth_unstable(rank - discarded).1 as f64
}

impl DensityOutput {
    pub fn validate(&self) -> Result<(), String> {
        let n = (self.width as usize)
            .checked_mul(self.height as usize)
            .ok_or("density dimensions overflow")?;
        if n == 0
            || !matches!(self.channels.len(), 1 | 3)
            || self.channels.iter().any(|c| c.len() != n)
        {
            return Err("invalid density histogram dimensions".into());
        }
        if self.groups.len() != 4 || self.groups.iter().any(|g| g.len() != 192) {
            return Err("invalid density diagnostic groups".into());
        }
        Ok(())
    }
    pub fn references(&self) -> Vec<f64> {
        self.channels
            .iter()
            .map(|c| exposure_reference(c))
            .collect()
    }
    pub fn colorize(&self, params: &FractalParams) -> Result<Vec<u8>, String> {
        self.validate()?;
        let settings = &params.density_presentation;
        settings.validate(self.channels.len())?;
        let mut refs = settings
            .locked_reference
            .clone()
            .unwrap_or_else(|| self.references());
        if settings.common_exposure {
            let max = refs.iter().copied().fold(0.0, f64::max);
            refs.fill(max);
        }
        // Keep the original summation order for bit-identical tone mapping.
        // Linear display needs no histogram scan for log compression.
        let mut amplitudes = [1.0_f64; 3];
        if settings.logarithmic {
            let amplitude = |planes: &[Vec<u64>], reference: f64| {
                let mut count = 0usize;
                let mut sum = 0.0;
                for &mass in planes.iter().flatten() {
                    count += usize::from(mass != 0);
                    sum += mass as f64;
                }
                let mean = sum / count.max(1) as f64;
                (reference / mean.max(1.0)).clamp(4.0, 1e6)
            };
            if settings.common_exposure {
                amplitudes.fill(amplitude(&self.channels, refs[0]));
            } else {
                for (i, plane) in self.channels.iter().enumerate() {
                    amplitudes[i] = amplitude(std::slice::from_ref(plane), refs[i]);
                }
            }
        }
        let denominators = amplitudes.map(f64::ln_1p);
        let exposure = settings.exposure.exp2();
        let exponent = 1.0 / settings.gamma;
        let tone = |c: usize, i: usize| {
            let mass = self.channels[c][i];
            if mass == 0 {
                return 0.0;
            }
            let v = (mass as f64 / refs[c] * exposure).clamp(0.0, 1.0);
            let v = if settings.logarithmic {
                (v * amplitudes[c]).ln_1p() / denominators[c]
            } else {
                v
            };
            if exponent == 1.0 {
                v
            } else {
                v.powf(exponent)
            }
        };
        let mut rgb = vec![0; self.width as usize * self.height as usize * 3];
        rgb.par_chunks_mut(3).enumerate().for_each(|(i, p)| {
            if self.channels.len() == 3 {
                for (c, v) in p.iter_mut().enumerate() {
                    *v = (255.0 * tone(c, i)) as u8;
                }
            } else {
                let (r, g, b) = crate::color::color_for_buddhabrot_pixel(
                    Complex64::new(tone(0, i) * 2.0, 0.0),
                    params.color.color_mode,
                    params.color.color_repeat,
                );
                p.copy_from_slice(&[r, g, b]);
            }
        });
        Ok(rgb)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SavedChain {
    point: [String; 2],
    radius: f64,
    #[serde(default)]
    hits: u32,
}
#[derive(Debug, Clone, Deserialize)]
pub struct DensitySession {
    pub params: FractalParams,
    pub output: DensityOutput,
    pub use_mpc: bool,
    pub metropolis: bool,
    /// Absolute finite target when saved mid-render. Older files omit it.
    #[serde(default)]
    pub resume_target: Option<u64>,
    /// Annealing stage followed by one burn-in stage, then measurement.
    phase: usize,
    stages: usize,
    chains: Vec<Option<SavedChain>>,
    rngs: Vec<ChainRng>,
}

// A GUI save may override presentation and budget while the worker keeps
// accumulating. Borrow all large data from the immutable preview snapshot.
#[derive(Serialize)]
struct Checkpoint<'a> {
    params: &'a FractalParams,
    output: &'a DensityOutput,
    use_mpc: bool,
    metropolis: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    resume_target: Option<u64>,
    phase: usize,
    stages: usize,
    chains: &'a [Option<SavedChain>],
    rngs: &'a [ChainRng],
}

impl Serialize for DensitySession {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.checkpoint(&self.params, self.resume_target)
            .serialize(serializer)
    }
}

fn spec(params: &FractalParams) -> OrbitSpec {
    OrbitSpec {
        iter_max: if params.fractal_type == FractalType::Nebulabrot {
            params.density.nebula_thresholds[2]
        } else {
            params.iteration_max
        },
        bailout_sq: params.bailout * params.bailout,
        nan_counts_as_escape: true,
        keep_escaped: params.fractal_type != FractalType::AntiBuddhabrot,
    }
}
fn single(_: u32) -> u32 {
    1
}

trait PersistSampler: Sampler {
    fn save_point(&self, p: &Self::Point) -> [String; 2];
    fn load_point(&self, p: &[String; 2]) -> Result<Self::Point, String>;
}
impl PersistSampler for F64Sampler {
    fn save_point(&self, p: &Complex64) -> [String; 2] {
        [p.re.to_string(), p.im.to_string()]
    }
    fn load_point(&self, p: &[String; 2]) -> Result<Complex64, String> {
        Ok(Complex64::new(
            p[0].parse().map_err(|_| "invalid chain point")?,
            p[1].parse().map_err(|_| "invalid chain point")?,
        ))
    }
}
impl PersistSampler for MpcSampler {
    fn save_point(&self, p: &Complex) -> [String; 2] {
        [
            p.real().to_string_radix(10, None),
            p.imag().to_string_radix(10, None),
        ]
    }
    fn load_point(&self, p: &[String; 2]) -> Result<Complex, String> {
        let x = Float::parse(&p[0]).map_err(|_| "invalid MPC chain point")?;
        let y = Float::parse(&p[1]).map_err(|_| "invalid MPC chain point")?;
        Ok(Complex::with_val(
            self.prec,
            (Float::with_val(self.prec, x), Float::with_val(self.prec, y)),
        ))
    }
}
fn calculation_identity(
    params: &FractalParams,
    use_mpc: bool,
    metropolis: bool,
) -> Result<String, String> {
    let mut identity_params = params.clone();
    identity_params.color = Default::default();
    identity_params.density_presentation = Default::default();
    identity_params.density.budget = 0;
    identity_params.density.regime = if metropolis {
        DensityRegime::Metropolis
    } else {
        DensityRegime::Uniform
    };
    serde_json::to_string(&(identity_params, use_mpc)).map_err(|e| e.to_string())
}
fn chain_samples(start: u64, budget: u64, id: usize) -> usize {
    let first = (id as u64 + POPULATION as u64 - start % POPULATION as u64) % POPULATION as u64;
    if first >= budget {
        0
    } else {
        (1 + (budget - 1 - first) / POPULATION as u64) as usize
    }
}

impl DensitySession {
    /// Record the work actually displayed, including refinements and the
    /// resolved sampler choice, in screenshots, maps and copied commands.
    pub fn image_params(&self) -> FractalParams {
        let mut params = self.params.clone();
        self.set_image_budget(&mut params);
        params
    }

    pub(crate) fn set_image_budget(&self, params: &mut FractalParams) {
        params.density.budget = self.output.counters.proposals;
        params.density.regime = if self.metropolis {
            DensityRegime::Metropolis
        } else {
            DensityRegime::Uniform
        };
    }

    pub(crate) fn checkpoint<'a>(
        &'a self,
        params: &'a FractalParams,
        resume_target: Option<u64>,
    ) -> impl Serialize + 'a {
        Checkpoint {
            params,
            output: &self.output,
            use_mpc: self.use_mpc,
            metropolis: self.metropolis,
            resume_target,
            phase: self.phase,
            stages: self.stages,
            chains: &self.chains,
            rngs: &self.rngs,
        }
    }

    pub fn new(params: &FractalParams, use_mpc: bool) -> Result<Self, String> {
        if !is_density(params.fractal_type) {
            return Err(
                "a density calculation requires Buddhabrot, Nebulabrot or Anti-Buddhabrot".into(),
            );
        }
        params.density.validate()?;
        for (text, value, positive) in [
            (params.center_x_hp.as_ref(), params.center_x, false),
            (params.center_y_hp.as_ref(), params.center_y, false),
            (params.span_x_hp.as_ref(), params.span_x, true),
            (params.span_y_hp.as_ref(), params.span_y, true),
        ] {
            let value = match text {
                Some(s) => {
                    Float::with_val(128, Float::parse(s).map_err(|_| "invalid density view")?)
                }
                None => Float::with_val(128, value),
            };
            if !value.is_finite() || (positive && value <= 0) {
                return Err("invalid density view".into());
            }
        }
        if params.width == 0
            || params.height == 0
            || params.iteration_max == 0
            || !(params.bailout * params.bailout).is_finite()
            || params.bailout < 2.0
        {
            return Err("invalid density dimensions, iteration limit or bailout".into());
        }
        let geometry = if use_mpc {
            AnnealGeometry::new(params, Some(&MpcSampler::new(params, &spec(params))))
        } else {
            AnnealGeometry::new(params, None)
        };
        if !geometry.is_usable() {
            return Err("density view exceeds supported annealing range".into());
        }
        let metropolis = match params.density.regime {
            DensityRegime::Auto => match forced_mode() {
                Some(Mode::Uniform) => false,
                Some(Mode::Metropolis) => true,
                _ => uses_metropolis(params),
            },
            DensityRegime::Uniform => false,
            DensityRegime::Metropolis => true,
        };
        let identity = calculation_identity(params, use_mpc, metropolis)?;
        let n = (params.width as usize)
            .checked_mul(params.height as usize)
            .ok_or("density dimensions overflow")?;
        let channels = if params.fractal_type == FractalType::Nebulabrot {
            3
        } else {
            1
        };
        // Bound hostile file/CLI dimensions before allocation.
        if n > 268_435_456 / channels {
            return Err("density histogram exceeds 2 GiB limit".into());
        }
        Ok(Self {
            params: params.clone(),
            output: DensityOutput {
                width: params.width,
                height: params.height,
                channels: vec![vec![0; n]; channels],
                counters: Default::default(),
                groups: vec![vec![0; 192]; 4],
                identity,
            },
            use_mpc,
            metropolis,
            resume_target: None,
            phase: 0,
            stages: (geometry
                .cover_x
                .max(geometry.cover_y)
                .max(2.0)
                .log2()
                .ceil() as usize)
                .clamp(2, 192),
            chains: vec![None; POPULATION],
            rngs: (0..POPULATION)
                .map(|i| {
                    ChainRng::new(
                        params
                            .density
                            .seed
                            .wrapping_mul(0xD134_2543_DE82_EF95)
                            .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    )
                })
                .collect(),
        })
    }
    /// Reuse points only as candidates; trajectories, scores, warmup and RNGs are new.
    pub fn seed_from(&mut self, previous: &Self) {
        if self.phase>0 || self.output.counters.proposals>0 || self.output.counters.warmup>0 {return;}
        if self.metropolis && self.params.fractal_type == previous.params.fractal_type {
            self.chains = previous
                .chains
                .iter()
                .map(|c| {
                    c.as_ref().map(|c| SavedChain {
                        point: c.point.clone(),
                        radius: 1.0,
                        hits: 0,
                    })
                })
                .collect();
        }
    }
    /// Maximum total-variation distance between four independent coarse histograms.
    /// None means at least one group has no mass. This is not a convergence guarantee.
    pub fn group_stability(&self) -> Option<f64> {
        let totals: Vec<f64> = self
            .output
            .groups
            .iter()
            .map(|g| g.iter().map(|v| *v as f64).sum())
            .collect();
        if totals.iter().any(|t| *t <= 0.0) {
            return None;
        }
        let mut spread: f64 = 0.0;
        for a in 0..4 {
            for b in a + 1..4 {
                let d = self.output.groups[a]
                    .iter()
                    .zip(&self.output.groups[b])
                    .map(|(x, y)| (*x as f64 / totals[a] - *y as f64 / totals[b]).abs())
                    .sum::<f64>()
                    * 0.5;
                spread = spread.max(d);
            }
        }
        Some(spread)
    }
    pub fn initial_budget(&self) -> u64 {
        if self.params.density.budget > 0 {
            self.params.density.budget
        } else {
            self.default_budget()
        }
    }

    pub(crate) fn default_budget(&self) -> u64 {
        let pixels = self.params.width as usize * self.params.height as usize;
        if self.output.channels.len() == 3 {
            crate::fractal::buddhabrot::nebula_budget(pixels) as u64
        } else {
            crate::fractal::buddhabrot::escape_time_budget(pixels) as u64
        }
    }
    pub fn contributing_chains(&self) -> usize {
        self.chains.iter().flatten().filter(|c| c.hits > 0).count()
    }
    /// A cancelled batch never changes the committed calculation.
    pub fn advance(&mut self, budget: u64, cancel: &Arc<AtomicBool>) -> Result<bool, String> {
        if budget == 0 || cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        if calculation_identity(&self.params,self.use_mpc,self.metropolis)?!=self.output.identity {return Err("density definition changed; start a new calculation".into());}
        let orbit = spec(&self.params);
        if self.use_mpc {
            let mut sampler = MpcSampler::new(&self.params, &orbit);
            sampler.cancel = cancel.clone();
            let geometry = AnnealGeometry::new(&self.params, Some(&sampler));
            self.batch(&sampler, &geometry, &orbit, budget.min(BATCH), cancel)
        } else {
            let mut sampler = F64Sampler::new(&self.params);
            sampler.cancel = cancel.clone();
            let geometry = AnnealGeometry::new(&self.params, None);
            self.batch(
                &sampler,
                &geometry,
                &orbit,
                budget.min(
                    (self.params.width as u64 * self.params.height as u64 / 4).clamp(BATCH, 65_536),
                ),
                cancel,
            )
        }
    }
    pub fn accumulate(
        &mut self,
        budget: u64,
        duration: Option<std::time::Duration>,
        cancel: &Arc<AtomicBool>,
    ) -> Result<(), String> {
        self.accumulate_with_progress(budget, duration, cancel, |_| Ok(()))
    }

    /// The observer only sees committed batches, including warmup stages.
    pub fn accumulate_with_progress(
        &mut self,
        budget: u64,
        duration: Option<std::time::Duration>,
        cancel: &Arc<AtomicBool>,
        mut observer: impl FnMut(&Self) -> Result<(), String>,
    ) -> Result<(), String> {
        let start = std::time::Instant::now();
        let target = self
            .output
            .counters
            .proposals
            .checked_add(budget)
            .ok_or("density budget overflow")?;
        if budget > 0 {
            self.resume_target = (target != u64::MAX).then_some(target);
        }
        while self.output.counters.proposals < target {
            if duration.is_some_and(|d| start.elapsed() >= d)
                || !self.advance(target - self.output.counters.proposals, cancel)?
            {
                break;
            }
            if self.output.counters.proposals == target {
                self.resume_target = None;
            }
            observer(self)?;
        }
        Ok(())
    }
    fn batch<S: PersistSampler>(
        &mut self,
        sampler: &S,
        geometry: &AnnealGeometry,
        orbit: &OrbitSpec,
        budget: u64,
        cancel: &Arc<AtomicBool>,
    ) -> Result<bool, String> {
        let local_bytes = 33usize.saturating_mul(
            self.params.width as usize
                * self.params.height as usize
                * self.output.channels.len()
                * 8
                + 4 * 192 * 8,
        );
        if !self.use_mpc
            && !self.metropolis
            && self.params.density.filter == DepositFilter::Point
            && self.params.fractal_type == FractalType::AntiBuddhabrot
            && geometry.cover_x == 1.0
            && geometry.cover_y == 1.0
            && local_bytes <= 256 * 1024 * 1024
        {
            return self.uniform_local(sampler, orbit, budget, cancel);
        }
        let warmup = self.metropolis && self.phase <= self.stages;
        let mut window = if warmup && self.phase < self.stages {
            geometry.window(
                self.phase as f64 / (self.stages - 1) as f64,
                self.params.width as usize,
                self.params.height as usize,
            )
        } else {
            target_window(self.params.width as usize, self.params.height as usize)
        };
        window.filter = self.params.density.filter;
        let radius = if warmup && self.phase < self.stages {
            geometry.span_at(self.phase as f64 / (self.stages - 1) as f64)
        } else {
            1.0
        };
        // Warmup only scores trajectories. No deposits, allocation or full-frame
        // merge are needed until measurement starts.
        let density = (!warmup).then(|| {
            let mut d = Density::new(
                self.output.channels.len(),
                self.params.width as usize,
                self.params.height as usize,
            );
            d.filter = self.params.density.filter;
            d.thresholds = self.params.density.nebula_thresholds;
            d
        });
        let mut rngs = self.rngs.clone();
        let mut states: Vec<Option<ChainState<S::Point>>> = self
            .chains
            .par_iter()
            .map(|saved| -> Result<_, String> {
                let Some(saved) = saved else { return Ok(None) };
                let point = sampler.load_point(&saved.point)?;
                let mut trajectory = Vec::new();
                let trace = sampler.trace(&point, orbit, &mut trajectory);
                Ok(Some(ChainState {
                    point,
                    contribution: if trace.kept {
                        window.score(&trajectory)
                    } else {
                        Score::default()
                    },
                    trajectory,
                    escape_iter: trace.escape_iter,
                    radius_scale: saved.radius,
                }))
            })
            .collect::<Result<_, _>>()?;
        let start = self.output.counters.proposals;
        let stats: Vec<_> = states
            .par_iter_mut()
            .zip(rngs.par_iter_mut())
            .enumerate()
            .map(|(id, (state, rng))| {
                let mut path = Vec::new();
                if self.metropolis {
                    let steps = if warmup {
                        if self.phase == self.stages {
                            128
                        } else {
                            32
                        }
                    } else {
                        chain_samples(start, budget, id)
                    };
                    step_chain(
                        sampler,
                        orbit,
                        &window,
                        radius,
                        steps,
                        rng,
                        state,
                        &mut path,
                        density
                            .as_ref()
                            .map(|d| (d, single as fn(u32) -> u32, id / 32)),
                        cancel,
                    )
                } else {
                    let density = density.as_ref().expect("uniform sampling has no warmup");
                    let mut stats = (0, 0, 0);
                    for _ in 0..chain_samples(start, budget, id) {
                        if cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let c = sampler.uniform_chain(rng);
                        let trace = sampler.trace(&c, orbit, &mut path);
                        stats.0 += 1;
                        if trace.kept {
                            let mask = if density.channels.len() == 3 {
                                density.thresholds.iter().enumerate().fold(0, |m, (i, t)| {
                                    m | if trace.escape_iter <= *t { 1 << i } else { 0 }
                                })
                            } else {
                                1
                            };
                            if window.score(&path).hits > 0 {
                                stats.2 += 1;
                            }
                            density.splat(&path, WEIGHT_SCALE, mask, id / 32);
                        }
                    }
                    stats
                }
            })
            .collect();
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        if let Some(density) = &density {
            if density.overflow.load(Ordering::Relaxed) {
                return Err("density accumulator overflow".into());
            }
            // Preflight every addition so overflow also leaves the session untouched.
            for (dst, src) in self
                .output
                .channels
                .iter()
                .chain(&self.output.groups)
                .zip(density.channels.iter().chain(&density.groups))
            {
                for (a, b) in dst.iter().zip(src) {
                    a.checked_add(b.load(Ordering::Relaxed))
                        .ok_or("density accumulator overflow")?;
                }
            }
        }
        let total = stats
            .iter()
            .fold((0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let mut counters = self.output.counters.clone();
        if warmup {
            counters.warmup = counters
                .warmup
                .checked_add(total.0)
                .ok_or("density counter overflow")?;
        } else {
            counters.proposals = counters
                .proposals
                .checked_add(total.0)
                .ok_or("density counter overflow")?;
            counters.accepted = counters
                .accepted
                .checked_add(total.1)
                .ok_or("density counter overflow")?;
            counters.useful = counters
                .useful
                .checked_add(total.2)
                .ok_or("density counter overflow")?;
        }
        if warmup && self.phase < self.stages {
            for group in states.chunks_mut(32) {
                resample(group);
            }
        }
        self.chains = states
            .iter()
            .map(|s| {
                s.as_ref().map(|s| SavedChain {
                    point: sampler.save_point(&s.point),
                    radius: s.radius_scale,
                    hits: s.contribution.hits,
                })
            })
            .collect();
        self.rngs = rngs;
        if let Some(density) = density {
            for (dst, src) in self
                .output
                .channels
                .iter_mut()
                .chain(&mut self.output.groups)
                .zip(density.channels.into_iter().chain(density.groups))
            {
                for (a, b) in dst.iter_mut().zip(src) {
                    *a += b.into_inner();
                }
            }
        }
        self.output.counters = counters;
        if warmup {
            self.phase += 1;
        }
        Ok(true)
    }
    // Measured optimization for the high-contention global uniform Anti-Buddhabrot scene.
    // Fixed logical blocks; integer merge is exact and independent of Rayon threads.
    // Other views/filters and >256 MiB scratch requirements retain the atomic path.
    fn uniform_local<S: PersistSampler>(
        &mut self,
        sampler: &S,
        orbit: &OrbitSpec,
        budget: u64,
        cancel: &Arc<AtomicBool>,
    ) -> Result<bool, String> {
        let (w, h) = (self.params.width as usize, self.params.height as usize);
        let channels = self.output.channels.len();
        let start = self.output.counters.proposals;
        let mut rngs = self.rngs.clone();
        let thresholds = self.params.density.nebula_thresholds;
        let blocks: Vec<_> = rngs
            .par_chunks_mut(4)
            .enumerate()
            .map(|(block, rngs)| {
                let mut bins = vec![vec![0u64; w * h]; channels];
                let mut groups = vec![vec![0u64; 192]; 4];
                let mut useful = 0u64;
                TRAJECTORY.with(|buffer| {
                    let mut path = buffer.borrow_mut();
                    for (lane, rng) in rngs.iter_mut().enumerate() {
                        let id = block * 4 + lane;
                        for _ in 0..chain_samples(start, budget, id) {
                            if cancel.load(Ordering::Relaxed) {
                                break;
                            }
                            let c = sampler.uniform_chain(rng);
                            let trace = sampler.trace(&c, orbit, &mut path);
                            if !trace.kept {
                                continue;
                            }
                            let mask = if channels == 1 {
                                1
                            } else {
                                thresholds.iter().enumerate().fold(0, |m, (i, cap)| {
                                    m | if trace.escape_iter <= *cap { 1 << i } else { 0 }
                                })
                            };
                            let mut hit = false;
                            for &(x, y) in path.iter() {
                                if !(x >= 0.0 && x < w as f64 && y >= 0.0 && y < h as f64) {
                                    continue;
                                }
                                hit = true;
                                let index = y as usize * w + x as usize;
                                for (c, b) in bins.iter_mut().enumerate() {
                                    if mask & (1 << c) != 0 {
                                        b[index] += WEIGHT_SCALE;
                                    }
                                }
                                groups[id / 32][(y as usize * 12 / h).min(11) * 16
                                    + (x as usize * 16 / w).min(15)] += WEIGHT_SCALE;
                            }
                            useful += u64::from(hit);
                        }
                    }
                });
                (bins, groups, useful)
            })
            .collect();
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let mut merged = vec![vec![0u64; w * h]; channels];
        let mut group_sum = vec![vec![0u64; 192]; 4];
        let mut useful = 0u64;
        for (bins, groups, count) in blocks {
            useful += count;
            for (dst, src) in merged
                .iter_mut()
                .chain(&mut group_sum)
                .zip(bins.into_iter().chain(groups))
            {
                for (a, b) in dst.iter_mut().zip(src) {
                    *a = a.checked_add(b).ok_or("density accumulator overflow")?;
                }
            }
        }
        for (dst, src) in self
            .output
            .channels
            .iter()
            .chain(&self.output.groups)
            .zip(merged.iter().chain(&group_sum))
        {
            for (a, b) in dst.iter().zip(src) {
                a.checked_add(*b).ok_or("density accumulator overflow")?;
            }
        }
        let proposals = self
            .output
            .counters
            .proposals
            .checked_add(budget)
            .ok_or("density counter overflow")?;
        let useful = self
            .output
            .counters
            .useful
            .checked_add(useful)
            .ok_or("density counter overflow")?;
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        for (dst, src) in self
            .output
            .channels
            .iter_mut()
            .chain(&mut self.output.groups)
            .zip(merged.into_iter().chain(group_sum))
        {
            for (a, b) in dst.iter_mut().zip(src) {
                *a += b;
            }
        }
        self.rngs = rngs;
        self.output.counters.proposals = proposals;
        self.output.counters.useful = useful;
        Ok(true)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_snapshot(&self.params)
    }

    pub(crate) fn validate_snapshot(&self, params: &FractalParams) -> Result<(), String> {
        self.output.validate()?;
        params.density.validate()?;
        params
            .density_presentation
            .validate(self.output.channels.len())?;
        if self.output.identity != calculation_identity(params, self.use_mpc, self.metropolis)? {
            return Err("density calculation identity mismatch".into());
        }
        if self.rngs.iter().any(|r| r.state == 0) {
            return Err("invalid density generator state".into());
        }
        if self.chains.len() != POPULATION
            || self.rngs.len() != POPULATION
            || self.stages < 2
            || self.stages > 192
            || self.phase > self.stages + 1
            || self.output.width != self.params.width
            || self.output.height != self.params.height
            || !is_density(self.params.fractal_type)
            || self.output.channels.len()
                != if self.params.fractal_type == FractalType::Nebulabrot {
                    3
                } else {
                    1
                }
        {
            return Err("invalid density sampling state".into());
        }
        for c in self.chains.iter().flatten() {
            if !c.radius.is_finite()
                || !(1e-12..=8.0).contains(&c.radius)
                || c.point.iter().any(|p| {
                    Float::parse(p)
                        .ok()
                        .is_none_or(|v| !Float::with_val(64, v).is_finite())
                })
            {
                return Err("invalid density chain".into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn params(t: FractalType, regime: DensityRegime) -> FractalParams {
        let mut p = crate::fractal::default_params_for_type(t, 24, 18);
        p.iteration_max = 80;
        p.density.nebula_thresholds = [8, 32, 80];
        p.density.regime = regime;
        if regime == DensityRegime::Metropolis {
            p.span_x = 0.5;
            p.span_y = 0.375;
        }
        p
    }
    #[test]
    fn bounded_exposure_selection_matches_full_sort() {
        for n in [0, 1, 999, 1000, 1001, 8191, 8192, 8193, 65537, 250_003] {
            let mut plane: Vec<u64> = (0..n as u64).collect();
            for pattern in 0..5 {
                match pattern {
                    0 => {}
                    1 => plane.reverse(),
                    2 => plane.fill(u64::MAX),
                    3 => {
                        for (i, v) in plane.iter_mut().enumerate() {
                            *v = if i % 3 == 0 { 0 } else { (i as u64 * 7919) % 4093 };
                        }
                    }
                    _ => plane.fill(0),
                }
                let mut sorted: Vec<_> = plane.iter().copied().filter(|&v| v != 0).collect();
                sorted.sort_unstable();
                let expected = if sorted.is_empty() {
                    1.0
                } else {
                    sorted[((sorted.len() - 1) as f64 * 0.999) as usize] as f64
                };
                assert_eq!(exposure_reference(&plane), expected, "n={n}, pattern={pattern}");
            }
        }
    }

    #[test]
    fn observer_failure_leaves_a_resumable_committed_batch() {
        let p = params(FractalType::Buddhabrot, DensityRegime::Uniform);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut split = DensitySession::new(&p, false).unwrap();
        let mut whole = split.clone();
        let err = split
            .accumulate_with_progress(3123, None, &cancel, |session| {
                assert_eq!(session.output.counters.proposals, BATCH);
                Err("write failed".into())
            })
            .unwrap_err();
        assert_eq!(err, "write failed");
        assert_eq!(split.resume_target, Some(3123));
        split.accumulate(3123 - BATCH, None, &cancel).unwrap();
        whole.accumulate(3123, None, &cancel).unwrap();
        assert_eq!(split.resume_target, None);
        assert_eq!(split.output, whole.output);
    }

    #[test]
    fn split_resume_and_thread_counts_are_exact_for_every_family_and_regime() {
        for t in [
            FractalType::Buddhabrot,
            FractalType::Nebulabrot,
            FractalType::AntiBuddhabrot,
        ] {
            for regime in [DensityRegime::Uniform, DensityRegime::Metropolis] {
                let p = params(t, regime);
                let cancel = Arc::new(AtomicBool::new(false));
                let mut continuous = DensitySession::new(&p, false).unwrap();
                rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap()
                    .install(|| continuous.accumulate(2048, None, &cancel).unwrap());
                let mut split = DensitySession::new(&p, false).unwrap();
                split.accumulate(777, None, &cancel).unwrap();
                let path = std::env::temp_dir().join(format!(
                    "density-resume-{}-{}-{regime:?}.fdensity",
                    std::process::id(),
                    t.id()
                ));
                crate::io::fdensity::save(&path, &split).unwrap();
                split = crate::io::fdensity::load(&path).unwrap();
                std::fs::remove_file(path).unwrap();
                rayon::ThreadPoolBuilder::new()
                    .num_threads(3)
                    .build()
                    .unwrap()
                    .install(|| split.accumulate(1271, None, &cancel).unwrap());
                assert_eq!(
                    continuous.output.channels, split.output.channels,
                    "{t:?} {regime:?}"
                );
                assert_eq!(continuous.output.counters, split.output.counters);
                assert_eq!(
                    serde_json::to_value(&continuous.rngs).unwrap(),
                    serde_json::to_value(&split.rngs).unwrap()
                );
            }
        }
    }
    #[test]
    fn mpc_resume_including_warmup_is_exact() {
        let p = params(FractalType::Buddhabrot, DensityRegime::Metropolis);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut a = DensitySession::new(&p, true).unwrap();
        let mut b = a.clone();
        rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| a.accumulate(129, None, &cancel).unwrap());
        b.advance(129, &cancel).unwrap();
        b = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
        b.accumulate(17, None, &cancel).unwrap();
        b = serde_json::from_slice(&serde_json::to_vec(&b).unwrap()).unwrap();
        rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap().install(|| b.accumulate(112, None, &cancel).unwrap());
        assert_eq!(a.output.channels, b.output.channels);
        assert_eq!(a.output.counters, b.output.counters);
    }
    #[test]
    fn presentation_changes_do_not_touch_sampling() {
        let mut s = DensitySession::new(
            &params(FractalType::Nebulabrot, DensityRegime::Uniform),
            false,
        )
        .unwrap();
        s.accumulate(2000, None, &Arc::new(AtomicBool::new(false)))
            .unwrap();
        let before = serde_json::to_vec(&s).unwrap();
        let rgb = s.output.colorize(&s.params).unwrap();
        let mut p = s.params.clone();
        p.density_presentation.exposure = -2.0;
        p.density_presentation.gamma = 2.2;
        assert_ne!(rgb, s.output.colorize(&p).unwrap());
        assert_eq!(before, serde_json::to_vec(&s).unwrap());
    }
    #[test]
    fn cancellation_inside_mpc_discards_the_batch() {
        let mut p = params(FractalType::AntiBuddhabrot, DensityRegime::Uniform);
        p.iteration_max = 1_000_000;
        let mut s = DensitySession::new(&p, true).unwrap();
        let before = serde_json::to_vec(&s).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        // Measure the cancellation path independently of long renders
        // queued by other tests on the process-wide Rayon pool.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let c = cancel.clone();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            let requested=std::time::Instant::now();
            c.store(true, Ordering::Relaxed);
            requested
        });
        let start = std::time::Instant::now();
        assert!(!pool.install(|| s.advance(1024, &cancel)).unwrap());
        let requested = worker.join().unwrap();
        println!("MPC cancellation response: {:.3} ms",requested.elapsed().as_secs_f64()*1000.0);
        assert!(start.elapsed() < std::time::Duration::from_secs(2));
        assert_eq!(before, serde_json::to_vec(&s).unwrap());
    }
    #[test]
    fn overflow_is_transactional() {
        let p = params(FractalType::AntiBuddhabrot, DensityRegime::Uniform);
        let mut s = DensitySession::new(&p, false).unwrap();
        s.output.channels[0].fill(u64::MAX);
        let before = serde_json::to_vec(&s).unwrap();
        assert!(s.advance(1024, &Arc::new(AtomicBool::new(false))).is_err());
        assert_eq!(before, serde_json::to_vec(&s).unwrap());
    }
    #[test]
    fn bilinear_deposit_conserves_mass_before_clipping_and_matches_score() {
        let mut d = Density::new(1, 4, 4);
        d.filter = DepositFilter::Bilinear;
        d.splat(&vec![(1.25, 2.25)], WEIGHT_SCALE, 1, 0);
        assert_eq!(
            d.channels[0]
                .iter()
                .map(|n| n.load(Ordering::Relaxed))
                .sum::<u64>(),
            WEIGHT_SCALE
        );
        let mut d = Density::new(1, 4, 4);
        d.filter = DepositFilter::Bilinear;
        let trajectory = vec![(-0.25, 1.5)];
        d.splat(&trajectory, WEIGHT_SCALE, 1, 0);
        assert_eq!(
            d.channels[0]
                .iter()
                .map(|n| n.load(Ordering::Relaxed))
                .sum::<u64>(),
            WEIGHT_SCALE / 4
        );
        let mut window = target_window(4, 4);
        window.filter = DepositFilter::Bilinear;
        assert_eq!(window.score(&trajectory).soft, 0.25);
    }
    #[test]
    fn local_blocks_match_atomic_deposition_exactly() {
        let cancel = Arc::new(AtomicBool::new(false));
        for t in [FractalType::Nebulabrot, FractalType::AntiBuddhabrot] {
            let p = params(t, DensityRegime::Uniform);
            let mut local = DensitySession::new(&p, false).unwrap();
            let mut atomic = local.clone();
            let sampler = F64Sampler::new(&p);
            let orbit = spec(&p);
            let atomic_geometry = AnnealGeometry {
                cover_x: 2.0,
                cover_y: 2.0,
            };
            for budget in [777, 2048, 1271] {
                local
                    .uniform_local(&sampler, &orbit, budget, &cancel)
                    .unwrap();
                atomic
                    .batch(&sampler, &atomic_geometry, &orbit, budget, &cancel)
                    .unwrap();
            }
            assert_eq!(local.output, atomic.output);
        }
    }

    #[test]
    fn common_exposure_uses_the_same_transfer_function_for_equal_masses() {
        let mut p = params(FractalType::Nebulabrot, DensityRegime::Uniform);
        p.width = 100;
        p.height = 1;
        let mut s = DensitySession::new(&p, false).unwrap();
        s.output.channels[0].fill(1);
        s.output.channels[0][50..].fill(10000);
        s.output.channels[1].fill(1);
        s.output.channels[2].fill(10);
        s.output.channels[2][0] = 1;
        p.density_presentation.common_exposure = true;
        let rgb = s.output.colorize(&p).unwrap();
        assert_eq!(rgb[0], rgb[1]);
        assert_eq!(rgb[1], rgb[2]);
    }

    #[test]
    fn configurable_nebula_counts_match_each_buddhabrot_ceiling() {
        let mut p = params(FractalType::Nebulabrot, DensityRegime::Uniform);
        p.density.nebula_thresholds = [1, 2, 3];
        p.bailout = 2.0;
        let cancel = Arc::new(AtomicBool::new(false));
        let mut nebula = DensitySession::new(&p, false).unwrap();
        nebula.accumulate(2048, None, &cancel).unwrap();
        for (channel, ceiling) in [1, 2, 3].into_iter().enumerate() {
            p.fractal_type = FractalType::Buddhabrot;
            p.iteration_max = ceiling;
            let mut buddha = DensitySession::new(&p, false).unwrap();
            buddha.accumulate(2048, None, &cancel).unwrap();
            assert_eq!(nebula.output.channels[channel], buddha.output.channels[0]);
        }
        p.density.nebula_thresholds = [3, 2, 1];
        assert!(DensitySession::new(&p, false).is_err());
    }
    #[test]
    fn transient_and_minimum_escape_affect_only_retained_deposits() {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut p = params(FractalType::AntiBuddhabrot, DensityRegime::Uniform);
        p.iteration_max = 20;
        let mut original = DensitySession::new(&p, false).unwrap();
        original.accumulate(2048, None, &cancel).unwrap();
        p.density.transient = 1;
        let mut trimmed = DensitySession::new(&p, false).unwrap();
        trimmed.accumulate(2048, None, &cancel).unwrap();
        let sum = |s: &DensitySession| s.output.channels[0].iter().sum::<u64>();
        assert_eq!(
            sum(&original) - sum(&trimmed),
            original.output.counters.useful * WEIGHT_SCALE
        );
        p.density.transient = 20;
        let mut empty = DensitySession::new(&p, false).unwrap();
        empty.accumulate(2048, None, &cancel).unwrap();
        assert_eq!(sum(&empty), 0);
        p.fractal_type = FractalType::Buddhabrot;
        p.density.minimum_escape = 21;
        let mut empty = DensitySession::new(&p, false).unwrap();
        empty.accumulate(2048, None, &cancel).unwrap();
        assert_eq!(sum(&empty), 0);
    }
    #[test]
    fn reused_candidates_start_with_empty_histograms_and_new_warmup() {
        let cancel = Arc::new(AtomicBool::new(false));
        let mut p = params(FractalType::Buddhabrot, DensityRegime::Metropolis);
        let mut old = DensitySession::new(&p, false).unwrap();
        old.accumulate(2048, None, &cancel).unwrap();
        p.center_x += 0.1;
        let mut new = DensitySession::new(&p, false).unwrap();
        new.seed_from(&old);
        assert_ne!(old.output.identity, new.output.identity);
        assert_eq!(new.output.counters.proposals, 0);
        new.advance(1024, &cancel).unwrap();
        assert!(new.output.counters.warmup > 0);
        assert!(new.output.channels.iter().flatten().all(|v| *v == 0));
    }

    #[test]
    fn different_seeds_do_not_shift_the_same_chain_population() {
        let mut states = std::collections::HashSet::new();
        let mut p = params(FractalType::Buddhabrot, DensityRegime::Metropolis);
        for seed in 0..5 {
            p.density.seed = seed;
            let session = DensitySession::new(&p, false).unwrap();
            for rng in session.rngs {
                assert!(states.insert(rng.state), "overlapping seed populations");
            }
        }
    }

    #[test]
    fn changing_an_active_definition_cannot_mix_histograms() {
        let p=params(FractalType::Buddhabrot,DensityRegime::Uniform);
        let mut s=DensitySession::new(&p,false).unwrap();let cancel=Arc::new(AtomicBool::new(false));
        s.accumulate(1024,None,&cancel).unwrap();let before=s.output.clone();
        s.params.center_x+=0.1;assert!(s.advance(1024,&cancel).is_err());assert_eq!(s.output,before);
    }

    #[test]
    fn old_parameters_get_density_defaults() {
        let p = params(FractalType::Buddhabrot, DensityRegime::Uniform);
        let mut json = serde_json::to_value(&p).unwrap();
        json.as_object_mut().unwrap().remove("density");
        json.as_object_mut().unwrap().remove("density_presentation");
        let p: FractalParams = serde_json::from_value(json).unwrap();
        assert_eq!(p.density, Default::default());
        assert_eq!(p.density_presentation, Default::default());
    }
}

/// Release benchmark of complete uniform batches, including allocation and merge.
/// Both paths consume the same streams; only the deposition backend is changed.
pub fn compare_uniform_backends(params: &FractalParams, budget: u64) -> serde_json::Value {
    let mut p = params.clone();
    p.density.regime = DensityRegime::Uniform;
    let cancel = Arc::new(AtomicBool::new(false));
    let sampler = F64Sampler::new(&p);
    let orbit = spec(&p);
    let real_geometry = AnnealGeometry::new(&p, None);
    let forced_atomic = AnnealGeometry {
        cover_x: real_geometry.cover_x.max(2.0),
        cover_y: real_geometry.cover_y.max(2.0),
    };
    let batch = (p.width as u64 * p.height as u64 / 4).clamp(BATCH, 65_536);
    let mut times = [Vec::new(), Vec::new()];
    let mut exact = true;
    for repetition in 0..5 {
        let mut results = Vec::new();
        for path in [repetition % 2, (repetition + 1) % 2] {
            let start = std::time::Instant::now();
            let mut session = DensitySession::new(&p, false).unwrap();
            while session.output.counters.proposals < budget {
                session
                    .batch(
                        &sampler,
                        if path == 0 {
                            &forced_atomic
                        } else {
                            &real_geometry
                        },
                        &orbit,
                        (budget - session.output.counters.proposals).min(batch),
                        &cancel,
                    )
                    .unwrap();
            }
            times[path].push(start.elapsed().as_secs_f64());
            results.push(session.output);
        }
        exact &= results[0] == results[1];
    }
    let mut sorted = times.clone();
    for t in &mut sorted {
        t.sort_by(f64::total_cmp);
    }
    serde_json::json!({"proposal_budget":budget,"atomic_seconds":times[0],"selected_backend_seconds":times[1],"median_speedup":sorted[0][2]/sorted[1][2],"histograms_exact":exact})
}
