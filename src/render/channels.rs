//! Canaux annexes (distance, pièges d'orbite, Wings) d'un rendu DÉJÀ fait.
//!
//! Le rendu de production tourne sans canal — noyaux par lots, suivi de
//! fiabilité, correction, perturbation : mêmes comptes que dans tout autre mode
//! de couleur. Cette passe rejoue ensuite l'orbite des seuls pixels évadés,
//! dont le nombre de pas est connu, pour en tirer les canaux.
//!
//! Avant (2026-12-25), demander un canal coupait lots, suivi et correction :
//! 8 % de comptes faux au bord Mandelbrot ×4096, 9,7 s au lieu de 1,2 en 720p,
//! et un refus au-delà de 1e13 pour les pièges.
//!
//! Le z final du rendu JUGE le rejeu : un rejeu f64 qui n'y retombe pas (pixel
//! corrigé, vue profonde) est refait plus précisément.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use num_complex::Complex64;
use rayon::prelude::*;

use super::channel_perturb::Reference;
use super::channel_replay::{conformal, replay_dd, replay_f64, replay_qd, Acc, Orbit, Replayed, Want};
use super::output::RenderOutput;
use super::std_reliability::GmpPointContext;
use crate::fractal::bytecode::delta_form::DeltaState;
use crate::fractal::bytecode::interp_gmp::GmpInterpState;
use crate::fractal::bytecode::pixel_loop_scaled::is_plain_mandelbrot;
use crate::fractal::perturbation::delta::with_square_table;
use crate::fractal::bytecode::{direct_dd, formula_for_params, Formula};
use crate::fractal::orbit_traps::OrbitData;
use crate::fractal::perturbation::dd::DoubleDouble;
use crate::fractal::perturbation::orbit::ReferenceOrbitCache;
use crate::fractal::perturbation::qd::Qd;
use crate::fractal::perturbation::{
    compute_perturbation_precision_bits, direct_point, direct_points, direct_stage_fits, effective_pixel_size,
    render_perturbation_with_cache, DcGmpContext,
};
use crate::fractal::wisdom::Algorithm;
use crate::fractal::FractalParams;

/// Écart relatif au z final du rendu en deçà duquel un rejeu est accepté.
const SAME_ORBIT: f64 = 1e-3;

/// Pixels rejoués par tâche.
const CHUNK: usize = 512;

/// Cette passe sait-elle produire les canaux demandés après un rendu qui les
/// ignore ? Non pour les trajectoires brutes (`compact == false`), la détection
/// d'intérieur (elle a besoin de la dérivée des pixels au plafond) et le moteur
/// bytecode coupé.
pub(crate) fn can_defer(params: &FractalParams, compact: bool, algorithm: Algorithm) -> bool {
    let c = &params.channels;
    // Types sans formule : aucun canal, sur aucun chemin — mais seul le path
    // f64 le dit par des canaux vides ; les autres laissent la colorisation
    // vérifiée refuser.
    (compact || !c.enable_orbit_traps)
        && !c.enable_interior_detection
        && params.engine.use_bytecode_engine
        && (algorithm == Algorithm::StandardF64 || formula_for_params(params).is_some())
}

/// Produit les canaux de `out`. `approximate` : `out` contient des pixels
/// copiés d'une frame voisine (écho XaoS), dont le compte n'est pas le leur.
/// `None` si annulé.
pub(crate) fn fill(
    params: &FractalParams,
    out: &mut RenderOutput,
    approximate: bool,
    algorithm: Algorithm,
    cancel: &Arc<AtomicBool>,
    orbit_cache: &mut Option<Arc<ReferenceOrbitCache>>,
) -> Option<()> {
    let t = std::time::Instant::now();
    let want = Want {
        distance: params.channels.enable_distance_estimation,
        trap: params.channels.enable_orbit_traps.then_some(params.channels.orbit_trap_type),
    };
    let n = out.iterations.len();
    let mut pass = Pass { params, want, approximate, cancel, out, julia: Formula::is_julia_for(params.fractal_type) };
    if want.distance {
        pass.out.distances = vec![f64::INFINITY; n];
    }
    if want.trap.is_some() {
        pass.out.orbits = vec![None; n];
    }
    let Some(formula) = formula_for_params(params) else {
        return Some(());
    };
    // Matrice K du nucleus : elle fait partie de la vue rendue.
    let framed = orbit_cache
        .as_ref()
        .filter(|_| params.engine.find_nucleus && algorithm == Algorithm::Perturbation)
        .and_then(|c| c.nucleus_transform)
        .map(|(k, rotation)| {
            let mut p = params.clone();
            (p.transform_k, p.rotation) = (Some(k), rotation);
            p
        });
    if let Some(p) = framed.as_ref() {
        pass.params = p;
    }

    let mut left: Vec<usize> = (0..n).filter(|&i| pass.out.iterations[i] < params.iteration_max).collect();
    let mut stages = [0usize; 6];
    let mut times = [0f64; 4];
    let mut lap = std::time::Instant::now();
    let mut mark = |k: usize| {
        times[k] = lap.elapsed().as_secs_f64();
        lap = std::time::Instant::now();
    };
    if effective_pixel_size(params) > 1e-15 {
        left = pass.f64_stage(&formula, left);
        stages[0] = left.len();
        mark(0);
        if approximate {
            left = pass.recounted_stage(&formula, left);
        }
    }
    if algorithm == Algorithm::Perturbation && !left.is_empty() && !pass.cancelled() {
        if !approximate && is_plain_mandelbrot(&formula) {
            left = pass.lanes_stage(left, orbit_cache.as_deref());
        }
        // (Ce qu'ils laissent est au-delà du f64, sauf vue ou référence hors de
        // leur domaine.)
        left = if left.len() < n / 8 {
            left
        } else if want.trap.is_none() && conformal(&formula.phases) {
            pass.bla_stage(left, orbit_cache)?
        } else {
            pass.perturbed_stage(&formula, left, orbit_cache.as_deref())
        };
        stages[1] = left.len();
        mark(1);
    }
    if !left.is_empty() && !pass.cancelled() {
        let ctx = GmpPointContext::new(pass.params);
        if direct_stage_fits(params, 106.0) {
            let seed = (DoubleDouble::from_f64(params.seed.re), DoubleDouble::from_f64(params.seed.im));
            left = pass.direct_stage(&formula, left, &ctx, seed, direct_dd::dd_from_gmp, replay_dd, Trust::SameZ);
        }
        stages[2] = left.len();
        mark(2);
        if direct_stage_fits(params, 212.0) && !left.is_empty() && !pass.cancelled() {
            let seed = (Qd::from_f64(params.seed.re), Qd::from_f64(params.seed.im));
            left = pass.direct_stage(&formula, left, &ctx, seed, direct_dd::qd_from_gmp, replay_qd, Trust::SameCount);
        }
        stages[3] = left.len();
        mark(3);
        // Orbite chaotique : jusqu'à ~1 bit par pas. La précision double tant que
        // des pixels ne s'évadent pas au pas du rendu.
        let need = left.iter().map(|&i| pass.out.iterations[i]).max().unwrap_or(0);
        let refused = direct_stage_fits(params, 212.0);
        let mut prec = if refused { ctx.prec.max(512) } else { ctx.prec };
        while !left.is_empty() && !pass.cancelled() {
            let last = prec >= ctx.prec.saturating_add(need);
            let before = left.len();
            left = pass.gmp_stage(&formula, left, prec, last);
            if crate::fractal::perturbation::perf_enabled() {
                eprintln!("[CHANNELS-GMP] bits={prec} px={before} left={}", left.len());
            }
            prec = prec.saturating_mul(2);
        }
    }
    if crate::fractal::perturbation::perf_enabled() {
        eprintln!(
            "[CHANNELS] px={n} left: f64={} perturbation={} dd={} qd={} times={times:.3?} time={:.3}s",
            stages[0],
            stages[1],
            stages[2],
            stages[3],
            t.elapsed().as_secs_f64()
        );
    }
    (!pass.cancelled()).then_some(())
}

/// Preuve exigée d'un rejeu. Le z final d'un pixel corrigé n'est garanti qu'à
/// ~1 % près : au-delà du double-double, c'est la sortie au pas même du rendu
/// qui fait foi (en f64 elle pourrait être une coïncidence d'orbite chaotique).
#[derive(Clone, Copy, PartialEq)]
enum Trust {
    SameZ,
    SameCount,
    All,
}

struct Pass<'a> {
    params: &'a FractalParams,
    want: Want,
    approximate: bool,
    cancel: &'a Arc<AtomicBool>,
    out: &'a mut RenderOutput,
    julia: bool,
}

impl Pass<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    /// Range les rejeux acceptés, renvoie les pixels des autres.
    fn keep(&mut self, pixels: &[usize], steps: Option<&[u32]>, replayed: Vec<Replayed>, trust: Trust) -> Vec<usize> {
        let escape = self.params.bailout * self.params.bailout;
        let mut left = Vec::new();
        for (k, (&i, r)) in pixels.iter().zip(&replayed).enumerate() {
            let z = self.out.zs[i];
            let close = (r.z - z).norm_sqr() <= SAME_ORBIT * SAME_ORBIT * z.norm_sqr();
            let accepted = match trust {
                Trust::SameZ => close,
                Trust::SameCount => close || (r.before.norm_sqr() < escape && r.z.norm_sqr() >= escape),
                Trust::All => true,
            };
            if !accepted {
                left.push(i);
                continue;
            }
            let steps = steps.map_or(self.out.iterations[i], |s| s[k]);
            if self.want.distance && steps > 0 && steps < self.params.iteration_max {
                self.out.distances[i] = distance(r, self.julia);
            }
            if let Some(trap) = self.want.trap {
                self.out.orbits[i] = Some(OrbitData::reduced(trap, r.trap, r.wings_sum, r.wings_count as usize));
            }
        }
        left
    }

    /// `f` sur chaque paquet de pixels, en parallèle ; vide si annulé.
    fn chunks(&self, pixels: &[usize], f: impl Fn(&[usize]) -> Vec<Replayed> + Sync) -> Vec<Replayed> {
        let run = |px: &[usize]| if self.cancelled() { Vec::new() } else { f(px) };
        let parts: Vec<Vec<Replayed>> = pixels.par_chunks(CHUNK).map(run).collect();
        parts.concat()
    }

    fn orbit<'b, S>(&self, formula: &'b Formula, other: (S, S)) -> Orbit<'b, S> {
        Orbit { phases: &formula.phases, other, julia: self.julia }
    }

    fn f64_stage(&mut self, formula: &Formula, pixels: Vec<usize>) -> Vec<usize> {
        let grid = PixelGrid::new(self.params);
        let orbit = self.orbit(formula, (self.params.seed.re, self.params.seed.im));
        let iterations = &self.out.iterations;
        let replayed = self.chunks(&pixels, |px| {
            let points: Vec<_> = px.iter().map(|&i| grid.point(i)).map(|z| (z.re, z.im)).collect();
            let steps: Vec<u32> = px.iter().map(|&i| iterations[i]).collect();
            replay_f64(orbit, &points, &steps, self.want)
        });
        self.keep(&pixels, None, replayed, Trust::SameZ)
    }

    /// Pixels copiés d'une frame voisine : leur propre orbite f64.
    fn recounted_stage(&mut self, formula: &Formula, pixels: Vec<usize>) -> Vec<usize> {
        use crate::fractal::bytecode::interp_batch::iterate_bytecode_f64_batch;
        let grid = PixelGrid::new(self.params);
        let p = self.params;
        let counts: Vec<Vec<u32>> = pixels
            .par_chunks(CHUNK)
            .map(|px| {
                let points: Vec<_> = px.iter().map(|&i| grid.point(i)).collect();
                let mut it = vec![0; px.len()];
                let mut z = vec![Complex64::default(); px.len()];
                let phases = &formula.phases;
                iterate_bytecode_f64_batch(phases, &points, p.seed, self.julia, p.iteration_max, p.bailout, &mut it, &mut z);
                it
            })
            .collect();
        // Un voisin copié peut être au plafond à sa vraie place : pas de canal.
        let (pixels, steps): (Vec<usize>, Vec<u32>) =
            pixels.into_iter().zip(counts.concat()).filter(|&(_, n)| n < p.iteration_max).unzip();
        let orbit = self.orbit(formula, (p.seed.re, p.seed.im));
        let work: Vec<(usize, u32)> = pixels.iter().copied().zip(steps.iter().copied()).collect();
        let parts: Vec<Vec<Replayed>> = work
            .par_chunks(CHUNK)
            .map(|w| {
                let points: Vec<_> = w.iter().map(|&(i, _)| grid.point(i)).map(|z| (z.re, z.im)).collect();
                let steps: Vec<u32> = w.iter().map(|&(_, n)| n).collect();
                replay_f64(orbit, &points, &steps, self.want)
            })
            .collect();
        self.keep(&pixels, Some(&steps), parts.concat(), Trust::All)
    }

    /// Vue profonde, `z² + c` : perturbation f64 par voies.
    fn lanes_stage(&mut self, pixels: Vec<usize>, cache: Option<&ReferenceOrbitCache>) -> Vec<usize> {
        let Some(cache) = cache.filter(|_| effective_pixel_size(self.params) > 1e-280) else {
            return pixels;
        };
        let p = self.params;
        let ctx = DcGmpContext::with_reference(p, compute_perturbation_precision_bits(p), cache);
        let width = p.width.max(1) as usize;
        let (iterations, want) = (&self.out.iterations, self.want);
        let replayed = with_square_table(p, &cache.orbit, |table| {
            let r = Reference::new(&cache.orbit, table.filter(|_| want.trap.is_none()), self.julia)?;
            Some(self.chunks(&pixels, |px| {
                let dc = |&i: &usize| {
                    let dc = ctx.compute_dc_ref(i % width, i / width);
                    Complex64::new(dc.real().to_f64(), dc.imag().to_f64())
                };
                let dcs: Vec<_> = px.iter().map(dc).collect();
                let steps: Vec<u32> = px.iter().map(|&i| iterations[i]).collect();
                r.replay(&dcs, &steps, want, self.cancel)
            }))
        });
        match replayed {
            Some(replayed) => self.keep(&pixels, None, replayed, Trust::SameZ),
            None => pixels,
        }
    }

    /// Vue profonde, distance seule, formule conforme : la boucle de
    /// perturbation qui porte la dérivée à travers les sauts BLA.
    fn bla_stage(
        &mut self,
        pixels: Vec<usize>,
        orbit_cache: &mut Option<Arc<ReferenceOrbitCache>>,
    ) -> Option<Vec<usize>> {
        let mut params = self.params.clone();
        params.channels.enable_orbit_traps = false;
        let ((iterations, zs, distances), cache) =
            render_perturbation_with_cache(&params, self.cancel, None, orbit_cache.as_ref(), None, None)?;
        *orbit_cache = Some(cache);
        let (its, tol) = (&self.out.iterations, SAME_ORBIT * SAME_ORBIT);
        let same = |i: usize| {
            let z = self.out.zs[i];
            iterations[i] == its[i] && distances[i].is_finite() && (zs[i] - z).norm_sqr() <= tol * z.norm_sqr()
        };
        let (done, left): (Vec<usize>, Vec<usize>) = pixels.into_iter().partition(|&i| self.approximate || same(i));
        for i in done {
            self.out.distances[i] = distances[i];
        }
        Some(left)
    }

    /// Vue profonde, pièges ou formule à pliage : perturbation f64 pas à pas
    /// autour de l'orbite de référence du rendu.
    fn perturbed_stage(
        &mut self,
        formula: &Formula,
        pixels: Vec<usize>,
        cache: Option<&ReferenceOrbitCache>,
    ) -> Vec<usize> {
        let Some(cache) = cache else {
            return pixels;
        };
        let refs = &cache.orbit.z_ref_f64;
        if refs.len() < 2 || formula.phases.len() != 1 || effective_pixel_size(self.params) < 1e-280 {
            return pixels;
        }
        let ctx = DcGmpContext::with_reference(self.params, compute_perturbation_precision_bits(self.params), cache);
        let width = self.params.width.max(1) as usize;
        let (out, seed) = (&*self.out, self.params.seed);
        let replayed = self.chunks(&pixels, |px| {
            let one = |&i: &usize| {
                let dc = ctx.compute_dc_ref(i % width, i / width);
                let dc = Complex64::new(dc.real().to_f64(), dc.imag().to_f64());
                self.perturbed_pixel(formula, cache, seed, dc, out.iterations[i])
            };
            px.iter().map(one).collect()
        });
        self.keep(&pixels, None, replayed, if self.approximate { Trust::All } else { Trust::SameZ })
    }

    fn perturbed_pixel(
        &self,
        formula: &Formula,
        cache: &ReferenceOrbitCache,
        seed: Complex64,
        dc: Complex64,
        steps: u32,
    ) -> Replayed {
        let orbit = &cache.orbit;
        let refs = &orbit.z_ref_f64;
        let phase = &formula.phases[0];
        let (mut delta, dc, c_ref) = if self.julia {
            (dc, Complex64::default(), seed)
        } else {
            (Complex64::default(), dc, orbit.cref)
        };
        let origin = if self.julia { refs[0] } else { Complex64::default() };
        let mut m = 0usize;
        let mut z = refs[0] + delta;
        let mut before = z;
        let mut acc = Acc::<1, 2, true>::new();
        acc.start(0, self.julia, z, self.want.trap);
        let lane = |v: f64| crate::fractal::bytecode::direct_simd::V([v]);
        let escape = self.params.bailout * self.params.bailout;
        for _ in 0..steps {
            if self.approximate && z.norm_sqr() >= escape {
                break;
            }
            acc.derive(phase, lane(z.re), lane(z.im), self.julia);
            let mut state = DeltaState::new(refs[m], delta);
            state.step_delta_only(phase, c_ref, dc);
            delta = state.delta;
            m += 1;
            before = z;
            z = refs[m] + delta;
            acc.point(lane(z.re), lane(z.im), self.want.trap, true);
            // Rebase F3, relatif à Z[0] ; fin de référence comprise.
            let rebased = (refs[m] - origin) + delta;
            if m + 1 >= refs.len() {
                match orbit.wrap_periodic(m as u32) {
                    Some(wrapped) => m = wrapped as usize,
                    None => (delta, m) = (rebased, 0),
                }
                if m + 1 >= refs.len() {
                    (delta, m) = (rebased, 0);
                }
            } else if rebased.norm_sqr() < delta.norm_sqr() {
                (delta, m) = (rebased, 0);
            }
        }
        acc.finish(0, before, z, self.want.trap)
    }

    /// Itération directe à la précision de `replay`, depuis le point exact.
    fn direct_stage<S: Copy + Send + Sync>(
        &mut self,
        formula: &Formula,
        pixels: Vec<usize>,
        ctx: &GmpPointContext,
        seed: (S, S),
        conv: impl Fn(&rug::Float) -> S + Sync,
        replay: impl Fn(Orbit<'_, S>, &[(S, S)], &[u32], Want) -> Vec<Replayed> + Sync,
        trust: Trust,
    ) -> Vec<usize> {
        let points = direct_points(self.params, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &pixels, conv);
        let steps: Vec<u32> = pixels.iter().map(|&i| self.out.iterations[i]).collect();
        let orbit = self.orbit(formula, seed);
        // Petits paquets : peu de pixels, chers et de longueurs inégales.
        let parts: Vec<Vec<Replayed>> = points
            .par_chunks(64)
            .zip(steps.par_chunks(64))
            .map(|(p, s)| if self.cancelled() { Vec::new() } else { replay(orbit, p, s, self.want) })
            .collect();
        self.keep(&pixels, None, parts.concat(), trust)
    }

    /// Dernier recours ; `last` : meilleur effort, accepté sans vérification.
    fn gmp_stage(&mut self, formula: &Formula, pixels: Vec<usize>, prec: u32, last: bool) -> Vec<usize> {
        let mut params = self.params.clone();
        params.engine.precision_bits = prec;
        let base = GmpPointContext::new(self.params);
        let wide = |hp: &Option<String>, f: &rug::Float| match hp.as_deref().map(rug::Float::parse) {
            Some(Ok(v)) => rug::Float::with_val(prec, v),
            _ => rug::Float::with_val(prec, f),
        };
        let (cx, cy) = (wide(&params.center_x_hp, &base.cx), wide(&params.center_y_hp, &base.cy));
        let dc_ctx = DcGmpContext::new(&params, prec);
        let width = params.width.max(1) as usize;
        let seed = rug::Complex::with_val(prec, (params.seed.re, params.seed.im));
        let iterations = &self.out.iterations;
        let escape = params.bailout * params.bailout;
        let one = |&i: &usize| {
            let (re, im) = direct_point(&params, &cx, &cy, &dc_ctx, i, width);
            let point = rug::Complex::with_val(prec, (re, im));
            let (z0, c) = if self.julia { (point, seed.clone()) } else { (seed.clone(), point) };
            let mut state = GmpInterpState::new(prec, z0);
            let lane = |v: f64| crate::fractal::bytecode::direct_simd::V([v]);
            let f64s = |z: &rug::Complex| Complex64::new(z.real().to_f64(), z.imag().to_f64());
            let mut z = f64s(&state.z);
            let mut before = z;
            let mut acc = Acc::<1, 2, true>::new();
            acc.start(0, self.julia, z, self.want.trap);
            for k in 0..iterations[i] {
                if k % 1024 == 0 && self.cancelled() {
                    break;
                }
                acc.derive(&formula.phases[state.phase], lane(z.re), lane(z.im), self.julia);
                state.step(formula, &c);
                before = z;
                z = f64s(&state.z);
                // Évadée avant l'heure : pas l'orbite du rendu.
                if !last && k + 1 < iterations[i] && z.norm_sqr() >= escape {
                    return Replayed { z: Complex64::new(f64::NAN, f64::NAN), ..Default::default() };
                }
                acc.point(lane(z.re), lane(z.im), self.want.trap, true);
            }
            acc.finish(0, before, z, self.want.trap)
        };
        let replayed: Vec<Replayed> = pixels.par_iter().with_max_len(1).map(one).collect();
        self.keep(&pixels, None, replayed, if last { Trust::All } else { Trust::SameCount })
    }
}

/// Distance extérieure estimée : `2·|z|·ln|z| / |ẑᵀ·J|` (Mandelbrot-like),
/// `|z|·ln|z| / |ẑᵀ·J|` (Julia).
fn distance(r: &Replayed, julia: bool) -> f64 {
    let z = r.z.norm().max(2.0);
    if r.stretch > 1e-300 {
        (if julia { 1.0 } else { 2.0 }) * z * z.ln() / r.stretch
    } else {
        f64::INFINITY
    }
}

/// Mapping pixel → point du path f64 standard (mêmes opérations, mêmes bits).
struct PixelGrid<'a> {
    params: &'a FractalParams,
    rot: Option<(f64, f64, f64, f64)>,
}

impl<'a> PixelGrid<'a> {
    fn new(params: &'a FractalParams) -> Self {
        Self { params, rot: params.transform_matrix() }
    }

    fn point(&self, idx: usize) -> Complex64 {
        let p = self.params;
        let width = p.width as usize;
        let (i, j) = (idx % width, idx / width);
        let (jx, jy) = match p.sampling.aa_jitter {
            Some((k, scale)) => crate::fractal::jitter::pixel_offset(width, i, j, k, scale),
            None => (p.sampling.aa_subpixel_offset[0], p.sampling.aa_subpixel_offset[1]),
        };
        let dx = ((i as f64 + 0.5 + jx) / p.width as f64 - 0.5) * p.span_x;
        let dy = ((j as f64 + 0.5 + jy) / p.height as f64 - 0.5) * p.span_y;
        let (dx, dy) = match self.rot {
            Some((a, b, c, d)) => (a * dx + b * dy, c * dx + d * dy),
            None => (dx, dy),
        };
        p.plane_transform.transform(Complex64::new(p.center_x + dx, p.center_y + dy))
    }
}

#[cfg(test)]
#[path = "channels_tests.rs"]
mod tests;
