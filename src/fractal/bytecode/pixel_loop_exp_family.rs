//! Tier exp (pixel < 1e-280) des formules autres que Mandelbrot `z² + c` :
//! Julia, Burning Ship, Tricorn, hybrides et opcodes.
//!
//! Tout y est en exposant étendu — référence, δ, table BLA, tests de pliage.
//! Une référence f64 perd les composantes sous 1e-308 (la partie imaginaire
//! d'un Burning Ship centré près de l'axe réel, donc le côté du pli), et une
//! table BLA f64 y voit un rayon de vue nul et des coefficients infinis :
//! jusqu'à 63 % de pixels faux au-delà de 1e320, sans rien signaler.

use super::bla_dual::ALIGN_MASK;
use super::bla_dual_exp::BlaTableUnifiedExp;
use super::delta_form::DeltaStateExp;
use super::interp_batch::{phase_shape, PhaseShape};
use super::pixel_loop::PixelLoopLimits;
use super::pixel_loop_exp::{phase_is_mandelbrot, UnifiedPixelResultExp};
use super::reliability::{NoObserve, ShadowTrackerExp, StepObserverExp};
use super::{Formula, Phase};
use crate::fractal::perturbation::counter::PixelCounter;
use crate::fractal::perturbation::orbit::ReferenceOrbit;
use crate::fractal::perturbation::types::{ComplexExp, FloatExp};
use num_complex::Complex64;

/// Vue et point d'un pixel : `dc` nul pour Julia, `delta0` nul sinon.
#[derive(Clone, Copy)]
pub struct ExpPixel {
    pub c_ref: Complex64,
    pub dc: ComplexExp,
    pub delta0: ComplexExp,
}

/// Itère un pixel. `tables` : une table par phase, sinon pas directs seuls.
pub fn iterate(
    ref_orbit: &ReferenceOrbit,
    tables: &[BlaTableUnifiedExp],
    formula: &Formula,
    px: ExpPixel,
    limits: PixelLoopLimits,
) -> UnifiedPixelResultExp {
    run(ref_orbit, tables, formula, &[], px, limits, &mut NoObserve)
}

/// [`iterate`] avec le traqueur de fiabilité (même résultat au bit près).
/// `None` si une phase n'a pas de borne connue.
pub fn iterate_tracked(
    ref_orbit: &ReferenceOrbit,
    tables: &[BlaTableUnifiedExp],
    formula: &Formula,
    px: ExpPixel,
    limits: PixelLoopLimits,
    bla_epsilon: f64,
) -> Option<(UnifiedPixelResultExp, ShadowTrackerExp)> {
    // Appelé par pixel : pas d'allocation pour les formules usuelles.
    let mut few = [PhaseShape::SQUARE; 8];
    let many: Vec<_>;
    let shapes = if formula.phases.len() <= few.len() {
        for (s, p) in few.iter_mut().zip(&formula.phases) {
            *s = phase_shape(p)?;
        }
        &few[..formula.phases.len()]
    } else {
        many = formula.phases.iter().map(phase_shape).collect::<Option<Vec<_>>>()?;
        &many[..]
    };
    let mut obs = ShadowTrackerExp::new(px.dc, bla_epsilon).with_start(px.delta0);
    let r = run(ref_orbit, tables, formula, shapes, px, limits, &mut obs);
    Some((r, obs))
}

/// Pas direct d'une phase quelconque.
#[inline(always)]
fn step(phase: &Phase, z: ComplexExp, delta: ComplexExp, px: &ExpPixel) -> ComplexExp {
    let mut state = DeltaStateExp::new(z, delta);
    state.step(phase, px.c_ref, px.dc);
    state.delta
}

fn run<O: StepObserverExp>(
    ref_orbit: &ReferenceOrbit,
    tables: &[BlaTableUnifiedExp],
    formula: &Formula,
    shapes: &[PhaseShape],
    px: ExpPixel,
    limits: PixelLoopLimits,
    obs: &mut O,
) -> UnifiedPixelResultExp {
    const REDUCE_INTERVAL: u32 = 250;
    let PixelLoopLimits { iteration_max, bailout, max_perturb_iterations, max_bla_steps } = limits;
    let bailout_sqr = FloatExp::from_f64(bailout * bailout);
    let n_phases = formula.phases.len();
    // Références et phase courante : cf. `pixel_loop::multi_phase_loop`,
    // invariant `(phase + m) ≡ n (mod N)`.
    let refs = |p: usize| if p == 0 { ref_orbit } else { &ref_orbit.hybrid_phase_refs[p - 1] };
    let use_bla = tables.len() == n_phases;
    let mut out = UnifiedPixelResultExp {
        iteration: 0,
        z_final: Complex64::new(0.0, 0.0),
        rebase_count: 0,
        bla_steps: 0,
        ref_exhausted: false,
    };
    if ref_orbit.z_ref.len() < 2 {
        return out;
    }
    // Julia : la référence part du centre de la vue, `Z[0] ≠ 0`.
    let origin = ref_orbit.z_ref[0];
    let origin_norm = origin.norm_sqr_fexp();
    let origin_nonzero = origin_norm.mantissa != 0.0;
    let neg_origin = ComplexExp {
        re: FloatExp::zero() - origin.re,
        im: FloatExp::zero() - origin.im,
    };

    let mut phase = 0usize;
    let mut zr: &[ComplexExp] = &ref_orbit.z_ref;
    let mut delta = px.delta0;
    let mut c = PixelCounter::new();
    let mut iters_ptb = 0u32;
    while c.keep_iterating(iteration_max)
        && (max_perturb_iterations == 0 || iters_ptb < max_perturb_iterations)
        && (max_bla_steps == 0 || out.bla_steps < max_bla_steps)
    {
        // 1. Rebase, avant le saut BLA (F3 `hybrid.cc:296`).
        let mut z_m = zr[c.m_usize()];
        let mut z = z_m.add(delta);
        let mut z_norm = z.norm_sqr_fexp();
        let mut delta_norm = delta.norm_sqr_fexp();
        let end_of_ref = c.m_usize() + 1 >= zr.len();
        let wrapped = if end_of_ref { refs(phase).wrap_periodic(c.m()) } else { None };
        if let Some(m) = wrapped {
            c.set_ref_index(m);
            z_m = zr[c.m_usize()];
            z = z_m.add(delta);
            z_norm = z.norm_sqr_fexp();
        } else {
            // `(Z[m] − Z[0]) + δ`, jamais `(Z[m] + δ) − Z[0]` : δ s'y perd.
            let rebased = if origin_nonzero { z_m.add(neg_origin).add(delta) } else { z };
            // ⚠️ `Z[m] − Z[0]` a l'erreur ABSOLUE d'arrondi de `Z[0]` : tant que
            // δ est plus petit que l'origine, rebaser le remplacerait par ce
            // bruit (1e-16 contre 1e-290 autour d'un point périodique) — et
            // n'éviterait aucune annulation, `z` étant alors loin de 0.
            let closer = !(delta_norm < origin_norm) && rebased.norm_sqr_fexp() < delta_norm;
            if end_of_ref || closer {
                obs.rebase(z_m, z);
                delta = rebased;
                delta_norm = delta.norm_sqr_fexp();
                phase = (phase + c.m_usize()) % n_phases;
                c.rebase();
                out.rebase_count += 1;
                zr = &refs(phase).z_ref;
                z_m = zr[0];
                z = z_m.add(delta);
                z_norm = z.norm_sqr_fexp();
            }
        }

        // 2. Évasion.
        if !(z_norm < bailout_sqr) {
            break;
        }

        // 3. Saut BLA de la phase courante, refusé s'il franchit l'évasion.
        let node = if use_bla && c.m_usize() & ALIGN_MASK == 0 {
            tables[phase].lookup_fexp(c.m_usize(), delta_norm)
        } else {
            None
        };
        if let Some(node) = node {
            let next = c.after_jump(node.l);
            if next.n() <= iteration_max && next.m_usize() < zr.len() {
                let (a, b, dc) = (&node.a, &node.b, &px.dc);
                let cand = ComplexExp {
                    re: a.m00 * delta.re + a.m01 * delta.im + b.m00 * dc.re + b.m01 * dc.im,
                    im: a.m10 * delta.re + a.m11 * delta.im + b.m10 * dc.re + b.m11 * dc.im,
                };
                if zr[next.m_usize()].add(cand).norm_sqr_fexp() < bailout_sqr {
                    obs.bla(a, b, delta, px.dc, node.l);
                    delta = cand;
                    c = next;
                    out.bla_steps += 1;
                    if c.n() % REDUCE_INTERVAL == 0 {
                        delta.reduce();
                    }
                    continue;
                }
            }
        }

        // 4. Pas direct de la phase courante.
        let ph = c.n() as usize % n_phases;
        if phase_is_mandelbrot(&formula.phases[ph]) {
            let two_z_delta = delta.mul(ComplexExp { re: z_m.re * 2.0, im: z_m.im * 2.0 });
            obs.direct(z, two_z_delta, delta);
            delta = two_z_delta.add(delta.mul(delta)).add(px.dc);
        } else {
            if let Some(shape) = shapes.get(ph) {
                obs.phase(shape, z, delta);
            }
            delta = step(&formula.phases[ph], z_m, delta, &px);
        }
        c.step();
        iters_ptb += 1;
        if c.n() % REDUCE_INTERVAL == 0 {
            delta.reduce();
        }
    }
    out.iteration = c.n();
    let m = c.m_usize().min(zr.len() - 1);
    out.z_final = zr[m].add(delta).to_complex64_approx();
    out
}

#[cfg(test)]
#[path = "pixel_loop_exp_family_tests.rs"]
mod tests;
