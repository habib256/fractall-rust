//! Correction **quad-double** des pixels au-delà du double-double (TODO
//! G14.1 h) : maillon entre le dd sans BLA et le GMP par pixel.
//!
//! dc calculé EXACTEMENT en GMP (`DcGmpContext::compute_dc_ref`, le même que
//! les corrections GMP : rotation/K, jitter AA, `centre_vue − cref` compris),
//! mis à l'échelle 2^s par décalage exact, puis arrondi en qd. Orbite qd
//! rejouée depuis les points de contrôle GMP (`orbit_qd`).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::Instant;

use num_complex::Complex64;
use rayon::prelude::*;

use super::orbit::ReferenceOrbitCache;
use super::orbit_qd::build_qd_orbit;
use super::qd::ComplexQd;
use super::perf_enabled;
use super::sampling::DcGmpContext;
use crate::fractal::bytecode::pixel_loop::PixelLoopLimits;
use crate::fractal::bytecode::pixel_loop_qd::{deep, iterate_pixel_qd_mandelbrot, lanes, qd_scale_for};
use crate::fractal::{work, FractalParams};

/// Résultat qd d'un pixel : `(index, itérations, z_final, fiable)`. Un pixel
/// non fiable (borne qd emballée, ou hors domaine d'échelle du qd) n'a pas de
/// valeur exploitable : l'appelant le passe au GMP (sous plafond).
pub(super) type QdFix = (usize, u32, Complex64, bool);

/// Pixels essayés d'abord : ils disent ce que l'étage coûterait à tous.
const SAMPLE: usize = 256;

/// Corrige `indices` en td puis qd. Un étage dont le travail, mesuré sur
/// [`SAMPLE`] pixels, passe `budget` n'est pas mené : ses pixels restent non
/// fiables. `None` si annulé, si l'orbite qd n'a pu être bâtie, ou si le budget est
/// borné et que les voies ne savent pas lire l'orbite. `direct_ns` : coût par
/// itération de l'étage qui suit ; un étage qui coûte plus qu'il ne lui épargne
/// (sauts trop courts, trop de refus) lui laisse la place.
pub(super) fn correct_pixels_qd(
    params: &FractalParams,
    cache: &ReferenceOrbitCache,
    cancel: &AtomicBool,
    indices: &[usize],
    budget: &mut f64,
    direct_ns: f64,
) -> Option<Vec<QdFix>> {
    let t0 = Instant::now();
    // L'ordre reçu dépend des fils ; l'échantillon, non.
    let mut indices = indices.to_vec();
    indices.sort_unstable();
    let orbit = &cache.orbit;
    let n = if !orbit.z_ref.is_empty() {
        orbit.z_ref.len()
    } else {
        orbit.z_ref_dd.len()
    };
    let zq = build_qd_orbit(orbit, n)?;
    let t_orbit = t0.elapsed();
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    let t1 = Instant::now();
    let prec = super::compute_perturbation_precision_bits(params);
    let dc_ctx = DcGmpContext::with_reference(params, prec, cache);
    let limits = PixelLoopLimits::from(params);
    let runaway = crate::fractal::bytecode::reliability::reliability_runaway() as f32;
    let width = params.width.max(1) as usize;
    // Même critère d'évasion relatif que le dd.
    let judge = |(it, z, bound): (u32, Complex64, f32)| {
        let bound = if it < limits.iteration_max {
            crate::fractal::bytecode::pixel_loop_dd::dd_escape_bound(bound, z)
        } else {
            bound
        };
        (it, z, bound < runaway)
    };
    // dc·2^s exact, puis arrondi en qd ; `None` hors du domaine d'échelle.
    let scaled: Vec<Option<(ComplexQd, i32)>> = indices
        .par_iter()
        .map(|&idx| {
            let mut dc = dc_ctx.compute_dc_ref(idx % width, idx / width);
            let e = [dc.real(), dc.imag()].iter().filter_map(|f| f.get_exp()).max()?;
            let s = qd_scale_for(e as i64)?;
            dc <<= s as u32;
            let mut scratch = rug::Float::new(prec.max(64));
            Some((ComplexQd::from_complex(&dc, &mut scratch), s))
        })
        .collect();
    let mut res: Vec<QdFix> = indices.iter().map(|&i| (i, 0, Complex64::new(0.0, 0.0), false)).collect();
    let mut td_kept = 0;
    let by_lanes = lanes::supported(orbit, &zq.z);
    if !by_lanes && budget.is_finite() {
        return None;
    }
    if by_lanes {
        // Triple-double d'abord : la plupart des refus du dd n'ont besoin que
        // de quelques dizaines de bits de plus.
        for (k, stage) in [lanes::td_stage, lanes::qd_stage].into_iter().enumerate() {
            let todo: Vec<usize> = (0..res.len()).filter(|&i| !res[i].3 && scaled[i].is_some()).collect();
            if todo.is_empty() || cancel.load(Ordering::Relaxed) {
                break;
            }
            let points: Vec<_> = todo.iter().filter_map(|&i| scaled[i]).collect();
            let size = |(c, s): &(ComplexQd, i32)| c.hi().norm() * 2f64.powi(-s);
            let c_max = points.iter().map(size).fold(0.0, f64::max);
            let epsilon = [lanes::TD_EPSILON, lanes::QD_EPSILON][k];
            let jumps = super::delta::quad_enabled().then(|| lanes::jumps(&zq.z, c_max * 1.0001, epsilon)).flatten();
            // Renvoie (pixels garantis, travail, itérations).
            let mut run = |picked: &[usize]| {
                let points: Vec<_> = picked.iter().map(|&p| points[p]).collect();
                let steps = AtomicU64::new(0);
                let got = stage(&lanes::Stage {
                    z: &zq.z,
                    points: &points,
                    ref_prec: zq.prec,
                    iteration_max: limits.iteration_max,
                    bailout: limits.bailout,
                    cancel,
                    jumps: jumps.as_ref(),
                    steps: &steps,
                });
                let (mut kept, mut done) = (0, 0.0);
                for (&p, r) in picked.iter().zip(got) {
                    let (i, (it, z, ok)) = (todo[p], judge(r));
                    res[i] = (indices[i], it, z, ok);
                    kept += ok as usize;
                    done += it as f64;
                }
                td_kept += if k == 0 { kept } else { 0 };
                (kept, steps.into_inner() as f64 * lanes::STEP_NS[k], done)
            };
            let stride = todo.len().div_ceil(SAMPLE);
            let (sample, rest): (Vec<_>, Vec<_>) = (0..todo.len()).partition(|p| p % stride == 0);
            let (kept, spent, done) = run(&sample);
            // Ce que l'étage suivant dépenserait pour les pixels garantis ici.
            let saved = if kept == 0 { 0.0 } else { direct_ns * done * kept as f64 / sample.len() as f64 };
            if (kept == 0 && sample.len() >= SAMPLE / 4) || spent > saved {
                work::report(spent);
                *budget -= spent;
                continue;
            }
            let ahead = spent * rest.len() as f64 / sample.len() as f64;
            work::report(spent + ahead);
            *budget -= spent + ahead;
            if perf_enabled() {
                eprintln!("[RELIABILITY-QD] stage={k} px={} work={:.2e} left={budget:.2e}", todo.len(), spent + ahead);
            }
            if ahead.min(*budget) > super::long_stages::NOTICE_WORK {
                eprintln!(
                    "[RELIABILITY-QD] {} pixels beyond the dd tier's precision: exact correction under way, about {:.0} s on {} threads (FRACTALL_DIRECT_WORK_BUDGET=0 skips it)",
                    rest.len(),
                    ahead * 1e-9 / rayon::current_num_threads() as f64,
                    rayon::current_num_threads()
                );
            }
            if *budget < 0.0 {
                break;
            }
            run(&rest);
        }
        // Hors du domaine des voies (|dc| < 2⁻⁸⁴⁰) : un pixel à la fois.
        let todo: Vec<usize> = (0..res.len()).filter(|&i| scaled[i].is_none()).collect();
        if !todo.is_empty() && !cancel.load(Ordering::Relaxed) {
            let dcs: Vec<deep::CxQd> = todo
                .par_iter()
                .map(|&i| {
                    let dc = dc_ctx.compute_dc_ref(indices[i] % width, indices[i] / width);
                    deep::CxQd::from_complex(&dc, &mut rug::Float::new(prec.max(64)))
                })
                .collect();
            let deep_orbit = || deep::DeepOrbit { z: &zq.z, tiny: &zq.tiny, prec: zq.prec };
            let c_max = super::delta::bla_c_norm_fexp(params);
            let table = super::delta::quad_enabled().then(|| deep_orbit().table(c_max));
            let frame = deep::Frame {
                orbit: deep_orbit(),
                table: table.as_ref(),
                iteration_max: limits.iteration_max,
                bailout: limits.bailout,
                cancel,
            };
            let mut run = |picked: &[usize]| {
                let got: Vec<_> = picked.par_iter().with_max_len(1).map(|&p| deep::iterate(&frame, dcs[p])).collect();
                let (mut kept, mut work, mut done) = (0, 0.0, 0.0);
                for (&p, (r, steps)) in picked.iter().zip(got) {
                    let (it, z, ok) = judge(r);
                    res[todo[p]] = (indices[todo[p]], it, z, ok);
                    kept += ok as usize;
                    work += steps as f64 * deep::STEP_NS;
                    done += it as f64;
                }
                (kept, work, done)
            };
            let stride = todo.len().div_ceil(SAMPLE);
            let (sample, rest): (Vec<_>, Vec<_>) = (0..todo.len()).partition(|p| p % stride == 0);
            let (kept, spent, done) = run(&sample);
            let ahead = spent * rest.len() as f64 / sample.len() as f64;
            let saved = direct_ns * done * kept as f64 / sample.len() as f64;
            work::report(spent);
            *budget -= spent;
            if perf_enabled() {
                eprintln!("[RELIABILITY-QD] stage=deep px={} kept={kept}/{} work={:.2e} left={budget:.2e}", todo.len(), sample.len(), spent + ahead);
            }
            if !rest.is_empty() && kept > 0 && spent <= saved && ahead <= *budget {
                work::report(ahead);
                *budget -= ahead;
                run(&rest);
            }
        }
    } else {
        res.par_iter_mut().zip(&scaled).for_each(|(out, point)| {
            let (Some((dc, s)), false) = (*point, cancel.load(Ordering::Relaxed)) else {
                return;
            };
            let (r, bound) = iterate_pixel_qd_mandelbrot(orbit, &zq.z, dc, s, zq.prec, limits, true);
            let (it, z, ok) = judge((r.iteration, r.z_final, bound));
            *out = (out.0, it, z, ok);
        });
    }
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    if perf_enabled() {
        eprintln!(
            "[RELIABILITY-QD] px={} td_kept={td_kept} qd_runaway={} orbit_prec={} orbit={:.3}s pixels={:.3}s",
            indices.len(),
            res.iter().filter(|r| !r.3).count(),
            zq.prec,
            t_orbit.as_secs_f64(),
            t1.elapsed().as_secs_f64()
        );
    }
    Some(res)
}

/// Étape qd de l'escalade : `unreliable` = pixels dont la borne dd s'emballe
/// (second essai sans BLA compris). Si le tier qd est actif (`FRACTALL_QD`), les
/// pixels qu'il rend fiables dans le budget de travail (sans budget sous le
/// plafond qd en pixels) reçoivent leur valeur ; renvoie les pixels RESTANTS (pour
/// la politique GMP). `None` = annulation. `beyond_reference` : pixel que cet étage
/// ne peut garantir, mené tout droit aux suivants.
pub(super) fn qd_stage(
    params: &FractalParams,
    cache: &ReferenceOrbitCache,
    cancel: &AtomicBool,
    mut unreliable: Vec<usize>,
    beyond_reference: Option<usize>,
    ahead: Option<super::lone_pixel::Ahead>,
    frame_pixels: usize,
    iterations: &mut [u32],
    zs: &mut [Complex64],
) -> Option<Vec<usize>> {
    use crate::fractal::bytecode::pixel_loop_qd as q;
    // Graine Mandelbrot non nulle (z₀ ≠ 0, métadonnées éditées à la main) :
    // l'orbite qd de repli et le rebase de la boucle supposent Z[0] = 0.
    if params.seed.re != 0.0
        || params.seed.im != 0.0
        || !q::qd_enabled()
    {
        unreliable.extend(beyond_reference);
        return Some(unreliable);
    }
    let free = q::qd_escalation_allowed(unreliable.len(), frame_pixels, q::qd_max_fraction())
        || crate::render::gmp_converge::affordable(params, &unreliable, iterations);
    let mut budget = if free { f64::INFINITY } else { work::frame_budget() };
    let phases = super::direct_dd_phases(params, true).filter(|p| super::direct_fixed_applies(params, p));
    let map = phases.as_deref().map(crate::fractal::bytecode::direct_fixed::Map::Phases);
    let direct_ns =
        map.map_or(f64::INFINITY, |map| super::long_stages::first_width_cost(params, map, &unreliable, cancel));
    let mut rest = Vec::new();
    let fixed = if unreliable.is_empty() {
        Some(Vec::new())
    } else {
        correct_pixels_qd(params, cache, cancel, &unreliable, &mut budget, direct_ns)
    };
    match fixed {
        Some(fixed) => {
            for (idx, it, z, ok) in fixed {
                if ok {
                    iterations[idx] = it;
                    zs[idx] = z;
                } else {
                    rest.push(idx);
                }
            }
        }
        None => rest = unreliable,
    }
    if cancel.load(Ordering::Relaxed) {
        return None;
    }
    rest.extend(beyond_reference);
    let plain = params.fractal_type == crate::fractal::FractalType::Mandelbrot && !params.is_hybrid_formula();
    // Le pixel central a pu être mené pendant l'orbite de référence.
    let mut central = None;
    if let Some(ahead) = ahead.filter(|a| a.iteration_max == params.iteration_max && rest.contains(&a.idx)) {
        let (idx, t) = (ahead.idx, Instant::now());
        let found = ahead.join(cancel).ok()?;
        if perf_enabled() {
            eprintln!("[RELIABILITY-LONE] ahead: done={} waited={:.3}s", found.is_some(), t.elapsed().as_secs_f64());
        }
        if let Some((it, z)) = found {
            (iterations[idx], zs[idx]) = (it, z);
            rest.retain(|&i| i != idx);
        }
        central = Some(idx);
    }
    // Un pixel ou trois : une orbite chacun, sur plusieurs cœurs.
    if plain && !rest.is_empty() && rest.len() <= super::lone_pixel::MAX_PIXELS {
        let t = Instant::now();
        let mut over = 0;
        let length = AtomicU32::new(cache.orbit.z_ref_f64.len().max(1) as u32);
        for &idx in &rest {
            if central == Some(idx) {
                over += 1;
                continue;
            }
            match super::lone_pixel::exact(params, idx, &length, cancel) {
                Ok(Some((it, z))) => (iterations[idx], zs[idx]) = (it, z),
                Ok(None) => over += 1,
                Err(()) => return None,
            }
        }
        if perf_enabled() {
            eprintln!("[RELIABILITY-LONE] px={} over={over} time={:.3}s", rest.len(), t.elapsed().as_secs_f64());
        }
        if over > 0 {
            eprintln!("[RELIABILITY] {over} pixel(s) not guaranteed: a single orbit would take too long (FRACTALL_DIRECT_WORK_BUDGET=inf runs it anyway)");
        }
        return Some(Vec::new());
    }
    // Au-delà du qd : itération directe en virgule fixe, bien moins chère que le
    // GMP.
    if let Some(map) = map.filter(|_| !rest.is_empty()) {
        let left = budget.clamp(0.0, work::frame_budget());
        let (fixed, left) = super::long_stages::long_stages_within(params, map, rest, left, cancel);
        for (idx, it, z) in fixed {
            iterations[idx] = it;
            zs[idx] = z;
        }
        rest = left;
    }
    (!cancel.load(Ordering::Relaxed)).then_some(rest)
}
