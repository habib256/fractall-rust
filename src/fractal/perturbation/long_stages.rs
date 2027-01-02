//! Étages LONGS de la correction directe (2026-12-26) : de 476 bits à autant
//! qu'il en faut.
//!
//! L'erreur d'une orbite chaotique double en moyenne toutes les 1 à 5
//! itérations : un compte `n` exige `λ·n` bits, avec `λ` propre à la vue
//! (0,9 au bord de Buffalo, 0,35 Burning Ship, 0,2 Celtic). À 5 000 itérations
//! cela va jusqu'à 4 400 bits — aucun compte n'y est hors de portée, seulement
//! plus ou moins cher. Un échantillon mesure les besoins de la vue, puis la
//! suite de largeurs la moins chère sert tous les pixels.
//!
//! Le coût croît comme `n³` : seul un budget de TRAVAIL le borne
//! (`fractal::work`), jamais un nombre de bits ni de pixels. Il se compte dans
//! un modèle fixe, pas en secondes : l'image ne dépend pas de la machine.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use num_complex::Complex64;
use rayon::prelude::*;
use rug::{Float, Integer};

use super::{direct_point, direct_stage_fits, perf_enabled, DcGmpContext};
use crate::fractal::bytecode::direct_dd::{DirectDdResult, E_MAX};
use crate::fractal::bytecode::direct_fixed::{self as fx, Map};
use crate::fractal::bytecode::trapping::Rule;
use crate::fractal::bytecode::{Formula, Op, Phase};
use crate::gpu::fixed as gpu;
use crate::render::barnsley_jumps;
use crate::fractal::{work, FractalParams, FractalType, PlaneTransform};

/// Largeurs possibles, en chiffres de 28 bits. Les phases polynomiales ont déjà
/// eu leur étage à 9 chiffres.
const WIDTHS: [usize; 13] = [18, 22, 28, 36, 44, 54, 66, 80, 98, 119, 143, 167, fx::WIDEST];
/// Celles des cartes hors bytecode, juste après le double-double.
const MAP_WIDTHS: [usize; 13] = [9, 13, 18, 24, 36, 54, 71, 83, 95, 119, 167, 203, fx::WIDEST];
/// Bits du premier passage au-delà de la plus grande largeur.
const BIG_BITS: u32 = 10_240;
/// Pixels itérés par paquet (la descente suspend leurs chiffres).
const CHUNK: usize = 32_768;
/// Largeurs au plus dans une suite : au-delà le gain est nul, et le choix
/// (toutes les suites possibles) coûterait plus que lui.
const MAX_PASSES: u32 = 5;
/// Ce que le travail des sauts de Barnsley compte pour la carte graphique, qui les
/// mène aussi : elle devance le processeur dès ~6e9 ns·fil, mise en route comprise.
const JUMPS_PRICE: f64 = 2.0;
/// Pixels de l'échantillon.
const SAMPLE: usize = 256;
/// Au moins autant, quoi qu'il en coûte.
const MIN_SAMPLE: usize = 48;

/// Travail au-delà duquel la correction s'annonce (~15 s sur 16 fils).
pub(super) const NOTICE_WORK: f64 = 2.5e11;

/// Pixels garantis et pixels laissés.
pub(crate) type Out = (Vec<(usize, u32, Complex64)>, Vec<usize>);

/// Coût modèle d'une itération à `w` chiffres : ns·fil, tous les fils pris et
/// en régime SOUTENU (i7-10700F : passé quelques secondes, sa limite de
/// puissance divise le débit par 1,1 à 1,5).
fn step_cost(map: Map, w: f64) -> f64 {
    match map {
        Map::Phases(_) if w <= 36.0 => 6.0 * w + 0.1 * w * w,
        // Deux fils par cœur n'y tiennent plus dans le premier cache.
        Map::Phases(_) => 6.0 * w + 0.2 * w * w,
        // Trois produits complets au lieu de trois carrés.
        Map::Barnsley => 6.0 * w + 0.72 * w * w,
        // Racine par Newton : une dizaine de produits.
        Map::HalfPower(_) => 60.0 * w + 2.5 * w * w,
    }
}

/// Coût d'une orbite de `n` pas qui a besoin de `r` chiffres, tentée à `w` : la
/// précision descend avec l'erreur accumulée ; refusée, elle s'arrête quand
/// les `w` chiffres sont épuisés.
fn orbit_cost(map: Map, n: f64, r: f64, w: f64) -> f64 {
    let (n, used) = if r <= w { (n, r) } else { (n * w / r, w) };
    let mean: f64 = (0..8).map(|k| step_cost(map, (w - used * (k as f64 + 0.5) / 8.0).max(9.0))).sum();
    n * mean / 8.0
}

/// Coût d'une orbite au-delà de [`WIDTHS`] (GMP), précision doublée jusqu'au
/// besoin.
fn big_cost(n: f64, r: f64) -> f64 {
    big_pass(n, (28.0 * r).max(BIG_BITS as f64))
}

/// Coût d'un passage GMP à `bits` bits.
fn big_pass(n: f64, bits: f64) -> f64 {
    n * 3.0 * (200.0 + 0.35 * (bits / 64.0).powf(1.7))
}

/// Coût modèle (ns) d'une orbite chaotique menée au plafond, refus des
/// largeurs trop courtes compris : ~0,5 bit par itération sur les familles à
/// pliage, 0,3 pour Barnsley, 0,16 pour `z^2,5`.
pub(super) fn capped_orbit_cost(rule: Rule, params: &FractalParams) -> f64 {
    let n = params.iteration_max as f64;
    let digits = |rate: f64| 2.0 + n * rate / 28.0;
    let (map, digits) = match rule {
        Rule::Phases(phase) => (Map::Phases(phase), digits(0.5)),
        Rule::Barnsley if barnsley_jumps::enabled() => return barnsley_jumps::capped_ns(params),
        Rule::Barnsley => (Map::Barnsley, digits(0.3)),
        Rule::Power(d) => match crate::fractal::iterations::half_integer_power(d) {
            Some(k) if k >= 2 => (Map::HalfPower(k), digits(0.16)),
            // Pas de virgule fixe : GMP à précision croissante.
            _ => return 3.0 * n * crate::render::gmp_converge::step_ns(params, (n * 0.16) as u32 + 256),
        },
    };
    if digits <= map.widest() as f64 {
        return 1.7 * orbit_cost(map, n, digits, digits);
    }
    match map {
        Map::Phases(_) => big_cost(n, digits),
        // Au-delà de la dernière largeur l'orbite est abandonnée là.
        _ => 1.7 * orbit_cost(map, n, digits, map.widest() as f64),
    }
}

/// Un pixel de l'échantillon : itérations et chiffres nécessaires.
#[derive(Clone, Copy, Debug)]
struct Need {
    n: f64,
    digits: f64,
}

/// Suite de largeurs la moins chère pour ces besoins, et son coût moyen par
/// pixel, passage GMP final compris. `price` : part du coût modèle que coûte une
/// largeur (moins de 1 si la carte graphique la mène).
fn cheapest_plan(map: Map, needs: &[Need], widths: &[usize], price: &dyn Fn(usize) -> f64) -> (Vec<usize>, f64) {
    let mut best = (Vec::new(), f64::INFINITY);
    for plan in all_plans(widths) {
        let cost: f64 = needs.iter().map(|p| pixel_cost(map, p, &plan, price)).sum();
        if cost < best.1 {
            best = (plan, cost);
        }
    }
    (best.0, best.1 / needs.len().max(1) as f64)
}

fn all_plans(widths: &[usize]) -> impl Iterator<Item = Vec<usize>> + '_ {
    let masks = (0..1u32 << widths.len()).filter(|m| m.count_ones() <= MAX_PASSES);
    masks.map(|mask| (0..widths.len()).filter(|k| mask >> k & 1 == 1).map(|k| widths[k]).collect())
}

/// Quand tout ne tient pas dans `budget` (par pixel de l'échantillon, au total) :
/// la suite qui garantit le plus de pixels, la moins chère à égalité.
fn widest_reach(map: Map, needs: &[Need], widths: &[usize], budget: f64, price: &dyn Fn(usize) -> f64) -> Vec<usize> {
    let mut best = (Vec::new(), 0, f64::INFINITY);
    for mut plan in all_plans(widths) {
        let (mut spent, mut kept, mut run) = (0.0, 0, 0);
        for &w in &plan {
            let missing = needs.iter().filter(|p| run == 0 || p.digits > plan[run - 1] as f64);
            let cost: f64 = price(w) * missing.map(|p| orbit_cost(map, p.n, p.digits, w as f64)).sum::<f64>();
            if spent + cost > budget {
                break;
            }
            (spent, run) = (spent + cost, run + 1);
            kept = needs.iter().filter(|p| p.digits <= w as f64).count();
        }
        if kept > best.1 || (kept == best.1 && spent < best.2) {
            plan.truncate(run);
            best = (plan, kept, spent);
        }
    }
    best.0
}

fn pixel_cost(map: Map, p: &Need, plan: &[usize], price: &dyn Fn(usize) -> f64) -> f64 {
    let mut total = 0.0;
    for &w in plan {
        total += price(w) * orbit_cost(map, p.n, p.digits, w as f64);
        if p.digits <= w as f64 {
            return total;
        }
    }
    match map {
        Map::Phases(_) => total + big_cost(p.n, p.digits),
        // Pas d'étage GMP pour ces cartes : une suite qui laisse un pixel à leur
        // portée ne convient pas ; hors de portée, il reste à l'appelant.
        _ if p.digits <= map.widest() as f64 => 1e30,
        _ => total,
    }
}

/// Une étape de la suite : une largeur fixe, ou le GMP tracé.
fn run_width(ctx: &Job, w: usize, pixels: &[usize], cancel: &AtomicBool) -> Vec<DirectDdResult> {
    let on_gpu = gpu::worth(ctx.map, w, pixels.len(), most_work(ctx.params, ctx.map, w, pixels.len()));
    run_width_on(on_gpu, ctx, w, pixels, cancel)
}

fn run_width_on(on_gpu: bool, ctx: &Job, w: usize, pixels: &[usize], cancel: &AtomicBool) -> Vec<DirectDdResult> {
    let t = Instant::now();
    let mut out = Vec::with_capacity(pixels.len());
    for chunk in pixels.chunks(if on_gpu { gpu::slots(ctx.map, w).max(CHUNK) } else { CHUNK }) {
        out.extend(ctx.fixed(w, chunk, on_gpu, cancel));
    }
    if perf_enabled() {
        let ok = out.iter().filter(|r| r.reliable).count();
        let its: u64 = out.iter().map(|r| r.iteration as u64).sum();
        eprintln!(
            "[DIRECT-LONG] bits={} px={} kept={ok} iters={its} time={:.3}s",
            fx::frac_bits(w),
            pixels.len(),
            t.elapsed().as_secs_f64()
        );
    }
    out
}

/// Chiffres du premier étage quand la carte graphique le mène.
const FIRST_ON_GPU: usize = 9;

/// Premier étage (224 bits) sur la carte graphique, À LA PLACE des étages courts
/// du processeur (double-double et suivants) : elle y va vingt fois plus vite.
/// `None` : pas de carte, vue trop profonde, ou trop peu de travail.
/// `counts` : comptes f64 de l'image, pour estimer ce travail.
pub(crate) fn first_on_gpu(
    params: &FractalParams,
    map: Map,
    flagged: &[usize],
    counts: Option<&[u32]>,
    cancel: &AtomicBool,
) -> Option<Out> {
    let w = FIRST_ON_GPU;
    let fits = direct_stage_fits(params, fx::frac_bits(w) as f64) && map.supported(params.bailout);
    // Les comptes f64 sont faux un à un, justes en moyenne.
    let work = match counts {
        Some(n) => flagged.iter().map(|&i| n[i] as f64).sum::<f64>() * step_cost(map, w as f64),
        None => most_work(params, map, w, flagged.len()),
    };
    if !fits || !gpu::worth(map, w, flagged.len(), work) {
        return None;
    }
    let ctx = Job::new(params, map);
    // Même échantillon préalable que les étages courts : au bord le plus
    // chaotique 224 bits ne règlent presque rien.
    Some(super::sampled_stage(flagged, super::FIXED_MIN_KEPT, |px| {
        let tried = run_width_on(true, &ctx, w, &px, cancel);
        super::split_direct_results(&px, tried)
    }))
}

/// Travail (ns·fil) d'un étage au plus probable : un tiers du plafond.
fn most_work(params: &FractalParams, map: Map, w: usize, pixels: usize) -> f64 {
    pixels as f64 * params.iteration_max as f64 * 0.3 * step_cost(map, w as f64)
}

/// Garantit les pixels `flagged` à la précision que chacun exige. Rend aussi
/// ceux que le budget laisse.
pub(crate) fn long_stages(params: &FractalParams, map: Map, flagged: Vec<usize>, cancel: &AtomicBool) -> Out {
    long_stages_within(params, map, flagged, work::frame_budget(), cancel)
}

thread_local! {
    /// Tests : la suite de largeurs, même pour Barnsley.
    static BY_WIDTH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`long_stages`] sans les sauts de Barnsley, dont elle est le juge.
#[cfg(test)]
pub(crate) fn long_stages_by_width(params: &FractalParams, flagged: Vec<usize>, cancel: &AtomicBool) -> Out {
    BY_WIDTH.set(true);
    let out = long_stages(params, Map::Barnsley, flagged, cancel);
    BY_WIDTH.set(false);
    out
}

/// Coût modèle d'un pas à la plus petite de ces largeurs, pour tous ces pixels :
/// au prix de la carte graphique si elle les mènerait, après un court essai.
pub(super) fn first_width_cost(params: &FractalParams, map: Map, pixels: &[usize], cancel: &AtomicBool) -> f64 {
    /// Assez de pixels pour remplir la carte, assez de pas pour la mesurer.
    const TRIED: (usize, u32) = (4096, 40_000);
    let w = WIDTHS[0];
    let fits = direct_stage_fits(params, fx::frac_bits(w) as f64) && map.supported(params.bailout);
    let on_gpu = fits && gpu::worth(map, w, pixels.len(), most_work(params, map, w, pixels.len()));
    if on_gpu && gpu::price() == 1.0 && pixels.len() >= TRIED.0 / 2 && params.iteration_max > 4 * TRIED.1 {
        let mut short = params.clone();
        short.iteration_max = TRIED.1;
        let some: Vec<usize> = pixels.iter().copied().step_by(pixels.len().div_ceil(TRIED.0)).collect();
        Job::new(&short, map).fixed(w, &some, true, cancel);
    }
    step_cost(map, w as f64) * if on_gpu { gpu::price() } else { 1.0 }
}

/// [`long_stages`], pour ce qui reste du budget de l'image.
pub(super) fn long_stages_within(
    params: &FractalParams,
    map: Map,
    flagged: Vec<usize>,
    mut left: f64,
    cancel: &AtomicBool,
) -> Out {
    let all = if matches!(map, Map::Phases(_)) { &WIDTHS[..] } else { &MAP_WIDTHS[..] };
    let fits = |w: &usize| *w <= map.widest() && direct_stage_fits(params, fx::frac_bits(*w) as f64);
    let widths: Vec<usize> = all.iter().copied().filter(fits).collect();
    if flagged.is_empty() || widths.is_empty() {
        return (Vec::new(), flagged);
    }
    // Barnsley : sans carte graphique (ou trop peu de travail pour elle), les
    // sauts exacts remplacent toute la suite de largeurs.
    let by_jumps = |w: usize, pixels: usize| {
        matches!(map, Map::Barnsley)
            && barnsley_jumps::enabled()
            && !BY_WIDTH.get()
            && !(gpu::worth(map, w, pixels, JUMPS_PRICE * barnsley_jumps::likely_work(params, pixels)) && gpu::ready())
    };
    if by_jumps(widths[0], flagged.len()) {
        return barnsley_jumps::correct(params, flagged, 0, cancel);
    }
    let ctx = Job::new(params, map);
    let (mut fixed, mut rest) = (Vec::new(), flagged);
    // Ordre des tuiles : dépend des fils. L'échantillon, donc le plan, non.
    rest.sort_unstable();
    // Échantillon régulier, mené par toutes les largeurs.
    // Plafond de plusieurs millions : 256 pixels coûteraient déjà une image.
    let cap = params.iteration_max as f64;
    let affordable = 0.1 * left / (cap * step_cost(map, widths[0] as f64));
    let stride = (rest.len() / (affordable as usize).clamp(MIN_SAMPLE, SAMPLE)).max(1);
    let sample: Vec<usize> = rest.iter().copied().step_by(stride).collect();
    let (mut needs, mut todo) = (Vec::with_capacity(sample.len()), sample);
    let mut done = std::collections::HashSet::new();
    // Bits par itération, mesurés sur les refus (la largeur y est épuisée).
    let (mut spent_bits, mut spent_its) = (0.0, 0.0);
    // Barnsley : les sauts donnent tous ces comptes pour le prix d'une largeur, et un
    // pas y coûte `log₂|c|` bits.
    let known = (matches!(map, Map::Barnsley) && barnsley_jumps::enabled() && !BY_WIDTH.get())
        .then(|| barnsley_jumps::rate_bound(params) / 28.0);
    if known.is_some() {
        let (kept, next) = barnsley_jumps::correct(params, std::mem::take(&mut todo), 0, cancel);
        done.extend(kept.iter().map(|f| f.0));
        needs.extend(kept.iter().map(|f| (f.1 as f64, fx::WIDEST)));
        fixed.extend(kept);
        todo = next;
    }
    for &w in if known.is_some() { &[][..] } else { &widths[..] } {
        let cost = todo.len() as f64 * cap * step_cost(map, w as f64);
        if todo.is_empty() || cost > 0.3 * left || cancel.load(Ordering::Relaxed) {
            break;
        }
        let mut next = Vec::new();
        for (&idx, r) in todo.iter().zip(run_width(&ctx, w, &todo, cancel)) {
            if r.reliable {
                fixed.push((idx, r.iteration, r.z));
                done.insert(idx);
                needs.push((r.iteration as f64, w));
            } else {
                spent_bits += fx::frac_bits(w) as f64;
                spent_its += r.iteration.max(1) as f64;
                next.push(idx);
            }
        }
        todo = next;
    }
    if cancel.load(Ordering::Relaxed) {
        return (fixed, Vec::new());
    }
    let rate = known.unwrap_or(if spent_its > 0.0 { spent_bits / spent_its / 28.0 } else { 0.0 });
    // (Barnsley : au plus juste ; les rares pixels plus exigeants finissent par sauts.)
    let digits = |n: f64| if known.is_some() { 1.0 } else { 2.0 } + rate * n;
    let mut needs: Vec<Need> = needs
        .into_iter()
        .map(|(n, w)| {
            if known.is_some() {
                return Need { n, digits: digits(n) };
            }
            let floor = widths.iter().rev().find(|&&v| v < w).map_or(0.0, |&v| v as f64 + 1.0);
            Need { n, digits: digits(n).clamp(floor.min(w as f64), w as f64) }
        })
        .collect();
    needs.extend(todo.iter().map(|_| Need { n: cap, digits: digits(cap).max(fx::WIDEST as f64 + 1.0) }));
    rest.retain(|i| !done.contains(i));
    if rest.is_empty() {
        return (fixed, rest);
    }
    // Ce que la carte graphique mène bien plus vite entame d'autant moins le budget :
    // plus de pixels garantis pour la même attente.
    let price = |w: usize, pixels: usize| {
        if gpu::worth(map, w, pixels, most_work(params, map, w, pixels)) { gpu::price() } else { 1.0 }
    };
    let prices: Vec<f64> = widths.iter().map(|&w| price(w, rest.len())).collect();
    let of_width = |w: usize| widths.iter().position(|&v| v == w).map_or(1.0, |k| prices[k]);
    let (mut plan, mean) = cheapest_plan(map, &needs, &widths, &of_width);
    let total = mean * rest.len() as f64;
    // (Barnsley : compté par l'appelant, cf. `barnsley_jumps::work_of`.)
    if !matches!(map, Map::Barnsley) {
        work::report(total);
    }
    // Budget : les largeurs qui tiennent, dans l'ordre — donc les pixels les
    // moins chers d'abord.
    let scale = rest.len() as f64 / needs.len() as f64;
    if total > left {
        plan = widest_reach(map, &needs, &widths, left / scale, &of_width);
    }
    if perf_enabled() {
        eprintln!(
            "[DIRECT-LONG] px={} bits/iter={:.3} plan={plan:?} work={:.3e} budget={left:.1e}",
            rest.len(),
            rate * 28.0,
            total
        );
    }
    let ahead = total.min(left);
    if ahead > NOTICE_WORK {
        eprintln!(
            "[RELIABILITY-STD] {} chaotic pixels need up to {:.0} bits each: exact correction under way, about {:.0} s on {} threads (FRACTALL_DIRECT_WORK_BUDGET=0 skips it)",
            rest.len(),
            28.0 * needs.iter().map(|p| p.digits).fold(0.0, f64::max),
            ahead * 1e-9 / rayon::current_num_threads() as f64,
            rayon::current_num_threads()
        );
    }
    let mut pending: Vec<Need> = needs;
    let on_gpu = |&w: &usize| {
        let there = pending.iter().filter(|p| plan.iter().all(|&v| v >= w || p.digits > v as f64)).count();
        let there = (there as f64 * scale) as usize;
        gpu::worth(map, w, there, most_work(params, map, w, there))
    };
    let ahead = || -> Vec<usize> { plan.iter().copied().filter(on_gpu).collect() };
    // Dès qu'une largeur la vaut, la carte démarre : d'autres la valent alors aussi.
    if ahead().first().is_some_and(|&w| !by_jumps(w, rest.len())) && gpu::ready() {
        gpu::prepare(map, &ahead());
    }
    // Après la suite prévue, les largeurs au-dessus : l'échantillon ne voit pas
    // les rares pixels plus exigeants, qui seraient laissés (Barnsley) ou faits en
    // GMP au prix fort.
    let mut last = plan.last().copied().unwrap_or(usize::MAX);
    let with_spare = |plan: Vec<usize>, last: usize| -> std::collections::VecDeque<usize> {
        plan.into_iter().chain(widths.iter().copied().filter(|&w| w > last)).collect()
    };
    let mut queue = with_spare(plan, last);
    let mut tried = 0;
    while let Some(w) = queue.pop_front() {
        if !rest.is_empty() && by_jumps(w, rest.len()) {
            let (more, left) = barnsley_jumps::correct(params, rest, tried, cancel);
            fixed.extend(more);
            return (fixed, left);
        }
        let mut cost: f64 = scale * pending.iter().map(|p| orbit_cost(map, p.n, p.digits, w as f64)).sum::<f64>();
        if w > last {
            // Pixels que l'échantillon n'a pas vus : comptés au pire.
            cost = cost.max(rest.len() as f64 * orbit_cost(map, cap, w as f64, w as f64));
        }
        cost *= price(w, rest.len());
        if cost > left && known.is_some() {
            break;
        }
        if rest.is_empty() || cost > left || cancel.load(Ordering::Relaxed) {
            return (fixed, rest);
        }
        left -= cost;
        let paid = gpu::price();
        tried = fx::frac_bits(w);
        pending.retain(|p| p.digits > w as f64);
        let mut next = Vec::new();
        for (&idx, r) in rest.iter().zip(run_width(&ctx, w, &rest, cancel)) {
            if r.reliable {
                fixed.push((idx, r.iteration, r.z));
            } else {
                next.push(idx);
            }
        }
        rest = next;
        // La carte vient de montrer sa vitesse : la suite du plan se refait à son prix.
        if gpu::price() != paid && !pending.is_empty() && !rest.is_empty() {
            let wider: Vec<usize> = widths.iter().copied().filter(|&v| v > w).collect();
            let prices: Vec<f64> = wider.iter().map(|&v| price(v, rest.len())).collect();
            let of_width = |w: usize| wider.iter().position(|&v| v == w).map_or(1.0, |k| prices[k]);
            let (mut plan, mean) = cheapest_plan(map, &pending, &wider, &of_width);
            if mean * pending.len() as f64 * scale > left {
                plan = widest_reach(map, &pending, &wider, left / scale, &of_width);
            }
            if perf_enabled() {
                eprintln!("[DIRECT-LONG] px={} replanned={plan:?} budget={left:.1e}", rest.len());
            }
            if !plan.is_empty() {
                last = plan[plan.len() - 1];
                queue = with_spare(plan, last);
            }
        }
    }
    // Au-delà des largeurs ou du budget, Barnsley a encore ses sauts.
    if known.is_some() && !rest.is_empty() && !cancel.load(Ordering::Relaxed) {
        let (more, left) = barnsley_jumps::correct(params, rest, tried, cancel);
        fixed.extend(more);
        return (fixed, left);
    }
    let cost: f64 = rest.len() as f64 * big_cost(cap, digits(cap));
    // Part de chacun dans le budget restant : elle borne le doublement.
    let share = (left / rest.len().max(1) as f64).min(work::pixel_budget());
    if !matches!(map, Map::Phases(_)) || rest.is_empty() || cost > left || cancel.load(Ordering::Relaxed) {
        return (fixed, rest);
    }
    let tried: Vec<_> = rest.par_iter().with_max_len(1).map(|&idx| (idx, ctx.big(idx, BIG_BITS, share, cancel))).collect();
    rest.clear();
    for (idx, r) in tried {
        match r {
            Some(r) => fixed.push((idx, r.iteration, r.z)),
            None => rest.push(idx),
        }
    }
    (fixed, rest)
}

struct Job<'a> {
    params: &'a FractalParams,
    map: Map<'a>,
    julia: bool,
}

impl<'a> Job<'a> {
    fn new(params: &'a FractalParams, map: Map<'a>) -> Self {
        let julia = match map {
            Map::Phases(_) => Formula::is_julia_for(params.fractal_type),
            Map::Barnsley => params.fractal_type == FractalType::BarnsleyJulia,
            Map::HalfPower(_) => params.fractal_type == FractalType::MultibrotJulia,
        };
        Job { params, map, julia }
    }

    /// Centre et décalages exacts à `prec` bits.
    fn frame(&self, prec: u32) -> (Float, Float, DcGmpContext) {
        let p = self.params;
        let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
            Some(Ok(v)) => Float::with_val(prec, v),
            _ => Float::with_val(prec, f),
        };
        (parse(&p.center_x_hp, p.center_x), parse(&p.center_y_hp, p.center_y), DcGmpContext::new(p, prec))
    }

    /// `pixels` à `w` chiffres ; un point hors du domaine est refusé.
    fn fixed(&self, w: usize, pixels: &[usize], on_gpu: bool, cancel: &AtomicBool) -> Vec<DirectDdResult> {
        let p = self.params;
        let (cx, cy, dc) = self.frame(fx::frac_bits(w) + 64);
        let (width, height) = (p.width.max(1) as usize, p.height.max(1) as usize);
        let point = |idx: usize| direct_point(p, &cx, &cy, &dc, idx, width);
        let digits = |v: &Float| fx::digits_of(v, w);
        // Barnsley choisit sa branche au signe de `Re z`, `√z` au signe de `Im z` :
        // une coordonnée nulle une fois arrondie doit l'être vraiment (deux
        // précisions), sinon refus.
        let exact = self.frame(2 * (fx::frac_bits(w) + 64));
        let phases = matches!(self.map, Map::Phases(_));
        let true_zero = |i: usize, d: &[i64], ordinate: bool| {
            let point = || direct_point(p, &exact.0, &exact.1, &exact.2, i, width);
            d.iter().any(|&d| d != 0) || if ordinate { point().1 } else { point().0 }.is_zero()
        };
        let abscissa = |i: usize, x: &Float| {
            digits(x).filter(|d| phases || true_zero(i, d, false))
        };
        let ordinate = |i: usize, y: &Float| {
            digits(y).filter(|d| phases || true_zero(i, d, true))
        };
        let separable = p.plane_transform == PlaneTransform::Mu && dc.rot.is_none() && dc.aa_jitter.is_none();
        // Une abscisse par colonne et une ordonnée par ligne, sinon un point
        // par pixel : `at(k)` donne leurs indices.
        let (xs, ys): (Vec<_>, Vec<_>) = if separable && pixels.len() > width + height {
            (
                (0..width).into_par_iter().map(|i| abscissa(i, &point(i).0)).collect(),
                (0..height).into_par_iter().map(|j| ordinate(j * width, &point(j * width).1)).collect(),
            )
        } else {
            pixels.par_iter().map(|&i| (i, point(i))).map(|(i, (x, y))| (abscissa(i, &x), ordinate(i, &y))).unzip()
        };
        let by_line = separable && pixels.len() > width + height;
        let at = |k: usize| if by_line { (pixels[k] % width, pixels[k] / width) } else { (k, k) };
        let inside: Vec<usize> =
            (0..pixels.len()).filter(|&k| xs[at(k).0].is_some() && ys[at(k).1].is_some()).collect();
        let none = DirectDdResult { iteration: 0, z: Complex64::new(0.0, 0.0), reliable: false };
        let mut out = vec![none; pixels.len()];
        let seed = [p.seed.re, p.seed.im].map(|v| digits(&Float::with_val(64, v)));
        let [Some(sx), Some(sy)] = seed else { return out };
        let point = |m: usize| {
            let (i, j) = at(inside[m]);
            (xs[i].as_deref().unwrap_or(&sx), ys[j].as_deref().unwrap_or(&sy))
        };
        let (n, seed, cap) = (inside.len(), (&sx[..], &sy[..]), p.iteration_max);
        let on_gpu = if on_gpu {
            let at: Vec<_> = inside.iter().map(|&k| at(k)).map(|(i, j)| (i as u32, j as u32)).collect();
            let points = gpu::Points { xs: &xs, ys: &ys, at: &at };
            // La descente rend une orbite moitié moins chère que ses pas à pleine largeur.
            let cpu_ns = 0.5 * step_cost(self.map, w as f64) / rayon::current_num_threads() as f64;
            gpu::iterate_wide(self.map, w, points, seed, self.julia, cap, p.bailout, cpu_ns, cancel)
        } else {
            None
        };
        let tried = on_gpu.unwrap_or_else(|| {
            fx::iterate_wide(self.map, w, n, &point, seed, self.julia, cap, p.bailout, cancel)
        });
        for (k, r) in inside.into_iter().zip(tried) {
            out[k] = r;
        }
        out
    }

    /// Un pixel en entiers GMP tracés, précision doublée jusqu'à la garantie.
    /// (Phases polynomiales seulement.) `None` : `budget` épuisé, ou annulé. Sans
    /// ce budget un pixel indécidable doublait ses nombres jusqu'à remplir la
    /// mémoire de la machine.
    fn big(&self, idx: usize, mut bits: u32, mut budget: f64, cancel: &AtomicBool) -> Option<DirectDdResult> {
        let Map::Phases(phase) = self.map else { return None };
        loop {
            budget -= big_pass(self.params.iteration_max as f64, bits as f64);
            if budget < 0.0 {
                return None;
            }
            let (cx, cy, dc) = self.frame(bits + 64);
            let point = direct_point(self.params, &cx, &cy, &dc, idx, self.params.width.max(1) as usize);
            let r = iterate_big(phase, &point, self.params, self.julia, bits, cancel)?;
            if r.reliable {
                return Some(r);
            }
            bits = bits.checked_mul(2)?;
        }
    }
}

/// Orbite tracée en virgule fixe GMP, `bits` bits de fraction au départ, puis
/// de moins en moins à mesure que l'erreur grandit. Même garantie que
/// `direct_fixed`. `None` : annulé, ou point hors du domaine.
fn iterate_big(
    phase: &[Phase],
    point: &(Float, Float),
    params: &FractalParams,
    julia: bool,
    bits: u32,
    cancel: &AtomicBool,
) -> Option<DirectDdResult> {
    let fixed = |v: &Float| {
        let prec = v.prec().max(64);
        Float::with_val(prec, v << bits).to_integer_round(rug::float::Round::Zero).map(|r| r.0)
    };
    let p = [fixed(&point.0)?, fixed(&point.1)?];
    let s = [params.seed.re, params.seed.im].map(|v| fixed(&Float::with_val(64, v)));
    let [Some(sx), Some(sy)] = s else { return None };
    let (mut z, mut c) = if julia { (p, [sx, sy]) } else { ([sx, sy], p) };
    let mut f = bits;
    // log₂ de l'erreur en unités 2^−f ; chaque pas la majore de 1e-9.
    let mut e = 1.0f64;
    let grow = |a: f64, b: f64| a.max(b) + (1.0 + (-(a - b).abs()).exp2()).log2() + 1e-9;
    let real = |v: &Integer, f: u32| {
        let (m, x) = v.to_f64_exp();
        m * 2f64.powi((x as i64 - f as i64).clamp(-1070, 1000) as i32)
    };
    let norm = |z: &[Integer; 2], f: u32| real(&z[0], f).hypot(real(&z[1], f));
    let mul = |a: &[Integer; 2], b: &[Integer; 2], f: u32| {
        let re = Integer::from(&a[0] * &b[0]) - Integer::from(&a[1] * &b[1]);
        let im = Integer::from(&a[0] * &b[1]) + Integer::from(&a[1] * &b[0]);
        [re >> f, im >> f]
    };
    // Hors du cercle d'évasion ? `None` : l'erreur ne permet pas de le dire. La
    // norme f64 tranche presque toujours ; sinon `|z|² − R²` exact (le cercle
    // peut traverser une vue profonde entière). Une égalité qui survit à des
    // milliers de bits est une égalité : évadé, comme `|z|² < R²` est faux.
    let r2 = Float::with_val(128, params.bailout).square();
    let outside = |z: &[Integer; 2], e: f64, f: u32| -> Option<bool> {
        let (n, err) = (norm(z, f), (e - f as f64).exp2());
        let slack = err + 1e-12 * params.bailout;
        if (n - params.bailout).abs() > slack {
            return Some(n > params.bailout);
        }
        let square = Integer::from(z[0].square_ref()) + Integer::from(z[1].square_ref());
        let limit = Float::with_val(2 * f + 128, &r2 << (2 * f)).to_integer().unwrap_or_default();
        let gap = square - limit;
        let (m, x) = gap.to_f64_exp();
        let size = if gap == 0 { f64::NEG_INFINITY } else { m.abs().log2() + x as f64 };
        if size > (2.0 * params.bailout + 1.0).log2() + 1.0 + e + f as f64 {
            return Some(gap > 0);
        }
        (e < 0.5 * f as f64).then_some(true)
    };
    let mut store: ([Integer; 2], f64, f64) = (z.clone(), 0.0, e);
    let mut it = 0u32;
    loop {
        let n = norm(&z, f);
        let err = (e - f as f64).exp2();
        let done = |ok| Some(DirectDdResult { iteration: it, z: Complex64::new(real(&z[0], f), real(&z[1], f)), reliable: ok });
        if it >= params.iteration_max {
            return done(true);
        }
        match outside(&z, e, f) {
            Some(true) => return done(err < E_MAX.max(0.01 * n)),
            Some(false) if err < E_MAX => {}
            _ => return done(false),
        }
        if it % 64 == 0 {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            // Mots entiers sous le bruit (24 bits de garde) : retirés.
            let drop = ((e - 24.0) / 64.0).floor().max(0.0) as u32 * 64;
            if drop >= (f / 16).max(64) && f - drop >= 128 {
                for v in z.iter_mut().chain(c.iter_mut()) {
                    *v >>= drop;
                }
                f -= drop;
                e = grow(e - drop as f64, 1.0);
            }
        }
        for ph in phase {
            for op in &ph.ops {
                match op {
                    Op::Sqr => {
                        let n = norm(&z, f) * (1.0 + 1e-15) + 1e-300;
                        e = grow(grow(e + (2.0 * n).log2(), 2.0 * e - f as f64), 2.0);
                        let s = Integer::from(&z[0] + &z[1]).square();
                        let (a, b) = (Integer::from(z[0].square_ref()), Integer::from(z[1].square_ref()));
                        let im = s - &a - &b;
                        z = [(a - b) >> f, im >> f];
                    }
                    Op::Store => store = (z.clone(), norm(&z, f) * (1.0 + 1e-15) + 1e-300, e),
                    Op::Mul => {
                        let n = norm(&z, f) * (1.0 + 1e-15) + 1e-300;
                        let cross = grow(e + store.1.log2(), store.2 + n.log2());
                        e = grow(grow(cross, e + store.2 - f as f64), 2.0);
                        z = mul(&z, &store.0, f);
                    }
                    Op::Rot { cos_theta, sin_theta } => {
                        let at = |v: f64| {
                            Float::with_val(f + 64, Float::with_val(64, v) << f)
                                .to_integer_round(rug::float::Round::Zero)
                                .map_or_else(Integer::new, |r| r.0)
                        };
                        let n = norm(&z, f) + 1.0;
                        e = grow(grow(e + (cos_theta.hypot(*sin_theta) * (1.0 + 1e-15)).log2(), 1.0 + n.log2()), 2.0);
                        z = mul(&z, &[at(*cos_theta), at(*sin_theta)], f);
                    }
                    Op::AbsX => z[0].abs_mut(),
                    Op::AbsY => z[1].abs_mut(),
                    Op::NegX => z[0] = -std::mem::take(&mut z[0]),
                    Op::NegY => z[1] = -std::mem::take(&mut z[1]),
                    Op::Add => {
                        z[0] += &c[0];
                        z[1] += &c[1];
                        e = grow(e, 1.0);
                    }
                }
            }
            it += 1;
            // L'évasion se juge à chaque phase, comme dans les autres étages.
            if phase.len() > 1 && it < params.iteration_max && norm(&z, f) >= params.bailout * 0.5 {
                let (n, err) = (norm(&z, f), (e - f as f64).exp2());
                let side = outside(&z, e, f);
                if side != Some(false) {
                    let ok = side == Some(true) && err < E_MAX.max(0.01 * n);
                    let z = Complex64::new(real(&z[0], f), real(&z[1], f));
                    return Some(DirectDdResult { iteration: it, z, reliable: ok });
                }
            }
            if it >= params.iteration_max {
                break;
            }
        }
    }
}

#[cfg(test)]
#[path = "long_stages_tests.rs"]
mod tests;
