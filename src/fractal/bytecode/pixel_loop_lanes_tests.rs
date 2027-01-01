use super::*;
use crate::fractal::bytecode::pixel_loop::iterate_pixel_unified_mandelbrot_tracked;
use crate::fractal::bytecode::{build_bla_table_for_formula, compile_formula};
use crate::fractal::perturbation::orbit::compute_reference_orbit;
use crate::fractal::{default_params_for_type, AlgorithmMode, FractalType};

/// Même compte, même z, même borne que la boucle mono-pixel, au bit près :
/// référence longue, évadée, tronquée ; sauts nombreux ou aucun.
#[test]
fn lanes_match_single_pixel_loop_bit_for_bit() {
    let spiral = ("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139");
    let views = [
        (spiral, 1e10, 4000),
        (spiral, 1e11, 4000),
        (spiral, 1e14, 5000),
        (spiral, 1e20, 6000),
        (("0.2925755", "-0.0149977"), 1e7, 3000),
        (("-0.75", "0.01"), 1e5, 2000),
        (("-1.7499", "0.0"), 1e4, 1500),
    ];
    let (w, h) = (41u32, 25u32);
    let mut seen = [0u32; 4];
    for ((x, y), zoom, max) in views {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        (p.center_x, p.center_y) = (x.parse().unwrap(), y.parse().unwrap());
        (p.center_x_hp, p.center_y_hp) = (Some(x.into()), Some(y.into()));
        (p.span_x, p.span_y) = (4.0 / zoom, 4.0 / zoom * h as f64 / w as f64);
        p.iteration_max = max;
        p.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (mut orbit, _, _) = compute_reference_orbit(&p, None, true).unwrap();
        if zoom == 1e10 {
            // Référence coupée court : elle s'épuise avant les pixels.
            orbit.z_ref_f64.truncate(900);
        }
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        for eps in [6e-8, 1.0 / (1u64 << 53) as f64] {
            let tables =
                build_bla_table_for_formula(&formula, &orbit.z_ref_f64, 0.5 * p.span_x.hypot(p.span_y), eps).unwrap();
            let at = |k: u32, n: u32, span: f64| ((k as f64 + 0.5) / n as f64 - 0.5) * span;
            let dcs: Vec<_> = (0..w * h)
                .map(|k| Complex64::new(at(k % w, w, p.span_x), at(k / w, h, p.span_y)))
                .collect();
            let limits = PixelLoopLimits::uncapped(max, 25.0);
            let r = LaneReference::new(&orbit, Jumps::Linear(&tables[0])).expect("référence");
            let got = iterate(&r, Jumps::Linear(&tables[0]), &dcs, limits, eps, &[], &AtomicBool::new(false)).unwrap();
            let c = Ctx { r: &r, bla: Jumps::Linear(&tables[0]), max, bailout_sqr: 625.0, epsilon: eps };
            let portable = run::<Portable, Px>(&c, &dcs, &[], &AtomicBool::new(false)).unwrap();
            let bits = |p: &LanePixel| (p.iteration, p.z.re.to_bits(), p.z.im.to_bits(), p.bound.to_bits(), p.exhausted);
            assert!(portable.iter().map(bits).eq(got.iter().map(bits)), "portable {x} {zoom}");
            for (dc, g) in dcs.iter().zip(got) {
                let (one, t) = iterate_pixel_unified_mandelbrot_tracked(&orbit, &tables[0], *dc, limits, eps);
                assert_eq!((one.iteration, one.ref_exhausted), (g.iteration, g.exhausted), "{x} {zoom} {dc}");
                assert_eq!(one.z_final.re.to_bits(), g.z.re.to_bits(), "{x} {zoom} {dc}");
                assert_eq!(one.z_final.im.to_bits(), g.z.im.to_bits());
                assert_eq!(t.error_bound().to_bits(), g.bound.to_bits());
                seen[0] += one.bla_steps;
                seen[1] += one.rebase_count;
                seen[2] += one.ref_exhausted as u32;
                seen[3] += orbit.atom_truncated as u32;
            }
        }
    }
    // Chaque cas particulier est exercé.
    assert!(seen.iter().all(|&s| s > 0), "{seen:?}");
}

/// Sauts du second ordre : même compte que la boucle linéaire sur tout pixel que
/// les deux garantissent, presque aucun pixel garanti perdu, moins de tours.
#[test]
fn second_order_jumps_keep_the_counts() {
    let (x, y) = ("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139");
    let (w, h) = (80u32, 50u32);
    let eps = 1.0 / (1u64 << 53) as f64;
    for (zoom, max) in [(1e11, 8000), (1e16, 20000), (1e25, 30000)] {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        (p.center_x, p.center_y) = (x.parse().unwrap(), y.parse().unwrap());
        (p.center_x_hp, p.center_y_hp) = (Some(x.into()), Some(y.into()));
        (p.span_x, p.span_y) = (4.0 / zoom, 4.0 / zoom * h as f64 / w as f64);
        p.iteration_max = max;
        p.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&p, None, true).unwrap();
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let c_max = 0.5 * p.span_x.hypot(p.span_y);
        let linear = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, c_max, eps).unwrap();
        let z = &orbit.z_ref_f64;
        let quad = QuadTable::build(z.len(), |i| z[i] * 2.0, c_max, eps).unwrap();
        let at = |k: u32, n: u32, span: f64| ((k as f64 + 0.5) / n as f64 - 0.5) * span;
        let dcs: Vec<_> = (0..w * h).map(|k| Complex64::new(at(k % w, w, p.span_x), at(k / w, h, p.span_y))).collect();
        let limits = PixelLoopLimits::uncapped(max, 25.0);
        let run = |jumps: Jumps| {
            let r = LaneReference::new(&orbit, jumps).unwrap();
            iterate(&r, jumps, &dcs, limits, eps, &[], &AtomicBool::new(false)).unwrap()
        };
        let (a, b) = (run(Jumps::Linear(&linear[0])), run(Jumps::Quad(&quad)));
        let (mut both, mut lost, mut counts) = (0, 0, std::collections::HashSet::new());
        // Un pixel compte pour garanti comme en production, sortie comprise.
        let sure = |k: usize, r: &LanePixel| {
            use crate::fractal::perturbation::delta::exit_undetermined;
            let c = orbit.cref + dcs[k];
            r.iteration >= max && r.bound < 1e30
                || exit_undetermined(r.bound, r.z, c, 25.0, crate::fractal::bytecode::interp_batch::PhaseShape::SQUARE) < 1e30
        };
        for (k, (a, b)) in a.iter().zip(&b).enumerate().filter(|(k, (a, _))| sure(*k, a)) {
            if sure(k, b) {
                assert_eq!(a.iteration, b.iteration, "{zoom:e}");
                counts.insert(a.iteration);
                both += 1;
            } else {
                lost += 1;
            }
        }
        assert!(both > 2000 && lost * 100 <= both && counts.len() >= 20, "{zoom:e} : {both} communs, {lost} perdus");
    }
}

/// Là où le tronc commun lâche chaque pixel, `δ` est à sa borne près celui de
/// l'orbite exacte (GMP 512 b), et la borne n'est pas creuse ; puis les comptes sont
/// ceux des pixels suivis seuls.
#[test]
fn trunk_follows_the_exact_orbits() {
    use rug::{Assign, Float};
    let (x, y) = ("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139");
    let (w, h) = (48u32, 32u32);
    let eps = U;
    for (zoom, max, corner) in [(1e14, 9000, 0.0), (1e20, 20000, 0.3), (1e30, 30000, -0.2)] {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 1920, 1080);
        (p.center_x, p.center_y) = (x.parse().unwrap(), y.parse().unwrap());
        (p.center_x_hp, p.center_y_hp) = (Some(x.into()), Some(y.into()));
        (p.span_x, p.span_y) = (4.0 / zoom, 2.25 / zoom);
        p.iteration_max = max;
        p.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&p, None, true).unwrap();
        let z = &orbit.z_ref_f64;
        let table = QuadTable::build(z.len(), |i| z[i] * 2.0, 0.5 * p.span_x.hypot(p.span_y), eps).unwrap();
        let pixel = p.span_x / 1920.0;
        let at = |k: u32| (k as f64 + 0.5) * pixel + corner * p.span_x;
        let dcs: Vec<_> = (0..w * h).map(|k| Complex64::new(at(k % w), at(k / w))).collect();
        let cells = || (0..h as usize).flat_map(|j| (0..w as usize).map(move |i| (i, j)));
        let r = LaneReference::new(&orbit, Jumps::Quad(&table)).unwrap();
        let c = Ctx { r: &r, bla: Jumps::Quad(&table), max, bailout_sqr: 625.0, epsilon: eps };
        let near = trunk::blocks(cells(), (w as usize, h as usize), |i, j| dcs[j * w as usize + i]);
        let starts = shared_starts(&c, &table, &near, &AtomicBool::new(false)).unwrap();
        let mut seen = vec![false; dcs.len()];
        starts.iter().for_each(|s| seen[s.idx] = true);
        assert!(starts.len() == dcs.len() && seen.iter().all(|&s| s), "chaque pixel une fois");

        let big = |v: f64| Float::with_val(512, v);
        let step = |z: &mut (Float, Float), c: &(Float, Float), t: &mut Float| {
            t.assign(&z.0 * &z.1);
            *t *= 2;
            *t += &c.1;
            z.0.square_mut();
            z.1.square_mut();
            z.0 -= &z.1;
            z.0 += &c.0;
            z.1.assign(&*t);
        };
        let center = (Float::with_val(512, orbit.cref_gmp.real()), Float::with_val(512, orbit.cref_gmp.imag()));
        let mut all = vec![(big(0.0), big(0.0))];
        let mut t = big(0.0);
        for _ in 1..r.at.len() {
            let mut z = all.last().unwrap().clone();
            step(&mut z, &center, &mut t);
            all.push(z);
        }
        let (mut tightest, mut shared) = (0.0f64, 0u64);
        for s in starts.iter().step_by(37) {
            let c = (big(dcs[s.idx].re) + &center.0, big(dcs[s.idx].im) + &center.1);
            let mut z = (big(0.0), big(0.0));
            for _ in 0..s.n {
                step(&mut z, &c, &mut t);
            }
            let f = pow2i(s.e);
            let off = ((z.0 - &all[s.m].0).to_f64() - s.delta.re * f).hypot((z.1 - &all[s.m].1).to_f64() - s.delta.im * f);
            let share = off / (s.err * f);
            assert!(share <= 1.0, "{zoom:e} : écart {off:e}, borne {:e}", s.err * f);
            (tightest, shared) = (tightest.max(share), shared + s.n as u64);
        }
        assert!(tightest > 1e-6 && shared > 100 * (dcs.len() / 37) as u64, "{zoom:e} : {tightest:e}, {shared}");

        let limits = PixelLoopLimits::uncapped(max, 25.0);
        let run = |near: &[Block<Complex64>]| iterate(&r, Jumps::Quad(&table), &dcs, limits, eps, near, &AtomicBool::new(false)).unwrap();
        // Le résultat d'un pixel ne dépend pas de ceux qu'on demande avec lui.
        let whole = run(&near);
        let some: Vec<_> = (0..dcs.len()).step_by(7).collect();
        let near = trunk::blocks(some.iter().map(|k| (k % w as usize, k / w as usize)), (w as usize, h as usize), |i, j| dcs[j * w as usize + i]);
        let few: Vec<_> = some.iter().map(|&k| dcs[k]).collect();
        let few = iterate(&r, Jumps::Quad(&table), &few, limits, eps, &near, &AtomicBool::new(false)).unwrap();
        assert!(some.iter().zip(&few).all(|(&k, p)| *p == whole[k]), "{zoom:e} : dépend de la demande");
        let sure = |k: usize, r: &LanePixel| {
            use crate::fractal::perturbation::delta::exit_undetermined;
            let shape = crate::fractal::bytecode::interp_batch::PhaseShape::SQUARE;
            r.iteration >= max && r.bound < 1e30 || exit_undetermined(r.bound, r.z, orbit.cref + dcs[k], 25.0, shape) < 1e30
        };
        let (mut both, mut lost) = (0, 0);
        for (k, (a, b)) in run(&[]).iter().zip(&whole).enumerate().filter(|(k, (a, _))| sure(*k, a)) {
            if sure(k, b) {
                assert_eq!(a.iteration, b.iteration, "{zoom:e}");
                both += 1;
            } else {
                lost += 1;
            }
        }
        eprintln!("{zoom:e} : {tightest:e} {} pas communs, {both} sûrs, {lost} perdus", shared / (dcs.len() / 37) as u64);
        assert!(both > 500 && lost * 20 <= both, "{zoom:e} : {both} communs, {lost} perdus");
    }
}

/// Banc à un fil : `cargo test --release --lib bench_f64_lanes -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_f64_lanes() {
    let (x, y) = ("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139");
    let (w, h) = (96u32, 54u32);
    for (zoom, max) in [(1e13, 9200), (1e20, 19000), (1e30, 30000)] {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        (p.center_x, p.center_y) = (x.parse().unwrap(), y.parse().unwrap());
        (p.center_x_hp, p.center_y_hp) = (Some(x.into()), Some(y.into()));
        (p.span_x, p.span_y) = (4.0 / zoom, 4.0 / zoom * h as f64 / w as f64);
        p.iteration_max = max;
        p.engine.algorithm_mode = AlgorithmMode::Perturbation;
        let (orbit, _, _) = compute_reference_orbit(&p, None, true).unwrap();
        let formula = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let eps = 1.0 / (1u64 << 53) as f64;
        let t = build_bla_table_for_formula(&formula, &orbit.z_ref_f64, 0.5 * p.span_x.hypot(p.span_y), eps).unwrap();
        let at = |k: u32, n: u32, span: f64| ((k as f64 + 0.5) / n as f64 - 0.5) * span;
        let dcs: Vec<_> =
            (0..w * h).map(|k| Complex64::new(at(k % w, w, p.span_x), at(k / w, h, p.span_y))).collect();
        let limits = PixelLoopLimits::uncapped(max, 25.0);
        let r = LaneReference::new(&orbit, Jumps::Linear(&t[0])).unwrap();
        let (mut its, mut jumps, mut jumped, mut rebases) = (0u64, 0u64, 0u64, 0u64);
        let start = std::time::Instant::now();
        for dc in &dcs {
            let (one, _) = iterate_pixel_unified_mandelbrot_tracked(&orbit, &t[0], *dc, limits, eps);
            its += one.iteration as u64;
            jumps += one.bla_steps as u64;
            rebases += one.rebase_count as u64;
        }
        let one = start.elapsed().as_secs_f64();
        COUNTS.iter().for_each(|c| c.store(0, Ordering::Relaxed));
        let start = std::time::Instant::now();
        iterate(&r, Jumps::Linear(&t[0]), &dcs, limits, eps, &[], &AtomicBool::new(false)).unwrap();
        let eight = start.elapsed().as_secs_f64();
        let n = COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
        jumped += n[2];
        println!(
            "{zoom:.0e} ref={} it/px={} sauts/px={} rebases/px={} : un {one:.3}s, voies {eight:.3}s ({:.2}x) ; tours={} ({:.2} ns), événements={} pas scalaires={} direct/px={}",
            orbit.z_ref_f64.len(), its / dcs.len() as u64, jumps / dcs.len() as u64, rebases / dcs.len() as u64, one / eight,
            n[0], eight * 1e9 / n[0] as f64, n[1], jumped, (n[0] * L as u64 + n[2]) / dcs.len() as u64
        );
    }
}
