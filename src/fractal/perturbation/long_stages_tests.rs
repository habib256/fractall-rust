use std::sync::atomic::AtomicBool;

use super::*;
use crate::fractal::bytecode::compile::compile_formula;
use crate::fractal::{default_params_for_type, FractalType};

fn scene(ty: FractalType, cx: &str, cy: &str, n: u32) -> (FractalParams, Vec<Phase>) {
    let mut p = default_params_for_type(ty, 24, 15);
    p.center_x = cx.parse().unwrap();
    p.center_y = cy.parse().unwrap();
    p.center_x_hp = Some(cx.into());
    p.center_y_hp = Some(cy.into());
    p.span_x = 4.0 / 4096.0;
    p.span_y = p.span_x * 15.0 / 24.0;
    (p.span_x_hp, p.span_y_hp) = (None, None);
    p.iteration_max = n;
    let phases = compile_formula(ty, p.formula.multibrot_power).unwrap().phases;
    (p, phases)
}

fn buffalo(n: u32) -> (FractalParams, Vec<Phase>) {
    scene(FractalType::Buffalo, "-1.524261474609375", "-0.731927490234375", n)
}

/// Le GMP tracé et les largeurs fixes garantissent les mêmes comptes ; le GMP
/// tracé refuse à court de bits au lieu de se tromper.
#[test]
fn traced_gmp_agrees_with_the_wide_stage() {
    let cancel = AtomicBool::new(false);
    for (p, phases) in [buffalo(1500), scene(FractalType::BurningShip, "-0.857635498046875", "-0.591802978515625", 1500)] {
        let ctx = Job { params: &p, map: Map::Phases(&phases), julia: false };
        let pixels: Vec<usize> = (0..360).step_by(7).collect();
        let wide = ctx.fixed(fx::WIDEST, &pixels, false, &cancel);
        let (mut refused, mut late) = (0, 0);
        for (&idx, w) in pixels.iter().zip(&wide) {
            assert!(w.reliable, "pixel {idx}");
            let g = ctx.big(idx, 256, f64::INFINITY, &cancel).unwrap();
            assert_eq!(g.iteration, w.iteration, "pixel {idx}");
            late += usize::from(w.iteration > 300);
            let (cx, cy, dc) = ctx.frame(320);
            let point = direct_point(&p, &cx, &cy, &dc, idx, 24);
            let short = iterate_big(&phases, &point, &p, false, 256, &cancel).unwrap();
            refused += usize::from(!short.reliable);
            assert!(!short.reliable || short.iteration == w.iteration, "pixel {idx}");
        }
        assert!(refused > 5 && late > 5, "{refused} refus, {late} tardifs");
    }
}

/// Mêmes pixels garantis quel que soit le nombre de fils, et indépendants de
/// l'ordre d'arrivée ; aucun reste sans budget dépassé.
#[test]
fn result_does_not_depend_on_threads_or_order() {
    let cancel = AtomicBool::new(false);
    let (mut p, phases) = buffalo(800);
    (p.width, p.height) = (32, 20);
    let run = |threads: usize, flagged: Vec<usize>| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let (mut fixed, rest) = pool.install(|| long_stages(&p, Map::Phases(&phases), flagged, &cancel));
        fixed.sort_by_key(|f| f.0);
        (fixed, rest)
    };
    let all: Vec<usize> = (0..640).collect();
    let a = run(1, all.clone());
    assert_eq!((a.0.len(), a.1.len()), (640, 0));
    assert_eq!(a, run(5, all.into_iter().rev().collect()));
}

/// Une seule largeur quand tous les pixels en ont besoin ; une largeur courte
/// d'abord quand la plupart s'en contentent.
#[test]
fn plan_follows_the_needs() {
    let need = |digits: f64| Need { n: digits * 60.0, digits };
    let alike = vec![need(75.0); 100];
    assert_eq!(cheapest_plan(Map::Phases(&[]), &alike, &WIDTHS, &|_| 1.0).0, vec![80]);
    let mut mixed = vec![need(15.0); 95];
    mixed.extend(vec![need(160.0); 5]);
    let (plan, mean) = cheapest_plan(Map::Phases(&[]), &mixed, &WIDTHS, &|_| 1.0);
    assert_eq!(plan, vec![18, 172]);
    let direct: f64 = mixed.iter().map(|p| pixel_cost(Map::Phases(&[]), p, &[172], &|_| 1.0)).sum::<f64>() / 100.0;
    assert!(mean < direct);
    // Sans étage GMP derrière, la suite doit couvrir tous les besoins.
    let long: Vec<Need> = (1..=100).map(|k| need(2.0 * k as f64)).collect();
    let (plan, mean) = cheapest_plan(Map::Barnsley, &long, &MAP_WIDTHS, &|_| 1.0);
    assert!(plan.last() == Some(&fx::WIDEST) && mean < 1e20, "{plan:?}");
}

/// Barnsley et Multibrot demi-entier (k = 2 et 3, Mandelbrot-like et Julia) :
/// à toute largeur un pixel garanti a le compte du GMP pur ; une largeur
/// courte en refuse, une plus longue n'en perd aucun.
#[test]
fn fixed_maps_match_gmp() {
    let cancel = AtomicBool::new(false);
    let scenes = [
        (FractalType::BarnsleyMandelbrot, "-0.1156768798828125", "-1.3585296630859376", 0.0, Map::Barnsley),
        (FractalType::BarnsleyJulia, "-0.50238037109375", "-1.9626342773437502", 0.0, Map::Barnsley),
        (FractalType::Multibrot, "-0.484954833984375", "-0.594500732421875", 2.5, Map::HalfPower(2)),
        (FractalType::MultibrotJulia, "0.720672607421875", "-0.734710693359375", 2.5, Map::HalfPower(2)),
        (FractalType::Multibrot, "-0.6", "0.45", 3.5, Map::HalfPower(3)),
    ];
    for (ty, cx, cy, power, map) in scenes {
        let mut p = default_params_for_type(ty, 24, 15);
        if power > 0.0 {
            p.formula.multibrot_power = power;
        }
        (p.center_x, p.center_y) = (cx.parse().unwrap(), cy.parse().unwrap());
        (p.center_x_hp, p.center_y_hp) = (Some(cx.into()), Some(cy.into()));
        p.span_x = if power == 3.5 { 0.5 } else { 4.0 / 4096.0 };
        p.span_y = p.span_x * 15.0 / 24.0;
        (p.span_x_hp, p.span_y_hp) = (None, None);
        p.iteration_max = 2000;
        let judge = |bits: u32| {
            let mut q = p.clone();
            q.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
            q.engine.use_gmp = true;
            q.engine.precision_bits = bits;
            crate::render::render_escape_time(&q).iterations
        };
        // Un seul juge : la production, calcul indépendant, le confirme.
        let a = judge(1200);
        let ctx = Job { params: &p, map, julia: matches!(ty, FractalType::BarnsleyJulia | FractalType::MultibrotJulia) };
        let pixels: Vec<usize> = (0..360).collect();
        let mut kept = vec![];
        for w in [9, 13, 18, 24, 36, 54] {
            let got = ctx.fixed(w, &pixels, false, &cancel);
            for (k, r) in got.iter().enumerate() {
                assert!(!r.reliable || r.iteration == a[k], "{ty:?} {power} {w} chiffres, pixel {k} : {} ≠ {}", r.iteration, a[k]);
            }
            kept.push(got.iter().filter(|r| r.reliable).count());
        }
        println!("{ty:?} {power} : garantis {kept:?} / 360");
        assert!(kept.windows(2).all(|k| k[0] <= k[1]), "{ty:?} : {kept:?}");
        assert!(kept[5] >= 355, "{ty:?} : {kept:?}");
    }
}

/// Colonne centrale d'une vue Barnsley centrée : `Re z = 0` exactement, pile sur
/// la limite des deux branches ; rangée centrale d'un Multibrot demi-entier : pile
/// sur la coupure de `√z`. Toute borne > 0 l'y disait indécidable : ces
/// pixels gardaient leur valeur f64, parfois fausse, avec avertissement.
#[test]
fn pixels_exactly_on_a_branch_axis_match_gmp() {
    let (w, h) = (45usize, 29usize);
    for (ty, map) in [
        (FractalType::BarnsleyJulia, Map::Barnsley),
        (FractalType::BarnsleyMandelbrot, Map::Barnsley),
        (FractalType::Multibrot, Map::HalfPower(2)),
        (FractalType::MultibrotJulia, Map::HalfPower(2)),
    ] {
        let cut = !matches!(map, Map::Barnsley);
        let mut p = default_params_for_type(ty, w as u32, h as u32);
        p.iteration_max = 1200;
        let axis: Vec<usize> = if cut {
            (h / 2 * w..h / 2 * w + w).collect()
        } else {
            (0..h).map(|j| j * w + w / 2).collect()
        };
        let probe = axis[1];
        let (kept, left) = long_stages(&p, map, axis, &AtomicBool::new(false));
        assert!(left.is_empty(), "{ty:?} : {} laissés", left.len());
        let mut q = p.clone();
        q.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
        q.engine.use_gmp = true;
        q.engine.precision_bits = 2048;
        let judge = crate::render::render_escape_time(&q).iterations;
        assert!(kept.iter().all(|k| k.1 == judge[k.0]), "{ty:?}");
        // À 1e-400 de l'axe, l'abscisse n'est nulle qu'une fois arrondie.
        *(if cut { &mut p.center_y_hp } else { &mut p.center_x_hp }) = Some("-1e-400".into());
        let near = Job { params: &p, map, julia: matches!(ty, FractalType::BarnsleyJulia | FractalType::MultibrotJulia) };
        let r = near.fixed(13, &[probe], false, &AtomicBool::new(false));
        assert!(!r[0].reliable, "{ty:?} : signe deviné");
    }
}

/// Hors budget, la suite choisie garantit autant de pixels que possible.
#[test]
fn over_budget_plans_keep_the_most_pixels() {
    let map = Map::Phases(&[]);
    let needs: Vec<Need> = (1..=60).map(|k| Need { n: 60.0 * k as f64, digits: 3.0 * k as f64 }).collect();
    let (full, mean) = cheapest_plan(map, &needs, &WIDTHS, &|_| 1.0);
    let spend = |plan: &[usize], budget: f64| {
        let (mut left, mut kept, mut from) = (budget, 0, 0.0);
        for &w in plan {
            let cost: f64 =
                needs.iter().filter(|p| p.digits > from).map(|p| orbit_cost(map, p.n, p.digits, w as f64)).sum();
            if cost > left {
                break;
            }
            (left, from) = (left - cost, w as f64);
            kept = needs.iter().filter(|p| p.digits <= from).count();
        }
        kept
    };
    for share in [0.05, 0.2, 0.5, 0.8] {
        let budget = share * mean * needs.len() as f64;
        let plan = widest_reach(map, &needs, &WIDTHS, budget, &|_| 1.0);
        let (kept, before) = (spend(&plan, budget), spend(&full, budget));
        assert!(kept >= before && kept > 0, "{share}: {plan:?} {kept} {before}");
    }
}

/// Milieu d'une image de dimensions impaires : écart exactement nul, quelles que
/// soient la taille et la précision.
#[test]
fn middle_pixel_offset_is_exactly_zero() {
    for n in (1..400).step_by(2) {
        let p = default_params_for_type(FractalType::Mandelbrot, n, n + 2);
        for prec in [128, 331, 638, 1276] {
            let dc = DcGmpContext::new(&p, prec).compute_dc(n as usize / 2, n as usize / 2 + 1);
            assert!(dc.real().is_zero() && dc.imag().is_zero(), "{n} px, {prec} bits");
        }
    }
}
