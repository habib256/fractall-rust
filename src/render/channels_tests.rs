use super::*;
use crate::fractal::iterations::{iterate_point_with_formula, standard_formula};
use crate::fractal::orbit_traps::OrbitTrapType;
use crate::fractal::{default_params_for_type, FractalType};
use crate::render::{render_request, RenderRequest};

fn view(ft: FractalType, w: u32, h: u32, x: &str, y: &str, zoom: f64, cap: u32) -> FractalParams {
    let mut p = default_params_for_type(ft, w, h);
    (p.center_x, p.center_y) = (x.parse().unwrap(), y.parse().unwrap());
    (p.center_x_hp, p.center_y_hp) = (Some(x.into()), Some(y.into()));
    p.span_x = 4.0 / zoom;
    p.span_y = p.span_x * h as f64 / w as f64;
    (p.span_x_hp, p.span_y_hp) = (None, None);
    p.iteration_max = cap;
    p
}

fn render(p: &FractalParams) -> RenderOutput {
    render_request(RenderRequest::new(p, &Arc::new(AtomicBool::new(false))).with_compact_orbits(), &mut None).unwrap()
}

fn with_channels(p: &FractalParams, trap: OrbitTrapType) -> FractalParams {
    let mut p = p.clone();
    p.channels.enable_distance_estimation = true;
    p.channels.enable_orbit_traps = true;
    p.channels.orbit_trap_type = trap;
    p
}

const TRAPS: [OrbitTrapType; 4] = [
    OrbitTrapType::Point,
    OrbitTrapType::Line { angle: 0.7 },
    OrbitTrapType::Cross,
    OrbitTrapType::Circle { center: Complex64::new(0.1, -0.2), radius: 0.5 },
];

fn near(a: f64, b: f64, tol: f64) -> bool {
    a == b || (a - b).abs() <= tol * a.abs().max(b.abs())
}

/// Un canal est une question de couleur : il ne change ni les comptes ni les z,
/// quel que soit le chemin (lots, suivi, perturbation, GMP, plan, hybride).
#[test]
fn channels_never_change_the_render() {
    let sea = ("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139");
    let mut views = vec![
        view(FractalType::Mandelbrot, 64, 40, sea.0, sea.1, 1e7, 3000),
        view(FractalType::Mandelbrot, 64, 40, sea.0, sea.1, 1e20, 3000),
        view(FractalType::BurningShip, 48, 30, "-1.7555", "-0.028", 60.0, 1000),
        view(FractalType::Celtic, 48, 30, "-0.5", "0.1", 1.0, 500),
        view(FractalType::MagnetMandelbrot, 48, 30, "1.2", "0.6", 4.0, 1000),
        view(FractalType::Newton, 48, 30, "0.1", "0.1", 4.0, 200),
    ];
    let mut plane = views[0].clone();
    plane.plane_transform = crate::fractal::PlaneTransform::Inversion;
    let mut turned = views[0].clone();
    turned.rotation = 30.0;
    let mut hybrid = view(FractalType::Mandelbrot, 48, 30, "-0.5", "0.1", 1.0, 500);
    hybrid.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
    let mut gmp = view(FractalType::Mandelbrot, 24, 15, sea.0, sea.1, 1e4, 500);
    gmp.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
    views.extend([plane, turned, hybrid, gmp]);
    for p in &views {
        let (plain, full) = (render(p), render(&with_channels(p, TRAPS[2])));
        let label = format!("{:?} span {:e}", p.fractal_type, p.span_x);
        assert_eq!(plain.iterations, full.iterations, "{label}");
        assert!(plain.zs.iter().zip(&full.zs).all(|(a, b)| a == b || a.is_nan()), "{label}");
        let n = p.width as usize * p.height as usize;
        assert_eq!((full.distances.len(), full.orbits.len()), (n, n), "{label}");
        if standard_formula(p).is_some() {
            for i in 0..n {
                let escaped = full.iterations[i] < p.iteration_max;
                assert_eq!(full.orbits[i].is_some(), escaped, "{label} pixel {i}");
                assert!(!escaped || full.iterations[i] == 0 || full.distances[i].is_finite(), "{label} pixel {i}");
            }
        }
    }
}

/// Sur une vue bien conditionnée le rejeu en voies rend les canaux de la boucle
/// scalaire de référence (`iterate_via_bytecode`).
#[test]
fn replayed_channels_match_the_scalar_loop() {
    let mut views = vec![
        view(FractalType::Mandelbrot, 48, 30, "-0.6", "0.0", 1.0, 200),
        view(FractalType::Julia, 48, 30, "0.05", "0.0", 1.0, 200),
        view(FractalType::Multibrot, 48, 30, "0.0", "0.0", 1.0, 200),
    ];
    views[2].formula.multibrot_power = 3.0;
    for p in &views {
        for trap in TRAPS {
            let p = with_channels(p, trap);
            let out = render(&p);
            let formula = standard_formula(&p);
            let grid = PixelGrid::new(&p);
            let mut seen = 0;
            for i in 0..out.iterations.len() {
                let r = iterate_point_with_formula(&p, formula.as_ref(), grid.point(i));
                // Pixels corrigés par le suivi : orbites différentes.
                if r.iteration >= p.iteration_max || r.iteration != out.iterations[i] || r.z != out.zs[i] {
                    continue;
                }
                seen += 1;
                let (a, b) = (out.orbits[i].as_ref().unwrap(), r.orbit.unwrap());
                let label = format!("{:?} {trap:?} pixel {i}", p.fractal_type);
                assert!((a.min_distance - b.min_distance).abs() < 1e-12, "{label}");
                assert!((a.wings_average().unwrap_or(0.0) - b.wings_average().unwrap_or(0.0)).abs() < 1e-9, "{label}");
                assert!(near(out.distances[i], r.distance.unwrap_or(f64::INFINITY), 1e-9), "{label}");
            }
            assert!(seen > 300, "{:?}: {seen}", p.fractal_type);
        }
    }
}

/// La distance des familles à pliage tient compte des DEUX directions du
/// pixel : `d·|∇ν| = 1/ln 2` à la bande près, ν = compte lissé, ∇ν mesuré par
/// différences finies. Une seule colonne du jacobien se trompait d'un facteur
/// qui dépend de l'orientation.
#[test]
fn distance_matches_the_gradient_of_the_smooth_count() {
    for ft in [FractalType::Mandelbrot, FractalType::BurningShip, FractalType::Tricorn, FractalType::Celtic] {
        let mut p = with_channels(&view(ft, 96, 60, "-0.4", "-0.1", 1.0, 300), TRAPS[0]);
        p.bailout = 1000.0;
        let h = p.span_x * 1e-4;
        let nu = |dx: f64, dy: f64| {
            let mut q = p.clone();
            q.channels.enable_distance_estimation = false;
            q.channels.enable_orbit_traps = false;
            (q.center_x, q.center_y) = (p.center_x + dx, p.center_y + dy);
            (q.center_x_hp, q.center_y_hp) = (None, None);
            let r = render(&q);
            let smooth = |(&n, z): (&u32, &Complex64)| n as f64 - z.norm().ln().log2();
            r.iterations.iter().zip(&r.zs).map(smooth).collect::<Vec<_>>()
        };
        let (xp, xm, yp, ym) = (nu(h, 0.0), nu(-h, 0.0), nu(0.0, h), nu(0.0, -h));
        let out = render(&p);
        let (mut good, mut seen) = (0, 0);
        for i in 0..out.iterations.len() {
            // Assez loin du bord pour que la différence finie ait un sens.
            if !(3..40).contains(&out.iterations[i]) || !(out.distances[i] > 200.0 * h) {
                continue;
            }
            let slope = (xp[i] - xm[i]).hypot(yp[i] - ym[i]) / (2.0 * h);
            seen += 1;
            good += near(out.distances[i] * slope * std::f64::consts::LN_2, 2.0, 0.03) as usize;
        }
        assert!(seen > 500 && good as f64 > 0.97 * seen as f64, "{ft:?}: {good}/{seen}");
    }
}

/// Vue profonde : canaux de la perturbation (sauts BLA pour la distance, pas à
/// pas pour les pièges) contre l'itération directe en quad-double.
#[test]
fn deep_channels_match_direct_iteration() {
    for (ft, x, y, zoom, cap) in [
        // Misiurewicz (c = i), bord de Julia, bord de Burning Ship.
        (FractalType::Mandelbrot, "0", "1", 1e20, 3000),
        // Orbites longues : sauts BLA et rebases.
        (FractalType::Mandelbrot, "-0.743643887037158704752191506114774", "0.131825904205311970493132056385139", 1e16, 20_000),
        (FractalType::Julia, "1.42279534109440317773666336881783446850630340e-1", "5.17774645170123477959332321568757233266599329e-1", 1e15, 3000),
        (FractalType::BurningShip, "-0.1472730050513292597407604032", "0.2040116744315017501377189468", 1e18, 3000),
    ] {
        let mut p = view(ft, 40, 25, x, y, zoom, cap);
        if ft == FractalType::Julia {
            p.seed = Complex64::new(-0.8, 0.156);
        }
        for traps in [false, true] {
            let mut p = with_channels(&p, TRAPS[2]);
            p.channels.enable_orbit_traps = traps;
            let mut out = render(&p);
            let deep = std::mem::take(&mut out.distances);
            let orbits = std::mem::take(&mut out.orbits);
            // Rejeu direct du même rendu : algorithme « GMP », sans référence.
            fill(&p, &mut out, false, Algorithm::ReferenceGmp, &Arc::new(AtomicBool::new(false)), &mut None).unwrap();
            let mut seen = 0;
            for i in (0..deep.len()).filter(|&i| out.iterations[i] < p.iteration_max) {
                seen += 1;
                assert!(near(deep[i], out.distances[i], 1e-2), "{ft:?} pixel {i}: {} {}", deep[i], out.distances[i]);
                if traps {
                    let (a, b) = (orbits[i].as_ref().unwrap(), out.orbits[i].as_ref().unwrap());
                    assert!((a.min_distance - b.min_distance).abs() < 1e-3, "{ft:?} pixel {i}");
                }
            }
            assert!(seen > 200, "{ft:?}: {seen}");
        }
    }
}

/// Accueil Burning Ship : des orbites chaotiques s'y évadent au millième pas. Un
/// rejeu trop peu précis suit une AUTRE orbite, et rend un autre piège.
#[test]
fn chaotic_replays_follow_the_rendered_orbit() {
    let mut p = default_params_for_type(FractalType::BurningShip, 240, 135);
    p.iteration_max = 3000;
    let p = with_channels(&p, TRAPS[2]);
    let out = render(&p);
    let formula = formula_for_params(&p).unwrap();
    // (Un centre à 256 bits arrondirait le point : une autre orbite.)
    let prec = 6000;
    let (cx, cy) = (rug::Float::with_val(prec, p.center_x), rug::Float::with_val(prec, p.center_y));
    let long: Vec<usize> =
        (0..out.iterations.len()).filter(|&i| (500..p.iteration_max).contains(&out.iterations[i])).collect();
    assert!(long.len() > 20, "{}", long.len());
    let wrong = long.par_iter().filter(|&&i| {
        let (re, im) = direct_point(&p, &cx, &cy, &DcGmpContext::new(&p, prec), i, 240);
        let c = rug::Complex::with_val(prec, (re, im));
        let mut state = GmpInterpState::new(prec, rug::Complex::with_val(prec, (0, 0)));
        let mut trap = f64::INFINITY;
        for _ in 0..out.iterations[i] {
            state.step(&formula, &c);
            trap = trap.min(state.z.real().to_f64().abs()).min(state.z.imag().to_f64().abs());
        }
        (trap - out.orbits[i].as_ref().unwrap().min_distance).abs() > 1e-3 * trap
    });
    let wrong = wrong.count();
    assert!(wrong == 0, "{wrong} / {}", long.len());
}
