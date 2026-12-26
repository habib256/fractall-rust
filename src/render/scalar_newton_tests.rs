use super::*;
use crate::fractal::{default_params_for_type, iterations::iterate_point, ViewHp};
use crate::render::scalar_reliability::iterate_tracked;

/// Compte et z des boucles tracées = boucles de production, au bit près.
#[test]
fn tracked_newton_and_nova_are_bit_identical_to_production_loops() {
    let mut cases = vec![(default_params_for_type(FractalType::Nova, 61, 43), "Nova".to_string())];
    for d in [2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 16.0] {
        let mut p = default_params_for_type(FractalType::Newton, 61, 43);
        p.seed.re = d;
        cases.push((p, format!("Newton {d}")));
    }
    // Tout rayon est suivi : Nova l'était de 1,5 à 1e3, Newton jusqu'à 16.
    for (k, r) in [(0, 0.5), (0, 1e10), (2, 0.5), (2, 1e10), (4, 1e6)] {
        let (mut p, name) = cases[k].clone();
        p.bailout = r;
        assert!(tracked_degree(&p).is_some(), "{name} R={r}");
        cases.push((p, format!("{name} R={r}")));
    }
    for (mut p, name) in cases {
        for max in [1, 2, 7, 40, 301] {
            p.iteration_max = max;
            for k in 0..61 * 43 {
                let c = Complex64::new(
                    (((k % 61) as f64 + 0.5) / 61.0 - 0.5) * p.span_x,
                    (((k / 61) as f64 + 0.5) / 43.0 - 0.5) * p.span_y,
                );
                let (it, z, _) = iterate_tracked(&p, c);
                let r = iterate_point(&p, c);
                assert_eq!(
                    (it, z.re.to_bits(), z.im.to_bits()),
                    (r.iteration, r.z.re.to_bits(), r.z.im.to_bits()),
                    "{name} {c} {max}"
                );
            }
        }
    }
}

/// Bords à 1e14 et au-delà du f64 : production = GMP (384 b = 768 b).
/// Avant le 2026-12-25 : Alpha Julia 100 % de pixels faux à 1e18, Nova 50 %,
/// Newton 3 % à 1e14, sans avertissement.
#[test]
fn deep_newton_nova_and_alpha_julia_match_gmp() {
    let scenes = [
        (FractalType::Newton, ("0.8724154049002684233939483843", "0.4727265746632915013342186406")),
        (FractalType::Nova, ("-0.3334581113270144508207394406", "-0.1489417986173679929861117468")),
        (FractalType::AlphaMandelbrotJulia, ("0.3527203963027288143980365907", "0.6732890807317360333100994344")),
    ];
    for (ft, (x, y)) in scenes {
        for zoom in ["1e14", "1e18", "1e24"] {
            let mut p = default_params_for_type(ft, 48, 30);
            ViewHp::from_center_and_zoom(x, y, zoom, 48, 30, 256).unwrap().write_to_params(&mut p);
            p.iteration_max = 600;
            let got = crate::render::render_escape_time(&p).iterations;
            let judge = |bits: u32| {
                let mut q = p.clone();
                q.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
                q.engine.use_gmp = true;
                q.engine.precision_bits = bits;
                crate::render::render_escape_time(&q).iterations
            };
            let (a, b) = (judge(384), judge(768));
            let wrong = (0..got.len()).filter(|&i| a[i] == b[i] && got[i] != a[i]).count();
            let distinct = a.iter().collect::<std::collections::BTreeSet<_>>().len();
            assert!(distinct > 1, "{ft:?} {zoom} : vue uniforme");
            assert_eq!(wrong, 0, "{ft:?} {zoom} : {wrong} pixels faux");
        }
    }
}

/// La racine atteinte, pas seulement le compte : un pixel convergé vaut
/// toujours `iteration_max`, le compte ne dit rien de son bassin. Degrés 2 à
/// 16, vue structurée peu profonde et bord profond.
#[test]
fn newton_basins_match_gmp() {
    let (x, y) = ("0.8724154049002684233939483843", "0.4727265746632915013342186406");
    for d in [2u32, 3, 5, 8, 16] {
        for zoom in ["2", "1e14", "1e18"] {
            let mut p = default_params_for_type(FractalType::Newton, 48, 30);
            p.seed.re = d as f64;
            // Vue profonde : le point de bord n'est connu que pour le degré 8.
            let (cx, cy) = if zoom == "2" { ("0", "0") } else { (x, y) };
            if zoom != "2" && d != 8 {
                continue;
            }
            ViewHp::from_center_and_zoom(cx, cy, zoom, 48, 30, 256).unwrap().write_to_params(&mut p);
            p.iteration_max = 600;
            let got = crate::render::render_escape_time(&p);
            let judge = |bits: u32| {
                let mut q = p.clone();
                q.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
                q.engine.use_gmp = true;
                q.engine.precision_bits = bits;
                crate::render::render_escape_time(&q)
            };
            let (a, b) = (judge(384), judge(768));
            let root = |z: Complex64| {
                let k = (z.arg() * d as f64 / std::f64::consts::TAU).round() as i64;
                ((z.powu(d) - 1.0).norm() < 1e-6).then_some(k.rem_euclid(d as i64))
            };
            let (mut judged, mut wrong) = (0, 0);
            let mut roots = std::collections::BTreeSet::new();
            for i in 0..got.iterations.len() {
                let (ra, rb) = (root(a.zs[i]), root(b.zs[i]));
                if a.iterations[i] == b.iterations[i] && ra == rb {
                    judged += 1;
                    roots.insert(ra);
                    wrong += (got.iterations[i] != a.iterations[i] || root(got.zs[i]) != ra) as usize;
                }
            }
            eprintln!("Newton {d} zoom {zoom} : {wrong} faux / {judged}, {} bassins", roots.len());
            assert!(judged > 1300 && roots.len() > 1, "degré {d} zoom {zoom} : scène vide ({judged})");
            assert_eq!(wrong, 0, "degré {d} zoom {zoom}");
        }
    }
}
