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
