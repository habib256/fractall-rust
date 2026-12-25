use super::*;
use crate::fractal::cycle::FORCE_OFF;
use crate::fractal::default_params_for_type;
use crate::fractal::iterations::iterate_point;

const TYPES: [FractalType; 14] = [
    FractalType::MandelbrotSin,
    FractalType::JuliaSin,
    FractalType::AlphaMandelbrotJulia,
    FractalType::MagnetMandelbrot,
    FractalType::MagnetJulia,
    FractalType::AlphaMandelbrot,
    FractalType::Mandelbulb,
    FractalType::BarnsleyJulia,
    FractalType::BarnsleyMandelbrot,
    FractalType::Multibrot,
    FractalType::MultibrotJulia,
    FractalType::Phoenix,
    FractalType::Nova,
    FractalType::PickoverStalks,
];

/// Vues : accueil, plus la vue de bord ×4096 de `harness/type-scenes.json`.
fn views(ft: FractalType) -> Vec<(FractalParams, Vec<Complex64>)> {
    let edge = match ft {
        FractalType::MagnetMandelbrot => (0.6216079711914062, -1.4390701293945312, 1.2e-3),
        FractalType::MagnetJulia => (0.233306884765625, -1.676715087890625, 1e-3),
        FractalType::AlphaMandelbrot => (-1.260833740234375, -0.350164794921875, 1e-3),
        FractalType::AlphaMandelbrotJulia => (0.35272039630272883, 0.673289080731736, 1e-13),
        FractalType::Mandelbulb => (-0.7341842651367188, -0.23336334228515626, 7e-4),
        FractalType::BarnsleyJulia => (-0.50238037109375, -1.9626342773437502, 2e-3),
        FractalType::BarnsleyMandelbrot => (-0.1156768798828125, -1.3585296630859376, 1.5e-3),
        FractalType::MandelbrotSin => (-1.9899086401850268, -0.5337651978513115, 1.5e-3),
        FractalType::JuliaSin => (4.7936899621426774e-05, -0.00012437648618453408, 1e-3),
        FractalType::Phoenix => (0.151763916015625, -0.415435791015625, 1e-3),
        _ => (0.0, 0.0, 0.2),
    };
    let home = default_params_for_type(ft, 61, 43);
    let near = {
        let mut p = home.clone();
        (p.center_x, p.center_y) = (edge.0, edge.1);
        (p.span_x, p.span_y) = (edge.2, edge.2 * 0.7);
        p
    };
    [home, near]
        .into_iter()
        .map(|mut p| {
            p.iteration_max = 3000;
            let pts = (0..61 * 43)
                .map(|k| {
                    let (i, j) = ((k % 61) as f64, (k / 61) as f64);
                    Complex64::new(
                        p.center_x + ((i + 0.5) / 61.0 - 0.5) * p.span_x,
                        p.center_y + ((j + 0.5) / 43.0 - 0.5) * p.span_y,
                    )
                })
                .collect();
            (p, pts)
        })
        .collect()
}

/// Référence scalaire d'un point (type suivi ou non).
fn reference(p: &FractalParams, c: Complex64) -> (u32, Complex64, bool) {
    if p.fractal_type == FractalType::PickoverStalks {
        let r = iterate_point(p, c);
        (r.iteration, r.z, false)
    } else {
        sr::iterate_tracked(p, c)
    }
}

fn assert_same(p: &FractalParams, pts: &[Complex64], got: &[(u32, Complex64, bool)], what: &str) {
    for (n, (&c, g)) in pts.iter().zip(got).enumerate() {
        let r = reference(p, c);
        let ctx = format!("{:?} {what} point {n} {c}", p.fractal_type);
        assert_eq!((g.0, g.2), (r.0, r.2), "{ctx}");
        assert_eq!(g.1.re.to_bits(), r.1.re.to_bits(), "{ctx} : {} ≠ {}", g.1, r.1);
        assert_eq!(g.1.im.to_bits(), r.1.im.to_bits(), "{ctx} : {} ≠ {}", g.1, r.1);
    }
}

/// Compte, z ET drapeau « non fiable » des voies = boucle scalaire, au bit
/// près, sur l'accueil et le bord de chaque type, avec et sans raccourci de
/// cycle, jusqu'aux petits plafonds.
#[test]
fn batch_matches_scalar_loops_bit_for_bit() {
    for ft in TYPES {
        let (mut flagged, mut distinct) = (0usize, std::collections::BTreeSet::new());
        for (mut p, pts) in views(ft) {
            assert!(supported(&p), "{ft:?}");
            let got = iterate(&p, &pts);
            assert_same(&p, &pts, &got, "3000 it.");
            flagged += got.iter().filter(|g| g.2).count();
            distinct.extend(got.iter().map(|g| g.0));
            for max in [0, 1, 7, 8, 9, 100] {
                p.iteration_max = max;
                assert_same(&p, &pts[..400], &iterate(&p, &pts[..400]), &format!("{max} it."));
            }
            p.iteration_max = 700;
            FORCE_OFF.with(|f| f.set(true));
            let off = iterate(&p, &pts[..400]);
            assert_same(&p, &pts[..400], &off, "sans raccourci de cycle");
            FORCE_OFF.with(|f| f.set(false));
        }
        // Anti-vacuité.
        assert!(distinct.len() > 8, "{ft:?} : {} comptes distincts", distinct.len());
        if !matches!(ft, FractalType::PickoverStalks | FractalType::MultibrotJulia) {
            assert!(flagged > 0, "{ft:?} : aucun pixel signalé");
        }
    }
}

/// Points dégénérés : axes, origine, pôle de Magnet, coupure de `√z`, cercle
/// d'évasion, valeurs énormes, minuscules et non finies.
#[test]
fn batch_matches_scalar_loops_on_degenerate_points() {
    let vals = [
        0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -2.0, 1.5, 4.0, 5.0, 25.0, 1e-160, -1e-200, 5e-324, 1e160, 1e300,
        f64::INFINITY, f64::NAN,
    ];
    let mut pts: Vec<Complex64> = Vec::new();
    for &a in &vals {
        for &b in &vals {
            pts.push(Complex64::new(a, b));
        }
    }
    for ft in TYPES {
        let mut p = default_params_for_type(ft, 8, 8);
        p.iteration_max = 200;
        for seed in [p.seed, Complex64::new(0.0, 0.0), Complex64::new(2.0, 0.0)] {
            p.seed = seed;
            let got = iterate(&p, &pts);
            for (&c, g) in pts.iter().zip(&got) {
                let r = reference(&p, c);
                // NaN : la charge utile (signe compris) n'est pas spécifiée.
                let same = |a: f64, b: f64| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
                assert!(
                    g.0 == r.0 && g.2 == r.2 && same(g.1.re, r.1.re) && same(g.1.im, r.1.im),
                    "{ft:?} graine {seed} point {c} : {g:?} ≠ {r:?}"
                );
            }
        }
    }
}
