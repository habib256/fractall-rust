//! Verrous des preuves de points intérieurs.

use super::*;
use rug::Float;

const MAPS: [Map; 4] = [
    Map { degree: 2, conj: false },
    Map { degree: 2, conj: true },
    Map { degree: 3, conj: false },
    Map { degree: 5, conj: false },
];

fn rng(mut s: u64) -> impl FnMut() -> f64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Pas de l'orbite critique avant |z| > 2, en GMP `bits`.
fn escape(map: Map, c: (f64, f64), max: u32, bits: u32) -> Option<u32> {
    let f = |v: f64| Float::with_val(bits, v);
    let (cx, cy) = (f(c.0), f(c.1));
    let (mut x, mut y) = (f(0.0), f(0.0));
    for n in 1..=max {
        let (mut a, mut b) = (x.clone(), y.clone());
        for _ in 1..map.degree {
            let re = Float::with_val(bits, &a * &x) - Float::with_val(bits, &b * &y);
            b = Float::with_val(bits, &a * &y) + Float::with_val(bits, &b * &x);
            a = re;
        }
        if map.conj {
            b = -b;
        }
        (x, y) = (a + &cx, b + &cy);
        if x.to_f64().powi(2) + y.to_f64().powi(2) > 4.0 {
            return Some(n);
        }
    }
    None
}

/// Tuile carrée de `n` points de côté autour de `c`.
fn tile(c: Complex64, span: f64, n: u32) -> (Vec<Complex64>, Vec<(u32, u32)>) {
    let at = |k: u32| ((k as f64 + 0.5) / n as f64 - 0.5) * span;
    let cells: Vec<_> = (0..n * n).map(|k| (k / n, k % n)).collect();
    (cells.iter().map(|&(j, i)| c + Complex64::new(at(i), at(j))).collect(), cells)
}

/// Aucun point prouvé ne s'évade, juge GMP ; et l'on prouve bien quelque chose.
#[test]
fn proved_points_never_escape() {
    let mut r = rng(7);
    for map in MAPS {
        let (mut proved, mut judged) = (0, 0);
        for turn in 0..60 {
            let c = Complex64::new(r() * 3.0 - 2.0, r() * 2.4 - 1.2);
            let span = 10f64.powf(-3.0 * r());
            let (points, cells) = tile(c, span, 32);
            let exact: Vec<Pt<f64>> = points.iter().map(|&z| z.into()).collect();
            let out = Tile { map, points: &exact, cells: &cells, errors: &[], cap: 50_000, hints: &[] }.prove();
            let hits: Vec<_> = points.iter().zip(&out).filter(|(_, z)| z.is_some()).map(|p| *p.0).collect();
            proved += hits.len();
            for p in hits.iter().skip(turn % 97).step_by(97) {
                judged += 1;
                assert_eq!(escape(map, (p.re, p.im), 4000, 128), None, "{map:?} {p}");
            }
        }
        assert!(proved > 3000 && judged > 30, "{map:?} : {proved} prouvés, {judged} jugés");
    }
}

/// Coins d'un disque de paramètres déclaré intérieur : dérivée du cycle suivie
/// jusqu'à eux, |λ| < 1 partout. La plus grande taille acceptée approche le bord
/// de la composante sans le franchir.
#[test]
fn proved_discs_stay_inside_their_component() {
    // Cardioïde : bord connu, c = e^{iθ}/2 − e^{2iθ}/4.
    let map = MAPS[0];
    let inside = |c: Complex64| (1.0 - (1.0 - 4.0 * c).sqrt()).norm() < 1.0;
    let mut r = rng(3);
    let mut best = 0.0f64;
    for _ in 0..400 {
        let w = Complex64::from_polar(r() * 0.98, r() * std::f64::consts::TAU);
        let c = w / 2.0 - w * w / 4.0;
        let cycle = map.find(Pt::from(c), Effort::new::<f64>(50_000, 8)).expect("cycle du cardioïde");
        let mut rho = 1.0;
        while rho > 1e-9 && !map.proves(c.into(), rho, cycle) {
            rho *= 0.9;
        }
        assert!(rho > 1e-9, "{c}");
        let edge = (0..64).map(|k| c + Complex64::from_polar(rho, k as f64 * std::f64::consts::TAU / 64.0));
        assert!(edge.clone().all(inside), "{c} rayon {rho}");
        let gap = (0..256)
            .map(|k| Complex64::from_polar(1.0, k as f64 * std::f64::consts::TAU / 256.0))
            .map(|w| (w / 2.0 - w * w / 4.0 - c).norm())
            .fold(f64::INFINITY, f64::min);
        best = best.max(rho / gap);
    }
    assert!(best > 0.4, "disques trop petits : {best}");
}

/// Hors de l'ensemble, ou sur un cycle répulsif, rien n'est prouvé.
#[test]
fn nothing_is_proved_outside() {
    let map = MAPS[0];
    // Point de Misiurewicz, racine de bulbe (|λ| = 1), extérieur proche.
    for (x, y) in [(0.0, 1.0), (-2.0, 0.0), (0.25, 0.0), (-0.75, 0.0), (0.2501, 0.0), (-0.7436, 0.1318)] {
        let c = Complex64::new(x, y);
        let one = Tile { map, points: &[Pt::from(c)], cells: &[(0, 0)], errors: &[], cap: 50_000, hints: &[] };
        assert_eq!(one.prove(), vec![None], "{c}");
        assert_eq!(one.prove_each(), vec![None], "{c}");
    }
}

/// Reste de `(z + h + r)^d` au premier ordre, contre le calcul direct.
#[test]
fn orders_bound_the_expansion() {
    let mut r = rng(11);
    for map in MAPS {
        for _ in 0..2000 {
            let (m, t) = (r() * 2.0, r() * 0.5);
            let d = map.degree as i32;
            let (slope, rest) = map.orders(m, t);
            assert!((slope - d as f64 * m.powi(d - 1)).abs() < 1e-12 * (1.0 + slope));
            let direct = (m + t).powi(d) - m.powi(d) - slope * t;
            assert!((rest - direct).abs() < 1e-11 * (1.0 + direct), "{map:?} {m} {t}");
        }
    }
}

/// Rendu : comptes identiques avec et sans preuve, lots incomplets compris.
#[test]
fn settled_counts_match_plain_iteration() {
    use crate::fractal::bytecode::{compile_formula, interp_batch::iterate_bytecode_f64_batch};
    let phase = compile_formula(crate::fractal::FractalType::Mandelbrot, 2.0).unwrap().phases;
    let run = |points: &[Complex64], _: &[f64], cap: u32| {
        let (mut it, mut z) = (vec![0; points.len()], vec![Complex64::new(0.0, 0.0); points.len()]);
        let zero = Complex64::new(0.0, 0.0);
        iterate_bytecode_f64_batch(&phase, points, zero, false, cap, 25.0, &mut it, &mut z);
        it.into_iter().zip(z).map(|(it, z)| (it, z, false)).collect::<Vec<_>>()
    };
    let mut saved = 0;
    for (x, y, span) in [(-0.5, 0.0, 3.0), (-0.7436, 0.1318, 0.01), (-1.25, 0.02, 0.04), (0.2501, 0.0, 0.004)] {
        let (mut points, mut cells) = tile(Complex64::new(x, y), span, 48);
        // Trous d'une image réutilisée en partie.
        let keep: Vec<bool> = (0..points.len()).map(|k| k % 7 != 3).collect();
        let mut k = keep.iter();
        points.retain(|_| *k.next().unwrap());
        let mut k = keep.iter();
        cells.retain(|_| *k.next().unwrap());
        for cap in [600, 20_000] {
            let plain = run(&points, &[], cap);
            let done = settle(MAPS[0], &points, &cells, &[], cap, run);
            assert_eq!(plain.len(), done.len());
            for (a, b) in plain.iter().zip(&done) {
                assert_eq!(a.0, b.0);
                if a.0 < cap {
                    assert_eq!((a.1.re.to_bits(), a.1.im.to_bits()), (b.1.re.to_bits(), b.1.im.to_bits()));
                }
            }
            saved += plain.iter().zip(&done).filter(|(a, b)| a.1 != b.1).count();
        }
    }
    assert!(saved > 1000, "{saved}");
}
