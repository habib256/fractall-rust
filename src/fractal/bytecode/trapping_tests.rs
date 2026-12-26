use std::sync::atomic::AtomicBool;

use super::*;
use crate::fractal::bytecode::compile::{compile_formula, compile_hybrid_formula, parse_opcodes_formula};
use crate::fractal::bytecode::direct_fixed::{self as fx, Map};
use crate::fractal::FractalType::*;

fn families() -> Vec<(&'static str, Vec<Phase>)> {
    let one = |ty| compile_formula(ty, 2.0).unwrap().phases;
    vec![
        ("Buffalo", one(Buffalo)),
        ("Burning Ship", one(BurningShip)),
        ("Celtic", one(Celtic)),
        ("Perp. BS", one(PerpendicularBurningShip)),
        ("[M, BS]", compile_hybrid_formula(&[Mandelbrot, BurningShip], 2.0).unwrap().phases),
        ("cube", parse_opcodes_formula("absx store sqr mul add").unwrap().phases),
        ("tournée", parse_opcodes_formula("absy sqr rot{30} add").unwrap().phases),
    ]
}

/// Bruit reproductible dans [0, 1[.
fn noise(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}

/// L'image d'un rectangle contient celle de chacun de ses points.
#[test]
fn image_encloses_every_point() {
    let mut s = 7;
    for (name, phases) in families() {
        for phase in &phases {
            for _ in 0..2000 {
                let mut iv = |w: f64| {
                    let (a, b) = (4.0 * noise(&mut s) - 2.0, w * noise(&mut s));
                    Iv(a, a + b)
                };
                let (z, c) = (Rect { x: iv(0.3), y: iv(0.3) }, Rect { x: iv(0.01), y: iv(0.01) });
                let r = image(phase, z, c);
                for _ in 0..20 {
                    let mut pick = |v: Iv| {
                        let t = v.0 + (v.1 - v.0) * noise(&mut s);
                        Iv(t, t)
                    };
                    let p = image(phase, Rect { x: pick(z.x), y: pick(z.y) }, Rect { x: pick(c.x), y: pick(c.y) });
                    let inside = |a: Iv, b: Iv| a.0 >= b.0 - SLACK && a.1 <= b.1 + SLACK;
                    assert!(inside(p.x, r.x) && inside(p.y, r.y), "{name} : {p:?} hors de {r:?}");
                }
            }
        }
    }
}

/// Aucun pixel déclaré borné ne s'évade, jugé à la précision que son orbite
/// exige ; et la preuve sert : la plupart des orbites bornées la reçoivent.
#[test]
fn proved_orbits_never_escape() {
    let cancel = AtomicBool::new(false);
    let cap = 1500;
    for (name, phases) in families() {
        for julia in [false, true] {
            let other = if julia { (-1.25, 0.05) } else { (0.0, 0.0) };
            let (w, h) = (56u32, 40u32);
            let all: Vec<Candidate> = (0..w * h)
                .map(|p| (p % w, p / w))
                .map(|at| Candidate { at, point: (at.0 as f64 * 0.0713 - 2.3, at.1 as f64 * 0.0923 - 1.8) })
                .collect();
            let search = Search { phases: &phases, julia, other, bailout: 25.0, pixel_ns: 3e6, cancel: &cancel };
            let mut proved = search.prove(all.clone());
            proved.sort_by_key(|p| (p.at.1, p.at.0));
            let digits = |v: (f64, f64)| {
                let one = |v: f64| fx::digits_of(&rug::Float::with_val(64, v), 80).unwrap();
                (one(v.0), one(v.1))
            };
            let judge = |set: &[Candidate], cap: u32| {
                let (points, o): (Vec<_>, _) = (set.iter().map(|p| digits(p.point)).collect(), digits(other));
                let at = |k: usize| (&points[k].0[..], &points[k].1[..]);
                fx::iterate_wide(Map::Phases(&phases), 80, set.len(), &at, (&o.0, &o.1), julia, cap, 25.0, &cancel)
            };
            for (p, r) in proved.iter().zip(judge(&proved, cap)) {
                assert!(r.reliable && r.iteration == cap, "{name} julia={julia} {p:?} : évadé au pas {}", r.iteration);
            }
            let bounded = judge(&all, 400).iter().filter(|r| r.reliable && r.iteration == 400).count();
            println!("{name} julia={julia} : {} prouvés sur {bounded} bornés", proved.len());
            if !julia {
                assert!(2 * proved.len() > bounded && bounded > 50, "{name} : {} sur {bounded}", proved.len());
            }
        }
    }
}

/// Un petit rayon d'évasion : rester dans le carré ne suffit plus, il faut
/// rester dans le cercle. Et sans pliage la recherche ne s'applique pas.
#[test]
fn trapped_set_must_lie_inside_the_escape_circle() {
    let phases = compile_formula(Buffalo, 2.0).unwrap().phases;
    let mut grid = Grid::default();
    let at = |x: f64, y: f64| Rect { x: Iv(x, x), y: Iv(y, y) };
    let mut proved = 0;
    for k in 0..200 {
        let c = at(-1.6 + 0.013 * (k % 20) as f64, -0.9 + 0.09 * (k / 20) as f64);
        if !grid.trapped(&phases, at(0.0, 0.0), c, 25.0, 256, &mut usize::MAX.clone()) {
            continue;
        }
        proved += 1;
        let (mut z, mut far) = (at(0.0, 0.0), 0.0f64);
        for _ in 0..200 {
            z = image(&phases[0], at(z.x.0, z.y.0), c);
            far = far.max(z.x.0.hypot(z.y.0));
        }
        let shorter = 0.99 * far;
        assert!(!grid.trapped(&phases, at(0.0, 0.0), c, shorter, 256, &mut usize::MAX.clone()), "l'orbite passe par |z| = {far}");
    }
    assert!(proved > 20, "{proved}");
    assert!(!supported(&compile_formula(Mandelbrot, 2.0).unwrap().phases));
}

/// Même réponse quel que soit le nombre de fils.
#[test]
fn proof_does_not_depend_on_threads() {
    let cancel = AtomicBool::new(false);
    let phases = compile_formula(BurningShip, 2.0).unwrap().phases;
    let all: Vec<Candidate> = (0..64 * 48u32)
        .map(|p| Candidate { at: (p % 64, p / 64), point: ((p % 64) as f64 / 20.0 - 2.2, (p / 64) as f64 / 20.0 - 1.4) })
        .collect();
    let search = Search { phases: &phases, julia: false, other: (0.0, 0.0), bailout: 25.0, pixel_ns: 1e6, cancel: &cancel };
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| search.prove(all.clone())).iter().map(|p| p.at).collect::<Vec<_>>()
    };
    let a = run(1);
    assert!(a.len() > 100);
    assert_eq!(a, run(6));
}
