//! Tests de `direct_fixed`.

use super::*;
use crate::fractal::bytecode::compile_formula;
use crate::fractal::FractalType;
use rug::Float;

static NEVER: AtomicBool = AtomicBool::new(false);

fn value(d: &[i64]) -> Float {
    let mut v = rug::Integer::new();
    for &x in d.iter().rev() {
        v <<= B;
        v += x;
    }
    Float::with_val(16384, v) >> frac_bits(d.len())
}

fn lane<const N: usize>(a: &[Row; N], l: usize) -> [i64; N] {
    std::array::from_fn(|i| a[i][l])
}

/// Chaque opération contre GMP exact : erreur sous la borne comptée, chiffres
/// normalisés ; opérandes aléatoires, minuscules, et à chiffres extrêmes.
fn check_ops<const N: usize>() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let half = 1i64 << (B - 1);
    let mut worst = 0.0f64;
    // En unités (`ulp` est nulle au-delà de 38 chiffres).
    let units = |v: Float| Float::with_val(64, v << frac_bits(N)).to_f64();
    for t in 0..if N > 36 { 84 } else { 1500 } {
        let mut gen = || -> [Row; N] {
            let mut a = [[0i64; 8]; N];
            for l in 0..8 {
                let words = if t % 4 == 0 { 1 + next() as usize % N } else { N };
                for r in a.iter_mut().take(words) {
                    r[l] = match t % 7 {
                        0 => half,
                        1 => -half,
                        _ => (next() % (1 << B)) as i64 - half,
                    };
                }
                a[N - 1][l] = if words < N { 0 } else { next() as i64 % 700 };
            }
            a
        };
        let (a, b) = (gen(), gen());
        let (mut x, mut y, mut s, mut m) = (a, b, a, a);
        // z² + (b, a) : `c` entre dans la chaîne de retenues du carré.
        sqr_step(&mut x, &mut y, (&b, &a), 0, &mut Work::new());
        add_step(&mut s, &b, 0);
        abs_step(&mut m, 0);
        let h = head(&a);
        for l in 0..8 {
            let (va, vb) = (value(&lane(&a, l)), value(&lane(&b, l)));
            let re = Float::with_val(16384, va.square_ref()) - Float::with_val(16384, vb.square_ref()) + &vb;
            let im = Float::with_val(16384, &va * &vb) * 2u32 + &va;
            let er = units(value(&lane(&x, l)) - re);
            let ei = units(value(&lane(&y, l)) - im);
            worst = worst.max(er.hypot(ei));
            assert_eq!(value(&lane(&s, l)), Float::with_val(16384, &va + &vb), "N={N} somme");
            assert_eq!(value(&lane(&m, l)), va.clone().abs(), "N={N} module");
            let f = va.to_f64();
            assert!((h[l] - f).abs() <= TAIL + f.abs() * 2.3e-16, "N={N} tête {} {f}", h[l]);
            for i in 0..N - 1 {
                assert!(x[i][l].abs() <= half && y[i][l].abs() <= half && s[i][l].abs() <= half);
            }
            let d = digits::<N>(&va).unwrap();
            assert_eq!(value(&d), va, "N={N} conversion");
        }
    }
    println!("N={N} : erreur max {worst:.2} ulp par carré, comptée {}", step_ulps(N));
    assert!(worst + 1.5 < step_ulps(N), "N={N} : {worst}");
}

#[test]
fn fixed_ops_match_gmp_within_bounds() {
    check_ops::<5>();
    check_ops::<9>();
    check_ops::<18>();
    check_ops::<36>();
    check_ops::<100>();
    check_ops::<WIDEST>();
}

/// Mandelbrot-like, tous les points depuis le départ.
fn job_of<'a, const N: usize>(
    phase: &'a [Phase],
    pts: &'a [([i64; N], [i64; N])],
    point: PointOf<'a, 'a>,
    zero: &'a ([i64; N], [i64; N]),
    iteration_max: u32,
    next: usize,
) -> Job<'a, 'a> {
    let other = (&zero.0[..], &zero.1[..]);
    Job { map: Map::Phases(phase), len: pts.len(), point, other, julia: false, iteration_max, bailout: 25.0, resume: None, next }
}

/// Un palier de la descente (`lo` premiers chiffres ignorés) fait le calcul
/// d'un nombre plus court, au chiffre près.
#[test]
fn short_steps_equal_the_shorter_kernel() {
    let mut state = 0x1234_5678_9ABC_DEFFu64;
    let mut gen = |top: bool| -> Row {
        std::array::from_fn(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if top { state as i64 % 20 } else { (state % (1 << B)) as i64 - (1 << (B - 1)) }
        })
    };
    const LO: usize = 16;
    for _ in 0..200 {
        let short: [[Row; 20]; 4] = std::array::from_fn(|_| std::array::from_fn(|i| gen(i == 19)));
        let long = short.map(|a| -> [Row; 36] { std::array::from_fn(|i| if i < LO { [0; 8] } else { a[i - LO] }) });
        let run = |[mut x, mut y, u, v]: [[Row; 20]; 4]| {
            sqr_step(&mut x, &mut y, (&u, &v), 0, &mut Work::new());
            add_step(&mut x, &u, 0);
            mul_step(&mut x, &mut y, &u, &v, 0);
            (x, y)
        };
        let run_long = |[mut x, mut y, u, v]: [[Row; 36]; 4]| {
            sqr_step(&mut x, &mut y, (&u, &v), LO, &mut Work::new());
            add_step(&mut x, &u, LO);
            mul_step(&mut x, &mut y, &u, &v, LO);
            (x, y)
        };
        let ((x, y), (lx, ly)) = (run(short), run_long(long));
        assert_eq!((&x[..], &y[..]), (&lx[LO..], &ly[LO..]));

    }
}

fn dig<const N: usize>(p: &(Float, Float)) -> ([i64; N], [i64; N]) {
    (digits(&p.0).unwrap(), digits(&p.1).unwrap())
}

/// Tout pixel déclaré fiable a le compte d'un GMP pur à 2048 bits, sur les
/// vues d'accueil des familles quadratiques (Mandelbrot-like et Julia) ; un
/// étage plus précis n'en perd aucun ; l'étage court en refuse.
#[test]
fn reliable_fixed_pixels_match_high_precision_gmp() {
    use crate::fractal::gmp::{complex_from_xy, iterate_formula_mpc, MpcParams};
    use FractalType::*;
    let n = 1500;
    let mut cases: Vec<(FractalType, f64, Option<&str>)> = [
        (Mandelbrot, 2.0), (Tricorn, 2.0), (BurningShip, 2.0), (Buffalo, 2.0), (Celtic, 2.0),
        (PerpendicularBurningShip, 2.0), (Julia, 2.0), (BuffaloJulia, 2.0), (BurningShipJulia, 2.0),
        (Multibrot, 3.0), (Multibrot, 4.0), (Multibrot, 5.0),
    ]
    .map(|(ft, power)| (ft, power, None))
    .to_vec();
    // Plusieurs phases et rotations.
    for text in ["sqr add absx absy sqr add", "sqr rot{30} add", "sqr add sqr rot{20} add store sqr mul add"] {
        cases.push((Mandelbrot, 2.0, Some(text)));
    }
    for (ft, power, opcodes) in cases {
        let julia = crate::fractal::bytecode::Formula::is_julia_for(ft);
        let mut p = crate::fractal::default_params_for_type(ft, 8, 8);
        p.engine.precision_bits = 2048;
        p.iteration_max = n;
        p.formula.multibrot_power = power;
        let g = MpcParams::from_params(&p);
        let formula = match opcodes {
            Some(text) => crate::fractal::bytecode::parse_opcodes_formula(text).unwrap(),
            None => compile_formula(ft, power).unwrap(),
        };
        let phase = &formula.phases;
        // Points non dyadiques (÷3), sans quoi l'orbite serait exacte.
        let third = |v: f64| Float::with_val(2048, Float::with_val(2048, v) / 3u32) * 3u32;
        let pts: Vec<(Float, Float)> = (0..600u32)
            .map(|k| {
                let (u, v) = ((k as f64 * 0.754_877_666_246_692_7).fract(), (k as f64 * 0.569_840_290_998_053_2).fract());
                (third(-1.9 + 2.3 * u), third(-1.2 + 2.4 * v))
            })
            .collect();
        let seed = (Float::with_val(64, p.seed.re), Float::with_val(64, p.seed.im));
        fn go<const N: usize>(
            phase: &[Phase],
            pts: &[(Float, Float)],
            seed: &(Float, Float),
            julia: bool,
            n: u32,
        ) -> Vec<DirectDdResult> {
            let d: Vec<_> = pts.iter().map(dig::<N>).collect();
            iterate(phase, &d, dig(seed), julia, n, 25.0, &NEVER)
        }
        let runs = [
            go::<5>(phase, &pts, &seed, julia, n),
            go::<9>(phase, &pts, &seed, julia, n),
            go::<18>(phase, &pts, &seed, julia, n),
            go::<36>(phase, &pts, &seed, julia, n),
        ];
        let mut ok = [0; 4];
        for (k, (cx, cy)) in pts.into_iter().enumerate() {
            let (it, z) = iterate_formula_mpc(&g, &formula, &complex_from_xy(2048, cx, cy));
            for (s, run) in runs.iter().enumerate() {
                let r = run[k];
                if r.reliable {
                    ok[s] += 1;
                    assert_eq!(r.iteration, it, "{ft:?} k={k} étage {s}");
                    if it < n {
                        assert!((r.z.re - z.real().to_f64()).abs() < 0.02 * r.z.norm(), "{ft:?} k={k}");
                    }
                } else {
                    assert!(s == 0 || !runs[s - 1][k].reliable, "{ft:?} k={k} : perdu par l'étage {s}");
                }
            }
        }
        println!("{ft:?} {power} {opcodes:?} : garantis {ok:?} / 600");
        assert!(ok[0] > 250 && ok[1] >= ok[0] && ok[3] > 520, "{ft:?} {ok:?}");
    }
}

/// Voies AVX2 et voies portables : mêmes entiers, donc mêmes sorties au bit
/// près (comptes, z final, drapeau), étages court et long.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_fixed_lanes_match_portable_lanes() {
    if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
        return;
    }
    fn check<const N: usize>(ft: FractalType, next: usize) {
        let phase = compile_formula(ft, 2.0).unwrap().phases;
        let pts: Vec<_> = (0..200u32)
            .map(|k| {
                let u = (k as f64 * 0.754_877_666_246_692_7).fract();
                let v = (k as f64 * 0.569_840_290_998_053_2).fract();
                dig::<N>(&(Float::with_val(64, -1.9 + 2.3 * u), Float::with_val(64, -1.2 + 2.4 * v)))
            })
            .collect();
        let zero = ([0; N], [0; N]);
        let point = |k: usize| (&pts[k].0[..], &pts[k].1[..]);
        let sorted = |mut v: Vec<(usize, DirectDdResult)>| {
            v.sort_by_key(|r| r.0);
            v
        };
        let job = job_of(&phase, &pts, &point, &zero, 800, next);
        let (a, left_a) = drive::<N, false, Row>(&job, &Queue::new(&NEVER), 0);
        let a = sorted(a);
        // SAFETY : `avx2` et `fma` viennent d'être détectés.
        let (b, left_b) = unsafe { drive_avx2::<N, false>(&job, &Queue::new(&NEVER), 0) };
        assert_eq!(a, sorted(b), "{ft:?} N={N}");
        // Orbites suspendues au palier : mêmes chiffres, puis même suite.
        assert_eq!((&left_a.meta, &left_a.digits), (&left_b.meta, &left_b.digits), "{ft:?} N={N}");
        assert!(next == 0 || left_a.meta.len() > 10, "{ft:?} N={N} : {} suspendues", left_a.meta.len());
        if next > UNROLLED {
            let job = job.on(left_a.meta.len(), &point, Some(&left_a), 0);
            let (a, _) = drive::<N, false, Row>(&job, &Queue::new(&NEVER), N - next);
            // SAFETY : idem.
            let (b, _) = unsafe { drive_avx2::<N, false>(&job, &Queue::new(&NEVER), N - next) };
            assert_eq!(sorted(a), sorted(b), "{ft:?} N={N} palier {next}");
        }
        assert!(a.iter().any(|r| r.1.reliable && r.1.iteration < 800));
    }
    check::<9>(FractalType::Buffalo, 0);
    check::<18>(FractalType::Tricorn, 0);
    check::<18>(FractalType::Buffalo, 13);
    check::<36>(FractalType::BurningShip, 0);
    check::<36>(FractalType::Buffalo, 28);
}

/// Le carré déroulé rend les colonnes du carré à taille variable, à toutes les
/// tailles déroulées et de part et d'autre.
#[test]
fn unrolled_square_equals_the_loop() {
    fn one<const N: usize>() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(N as u64);
        for _ in 0..20 {
            let a: [[i64; 4]; N] = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (s >> 35) as i64 - (1 << 28)
                })
            });
            let (mut u, mut v) = ([[0i64; 4]; WIDEST + 1], [[0i64; 4]; WIDEST + 1]);
            square_unrolled(&a, &mut u);
            square_columns(&a, &mut v[..=N]);
            assert_eq!(u, v, "{N} chiffres");
        }
    }
    macro_rules! all { ($($n:literal)*) => { $(one::<$n>();)* } }
    all!(12 13 14 15 16 17 18 19 20 21 22 24 28 32 36 43 44 50 54 59 66 69 79 80);
}

/// Coût par itération (`--ignored --nocapture`).
#[test]
#[ignore]
fn bench_fixed() {
    let phase = compile_formula(FractalType::Mandelbrot, 2.0).unwrap().phases;
    let fold = compile_formula(FractalType::Buffalo, 2.0).unwrap().phases;
    fn run<const N: usize>(phase: &[Phase]) {
        let c = (Float::with_val(8000, -0.12) / 3u32 * 3u32, Float::with_val(8000, 0.1));
        let pts = vec![dig::<N>(&c); 8];
        let zero = ([0; N], [0; N]);
        let t = std::time::Instant::now();
        let point = |k: usize| (&pts[k].0[..], &pts[k].1[..]);
        let (r, _) = worker::<N, false>(&job_of(phase, &pts, &point, &zero, 40_000_000 / (N * N) as u32, 0), &Queue::new(&NEVER), 0);
        let its: u64 = r.iter().map(|r| r.1.iteration as u64).sum();
        println!("{} b : {:.1} ns/it", frac_bits(N), t.elapsed().as_secs_f64() * 1e9 / its as f64);
    }
    run::<5>(&phase);
    run::<7>(&phase);
    run::<9>(&phase);
    run::<12>(&phase);
    run::<18>(&phase);
    run::<36>(&phase);
    run::<54>(&phase);
    run::<43>(&phase);
    run::<80>(&phase);
    run::<160>(&phase);
    run::<WIDEST>(&phase);
    println!("Buffalo :");
    run::<18>(&fold);
}
