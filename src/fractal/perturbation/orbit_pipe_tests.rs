use super::super::orbit_fixed::{bits_of, digits, rounded};
use super::*;
use rug::Float;

fn exact(z: &mut Complex, c: &Complex) {
    z.square_mut();
    *z += c;
}

/// `|a − b|` en puissance de 2.
fn gap(a: &Complex, b: &Complex) -> i64 {
    let p = b.prec().0;
    let d = Complex::with_val(p, a - b);
    let e = |x: &Float| x.get_exp().map_or(i64::MIN, |e| e as i64);
    e(d.real()).max(e(d.imag()))
}

/// Un pas, à toutes les largeurs : l'erreur reste sous `2^-(bits+8)`, et les
/// points lus sont les arrondis du vrai `z`.
#[test]
fn fixed_steps_stay_within_the_stated_error() {
    if !super::super::orbit_fixed::supported() { return; }
    for n in (7..=40).chain([53, 64, 90, 108, 150, 260, 420]) {
        let wide = 49 * n as u32 * 2 + 300;
        for (k, (re, im)) in [("-0.7436438870371587", "0.1318259042053119"), ("-1.9999999", "1e-40"), ("0.2", "-0.02"), ("-0.1", "-0.75")].iter().enumerate() {
            let c = Complex::with_val(wide, (Float::parse(re).unwrap(), Float::parse(im).unwrap())) * (1.0 - 1e-9);
            let mut pipe = Pipe::new(&c, false, 1, 1 + n % MAX_STAGES);
            // Départ quelconque, à chiffres pleins.
            let mut z = Complex::new(wide);
            for _ in 0..11 + k {
                exact(&mut z, &c);
            }
            for _ in 0..3 {
                let from = z.clone();
                let mut points = Vec::new();
                let (done, _) = pipe.run(&mut z, n, 1 + (n + k) % 4, 49 * n as u32 + 64, 12, false, |p, _| {
                    points.push(*p);
                    Next::Go
                });
                // Erreur de chaque pas amplifiée par les suivants : au plus 4^12.
                let mut want = Complex::with_val(49 * n as u32 * 3, &from);
                for j in 0..done {
                    exact(&mut want, &c);
                    let Some(p) = points.get(j) else { break };
                    for (got, v) in [(p.re, want.real()), (p.im, want.imag())] {
                        let m = Float::with_val(300, v >> got.e);
                        assert!((m.to_f64() - got.m).abs() < 1e-15 && got.m.abs() >= 0.5 && got.m.abs() < 1.0, "n={n} pas {j} {got:?} {m}");
                        let lo = Float::with_val(300, m - got.m).to_f64();
                        assert!((lo - got.lo).abs() <= 1e-31, "n={n} pas {j} {lo:e} {:e}", got.lo);
                    }
                }
                assert!(done == 12);
                let bits = bits_of(n, 0);
                assert!(gap(&z, &want) <= -(bits + 8) + 26, "n={n} c={k} : 2^{} pour {bits} bits", gap(&z, &want));
                assert_eq!(digits(bits, 0), rounded(n));
            }
        }
    }
}

/// L'orbite ne dépend pas du nombre de fils, tronçons et arrêts compris, et suit
/// une orbite à précision double.
#[test]
fn pipeline_matches_one_thread_and_the_exact_orbit() {
    if !super::super::orbit_fixed::supported() { return; }
    for (n, re, im, steps) in [
        (19usize, "-0.743643887037158704752191506114774", "0.131825904205311970493132056385139", 3000usize),
        (55, "-1.9", "0", 400),
        (71, "-1.7548776662466927", "0", 2500),
        (107, "-0.1010963684562", "0.7562865108914", 2500),
    ] {
        let c = Complex::with_val(49 * n as u32, (Float::parse(re).unwrap(), Float::parse(im).unwrap()));
        let real = c.imag().is_zero();
        let run = |cores: usize| {
            let mut pipe = Pipe::new(&c, real, cores, MAX_STAGES);
            let mut z = Complex::new(49 * n as u32);
            let (mut all, mut ends, mut at) = (Vec::new(), Vec::new(), 0);
            while at < steps {
                let mut count = 0;
                let (done, stored) = pipe.run(&mut z, n, 1 + ends.len() % 4, 49 * n as u32, (steps - at).min(700), false, |p, last| {
                    count += 1;
                    all.push((p.re, p.im));
                    // Arrêts demandés par le lecteur, en plein élan des étages.
                    if last || count == 333 { Next::Stop } else { Next::Go }
                });
                assert!(done > 0);
                assert_eq!(count, done - !stored as usize);
                if !stored {
                    all.push(Default::default());
                }
                at += done;
                ends.push((at, z.clone()));
            }
            (all, ends)
        };
        let (points, ends) = run(1);
        for cores in [2, 3, 5, 8, 8] {
            let (p, e) = run(cores);
            assert!(p == points, "n={n} : points, {cores} fils");
            assert!(e == ends, "n={n} : z, {cores} fils");
        }
        // Contre la précision double : pas pire que l'amplification suivie.
        let wide = 128 * n as u32;
        let (mut z, mut at, mut lost) = (Complex::new(wide), 0, 0.0f64);
        let c = Complex::with_val(wide, &c);
        for (end, got) in ends {
            while at < end {
                lost = (lost + (4.0 * z.real().to_f64().hypot(z.imag().to_f64()).powi(2)).max(1e-300).log2() / 2.0).max(0.0);
                exact(&mut z, &c);
                at += 1;
            }
            let worst = lost as i64 + 14 - bits_of(n, 0);
            assert!(gap(&got, &z) <= worst, "n={n} pas {at} : 2^{} contre 2^{worst}", gap(&got, &z));
        }
    }
}

/// Fils endormis puis rappelés, moteur lâché à tout moment : pas de blocage.
#[test]
fn sleeping_helpers_come_back() {
    if !super::super::orbit_fixed::supported() { return; }
    let c = Complex::with_val(4000, (-0.1, 0.65));
    for round in 0..20 {
        let mut pipe = Pipe::new(&c, false, 8, MAX_STAGES);
        let mut z = Complex::new(4000);
        for i in 0..4 {
            pipe.run(&mut z, 64, 1, 4000, 900, false, |_, _| Next::Go);
            if i % 2 == round % 2 {
                std::thread::sleep(std::time::Duration::from_millis(round as u64 % 5));
            }
        }
    }
}

/// Prix d'un pas selon la largeur, le nombre de fils et la longueur des tronçons.
#[test]
#[ignore]
fn bench_pipeline() {
    if !super::super::orbit_fixed::supported() { return; }
    for n in [7usize, 19, 27, 39, 51, 63, 79, 111, 151, 259, 369] {
        let bits = 49 * n as u32;
        let c = Complex::with_val(bits, (Float::parse("-0.1010963684562123123213218768761").unwrap(), Float::parse("0.6562865108914").unwrap())) / 1.0000001f64;
        for guard in [1usize, 2] {
            let mut line = String::new();
            for (cores, limit) in [(1, 1024), (4, 1024), (8, 1024), (8, 160), (8, 40)] {
                let mut pipe = Pipe::new(&c, false, cores, cores.min(MAX_STAGES));
                let mut z = Complex::new(bits);
                let count = (60_000_000 / n / n).clamp(1024, 300_000);
                for _ in 0..40 {
                    pipe.run(&mut z, n, guard, bits, limit, false, |_, _| Next::Go);
                }
                let t = std::time::Instant::now();
                let mut at = 0;
                while at < count {
                    at += pipe.run(&mut z, n, guard, bits, limit, false, |_, _| Next::Go).0;
                }
                line += &format!(" {:6.0}", t.elapsed().as_nanos() as f64 / at as f64);
            }
            println!("n={n:4} guard={guard} fils×pas 1×1024 4×1024 8×1024 8×160 8×40 :{line} | {:?}", super::super::orbit_fixed::cuts(n, guard, MAX_STAGES));
        }
    }
}

/// Un fil sans travail sur le tronçon court peut être rappelé dès le suivant.
#[test]
fn changing_stage_counts_match_one_thread() {
    if !super::super::orbit_fixed::supported() {
        return;
    }
    let c = Complex::with_val(6000, (-0.1, 0.2));
    let mut serial = Pipe::new(&c, false, 1, MAX_STAGES);
    let mut parallel = Pipe::new(&c, false, MAX_STAGES + 1, MAX_STAGES);
    parallel.start();
    let mut a = Complex::new(6000);
    let mut b = a.clone();
    for n in [19, 111, 39, 79].into_iter().cycle().take(400) {
        let run = |pipe: &mut Pipe, z: &mut Complex| {
            pipe.run(z, n, 1, 49 * n as u32, 4, false, |_, _| Next::Go)
        };
        assert_eq!(run(&mut serial, &mut a), run(&mut parallel, &mut b));
        assert_eq!(a, b);
    }
}

#[test]
#[cfg(panic = "unwind")]
fn reader_panic_stops_helpers_before_releasing_plan() {
    if !super::super::orbit_fixed::supported() {
        return;
    }
    let c = Complex::with_val(4000, (-0.1, 0.2));
    let mut pipe = Pipe::new(&c, false, 8, MAX_STAGES);
    let mut z = Complex::new(4000);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pipe.run(&mut z, 79, 1, 4000, 2000, false, |_, _| panic!("reader"));
    }));
    assert!(result.is_err());
    assert!(pipe.helpers.is_empty());
}
