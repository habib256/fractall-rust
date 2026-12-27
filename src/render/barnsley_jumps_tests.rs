use super::*;
use crate::fractal::default_params_for_type;
use crate::fractal::perturbation::long_stages::long_stages_by_width;

/// Chiffres signés et sommes sans retenue : aller-retour exact, signes et
/// chiffres extrêmes compris.
#[test]
fn digits_and_sums_rebuild_the_integer() {
    let mut words = Vec::new();
    let mut cases: Vec<Integer> = [0i64, 1, -1, 1 << 28, -(1 << 28), (1 << 28) - 1, 1 << 29, -(1 << 29)]
        .map(Integer::from)
        .to_vec();
    let mut v = Integer::from(0x9e37_79b9_7f4a_7c15u64);
    for k in 0..200u32 {
        v = v * 0x5851_f42d_4c95_7f2du64 + k;
        v.keep_bits_mut(190);
        cases.push(v.clone());
        cases.push(-v.clone());
        cases.push((Integer::from(1) << (k % 180)) - 1);
        cases.push(-(Integer::from(1) << (k % 180)));
    }
    let mut total = Integer::new();
    let mut sums = vec![0i64; 7];
    for (k, v) in cases.iter().enumerate() {
        let mut d = vec![0i32; 7];
        to_digits(v, &mut d, &mut words);
        let mut back = Integer::new();
        from_sums(&mut d.iter().map(|&d| d as i64).collect::<Vec<_>>(), &mut back, &mut words);
        assert_eq!(&back, v);
        accumulate(&mut sums, &d, k % 3 == 0);
        if k % 3 == 0 {
            total -= v;
        } else {
            total += v;
        }
        from_sums(&mut sums.clone(), &mut back, &mut words);
        assert_eq!(back, total, "somme {k}");
    }
}

fn view(ft: FractalType, cx: f64, cy: f64, zoom: f64, n: u32) -> FractalParams {
    let mut p = default_params_for_type(ft, 41, 25);
    (p.center_x, p.center_y) = (cx, cy);
    (p.span_x, p.span_y) = (4.0 / zoom * 41.0 / 25.0, 4.0 / zoom);
    p.iteration_max = n;
    p
}

/// Les sauts rendent les comptes de la virgule fixe pas à pas, partout où les
/// deux garantissent, et garantissent tous les pixels.
#[test]
fn jumps_match_the_step_by_step_stage() {
    let cancel = AtomicBool::new(false);
    let views = [
        view(FractalType::BarnsleyMandelbrot, -0.1156768798828125, -1.3585296630859376, 2730.0, 1500),
        view(FractalType::BarnsleyMandelbrot, 0.0, 0.0, 1.0, 1000),
        view(FractalType::BarnsleyJulia, -0.50238037109375, -1.9626342773437502, 2048.0, 800),
        view(FractalType::BarnsleyJulia, 0.0, 0.0, 1.0, 400),
    ];
    for p in &views {
        let all: Vec<usize> = (0..p.width as usize * p.height as usize).collect();
        let (jumps, left) = correct(p, all.clone(), 0, &cancel);
        assert!(left.is_empty(), "{:?} : {} pixels laissés", p.fractal_type, left.len());
        let (steps, _) = long_stages_by_width(p, all.clone(), &cancel);
        assert!(steps.len() * 100 >= all.len() * 99);
        let mut by_step = vec![None; all.len()];
        for (i, n, z) in steps {
            by_step[i] = Some((n, z));
        }
        let mut counts = std::collections::HashSet::new();
        for (i, n, z) in jumps {
            counts.insert(n);
            let Some((m, w)) = by_step[i] else { continue };
            assert_eq!(n, m, "{:?} pixel {i}", p.fractal_type);
            if n < p.iteration_max {
                assert!((z - w).norm() <= 0.02 * w.norm(), "{:?} pixel {i} : {z} / {w}", p.fractal_type);
            }
        }
        assert!(counts.len() >= 10, "vue sans structure : {}", counts.len());
    }
}

/// Des dizaines de milliers de bits : l'erreur, suivie en f64, ne doit pas
/// déborder entre deux descentes de précision (pixels refusés à tort).
#[test]
fn very_long_orbits_match_plain_gmp() {
    let p = view(FractalType::BarnsleyMandelbrot, -0.1156768798828125, -1.3585296630859376, 5.0, 40_000);
    let some: Vec<usize> = (0..1025).step_by(13).collect();
    let (jumps, left) = correct(&p, some, 0, &AtomicBool::new(false));
    assert!(left.is_empty(), "{} pixels laissés", left.len());
    let (cx, cy) = center(&p, 52_000);
    let dc = DcGmpContext::new(&p, 52_000);
    let mut late: Vec<_> = jumps.into_iter().filter(|r| r.1 > 20_000).collect();
    late.sort_unstable_by_key(|r| r.1);
    late.truncate(3);
    assert_eq!(late.len(), 3);
    late.par_iter().for_each(|&(i, n, _)| {
        let c = direct_point(&p, &cx, &cy, &dc, i, p.width as usize);
        let (mut x, mut y) = c.clone();
        let mut m = 0;
        while m < p.iteration_max && x.to_f64().hypot(y.to_f64()) <= p.bailout {
            if x.is_sign_positive() || x.is_zero() {
                x -= 1;
            } else {
                x += 1;
            }
            let re = Float::with_val(52_000, &x * &c.0 - &y * &c.1);
            y = Float::with_val(52_000, &x * &c.1 + &y * &c.0);
            x = re;
            m += 1;
        }
        assert_eq!(n, m, "pixel {i}");
    });
}
