//! Verrous des étages en voies (`scalar_lanes`).

use super::*;

const P: u32 = 512;

fn lane_float<N: SinNum<L>, const L: usize>(v: &N, l: usize) -> Float
where
    N::Scalar: Send + Sync + 'static,
{
    let mut f = Float::with_val(P, 0);
    for w in v.words(l) {
        f += w;
    }
    f
}

/// Erreurs des fonctions en voies contre MPFR 512 b ≤ borne / 8.
fn check<N, const L: usize>(conv: impl Fn(&Float) -> N::Scalar) -> (f64, f64)
where
    N: SinNum<L>,
    N::Scalar: Send + Sync + 'static,
{
    let (mut ws, mut wh) = (0.0f64, 0.0f64);
    let arg = |i: i32| -> Float {
        let hi = i as f64 * 0.0251 + (i as f64 * 0.37).sin() * 1e-3;
        let mut f = Float::with_val(P, hi);
        f += hi * 1.3e-17 * (i as f64).cos();
        f += hi * 2.1e-34;
        f += hi * 3.7e-51;
        f
    };
    let mut args: Vec<Float> = (-3000..=3000).map(arg).collect();
    for k in [1i32, 7, 8, 16, 31, 32, 63, 64, 127, 128, 400, 4001, 1_000_001] {
        args.push(Float::with_val(P, Float::with_val(P, Constant::Pi) * k / 64u32));
    }
    for ch in args.chunks(L) {
        let mut x = N::splat(conv(&ch[0]));
        for (l, a) in ch.iter().enumerate() {
            x.set_lane(l, conv(a));
        }
        let (s, c, _) = sin_cos::<N, L>(x);
        for l in 0..ch.len() {
            let gx = lane_float::<N, L>(&x, l);
            let bound = N::SIN_ERR * N::U * (1.0 + gx.to_f64().abs());
            for (got, want) in [(&s, Float::with_val(P, gx.sin_ref())), (&c, Float::with_val(P, gx.cos_ref()))] {
                let mut d = lane_float::<N, L>(got, l);
                d -= &want;
                ws = ws.max(d.to_f64().abs() / bound);
            }
        }
        // sinh/cosh : 0,8·x (jusqu'à |y| ≈ 60), petits et grands arguments.
        for f in [0.8, 1e-5, 1e-12, 8.0] {
            let mut y = N::splat(conv(&ch[0]));
            for (l, a) in ch.iter().enumerate() {
                y.set_lane(l, conv(&Float::with_val(P, a * f)));
            }
            let (sh, chh, ok) = sinh_cosh::<N, L>(y);
            for l in 0..ch.len() {
                if !ok[l] {
                    continue;
                }
                let gy = lane_float::<N, L>(&y, l);
                let gch = Float::with_val(P, gy.cosh_ref());
                let bound = N::HYP_ERR * N::U * (1.0 + gy.to_f64().abs()) * gch.to_f64();
                for (got, want) in [(&sh, Float::with_val(P, gy.sinh_ref())), (&chh, gch.clone())] {
                    let mut d = lane_float::<N, L>(got, l);
                    d -= &want;
                    wh = wh.max(d.to_f64().abs() / bound);
                }
            }
        }
    }
    (ws, wh)
}

/// Division en voies : erreur relative < U/4 (le pas Magnet en compte 8U
/// pour tout le quotient).
#[test]
fn lane_div_matches_mpfr() {
    fn worst<N: SinNum<L>, const L: usize>(conv: impl Fn(&Float) -> N::Scalar) -> f64
    where
        N::Scalar: Send + Sync + 'static,
    {
        let mut w = 0.0f64;
        let val = |i: u32, s: f64| -> Float {
            let hi = (i as f64 * 0.731 + s).sin() * 10f64.powi((i % 9) as i32 - 4) + 1e-9;
            let mut f = Float::with_val(P, hi);
            f += hi * 1.7e-17 * (i as f64).cos();
            f += hi * 2.3e-34;
            f += hi * 3.1e-51;
            f
        };
        for i in (1..4000u32).step_by(L) {
            let (mut a, mut b) = (N::splat(conv(&val(i, 0.0))), N::splat(conv(&val(i, 1.0))));
            for l in 0..L {
                a.set_lane(l, conv(&val(i + l as u32, 0.0)));
                b.set_lane(l, conv(&val(i + l as u32 * 3, 2.0)));
            }
            let q = div::<N, L>(a, b);
            for l in 0..L {
                let want = Float::with_val(P, lane_float::<N, L>(&a, l) / lane_float::<N, L>(&b, l));
                let mut d = lane_float::<N, L>(&q, l);
                d -= &want;
                d /= &want;
                w = w.max(d.to_f64().abs() / N::U);
            }
        }
        w
    }
    let t = worst::<TdV<8>, 8>(td_from_gmp);
    eprintln!("division en voies : pire erreur / U : td {t:.4}");
    assert!(t < 0.25, "td {t}");
    let (d, q) = (worst::<DdV<8>, 8>(dd_from_gmp), worst::<QdV<4>, 4>(qd_from_gmp));
    eprintln!("division en voies : pire erreur / U : dd {d:.4}, qd {q:.6}");
    assert!(d < 0.25 && q < 0.25, "dd {d} qd {q}");
}

#[test]
fn sin_lanes_trig_matches_mpfr_within_bounds() {
    let (s, h) = check::<DdV<8>, 8>(dd_from_gmp);
    eprintln!("dd voies : pire erreur / borne sin_cos {s:.5}, sinh_cosh {h:.5}");
    assert!(s < 0.125 && h < 0.125, "dd : {s} {h}");
    let (s, h) = check::<TdV<8>, 8>(td_from_gmp);
    eprintln!("td voies : pire erreur / borne sin_cos {s:.5}, sinh_cosh {h:.5}");
    assert!(s < 0.125 && h < 0.125, "td : {s} {h}");
    let (s, h) = check::<QdV<4>, 4>(qd_from_gmp);
    eprintln!("qd voies : pire erreur / borne sin_cos {s:.5}, sinh_cosh {h:.5}");
    assert!(s < 0.125 && h < 0.125, "qd : {s} {h}");
}

/// Graine et points déterministes autour d'un bord ×2600 du type `kind`
/// (Magnet : la vue du sinus lui convient aussi).
fn edge_scene(kind: LaneKind, n: usize) -> (f64, Vec<(f64, f64)>) {
    let (seed, cx, cy) = match kind {
        LaneKind::Sin | LaneKind::Magnet => (1.0, -1.9899086401850268, -0.5337651978513115),
        LaneKind::Alpha => (0.0, -1.260833740234375, -0.350164794921875),
        LaneKind::Mandelbulb => (0.0, -0.7341842651367188, -0.23336334228515626),
    };
    let pts = (0..n)
        .map(|i| {
            let (a, b) = ((i as f64 * 0.754_877_666).fract(), (i as f64 * 0.569_840_291).fract());
            (cx + (a - 0.5) * 1.5e-3, cy + (b - 0.5) * 1.5e-3)
        })
        .collect();
    (seed, pts)
}

fn same(a: &[(u32, Complex64, bool)], b: &[(u32, Complex64, bool)]) -> bool {
    let bits = |v: &(u32, Complex64, bool)| (v.0, v.1.re.to_bits(), v.1.im.to_bits(), v.2);
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| bits(x) == bits(y))
}

/// File commune : le résultat d'un pixel ne dépend ni du nombre de fils, ni
/// de la voie, ni des voisins (1 fil == 16 fils == pixel seul, au bit près).
#[test]
fn lanes_par_is_independent_of_threads_and_neighbours() {
    let run = |threads: usize, kind: LaneKind, seed: f64, pts: &[(Td, Td)]| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        pool.install(|| lanes_par::<TdV<8>, TdV<8, TP_FMA>, 8>(kind, pts, (Td::from_f64(seed), Td::ZERO), false, 1500, 4.0))
    };
    for kind in [LaneKind::Sin, LaneKind::Magnet, LaneKind::Alpha, LaneKind::Mandelbulb] {
        let (seed, pts) = edge_scene(kind, 300);
        let pts: Vec<(Td, Td)> = pts.iter().map(|p| (Td::from_f64(p.0), Td::from_f64(p.1))).collect();
        let one = run(1, kind, seed, &pts);
        assert!(one.iter().any(|r| r.0 > 20), "{kind:?} : scène vide");
        assert!(same(&one, &run(16, kind, seed, &pts)), "{kind:?} : 1 fil ≠ 16 fils");
        let alone: Vec<_> = pts.iter().take(40).map(|&p| run(1, kind, seed, &[p])[0]).collect();
        assert!(same(&one[..40], &alone), "{kind:?} : dépend des voisins");
    }
}

/// Binaire baseline x86-64 : la copie `avx2,fma` rend les bits du chemin
/// sans aiguillage, pour les trois nombres et les deux pas.
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[test]
fn avx2_scalar_lanes_match_baseline_lanes() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return;
    }
    let sorted = |mut v: Vec<(usize, (u32, Complex64, bool))>| {
        v.sort_by_key(|r| r.0);
        v.into_iter().map(|r| r.1).collect::<Vec<_>>()
    };
    macro_rules! check {
        ($n:ty, $nf:ty, $l:expr, $of:expr) => {
            for kind in [LaneKind::Sin, LaneKind::Magnet, LaneKind::Alpha, LaneKind::Mandelbulb] {
                let (seed, pts) = edge_scene(kind, 200);
                for julia in [false, true] {
                    // Alpha et Mandelbulb : pas de variante Julia suivie.
                    if julia && matches!(kind, LaneKind::Alpha | LaneKind::Mandelbulb) {
                        continue;
                    }
                    let p: Vec<_> = pts.iter().map(|p| ($of(p.0), $of(p.1))).collect();
                    let k = ($of(seed), $of(0.1 * seed));
                    let q = AtomicUsize::new(0);
                    let a = sorted(kind_lanes::<$n, $l>(kind, &p, &q, k, julia, 800, 50.0));
                    let q = AtomicUsize::new(0);
                    // SAFETY : `avx2` et `fma` détectés ci-dessus.
                    let b = sorted(unsafe { kind_lanes_avx2::<$nf, $l>(kind, &p, &q, k, julia, 800, 50.0) });
                    assert!(same(&a, &b), "{kind:?} julia={julia} {}", stringify!($n));
                    assert!(a.iter().any(|r| r.0 > 3), "scène vide");
                }
            }
        };
    }
    check!(DdV<8>, DdV<8, TP_FMA>, 8, Dd::from_f64);
    check!(TdV<8>, TdV<8, TP_FMA>, 8, Td::from_f64);
    check!(QdV<4>, QdV<4, TP_FMA>, 4, Qd::from_f64);
}
