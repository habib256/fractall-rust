//! Étage double-double de Phoenix en voies vectorielles : 8 pixels de front
//! ([`DdV`]), état `(z, y)` et ellipsoïde d'erreur par voie, points tirés
//! d'une file commune à tous les fils (même pilote que `scalar_lanes`, dont
//! l'état n'a ni `y` ni ellipsoïde). Même carte et même borne que la boucle
//! scalaire `DdState::step` ; les sommes sont en `add_fast`, dont l'erreur
//! est relative aux OPÉRANDES — ce que `ρ` compte déjà.

use std::sync::atomic::{AtomicUsize, Ordering};

use num_complex::Complex64;
use rayon::prelude::*;

use super::{fma, slack_coef, E_MAX_NL, K_D, P1, P2, SPLIT_X, SPLIT_Y, U64, UDD};
use crate::fractal::bytecode::direct_simd::{DdV, LaneNum, V};
use crate::fractal::cycle::CycleCut;
use crate::fractal::perturbation::dd::DoubleDouble as Dd;
use crate::render::scalar_lanes::SinNum;

const L: usize = 8;

type Out = (u32, Complex64, bool);

/// Itère les points de `queue`. `(indice, (itérations, z, fiable))`.
#[cfg_attr(
    all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))),
    inline(always)
)]
fn drive<const M: u8>(points: &[(Dd, Dd)], queue: &AtomicUsize, iteration_max: u32, bailout: f64) -> Vec<(usize, Out)> {
    const FREE: usize = usize::MAX;
    let b2 = bailout * bailout;
    let two_r_emax_sq = (2.0 * bailout + E_MAX_NL) * (2.0 * bailout + E_MAX_NL);
    let k2 = slack_coef(bailout);
    let zero = <DdV<L, M> as LaneNum<L>>::splat(Dd::ZERO);
    let p1 = <DdV<L, M> as LaneNum<L>>::splat(Dd::from_f64(P1));
    let p2 = V::<L>::splat(P2);
    let (mut zr, mut zi, mut yr, mut yi) = (zero, zero, zero, zero);
    let mut ell = [[0.0f64; L]; 4]; // a, br, bi, d
    let mut idx = [FREE; L];
    let mut it = [0u32; L];
    let mut cyc: [CycleCut<12>; L] = std::array::from_fn(|_| CycleCut::new());
    let mut drained = false;
    let mut out = Vec::new();
    // `Ell::undetermined` avec l'arrondi de la norme f64, sur `|ẑ|²` fini.
    let reliable = |n2: f64, a: f64| {
        let m = (n2 - b2).abs() - 4.0 * U64 * n2;
        n2.is_finite() && !(m <= 0.0 || m * m <= a * two_r_emax_sq || !(a < E_MAX_NL * E_MAX_NL))
    };
    loop {
        for l in 0..L {
            loop {
                if idx[l] != FREE {
                    let z = Complex64::new(zr.hi().0[l], zi.hi().0[l]);
                    let n2 = z.norm_sqr();
                    // Point de départ : sortie déterminée comme celle d'un pas.
                    let ok0 = it[l] > 0 || reliable(n2, ell[0][l]);
                    if ok0 && it[l] < iteration_max && n2 < b2 {
                        break;
                    }
                    out.push((idx[l], (it[l], z, ok0)));
                    idx[l] = FREE;
                }
                if drained {
                    break;
                }
                let next = queue.fetch_add(1, Ordering::Relaxed);
                let Some(&(re, im)) = points.get(next) else {
                    drained = true;
                    break;
                };
                idx[l] = next;
                it[l] = 0;
                cyc[l] = CycleCut::new();
                zr.set_lane(l, re);
                zi.set_lane(l, im);
                yr.set_lane(l, Dd::ZERO);
                yi.set_lane(l, Dd::ZERO);
                let e0 = UDD * (re.hi.abs() + im.hi.abs());
                for (row, v) in ell.iter_mut().zip([e0 * e0, 0.0, 0.0, 0.0]) {
                    row[l] = v;
                }
            }
        }
        if idx.iter().all(|&k| k == FREE) {
            break;
        }
        let nr = zr.sqr().sub_fast(zi.sqr()).add_fast(p1).add_fast(yr.scale(p2));
        let ni = zr.mul(zi).scale(V::splat(2.0)).add_fast(yi.scale(p2));
        let (zrh, zih, zrl, zil) = (zr.hi(), zi.hi(), zr.lo(), zi.lo());
        let (yrh, yih, nrh, nih) = (yr.hi(), yi.hi(), nr.hi(), ni.hi());
        (yr, yi, zr, zi) = (zr, zi, nr, ni);
        let mut n2 = [0.0; L];
        let [ea, ebr, ebi, ed] = &mut ell;
        for l in 0..L {
            let (x, y) = (zrh.0[l], zih.0[l]);
            let (a, br, bi, d) = (ea[l], ebr[l], ebi[l], ed[l]);
            let n2p = x * x + y * y;
            n2[l] = nrh.0[l] * nrh.0[l] + nih.0[l] * nih.0[l];
            let rho = 2.0
                * UDD
                * (2.0 * n2p + P1 + 0.5 * (yrh.0[l].abs() + yih.0[l].abs()) + nrh.0[l].abs() + nih.0[l].abs());
            let q2 = 4.0 * (zrl.0[l] * zrl.0[l] + zil.0[l] * zil.0[l]) * a;
            let w = (4.0 * SPLIT_Y) * (rho * rho + q2) * (1.0 + 1e-12);
            // `Ell::step`.
            let re_zb = fma(x, br, -(y * bi));
            let rest = fma(SPLIT_X * P2 * P2 + k2, d, fma(4.0 * SPLIT_X * P2 * (2.0 * SPLIT_X), re_zb, w));
            ea[l] = fma(a, fma(2.0 * SPLIT_Y, a, fma(4.0 * SPLIT_X, n2p, k2)), rest);
            ebr[l] = fma(x, a, (SPLIT_X * P2) * br);
            ebi[l] = fma(y, a, -((SPLIT_X * P2) * bi));
            ed[l] = K_D * a;
        }
        for l in 0..L {
            if idx[l] == FREE {
                continue;
            }
            it[l] += 1;
            if !reliable(n2[l], ell[0][l]) {
                out.push((idx[l], (it[l], Complex64::new(zr.hi().0[l], zi.hi().0[l]), false)));
                idx[l] = FREE;
            } else if it[l] % 8 == 0 {
                // État complet, borne comprise (`DdState::cycle_bits`).
                let state = [
                    zr.hi().0[l], zr.lo().0[l], zi.hi().0[l], zi.lo().0[l], yr.hi().0[l], yr.lo().0[l],
                    yi.hi().0[l], yi.lo().0[l], ell[0][l], ell[1][l], ell[2][l], ell[3][l],
                ];
                cyc[l].observe(&mut it[l], iteration_max, state);
            }
        }
    }
    out
}

/// [`drive`] compilée avec `avx2,fma` (binaire baseline sur CPU récent).
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[target_feature(enable = "avx2,fma")]
fn drive_avx2(points: &[(Dd, Dd)], queue: &AtomicUsize, iteration_max: u32, bailout: f64) -> Vec<(usize, Out)> {
    drive::<{ crate::fractal::bytecode::direct_simd::TP_FMA }>(points, queue, iteration_max, bailout)
}

/// Étage dd sur tous les fils, file de points commune.
pub(super) fn dd_stage(points: &[(Dd, Dd)], iteration_max: u32, bailout: f64) -> Vec<Out> {
    let queue = AtomicUsize::new(0);
    let worker = |_: usize| {
        #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
        if crate::fractal::eft::avx2_fma_dispatch() {
            // SAFETY : `avx2` et `fma` présents (détection `cpuid`, lue une fois).
            return unsafe { drive_avx2(points, &queue, iteration_max, bailout) };
        }
        drive::<0>(points, &queue, iteration_max, bailout)
    };
    let threads = rayon::current_num_threads().max(1).min(points.len());
    let parts: Vec<_> = (0..threads).into_par_iter().with_max_len(1).map(worker).collect();
    let mut out = vec![(0u32, Complex64::new(0.0, 0.0), false); points.len()];
    for (i, r) in parts.into_iter().flatten() {
        out[i] = r;
    }
    out
}

/// Binaire baseline : la copie `avx2,fma` rend les bits du chemin sans
/// aiguillage.
#[cfg(all(test, target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[test]
fn avx2_phoenix_lanes_match_baseline_lanes() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        return;
    }
    let pts: Vec<(Dd, Dd)> = (0..1500)
        .map(|i| {
            let (a, b) = ((i as f64 * 0.754_877_666).fract(), (i as f64 * 0.569_840_291).fract());
            (Dd::from_f64(0.151763916015625 + (a - 0.5) * 1.4e-3), Dd::from_f64(-0.415435791015625 + (b - 0.5) * 0.9e-3))
        })
        .collect();
    let sorted = |mut v: Vec<(usize, Out)>| {
        v.sort_by_key(|r| r.0);
        v.into_iter().map(|(i, r)| (i, r.0, r.1.re.to_bits(), r.1.im.to_bits(), r.2)).collect::<Vec<_>>()
    };
    let a = sorted(drive::<0>(&pts, &AtomicUsize::new(0), 5000, 4.0));
    // SAFETY : `avx2` et `fma` détectés ci-dessus.
    let b = sorted(unsafe { drive_avx2(&pts, &AtomicUsize::new(0), 5000, 4.0) });
    assert_eq!(a, b);
    let escaped = a.iter().filter(|r| r.1 < 5000 && r.1 > 20).count();
    assert!(escaped > 50, "scène vide ({escaped})");
}
