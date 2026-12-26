//! Rejeu en perturbation f64, 8 pixels de front, d'orbites `z² + c` dont le
//! nombre de pas est CONNU (cf. [`super::channels`]).
//!
//! Chaque voie avance à son propre indice de référence ; pas direct et saut BLA
//! sont le même calcul : `δ' = P·δ + Q·dc`, `z'_c = R·z_c + Q` avec
//! `(P, R, Q) = (2Z + δ, 2(Z + δ), 1)` ou `(A, A, B)` — la référence est fixe,
//! sa dérivée nulle. Les pièges veulent chaque point de l'orbite : pas de saut.
//! Aucune borne d'erreur ici : l'appelant compare le z final à celui du rendu.

use std::sync::atomic::{AtomicBool, Ordering};

use num_complex::Complex64;

use super::channel_replay::{Acc, Replayed, Want};
use crate::fractal::bytecode::bla_dual::BlaTableUnified;
use crate::fractal::bytecode::direct_simd::V;
use crate::fractal::bytecode::pixel_loop_lanes::reach_by_index;
use crate::fractal::perturbation::orbit::ReferenceOrbit;

const L: usize = 8;

pub(super) struct Reference<'a> {
    /// `[re, im, plus grand r² d'un saut, 0]` par indice.
    at: Vec<[f64; 4]>,
    table: Option<&'a BlaTableUnified>,
    /// La référence, tronquée, ne se quitte pas par un saut sur son dernier point.
    last: usize,
    julia: bool,
}

impl<'a> Reference<'a> {
    /// `table` : celle de l'orbite, si des sauts sont permis. `None` : référence
    /// périodique ou trop courte.
    pub(super) fn new(orbit: &ReferenceOrbit, table: Option<&'a BlaTableUnified>, julia: bool) -> Option<Self> {
        let z = &orbit.z_ref_f64;
        if z.len() < 4 || orbit.cycle_period != 0 {
            return None;
        }
        Some(Reference { at: reach_by_index(z, table), table, last: z.len() - 1, julia })
    }

    /// `steps[k]` itérations du pixel d'écart `dcs[k]`. Incomplet si `cancel`.
    pub(super) fn replay(&self, dcs: &[Complex64], steps: &[u32], want: Want, cancel: &AtomicBool) -> Vec<Replayed> {
        assert_eq!(dcs.len(), steps.len());
        #[cfg(target_arch = "x86_64")]
        if cfg!(all(target_feature = "avx2", target_feature = "fma")) || crate::fractal::eft::avx2_fma_dispatch() {
            // SAFETY : `avx2` et `fma` à la compilation, ou détectés.
            return unsafe { self.replay_avx2(dcs, steps, want, cancel) };
        }
        self.select::<false>(dcs, steps, want, cancel)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn replay_avx2(&self, dcs: &[Complex64], steps: &[u32], want: Want, cancel: &AtomicBool) -> Vec<Replayed> {
        self.select::<true>(dcs, steps, want, cancel)
    }

    #[inline(always)]
    fn select<const A: bool>(&self, dcs: &[Complex64], steps: &[u32], want: Want, cancel: &AtomicBool) -> Vec<Replayed> {
        if want.trap.is_some() {
            self.lanes::<true, A>(dcs, steps, want, cancel)
        } else {
            self.lanes::<false, A>(dcs, steps, want, cancel)
        }
    }

    #[inline(always)]
    /// `A` : AVX2 permis.
    fn lanes<const T: bool, const A: bool>(&self, dcs: &[Complex64], steps: &[u32], want: Want, cancel: &AtomicBool) -> Vec<Replayed> {
        const FREE: usize = usize::MAX;
        let zero = V([0.0; L]);
        let (at, last, two) = (&self.at[..], self.last, V([2.0; L]));
        let start = |l: usize, v: &mut Lanes| v.go(l, at, 0);
        let (ox, oy) = if self.julia { (at[0][0], at[0][1]) } else { (0.0, 0.0) };
        let (ox, oy) = (V([ox; L]), V([oy; L]));
        let one = V([if self.julia { 0.0 } else { 1.0 }; L]);
        let mut out = vec![Replayed::default(); dcs.len()];
        let (mut cr, mut ci, mut gr, mut gi) = (zero, zero, zero, zero);
        let mut v = Lanes { dr: zero, di: zero, zr: zero, zi: zero, reach: V([-1.0; L]), m: [0; L] };
        let (mut idx, mut left) = ([FREE; L], [0u32; L]);
        let mut acc = Acc::<L, 0, T>::new();
        let (mut next, mut live) = (0usize, 0usize);
        loop {
            for l in 0..L {
                if left[l] != 0 {
                    continue;
                }
                if idx[l] != FREE {
                    let z = Complex64::new(v.zr.0[l] + v.dr.0[l], v.zi.0[l] + v.di.0[l]);
                    let mut r = acc.finish(l, z, z, want.trap);
                    r.stretch = gr.0[l].hypot(gi.0[l]);
                    out[idx[l]] = r;
                    idx[l] = FREE;
                    live -= 1;
                }
                while next < dcs.len() && steps[next] == 0 {
                    next += 1;
                }
                (v.dr.0[l], v.di.0[l], cr.0[l], ci.0[l]) = (0.0, 0.0, 0.0, 0.0);
                (gr.0[l], gi.0[l]) = (0.0, 0.0);
                start(l, &mut v);
                if next == dcs.len() {
                    // Une voie libre suit la référence, sans jamais finir.
                    left[l] = u32::MAX;
                    continue;
                }
                let dc = dcs[next];
                if self.julia {
                    (v.dr.0[l], v.di.0[l], gr.0[l]) = (dc.re, dc.im, 1.0);
                } else {
                    (cr.0[l], ci.0[l]) = (dc.re, dc.im);
                }
                let z0 = Complex64::new(at[0][0] + v.dr.0[l], at[0][1] + v.di.0[l]);
                acc.start(l, self.julia, z0, want.trap);
                (idx[l], left[l]) = (next, steps[next]);
                (next, live) = (next + 1, live + 1);
            }
            if live == 0 || cancel.load(Ordering::Relaxed) {
                return out;
            }
            // Sauts, voie par voie, tant qu'il y en a.
            if let (false, Some(table)) = (T, self.table) {
                for l in 0..L {
                    while idx[l] != FREE {
                        let d = Complex64::new(v.dr.0[l], v.di.0[l]);
                        let dn = d.norm_sqr();
                        if !(dn < v.reach.0[l]) {
                            break;
                        }
                        let Some(node) = table.lookup(v.m[l] as usize, dn) else { break };
                        let m = v.m[l] as usize + node.l as usize;
                        if node.l >= left[l] || m >= last {
                            break;
                        }
                        let (a, b) = (Complex64::new(node.a.m00, node.a.m10), Complex64::new(node.b.m00, node.b.m10));
                        let d = a * d + b * Complex64::new(cr.0[l], ci.0[l]);
                        let g = a * Complex64::new(gr.0[l], gi.0[l]) + if self.julia { Complex64::default() } else { b };
                        (gr.0[l], gi.0[l]) = (g.re, g.im);
                        left[l] -= node.l;
                        v.go(l, at, m);
                        let u = Complex64::new((v.zr.0[l] - ox.0[l]) + d.re, (v.zi.0[l] - oy.0[l]) + d.im);
                        let back = u.norm_sqr() < d.norm_sqr();
                        let d = if back { u } else { d };
                        (v.dr.0[l], v.di.0[l]) = (d.re, d.im);
                        if back {
                            start(l, &mut v);
                        }
                    }
                }
            }
            // Pas directs, sans contrôle par voie jusqu'à la première échéance.
            let block = (0..L).map(|l| (left[l] as usize).min(last - v.m[l] as usize)).min().unwrap_or(1);
            let mut done = 0;
            while done < block {
                done += 1;
                let (pr, pi) = (v.zr * two + v.dr, v.zi * two + v.di);
                if !T || want.distance {
                    let (rr, ri) = (pr + v.dr, pi + v.di);
                    (gr, gi) = (rr * gr - ri * gi + one, rr * gi + ri * gr);
                }
                (v.dr, v.di) = (pr * v.dr - pi * v.di + cr, pr * v.di + pi * v.dr + ci);
                v.advance::<A>(at);
                acc.point(v.zr + v.dr, v.zi + v.di, want.trap, true);
                // Rebase F3, relatif à Z[0] : (Z[m] − Z[0]) + δ. Rare.
                let (ur, ui) = ((v.zr - ox) + v.dr, (v.zi - oy) + v.di);
                let (un, dn) = (ur * ur + ui * ui, v.dr * v.dr + v.di * v.di);
                if any_less(un, dn) {
                    for l in (0..L).filter(|&l| un.0[l] < dn.0[l]) {
                        (v.dr.0[l], v.di.0[l]) = (ur.0[l], ui.0[l]);
                        start(l, &mut v);
                    }
                }
                if !T && any_less(dn, v.reach) {
                    break;
                }
            }
            for l in 0..L {
                left[l] -= done as u32;
                // Bout de la référence.
                if v.m[l] as usize >= last {
                    (v.dr.0[l], v.di.0[l]) =
                        ((v.zr.0[l] - ox.0[l]) + v.dr.0[l], (v.zi.0[l] - oy.0[l]) + v.di.0[l]);
                    start(l, &mut v);
                }
                if idx[l] == FREE {
                    (v.dr.0[l], v.di.0[l], left[l], v.reach.0[l]) = (0.0, 0.0, u32::MAX, -1.0);
                }
            }
        }
    }
}

/// Écarts δ, indices de référence, et ce qui s'y lit.
struct Lanes {
    dr: V<L>,
    di: V<L>,
    zr: V<L>,
    zi: V<L>,
    reach: V<L>,
    m: [u64; L],
}

impl Lanes {
    /// Place la voie `l` à l'indice `m`.
    #[inline(always)]
    fn go(&mut self, l: usize, at: &[[f64; 4]], m: usize) {
        self.m[l] = m as u64;
        (self.zr.0[l], self.zi.0[l], self.reach.0[l]) = (at[m][0], at[m][1], at[m][2]);
    }

    /// Toutes les voies à l'indice suivant.
    #[inline(always)]
    fn advance<const A: bool>(&mut self, at: &[[f64; 4]]) {
        for m in &mut self.m {
            *m += 1;
            assert!((*m as usize) < at.len());
        }
        #[cfg(target_arch = "x86_64")]
        if A {
            // SAFETY : AVX2 présent (seul `replay_avx2` prend `A`), indices
            // vérifiés ci-dessus, tableaux de `L` éléments. Écrire voie par voie
            // puis relire en vecteurs bloquerait le processeur à chaque pas.
            unsafe {
                use std::arch::x86_64::*;
                for h in (0..L).step_by(4) {
                    let row = |k: usize| at.as_ptr().add(self.m[h + k] as usize) as *const f64;
                    let (p0, p1, p2, p3) = (row(0), row(1), row(2), row(3));
                    let pair = |a, b| _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(a)), _mm_loadu_pd(b));
                    let (z02, z13) = (pair(p0, p2), pair(p1, p3));
                    let reach = _mm256_unpacklo_pd(pair(p0.add(2), p2.add(2)), pair(p1.add(2), p3.add(2)));
                    _mm256_storeu_pd(self.zr.0.as_mut_ptr().add(h), _mm256_unpacklo_pd(z02, z13));
                    _mm256_storeu_pd(self.zi.0.as_mut_ptr().add(h), _mm256_unpackhi_pd(z02, z13));
                    _mm256_storeu_pd(self.reach.0.as_mut_ptr().add(h), reach);
                }
            }
            return;
        }
        for l in 0..L {
            let a = &at[self.m[l] as usize];
            (self.zr.0[l], self.zi.0[l], self.reach.0[l]) = (a[0], a[1], a[2]);
        }
    }
}

#[inline(always)]
fn any_less(a: V<L>, b: V<L>) -> bool {
    (0..L).fold(false, |any, l| any | (a.0[l] < b.0[l]))
}
