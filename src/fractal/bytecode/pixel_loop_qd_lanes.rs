//! Étages triple-double puis quad-double de la perturbation Mandelbrot en
//! voies vectorielles : 8 pixels de front, tirés d'une file commune aux fils.
//!
//! Même algorithme que la boucle mono-pixel de [`super`] (pas directs, rebase
//! F3, cadre mis à l'échelle `2^s`, borne avec l'arrondi de la référence),
//! généralisé à toute arithmétique [`PertNum`]. Mêmes comptes sur tout pixel
//! garanti, pas les mêmes bits : la renormalisation des voies est sans
//! branchement. L'unité d'arrondi de chaque arithmétique (`LaneNum::UNIT`) est
//! vérifiée contre MPFR dans `direct_simd`.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use num_complex::Complex64;
use rayon::prelude::*;

use super::QD_MAX_SCALE;
use crate::fractal::bytecode::bla_quad::{self, QuadTable};
use crate::fractal::bytecode::direct_simd::{LaneNum, QdV, Td, TdV, TP_FMA, V};
use crate::fractal::bytecode::reliability::reliability_runaway;
use crate::fractal::perturbation::qd::{ComplexQd, Qd};
use crate::fractal::perturbation::types::pow2i;

const L: usize = 8;

/// Itérations, z final, borne d'erreur (`+∞` : non fiable).
pub(crate) type LaneResult = (u32, Complex64, f32);

/// Nombre à plusieurs composantes, en voies, qu'on sait remettre à l'échelle.
pub(crate) trait PertNum: LaneNum<L> {
    fn scale(self, f: V<L>) -> Self;
    /// Voie `l`, sans perte.
    fn lane(&self, l: usize) -> Qd;
    fn scalar(q: Qd) -> Self::Scalar;
}

impl<const M: u8> PertNum for TdV<L, M> {
    #[inline(always)]
    fn scale(self, f: V<L>) -> Self {
        TdV([self.0[0] * f, self.0[1] * f, self.0[2] * f])
    }
    #[inline(always)]
    fn lane(&self, l: usize) -> Qd {
        Qd([self.0[0].0[l], self.0[1].0[l], self.0[2].0[l], 0.0])
    }
    #[inline(always)]
    fn scalar(q: Qd) -> Td {
        Td::from_qd(q)
    }
}

impl<const M: u8> PertNum for QdV<L, M> {
    #[inline(always)]
    fn scale(self, f: V<L>) -> Self {
        QdV([self.0[0] * f, self.0[1] * f, self.0[2] * f, self.0[3] * f])
    }
    #[inline(always)]
    fn lane(&self, l: usize) -> Qd {
        Qd([self.0[0].0[l], self.0[1].0[l], self.0[2].0[l], self.0[3].0[l]])
    }
    #[inline(always)]
    fn scalar(q: Qd) -> Qd {
        q
    }
}

/// Ce qu'un étage lit : orbite qd, points `(dc·2^s, s)`, arrondi de l'orbite.
#[derive(Clone, Copy)]
pub(crate) struct Stage<'a> {
    pub z: &'a [ComplexQd],
    pub points: &'a [(ComplexQd, i32)],
    pub ref_prec: u32,
    pub iteration_max: u32,
    pub bailout: f64,
    pub cancel: &'a AtomicBool,
    /// Sauts du second ordre ; `None` : pas à pas.
    pub jumps: Option<&'a QuadTable<ComplexQd>>,
    /// Pas et sauts faits, tous pixels confondus : ne dépend pas des fils.
    pub steps: &'a AtomicU64,
}

/// ε des sauts de chaque étage : seize bits au-dessus de son unité d'arrondi, la
/// marge des tables dd.
pub(crate) const TD_EPSILON: f64 = 1.0 / (1u128 << 100) as f64 / (1u64 << 36) as f64;
pub(crate) const QD_EPSILON: f64 = 1.0 / (1u128 << 100) as f64 / (1u128 << 90) as f64;

/// Sauts de l'orbite `z` pour des `|dc| ≤ c_max`.
pub(crate) fn jumps(z: &[ComplexQd], c_max: f64, epsilon: f64) -> Option<QuadTable<ComplexQd>> {
    QuadTable::build(z.len(), |i| z[i].mul_pow2(2.0), c_max, epsilon)
}

#[cfg_attr(
    all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))),
    inline(always)
)]
fn drive<N: PertNum>(st: &Stage, queue: &AtomicUsize) -> Vec<(usize, LaneResult)> {
    const FREE: usize = usize::MAX;
    let Stage { z, points, iteration_max, bailout, .. } = *st;
    let ref_len = z.len();
    let b2 = bailout * bailout;
    // Bande où la norme f64 ne tranche pas l'évasion.
    let (lo_b, hi_b) = (b2 * (1.0 - 1e-12), b2 * (1.0 + 1e-12));
    let runaway = reliability_runaway();
    let gamma = 4.0 * N::UNIT;
    let u_ref = 2f64.powi(-(st.ref_prec.min(1000) as i32 - 2));
    let zero = N::from_f64(0.0);
    let (mut dr, mut di, mut cr, mut ci) = (zero, zero, zero, zero);
    let one = V::<L>::splat(1.0);
    // 2^s, 2^-s, 2^{s/2}, 2^{-s/2} de chaque voie.
    let (mut up, mut down, mut hup, mut hdown) = (one, one, one, one);
    // `err` : borne ×2^s, comme δ.
    let (mut err, mut dc_l1) = ([0.0f64; L], [0.0f64; L]);
    let (mut n, mut m, mut idx) = ([0u32; L], [0usize; L], [FREE; L]);
    let mut drained = false;
    let mut out = Vec::new();
    let (mut turns, mut steps) = (0u32, 0u64);
    loop {
        turns = turns.wrapping_add(1);
        if turns & 0xfff == 0 && st.cancel.load(Ordering::Relaxed) {
            return out;
        }
        for l in 0..L {
            if idx[l] != FREE && n[l] < iteration_max {
                continue;
            }
            if idx[l] != FREE {
                let w = z[m[l].min(ref_len - 1)].hi();
                let f = Complex64::new(w.re + dr.hi().0[l] * down.0[l], w.im + di.hi().0[l] * down.0[l]);
                out.push((idx[l], (n[l], f, (err[l] * down.0[l]) as f32)));
                idx[l] = FREE;
                m[l] = 0;
            }
            if drained {
                continue;
            }
            let next = queue.fetch_add(1, Ordering::Relaxed);
            let Some(&(dc, s)) = points.get(next) else {
                drained = true;
                continue;
            };
            idx[l] = next;
            (up.0[l], down.0[l]) = (pow2i(s), pow2i(-s));
            (hup.0[l], hdown.0[l]) = (pow2i(s / 2), pow2i(-(s / 2)));
            cr.set_lane(l, N::scalar(dc.re));
            ci.set_lane(l, N::scalar(dc.im));
            dr.set_lane(l, N::scalar(Qd::ZERO));
            di.set_lane(l, N::scalar(Qd::ZERO));
            dc_l1[l] = dc.re.hi().abs() + dc.im.hi().abs();
            (n[l], m[l], err[l]) = (0, 0, 0.0);
        }
        if idx.iter().all(|&k| k == FREE) {
            break;
        }
        steps += idx.iter().filter(|&&k| k != FREE).count() as u64;
        let (mut zr, mut zi) = (zero, zero);
        for l in 0..L {
            let w = &z[m[l]];
            zr.set_lane(l, N::scalar(w.re));
            zi.set_lane(l, N::scalar(w.im));
        }
        let (mut xr, mut xi) = (dr.hi() * down, di.hi() * down);
        let (mut fr, mut fi) = (zr.hi() + xr, zi.hi() + xi);
        for l in 0..L {
            if idx[l] == FREE {
                continue;
            }
            let end = m[l] + 1 >= ref_len;
            let (a, b) = (fr.0[l], fi.0[l]);
            let nz = a * a + b * b;
            if end || nz < xr.0[l] * xr.0[l] + xi.0[l] * xi.0[l] {
                // δ ← Z + δ, m ← 0 (référence partant de 0).
                let w = z[m[l]];
                let d = ComplexQd { re: dr.lane(l), im: di.lane(l) };
                let d = w.mul_pow2(up.0[l]).add(d);
                dr.set_lane(l, N::scalar(d.re));
                di.set_lane(l, N::scalar(d.im));
                (xr.0[l], xi.0[l]) = (d.re.hi() * down.0[l], d.im.hi() * down.0[l]);
                let l1 = w.re.hi().abs() + w.im.hi().abs() + xr.0[l].abs() + xi.0[l].abs();
                err[l] += N::UNIT * l1 * up.0[l];
                m[l] = 0;
                zr.set_lane(l, N::scalar(Qd::ZERO));
                zi.set_lane(l, N::scalar(Qd::ZERO));
                (fr.0[l], fi.0[l]) = (xr.0[l], xi.0[l]);
            }
            if !(nz < lo_b) {
                let w = z[m[l]].add(ComplexQd { re: dr.lane(l), im: di.lane(l) }.mul_pow2(down.0[l]));
                let escaped = nz > hi_b || !nz.is_finite() || {
                    let n2 = w.re.mul(w.re).add(w.im.mul(w.im));
                    !(n2.sub(Qd::from_f64(b2)).hi() < 0.0)
                };
                if escaped {
                    let e = err[l] * down.0[l];
                    out.push((idx[l], (n[l], w.hi(), if e.is_nan() { f32::INFINITY } else { e as f32 })));
                    // Rechargée au tour suivant ; d'ici là elle calcule dans le
                    // vide depuis m = 0.
                    idx[l] = FREE;
                    m[l] = 0;
                }
            }
        }
        // δ' = (2Z + δ)·δ + dc, chaque facteur portant la moitié de l'échelle.
        let two = V::<L>::splat(2.0);
        let (br, bi) = (dr.scale(hdown), di.scale(hdown));
        let ar = zr.scale(two * hup).add(br);
        let ai = zi.scale(two * hup).add(bi);
        let (mut ar, mut ai, mut br, mut bi, mut kr, mut ki) = (ar, ai, br, bi, cr, ci);
        // Voies qui sautent : `δ' = P·δ + Q·dc`, `(pas, borne)`.
        let mut leap = [(0u32, 0.0f64); L];
        if let Some(table) = st.jumps {
            let (mut qr, mut qi) = (zero, zero);
            for l in 0..L {
                if idx[l] == FREE || !table.aligned(m[l]) {
                    continue;
                }
                let f = down.0[l] * table.up;
                let w = Complex64::new(dr.hi().0[l] * f, di.hi().0[l] * f);
                let g = Complex64::new(cr.hi().0[l] * f, ci.hi().0[l] * f);
                let (size, spread) = (bla_quad::abs(w), 2.0 * err[l] * f);
                let Some(node) = table.lookup(m[l], |n| size < n.r) else { continue };
                if !(spread <= node.r) || n[l].saturating_add(node.l) > iteration_max || m[l] + node.l as usize >= ref_len {
                    continue;
                }
                let sa = bla_quad::abs(node.a.hi()) * (1.0 + 8e-6) + bla_quad::abs(node.c) * spread;
                let sb = bla_quad::abs(node.b.hi()) * (1.0 + 8e-6);
                let d_s = dr.hi().0[l].abs() + di.hi().0[l].abs();
                let moved = sa * d_s + sb * dc_l1[l];
                // Saut qui peut passer par-dessus l'évasion : pas direct.
                let w1 = z[m[l] + node.l as usize].hi();
                if !(w1.re.hypot(w1.im) + moved * down.0[l] < bailout * (1.0 - 1e-12)) {
                    continue;
                }
                let (p, q) = node.bend(w, g);
                let plus = |a: ComplexQd, b: Complex64| a.add(ComplexQd { re: Qd::from_f64(b.re), im: Qd::from_f64(b.im) });
                let (p, q) = (plus(node.a, p), plus(node.b, q));
                ar.set_lane(l, N::scalar(p.re));
                ai.set_lane(l, N::scalar(p.im));
                br.set_lane(l, N::scalar(dr.lane(l)));
                bi.set_lane(l, N::scalar(di.lane(l)));
                qr.set_lane(l, N::scalar(q.re));
                qi.set_lane(l, N::scalar(q.im));
                let local = (table.epsilon * node.l as f64 + 2.0 * gamma) * moved + u_ref * node.gain * up.0[l];
                leap[l] = (node.l, sa * err[l] + local);
            }
            if leap.iter().any(|j| j.0 > 0) {
                let (sr, si) = (qr.mul(cr).sub(qi.mul(ci)), qr.mul(ci).add(qi.mul(cr)));
                for l in (0..L).filter(|&l| leap[l].0 > 0) {
                    kr.set_lane(l, N::scalar(sr.lane(l)));
                    ki.set_lane(l, N::scalar(si.lane(l)));
                }
            }
        }
        let nr = ar.mul(br).sub(ai.mul(bi)).add(kr);
        let ni = ar.mul(bi).add(ai.mul(br)).add(ki);
        for l in 0..L {
            if idx[l] == FREE {
                m[l] = 0;
                continue;
            }
            if leap[l].0 > 0 {
                (n[l], m[l], err[l]) = (n[l] + leap[l].0, m[l] + leap[l].0 as usize, leap[l].1);
                if !(err[l] * down.0[l] < runaway) {
                    out.push((idx[l], (n[l], Complex64::new(fr.0[l], fi.0[l]), f32::INFINITY)));
                    idx[l] = FREE;
                    m[l] = 0;
                }
                continue;
            }
            let d_s = dr.hi().0[l].abs() + di.hi().0[l].abs();
            let d = d_s * down.0[l];
            let two_z = 2.0 * (zr.hi().0[l].abs() + zi.hi().0[l].abs());
            let zn = z.get(m[l] + 1).map_or(0.0, |w| w.re.hi().abs() + w.im.hi().abs());
            let z_abs = (fr.0[l] * fr.0[l] + fi.0[l] * fi.0[l]).sqrt();
            let local = gamma * (two_z * d_s + d * d_s + dc_l1[l]) + u_ref * zn * up.0[l];
            err[l] = err[l] * (2.0 * z_abs + err[l] * down.0[l]) + local;
            n[l] += 1;
            m[l] += 1;
            if !(err[l] * down.0[l] < runaway) {
                out.push((idx[l], (n[l], Complex64::new(fr.0[l], fi.0[l]), f32::INFINITY)));
                idx[l] = FREE;
                m[l] = 0;
            }
        }
        (dr, di) = (nr, ni);
    }
    st.steps.fetch_add(steps, Ordering::Relaxed);
    out
}

/// [`drive`] compilée avec `avx2,fma` (binaire baseline sur CPU récent).
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[target_feature(enable = "avx2,fma")]
fn drive_avx2<N: PertNum>(st: &Stage, queue: &AtomicUsize) -> Vec<(usize, LaneResult)> {
    drive::<N>(st, queue)
}

/// `N` : le nombre ; `NF` : le même avec `two_prod` par FMA (copie AVX2).
fn stage<N: PertNum, NF: PertNum>(st: &Stage) -> Vec<LaneResult> {
    debug_assert!(st.points.iter().all(|p| p.1 % 2 == 0 && (0..=QD_MAX_SCALE).contains(&p.1)));
    let queue = AtomicUsize::new(0);
    let worker = |_: usize| {
        #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
        if crate::fractal::eft::avx2_fma_dispatch() {
            // SAFETY : `avx2` et `fma` présents (détection `cpuid`, lue une fois).
            return unsafe { drive_avx2::<NF>(st, &queue) };
        }
        drive::<N>(st, &queue)
    };
    let threads = rayon::current_num_threads().max(1).min(st.points.len());
    let parts: Vec<_> = (0..threads).into_par_iter().with_max_len(1).map(worker).collect();
    // Point sans résultat (annulation) : non fiable.
    let mut out = vec![(0, Complex64::new(0.0, 0.0), f32::INFINITY); st.points.len()];
    for (i, r) in parts.into_iter().flatten() {
        out[i] = r;
    }
    out
}

/// ns·fil d'un pas, saut ou direct, des étages td et qd (machine de référence,
/// tous fils pris).
pub(crate) const STEP_NS: [f64; 2] = [75.0, 180.0];

/// Étage triple-double (~159 b).
pub(crate) fn td_stage(st: &Stage) -> Vec<LaneResult> {
    stage::<TdV<L>, TdV<L, TP_FMA>>(st)
}

/// Étage quad-double (~212 b).
pub(crate) fn qd_stage(st: &Stage) -> Vec<LaneResult> {
    stage::<QdV<L>, QdV<L, TP_FMA>>(st)
}

/// Les voies savent-elles lire cette référence ? (partant de 0, sans période
/// de Brent, CPU à FMA — sinon boucle mono-pixel). `FRACTALL_QD_LANES=0` : A/B.
pub(crate) fn supported(orbit: &crate::fractal::perturbation::orbit::ReferenceOrbit, z: &[ComplexQd]) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_QD_LANES").as_deref(), Ok("0") | Ok("off")))
        && (crate::fractal::eft::fma_inline() || crate::fractal::eft::avx2_fma_dispatch())
        && orbit.cycle_period == 0
        && z.len() >= 2
        && z[0].re.hi() == 0.0
        && z[0].im.hi() == 0.0
}
