//! Tour vectoriel AVX2 de l'étage dd : un pas direct `δ' = (2Z + δ)·δ + dc` de 8
//! pixels, sans aucun travail par voie. Mêmes opérations, dans le même ordre, que
//! la version portable de [`super`] : mêmes bits (verrou
//! `avx2_rounds_match_portable_rounds`).
//!
//! Ce que le compilateur tirait de la version portable n'occupait qu'à moitié les
//! registres, et chaque tour payait par voie les tests de fin, de saut et de
//! rebase. Ici ils tiennent dans un masque ; l'appelant ne sert que les voies qui
//! y figurent.

use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{CxDd, Ctx, LaneResult, Px, BAND, FREE, L, ORDINARY};
use crate::fractal::bytecode::reliability::GAMMA_DD;
use crate::fractal::perturbation::dd::{ComplexDDExp, DoubleDouble as Dd};
use crate::fractal::perturbation::types::{pow2i, FloatExp};

/// Voies en tableaux : un nombre dd par ligne `[hi], [lo]`.
#[repr(C, align(32))]
pub(super) struct Lanes {
    d: [[f64; L]; 4],
    c: [[f64; L]; 4],
    /// `Z[m]`.
    z: [[f64; L]; 4],
    pub err: [f64; L],
    pub m: [u64; L],
    /// 1 : voie occupée ; 0 : elle calcule dans le vide sur place.
    pub live: [u64; L],
}

impl Lanes {
    pub fn new() -> Self {
        let zero = [[0.0; L]; 4];
        Lanes { d: zero, c: zero, z: zero, err: [0.0; L], m: [0; L], live: [0; L] }
    }

    #[inline(always)]
    pub fn delta(&self, l: usize) -> (Dd, Dd) {
        let d = &self.d;
        (Dd { hi: d[0][l], lo: d[1][l] }, Dd { hi: d[2][l], lo: d[3][l] })
    }

    #[inline(always)]
    pub fn put(&mut self, l: usize, (re, im): (Dd, Dd), z: [f64; 4]) {
        for (k, (x, y)) in [re.hi, re.lo, im.hi, im.lo].into_iter().zip(z).enumerate() {
            (self.d[k][l], self.z[k][l]) = (x, y);
        }
    }

    #[inline(always)]
    pub fn put_dc(&mut self, l: usize, (re, im): (Dd, Dd)) {
        for (k, x) in [re.hi, re.lo, im.hi, im.lo].into_iter().enumerate() {
            self.c[k][l] = x;
        }
    }
}

/// Avance de `rounds` tours au plus, jusqu'au premier où une voie demande autre
/// chose. Rend (tours faits, voies à faire « arriver », voies où un saut est
/// possible ou `δ` trop petit).
///
/// # Safety
/// AVX2 et FMA présents ; `m + rounds < plain.len()` pour chaque voie.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn run(c: &Ctx, v: &mut Lanes, rounds: u64) -> (u64, u32, u32) {
    type R = __m256d;
    let (at, reach) = (c.z.plain, &c.reach[..]);
    let first = _mm_cvtsi32_si128(c.table.first() as i32);
    let inner = _mm256_set1_pd(c.bailout * c.bailout * (1.0 - BAND));
    let (sign, two, gamma) = (_mm256_set1_pd(-0.0), _mm256_set1_pd(2.0), _mm256_set1_pd(GAMMA_DD));
    let (small, stop, factor) = (_mm256_set1_pd(pow2i(ORDINARY + 1)), _mm256_set1_pd(1e30), _mm256_set1_pd(1.5));
    let one = _mm256_set1_epi64x(1);
    let phase = _mm256_set1_epi64x((1i64 << c.table.first()) - 1);
    let track = _mm256_castsi256_pd(_mm256_set1_epi64x(if c.track { -1 } else { 0 }));
    let abs = |x: R| _mm256_andnot_pd(sign, x);
    let neg = |x: R| _mm256_xor_pd(x, sign);
    let (add, sub, mul) = (|a, b| _mm256_add_pd(a, b), |a, b| _mm256_sub_pd(a, b), |a, b| _mm256_mul_pd(a, b));
    let quick = |a: R, b: R| {
        let s = add(a, b);
        (s, sub(b, sub(s, a)))
    };
    // `super::super::add_fast`.
    let sum = |a: (R, R), b: (R, R)| {
        let s = add(a.0, b.0);
        let bb = sub(s, a.0);
        let e = add(sub(a.0, sub(s, bb)), sub(b.0, bb));
        quick(s, add(e, add(a.1, b.1)))
    };
    // `DdV::mul`.
    let prod = |a: (R, R), b: (R, R)| {
        let p = mul(a.0, b.0);
        let e = _mm256_fmsub_pd(a.0, b.0, p);
        quick(p, add(e, add(mul(a.0, b.1), mul(a.1, b.0))))
    };
    let mut done = 0;
    loop {
        let (mut arrive, mut call) = (0u32, 0u32);
        for h in [0, 4] {
            let get = |a: &[f64; L]| _mm256_load_pd(a.as_ptr().add(h));
            let pair = |a: &[[f64; L]; 4], k: usize| (get(&a[k]), get(&a[k + 1]));
            let (dr, di, err) = (pair(&v.d, 0), pair(&v.d, 2), get(&v.err));
            let (zr, zi) = (pair(&v.z, 0), pair(&v.z, 2));
            let (pr, pi) = (
                sum((mul(zr.0, two), mul(zr.1, two)), dr),
                sum((mul(zi.0, two), mul(zi.1, two)), di),
            );
            let bd = prod(pi, di);
            let nr = sum(sum(prod(pr, dr), (neg(bd.0), neg(bd.1))), pair(&v.c, 0));
            let ni = sum(sum(prod(pr, di), prod(pi, dr)), pair(&v.c, 2));
            // Borne : E' = E·(2|Z + δ| + E) + γ·(2|Z|₁·|δ|₁ + |δ|₁²).
            let (x, y) = (add(zr.0, dr.0), add(zi.0, di.0));
            let d1 = add(abs(dr.0), abs(di.0));
            let z1 = add(abs(zr.0), abs(zi.0));
            let local = mul(gamma, add(mul(mul(two, z1), d1), mul(d1, d1)));
            let root = _mm256_sqrt_pd(add(mul(x, x), mul(y, y)));
            let err = _mm256_and_pd(add(mul(err, add(mul(two, root), err)), local), track);
            // Ligne suivante de la référence, transposée.
            let live = _mm256_load_si256(v.live.as_ptr().add(h) as *const __m256i);
            let mp = v.m.as_mut_ptr().add(h) as *mut __m256i;
            let m = _mm256_add_epi64(_mm256_load_si256(mp), live);
            _mm256_store_si256(mp, m);
            let row = |k: usize| _mm256_loadu_pd(at.as_ptr().add(v.m[h + k] as usize) as *const f64);
            let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
            let (a, b) = (_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1));
            let (s, t) = (_mm256_unpacklo_pd(r2, r3), _mm256_unpackhi_pd(r2, r3));
            let wr = _mm256_permute2f128_pd::<0x20>(a, s);
            let wi = _mm256_permute2f128_pd::<0x31>(a, s);
            let set = |a: &mut [f64; L], x| _mm256_store_pd(a.as_mut_ptr().add(h), x);
            set(&mut v.z[0], wr);
            set(&mut v.z[1], _mm256_permute2f128_pd::<0x20>(b, t));
            set(&mut v.z[2], wi);
            set(&mut v.z[3], _mm256_permute2f128_pd::<0x31>(b, t));
            for (a, x) in v.d.iter_mut().zip([nr.0, nr.1, ni.0, ni.1]) {
                set(a, x);
            }
            set(&mut v.err, err);
            // Rebase possible, évasion, emballement.
            let (x, y) = (add(wr, nr.0), add(wi, ni.0));
            let (ar, ai) = (abs(nr.0), abs(ni.0));
            let near = _mm256_cmp_pd::<_CMP_LT_OQ>(add(abs(x), abs(y)), mul(factor, add(ar, ai)));
            let out = _mm256_cmp_pd::<_CMP_NLT_UQ>(add(mul(x, x), mul(y, y)), inner);
            let wild = _mm256_cmp_pd::<_CMP_NLT_UQ>(err, stop);
            let on = _mm256_castsi256_pd(_mm256_cmpeq_epi64(live, one));
            let mask = |x: R| _mm256_movemask_pd(_mm256_and_pd(x, on)) as u32;
            arrive |= mask(_mm256_or_pd(near, _mm256_or_pd(out, wild))) << h;
            // Saut permis par le rayon, ou sortie du domaine des voies.
            let from = _mm256_sub_epi64(m, one);
            let aligned = _mm256_cmpeq_epi64(_mm256_and_si256(from, phase), _mm256_setzero_si256());
            let slot = _mm256_and_si256(_mm256_srl_epi64(from, first), aligned);
            let r2 = _mm256_i64gather_pd::<8>(reach.as_ptr(), slot);
            let size = add(mul(nr.0, nr.0), mul(ni.0, ni.0));
            let fits = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(size, r2), _mm256_castsi256_pd(aligned));
            let tiny = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_max_pd(ar, ai), small);
            call |= mask(_mm256_or_pd(fits, tiny)) << h;
        }
        done += 1;
        if arrive | call != 0 || done == rounds {
            return (done, arrive, call);
        }
    }
}

/// Un fil : points de `queue` jusqu'à épuisement.
///
/// # Safety
/// AVX2 et FMA présents.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn drive(c: &Ctx, dcs: &[ComplexDDExp], queue: &AtomicUsize) -> Vec<(usize, LaneResult)> {
    let len = c.z.plain.len() as u64;
    let mut px = [Px::new(FREE, CxDd::ZERO); L];
    let mut v = Lanes::new();
    // Tour courant, dernier passage de chaque voie ici, et celui où elle doit
    // revenir (plafond, fin de référence).
    let (mut now, mut since, mut until) = (0u64, [0u64; L], [u64::MAX; L]);
    let (mut arrive, mut call) = (0u32, (1u32 << L) - 1);
    let mut busy = 0usize;
    let mut drained = false;
    let mut out = Vec::new();
    loop {
        let mut todo = arrive | call;
        while todo != 0 {
            let l = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            let p = &mut px[l];
            let mut end = None;
            if p.idx != FREE {
                let (re, im) = v.delta(l);
                p.d = CxDd::new(re, im, 0);
                p.n += (now - since[l]) as u32;
                p.m = v.m[l] as usize;
                let e = v.err[l];
                p.err = FloatExp::from_f64(if e.is_nan() { f64::MAX } else { e.min(f64::MAX) });
                if arrive >> l & 1 != 0 {
                    end = p.arrive(c);
                }
            }
            loop {
                if p.idx != FREE {
                    let Some(r) = end.take().or_else(|| p.settle(c)) else { break };
                    out.push((p.idx, r));
                    busy -= 1;
                }
                let next = if drained { dcs.len() } else { queue.fetch_add(1, Ordering::Relaxed) };
                let Some(&dc) = dcs.get(next) else {
                    drained = true;
                    *p = Px::new(FREE, CxDd::ZERO);
                    break;
                };
                *p = Px::new(next, CxDd::from_exp(dc));
                busy += 1;
                v.put_dc(l, p.dc.to_dd());
            }
            v.put(l, p.d.to_dd(), c.z.plain[p.m]);
            v.err[l] = p.err.to_f64();
            v.m[l] = p.m as u64;
            v.live[l] = (p.idx != FREE) as u64;
            since[l] = now;
            until[l] = if p.idx == FREE { u64::MAX } else { now + (len - 1 - p.m as u64).min((c.max - p.n) as u64) };
        }
        if busy == 0 {
            return out;
        }
        let stop = until.iter().fold(u64::MAX, |a, &b| a.min(b));
        let done;
        (done, arrive, call) = run(c, &mut v, stop - now);
        now += done;
        for l in 0..L {
            arrive |= ((until[l] <= now) as u32) << l;
        }
    }
}
