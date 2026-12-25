//! Itération DIRECTE en virgule fixe, tracée, 8 pixels de front (2026-12-25).
//!
//! Dans le disque d'évasion toutes les valeurs d'une orbite sont bornées :
//! une virgule fixe suffit, sans normalisation ni exposant. Un nombre est une
//! suite de `N` chiffres SIGNÉS de 28 bits (un de partie entière, `N − 1` de
//! partie fractionnaire), un chiffre par vecteur de 8 voies. Les produits
//! 28×28 bits tiennent dans 64 bits avec assez de place pour sommer des
//! colonnes entières sans retenue ; `z² + c` ne demande donc que trois carrés
//! — x², y² et (x + y)² − x² − y² = 2xy — et UNE propagation de retenue par
//! composante. Aucun branchement, aucune instruction flottante hors de la
//! borne d'erreur, donc aucun besoin de FMA.
//!
//! Garantie : celle des autres étages directs (`direct_dd`), avec une erreur
//! d'arrondi ABSOLUE. Unité `u = 2^(−28·(N−1))` ; colonnes gardées : toutes
//! celles de poids ≥ `2⁻²⁸ u`. Chiffres |d| ≤ 2²⁷ (2²⁸ pour x + y) : une
//! colonne ignorée de rang `k` pèse au plus `(k+1)·2⁵⁶·2^(28(k−N+1)) u`, soit
//! au total moins de `1,01·N u` pour (x + y)² et `0,26·N u` pour x² et y² ;
//! par pas, en module, moins de `2·N u` arrondi final et troncature de `c`
//! compris — compté [`step_ulps`] = `4·N`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use num_complex::Complex64;
use rayon::prelude::*;

use super::direct_dd::{phases_supported, DirectDdResult, E_MAX, NORM_REL};
use super::interp_batch::phase_shape;
use super::{Op, Phase};
#[cfg(target_arch = "x86_64")]
use crate::fractal::eft;

/// Voies par lot.
pub const LANES: usize = 8;
/// Bits par chiffre.
const B: u32 = 28;
/// Rayon d'évasion et |c| maximaux : `(|x| + |y|)²` < 2²⁶.
const MAX_ABS: f64 = 1000.0;
/// Partie d'un nombre au-delà de ses trois chiffres de tête, lus par la norme
/// f64 : ≤ 2⁻⁵⁷·1,01.
const TAIL: f64 = 1.0 / (1u64 << 56) as f64;

type Row = [i64; LANES];

/// Bits de partie fractionnaire à `n` chiffres.
pub const fn frac_bits(n: usize) -> u32 {
    B * (n as u32 - 1)
}

/// Unité de dernière place à `n` chiffres.
pub fn ulp(n: usize) -> f64 {
    2f64.powi(-(frac_bits(n) as i32))
}

/// Erreur d'arrondi d'un pas, en unités de dernière place.
fn step_ulps(n: usize) -> f64 {
    4.0 * n as f64
}

/// Chiffres d'une valeur GMP, tronquée à l'unité ; `None` hors du domaine.
pub fn digits<const N: usize>(v: &rug::Float) -> Option<[i64; N]> {
    if !v.is_finite() || !(v.to_f64().abs() < MAX_ABS) {
        return None;
    }
    let scaled = rug::Float::with_val(v.prec().max(64), v << frac_bits(N));
    let (mut int, _) = scaled.to_integer_round(rug::float::Round::Zero)?;
    let neg = int < 0;
    int.abs_mut();
    let mut out = [0i64; N];
    let mut carry = 0i64;
    for d in out.iter_mut() {
        let mut t = (int.to_u64_wrapping() & ((1 << B) - 1)) as i64 + carry;
        int >>= B;
        carry = (t >= 1 << (B - 1)) as i64;
        t -= carry << B;
        *d = if neg { -t } else { t };
    }
    Some(out)
}

#[inline(always)]
fn row(f: impl Fn(usize) -> i64) -> Row {
    let mut r = [0; LANES];
    for (l, r) in r.iter_mut().enumerate() {
        *r = f(l);
    }
    r
}

/// Un vecteur de 8 entiers 64 bits. Deux écritures des MÊMES opérations
/// entières : `[i64; 8]` (portable) et deux registres AVX2 — l'autovectorisation
/// de grands blocs déroulés s'effondre au-delà de ~10 chiffres (`imul`
/// scalaires, ×4 à ×8).
trait Lanes: Copy {
    /// Dérouler le carré (cf. [`sqr_step`]).
    const UNROLL: bool;
    fn load(r: &Row) -> Self;
    fn store(self) -> Row;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    /// Produit de deux opérandes tenant dans 32 bits signés.
    fn mul(self, o: Self) -> Self;
    /// `self · 2^B`.
    fn up(self) -> Self;
    /// Retenue arrondie `(t + 2²⁷) >> 28` pour |t| < 2⁶², décalage
    /// arithmétique écrit en logique (`vpsraq` n'existe pas en AVX2).
    fn carry(self) -> Self;
    /// `−self` sur les voies où `m` vaut −1, `self` où il vaut 0.
    fn neg_if(self, m: Self) -> Self;
}

impl Lanes for Row {
    const UNROLL: bool = false;
    #[inline(always)]
    fn load(r: &Row) -> Self {
        *r
    }
    #[inline(always)]
    fn store(self) -> Row {
        self
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        row(|l| self[l].wrapping_add(o[l]))
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        row(|l| self[l].wrapping_sub(o[l]))
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        row(|l| (self[l] as i32 as i64).wrapping_mul(o[l] as i32 as i64))
    }
    #[inline(always)]
    fn up(self) -> Self {
        row(|l| self[l] << B)
    }
    #[inline(always)]
    fn carry(self) -> Self {
        row(|l| (self[l].wrapping_add(BIAS) as u64 >> B) as i64 - (1 << (62 - B)))
    }
    #[inline(always)]
    fn neg_if(self, m: Self) -> Self {
        row(|l| (self[l] ^ m[l]).wrapping_sub(m[l]))
    }
}

const BIAS: i64 = (1 << 62) + (1 << (B - 1));

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Lanes, Row, B, BIAS};
    use std::arch::x86_64::*;

    /// Deux registres AVX2. N'est construit que dans `drive_avx2`.
    #[derive(Clone, Copy)]
    pub(super) struct Ymm([__m256i; 2]);

    // SAFETY (tous les blocs) : intrinsèques AVX2 sans accès mémoire,
    // atteintes seulement depuis `drive_avx2`, donc après détection d'AVX2.
    impl Lanes for Ymm {
        const UNROLL: bool = true;
        #[inline(always)]
        fn load(r: &Row) -> Self {
            Ymm(bytemuck::cast(*r))
        }
        #[inline(always)]
        fn store(self) -> Row {
            bytemuck::cast(self.0)
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Ymm(unsafe { [_mm256_add_epi64(self.0[0], o.0[0]), _mm256_add_epi64(self.0[1], o.0[1])] })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Ymm(unsafe { [_mm256_sub_epi64(self.0[0], o.0[0]), _mm256_sub_epi64(self.0[1], o.0[1])] })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            Ymm(unsafe { [_mm256_mul_epi32(self.0[0], o.0[0]), _mm256_mul_epi32(self.0[1], o.0[1])] })
        }
        #[inline(always)]
        fn up(self) -> Self {
            // Pas de `[_; 2]::map` ici : il reste un APPEL par registre
            // (×3 sur l'itération entière).
            let [a, b] = self.0;
            Ymm(unsafe { [_mm256_slli_epi64::<{ B as i32 }>(a), _mm256_slli_epi64::<{ B as i32 }>(b)] })
        }
        #[inline(always)]
        fn carry(self) -> Self {
            let [a, b] = self.0;
            Ymm(unsafe {
                let (bias, off) = (_mm256_set1_epi64x(BIAS), _mm256_set1_epi64x(1 << (62 - B)));
                [
                    _mm256_sub_epi64(_mm256_srli_epi64::<{ B as i32 }>(_mm256_add_epi64(a, bias)), off),
                    _mm256_sub_epi64(_mm256_srli_epi64::<{ B as i32 }>(_mm256_add_epi64(b, bias)), off),
                ]
            })
        }
        #[inline(always)]
        fn neg_if(self, m: Self) -> Self {
            Ymm(unsafe { [_mm256_xor_si256(self.0[0], m.0[0]), _mm256_xor_si256(self.0[1], m.0[1])] }).sub(m)
        }
    }
}

/// Colonne `k` du carré de `a` (somme des `a[i]·a[k−i]`).
#[inline(always)]
fn sqr_col<const N: usize, V: Lanes>(k: usize, a: &[V; N]) -> V {
    let mut acc = a[0].sub(a[0]);
    for i in (k + 1).saturating_sub(N)..k.div_ceil(2) {
        acc = acc.add(a[i].mul(a[k - i]));
    }
    acc = acc.add(acc);
    if k % 2 == 0 {
        acc = acc.add(a[k / 2].mul(a[k / 2]));
    }
    acc
}

/// `x ← x² − y²`, `y ← 2xy`.
#[inline(always)]
fn sqr_step<const N: usize, V: Lanes>(x: &mut [V; N], y: &mut [V; N]) {
    let (a, b) = (*x, *y);
    let s: [V; N] = std::array::from_fn(|i| a[i].add(b[i]));
    let zero = a[0].sub(a[0]);
    let (mut cr, mut ci) = (zero, zero);
    // Colonne N − 1 + m du produit → chiffre m ; une colonne de garde.
    macro_rules! column {
        ($k:expr) => {
            let (p, q) = (sqr_col($k, &a), sqr_col($k, &b));
            let tr = p.sub(q).add(cr);
            let ti = sqr_col($k, &s).sub(p.add(q)).add(ci);
            cr = tr.carry();
            ci = ti.carry();
            if $k + 1 >= N {
                x[$k + 1 - N] = tr.sub(cr.up());
                y[$k + 1 - N] = ti.sub(ci.up());
            }
        };
    }
    // Indice de colonne CONSTANT : LLVM déroule les produits, sans les sorties
    // de boucle mal prédites (−35 % à 224 et 476 b). Borné à 18 chiffres et
    // aux intrinsèques : au-delà, et pour la version portable, le gain ne vaut
    // pas la compilation (tout dérouler la faisait passer de 2 à plus de
    // 10 minutes).
    macro_rules! unrolled {
        ($($k:literal)*) => {$( if $k + 2 >= N && $k < 2 * N - 1 { column!($k); } )*};
    }
    if V::UNROLL && N <= 18 {
        unrolled!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34);
    } else {
        for k in N - 2..2 * N - 1 {
            column!(k);
        }
    }
}

/// Colonne `k` du produit `a·b`.
#[inline(always)]
fn mul_col<const N: usize, V: Lanes>(k: usize, a: &[V; N], b: &[V; N]) -> V {
    let mut acc = a[0].sub(a[0]);
    for i in (k + 1).saturating_sub(N)..N.min(k + 1) {
        acc = acc.add(a[i].mul(b[k - i]));
    }
    acc
}

/// `(x, y) ← (x, y)·(u, v)`, trois produits (Karatsuba). Mêmes colonnes et
/// même borne d'arrondi que [`sqr_step`].
#[inline(always)]
fn mul_step<const N: usize, V: Lanes>(x: &mut [V; N], y: &mut [V; N], u: &[V; N], v: &[V; N]) {
    let (a, b) = (*x, *y);
    let s: [V; N] = std::array::from_fn(|i| a[i].add(b[i]));
    let t: [V; N] = std::array::from_fn(|i| u[i].add(v[i]));
    let zero = a[0].sub(a[0]);
    let (mut cr, mut ci) = (zero, zero);
    for k in N - 2..2 * N - 1 {
        let (p, q) = (mul_col(k, &a, u), mul_col(k, &b, v));
        let tr = p.sub(q).add(cr);
        let ti = mul_col(k, &s, &t).sub(p.add(q)).add(ci);
        cr = tr.carry();
        ci = ti.carry();
        if k + 1 >= N {
            x[k + 1 - N] = tr.sub(cr.up());
            y[k + 1 - N] = ti.sub(ci.up());
        }
    }
}

/// `a ← a + c`, chiffres ramenés à |d| ≤ 2²⁷.
#[inline(always)]
fn add_step<const N: usize, V: Lanes>(a: &mut [V; N], c: &[V; N]) {
    let mut cy = a[0].sub(a[0]);
    for i in 0..N {
        let t = a[i].add(c[i]).add(cy);
        cy = t.carry();
        a[i] = t.sub(cy.up());
    }
}

#[inline(always)]
fn neg_step<const N: usize, V: Lanes>(a: &mut [V; N]) {
    for d in a.iter_mut() {
        *d = d.sub(*d).sub(*d);
    }
}

/// `a ← |a|` : le signe est celui du premier chiffre non nul, donc celui de
/// [`head`] sauf valeur minuscule (chiffres de tête nuls).
#[inline(always)]
fn abs_step<const N: usize, V: Lanes>(a: &mut [V; N]) {
    let h = head(a);
    let mut m = row(|l| -((h[l].to_bits() >> 63) as i64)); // −1 si négatif
    let mut tiny = false;
    for h in h {
        tiny |= h.abs() <= TAIL;
    }
    if tiny {
        for l in 0..LANES {
            let top = a.iter().rev().map(|d| d.store()[l]).find(|&d| d != 0);
            m[l] = -((top.unwrap_or(0) < 0) as i64);
        }
    }
    let m = V::load(&m);
    for d in a.iter_mut() {
        *d = d.neg_if(m);
    }
}

/// Valeur f64 des trois chiffres de tête (erreur ≤ [`TAIL`] + 2⁻⁵² relatif).
#[inline(always)]
fn head<const N: usize, V: Lanes>(a: &[V; N]) -> [f64; LANES] {
    // i64 → f64 pour |d| < 2⁵¹ : addition entière puis soustraction flottante
    // de 1,5·2⁵² (`vcvtqq2pd` n'existe pas en AVX2).
    let f = |d: i64| f64::from_bits(d.wrapping_add(0x4338_0000_0000_0000) as u64) - 6_755_399_441_055_744.0;
    const W1: f64 = 1.0 / (1u64 << B) as f64;
    let (p, q, t) = (a[N - 1].store(), a[N - 2].store(), a[N - 3].store());
    let mut r = [0.0; LANES];
    for l in 0..LANES {
        r[l] = f(p[l]) + W1 * (f(q[l]) + W1 * f(t[l]));
    }
    r
}

/// Écrit la voie `l` d'un nombre.
#[inline(always)]
fn set_lane<const N: usize, V: Lanes>(a: &mut [V; N], l: usize, v: &[i64; N]) {
    for (d, &v) in a.iter_mut().zip(v) {
        let mut r = d.store();
        r[l] = v;
        *d = V::load(&r);
    }
}

/// La phase et le rayon d'évasion tiennent-ils dans la virgule fixe ? Pour
/// une puissance `d`, `(|x| + |y|)·(|u| + |v|) ≤ 2·κ·R^d` doit rester sous
/// 2²⁶ (R = 25 : d ≤ 5).
pub fn supported(phase: &[Phase], bailout: f64) -> bool {
    phases_supported(phase)
        && bailout > 0.0
        && bailout <= MAX_ABS
        && phase.iter().filter_map(phase_shape).all(|s| {
            2.0 * s.scale.max(1.0) * bailout.powi(s.degree as i32) < (1u32 << 26) as f64
        })
}

/// File de points commune aux fils ; vide dès que `cancel` est levé.
struct Queue<'a> {
    next: AtomicUsize,
    cancel: &'a AtomicBool,
}

impl<'a> Queue<'a> {
    fn new(cancel: &'a AtomicBool) -> Self {
        Queue { next: AtomicUsize::new(0), cancel }
    }

    fn pop(&self) -> usize {
        if self.cancel.load(Ordering::Relaxed) {
            return usize::MAX;
        }
        self.next.fetch_add(1, Ordering::Relaxed)
    }
}

/// Itère `phase` sur `points` (chiffres de [`digits`]) : même sémantique de
/// compte et même garantie que `direct_dd::iterate_direct_dd`. `julia` : le
/// point est le `z` de départ et `other` la constante ; sinon l'inverse.
#[inline(always)]
fn drive<const N: usize, V: Lanes>(
    phase: &[Phase],
    points: &[([i64; N], [i64; N])],
    queue: &Queue,
    other: ([i64; N], [i64; N]),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
) -> Vec<(usize, DirectDdResult)> {
    const FREE: usize = usize::MAX;
    const L: usize = LANES;
    let res = |iteration: u32, x: f64, y: f64, reliable: bool| DirectDdResult {
        iteration,
        z: Complex64::new(x, y),
        reliable,
    };
    let mut out = Vec::new();
    let b2 = bailout * bailout;
    let near_lo = (bailout - 2.0 * E_MAX).max(0.0);
    let near2 = near_lo * near_lo;
    let local = step_ulps(N) * ulp(N);
    // Point de départ tronqué (Julia : le pixel).
    let e0 = 2.0 * ulp(N);
    let escaped = |n: f64, e: f64| n * (1.0 - NORM_REL) - TAIL - e >= bailout;
    let near = |n: f64, e: f64| n * (1.0 + NORM_REL) + TAIL + e >= bailout;

    let zero = [V::load(&[0; L]); N];
    let (mut x, mut y, mut cx, mut cy) = (zero, zero, zero, zero);
    let (mut n2, mut e) = ([0.0f64; L], [0.0f64; L]);
    let (mut xh, mut yh) = ([0.0f64; L], [0.0f64; L]);
    let mut it = [0u32; L];
    let mut idx = [FREE; L];
    let mut drained = false;
    // Phase courante (cf. `direct_simd::iterate_lanes`).
    let mut ph = 0usize;
    // Facteurs `Rot` de chaque phase, en chiffres (tronqués à l'unité).
    let rots: Vec<Vec<([V; N], [V; N])>> = phase
        .iter()
        .map(|p| {
            let digit = |v: f64| {
                let d = digits::<N>(&rug::Float::with_val(64, v)).unwrap_or([0; N]);
                std::array::from_fn(|i| V::load(&[d[i]; L]))
            };
            let one = |op: &Op| match op {
                Op::Rot { cos_theta, sin_theta } => (digit(*cos_theta), digit(*sin_theta)),
                _ => (zero, zero),
            };
            p.ops.iter().map(one).collect()
        })
        .collect();
    // Facteur du dernier `Store` : valeur, |·|² et borne d'erreur.
    let (mut sx, mut sy, mut sn, mut se) = (zero, zero, n2, e);
    loop {
        // Plafond atteint, puis recharge des voies libres.
        for l in 0..L {
            while idx[l] == FREE || it[l] >= iteration_max {
                if idx[l] != FREE {
                    out.push((idx[l], res(it[l], xh[l], yh[l], true)));
                    idx[l] = FREE;
                }
                // File vide : ne plus toucher au compteur partagé (une voie
                // libre le retaperait à chaque tour, sur tous les fils).
                if drained || ph != 0 {
                    break;
                }
                let next = queue.pop();
                let Some(&p) = points.get(next) else {
                    drained = true;
                    break;
                };
                let (z0, c) = if julia { (p, other) } else { (other, p) };
                set_lane(&mut x, l, &z0.0);
                set_lane(&mut y, l, &z0.1);
                set_lane(&mut cx, l, &c.0);
                set_lane(&mut cy, l, &c.1);
                (xh[l], yh[l]) = (head(&x)[l], head(&y)[l]);
                n2[l] = xh[l] * xh[l] + yh[l] * yh[l];
                (e[l], it[l]) = (e0, 0);
                let n = n2[l].sqrt();
                if near(n, e0) {
                    out.push((next, res(0, xh[l], yh[l], n2[l] >= b2 && escaped(n, e0))));
                } else {
                    idx[l] = next;
                }
            }
        }
        if idx.iter().all(|&k| k == FREE) {
            if drained {
                return out;
            }
            ph = 0;
            continue;
        }
        let (ops, rots) = (&phase[ph].ops, &rots[ph]);
        ph = if ph + 1 == phase.len() { 0 } else { ph + 1 };
        // Module à jour (`n2`) ? Il l'est en entrée, abs et neg le gardent.
        let mut fresh = true;
        for (k, op) in ops.iter().enumerate() {
            if !fresh && matches!(op, Op::Sqr | Op::Mul | Op::Rot { .. } | Op::Store) {
                fresh = true;
                (xh, yh) = (head(&x), head(&y));
                for l in 0..L {
                    n2[l] = xh[l] * xh[l] + yh[l] * yh[l];
                }
            }
            match op {
                Op::Store => (sx, sy, sn, se) = (x, y, n2, e),
                Op::Mul => {
                    for l in 0..L {
                        let (n, s) = (n2[l].sqrt() + TAIL, sn[l].sqrt() + TAIL);
                        e[l] = e[l] * (s + se[l]) + n * se[l] + local;
                    }
                    mul_step(&mut x, &mut y, &sx, &sy);
                    fresh = false;
                }
                Op::Rot { cos_theta, sin_theta } => {
                    let k_abs = cos_theta.hypot(*sin_theta) * (1.0 + 1e-15);
                    for l in 0..L {
                        e[l] = e[l] * k_abs + 2.0 * ulp(N) * (n2[l].sqrt() + TAIL) + local;
                    }
                    mul_step(&mut x, &mut y, &rots[k].0, &rots[k].1);
                    fresh = false;
                }
                Op::Sqr => {
                    for l in 0..L {
                        e[l] = e[l] * (2.0 * (n2[l].sqrt() + TAIL) + e[l]) + local;
                    }
                    sqr_step(&mut x, &mut y);
                    fresh = false;
                }
                Op::AbsX => abs_step(&mut x),
                Op::AbsY => abs_step(&mut y),
                Op::NegX => neg_step(&mut x),
                Op::NegY => neg_step(&mut y),
                Op::Add => {
                    add_step(&mut x, &cx);
                    add_step(&mut y, &cy);
                    for l in 0..L {
                        e[l] += local;
                        it[l] += 1;
                    }
                }
            }
        }
        (xh, yh) = (head(&x), head(&y));
        let mut stop = 0u64;
        for l in 0..L {
            n2[l] = xh[l] * xh[l] + yh[l] * yh[l];
            stop |= (!(n2[l] < near2) | !(e[l] < E_MAX)) as u64;
        }
        if stop == 0 {
            continue;
        }
        for l in 0..L {
            let n = n2[l].sqrt();
            let verdict = if n2[l] >= b2 {
                Some(e[l] < E_MAX.max(0.01 * n) && escaped(n, e[l]))
            } else if !(e[l] < E_MAX) || near(n, e[l]) {
                Some(false)
            } else {
                None
            };
            let Some(ok) = verdict else { continue };
            if idx[l] != FREE {
                out.push((idx[l], res(it[l], xh[l], yh[l], ok)));
                idx[l] = FREE;
            }
            // Voie arrêtée : ramenée à 0, une orbite évadée déborderait.
            for a in [&mut x, &mut y, &mut cx, &mut cy] {
                set_lane(a, l, &[0; N]);
            }
            (n2[l], e[l], it[l]) = (0.0, 0.0, 0);
        }
    }
}

/// Itère `points` sur tous les fils, qui tirent d'une file COMMUNE (par
/// paquets fixes, un pixel long laissait sept voies vides). Entiers et voies
/// indépendantes : sortie identique au bit près quels que soient le nombre de
/// fils et le jeu d'instructions. Hors domaine ([`supported`]) : rien de
/// garanti. `cancel` levé : plus aucun point n'est commencé.
pub fn iterate<const N: usize>(
    phase: &[Phase],
    points: &[([i64; N], [i64; N])],
    other: ([i64; N], [i64; N]),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    cancel: &AtomicBool,
) -> Vec<DirectDdResult> {
    let none = DirectDdResult { iteration: 0, z: Complex64::new(0.0, 0.0), reliable: false };
    let mut out = vec![none; points.len()];
    if points.is_empty() || !supported(phase, bailout) {
        return out;
    }
    let queue = Queue::new(cancel);
    let parts: Vec<_> = (0..rayon::current_num_threads().clamp(1, points.len()))
        .into_par_iter()
        .with_max_len(1)
        .map(|_| worker(phase, points, &queue, other, julia, iteration_max, bailout))
        .collect();
    for (k, r) in parts.into_iter().flatten() {
        out[k] = r;
    }
    out
}

fn worker<const N: usize>(
    phase: &[Phase],
    points: &[([i64; N], [i64; N])],
    queue: &Queue,
    other: ([i64; N], [i64; N]),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
) -> Vec<(usize, DirectDdResult)> {
    #[cfg(target_arch = "x86_64")]
    if cfg!(all(target_feature = "avx2", target_feature = "fma")) || eft::avx2_fma_dispatch() {
        // SAFETY : `avx2` et `fma` présents (cible de compilation, sinon
        // détection `cpuid` lue une fois).
        return unsafe { drive_avx2(phase, points, queue, other, julia, iteration_max, bailout) };
    }
    drive::<N, Row>(phase, points, queue, other, julia, iteration_max, bailout)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn drive_avx2<const N: usize>(
    phase: &[Phase],
    points: &[([i64; N], [i64; N])],
    queue: &Queue,
    other: ([i64; N], [i64; N]),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
) -> Vec<(usize, DirectDdResult)> {
    drive::<N, avx2::Ymm>(phase, points, queue, other, julia, iteration_max, bailout)
}

#[cfg(test)]
#[path = "direct_fixed_tests.rs"]
mod tests;
