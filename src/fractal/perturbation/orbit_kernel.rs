//! Sommes de produits de chiffres signés de 49 bits (cf. `orbit_fixed`) : carré et
//! produit croisé complexes, quatre ou seize colonnes de front, AVX2 et FMA.
//!
//! Un facteur reste sous 2⁵⁰ et un produit sous 2¹⁰⁰ : les deux FMA sont exacts.
//! Une colonne d'au plus 1 024 produits ([`MAX_DIGITS`]), deux composantes
//! recombinées, reste sous 2⁶² : les sommes d'entiers ne débordent pas.

#![allow(clippy::too_many_arguments)]

use std::arch::x86_64::*;

use super::orbit_fixed::RADIX;

/// Chiffres de fraction au plus : au-delà une somme de colonne pourrait déborder.
pub(super) const MAX_DIGITS: usize = 1023;

/// Zéros de chaque côté d'un facteur : les lectures de seize chiffres débordent.
pub(super) const PAD: usize = 16;

/// `hi = a·b` arrondi au multiple de 2⁴⁹, décalé de `C1` ; `C2 − hi` donne le reste.
const C1: f64 = 1.5 * (1u128 << 101) as f64;
const LOW: f64 = 1.5 * (1u64 << 52) as f64;
const C2: f64 = C1 + LOW;

/// Sommes de produits de quatre colonnes : parties hautes, parties basses.
type Pair = [__m256i; 2];

#[inline(always)]
fn none() -> Pair {
    // SAFETY : motif de bits nul.
    unsafe { std::mem::zeroed() }
}

/// `acc += a·w` sur quatre colonnes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn product(acc: &mut Pair, a: __m256d, w: __m256d) {
    let hi = _mm256_fmadd_pd(a, w, _mm256_set1_pd(C1));
    let lo = _mm256_fmadd_pd(a, w, _mm256_sub_pd(_mm256_set1_pd(C2), hi));
    acc[0] = _mm256_add_epi64(acc[0], _mm256_castpd_si256(hi));
    acc[1] = _mm256_add_epi64(acc[1], _mm256_castpd_si256(lo));
}

/// `Σ a[i]·w[−i + ..]`, `i < count`, sur seize colonnes : le cœur du calcul. En
/// assembleur parce que le compilateur charge `w` une fois et le copie : un sixième
/// de micro-opérations en plus, sur une boucle que leur nombre borne.
///
/// # Safety
/// `a[0..count]` et `w[1−count..16]` lisibles.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows(a: *const f64, w: *const f64, count: usize) -> [Pair; 4] {
    let mut acc = [none(); 4];
    if count == 0 {
        return acc;
    }
    let [[h0, l0], [h1, l1], [h2, l2], [h3, l3]] = &mut acc;
    std::arch::asm!(
        "2:",
        "vbroadcastsd {x}, qword ptr [{a}]",
        "vmovupd {t}, ymmword ptr [{w}]",
        "vfmadd213pd {t}, {x}, {c1}",
        "vsubpd {u}, {c2}, {t}",
        "vfmadd231pd {u}, {x}, ymmword ptr [{w}]",
        "vpaddq {h0}, {h0}, {t}",
        "vpaddq {l0}, {l0}, {u}",
        "vmovupd {t}, ymmword ptr [{w} + 32]",
        "vfmadd213pd {t}, {x}, {c1}",
        "vsubpd {u}, {c2}, {t}",
        "vfmadd231pd {u}, {x}, ymmword ptr [{w} + 32]",
        "vpaddq {h1}, {h1}, {t}",
        "vpaddq {l1}, {l1}, {u}",
        "vmovupd {t}, ymmword ptr [{w} + 64]",
        "vfmadd213pd {t}, {x}, {c1}",
        "vsubpd {u}, {c2}, {t}",
        "vfmadd231pd {u}, {x}, ymmword ptr [{w} + 64]",
        "vpaddq {h2}, {h2}, {t}",
        "vpaddq {l2}, {l2}, {u}",
        "vmovupd {t}, ymmword ptr [{w} + 96]",
        "vfmadd213pd {t}, {x}, {c1}",
        "vsubpd {u}, {c2}, {t}",
        "vfmadd231pd {u}, {x}, ymmword ptr [{w} + 96]",
        "vpaddq {h3}, {h3}, {t}",
        "vpaddq {l3}, {l3}, {u}",
        "add {a}, 8",
        "sub {w}, 8",
        "dec {n}",
        "jnz 2b",
        a = inout(reg) a => _,
        w = inout(reg) w => _,
        n = inout(reg) count => _,
        x = out(ymm_reg) _,
        t = out(ymm_reg) _,
        u = out(ymm_reg) _,
        c1 = in(ymm_reg) _mm256_set1_pd(C1),
        c2 = in(ymm_reg) _mm256_set1_pd(C2),
        h0 = inout(ymm_reg) *h0,
        l0 = inout(ymm_reg) *l0,
        h1 = inout(ymm_reg) *h1,
        l1 = inout(ymm_reg) *l1,
        h2 = inout(ymm_reg) *h2,
        l2 = inout(ymm_reg) *l2,
        h3 = inout(ymm_reg) *h3,
        l3 = inout(ymm_reg) *l3,
        options(nostack, readonly),
    );
    acc
}

/// Retire les décalages de `count` produits et recombine :
/// `re = P₁ − P₂`, `im = P₃ − P₁ − P₂`. Rend (re haut, re bas, im haut, im bas).
#[inline]
#[target_feature(enable = "avx2,fma")]
fn gather(acc: [&Pair; 3], count: usize) -> [__m256i; 4] {
    // `re` : les décalages s'annulent. `im` : il en reste un, négatif.
    let (h, l) = ((count as u64).wrapping_mul(C1.to_bits()), (count as u64).wrapping_mul(LOW.to_bits()));
    let im = |p1, p2, p3, off: u64| {
        let v = _mm256_sub_epi64(_mm256_sub_epi64(p3, p1), p2);
        _mm256_add_epi64(v, _mm256_set1_epi64x(off as i64))
    };
    [
        _mm256_sub_epi64(acc[0][0], acc[1][0]),
        _mm256_sub_epi64(acc[0][1], acc[1][1]),
        im(acc[0][0], acc[1][0], acc[2][0], h),
        im(acc[0][1], acc[1][1], acc[2][1], l),
    ]
}

/// Quatre chiffres poids fort d'abord : `[x₁, x₂, x₃, suite₀]`.
#[inline]
#[target_feature(enable = "avx2")]
fn shift(x: __m256i, next: __m256i) -> __m256i {
    let mid = _mm256_permute2x128_si256::<0x21>(x, next);
    _mm256_alignr_epi8::<8>(mid, x)
}

/// Retenues d'une composante, du bloc de colonnes de poids faible vers le fort.
#[derive(Clone, Copy)]
struct Carry {
    high: __m256i,
    carry: __m256i,
}

impl Carry {
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn new() -> Self {
        Self { high: _mm256_setzero_si256(), carry: _mm256_setzero_si256() }
    }

    /// Chiffres de quatre colonnes : bas, plus haut de la colonne suivante, plus
    /// `add`, retenue d'un rang faite.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn digits(&mut self, high: __m256i, low: __m256i, add: __m256d) -> __m256d {
        let magic = _mm256_set1_pd(LOW);
        let add = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(add, magic)), _mm256_castpd_si256(magic));
        let v = _mm256_add_epi64(_mm256_add_epi64(low, add), shift(high, self.high));
        self.high = high;
        const OFF: i64 = (1 << 62) + (1 << (RADIX - 1));
        let t = _mm256_srli_epi64::<{ RADIX as i32 }>(_mm256_add_epi64(v, _mm256_set1_epi64x(OFF)));
        let c = _mm256_sub_epi64(t, _mm256_set1_epi64x(OFF >> RADIX));
        let rest = _mm256_sub_epi64(v, _mm256_slli_epi64::<{ RADIX as i32 }>(c));
        let d = _mm256_add_epi64(rest, shift(c, self.carry));
        self.carry = c;
        _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(d, _mm256_castpd_si256(magic))), magic)
    }
}

/// Quatre colonnes du carré de `x` à partir de `4·start + 4·B` : `acc`, somme des
/// paires i < 2·start, puis les paires restantes et la diagonale.
///
/// # Safety
/// `x[−1..2·(start + B) + 4·B + 4]` lisibles.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn diagonal<const B: usize>(mut acc: Pair, x: *const f64, start: usize) -> Pair {
    let (half, k) = (2 * start, 4 * start + 4 * B);
    for i in 0..2 * B {
        product(&mut acc, _mm256_broadcast_sd(&*x.add(half + i)), _mm256_loadu_pd(x.add(k - half - i)));
    }
    // Chaque paire compte deux fois.
    acc = [_mm256_add_epi64(acc[0], acc[0]), _mm256_add_epi64(acc[1], acc[1])];
    let x = x.add(half + 2 * B);
    product(&mut acc, _mm256_broadcast_sd(&*x), _mm256_mul_pd(_mm256_loadu_pd(x), _mm256_setr_pd(1.0, 2.0, 2.0, 2.0)));
    product(&mut acc, _mm256_broadcast_sd(&*x.add(1)), _mm256_mul_pd(_mm256_loadu_pd(x.sub(1)), _mm256_setr_pd(0.0, 0.0, 1.0, 2.0)));
    acc
}

/// Où va un carré : facteurs x, y, x + y ; constante ajoutée ; sortie.
struct Square {
    f: [*const f64; 3],
    c: [*const f64; 2],
    out: [*mut f64; 2],
    re: Carry,
    im: Carry,
}

impl Square {
    /// Range le bloc de colonnes `start + B` ; `rows` : produits déjà sommés,
    /// colonne par colonne.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn block<const B: usize>(&mut self, acc: [Pair; 3], start: usize, rows: usize) {
        let acc = [
            diagonal::<B>(acc[0], self.f[0], start),
            diagonal::<B>(acc[1], self.f[1], start),
            diagonal::<B>(acc[2], self.f[2], start),
        ];
        self.put([&acc[0], &acc[1], &acc[2]], start + B, 2 * (rows + 2 * B) + 2);
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn put(&mut self, acc: [&Pair; 3], block: usize, count: usize) {
        let [rh, rl, ih, il] = gather(acc, count);
        let k = 4 * block;
        _mm256_storeu_pd(self.out[0].add(k), self.re.digits(rh, rl, _mm256_loadu_pd(self.c[0].add(k))));
        _mm256_storeu_pd(self.out[1].add(k), self.im.digits(ih, il, _mm256_loadu_pd(self.c[1].add(k))));
    }

    /// Colonnes `0..4·blocks`, facteurs aux positions `0..=e`.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn run(&mut self, e: usize, blocks: usize) {
        let mut end = blocks;
        while end >= 4 {
            let start = end - 4;
            let (k, half) = (4 * start, 2 * start);
            let from = k.saturating_sub(e).min(half);
            let sum = |x: *const f64| rows(x.add(from), x.add(k - from), half - from);
            let [a, b, c] = [sum(self.f[0]), sum(self.f[1]), sum(self.f[2])];
            if half <= e {
                self.block::<3>([a[3], b[3], c[3]], start, half - from);
                self.block::<2>([a[2], b[2], c[2]], start, half - from);
                self.block::<1>([a[1], b[1], c[1]], start, half - from);
                self.block::<0>([a[0], b[0], c[0]], start, half - from);
            } else {
                for i in (0..4).rev() {
                    self.put([&none(), &none(), &none()], start + i, 0);
                }
            }
            end = start;
        }
        let zero = [none(); 3];
        if end > 2 {
            self.block::<2>(zero, 0, 0);
        }
        if end > 1 {
            self.block::<1>(zero, 0, 0);
        }
        if end > 0 {
            self.block::<0>(zero, 0, 0);
        }
    }

    /// Comme [`Square::run`], tout déroulé, facteurs de `4·N` chiffres.
    #[target_feature(enable = "avx2,fma")]
    unsafe fn small<const N: usize>(&mut self) {
        let zero = [none(); 3];
        macro_rules! blocks {
            ($($b:literal)*) => { $(if N > $b { self.block::<$b>(zero, 0, 0); })* };
        }
        blocks!(7 6 5 4 3 2 1 0);
    }
}

/// `z₀² + c` : colonnes `0..=n`. `f` : x, y, x + y (positions `0..=e`, bordés de
/// zéros) ; `out` et `c` : n + 1 chiffres arrondis au multiple de 4.
///
/// # Safety
/// AVX2 et FMA ; pointeurs valides sur `e + 1 + 2·PAD` (facteurs, comptés depuis le
/// chiffre 0) et `n + 1` arrondi à 4 (sorties).
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn square(f: [*const f64; 3], e: usize, n: usize, c: [*const f64; 2], out: [*mut f64; 2]) {
    let mut s = Square { f, c, out, re: Carry::new(), im: Carry::new() };
    if e < n {
        return s.run(e, n / 4 + 1);
    }
    match n / 4 {
        1 => s.small::<2>(),
        2 => s.small::<3>(),
        3 => s.small::<4>(),
        4 => s.small::<5>(),
        5 => s.small::<6>(),
        6 => s.small::<7>(),
        7 => s.small::<8>(),
        b => s.run(e, b + 1),
    }
}

/// `a·w + r` : colonnes `s..=n`, `a` aux positions `s..=e` (x, y, x + y), `w` aux
/// positions `0..=q`, bordé de zéros. `r` et `out` partent de la position `s`.
///
/// # Safety
/// Comme [`square`].
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn cross(a: [*const f64; 3], w: [*const f64; 3], s: usize, e: usize, q: usize, n: usize, r: [*const f64; 2], out: [*mut f64; 2]) {
    let (mut re, mut im) = (Carry::new(), Carry::new());
    let mut end = (n - s) / 4 + 1;
    while end > 0 {
        // Le dernier groupe, incomplet, refait des colonnes déjà rangées.
        let start = end.saturating_sub(4);
        let k = s + 4 * start;
        // Lignes utiles à un des blocs ; les autres y multiplient des zéros.
        let from = k.saturating_sub(q).max(s);
        let count = (e.min(k + 15) + 1).saturating_sub(from);
        let sum = |i: usize| rows(a[i].add(from - s), w[i].offset(k as isize - from as isize), count);
        let acc = [sum(0), sum(1), sum(2)];
        for b in (0..end - start).rev() {
            let [rh, rl, ih, il] = gather([&acc[0][b], &acc[1][b], &acc[2][b]], count);
            let at = 4 * (start + b);
            _mm256_storeu_pd(out[0].add(at), re.digits(rh, rl, _mm256_loadu_pd(r[0].add(at))));
            _mm256_storeu_pd(out[1].add(at), im.digits(ih, il, _mm256_loadu_pd(r[1].add(at))));
        }
        end = start;
    }
}

/// `out = k·a + b`.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(super) fn blend(out: &mut [f64], a: &[f64], b: &[f64], k: f64) {
    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *o = k * a + b;
    }
}
