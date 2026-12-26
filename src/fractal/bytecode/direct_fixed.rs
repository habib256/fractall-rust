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
//! celles de poids ≥ `2⁻²⁸ u`. Chiffres |d| ≤ 2²⁷ (+1 après [`fold_add`], 2²⁸
//! pour x + y) : une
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

mod maps;

/// Ce qu'une orbite itère.
#[derive(Clone, Copy)]
pub enum Map<'a> {
    /// Phases polynomiales, cycliques.
    Phases(&'a [Phase]),
    /// `(z ∓ 1)·c` selon le signe de `Re z` ; le point est `z₀`, et `c` aussi
    /// hors Julia.
    Barnsley,
    /// `z^k·√z + c`, k ≥ 2.
    HalfPower(u32),
}

impl Map<'_> {
    /// La carte tient-elle dans la virgule fixe pour ce rayon d'évasion ?
    pub fn supported(self, bailout: f64) -> bool {
        match self {
            Map::Phases(phase) => supported(phase, bailout),
            Map::Barnsley => bailout > 0.0 && bailout <= MAX_ABS,
            Map::HalfPower(k) => {
                k >= 2 && bailout > 0.0 && 2.0 * bailout.powf(k as f64 + 0.5) < (1u32 << 26) as f64
            }
        }
    }

    /// Chiffres au plus : la borne de la racine se compte à `2^−bits/2`.
    pub fn widest(self) -> usize {
        match self {
            Map::HalfPower(_) => maps::MID,
            _ => WIDEST,
        }
    }
}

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
///
/// Sous-normale puis NULLE au-delà de 38 chiffres : les bornes d'erreur se
/// comptent donc en unités du palier, jamais en valeur absolue.
pub fn ulp(n: usize) -> f64 {
    let bits = frac_bits(n) as i32;
    2f64.powi(-(bits / 2)) * 2f64.powi(-(bits - bits / 2))
}

/// Erreur d'arrondi d'un pas, en unités de dernière place.
fn step_ulps(n: usize) -> f64 {
    4.0 * n as f64
}

/// Chiffres d'une valeur GMP, tronquée à l'unité ; `None` hors du domaine.
pub fn digits<const N: usize>(v: &rug::Float) -> Option<[i64; N]> {
    let mut out = [0i64; N];
    write_digits(v, &mut out).then_some(out)
}

/// [`digits`], largeur connue à l'exécution.
pub fn digits_of(v: &rug::Float, n: usize) -> Option<Vec<i64>> {
    let mut out = vec![0i64; n];
    write_digits(v, &mut out).then_some(out)
}

fn write_digits(v: &rug::Float, out: &mut [i64]) -> bool {
    if !v.is_finite() || !(v.to_f64().abs() < MAX_ABS) {
        return false;
    }
    let scaled = rug::Float::with_val(v.prec().max(64), v << frac_bits(out.len()));
    let Some((mut int, _)) = scaled.to_integer_round(rug::float::Round::Zero) else { return false };
    let neg = int < 0;
    int.abs_mut();
    let mut carry = 0i64;
    for d in out.iter_mut() {
        let mut t = (int.to_u64_wrapping() & ((1 << B) - 1)) as i64 + carry;
        int >>= B;
        carry = (t >= 1 << (B - 1)) as i64;
        t -= carry << B;
        *d = if neg { -t } else { t };
    }
    true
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
    /// Quatre des huit voies : un registre AVX2.
    type Half: Half;
    fn halves(self) -> [Self::Half; 2];
    fn join(h: [Self::Half; 2]) -> Self;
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
    /// Retenue arrondie `(t + 2²⁷) >> 28` pour |t| < 2⁶³ − 2²⁷, décalage
    /// arithmétique écrit en logique (`vpsraq` n'existe pas en AVX2).
    fn carry(self) -> Self;
    /// `−self` sur les voies où `m` vaut −1, `self` où il vaut 0.
    fn neg_if(self, m: Self) -> Self;
    /// [`sqr_step`] sans `c` et [`mul_step`], HORS LIGNE : la racine en appelle
    /// une dizaine, les fondre toutes prenait plus de 5 minutes à compiler.
    #[inline(never)]
    fn sqr_call<const N: usize>(x: &mut [Self; N], y: &mut [Self; N], lo: usize, work: &mut Work<Self::Half, N>) {
        let zero = [Self::load(&[0; LANES]); N];
        sqr_step(x, y, (&zero, &zero), lo, work);
    }
    #[inline(never)]
    fn mul_call<const N: usize>(x: &mut [Self; N], y: &mut [Self; N], u: &[Self; N], v: &[Self; N], lo: usize) {
        mul_step(x, y, u, v, lo);
    }
}

/// Les opérations de [`Lanes`] dont le carré long a besoin, sur 4 voies.
trait Half: Copy {
    const ZERO: Self;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    /// Retenue, puis chiffre restant.
    fn split(self) -> (Self, Self);
    /// [`Half::split`] de `self` + la retenue `s` d'avant, dans une chaîne : la
    /// retenue y circule décalée de [`NO_CARRY`], ce qui laisse une addition et
    /// un décalage par chiffre sur le chemin critique au lieu de quatre
    /// opérations.
    fn chain(self, s: Self) -> (Self, Self);
    fn splat(v: i64) -> Self;
    /// [`square_columns`], à taille connue du compilateur quand c'est possible.
    #[inline(always)]
    fn square(a: &[Self], out: &mut [Self]) {
        square_columns(a, out);
    }
}

/// Retenue nulle de [`Half::chain`].
const NO_CARRY: i64 = 1 << (63 - B);

impl Half for [i64; 4] {
    #[inline(always)]
    fn splat(v: i64) -> Self {
        [v; 4]
    }
    #[inline(always)]
    fn chain(self, s: Self) -> (Self, Self) {
        let t: Self = std::array::from_fn(|l| self[l].wrapping_add(BIAS.wrapping_sub(NO_CARRY)).wrapping_add(s[l]));
        (t.map(|t| (t as u64 >> B) as i64), t.map(|t| (t & ((1 << B) - 1)) - (1 << (B - 1))))
    }
    const ZERO: Self = [0; 4];
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        std::array::from_fn(|l| self[l].wrapping_add(o[l]))
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        std::array::from_fn(|l| self[l].wrapping_sub(o[l]))
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        std::array::from_fn(|l| (self[l] as i32 as i64).wrapping_mul(o[l] as i32 as i64))
    }
    #[inline(always)]
    fn split(self) -> (Self, Self) {
        let c = self.map(|t| (t.wrapping_add(BIAS) as u64 >> B) as i64 - (1 << (63 - B)));
        (c, std::array::from_fn(|l| self[l].wrapping_sub(c[l] << B)))
    }
}

impl Lanes for Row {
    type Half = [i64; 4];
    #[inline(always)]
    fn halves(self) -> [[i64; 4]; 2] {
        bytemuck::cast(self)
    }
    #[inline(always)]
    fn join(h: [[i64; 4]; 2]) -> Self {
        bytemuck::cast(h)
    }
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
        row(|l| (self[l].wrapping_add(BIAS) as u64 >> B) as i64 - (1 << (63 - B)))
    }
    #[inline(always)]
    fn neg_if(self, m: Self) -> Self {
        row(|l| (self[l] ^ m[l]).wrapping_sub(m[l]))
    }
}

const BIAS: i64 = i64::MIN + (1 << (B - 1));

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{mul_step, sqr_step, square_columns, square_unrolled, Half, Lanes, Row, Work, B, BIAS, NO_CARRY};
    use std::arch::x86_64::*;

    /// Deux registres AVX2. N'est construit que dans `drive_avx2`.
    #[derive(Clone, Copy)]
    pub(super) struct Ymm([__m256i; 2]);

    /// Un registre AVX2, mêmes conditions que [`Ymm`].
    #[derive(Clone, Copy)]
    pub(super) struct Quad(__m256i);

    // SAFETY (tous les blocs) : intrinsèques AVX2 sans accès mémoire,
    // atteintes seulement depuis `drive_avx2`, donc après détection d'AVX2.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn sqr_avx2<const N: usize>(x: &mut [Ymm; N], y: &mut [Ymm; N], lo: usize, work: &mut Work<Quad, N>) {
        let zero = [Ymm::load(&[0; 8]); N];
        sqr_step(x, y, (&zero, &zero), lo, work);
    }

    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn mul_avx2<const N: usize>(x: &mut [Ymm; N], y: &mut [Ymm; N], u: &[Ymm; N], v: &[Ymm; N], lo: usize) {
        mul_step(x, y, u, v, lo);
    }

    /// Colonnes d'un carré de `N` chiffres, déroulées. Une FONCTION par taille,
    /// appelée six fois par pas : recopié dans le pas, le déroulage prenait dix
    /// minutes à compiler au-delà de 18 chiffres ; laissé en boucles, un tiers
    /// du temps passait en indices.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma")]
    fn square_fixed<const N: usize>(a: &[Quad; N], out: &mut [Quad]) {
        square_unrolled(a, out);
    }

    impl Half for Quad {
        #[inline(always)]
        fn square(a: &[Self], out: &mut [Self]) {
            macro_rules! sizes {
                ($($n:literal)*) => {
                    match a.len() {
                        $($n => if let Ok(a) = a.try_into() {
                            // SAFETY : cf. plus haut.
                            unsafe { square_fixed::<$n>(a, out) }
                        },)*
                        _ => square_columns(a, out),
                    }
                };
            }
            sizes!(13 18 20 22 24 28 32 36 43 44 50 54 59 66 69 80);
        }
        const ZERO: Self = Quad(unsafe { std::mem::transmute::<[i64; 4], __m256i>([0; 4]) });
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            Quad(unsafe { _mm256_add_epi64(self.0, o.0) })
        }
        #[inline(always)]
        fn sub(self, o: Self) -> Self {
            Quad(unsafe { _mm256_sub_epi64(self.0, o.0) })
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            Quad(unsafe { _mm256_mul_epi32(self.0, o.0) })
        }
        #[inline(always)]
        fn splat(v: i64) -> Self {
            Quad(unsafe { _mm256_set1_epi64x(v) })
        }
        #[inline(always)]
        fn chain(self, s: Self) -> (Self, Self) {
            unsafe {
                let t = _mm256_add_epi64(_mm256_add_epi64(self.0, _mm256_set1_epi64x(BIAS.wrapping_sub(NO_CARRY))), s.0);
                let low = _mm256_and_si256(t, _mm256_set1_epi64x((1 << B) - 1));
                (Quad(_mm256_srli_epi64::<{ B as i32 }>(t)), Quad(_mm256_sub_epi64(low, _mm256_set1_epi64x(1 << (B - 1)))))
            }
        }
        #[inline(always)]
        fn split(self) -> (Self, Self) {
            unsafe {
                let (bias, off) = (_mm256_set1_epi64x(BIAS), _mm256_set1_epi64x(1 << (63 - B)));
                let c = _mm256_sub_epi64(_mm256_srli_epi64::<{ B as i32 }>(_mm256_add_epi64(self.0, bias)), off);
                (Quad(c), Quad(_mm256_sub_epi64(self.0, _mm256_slli_epi64::<{ B as i32 }>(c))))
            }
        }
    }

    impl Lanes for Ymm {
        type Half = Quad;
        #[inline(always)]
        fn halves(self) -> [Quad; 2] {
            // (Pas de `map` : cf. `up`.)
            [Quad(self.0[0]), Quad(self.0[1])]
        }
        #[inline(always)]
        fn join(h: [Quad; 2]) -> Self {
            Ymm([h[0].0, h[1].0])
        }
        // (Un `Ymm` n'existe que sur un CPU à AVX2.)
        #[inline(always)]
        fn sqr_call<const N: usize>(x: &mut [Self; N], y: &mut [Self; N], lo: usize, work: &mut Work<Quad, N>) {
            unsafe { sqr_avx2(x, y, lo, work) }
        }
        #[inline(always)]
        fn mul_call<const N: usize>(x: &mut [Self; N], y: &mut [Self; N], u: &[Self; N], v: &[Self; N], lo: usize) {
            unsafe { mul_avx2(x, y, u, v, lo) }
        }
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
                let (bias, off) = (_mm256_set1_epi64x(BIAS), _mm256_set1_epi64x(1 << (63 - B)));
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

/// Colonne `k` du carré de `a` (somme des `a[i]·a[k−i]`, `i` et `k−i` ≥ `lo`).
#[inline(always)]
fn sqr_col<const N: usize, V: Lanes>(k: usize, a: &[V; N], lo: usize) -> V {
    let mut acc = a[0].sub(a[0]);
    for i in (k + 1).saturating_sub(N).max(lo)..k.div_ceil(2) {
        acc = acc.add(a[i].mul(a[k - i]));
    }
    acc = acc.add(acc);
    if k % 2 == 0 && k / 2 >= lo {
        acc = acc.add(a[k / 2].mul(a[k / 2]));
    }
    acc
}

/// `x ← x² − y²`, `y ← 2xy`. Les `lo` premiers chiffres sont ignorés et
/// laissés tels quels (nuls) : même calcul qu'à `N − lo` chiffres.
#[inline(always)]
fn sqr_step<const N: usize, V: Lanes>(
    x: &mut [V; N],
    y: &mut [V; N],
    (cx, cy): (&[V; N], &[V; N]),
    lo: usize,
    work: &mut Work<V::Half, N>,
) {
    if (N > UNROLLED || V::UNROLL && N >= 13) && N - lo >= 8 {
        return sqr_long(&mut x[lo..], &mut y[lo..], (&cx[lo..], &cy[lo..]), work);
    }
    let (a, b) = (*x, *y);
    let s: [V; N] = std::array::from_fn(|i| a[i].add(b[i]));
    let zero = a[0].sub(a[0]);
    let (mut cr, mut ci) = (zero, zero);
    // Colonne N − 1 + m du produit → chiffre m ; une colonne de garde.
    macro_rules! column {
        ($k:expr) => {
            let (p, q) = (sqr_col($k, &a, lo), sqr_col($k, &b, lo));
            let mut tr = p.sub(q).add(cr);
            let mut ti = sqr_col($k, &s, lo).sub(p.add(q)).add(ci);
            if $k + 1 >= N {
                tr = tr.add(cx[$k + 1 - N]);
                ti = ti.add(cy[$k + 1 - N]);
            }
            cr = tr.carry();
            ci = ti.carry();
            if $k + 1 >= N + lo {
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
    if V::UNROLL && N <= UNROLLED && lo == 0 {
        unrolled!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34);
    } else {
        for k in N - 2 + lo..2 * N - 1 {
            column!(k);
        }
    }
}

/// Colonnes menées de front par [`square_columns`] : quatre accumulateurs, un
/// facteur partagé.
const TILE: usize = 4;

/// Colonnes `k` à `k + 3` du carré de `a` (n chiffres), pour `k ≥ n − 1` et
/// `k ≡ P (mod 2)`. Le corps commun lit un facteur pour quatre produits ; les
/// bords ont une longueur CONSTANTE — des boucles de longueur variable y
/// coûtaient plus, en sauts mal prédits, que les produits eux-mêmes.
#[inline(always)]
fn square_tile<const P: usize, H: Half>(a: &[H], k: usize) -> [H; TILE] {
    let n = a.len();
    let (first, half) = (k + 1 - n, k.div_ceil(2));
    let body = first + TILE - 1;
    let mut c = [H::ZERO; TILE];
    // i de `body` à `half`, contre a[k − i .. k − i + 4].
    let down = &a[k + 1 - half..k - body + TILE];
    for (x, w) in a[body..half].iter().zip(down.array_windows::<TILE>().rev()) {
        for t in 0..TILE {
            c[t] = c[t].add(x.mul(w[t]));
        }
    }
    let (low, high) = (&a[first..body], &a[n - TILE..]);
    for t in 0..TILE {
        for d in t..TILE - 1 {
            c[t] = c[t].add(low[d].mul(high[TILE - 1 - (d - t)]));
        }
    }
    // k = 2·half − P : les paires restantes de la colonne t ont pour somme
    // d'indices t − P à partir de `half`, plus le carré central.
    let mid = &a[half..half + TILE];
    for t in 0..TILE {
        for d in 0..TILE {
            if t >= P && 2 * d < t - P {
                c[t] = c[t].add(mid[d].mul(mid[t - P - d]));
            }
        }
        c[t] = c[t].add(c[t]);
        if t >= P && (t - P) % 2 == 0 {
            let m = mid[(t - P) / 2];
            c[t] = c[t].add(m.mul(m));
        }
    }
    c
}

/// Colonnes `n − 2` à `2n − 2` du carré de `a`, dans `out[0..=n]`.
#[inline(always)]
fn square_columns<H: Half>(a: &[H], out: &mut [H]) {
    let n = a.len();
    let one = |k: usize| {
        let mut c = H::ZERO;
        for i in (k + 1).saturating_sub(n)..k.div_ceil(2) {
            c = c.add(a[i].mul(a[k - i]));
        }
        c = c.add(c);
        if k % 2 == 0 {
            c = c.add(a[k / 2].mul(a[k / 2]));
        }
        c
    };
    out[0] = one(n - 2);
    let mut k = n - 1;
    // Tant que le corps n'est pas vide et que `mid` tient dans `a`.
    while k + TILE < 2 * n && k.div_ceil(2) + n >= k + TILE && k.div_ceil(2) + TILE <= n {
        let c = if k % 2 == 1 { square_tile::<1, H>(a, k) } else { square_tile::<0, H>(a, k) };
        out[k + 2 - n..][..TILE].copy_from_slice(&c);
        k += TILE;
    }
    for k in k..2 * n - 1 {
        out[k + 2 - n] = one(k);
    }
}

/// [`square_columns`], indices de tuile CONSTANTS (jusqu’à 80 chiffres).
#[inline(always)]
fn square_unrolled<const N: usize, H: Half>(a: &[H; N], out: &mut [H]) {
    const { assert!(N >= 12 && N <= 80) };
    let out = &mut out[..=N];
    macro_rules! column {
        ($k:expr) => {
            if $k < 2 * N - 1 {
                let mut c = H::ZERO;
                for i in ($k + 1usize).saturating_sub(N)..usize::div_ceil($k, 2) {
                    c = c.add(a[i].mul(a[$k - i]));
                }
                c = c.add(c);
                if $k % 2 == 0 {
                    c = c.add(a[$k / 2].mul(a[$k / 2]));
                }
                out[$k + 2 - N] = c;
            }
        };
    }
    // Les tuiles commencent à la colonne N − 1 ; `body` y est non vide tant que
    // k ≤ 2N − 8.
    macro_rules! tiles {
        ($($t:literal)*) => {$(
            let k = N - 1 + TILE * $t;
            if k + 8 <= 2 * N {
                let c = if k % 2 == 1 { square_tile::<1, H>(a, k) } else { square_tile::<0, H>(a, k) };
                out[k + 2 - N..][..TILE].copy_from_slice(&c);
            } else if k < 2 * N - 1 {
                column!(k);
                column!(k + 1);
                column!(k + 2);
                column!(k + 3);
            }
        )*};
    }
    column!(N - 2);
    tiles!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20);
}

/// [`sqr_step`] à largeur connue à l'exécution (`N` : sa borne), quatre voies à
/// la fois : deux fois moins de cache que huit.
///
/// Une colonne vaut au plus `2·N·2⁵⁴` : sous 2⁶³ jusqu'à [`WIDEST`] chiffres.
/// Les carrés partiels de `x + y` débordent plus tôt, mais seule leur
/// différence sort, exacte modulo 2⁶⁴.
#[inline(always)]
fn sqr_long<const N: usize, V: Lanes>(x: &mut [V], y: &mut [V], (cx, cy): (&[V], &[V]), work: &mut Work<V::Half, N>) {
    let n = x.len();
    assert!(n >= 8 && n <= N && N <= WIDEST && y.len() == n && cx.len() == n && cy.len() == n);
    let Work { digits: [a, b, s], squares } = work;
    let (a, b, s) = (&mut a[..n], &mut b[..n], &mut s[..n]);
    for (h, squares) in squares.iter_mut().enumerate() {
        for i in 0..n {
            (a[i], b[i]) = (x[i].halves()[h], y[i].halves()[h]);
            s[i] = a[i].add(b[i]);
        }
        let [p, q, r] = squares;
        // Une colonne de plus que de chiffres : la garde.
        V::Half::square(a, &mut p[..=n]);
        V::Half::square(b, &mut q[..=n]);
        V::Half::square(s, &mut r[..=n]);
    }
    // Les quatre chaînes de retenues avancent de front : seule leur latence
    // coûte.
    let [[p0, q0, r0], [p1, q1, r1]] = squares.each_ref().map(|t| t.each_ref().map(|c| &c[..=n]));
    let column = |m: usize| {
        let one = |p: V::Half, q: V::Half, r: V::Half| (p.sub(q), r.sub(p.add(q)));
        (one(p0[m], q0[m], r0[m]), one(p1[m], q1[m], r1[m]))
    };
    let start = V::Half::splat(NO_CARRY);
    let ((re0, im0), (re1, im1)) = column(0);
    let (mut c0, mut d0) = (re0.chain(start).0, im0.chain(start).0);
    let (mut c1, mut d1) = (re1.chain(start).0, im1.chain(start).0);
    for i in 0..n {
        let ([u0, u1], [v0, v1]) = (cx[i].halves(), cy[i].halves());
        let ((re0, im0), (re1, im1)) = column(i + 1);
        let (a0, b0, a1, b1);
        (c0, a0) = re0.add(u0).chain(c0);
        (d0, b0) = im0.add(v0).chain(d0);
        (c1, a1) = re1.add(u1).chain(c1);
        (d1, b1) = im1.add(v1).chain(d1);
        (x[i], y[i]) = (V::join([a0, a1]), V::join([b0, b1]));
    }
}

/// Tampons de [`sqr_long`], gardés d'un pas à l'autre : les remettre à zéro
/// coûterait plus que le carré.
struct Work<H, const N: usize> {
    digits: [[H; N]; 3],
    /// Colonnes de x², y² et (x + y)², par moitié de voies.
    squares: [[[H; WIDEST + 1]; 3]; 2],
}

impl<H: Half, const N: usize> Work<H, N> {
    #[inline(always)]
    fn new() -> Self {
        let zero = H::ZERO;
        Work {
            digits: [[zero; N]; 3],
            squares: [[[zero; WIDEST + 1]; 3]; 2],
        }
    }
}

/// Colonne `k` du produit `a·b`.
#[inline(always)]
fn mul_col<const N: usize, V: Lanes>(k: usize, a: &[V; N], b: &[V; N], lo: usize) -> V {
    let mut acc = a[0].sub(a[0]);
    for i in (k + 1).saturating_sub(N).max(lo)..N.min(k + 1 - lo) {
        acc = acc.add(a[i].mul(b[k - i]));
    }
    acc
}

/// `(x, y) ← (x, y)·(u, v)`, trois produits (Karatsuba). Mêmes colonnes et
/// même borne d'arrondi que [`sqr_step`].
#[inline(always)]
fn mul_step<const N: usize, V: Lanes>(x: &mut [V; N], y: &mut [V; N], u: &[V; N], v: &[V; N], lo: usize) {
    let zero = x[0].sub(x[0]);
    let (mut a, mut b, mut s, mut t) = ([zero; N], [zero; N], [zero; N], [zero; N]);
    for i in lo..N {
        (a[i], b[i]) = (x[i], y[i]);
        (s[i], t[i]) = (x[i].add(y[i]), u[i].add(v[i]));
    }
    let (mut cr, mut ci) = (zero, zero);
    for k in N - 2 + lo..2 * N - 1 {
        let (p, q) = (mul_col(k, &a, u, lo), mul_col(k, &b, v, lo));
        let tr = p.sub(q).add(cr);
        let ti = mul_col(k, &s, &t, lo).sub(p.add(q)).add(ci);
        cr = tr.carry();
        ci = ti.carry();
        if k + 1 >= N + lo {
            x[k + 1 - N] = tr.sub(cr.up());
            y[k + 1 - N] = ti.sub(ci.up());
        }
    }
}

/// `a ← a + c`, chiffres ramenés à |d| ≤ 2²⁷.
#[inline(always)]
fn add_step<const N: usize, V: Lanes>(a: &mut [V; N], c: &[V; N], lo: usize) {
    let mut cy = a[0].sub(a[0]);
    for i in lo..N {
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

/// `a ← ±a + c`, le signe donné par `m` (cf. [`sign_mask`]). Chaque chiffre ne
/// reçoit que la retenue de son voisin : pas de chaîne d'un bout à l'autre, et
/// |d| ≤ 2²⁷ + 1 au lieu de 2²⁷ (les bornes de colonnes en changent de moins de
/// 2⁻²⁵ en relatif, le signe reste celui du premier chiffre non nul).
#[inline(always)]
fn fold_add<const N: usize, V: Lanes>(a: &mut [V; N], m: V, c: &[V; N], lo: usize) {
    let mut cy = a[0].sub(a[0]);
    for i in lo..N {
        let [t0, t1] = a[i].neg_if(m).add(c[i]).halves();
        let ((c0, d0), (c1, d1)) = (t0.split(), t1.split());
        a[i] = V::join([d0, d1]).add(cy);
        cy = V::join([c0, c1]);
    }
}

/// `a ← |a|` : le signe est celui du premier chiffre non nul, donc celui de
/// [`head`] sauf valeur minuscule (chiffres de tête nuls).
#[inline(always)]
fn abs_step<const N: usize, V: Lanes>(a: &mut [V; N], lo: usize) {
    let m = sign_mask(a);
    for d in a[lo..].iter_mut() {
        *d = d.neg_if(m);
    }
}

/// −1 sur les voies où `a` est négatif, 0 ailleurs.
#[inline(always)]
fn sign_mask<const N: usize, V: Lanes>(a: &[V; N]) -> V {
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
    V::load(&m)
}

/// `|x + iy| > r` pour le vrai point (à `e` près) ? `None` : indéterminé.
#[cold]
#[inline(never)]
fn side<const N: usize>(x: &[i64; N], y: &[i64; N], e: f64, r: f64) -> Option<bool> {
    let prec = B * N as u32 + 64;
    let square = |a: &[i64; N]| {
        let mut v = rug::Float::with_val(prec, 0);
        for d in a.iter().rev() {
            v <<= B;
            v += d;
        }
        v >>= frac_bits(N);
        v.square()
    };
    let mut gap = (square(x) + square(y)).sqrt();
    gap -= r;
    (gap.clone().abs() > e * (1.0 + 1e-9) + ulp(N)).then_some(gap > 0)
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

/// Chiffres au plus d'un carré déroulé (cf. [`sqr_step`]).
const UNROLLED: usize = 18;

/// Descente de précision : nombres de chiffres successifs. L'erreur d'une
/// orbite chaotique croît d'environ un bit par itération ; quand la borne a
/// dépassé l'unité d'un nombre plus court, les chiffres du bas ne portent plus
/// que du bruit et l'orbite finit sur moins de chiffres. Au-delà de
/// [`UNROLLED`] un palier ne coûte pas de code (`lo` du noyau à 36 chiffres).
const LADDER: [usize; 20] =
    [222, 194, 168, 146, 126, 108, 93, 80, 69, 59, 50, 43, 36, 32, 28, 24, 20, 18, 13, 9];
/// Chiffres du noyau à largeur variable, au-delà de 36 : 6 972 bits.
pub const WIDEST: usize = 250;
/// Un palier est pris quand la borne vaut au moins 2²⁴ unités du palier : les
/// arrondis ajoutés (≤ 4·18 unités par pas) restent négligeables, même après
/// une contraction passagère de l'erreur (z près de 0).
const DROP_MARGIN: f64 = (1u32 << 24) as f64;

/// Point d'un étage : partie réelle puis imaginaire, chiffre de poids faible
/// en tête.
pub type PointOf<'r, 'a> = &'r (dyn Fn(usize) -> (&'a [i64], &'a [i64]) + Sync + 'r);

/// Orbites suspendues au passage d'un palier : chiffres de z (`width` par
/// composante, `x` puis `y`), itération et borne d'erreur.
struct Carry {
    width: usize,
    meta: Vec<(u32, u32, f64)>,
    digits: Vec<i32>,
}

impl Carry {
    fn new(width: usize) -> Self {
        Carry { width, meta: Vec::new(), digits: Vec::new() }
    }
}

/// Ce qu'un étage itère.
#[derive(Clone, Copy)]
struct Job<'r, 'a> {
    map: Map<'a>,
    /// Points à prendre, dans l'ordre de la file.
    len: usize,
    point: PointOf<'r, 'a>,
    other: (&'a [i64], &'a [i64]),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    /// Orbites à poursuivre ; `None` : tous les points depuis le départ.
    resume: Option<&'r Carry>,
    /// Chiffres du palier suivant (0 : aucun).
    next: usize,
}

impl<'a> Job<'_, 'a> {
    /// Le même travail sur d'autres points.
    fn on<'s>(&self, len: usize, point: PointOf<'s, 'a>, resume: Option<&'s Carry>, next: usize) -> Job<'s, 'a>
    where
        Self: 's,
        'a: 's,
    {
        let &Job { map, other, julia, iteration_max, bailout, .. } = self;
        Job { map, len, point, other, julia, iteration_max, bailout, resume, next }
    }
}

/// Écrit la voie `l` avec les chiffres de poids fort de `v`, à partir du
/// chiffre `lo` ; les chiffres en dessous sont mis à zéro.
#[inline(always)]
fn set_top<const N: usize, V: Lanes, T: Copy + Into<i64>>(a: &mut [V; N], l: usize, v: &[T], lo: usize) {
    let mut d = [0i64; N];
    for i in lo..N {
        d[i] = v[v.len() + i - N].into();
    }
    set_lane(a, l, &d);
}

/// Ne reste-t-il après `ops[k]` que des valeurs absolues (de l'AUTRE composante)
/// puis `Add` ?
#[inline(always)]
fn last_abs(ops: &[Op], k: usize) -> bool {
    match &ops[k + 1..] {
        [Op::Add] => true,
        [next, Op::Add] => matches!((&ops[k], next), (Op::AbsX, Op::AbsY) | (Op::AbsY, Op::AbsX)),
        _ => false,
    }
}

/// Itère les orbites de `job` à `N − lo` chiffres : même sémantique de compte
/// et même garantie que `direct_dd::iterate_direct_dd`. `julia` : le point est
/// le `z` de départ et `other` la constante ; sinon l'inverse. Rend aussi les
/// orbites qui continuent au palier suivant.
#[inline(always)]
fn drive<const N: usize, const MAPS: bool, V: Lanes>(job: &Job, queue: &Queue, lo: usize) -> (Vec<(usize, DirectDdResult)>, Carry) {
    let &Job { map, len, point, other, julia, iteration_max, bailout, resume, next: next_width } = job;
    // Constante connue du compilateur pour les étages déroulés.
    let lo = if N <= UNROLLED && !MAPS { 0 } else { lo };
    // Erreurs comptées en UNITÉS de ce palier : en valeur absolue elles
    // sous-déborderaient au-delà de 38 chiffres. Une borne qui déborde devient
    // infinie, donc refusée ; `unit == 0` ne perd que des erreurs réelles sous
    // 2⁻⁶⁸, déjà couvertes par `TAIL`.
    let unit = ulp(N - lo);
    let mut left = Carry::new(next_width);
    let to_next = 2f64.powi(-((B as usize * (N - lo - next_width)).min(1023) as i32));
    let drop_at = if next_width == 0 { f64::INFINITY } else { DROP_MARGIN / to_next };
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
    let local = step_ulps(N - lo);
    // Point de départ tronqué (Julia : le pixel).
    let e0 = 2.0;
    // (`e` en valeur absolue.)
    let escaped = |n: f64, e: f64| n * (1.0 - NORM_REL) - TAIL - e >= bailout;
    let near = |n: f64, e: f64| n * (1.0 + NORM_REL) + TAIL + e >= bailout;

    let phase = if let Map::Phases(p) = map { p } else { &[] };
    // Départ exactement sur l'axe où la carte change de branche.
    let mut on_axis = [false; L];
    let mut c_abs = [0.0f64; L];
    let mut work = Work::new();
    let zero = [V::load(&[0; L]); N];
    let mut scratch = [zero; maps::SCRATCH];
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
                if next >= len {
                    drained = true;
                    break;
                }
                let (k, mut it0, err0) = match resume {
                    Some(c) => (c.meta[next].0 as usize, c.meta[next].1, c.meta[next].2 + e0),
                    None => (next, 0, e0),
                };
                let p = point(k);
                let c = if julia { other } else { p };
                set_top(&mut cx, l, c.0, lo);
                set_top(&mut cy, l, c.1, lo);
                if let Some(r) = resume {
                    let w = r.width;
                    let z = &r.digits[2 * w * next..2 * w * (next + 1)];
                    set_top(&mut x, l, &z[..w], lo);
                    set_top(&mut y, l, &z[w..], lo);
                } else {
                    let z0 = if julia || matches!(map, Map::Barnsley) { p } else { other };
                    // La racine ne part pas de 0 : premier pas fait d'office.
                    let first = matches!(map, Map::HalfPower(_)) && z0.0.iter().chain(z0.1).all(|&d| d == 0);
                    let z0 = if first { c } else { z0 };
                    // `c = z₀ = 0` exactement : point fixe des deux cartes.
                    let nil = |v: &(&[i64], &[i64])| v.0.iter().chain(v.1).all(|&d| d == 0);
                    if !matches!(map, Map::Phases(_)) && nil(&c) && nil(&z0) {
                        out.push((k, res(iteration_max, 0.0, 0.0, true)));
                        continue;
                    }
                    it0 = first as u32;
                    on_axis[l] = match map {
                        Map::Barnsley => z0.0.iter().all(|&d| d == 0),
                        Map::HalfPower(_) => (first || julia) && z0.1.iter().all(|&d| d == 0),
                        Map::Phases(_) => false,
                    };
                    set_top(&mut x, l, z0.0, lo);
                    set_top(&mut y, l, z0.1, lo);
                }
                c_abs[l] = (head(&cx)[l].hypot(head(&cy)[l]) + TAIL) * (1.0 + 1e-15);
                (xh[l], yh[l]) = (head(&x)[l], head(&y)[l]);
                n2[l] = xh[l] * xh[l] + yh[l] * yh[l];
                (e[l], it[l]) = (err0, it0);
                let n = n2[l].sqrt();
                if near(n, err0 * unit) {
                    out.push((k, res(it0, xh[l], yh[l], n2[l] >= b2 && escaped(n, err0 * unit))));
                } else {
                    idx[l] = k;
                }
            }
        }
        if idx.iter().all(|&k| k == FREE) {
            if drained {
                return (out, left);
            }
            ph = 0;
            continue;
        }
        match map {
            _ if !MAPS => {}
            Map::Phases(_) => {}
            Map::Barnsley => maps::barnsley_step(&mut x, &mut y, (&cx, &cy), &c_abs, &mut e, &mut on_axis, unit, lo),
            Map::HalfPower(k) => {
                if N <= maps::MID {
                    maps::half_power_step(k, &mut x, &mut y, (&cx, &cy), &mut e, &mut on_axis, unit, lo, &mut work, &mut scratch);
                }
            }
        }
        let (ops, rots) = match map {
            Map::Phases(_) => (&phase[ph].ops[..], &rots[ph][..]),
            _ => {
                it.iter_mut().for_each(|i| *i += 1);
                (&[][..], &[][..])
            }
        };
        ph = if ph + 1 >= phase.len() { 0 } else { ph + 1 };
        // Module à jour (`n2`) ? Il l'est en entrée, abs et neg le gardent.
        let mut fresh = true;
        let mut added = false;
        // Signes en attente : `|·|` puis `+ c` ne font qu'une passe.
        let (mut mx, mut my) = (zero[0], zero[0]);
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
                        e[l] = e[l] * (s + se[l] * unit) + n * se[l] + local;
                    }
                    mul_step(&mut x, &mut y, &sx, &sy, lo);
                    fresh = false;
                }
                Op::Rot { cos_theta, sin_theta } => {
                    let k_abs = cos_theta.hypot(*sin_theta) * (1.0 + 1e-15);
                    for l in 0..L {
                        e[l] = e[l] * k_abs + 2.0 * (n2[l].sqrt() + TAIL) + local;
                    }
                    mul_step(&mut x, &mut y, &rots[k].0, &rots[k].1, lo);
                    fresh = false;
                }
                Op::Sqr => {
                    for l in 0..L {
                        e[l] = e[l] * (2.0 * (n2[l].sqrt() + TAIL) + e[l] * unit) + local;
                    }
                    // `c` entre dans les colonnes du carré : une seule chaîne
                    // de retenues pour les deux opérations.
                    added = matches!(ops.get(k + 1), Some(Op::Add));
                    let c = if added { (&cx, &cy) } else { (&zero, &zero) };
                    sqr_step(&mut x, &mut y, c, lo, &mut work);
                    fresh = false;
                }
                Op::AbsX if last_abs(ops, k) => mx = sign_mask(&x),
                Op::AbsY if last_abs(ops, k) => my = sign_mask(&y),
                Op::AbsX => abs_step(&mut x, lo),
                Op::AbsY => abs_step(&mut y, lo),
                Op::NegX => neg_step(&mut x),
                Op::NegY => neg_step(&mut y),
                Op::Add => {
                    if !std::mem::take(&mut added) {
                        fold_add(&mut x, mx, &cx, lo);
                        fold_add(&mut y, my, &cy, lo);
                    }
                    for l in 0..L {
                        e[l] += local;
                        it[l] += 1;
                    }
                }
            }
        }
        (xh, yh) = (head(&x), head(&y));
        // Un palier ne se prend qu'entre deux cycles de phases.
        let limit = if ph == 0 { drop_at } else { f64::INFINITY };
        let mut stop = 0u64;
        for l in 0..L {
            n2[l] = xh[l] * xh[l] + yh[l] * yh[l];
            stop |= (!(n2[l] < near2) | !(e[l] < limit) | !(e[l] * unit < E_MAX)) as u64;
        }
        if stop == 0 {
            continue;
        }
        for l in 0..L {
            let n = n2[l].sqrt();
            let err = e[l] * unit;
            let at = |a: &[V; N]| std::array::from_fn::<i64, N, _>(|i| a[i].store()[l]);
            let verdict = if n2[l] >= b2 && escaped(n, err) {
                Some(err < E_MAX.max(0.01 * n))
            } else if !(err < E_MAX) {
                Some(false)
            } else if near(n, err) && idx[l] != FREE {
                // La norme f64 ne tranche pas : norme exacte des chiffres
                // (le cercle d'évasion traverse une vue profonde entière).
                match side(&at(&x), &at(&y), err.max(TAIL * TAIL), bailout) {
                    Some(true) => Some(true),
                    Some(false) => None,
                    None => Some(false),
                }
            } else {
                None
            };
            match verdict {
                Some(ok) if idx[l] != FREE => out.push((idx[l], res(it[l], xh[l], yh[l], ok))),
                Some(_) => {}
                // (Au plafond : la voie est rendue en tête de boucle.)
                None if idx[l] != FREE && e[l] >= limit && it[l] < iteration_max => {
                    left.meta.push((idx[l] as u32, it[l], e[l] * to_next));
                    for a in [&x, &y] {
                        left.digits.extend(a[N - next_width..].iter().map(|d| d.store()[l] as i32));
                    }
                }
                None => continue,
            }
            idx[l] = FREE;
            // Voie arrêtée : ramenée à 0, une orbite évadée déborderait.
            for a in [&mut x, &mut y, &mut cx, &mut cy] {
                set_lane(a, l, &[0; N]);
            }
            (n2[l], e[l], it[l], c_abs[l]) = (0.0, 0.0, 0, 0.0);
        }
    }
}

/// Itère `points` sur tous les fils, qui tirent d'une file COMMUNE (par
/// paquets fixes, un pixel long laissait sept voies vides), en descendant les
/// paliers de [`LADDER`]. Entiers et voies indépendantes : sortie identique au
/// bit près quels que soient le nombre de fils et le jeu d'instructions. Hors
/// domaine ([`supported`]) : rien de garanti. `cancel` levé : plus aucun point
/// n'est commencé.
pub fn iterate<const N: usize>(
    phase: &[Phase],
    points: &[([i64; N], [i64; N])],
    other: ([i64; N], [i64; N]),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    cancel: &AtomicBool,
) -> Vec<DirectDdResult> {
    let point = |k: usize| (&points[k].0[..], &points[k].1[..]);
    let job = Job {
        map: Map::Phases(phase),
        len: points.len(),
        point: &point,
        other: (&other.0, &other.1),
        julia,
        iteration_max,
        bailout,
        resume: None,
        next: 0,
    };
    descend::<N>(&job, N, cancel)
}

/// [`iterate`] à `width` chiffres (≤ [`WIDEST`]), connus à l'exécution : `len`
/// points rendus par `point`, chacun à `width` chiffres.
#[allow(clippy::too_many_arguments)]
pub fn iterate_wide<'a>(
    map: Map<'a>,
    width: usize,
    len: usize,
    point: PointOf<'_, 'a>,
    other: (&'a [i64], &'a [i64]),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    cancel: &AtomicBool,
) -> Vec<DirectDdResult> {
    assert!((9..=map.widest()).contains(&width));
    let job = Job { map, len, point, other, julia, iteration_max, bailout, resume: None, next: 0 };
    descend::<36>(&job, width, cancel)
}

/// Tous les paliers de `first`, à partir de `start` chiffres.
fn descend<const N: usize>(first: &Job, start: usize, cancel: &AtomicBool) -> Vec<DirectDdResult> {
    let none = DirectDdResult { iteration: 0, z: Complex64::new(0.0, 0.0), reliable: false };
    let mut out = vec![none; first.len];
    if first.len == 0 || first.len > u32::MAX as usize || !first.map.supported(first.bailout) {
        return out;
    }
    let mut width = start;
    let mut resume: Option<Carry> = None;
    loop {
        let next = LADDER.into_iter().find(|&w| w < width && (width > 36 || descent_enabled())).unwrap_or(0);
        let len = resume.as_ref().map_or(first.len, |c| c.meta.len());
        let job = first.on(len, first.point, resume.as_ref(), next);
        let (done, left) = run_level::<N>(&job, width, cancel);
        for (k, r) in done {
            out[k] = r;
        }
        if left.meta.is_empty() {
            break;
        }
        (width, resume) = (next, Some(left));
    }
    out
}

/// `FRACTALL_FIXED_DESCENT=0` : chaque orbite garde toute la précision de son
/// étage jusqu'au bout (lu une fois). Au-delà de 36 chiffres la descente est
/// obligatoire : l'erreur, comptée en unités d'un palier, sortirait des `f64`.
fn descent_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_FIXED_DESCENT").as_deref(), Ok("0") | Ok("off")))
}

/// Un palier de `width` chiffres sur tous les fils ; `N` : chiffres de l'étage
/// (seul à être compilé en plus des paliers déroulés).
fn run_level<const N: usize>(job: &Job, width: usize, cancel: &AtomicBool) -> (Vec<(usize, DirectDdResult)>, Carry) {
    let queue = Queue::new(cancel);
    let one = || match (job.map, width) {
        (Map::Phases(_), w) if w == N => worker::<N, false>(job, &queue, 0),
        (Map::Phases(_), 9) => worker::<9, false>(job, &queue, 0),
        (Map::Phases(_), 13) => worker::<13, false>(job, &queue, 0),
        (Map::Phases(_), 18) => worker::<18, false>(job, &queue, 0),
        (Map::Phases(_), w) if w <= 36 => worker::<36, false>(job, &queue, 36 - w),
        (Map::Phases(_), w) => worker::<WIDEST, false>(job, &queue, WIDEST - w),
        // Trois noyaux seulement : leurs pas sont longs à compiler. Le court
        // paie des tampons de 18 chiffres au lieu de 72, l'essentiel du prix d'un
        // pas à 13 chiffres.
        (_, w) if w <= 18 => worker::<18, true>(job, &queue, 18 - w),
        (_, w) if w <= maps::MID => worker::<{ maps::MID }, true>(job, &queue, maps::MID - w),
        (_, w) => worker::<WIDEST, true>(job, &queue, WIDEST - w),
    };
    let parts: Vec<_> = (0..rayon::current_num_threads().clamp(1, job.len))
        .into_par_iter()
        .with_max_len(1)
        .map(|_| one())
        .collect();
    let (mut done, mut left) = (Vec::with_capacity(job.len), Carry::new(job.next));
    for (d, c) in parts {
        done.extend(d);
        left.meta.extend(c.meta);
        left.digits.extend(c.digits);
    }
    (done, left)
}

fn worker<const N: usize, const MAPS: bool>(job: &Job, queue: &Queue, lo: usize) -> (Vec<(usize, DirectDdResult)>, Carry) {
    #[cfg(target_arch = "x86_64")]
    if cfg!(all(target_feature = "avx2", target_feature = "fma")) || eft::avx2_fma_dispatch() {
        // SAFETY : `avx2` et `fma` présents (cible de compilation, sinon
        // détection `cpuid` lue une fois).
        return unsafe { drive_avx2::<N, MAPS>(job, queue, lo) };
    }
    drive::<N, MAPS, Row>(job, queue, lo)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn drive_avx2<const N: usize, const MAPS: bool>(job: &Job, queue: &Queue, lo: usize) -> (Vec<(usize, DirectDdResult)>, Carry) {
    drive::<N, MAPS, avx2::Ymm>(job, queue, lo)
}

#[cfg(test)]
#[path = "direct_fixed_tests.rs"]
mod tests;
