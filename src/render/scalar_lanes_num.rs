//! Nombres des étages en voies (`scalar_lanes`) : ce que dd, td et qd
//! doivent fournir aux pas vectoriels, et leur division.

use super::{
    build_tables, dd_from_gmp, qd_from_gmp, td_from_gmp, vselect, Dd, DdV, LaneNum, Qd, QdV, SinTables, Td, TdV,
    DD_UNIT, UQ, U_TD, V,
};

/// Nombre en voies des étages Sin : unité et constantes d'erreur des
/// fonctions transcendantes, tables.
pub(crate) trait SinNum<const L: usize>: LaneNum<L> + Send + Sync
where
    Self::Scalar: Send + Sync + 'static,
{
    /// Unité d'arrondi des bornes (marge comprise).
    const U: f64;
    /// `|sin x − ŝ|, |cos x − ĉ| ≤ SIN_ERR·U·(1 + |x|)`.
    const SIN_ERR: f64;
    /// `|sinh y − ŝh|, |cosh y − ĉh| ≤ HYP_ERR·U·(1 + |y|)·cosh y`.
    const HYP_ERR: f64;
    fn from_hi(v: V<L>) -> Self;
    /// Valeur f64 de la SOMME des composantes. ⚠️ Un reste né d'une
    /// annulation (`a − b·q`, `x − s²`) peut sortir de la renormalisation sans
    /// branchement avec `hi = 0` et sa valeur dans la composante suivante, dès
    /// que des opérandes ont des composantes nulles (pixel exact en f64) :
    /// une correction de Newton lue par `hi()` était alors perdue — ~2⁻¹⁵⁶ au
    /// lieu de 2⁻²⁰⁶ au qd, sans que la borne le compte.
    #[inline(always)]
    fn approx(&self) -> V<L> {
        let mut r = [0.0; L];
        for (l, r) in r.iter_mut().enumerate() {
            let w = self.words(l);
            *r = w[0] + (w[1] + (w[2] + w[3]));
        }
        V(r)
    }
    /// Composantes de la voie `l` (dd : `[hi, lo, 0, 0]`).
    fn words(&self, l: usize) -> [f64; 4];
    /// Nombre de la voie `l`.
    fn lane(&self, l: usize) -> Self::Scalar;
    fn tables() -> &'static SinTables<Self::Scalar>;
    fn scalar_zero() -> Self::Scalar;
    /// Composantes d'un nombre (dd : 2, td : 3, qd : 4).
    const WORDS: usize;
    /// Termes des séries sin/cos (resp. des moitiés paire/impaire de l'exp)
    /// évalués en pleine précision ; les suivants, plus petits que `U·2⁵²`
    /// devant le premier, le sont en f64 (cf. [`series_pair`]).
    const SIN_FULL: usize;
    const EXP_FULL: usize;
    /// Produit par des puissances de 2 (signées) par voie : EXACT,
    /// composante par composante.
    fn scale(self, f: V<L>) -> Self;
    /// `a` sur les voies vraies de `m`, `b` ailleurs.
    fn select(m: &[bool; L], a: Self, b: Self) -> Self;
    fn scalar_one() -> Self::Scalar;
    /// Somme à erreur relative aux OPÉRANDES (≤ `U·(|a| + |b|)`) : le dd y
    /// gagne un `two_sum` sur deux (cf. `dd_trig::dd_add_fast`).
    #[inline(always)]
    fn add_fast(self, o: Self) -> Self {
        self.add(o)
    }
    #[inline(always)]
    fn sub_fast(self, o: Self) -> Self {
        self.add_fast(o.neg())
    }
}

impl<const L: usize, const M: u8> SinNum<L> for DdV<L, M> {
    const U: f64 = DD_UNIT;
    const WORDS: usize = 2;
    const SIN_FULL: usize = 4;
    const EXP_FULL: usize = 2;
    #[inline(always)]
    fn scale(self, f: V<L>) -> Self {
        DdV::from_parts(self.hi() * f, self.lo() * f)
    }
    #[inline(always)]
    fn add_fast(self, o: Self) -> Self {
        let (a, b) = (self.hi(), o.hi());
        let s = a + b;
        let bb = s - a;
        let e = (a - (s - bb)) + (b - bb) + (self.lo() + o.lo());
        let hi = s + e;
        DdV::from_parts(hi, e - (hi - s))
    }
    const SIN_ERR: f64 = 16.0;
    const HYP_ERR: f64 = 16.0;
    #[inline(always)]
    fn from_hi(v: V<L>) -> Self {
        DdV::from_parts(v, V::splat(0.0))
    }
    #[inline(always)]
    fn words(&self, l: usize) -> [f64; 4] {
        [self.hi().0[l], self.lo().0[l], 0.0, 0.0]
    }
    #[inline(always)]
    fn lane(&self, l: usize) -> Dd {
        Dd { hi: self.hi().0[l], lo: self.lo().0[l] }
    }
    #[inline(always)]
    fn select(m: &[bool; L], a: Self, b: Self) -> Self {
        DdV::from_parts(vselect(m, a.hi(), b.hi()), vselect(m, a.lo(), b.lo()))
    }
    fn scalar_one() -> Dd {
        Dd::from_f64(1.0)
    }
    fn scalar_zero() -> Dd {
        Dd::ZERO
    }
    fn tables() -> &'static SinTables<Dd> {
        static T: std::sync::OnceLock<SinTables<Dd>> = std::sync::OnceLock::new();
        T.get_or_init(|| build_tables(dd_from_gmp, 7, &[8, 16], 6))
    }
}

/// Triple-double (~159 b) : étage entre le dd et le qd. Restes de Taylor :
/// `|t| ≤ π/128`, 10 termes ⇒ < 2⁻¹⁶⁰ ; `|s| ≤ 2⁻¹⁸`, 8 termes ⇒ < 2⁻¹⁵⁹.
impl<const L: usize, const M: u8> SinNum<L> for TdV<L, M> {
    const U: f64 = U_TD;
    const WORDS: usize = 3;
    const SIN_FULL: usize = 7;
    const EXP_FULL: usize = 3;
    #[inline(always)]
    fn scale(self, f: V<L>) -> Self {
        let [a, b, c] = self.0;
        TdV([a * f, b * f, c * f])
    }
    const SIN_ERR: f64 = 4.0;
    const HYP_ERR: f64 = 4.0;
    #[inline(always)]
    fn from_hi(v: V<L>) -> Self {
        let z = V::splat(0.0);
        TdV([v, z, z])
    }
    #[inline(always)]
    fn words(&self, l: usize) -> [f64; 4] {
        [self.0[0].0[l], self.0[1].0[l], self.0[2].0[l], 0.0]
    }
    #[inline(always)]
    fn lane(&self, l: usize) -> Td {
        Td(std::array::from_fn(|k| self.0[k].0[l]))
    }
    #[inline(always)]
    fn select(m: &[bool; L], a: Self, b: Self) -> Self {
        TdV(std::array::from_fn(|i| vselect(m, a.0[i], b.0[i])))
    }
    fn scalar_one() -> Td {
        Td::from_f64(1.0)
    }
    fn scalar_zero() -> Td {
        Td::ZERO
    }
    fn tables() -> &'static SinTables<Td> {
        static T: std::sync::OnceLock<SinTables<Td>> = std::sync::OnceLock::new();
        T.get_or_init(|| build_tables(td_from_gmp, 10, &[8, 17], 8))
    }
}

impl<const L: usize, const M: u8> SinNum<L> for QdV<L, M> {
    const U: f64 = UQ;
    const WORDS: usize = 4;
    const SIN_FULL: usize = 10;
    const EXP_FULL: usize = 3;
    #[inline(always)]
    fn scale(self, f: V<L>) -> Self {
        let [a, b, c, d] = self.0;
        QdV([a * f, b * f, c * f, d * f])
    }
    const SIN_ERR: f64 = 4.0;
    const HYP_ERR: f64 = 4.0;
    #[inline(always)]
    fn from_hi(v: V<L>) -> Self {
        let z = V::splat(0.0);
        QdV([v, z, z, z])
    }
    #[inline(always)]
    fn words(&self, l: usize) -> [f64; 4] {
        [self.0[0].0[l], self.0[1].0[l], self.0[2].0[l], self.0[3].0[l]]
    }
    #[inline(always)]
    fn lane(&self, l: usize) -> Qd {
        Qd(std::array::from_fn(|k| self.0[k].0[l]))
    }
    #[inline(always)]
    fn select(m: &[bool; L], a: Self, b: Self) -> Self {
        QdV(std::array::from_fn(|i| vselect(m, a.0[i], b.0[i])))
    }
    fn scalar_one() -> Qd {
        Qd::from_f64(1.0)
    }
    fn scalar_zero() -> Qd {
        Qd::ZERO
    }
    fn tables() -> &'static SinTables<Qd> {
        static T: std::sync::OnceLock<SinTables<Qd>> = std::sync::OnceLock::new();
        T.get_or_init(|| build_tables(qd_from_gmp, 13, &[8, 16, 24], 8))
    }
}
/// Division par voie `a / b` : quotients partiels successifs (`WORDS` pour
/// un nombre à `WORDS` composantes), restes exacts au modèle d'erreur de
/// l'arithmétique près. Erreur relative vérifiée contre MPFR
/// (`lane_div_matches_mpfr`).
#[inline(always)]
pub(crate) fn div<N: SinNum<L>, const L: usize>(a: N, b: N) -> N
where
    N::Scalar: Send + Sync + 'static,
{
    let bh = b.hi();
    let mut q = N::from_hi(a.hi().zip_div(bh));
    let mut r = a.sub(b.mul(q));
    for _ in 1..N::WORDS {
        let qk = N::from_hi(r.approx().zip_div(bh));
        q = q.add(qk);
        r = r.sub(b.mul(qk));
    }
    q
}

trait ZipDiv {
    fn zip_div(self, o: Self) -> Self;
}
impl<const L: usize> ZipDiv for V<L> {
    #[inline(always)]
    fn zip_div(self, o: Self) -> Self {
        let mut r = [0.0; L];
        for l in 0..L {
            r[l] = self.0[l] / o.0[l];
        }
        V(r)
    }
}
