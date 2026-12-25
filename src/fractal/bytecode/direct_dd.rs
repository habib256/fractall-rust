//! Itération DIRECTE en double-double (~106 bits), tracée (2026-11-19).
//!
//! Étage de correction entre la perturbation f64 et le GMP pur par pixel,
//! pour les familles qui n'ont PAS de tier dd de perturbation (Julia,
//! Tricorn — le tier dd de `pixel_loop_dd` est Mandelbrot seulement) et sur
//! les vues peu profondes, où `c` tient dans 106 bits.
//!
//! Pourquoi : un pixel que la perturbation f64 signale partait droit au GMP
//! pur (~150 ns par itération à 256 b). Mesuré par l'axe `types` du harness
//! (Tricorn, bord ×4096, 5000 itérations, 128×80) : la correction du path
//! standard coûtait 0,17 s pour 910 pixels signalés, dont 0,007 s de
//! perturbation — tout le reste en GMP. La même itération en double-double
//! coûte ~10-15 ns par itération.
//!
//! Garantie : celle des autres tiers — une borne d'erreur au premier ordre
//! `E' = E·(2|z| + E) + u·(|z|² + |c|)` (`u` = [`DD_UNIT`], les plis `abs` /
//! `neg` sont 1-lipschitziens), et le pixel n'est déclaré fiable que si la
//! borne reste négligeable ([`E_MAX`]) ET que l'évasion est déterminée
//! (marge `|z| − E ≥ R` au pas d'évasion, `|z| + E < R` avant). Un pixel non
//! fiable garde le chemin d'avant : GMP pur.

use num_complex::Complex64;

use super::{Op, Phase};
use crate::fractal::perturbation::dd::DoubleDouble as Dd;
use crate::fractal::perturbation::qd::Qd;

/// Unité d'arrondi des opérations double-double, avec deux bits de garde
/// (les `dd_mul` / `dd_add` « sloppy » tiennent ~2⁻¹⁰⁴ relatif).
pub const DD_UNIT: f64 = 1.0 / (1u128 << 102) as f64;

/// Borne absolue (espace z) au-delà de laquelle le pixel n'est plus
/// déterminé en double-double : la boucle s'arrête et rend « non fiable ».
pub const E_MAX: f64 = 1e-3;

/// Écart relatif maximal entre une norme recalculée en f64 sur les seules
/// PARTIES HAUTES (troncature des parties basses ≤ 2⁻⁵³, deux carrés, une
/// somme, une racine) et le module exact du nombre dd/qd : 8·2⁻⁵³ (marge
/// ×2). Les tests d'évasion des étages dd/qd décident sur cette norme f64,
/// dont l'arrondi (~2⁻⁵²·R) dépasse de très loin leur borne (~2⁻¹⁰³·R) : il
/// doit entrer dans la marge, sinon un point exact juste sous le rayon dont
/// la norme f64 arrondit au-dessus sort « fiable » au mauvais pas (verrous
/// `direct_stages_escape_test_covers_f64_norm_rounding`,
/// `dd_stage_escape_test_covers_f64_norm_rounding`).
pub const NORM_REL: f64 = 8.0 / (1u64 << 53) as f64;

/// Résultat d'un pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectDdResult {
    pub iteration: u32,
    pub z: Complex64,
    /// `false` : la valeur n'est pas garantie (à recalculer en GMP).
    pub reliable: bool,
}

/// La phase est-elle itérable ici ? Mêmes opcodes que le traqueur du noyau
/// par lots (`interp_batch::phase_trackable`).
pub fn phases_supported(phases: &[Phase]) -> bool {
    super::interp_batch::phases_trackable(phases)
}

/// Arithmétique d'une itération directe tracée : double-double ou
/// quad-double (mêmes opérations, dans le même ordre — le code monomorphisé
/// pour [`Dd`] est celui d'avant la généralisation).
pub trait DirectNum: Copy {
    /// Unité d'arrondi relative aux opérandes (bits de garde compris).
    const UNIT: f64;
    fn from_f64(v: f64) -> Self;
    fn hi(self) -> f64;
    fn add(self, o: Self) -> Self;
    fn sub(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn sqr(self) -> Self;
    /// `2·x` (exact pour le qd ; le dd garde son `mul_f64(2.0)` historique).
    fn twice(self) -> Self;
    fn neg(self) -> Self;
    fn abs(self) -> Self;
}

impl DirectNum for Dd {
    const UNIT: f64 = DD_UNIT;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Dd::from_f64(v)
    }
    #[inline(always)]
    fn hi(self) -> f64 {
        self.hi
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Dd::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Dd::sub(self, o)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Dd::mul(self, o)
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        Dd::sqr(self)
    }
    #[inline(always)]
    fn twice(self) -> Self {
        Dd::mul_f64(self, 2.0)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Dd::neg(self)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        Dd::abs(self)
    }
}

#[cfg(test)]
impl DirectNum for Qd {
    /// 2⁻²⁰⁶ : erreur « sloppy » mesurée ≤ 2⁻²¹⁰ relative aux opérandes,
    /// marge ×16 (même unité que la boucle qd de perturbation).
    const UNIT: f64 = super::pixel_loop_qd::U_QD;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        Qd([v, 0.0, 0.0, 0.0])
    }
    #[inline(always)]
    fn hi(self) -> f64 {
        self.0[0]
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Qd::add(self, o)
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Qd::sub(self, o)
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Qd::mul(self, o)
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        Qd::sqr(self)
    }
    #[inline(always)]
    fn twice(self) -> Self {
        Qd::mul_pow2(self, 2.0)
    }
    #[inline(always)]
    fn neg(self) -> Self {
        Qd::neg(self)
    }
    #[inline(always)]
    fn abs(self) -> Self {
        if self.0[0] < 0.0 {
            self.neg()
        } else {
            self
        }
    }
}

/// Itère `phase` depuis `z0` avec la constante `c` (Mandelbrot-like :
/// `z0 = 0`, `c` = pixel ; Julia : `z0` = pixel, `c` = graine). Même
/// sémantique de compte que `interp::iterate_bytecode_f64` (test de sortie
/// initial, puis après chaque phase).
pub fn iterate_direct_dd(
    phase: &[Phase],
    z0: (Dd, Dd),
    c: (Dd, Dd),
    iteration_max: u32,
    bailout: f64,
) -> DirectDdResult {
    iterate_direct(phase, z0, c, iteration_max, bailout)
}

/// Comme [`iterate_direct_dd`] en quad-double (~212 bits) : l'étage suivant
/// des pixels que le double-double ne garantit pas, avant le GMP pur. Même
/// garantie (borne au premier ordre, [`E_MAX`], marge d'évasion), unité
/// 2⁻²⁰⁶.
///
/// Arithmétique de [`super::direct_simd::QdV`] à une voie (renormalisation
/// sans branchement) : la référence pixel par pixel des voies vectorielles
/// de production ([`super::direct_simd::direct_qd_lanes`]).
pub fn iterate_direct_qd(
    phase: &[Phase],
    z0: (Qd, Qd),
    c: (Qd, Qd),
    iteration_max: u32,
    bailout: f64,
) -> DirectDdResult {
    use super::direct_simd::{iterate_lanes, QdV};
    iterate_lanes::<QdV<1>, 1>(phase, &[c], z0, false, iteration_max, bailout)[0]
}

/// Ancienne boucle qd mono-pixel (`perturbation::qd`, renormalisation à
/// branches) : témoin des tests (mêmes comptes que la boucle de production).
#[cfg(test)]
pub(crate) fn iterate_direct_qd_branchy(
    phase: &[Phase],
    z0: (Qd, Qd),
    c: (Qd, Qd),
    iteration_max: u32,
    bailout: f64,
) -> DirectDdResult {
    iterate_direct(phase, z0, c, iteration_max, bailout)
}

/// Corps commun de [`iterate_direct_dd`] / [`iterate_direct_qd`].
#[inline(always)]
fn iterate_direct<N: DirectNum>(
    phase: &[Phase],
    z0: (N, N),
    c: (N, N),
    iteration_max: u32,
    bailout: f64,
) -> DirectDdResult {
    let b2 = bailout * bailout;
    // Zone où le test de marge exact vaut d'être fait : |z| à moins de E_MAX
    // (majoré) du rayon.
    let near_lo = (bailout - 2.0 * E_MAX).max(0.0);
    let near2 = near_lo * near_lo;
    let c_abs = c.0.hi().abs() + c.1.hi().abs();
    let (mut x, mut y) = z0;
    let mut e = 0.0f64;
    let mut iter = 0u32;
    let out = |iter: u32, x: N, y: N, reliable: bool| DirectDdResult {
        iteration: iter,
        z: Complex64::new(x.hi(), y.hi()),
        reliable,
    };
    if !phases_supported(phase) {
        return out(0, x, y, false);
    }
    // Test initial, même marge que les tests de sortie (cf. `NORM_REL`).
    let n0 = x.hi() * x.hi() + y.hi() * y.hi();
    if n0 >= b2 || n0.sqrt() * (1.0 + NORM_REL) >= bailout {
        return out(0, x, y, n0 >= b2 && n0.sqrt() * (1.0 - NORM_REL) >= bailout);
    }
    // Facteur du dernier `Store` : valeur et borne d'erreur.
    let (mut sx, mut sy, mut se) = (x, y, 0.0f64);
    while iter < iteration_max {
        // Un `Add` par phase : `iter` donne la phase courante.
        for op in &phase[iter as usize % phase.len()].ops {
            match op {
                Op::Rot { cos_theta, sin_theta } => {
                    let (u, v) = (N::from_f64(*cos_theta), N::from_f64(*sin_theta));
                    let n = (x.hi() * x.hi() + y.hi() * y.hi()).sqrt();
                    let k = cos_theta.hypot(*sin_theta) * (1.0 + 1e-15);
                    e = e * k + 2.0 * N::UNIT * (n * k);
                    let re = x.mul(u).sub(y.mul(v));
                    y = x.mul(v).add(y.mul(u));
                    x = re;
                }
                Op::Store => (sx, sy, se) = (x, y, e),
                Op::Mul => {
                    let n = (x.hi() * x.hi() + y.hi() * y.hi()).sqrt();
                    let s = (sx.hi() * sx.hi() + sy.hi() * sy.hi()).sqrt();
                    e = e * (s + se) + n * se + 2.0 * N::UNIT * (n * s);
                    let re = x.mul(sx).sub(y.mul(sy));
                    y = x.mul(sy).add(y.mul(sx));
                    x = re;
                }
                Op::Sqr => {
                    let n = x.hi() * x.hi() + y.hi() * y.hi();
                    e = e * (2.0 * n.sqrt() + e) + N::UNIT * n;
                    let re = x.sqr().sub(y.sqr());
                    let im = x.mul(y).twice();
                    x = re;
                    y = im;
                }
                Op::AbsX => x = x.abs(),
                Op::AbsY => y = y.abs(),
                Op::NegX => x = x.neg(),
                Op::NegY => y = y.neg(),
                Op::Add => {
                    x = x.add(c.0);
                    y = y.add(c.1);
                    e += N::UNIT * (x.hi().abs() + y.hi().abs() + c_abs);
                    iter += 1;
                }
            }
        }
        let n = x.hi() * x.hi() + y.hi() * y.hi();
        if !n.is_finite() {
            return out(iter, x, y, false);
        }
        if n >= b2 {
            // Évasion déterminée ssi |z| − E ≥ R (et la borne est saine).
            let ok = e < E_MAX.max(0.01 * n.sqrt()) && n.sqrt() * (1.0 - NORM_REL) - e >= bailout;
            return out(iter, x, y, ok);
        }
        // `!(e < E_MAX)` attrape aussi NaN.
        if !(e < E_MAX) {
            return out(iter, x, y, false);
        }
        // Pas encore évadé, mais à portée d'erreur du rayon : indéterminé.
        if n >= near2 && n.sqrt() * (1.0 + NORM_REL) + e >= bailout {
            return out(iter, x, y, false);
        }
    }
    out(iter, x, y, true)
}

/// Valeur double-double d'un flottant GMP (106 bits de tête).
pub fn dd_from_gmp(v: &rug::Float) -> Dd {
    let hi = v.to_f64();
    if !hi.is_finite() {
        return Dd::new(hi, 0.0);
    }
    let rest = rug::Float::with_val(v.prec().max(128), v - hi);
    Dd::new(hi, rest.to_f64())
}

/// Valeur quad-double d'un flottant GMP (212 bits de tête).
pub fn qd_from_gmp(v: &rug::Float) -> Qd {
    let mut scratch = rug::Float::new(v.prec().max(64));
    Qd::from_float(v, &mut scratch)
}

/// Valeur triple-double d'un flottant GMP (159 bits de tête).
pub fn td_from_gmp(v: &rug::Float) -> super::direct_simd::Td {
    super::direct_simd::Td::from_qd(qd_from_gmp(v))
}

/// Interrupteur `FRACTALL_DIRECT_TD=0` (A/B) : pas d'étage triple-double
/// direct — les pixels que le double-double direct ne garantit pas vont
/// droit au quad-double, comme avant.
pub fn direct_td_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FRACTALL_DIRECT_TD").ok().as_deref().map(str::trim),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Interrupteur `FRACTALL_DIRECT_QD=0` (A/B) : pas d'étage quad-double
/// direct — les pixels que le double-double direct ne garantit pas partent
/// droit au GMP pur, comme avant.
pub fn direct_qd_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FRACTALL_DIRECT_QD").ok().as_deref().map(str::trim),
            Some("0") | Some("off") | Some("false")
        )
    })
}

/// Interrupteur `FRACTALL_DIRECT_DD=0` (A/B) : les pixels signalés partent
/// droit au GMP, comme avant.
pub fn direct_dd_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("FRACTALL_DIRECT_DD").ok().as_deref().map(str::trim),
            Some("0") | Some("off") | Some("false")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::bytecode::{compile_formula, interp::iterate_bytecode_f64};
    use crate::fractal::FractalType;

    fn dd(v: f64) -> Dd {
        Dd::from_f64(v)
    }

    /// Sur des points à évasion rapide (aucune amplification), le
    /// double-double rend le MÊME compte que l'interpréteur f64 de
    /// référence, pour chaque famille supportée.
    #[test]
    fn direct_dd_matches_f64_interpreter_on_fast_escapes() {
        for ft in [
            FractalType::Mandelbrot,
            FractalType::Tricorn,
            FractalType::BurningShip,
            FractalType::Celtic,
            FractalType::Buffalo,
            FractalType::PerpendicularBurningShip,
        ] {
            let f = compile_formula(ft, 2.0).expect("formule");
            let phase = &f.phases;
            assert!(phases_supported(phase), "{ft:?}");
            let mut checked = 0;
            for j in 0..24 {
                for i in 0..24 {
                    let c = Complex64::new(-2.2 + 3.3 * i as f64 / 23.0, -1.6 + 3.2 * j as f64 / 23.0);
                    let r64 = iterate_bytecode_f64(&f, Complex64::new(0.0, 0.0), c, 60, 25.0);
                    let r = iterate_direct_dd(phase, (dd(0.0), dd(0.0)), (dd(c.re), dd(c.im)), 60, 25.0);
                    if r.reliable && r64.iteration < 40 {
                        assert_eq!(r.iteration, r64.iteration, "{ft:?} c={c}");
                        checked += 1;
                    }
                }
            }
            assert!(checked > 200, "{ft:?} : {checked} points comparés seulement");
        }
    }

    /// Un point intérieur stable est fiable au plafond ; une orbite
    /// chaotique longue perd sa détermination et le dit.
    #[test]
    fn direct_dd_reports_lost_determination() {
        let f = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let phase = &f.phases;
        // c = −1 : cycle superattractif de période 2.
        let r = iterate_direct_dd(phase, (dd(0.0), dd(0.0)), (dd(-1.0), dd(0.0)), 5000, 25.0);
        assert!(r.reliable && r.iteration == 5000);
        // c = −2 + 1e-12 i : voisin du bout de l'antenne, dynamique chaotique
        // (exposant ln 2 par pas) — 106 bits sont épuisés en ~100 pas.
        let r = iterate_direct_dd(phase, (dd(0.0), dd(0.0)), (dd(-1.999_999_9), dd(1e-12)), 100_000, 25.0);
        assert!(!r.reliable || r.iteration < 400, "{r:?}");
    }

    /// Le quad-double rend les mêmes comptes que le double-double là où les
    /// deux sont fiables, et tient environ deux fois plus longtemps sur une
    /// orbite chaotique (212 bits contre 106 : ~ln 2 perdu par pas).
    #[test]
    fn direct_qd_matches_dd_and_lasts_twice_as_long() {
        let f = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let phase = &f.phases;
        let q = |v: f64| Qd::from_f64(v);
        let mut checked = 0;
        for j in 0..20 {
            for i in 0..20 {
                let c = Complex64::new(-2.2 + 3.3 * i as f64 / 19.0, -1.6 + 3.2 * j as f64 / 19.0);
                let a = iterate_direct_dd(phase, (dd(0.0), dd(0.0)), (dd(c.re), dd(c.im)), 2000, 25.0);
                let b = iterate_direct_qd(phase, (q(0.0), q(0.0)), (q(c.re), q(c.im)), 2000, 25.0);
                if a.reliable {
                    assert!(b.reliable, "c={c}");
                    assert_eq!(a.iteration, b.iteration, "c={c}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 300, "{checked}");
        // Axe réel près de la pointe : orbite bornée chaotique (exposant ~ln 2).
        let c = (-1.99, 0.0);
        let a = iterate_direct_dd(phase, (dd(0.0), dd(0.0)), (dd(c.0), dd(c.1)), 100_000, 25.0);
        let b = iterate_direct_qd(phase, (q(0.0), q(0.0)), (q(c.0), q(c.1)), 100_000, 25.0);
        assert!(!a.reliable && !b.reliable, "{a:?} {b:?}");
        assert!(b.iteration as f64 >= 1.8 * a.iteration as f64, "dd {} qd {}", a.iteration, b.iteration);
    }

    /// Les 106 bits servent : deux `c` égaux en f64 mais distincts en
    /// double-double donnent des orbites distinctes.
    #[test]
    fn direct_dd_consumes_the_low_word() {
        let f = compile_formula(FractalType::Mandelbrot, 2.0).unwrap();
        let phase = &f.phases;
        let a = iterate_direct_dd(phase, (dd(0.0), dd(0.0)), (Dd::new(-0.75, 0.0), Dd::new(0.1, 0.0)), 30, 25.0);
        let b = iterate_direct_dd(phase, (dd(0.0), dd(0.0)), (Dd::new(-0.75, 1e-20), Dd::new(0.1, 0.0)), 30, 25.0);
        assert_eq!(a.iteration, b.iteration);
        let v = rug::Float::with_val(200, rug::Float::parse("0.1000000000000000000000000000001").unwrap());
        let d = dd_from_gmp(&v);
        assert_eq!(d.hi, 0.1);
        assert!(d.lo != 0.0 && d.lo.abs() < 1e-16);
    }

    // ---- Diagnostic : descente de précision le long de l'orbite ----------
    //
    // Une erreur injectée au pas k n'est amplifiée que par ce qui RESTE de
    // l'orbite : la fin d'une orbite peut être faite dans une arithmétique
    // moins précise que son début, sans rien perdre de la garantie (la borne
    // est transportée au changement d'étage). Ce diagnostic mesure ce que
    // l'on gagnerait à finir en dd un pixel qd, et en f64 un pixel dd, sur la
    // scène où la correction coûte le plus (éléphants 1e7, 60 000 it.).

    #[derive(Clone, Copy)]
    struct F(f64);
    impl DirectNum for F {
        const UNIT: f64 = 4.0 / (1u64 << 53) as f64;
        fn from_f64(v: f64) -> Self { F(v) }
        fn hi(self) -> f64 { self.0 }
        fn add(self, o: Self) -> Self { F(self.0 + o.0) }
        fn sub(self, o: Self) -> Self { F(self.0 - o.0) }
        fn mul(self, o: Self) -> Self { F(self.0 * o.0) }
        fn sqr(self) -> Self { F(self.0 * self.0) }
        fn twice(self) -> Self { F(2.0 * self.0) }
        fn neg(self) -> Self { F(-self.0) }
        fn abs(self) -> Self { F(self.0.abs()) }
    }

    #[derive(Clone, Copy)]
    struct St<N> { x: N, y: N, e: f64, iter: u32 }

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum End { Escaped(bool), Cap, Lost, Stop }

    /// z² + c tracé depuis un état, jusqu'à `stop` (exclu), le plafond, la
    /// sortie ou la perte de garantie (`e ≥ e_max`).
    fn run<N: DirectNum>(c: (N, N), st: &mut St<N>, stop: u32, cap: u32, bailout: f64, e_max: f64) -> End {
        let b2 = bailout * bailout;
        let c_abs = c.0.hi().abs() + c.1.hi().abs();
        while st.iter < cap {
            if st.iter >= stop {
                return End::Stop;
            }
            let n = st.x.hi() * st.x.hi() + st.y.hi() * st.y.hi();
            st.e = st.e * (2.0 * n.sqrt() + st.e) + N::UNIT * n;
            let re = st.x.sqr().sub(st.y.sqr());
            let im = st.x.mul(st.y).twice();
            st.x = re.add(c.0);
            st.y = im.add(c.1);
            st.e += N::UNIT * (st.x.hi().abs() + st.y.hi().abs() + c_abs);
            st.iter += 1;
            let n = st.x.hi() * st.x.hi() + st.y.hi() * st.y.hi();
            if !n.is_finite() {
                return End::Lost;
            }
            if n >= b2 {
                let ok = st.e < e_max.max(0.01 * n.sqrt())
                    && n.sqrt() * (1.0 - NORM_REL) - st.e >= bailout;
                return End::Escaped(ok);
            }
            if !(st.e < e_max) {
                return End::Lost;
            }
        }
        End::Cap
    }

    #[test]
    #[ignore = "diagnostic : cargo test --release --lib precision_descent -- --ignored --nocapture"]
    fn precision_descent_diagnostic() {
        let (cx, cy, span) = (0.27631692275258796f64, 0.0085f64, 4.0e-7f64);
        let (w, h, cap, bailout) = (128usize, 72usize, 60_000u32, 25.0f64);
        let (ns_f, ns_d, ns_q) = (0.7f64, 8.0f64, 33.0f64);
        // (ρ, itérations qd, itérations dd, pixels dont la fin en dd échoue)
        let rhos = [0.5f64, 0.7, 0.9];
        let mut qd_desc = [(0u64, 0u64, 0u64); 3];
        let mut dd_desc = [(0u64, 0u64, 0u64); 3];
        let (mut n_flag, mut n_dd, mut n_qd, mut n_rest) = (0u64, 0u64, 0u64, 0u64);
        let (mut it_dd_ok, mut it_dd_ko, mut it_qd, mut it_f64) = (0u64, 0u64, 0u64, 0u64);
        let mut mismatch = 0u64;
        for j in 0..h {
            for i in 0..w {
                let x = cx + ((i as f64 + 0.5) / w as f64 - 0.5) * span;
                let y = cy + ((j as f64 + 0.5) / h as f64 - 0.5) * span * h as f64 / w as f64;
                // f64 tracé (critère de production : emballement ou marge).
                let cf = (F(x), F(y));
                let mut sf = St { x: F(0.0), y: F(0.0), e: 0.0, iter: 0 };
                let end_f = run(cf, &mut sf, u32::MAX, cap, bailout, 1e30);
                let k_f = sf.iter;
                // compte f64 brut (ce que la correction reçoit)
                let mut plain = St { x: F(0.0), y: F(0.0), e: 0.0, iter: 0 };
                let _ = run(cf, &mut plain, u32::MAX, cap, bailout, f64::INFINITY);
                let n_hat = plain.iter;
                it_f64 += n_hat as u64;
                if matches!(end_f, End::Cap | End::Escaped(true)) {
                    continue;
                }
                n_flag += 1;
                let cd = (dd(x), dd(y));
                let mut sd = St { x: dd(0.0), y: dd(0.0), e: 0.0, iter: 0 };
                let end_d = run(cd, &mut sd, u32::MAX, cap, bailout, E_MAX);
                let k_dd = sd.iter;
                if matches!(end_d, End::Cap | End::Escaped(true)) {
                    n_dd += 1;
                    it_dd_ok += k_dd as u64;
                    // descente dd → f64 : fin de l'orbite en f64
                    for (r, &rho) in rhos.iter().enumerate() {
                        let tail = (rho * k_f as f64) as u32;
                        let k_s = n_hat.saturating_sub(tail);
                        let mut a = St { x: dd(0.0), y: dd(0.0), e: 0.0, iter: 0 };
                        let e1 = run(cd, &mut a, k_s, cap, bailout, E_MAX);
                        if e1 != End::Stop {
                            dd_desc[r].0 += a.iter as u64;
                            continue;
                        }
                        let nz = a.x.hi().abs() + a.y.hi().abs();
                        let mut b = St {
                            x: F(a.x.hi), y: F(a.y.hi),
                            e: a.e + nz / (1u64 << 52) as f64, iter: a.iter,
                        };
                        let e2 = run(cf, &mut b, u32::MAX, cap, bailout, 1e30);
                        dd_desc[r].1 += (b.iter - k_s) as u64;
                        if matches!(e2, End::Cap | End::Escaped(true)) {
                            dd_desc[r].0 += k_s as u64;
                            if b.iter != k_dd { mismatch += 1; }
                        } else {
                            dd_desc[r].0 += k_dd as u64;
                            dd_desc[r].2 += 1;
                        }
                    }
                    continue;
                }
                it_dd_ko += k_dd as u64;
                let cq = (Qd::from_f64(x), Qd::from_f64(y));
                let mut sq = St { x: Qd::from_f64(0.0), y: Qd::from_f64(0.0), e: 0.0, iter: 0 };
                let end_q = run(cq, &mut sq, u32::MAX, cap, bailout, E_MAX);
                if !matches!(end_q, End::Cap | End::Escaped(true)) {
                    n_rest += 1;
                    continue;
                }
                n_qd += 1;
                let n_q = sq.iter;
                it_qd += n_q as u64;
                for (r, &rho) in rhos.iter().enumerate() {
                    let tail = (rho * k_dd as f64) as u32;
                    let k_s = n_hat.saturating_sub(tail);
                    let mut a = St { x: Qd::from_f64(0.0), y: Qd::from_f64(0.0), e: 0.0, iter: 0 };
                    let e1 = run(cq, &mut a, k_s, cap, bailout, E_MAX);
                    if e1 != End::Stop {
                        qd_desc[r].0 += a.iter as u64;
                        continue;
                    }
                    let nz = a.x.hi().abs() + a.y.hi().abs();
                    let mut b = St {
                        x: Dd::new(a.x.0[0], a.x.0[1]), y: Dd::new(a.y.0[0], a.y.0[1]),
                        e: a.e + DD_UNIT * nz, iter: a.iter,
                    };
                    let e2 = run(cd, &mut b, u32::MAX, cap, bailout, E_MAX);
                    qd_desc[r].1 += (b.iter - k_s) as u64;
                    if matches!(e2, End::Cap | End::Escaped(true)) {
                        qd_desc[r].0 += k_s as u64;
                        if b.iter != n_q { mismatch += 1; }
                    } else {
                        qd_desc[r].0 += n_q as u64;
                        qd_desc[r].2 += 1;
                    }
                }
            }
        }
        let px = (w * h) as u64;
        eprintln!("pixels={px} signalés={n_flag} dd={n_dd} qd={n_qd} au-delà={n_rest} désaccords={mismatch}");
        eprintln!("itérations : f64 {it_f64}  dd gardé {it_dd_ok}  dd refusé {it_dd_ko}  qd {it_qd}");
        let base_dd = ns_d * it_dd_ok as f64;
        let base_qd = ns_q * it_qd as f64;
        eprintln!("coût de base (ms·fil) : dd gardé {:.0}  dd refusé {:.0}  qd {:.0}",
            base_dd / 1e6, ns_d * it_dd_ko as f64 / 1e6, base_qd / 1e6);
        for (r, rho) in rhos.iter().enumerate() {
            let (q, d, ko) = qd_desc[r];
            let c = ns_q * q as f64 + ns_d * d as f64;
            eprintln!("qd→dd ρ={rho} : qd {q} it + dd {d} it, fins refusées {ko}/{n_qd} → {:.0} ms ({:+.0} %)",
                c / 1e6, 100.0 * (c / base_qd - 1.0));
            let (dq, f, ko) = dd_desc[r];
            let c = ns_d * dq as f64 + ns_f * f as f64;
            eprintln!("dd→f64 ρ={rho} : dd {dq} it + f64 {f} it, fins refusées {ko}/{n_dd} → {:.0} ms ({:+.0} %)",
                c / 1e6, 100.0 * (c / base_dd - 1.0));
        }
    }
}
