//! Table BLA à coefficients **double-double** (~106 bits) pour le tier dd
//! Mandelbrot (`pixel_loop_dd`).
//!
//! La BLA f64 (`bla_dual::BlaTableUnified`) stocke `A`/`B` en `Mat2<f64>` :
//! appliquer un pas BLA `δ' = A·δ + B·dc` avec `A` f64 arrondit `δ` à 53 bits,
//! ré-introduisant le plancher que le tier dd cherche à lever — c'est pourquoi
//! `pixel_loop_dd` itérait SANS BLA (correct mais ~4-10× plus lent). Cette table
//! stocke `A`/`B` en `Mat2Dd` (dd) : le pas BLA reste ~106 bits, on retrouve le
//! skip d'itérations sans perte de précision (équivalent du BLA float128 de F3).
//!
//! Spécialisé Mandelbrot (phase `[Sqr, Add]`) — le seul type du tier dd :
//! single-step `A = 2·[Zx,-Zy; Zy,Zx]`, `r² = (ε·|Z|)²` (cf.
//! `bla_dual::build_bla_single_step`, cas Sqr avec jac initial = I). Le merge et
//! le lookup multi-niveaux miment `BlaTableUnified` ; seuls les coefficients
//! passent en dd (les rayons `r²` restent f64 — magnitudes).

use crate::fractal::bytecode::bla_dual::BLA_SKIP_LEVELS;
use crate::fractal::perturbation::dd::{ComplexDDExp, DoubleDouble};
use crate::fractal::perturbation::types::FloatExp;

/// Epsilon de validité de la table BLA dd = **2⁻⁸⁰**, GARDÉ par le traqueur
/// de fiabilité du tier dd. Partagé par le tier dd plein cadre et la
/// correction dd des pixels non fiables (G9.6).
///
/// Histoire en trois temps (2026-11-06), à ne pas refaire :
/// 1. 2⁻⁸⁰ SANS garde-fou laissait des pixels dd faux : l'hypothèse « erreur
///    par saut ~ε quelle que soit sa longueur » est fausse, un saut de l pas
///    en abandonne ≈ l·ε (lethal_weapon 96² vs GMP convergé : 59/78 justes).
/// 2. Passé à 2⁻¹⁰⁶ : justesse du dd sans BLA (70/78)… et son coût — à cet ε
///    la table ne saute presque plus rien (+24 à +35 % sur les scènes qui
///    escaladent : e50 0,61 → 0,75 s, dragon 1,25 → 1,46 s à 256²).
/// 3. Le tier dd a reçu son propre traqueur (`ShadowTrackerDd`, troncature
///    l·ε) avec second essai SANS BLA puis GMP. Un saut dont la troncature
///    compte fait s'emballer la borne, et le pixel est refait exactement : ε
///    peut donc redevenir 2⁻⁸⁰. Vérifié : cartes d'itérations IDENTIQUES à
///    celles de 2⁻¹⁰⁶ sur e50, dragon, e227, golden_spider, rug, magic à
///    256², et mêmes écarts au juge dd (pixel pour pixel en nombre) sur 75
///    cas du corpus à 96².
/// ⚠️ Cet ε n'est sûr QUE sous le traqueur dd (`FRACTALL_RELIABILITY=off` ou
/// `FRACTALL_RELIABILITY_DD=0` le retire : on retrouve alors l'état 1). Le
/// traqueur lit cette constante pour son terme l·ε : ne pas les désaccorder.
/// Contrepartie mesurée : quelques pixels de plus s'emballent et partent au
/// GMP (e227 5 → 7, golden_spider 10 → 16 à 256²).
pub const DD_BLA_EPSILON: f64 = 8.271_806_125_530_277e-25; // 2^-80

/// Epsilon de la table du SECOND essai, pour les pixels que 2⁻⁸⁰ ne garantit
/// pas : un saut y coûte moins que l'arrondi dd (2⁻¹⁰²), la table ne refuse donc
/// plus rien que le dd sans BLA garantirait — vérifié sur e227,
/// evolution_trees, golden_spider : mêmes pixels au-delà du dd à 2⁻¹¹² que sans
/// BLA, pour 60 000 pas au lieu de 1,1 million.
pub const DD_FINE_EPSILON: f64 = 1.925_929_944_387_235_9e-34; // 2^-112

/// Matrice 2×2 à coefficients `DoubleDouble` (~106 b). Range f64 (pas
/// d'exposant séparé) : suffit car les `A` réellement CONSULTÉS restent bornés
/// (`|A| ≲ 1/|δ|`), les merges hauts qui débordent saturent à ±inf → `r²=0` →
/// rejetés au lookup (comme la BLA f64).
#[derive(Clone, Copy, Debug)]
pub struct Mat2Dd {
    pub m00: DoubleDouble,
    pub m01: DoubleDouble,
    pub m10: DoubleDouble,
    pub m11: DoubleDouble,
}

impl Mat2Dd {
    pub const IDENTITY: Self = Self {
        m00: DoubleDouble { hi: 1.0, lo: 0.0 },
        m01: DoubleDouble::ZERO,
        m10: DoubleDouble::ZERO,
        m11: DoubleDouble { hi: 1.0, lo: 0.0 },
    };

    /// Produit matriciel `self · rhs` en dd.
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            m00: self.m00.mul(rhs.m00).add(self.m01.mul(rhs.m10)),
            m01: self.m00.mul(rhs.m01).add(self.m01.mul(rhs.m11)),
            m10: self.m10.mul(rhs.m00).add(self.m11.mul(rhs.m10)),
            m11: self.m10.mul(rhs.m01).add(self.m11.mul(rhs.m11)),
        }
    }

    /// Somme matricielle en dd.
    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            m00: self.m00.add(rhs.m00),
            m01: self.m01.add(rhs.m01),
            m10: self.m10.add(rhs.m10),
            m11: self.m11.add(rhs.m11),
        }
    }

    /// Norme opérateur 2 (plus grande valeur singulière), calculée en f64 sur
    /// les composantes hautes — c'est une magnitude pour les rayons `r²`, la
    /// précision dd y est superflue.
    #[inline]
    pub fn sup_norm_f64(self) -> f64 {
        let (a, b, c, d) = (
            self.m00.to_f64(),
            self.m01.to_f64(),
            self.m10.to_f64(),
            self.m11.to_f64(),
        );
        let mtm_00 = a * a + c * c;
        let mtm_01 = a * b + c * d;
        let mtm_11 = b * b + d * d;
        let trace = mtm_00 + mtm_11;
        let det = mtm_00 * mtm_11 - mtm_01 * mtm_01;
        let disc = (trace * trace - 4.0 * det).max(0.0);
        ((trace + disc.sqrt()) * 0.5).max(0.0).sqrt()
    }
}

/// Nœud BLA dd : `δ' = A·δ + B·dc`, valide pour `|δ|² < r2`, saute `l` iters.
#[derive(Clone, Copy, Debug)]
pub struct BlaStepDd {
    pub a: Mat2Dd,
    pub b: Mat2Dd,
    pub r2: f64,
    pub l: u32,
}

impl BlaStepDd {
    /// Single-step Mandelbrot au point de référence `Z` (dd) : `A = 2·[Zx,-Zy;
    /// Zy,Zx]`, `B = I`, `r² = (ε·|Z|)²` (jac initial = I ⇒ sup=1).
    #[inline]
    fn single_mandelbrot(z: ComplexDDExp, epsilon: f64) -> Self {
        let zx = z.re.to_dd();
        let zy = z.im.to_dd();
        let two_zx = zx.mul_f64(2.0);
        let two_zy = zy.mul_f64(2.0);
        let a = Mat2Dd {
            m00: two_zx,
            m01: two_zy.neg(),
            m10: two_zy,
            m11: two_zx,
        };
        // |Z| en f64 (Z borné O(1)) pour le rayon.
        let zf = z.to_complex64_approx();
        let r = epsilon * (zf.re * zf.re + zf.im * zf.im).sqrt();
        Self {
            a,
            b: Mat2Dd::IDENTITY,
            r2: r * r,
            l: 1,
        }
    }

    /// Compose deux BLAs adjacents `T_z = T_y ∘ T_x` (cf. `BlaMultiStep::merge`,
    /// mêmes formules F3 `bla.h:33-37`, coefficients en dd, rayons en f64).
    fn merge(x: Self, y: Self, c: f64) -> Self {
        let az = y.a.mul(x.a);
        let bz = y.a.mul(x.b).add(y.b);
        let sup_ax = x.a.sup_norm_f64();
        let sup_bx = x.b.sup_norm_f64();
        let rx = x.r2.sqrt();
        let ry = y.r2.sqrt();
        let rz = if sup_ax < 1e-20 {
            rx.min(ry).max(0.0)
        } else {
            let inner = (ry - sup_bx * c).max(0.0) / sup_ax;
            rx.min(inner).max(0.0)
        };
        Self {
            a: az,
            b: bz,
            r2: rz * rz,
            l: x.l + y.l,
        }
    }
}

/// Table BLA dd multi-niveaux (mirror de `BlaTableUnified`, coefficients dd).
#[derive(Clone, Debug)]
pub struct BlaTableDd {
    pub levels: Vec<Vec<BlaStepDd>>,
    /// ε de construction, que le traqueur doit lire (terme `l·ε`).
    pub epsilon: f64,
}

impl BlaTableDd {
    /// Construit la table pour une orbite référence dd Mandelbrot. `c_norm` =
    /// rayon image en espace-c (`max |δc|`) ; `epsilon` = facteur de précision.
    ///
    /// Les niveaux `< BLA_SKIP_LEVELS` (jamais consultés) ne sont PAS
    /// matérialisés : chaque nœud du premier niveau gardé est composé
    /// directement depuis ses `2^BLA_SKIP_LEVELS` pas unitaires, dans le MÊME
    /// ordre d'appariement que la pyramide complète (`node`), donc
    /// bit-identique à l'ancienne construction (verrou
    /// `direct_build_matches_full_pyramid`). Matérialiser le niveau 0 coûtait
    /// 144 o/iter (+ ½ + ¼) de pic mémoire : dragon (2 M iters) ≈ 500 Mo pour
    /// une table utilisée par 80 pixels. Construction parallèle (nœuds
    /// indépendants, ordre de collecte déterministe).
    pub fn build_mandelbrot(z_ref_dd: &[ComplexDDExp], c_norm: f64, epsilon: f64) -> Self {
        use rayon::prelude::*;
        let m = z_ref_dd.len().saturating_sub(1);
        if m == 0 {
            return Self { levels: Vec::new(), epsilon };
        }
        // Longueurs de la pyramide complète : len_{k+1} = ceil(len_k / 2),
        // jusqu'à 1 (même nombre de niveaux qu'avant).
        let mut lens = vec![m];
        while *lens.last().unwrap() > 1 {
            lens.push(lens.last().unwrap().div_ceil(2));
        }
        let nlevels = lens.len();
        let mut levels: Vec<Vec<BlaStepDd>> = vec![Vec::new(); BLA_SKIP_LEVELS.min(nlevels)];
        if nlevels <= BLA_SKIP_LEVELS {
            return Self { levels, epsilon };
        }
        // Nœud (k, j) de la pyramide complète, calculé depuis les pas unitaires :
        // merge des deux fils s'ils existent, sinon report du fils gauche
        // (élément impair en fin de niveau) — exactement la règle de la boucle
        // historique.
        fn node(
            z: &[ComplexDDExp],
            lens: &[usize],
            k: usize,
            j: usize,
            c_norm: f64,
            epsilon: f64,
        ) -> BlaStepDd {
            if k == 0 {
                return BlaStepDd::single_mandelbrot(z[j], epsilon);
            }
            let left = node(z, lens, k - 1, 2 * j, c_norm, epsilon);
            if 2 * j + 1 < lens[k - 1] {
                let right = node(z, lens, k - 1, 2 * j + 1, c_norm, epsilon);
                BlaStepDd::merge(left, right, c_norm)
            } else {
                left
            }
        }
        let first: Vec<BlaStepDd> = (0..lens[BLA_SKIP_LEVELS])
            .into_par_iter()
            .with_min_len(1024)
            .map(|j| node(z_ref_dd, &lens, BLA_SKIP_LEVELS, j, c_norm, epsilon))
            .collect();
        levels.push(first);
        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            let n = prev.len();
            let next: Vec<BlaStepDd> = (0..n.div_ceil(2))
                .into_par_iter()
                .with_min_len(1024)
                .map(|j| {
                    if 2 * j + 1 < n {
                        BlaStepDd::merge(prev[2 * j], prev[2 * j + 1], c_norm)
                    } else {
                        prev[2 * j]
                    }
                })
                .collect();
            levels.push(next);
        }
        Self { levels, epsilon }
    }

    /// Lookup FloatExp-aware (mirror de `BlaTableUnified::lookup_fexp`) : plus
    /// grand `l` valide à partir de `m` quand `|δ|² < r²`. `None` sinon.
    pub fn lookup_fexp(&self, m: usize, delta_norm_sqr_fexp: FloatExp) -> Option<&BlaStepDd> {
        let nlevels = self.levels.len();
        if nlevels <= BLA_SKIP_LEVELS {
            return None;
        }
        let top = if m == 0 {
            nlevels - 1
        } else {
            (m.trailing_zeros() as usize).min(nlevels - 1)
        };
        let mut level = top;
        while level >= BLA_SKIP_LEVELS {
            let nodes = &self.levels[level];
            let idx = m >> level;
            if idx < nodes.len() {
                let node = &nodes[idx];
                let r2_fexp = FloatExp::from_f64(node.r2);
                if delta_norm_sqr_fexp < r2_fexp {
                    return Some(node);
                }
            }
            if level == 0 {
                break;
            }
            level -= 1;
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::perturbation::dd::DoubleDoubleExp;
    use num_complex::Complex64;

    /// VERROU d'accord entre la table et le traqueur : l'ε de la BLA dd vaut
    /// 2⁻⁸⁰ et le traqueur dd est actif par défaut — l'un sans l'autre rend
    /// des pixels faux (cf. la doc de `DD_BLA_EPSILON`). Qui change l'ε doit
    /// re-vérifier la justesse (axe `truth` du harness) ; qui coupe le
    /// traqueur par défaut doit repasser l'ε à 2⁻¹⁰⁶.
    #[test]
    fn dd_bla_epsilon_is_paired_with_the_dd_tracker() {
        assert_eq!(DD_BLA_EPSILON, 2f64.powi(-80));
        assert_eq!(DD_FINE_EPSILON, 2f64.powi(-112));
        // Le traqueur compte bien la troncature l·ε avec CET ε : un saut de
        // 2²⁰ pas depuis une borne nulle laisse au moins l·ε·|Aδ|.
        use crate::fractal::bytecode::reliability::ShadowTrackerDd;
        let l = 1u32 << 20;
        let mut tracker = ShadowTrackerDd::new(0.0, DD_BLA_EPSILON);
        tracker.bla(1.0, 1.0, 0.0, l);
        assert!(tracker.err >= DD_BLA_EPSILON * l as f64, "borne {:e}", tracker.err);
    }

    fn cdd(re: f64, im: f64) -> ComplexDDExp {
        ComplexDDExp {
            re: DoubleDoubleExp::from_f64(re),
            im: DoubleDoubleExp::from_f64(im),
        }
    }

    /// Single-step Mandelbrot : A = 2·[Zx,-Zy; Zy,Zx].
    #[test]
    fn single_step_matches_2z() {
        let z = cdd(0.3, -0.4);
        let s = BlaStepDd::single_mandelbrot(z, 1e-6);
        assert!((s.a.m00.to_f64() - 0.6).abs() < 1e-12);
        assert!((s.a.m01.to_f64() - 0.8).abs() < 1e-12); // -2·(-0.4) = 0.8
        assert!((s.a.m10.to_f64() - (-0.8)).abs() < 1e-12);
        assert!((s.a.m11.to_f64() - 0.6).abs() < 1e-12);
        assert!(s.r2 > 0.0 && s.r2.is_finite());
        assert_eq!(s.l, 1);
    }

    /// Merge de 2 single-steps Mandelbrot : A = 4·Z0·Z1 (mult complexe), l=2.
    /// Compare à la BLA f64 (`BlaMultiStep::merge`) — mêmes formules.
    #[test]
    fn merge_matches_f64_bla() {
        use crate::fractal::bytecode::bla_dual::{build_bla_single_step, BlaMultiStep};
        use crate::fractal::bytecode::compile_formula;
        use crate::fractal::FractalType;

        let z0 = Complex64::new(0.2, 0.1);
        let z1 = Complex64::new(-0.3, 0.4);
        // dd
        let sd0 = BlaStepDd::single_mandelbrot(cdd(z0.re, z0.im), 1e-6);
        let sd1 = BlaStepDd::single_mandelbrot(cdd(z1.re, z1.im), 1e-6);
        let md = BlaStepDd::merge(sd0, sd1, 0.5);
        // f64
        let phase = &compile_formula(FractalType::Mandelbrot, 2.0)
            .unwrap()
            .phases[0];
        let mf = BlaMultiStep::merge(
            // z_land arbitraire : non lu par ce test (compare A/B/r² seulement).
            BlaMultiStep::from_single(build_bla_single_step(z0.re, z0.im, phase, 1e-6), z1),
            BlaMultiStep::from_single(build_bla_single_step(z1.re, z1.im, phase, 1e-6), z0),
            0.5,
        );
        assert_eq!(md.l, 2);
        assert!((md.a.m00.to_f64() - mf.a.m00).abs() < 1e-12);
        assert!((md.a.m01.to_f64() - mf.a.m01).abs() < 1e-12);
        assert!((md.b.m00.to_f64() - mf.b.m00).abs() < 1e-12);
        assert!((md.r2 - mf.r2).abs() < 1e-12 * mf.r2.max(1.0));
    }

    /// Construction historique (pyramide complète matérialisée puis niveaux
    /// bas vidés) — référence du verrou ci-dessous.
    fn build_full_pyramid(z_ref_dd: &[ComplexDDExp], c_norm: f64, epsilon: f64) -> BlaTableDd {
        let m = z_ref_dd.len().saturating_sub(1);
        if m == 0 {
            return BlaTableDd { levels: Vec::new(), epsilon };
        }
        let level0: Vec<BlaStepDd> = (0..m)
            .map(|i| BlaStepDd::single_mandelbrot(z_ref_dd[i], epsilon))
            .collect();
        let mut levels = vec![level0];
        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            let mut next: Vec<BlaStepDd> = Vec::with_capacity(prev.len().div_ceil(2));
            let mut i = 0;
            while i + 1 < prev.len() {
                next.push(BlaStepDd::merge(prev[i], prev[i + 1], c_norm));
                i += 2;
            }
            if i < prev.len() {
                next.push(prev[i]);
            }
            levels.push(next);
        }
        for l in 0..BLA_SKIP_LEVELS.min(levels.len()) {
            levels[l] = Vec::new();
        }
        BlaTableDd { levels, epsilon }
    }

    fn step_bits(s: &BlaStepDd) -> Vec<u64> {
        let mut v = vec![s.r2.to_bits(), s.l as u64];
        for m in [s.a, s.b] {
            for d in [m.m00, m.m01, m.m10, m.m11] {
                v.push(d.hi.to_bits());
                v.push(d.lo.to_bits());
            }
        }
        v
    }

    /// Verrou : la construction directe (sans niveaux bas matérialisés,
    /// parallèle) est BIT-IDENTIQUE à la pyramide complète, y compris aux
    /// longueurs impaires (report de l'élément de fin à chaque niveau) et aux
    /// orbites trop courtes pour un niveau consulté.
    #[test]
    fn direct_build_matches_full_pyramid() {
        let c = Complex64::new(-0.743_643_887_037_158, 0.131_825_904_205_33);
        let mut z = Complex64::new(0.0, 0.0);
        let mut orbit = vec![cdd(0.0, 0.0)];
        for _ in 0..5000 {
            z = z * z + c;
            if z.norm_sqr() > 4.0 {
                z = Complex64::new(z.re * 0.1, z.im * 0.1);
            }
            orbit.push(cdd(z.re, z.im));
        }
        for len in [1usize, 2, 3, 5, 8, 9, 10, 17, 33, 1000, 1023, 1024, 1025, 4097, 5001] {
            let o = &orbit[..len];
            let a = BlaTableDd::build_mandelbrot(o, 1e-12, 8.271_806_125_530_277e-25);
            let b = build_full_pyramid(o, 1e-12, 8.271_806_125_530_277e-25);
            assert_eq!(a.levels.len(), b.levels.len(), "len={len}");
            for (la, lb) in a.levels.iter().zip(&b.levels) {
                assert_eq!(la.len(), lb.len(), "len={len}");
                for (sa, sb) in la.iter().zip(lb) {
                    assert_eq!(step_bits(sa), step_bits(sb), "len={len}");
                }
            }
        }
    }

    /// Table sur une orbite Mandelbrot : structure niveaux + lookup cohérent.
    #[test]
    fn table_build_and_lookup() {
        let c = Complex64::new(-0.7, 0.3);
        let mut z = Complex64::new(0.0, 0.0);
        let mut orbit = vec![cdd(0.0, 0.0)];
        for _ in 0..40 {
            z = z * z + c;
            orbit.push(cdd(z.re, z.im));
        }
        let table = BlaTableDd::build_mandelbrot(&orbit, 1e-9, 1e-6);
        // m=8 aligné niveau 3 : delta minuscule → BLA l ≥ 8.
        let tiny = FloatExp::from_f64(1e-30);
        let res = table.lookup_fexp(8, tiny);
        assert!(res.is_some());
        assert!(res.unwrap().l >= 8);
        // delta énorme → aucun BLA valide.
        assert!(table.lookup_fexp(8, FloatExp::from_f64(1e30)).is_none());
    }
}
