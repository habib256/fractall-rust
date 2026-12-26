//! Newton et Nova f64 TRACÉS (2026-12-25) : boucles bit-identiques à
//! `iterations::newton` / `iterations::nova`, avec la borne d'erreur `E`.
//!
//! Même carte pour les deux, `F(z) = z − (z^d − 1)/(d·z^(d−1)) + c` (Newton :
//! `c = 0`, `z₀` = le pixel ; Nova : `d = 3`, `z₀ = 1`, `c` = le pixel). Avec
//! `p = z^(d−1)`, `n = z·p − 1`, `q = d·p`, `s = n/q`, `a = |ẑ|` :
//! - `F' = (d−1)/d·(1 − z^−d) = (d−1)·s/z` : la dérivée EXACTE se lit sur le
//!   pas déjà calculé, et s'annule aux racines (l'erreur s'y contracte) ;
//! - `F'' = (d−1)/z^(d+1)`, donc le reste du second ordre est au plus
//!   `½E²(d−1)/(a−E)^(d+1)` ; sous `E ≤ a/(8(d+1))` on a
//!   `(a−E)^(d+1) ≥ 0,88·a^(d+1) = 0,88·|q|·a²/d` — ni puissance ni racine ;
//!   au-delà de ce rayon le pixel est signalé ;
//! - arrondis (`U64` = 2u, produit complexe ≤ √5u) : `p` ≤ (d−2)·2U64
//!   relatif, `n` ≤ (d−1)·2U64·a^d + U64·|n|, et `a^d/|q| = a/d` :
//!   `ρ_s ≤ 2U64·a + (2d + 3)·U64·|s|`.
//!
//! Sorties : évasion, pôle (`|q|` sous un seuil) et, pour Nova, convergence
//! (`|z' − z| < 1e-7·max(1, |z'|)`) ; chacune est jugée À CHAQUE pas contre
//! l'erreur de sa grandeur — un pas trop tôt ou trop tard change le compte.

use num_complex::Complex64;

use super::scalar_reliability::{start_undetermined, E_MAX_NL, U64};
use crate::fractal::{FractalParams, FractalType};

/// Seuils de sortie des boucles de production.
pub(super) const NEWTON_POLE: f64 = 1e-12;
pub(super) const NOVA_POLE: f64 = 1e-10;
pub(super) const NOVA_CONV: f64 = 1e-7;

/// Degré de Newton, comme la boucle de production (sans la validation de la
/// vue de [`tracked_degree`], qui n'a rien à faire dans la boucle par pixel).
#[inline(always)]
pub(super) fn degree(params: &FractalParams) -> u32 {
    let d = params.seed.re.round() as i32;
    if d <= 0 {
        3
    } else {
        d as u32
    }
}

/// Degré suivi de Newton, 3 pour Nova ; `None` si la boucle de production
/// passe par ses pas de secours (`|q|² > 1e150` ou degré hors plage), ou si la vue dépasse le quad-double (Newton y est rendu en GMP).
pub(crate) fn tracked_degree(params: &FractalParams) -> Option<u32> {
    let r = params.bailout;
    match params.fractal_type {
        FractalType::Newton => {
            let d = degree(params);
            let pixel = crate::fractal::perturbation::effective_pixel_size(params);
            // `|z| < R` avant chaque pas : `|q|² ≤ d²·R^(2(d−1))`.
            let q2 = 2.0 * (f64::from(d).log10() + f64::from(d - 1) * r.max(1.0).log10());
            ((2..=64).contains(&d) && r > 0.0 && q2 < 149.0 && pixel > 1e-45).then_some(d)
        }
        FractalType::Nova => (r > 0.0 && r <= 1e30).then_some(3),
        _ => None,
    }
}

/// Constantes de la borne, par degré.
#[derive(Clone, Copy)]
pub(super) struct Bound {
    pub d1: f64,
    /// `0,57·d(d−1)`.
    pub second: f64,
    /// `8(d+1)`.
    pub radius: f64,
    /// `(2d + 3)·U64`.
    pub step: f64,
    /// Erreur relative de `|q|` par unité de `E/a`, puis arrondi.
    pub pole_e: f64,
    pub pole_u: f64,
}

impl Bound {
    /// `u` : unité d'arrondi (marge comprise) de l'arithmétique.
    pub fn new(d: u32, u: f64) -> Self {
        let d = d as f64;
        Bound {
            d1: d - 1.0,
            second: 0.57 * d * (d - 1.0),
            radius: 8.0 * (d + 1.0),
            step: (2.0 * d + 3.0) * u,
            pole_e: 1.2 * (d - 1.0),
            pole_u: 4.0 * d * u,
        }
    }
}

/// Borne suivante et verdict « indéterminé » d'un pas (scalaire).
/// `z`, `s`, `q2 = |q|²` avant le pas ; `t = z − s`, `zn = t + c`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn advance(b: &Bound, a: f64, s: Complex64, q2: f64, t: Complex64, zn: Complex64, e: f64, e_c: f64) -> (f64, bool) {
    let sa = s.norm_sqr().sqrt();
    let rs = 2.0 * U64 * a + b.step * sa;
    let far = !(e * b.radius <= a);
    let prop = e * (b.d1 * (sa + rs) / a + b.second * e / (q2.sqrt() * (a * a)));
    let rnd = rs + U64 * ((t.re.abs() + t.im.abs()) + (zn.re.abs() + zn.im.abs())) + e_c;
    ((prop + rnd) * (1.0 + 64.0 * U64), far)
}

/// `|q|` est-il à portée d'erreur du seuil `pole` ? (`e/a` hors rayon ⇒ oui.)
#[inline(always)]
fn pole_undetermined(b: &Bound, a: f64, q2: f64, e: f64, pole: f64) -> bool {
    let q = q2.sqrt();
    !(e * b.radius <= a) || !((q - pole).abs() > q * (b.pole_e * e / a + b.pole_u))
}

/// Évasion indéterminée ou borne trop grande (cf. `sq_bound_unreliable`).
#[inline(always)]
fn escape_undetermined(n2: f64, bailout: f64, e: f64) -> bool {
    let d = n2 - bailout * bailout;
    d.abs() <= e * (2.0 * bailout + E_MAX_NL) || !(e < E_MAX_NL)
}

/// Newton : `iterations::newton_orbit` tracée. `e0` : erreur du pixel.
pub(super) fn newton_f64(z0: Complex64, degree: u32, e0: f64, iteration_max: u32, bailout: f64) -> (u32, Complex64, bool) {
    let b = Bound::new(degree, U64);
    let bailout_sqr = bailout * bailout;
    let one = Complex64::new(1.0, 0.0);
    let degree_c = Complex64::new(f64::from(degree), 0.0);
    let short_cycles = crate::fractal::cycle::shortcut_enabled();
    let mut z = z0;
    let mut previous = z;
    let mut n2 = z.norm_sqr();
    let mut i = 0u32;
    let mut cyc = crate::fractal::cycle::CycleCut::<2>::new();
    let mut e = e0;
    let mut bad = start_undetermined(n2, e0, bailout);
    while i < iteration_max && n2 < bailout_sqr {
        let power = z.powu(degree - 1);
        let numerator = power * z - one;
        let denominator = degree_c * power;
        let q2 = denominator.norm_sqr();
        let a = n2.sqrt();
        bad = bad || pole_undetermined(&b, a, q2, e, NEWTON_POLE);
        if q2 < NEWTON_POLE * NEWTON_POLE {
            break;
        }
        let current = z;
        let s = numerator / denominator;
        z -= s;
        i += 1;
        n2 = z.norm_sqr();
        if !bad {
            let far;
            (e, far) = advance(&b, a, s, q2, z, z, e, 0.0);
            bad = far || escape_undetermined(n2, bailout, e);
        }
        // Raccourci de production : racine figée ou alternance de deux valeurs.
        if short_cycles && z.re.to_bits() == previous.re.to_bits() && z.im.to_bits() == previous.im.to_bits() {
            if (iteration_max - i) % 2 == 1 {
                z = current;
            }
            i = iteration_max;
            break;
        }
        previous = current;
        cyc.observe_each(&mut i, iteration_max, [z.re, z.im]);
    }
    (i, z, bad)
}

/// Nova (`p = 3`, relaxation 1) : `iterations::nova` tracée. `e_c` : erreur
/// du pixel.
///
/// Même borne qu'[`advance`], écrite pour le débit : `|q| = 3|z|²` à quelques
/// `u` près (couverts par `pole_u` et par l'arrondi de `0,57`), donc ni racine
/// de `|q|²` ni division de plus que `1/a`.
pub(super) fn nova_f64(c: Complex64, e_c: f64, iteration_max: u32, bailout: f64) -> (u32, Complex64, bool) {
    let b = Bound::new(3, U64);
    let bailout_sqr = bailout * bailout;
    let one = Complex64::new(1.0, 0.0);
    let three = Complex64::new(3.0, 0.0);
    let mut z = one;
    let mut n2 = 1.0;
    let mut i = 0u32;
    let mut cyc = crate::fractal::cycle::CycleCut::<2>::new();
    let mut e = 0.0;
    let mut bad = false;
    while i < iteration_max {
        let z_sq = z * z;
        let numerator = z_sq * z - one;
        let denominator = three * z_sq;
        let q2 = denominator.norm_sqr();
        let a = f64::sqrt(n2);
        let inv = 1.0 / a;
        let q = 3.0 * n2;
        bad = bad
            || !(e * b.radius <= a)
            || !(q * (b.pole_e * e * inv + b.pole_u) < (q - NOVA_POLE).abs());
        if q2 < 1e-20 {
            break;
        }
        let s = numerator / denominator;
        let prev = z;
        let t = z - s;
        z = t + c;
        let diff_sq = (z - prev).norm_sqr();
        n2 = z.norm_sqr();
        let denom = if n2 < 1.0 { 1.0 } else { n2 };
        if !bad {
            let sa = s.norm_sqr().sqrt();
            let rs = 2.0 * U64 * a + b.step * sa;
            let inv2 = inv * inv;
            let prop = e * (b.d1 * (sa + rs) * inv + b.second / 3.0 * e * (inv2 * inv2));
            let rnd = rs + U64 * ((t.re.abs() + t.im.abs()) + (z.re.abs() + z.im.abs())) + e_c;
            let en = (prop + rnd) * (1.0 + 64.0 * U64);
            let (diff, lim) = (diff_sq.sqrt(), NOVA_CONV * denom.sqrt());
            bad = escape_undetermined(n2, bailout, en)
                || (diff - lim).abs() <= (e + en) * (1.0 + 1e-6) + 8.0 * U64 * (diff + lim);
            e = en;
        }
        if diff_sq / denom < NOVA_CONV * NOVA_CONV || n2 > bailout_sqr {
            break;
        }
        i += 1;
        cyc.observe_each(&mut i, iteration_max, [z.re, z.im]);
    }
    (i, z, bad)
}

#[cfg(test)]
#[path = "scalar_newton_tests.rs"]
mod tests;
