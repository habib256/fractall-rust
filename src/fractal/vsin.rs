//! `sin x`, `cos x`, `sinh y`, `cosh y` en f64, `L` voies de front.
//!
//! Les boucles Sin passaient ~70 ns par itération dans `sincos` et `expm1` de
//! la libm, un pixel à la fois. Ici rien ne branche : LLVM vectorise, et le
//! scalaire ([`parts`]) est la version à UNE voie du même code. Mêmes
//! opérations IEEE, donc mêmes bits pour 1 ou 8 voies, avec ou sans AVX2 — et
//! sur toutes les plateformes, ce que la libm ne garantit pas (⚠️ jamais de
//! `mul_add` ici).
//!
//! Réductions et polynômes de fdlibm (`k_sin`, `k_cos`, `e_exp`). Erreur de
//! chaque composante ≤ [`ERR_ULP`] ulp (verrou `parts_match_mpfr`).

use std::array::from_fn;

use num_complex::Complex64;

/// Domaine de [`parts_lanes`] : `|x| ≤ X_MAX` (réduction exacte), `|y| ≤ Y_MAX`
/// (exponentielle finie).
pub(crate) const X_MAX: f64 = 1.0e5;
pub(crate) const Y_MAX: f64 = 700.0;
/// Erreur relative maximale d'une composante, en ulp (2⁻⁵²).
#[cfg(test)]
pub(crate) const ERR_ULP: f64 = 2.0;

/// `1,5·2⁵²` : `(v + ROUND) − ROUND` est l'entier le plus proche de `v`, que
/// les bits bas de `v + ROUND` portent en complément à deux.
const ROUND: f64 = 6755399441055744.0;

/// Une composante sur toutes les voies.
type A<const L: usize> = [f64; L];

/// `(sin x, cos x, sinh y, cosh y)` par voie, dans le domaine ci-dessus.
#[inline(always)]
pub(crate) fn parts_lanes<const L: usize>(x: A<L>, y: A<L>) -> (A<L>, A<L>, A<L>, A<L>) {
    let trig: [(f64, f64); L] = from_fn(|l| sin_cos(x[l]));
    let hyp: [(f64, f64); L] = from_fn(|l| sinh_cosh(y[l]));
    (from_fn(|l| trig[l].0), from_fn(|l| trig[l].1), from_fn(|l| hyp[l].0), from_fn(|l| hyp[l].1))
}

/// Même calcul pour un point ; hors du domaine, la libm.
#[inline(always)]
pub(crate) fn parts(z: Complex64) -> (f64, f64, f64, f64) {
    if z.re.abs() <= X_MAX && z.im.abs() <= Y_MAX {
        let (s, c) = sin_cos(z.re);
        let (sh, ch) = sinh_cosh(z.im);
        (s, c, sh, ch)
    } else {
        libm_parts(z)
    }
}

#[cold]
#[inline(never)]
fn libm_parts(z: Complex64) -> (f64, f64, f64, f64) {
    let (s, c) = z.re.sin_cos();
    (s, c, z.im.sinh(), z.im.cosh())
}

/// `cond ? a : b` sans branchement.
#[inline(always)]
fn pick(cond: bool, a: f64, b: f64) -> f64 {
    let m = (cond as u64).wrapping_neg();
    f64::from_bits((a.to_bits() & m) | (b.to_bits() & !m))
}

/// `t²`, avec `t` ramené à 1e-10 au moins : la correction relative y est déjà
/// sous 1e-20, et une orbite attirée par 0 ne paie pas les sous-normaux.
#[inline(always)]
fn sqr_floor(t: f64) -> f64 {
    let m = pick(t > 1e-10, t, 1e-10);
    m * m
}

#[inline(always)]
fn sin_cos(x: f64) -> (f64, f64) {
    const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
    // π/2 en trois morceaux : les deux premiers ont 33 bits, `n·P` y est exact.
    const P1: f64 = 1.57079632673412561417e+00;
    const P2: f64 = 6.07710050630396597660e-11;
    const P2T: f64 = 2.02226624879595063154e-21;
    let m = x * TWO_OVER_PI + ROUND;
    let n = m - ROUND;
    let q = m.to_bits();
    let t = x - n * P1;
    let w = n * P2;
    let r = t - w;
    let w = n * P2T - ((t - r) - w);
    // `a − b` = argument réduit, |a| ≤ π/4.
    let a = r - w;
    let b = w - (r - a);
    let z = sqr_floor(a.abs());
    let half = 0.5 * z;
    let ps = 1.66666666666666324348e-01
        + z * (-8.33333333332248946124e-03
            + z * (1.98412698298579493134e-04
                + z * (-2.75573137070700676789e-06
                    + z * (2.50507602534068634195e-08 + z * -1.58969099521155010221e-10))));
    let pc = 4.16666666666666019037e-02
        + z * (-1.38888888888741095749e-03
            + z * (2.48015872894767294178e-05
                + z * (-2.75573143513906633035e-07
                    + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11))));
    // Soustraction d'un `+0` : `sin(−0) = −0`.
    let s = a - (a * (z * ps) + b * (1.0 - half));
    let one = 1.0 - half;
    let c = one + (((1.0 - one) - half) + (z * (z * pc) + a * b));
    // Quadrant : échange et signes.
    let odd = (q & 1).wrapping_neg();
    let (sb, cb) = (s.to_bits(), c.to_bits());
    let sin = ((sb & !odd) | (cb & odd)) ^ ((q & 2) << 62);
    let cos = ((cb & !odd) | (sb & odd)) ^ ((q.wrapping_add(1) & 2) << 62);
    (f64::from_bits(sin), f64::from_bits(cos))
}

#[inline(always)]
fn sinh_cosh(y: f64) -> (f64, f64) {
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;
    let a = y.abs();
    let m = a * std::f64::consts::LOG2_E + ROUND;
    let k = m - ROUND;
    let hi = a - k * LN2_HI;
    let lo = k * LN2_LO;
    let r = hi - lo;
    let t = sqr_floor(r.abs());
    let c = r - t
        * (1.66666666666666019037e-01
            + t * (-2.77777777770155933842e-03
                + t * (6.61375632143793436117e-05
                    + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))));
    let e = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    let e = e * f64::from_bits(m.to_bits().wrapping_add(1023) << 52);
    let inv = 1.0 / e;
    // Sous 1, `e^a − e^−a` s'annule : série de Taylor (reste < 2e-20).
    let z = sqr_floor(a);
    let p = 1.0 / 6.0
        + z * (1.0 / 120.0
            + z * (1.0 / 5040.0
                + z * (1.0 / 362_880.0
                    + z * (1.0 / 39_916_800.0
                        + z * (1.0 / 6_227_020_800.0
                            + z * (1.0 / 1_307_674_368_000.0
                                + z * (1.0 / 355_687_428_096_000.0 + z * (1.0 / 121_645_100_408_832_000.0))))))));
    let sh = pick(a < 1.0, a + a * (z * p), 0.5 * (e - inv));
    (f64::from_bits(sh.to_bits() | (y.to_bits() & (1 << 63))), 0.5 * (e + inv))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rug::Float;

    fn arguments() -> Vec<f64> {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2};
        let mut v = vec![0.0, 5e-324, 1e-300, 1e-160, 1e-20, 9.9e-11, 1.01e-10, 1e-8, 0.999999, 1.0, 1.000001];
        for k in 1..400 {
            // Multiples de π/4, π/2, ln 2/2 : frontières des réductions.
            for step in [FRAC_PI_4, FRAC_PI_2, 0.5 * LN_2] {
                let t = k as f64 * step;
                v.extend([t, t.next_down(), t.next_up(), t * (1.0 + 1e-9)]);
            }
        }
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..60_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = s as f64 / u64::MAX as f64;
            v.push(match i % 4 {
                0 => u,
                1 => u * 8.0,
                2 => u * Y_MAX,
                _ => (u * 40.0 - 40.0).exp2(),
            });
        }
        v
    }

    #[test]
    fn parts_match_mpfr() {
        let mut worst = [0f64; 4];
        let mut check = |i: usize, got: f64, exact: Float| {
            let err = Float::with_val(300, &exact - got).abs();
            // Résultat sous-normal : l'arrondi y est absolu.
            let scale = exact.to_f64().abs().max(f64::MIN_POSITIVE) * f64::EPSILON;
            worst[i] = worst[i].max(err.to_f64() / scale);
        };
        for v in arguments() {
            for v in [v, -v] {
                let (s, c, sh, ch) = parts(Complex64::new(v, v.clamp(-Y_MAX, Y_MAX)));
                let x = Float::with_val(300, v);
                check(0, s, x.clone().sin());
                check(1, c, x.clone().cos());
                if v.abs() <= Y_MAX {
                    check(2, sh, x.clone().sinh());
                    check(3, ch, x.cosh());
                }
                assert_eq!((s.is_sign_negative(), sh.is_sign_negative()), {
                    let r = v.sin();
                    (r.is_sign_negative(), v.is_sign_negative())
                }, "{v}");
            }
            let big = v * (X_MAX / Y_MAX);
            if big <= X_MAX {
                let x = Float::with_val(300, big);
                let (s, c, ..) = parts(Complex64::new(big, 0.0));
                check(0, s, x.clone().sin());
                check(1, c, x.cos());
            }
        }
        eprintln!("erreur max (ulp) : sin {:.2} cos {:.2} sinh {:.2} cosh {:.2}", worst[0], worst[1], worst[2], worst[3]);
        assert!(worst.iter().all(|&w| w <= ERR_ULP), "{worst:?}");
    }

    #[test]
    fn lanes_match_one_point_bit_for_bit() {
        let v = arguments();
        for (x, y) in v.chunks_exact(8).zip(v[3..].chunks_exact(8)) {
            let (x, y): (A<8>, A<8>) = (from_fn(|l| x[l]), from_fn(|l| -y[l].min(Y_MAX)));
            let (s, c, sh, ch) = parts_lanes(x, y);
            for l in 0..8 {
                let one = parts(Complex64::new(x[l], y[l]));
                let bits = |v: (f64, f64, f64, f64)| [v.0, v.1, v.2, v.3].map(f64::to_bits);
                assert_eq!(bits((s[l], c[l], sh[l], ch[l])), bits(one), "{} {}", x[l], y[l]);
            }
        }
    }
}
