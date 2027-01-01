//! Précision DESCENDANTE de l'orbite de référence `z ← z² + c`.
//!
//! L'arrondi d'un pas est amplifié par les suivants : au pas n, l'orbite porte
//! déjà une erreur `2^-prec · A(n)`, où `A` est la plus grande amplification
//! subie par un arrondi antérieur : `A ← max(1, |2z|·A)`. Garder des chiffres
//! sous cette erreur ne sert à rien. Le pas est donc calculé à
//! `prec − log2 A + GUARD` bits : les arrondis ajoutés sont `2^GUARD` fois plus
//! petits que l'erreur présente, et subissent ensuite la même amplification
//! qu'elle. Leur somme reste sous `n · 2^-GUARD` fois l'erreur d'une orbite à
//! pleine précision.
//!
//! `A` est un produit de modules, pas `dz/dc` : aucune annulation ne peut le
//! faire paraître petit. Il redescend quand l'orbite frôle 0 (l'erreur présente
//! y est écrasée du même facteur) et la précision remonte avec lui.
//!
//! La précision est une fonction pure de `A`, lui-même tiré de l'orbite
//! arrondie : une relecture depuis un point de contrôle refait les mêmes pas au
//! bit près. `FRACTALL_ORBIT_DESCENT=0` garde la pleine précision partout.

use num_complex::Complex64;
use rug::{Complex, Float};
use std::cmp::Ordering;
use std::sync::OnceLock;

use super::types::{ComplexExp, FloatExp};

/// Bits gardés sous l'erreur présente.
const GUARD: i64 = 40;
/// Précision plancher : l'orbite est relue en quad-double (212 bits).
const FLOOR: i64 = 320;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_ORBIT_DESCENT").ok().as_deref().map(str::trim), Some("0") | Some("off")))
}

/// `A²` = `g · 2^e`, `g` loin des bornes d'un f64.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Growth {
    g: f64,
    e: i64,
}

impl Default for Growth {
    fn default() -> Self {
        Self { g: 1.0, e: 0 }
    }
}

const LOW: f64 = 1e-60;
const HIGH: f64 = 1e60;

fn exponent(x: f64) -> i64 {
    ((x.to_bits() >> 52) & 0x7ff) as i64 - 1023
}

/// `|z|²` = `n · 2^e` (0 compris).
#[inline]
fn norm_sqr(z: ComplexExp) -> (f64, i64) {
    let plain = |x: FloatExp| x.mantissa == 0.0 || (-400..400).contains(&x.exponent);
    if plain(z.re) && plain(z.im) {
        let power = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
        let (x, y) = (z.re.mantissa * power(z.re.exponent), z.im.mantissa * power(z.im.exponent));
        let n = x * x + y * y;
        if n > 1e-240 {
            return (n, 0);
        }
    }
    let n = z.norm_sqr_fexp();
    (n.mantissa, n.exponent as i64)
}

impl Growth {
    /// Passe au pas suivant ; `z` : le point quitté.
    #[inline]
    fn advance(&mut self, z: ComplexExp) {
        let (n, e) = norm_sqr(z);
        self.g *= 4.0 * n;
        self.e += e;
        if !(LOW..HIGH).contains(&self.g) {
            if !(self.g > 0.0) {
                *self = Self::default();
                return;
            }
            let x = exponent(self.g);
            self.g *= 2f64.powi(-x as i32);
            self.e += x;
        }
        if exponent(self.g) + self.e < 0 {
            *self = Self::default();
        }
    }

    /// Bits du pas qui mène à l'erreur `A`, pour une orbite à `prec` bits.
    #[inline]
    fn bits(&self, prec: u32) -> u32 {
        let lost = (exponent(self.g) + self.e) >> 1;
        let need = (prec as i64 - lost + GUARD).max(FLOOR);
        (((need + 63) >> 6 << 6) as u32).min(prec)
    }

    /// Bits du pas qui quitte `z`, et l'état d'après.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(super) fn after(mut self, z: ComplexExp, prec: u32) -> (Self, i64) {
        self.advance(z);
        let lost = (exponent(self.g) + self.e) >> 1;
        (self, (prec as i64 - lost + GUARD).max(FLOOR).min(prec as i64))
    }

    /// Prépare le pas depuis `z` (`at` = `z` arrondi) : précision de `z` et des
    /// tampons.
    #[inline]
    pub(super) fn prepare(&mut self, z: &mut Complex, at: ComplexExp, prec: u32, t1: &mut Float, t2: &mut Float) {
        self.advance(at);
        let bits = self.bits(prec);
        if z.prec().0 != bits {
            z.set_prec(bits);
        }
        if t1.prec() != bits {
            t1.set_prec(bits);
            t2.set_prec(bits);
        }
    }
}

/// Critère de période « atom-domain » de Fraktaler-3 (`hybrid.cc:92`) :
/// `|Z[n+1]|² < r²·|dZ/dc|²`, `dZ/dc` suivi en f64 à exposant séparé.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AtomPeriod {
    /// `dZ/dc` = `d · 2^e`.
    d: Complex64,
    e: i64,
    /// `2^-e`, le 1 ajouté à chaque pas.
    one: f64,
    /// `r²` = `r2 · 2^r2_e`.
    r2: f64,
    r2_e: i64,
}

fn power(e: i64) -> f64 {
    2f64.powi(e.clamp(-1100, 1000) as i32)
}

impl AtomPeriod {
    pub(super) fn new(radius_sqr: FloatExp) -> Self {
        Self {
            d: Complex64::new(0.0, 0.0),
            e: 0,
            one: 1.0,
            r2: radius_sqr.mantissa,
            r2_e: radius_sqr.exponent as i64,
        }
    }

    /// Avance de `z` à `next` ; vrai si `next` ferme une période à l'échelle de
    /// la vue.
    #[inline]
    pub(super) fn step(&mut self, z: ComplexExp, next: ComplexExp) -> bool {
        // 2z = w · 2^s : les deux mantisses au même exposant.
        let s = if z.re.mantissa == 0.0 {
            z.im.exponent
        } else if z.im.mantissa == 0.0 {
            z.re.exponent
        } else {
            z.re.exponent.max(z.im.exponent)
        };
        let at = |x: FloatExp| x.mantissa * power((x.exponent - s) as i64);
        let w = if z.re.exponent == s && z.im.exponent == s {
            Complex64::new(z.re.mantissa, z.im.mantissa)
        } else {
            Complex64::new(at(z.re), at(z.im))
        };
        if (-300..300).contains(&s) {
            let two = f64::from_bits(((s + 1 + 1023) as u64) << 52);
            self.d = self.d * (w * two);
        } else {
            self.d *= w;
            self.e += s as i64 + 1;
            self.one = power(-self.e);
        }
        self.d.re += self.one;
        let mut n = self.d.norm_sqr();
        if !(LOW..HIGH).contains(&n) && n > 0.0 {
            let k = exponent(n) >> 1;
            self.d *= power(-k);
            self.e += k;
            self.one = power(-self.e);
            n = self.d.norm_sqr();
        }
        // Les exposants suffisent presque toujours.
        let (zn, ze) = norm_sqr(next);
        if n == 0.0 || self.r2 == 0.0 {
            return false;
        }
        let right = self.r2 * n;
        let right_e = self.r2_e + 2 * self.e;
        if zn > 0.0 && exponent(zn) + ze > exponent(right) + right_e + 1 {
            return false;
        }
        let exp = |m: f64, e: i64| {
            let x = FloatExp::from_f64(m);
            FloatExp { mantissa: x.mantissa, exponent: x.exponent + e as i32 }
        };
        zn == 0.0 || exp(zn, ze).partial_cmp(&exp(right, right_e)) == Some(Ordering::Less)
    }
}

#[cfg(test)]
mod tests {
    use super::super::orbit::fast_sqr_step;
    use super::*;

    fn at(z: &Complex) -> ComplexExp {
        ComplexExp::from_gmp(z)
    }

    /// Paramètre réel le plus proche de −2 dont l'orbite revient à 0 en `n` pas.
    fn antenna_nucleus(n: u32, bits: u32) -> String {
        let last = |c: &Float| {
            let mut z = Float::new(bits);
            for _ in 0..n {
                z.square_mut();
                z += c;
            }
            z
        };
        let mut lo = Float::with_val(bits, -2);
        let mut step = Float::with_val(bits, 1) >> (2 * n + 4);
        let mut hi = Float::with_val(bits, &lo + &step);
        while last(&hi) > 0 {
            step <<= 1;
            hi = Float::with_val(bits, &lo + &step);
        }
        for _ in 0..bits - 2 * n {
            let mid = Float::with_val(bits, &lo + &hi) >> 1;
            if last(&mid) > 0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo.to_string_radix(10, None)
    }

    /// Contre une orbite à précision quadruple : la descente ne perd rien de plus
    /// que la pleine précision, tout en travaillant sur moins de bits — y compris
    /// quand l'orbite frôle 0 et que la précision doit remonter.
    #[test]
    fn descending_orbit_is_as_accurate_as_full_precision() {
        // Bord chaotique, point parabolique, centre de période 150 près de −2 :
        // l'amplification monte à 2^300 puis l'orbite revient sur 0.
        let nucleus = antenna_nucleus(150, 1200);
        for (re, im, n) in [
            ("-1.9", "1e-400", 1200),
            ("0.2500000000000001", "0.0000000000000001", 900),
            (nucleus.as_str(), "0", 1000),
        ] {
            let prec = 1280;
            let c = |p: u32| {
                Complex::with_val(p, (Float::with_val(prec, Float::parse(re).unwrap()), Float::with_val(prec, Float::parse(im).unwrap())))
            };
            let (c0, cx) = (c(prec), c(4 * prec));
            let run = |z: &mut Complex, c: &Complex, t: &mut [Float; 2]| {
                let [a, b] = t;
                fast_sqr_step(z, c, a, b)
            };
            let buf = |p| [Float::new(p), Float::new(p)];
            let (mut z, mut full, mut exact) = (Complex::new(prec), Complex::new(prec), Complex::new(4 * prec));
            let (mut tz, mut tf, mut te) = (buf(prec), buf(prec), buf(4 * prec));
            let mut g = Growth::default();
            let (mut least, mut rises, mut bits) = (prec, 0, prec);
            for i in 0..n {
                let [a, b] = &mut tz;
                let here = at(&z);
                g.prepare(&mut z, here, prec, a, b);
                rises += (z.prec().0 > bits) as u32;
                bits = z.prec().0;
                least = least.min(bits);
                run(&mut z, &c0, &mut tz);
                run(&mut full, &c0, &mut tf);
                run(&mut exact, &cx, &mut te);
                if exact.real().to_f64().abs() > 1e3 {
                    break;
                }
                let gap = |v: &Complex| Float::with_val(64, Complex::with_val(4 * prec, v - &exact).norm_ref()).to_f64_exp();
                let ((m, e), (mf, ef)) = (gap(&z), gap(&full));
                // Erreur au carré : au plus 2^8 fois celle de la pleine
                // précision, ou sous l'amplification suivie.
                let bound = 2 * -(prec as i64) + g.e + exponent(g.g) + 2 * 12;
                assert!(m == 0.0 || (e as i64) <= bound.max(if mf == 0.0 { i64::MIN } else { ef as i64 + 16 }), "{re} pas {i} : 2^{e} contre 2^{ef}, borne 2^{bound}");
            }
            if re == "-1.9" {
                assert!(least < prec - 200, "{re} : {least} bits");
            }
            if im == "0" {
                assert!(least < prec - 200, "{re} : {least} bits");
                assert!(rises > 2, "{re} : {rises} remontées");
            }
        }
    }

    /// Le critère d'atome est celui de la récurrence en exposant étendu.
    #[test]
    fn atom_period_matches_the_extended_recurrence() {
        for (re, im) in [(-0.743643887037158, 0.131825904205311), (-1.754877666246692, 1e-13), (0.3, 0.02)] {
            for radius in [1e-9, 1e-14, 1e-200] {
                let r2 = FloatExp::from_f64(radius).sqr();
                let c = Complex::with_val(400, (re, im));
                let mut z = Complex::new(400);
                let (mut a, mut b) = (Float::new(400), Float::new(400));
                let mut fast = AtomPeriod::new(r2);
                let mut d = ComplexExp::zero();
                for i in 0..2000 {
                    let from = at(&z);
                    fast_sqr_step(&mut z, &c, &mut a, &mut b);
                    if z.real().to_f64().abs() > 1e5 {
                        break;
                    }
                    let to = at(&z);
                    d = d.mul(ComplexExp { re: from.re + from.re, im: from.im + from.im });
                    d.re = d.re + FloatExp::from_f64(1.0);
                    let want = to.norm_sqr_fexp().partial_cmp(&(r2 * d.norm_sqr_fexp())) == Some(Ordering::Less);
                    assert_eq!(fast.step(from, to), want, "{re} {radius:e} pas {i}");
                }
            }
        }
    }
}
