use num_complex::Complex64;
use rug::{Complex, Float};
use std::ops::{Add, Mul, Sub};

/// Résultat commun d'une itération de perturbation par pixel.
///
/// Placé dans les types partagés afin que les pixel-loops bytecode ne
/// dépendent pas du module d'implémentation historique `delta`.
pub struct DeltaResult {
    pub iteration: u32,
    pub z_final: Complex64,
    pub glitched: bool,
    pub suspect: bool,
    /// Détecteur de fiabilité (G9.6) : borne d'erreur absolue finale sur z
    /// (cf. `bytecode::reliability`) ; le pixel est non fiable quand elle
    /// s'est EMBALLÉE (≥ `reliability_runaway()`, 1e30). `0.0` hors du
    /// fast-path tracké (aucune information = réputé fiable).
    pub error_bound: f32,
    /// Distance estimation (if computed). f64::INFINITY if not computed or invalid.
    pub distance: f64,
    /// Whether the point is in the interior of the set.
    pub is_interior: bool,
    /// Whether the phase changed during hybrid rebasing.
    pub phase_changed: bool,
    /// Smooth (fractional) iteration count for continuous coloring.
    pub smooth_iteration: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatExp {
    pub mantissa: f64,
    pub exponent: i32,
}

impl FloatExp {
    #[inline(always)]
    pub fn zero() -> Self {
        Self {
            mantissa: 0.0,
            exponent: 0,
        }
    }

    #[inline(always)]
    pub fn from_f64(value: f64) -> Self {
        if value == 0.0 {
            return Self::zero();
        }
        let (mantissa, exponent) = frexp(value);
        Self { mantissa, exponent }
    }

    #[inline(always)]
    pub fn new(mantissa: f64, exponent: i32) -> Self {
        if mantissa == 0.0 {
            return Self::zero();
        }
        let (m, e) = frexp(mantissa);
        Self {
            mantissa: m,
            exponent: exponent + e,
        }
    }

    #[inline(always)]
    pub fn abs(self) -> Self {
        Self {
            mantissa: self.mantissa.abs(),
            exponent: self.exponent,
        }
    }

    /// Create a FloatExp from a GMP Float, preserving the extended exponent range.
    /// This allows storing values that would overflow or underflow f64.
    pub fn from_gmp(value: &Float) -> Self {
        if value.is_zero() {
            return Self::zero();
        }
        // Get exponent directly from GMP (avoids precision loss)
        let exp = value.get_exp().unwrap_or(0);
        // Get mantissa by scaling: mantissa = value * 2^(-exp)
        // For normalized floats, mantissa is in [0.5, 1.0)
        let mut mantissa_float = value.clone();
        // Scale to get mantissa in [0.5, 1.0)
        if exp != 0 {
            mantissa_float >>= exp;
        }
        let mantissa = mantissa_float.to_f64();
        Self {
            mantissa,
            exponent: exp,
        }
    }

    #[inline(always)]
    pub fn to_gmp(self, prec: u32) -> Float {
        let v = Float::with_val(prec.max(53), self.mantissa);
        if self.exponent >= 0 { v << self.exponent as u32 } else { v >> self.exponent.unsigned_abs() }
    }

    #[inline(always)]
    pub fn to_f64(self) -> f64 {
        if self.mantissa == 0.0 {
            return 0.0;
        }
        if self.exponent > 1023 {
            return f64::INFINITY.copysign(self.mantissa);
        }
        if self.exponent < -1022 {
            return 0.0;
        }
        self.mantissa * pow2i(self.exponent)
    }

    /// Normalize the mantissa so that it lies in [0.5, 1.0) and adjust the exponent.
    /// Inspired by rust-fractal-core's `reduce()` method which periodically
    /// re-normalizes the mantissa to prevent gradual precision loss during
    /// long iteration sequences.
    #[inline(always)]
    pub fn reduce(&mut self) {
        if self.mantissa == 0.0 {
            self.exponent = 0;
            return;
        }
        let (m, e) = frexp(self.mantissa);
        self.mantissa = m;
        self.exponent += e;
    }

    /// Squared value: (mantissa^2, exponent*2)
    #[inline(always)]
    pub fn sqr(self) -> Self {
        Self::new(self.mantissa * self.mantissa, self.exponent * 2)
    }

    /// Division : mantissa/mantissa, exponent-exponent (via `Self::new`).
    /// Ne underflow/overflow pas (l'exposant est un i32 séparé). Renvoie zéro
    /// si le numérateur est nul ; division par zéro produit un mantissa non
    /// fini (comme f64) — les callers gardent contre `rhs == 0`.
    #[inline(always)]
    pub fn div(self, rhs: Self) -> Self {
        Self::new(self.mantissa / rhs.mantissa, self.exponent - rhs.exponent)
    }

    /// Racine carrée. Mantisse ∈ [0.5, 1) → on ajuste la parité de l'exposant :
    /// si l'exposant est impair, on multiplie la mantisse par 2 et on décrémente
    /// l'exposant (le rendant pair), puis on prend la racine de la mantisse et
    /// on divise l'exposant par 2. Garde : mantissa ≤ 0 → zéro.
    #[inline(always)]
    pub fn sqrt(self) -> Self {
        if self.mantissa <= 0.0 {
            return Self::zero();
        }
        let mut m = self.mantissa;
        let mut e = self.exponent;
        if e & 1 != 0 {
            m *= 2.0;
            e -= 1;
        }
        Self::new(m.sqrt(), e / 2)
    }

    /// Minimum de deux FloatExp (via `PartialOrd`).
    #[inline(always)]
    pub fn min(self, other: Self) -> Self {
        if self <= other {
            self
        } else {
            other
        }
    }

    /// Maximum de deux FloatExp (via `PartialOrd`).
    #[inline(always)]
    pub fn max(self, other: Self) -> Self {
        if self >= other {
            self
        } else {
            other
        }
    }
}

impl PartialOrd for FloatExp {
    /// Sign-aware ordering over normalized FloatExp values (mantissa ∈ [0.5, 1)
    /// for positives, (-1, -0.5] for negatives ; zero a un mantissa = 0). Évite
    /// `to_f64` qui sature dès que `|exponent| > 1023` et perd toute distinction
    /// entre valeurs très grandes (cf. bailout check pixel_loop_exp).
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering::*;
        let s = self.mantissa.signum();
        let o = other.mantissa.signum();
        if self.mantissa == 0.0 && other.mantissa == 0.0 {
            return Some(Equal);
        }
        if self.mantissa == 0.0 {
            return Some(if other.mantissa > 0.0 { Less } else { Greater });
        }
        if other.mantissa == 0.0 {
            return Some(if self.mantissa > 0.0 { Greater } else { Less });
        }
        if s != o {
            return self.mantissa.partial_cmp(&other.mantissa);
        }
        // Same sign, both non-zero. Compare magnitudes via exponent puis mantissa.
        let mag_cmp = match self.exponent.cmp(&other.exponent) {
            Less => Less,
            Greater => Greater,
            Equal => match self.mantissa.abs().partial_cmp(&other.mantissa.abs()) {
                Some(c) => c,
                None => return None,
            },
        };
        // Si négatifs, magnitude plus grande = valeur plus petite.
        Some(if s > 0.0 { mag_cmp } else { mag_cmp.reverse() })
    }
}

impl Add for FloatExp {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        if self.mantissa == 0.0 {
            return rhs;
        }
        if rhs.mantissa == 0.0 {
            return self;
        }
        let diff = self.exponent - rhs.exponent;
        if diff >= 54 {
            return self;
        }
        if diff <= -54 {
            return rhs;
        }
        if diff >= 0 {
            let scaled_rhs = rhs.mantissa * pow2i(-diff);
            Self::new(self.mantissa + scaled_rhs, self.exponent)
        } else {
            let scaled_self = self.mantissa * pow2i(diff);
            Self::new(scaled_self + rhs.mantissa, rhs.exponent)
        }
    }
}

impl Sub for FloatExp {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        self + Self::new(-rhs.mantissa, rhs.exponent)
    }
}

impl Mul for FloatExp {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(self.mantissa * rhs.mantissa, self.exponent + rhs.exponent)
    }
}

impl Mul<f64> for FloatExp {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: f64) -> Self::Output {
        Self::new(self.mantissa * rhs, self.exponent)
    }
}

impl Mul<FloatExp> for f64 {
    type Output = FloatExp;

    #[inline(always)]
    fn mul(self, rhs: FloatExp) -> Self::Output {
        rhs * self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexExp {
    pub re: FloatExp,
    pub im: FloatExp,
}

impl ComplexExp {
    #[inline(always)]
    pub fn zero() -> Self {
        Self {
            re: FloatExp::zero(),
            im: FloatExp::zero(),
        }
    }

    #[inline(always)]
    pub fn from_complex64(value: Complex64) -> Self {
        Self {
            re: FloatExp::from_f64(value.re),
            im: FloatExp::from_f64(value.im),
        }
    }

    /// Create a ComplexExp from a GMP Complex, preserving the extended exponent range.
    /// This allows storing values that would overflow or underflow f64.
    #[inline]
    pub fn from_gmp(value: &Complex) -> Self {
        Self {
            re: FloatExp::from_gmp(value.real()),
            im: FloatExp::from_gmp(value.imag()),
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline(always)]
    pub fn mul(self, rhs: Self) -> Self {
        let re = self.re * rhs.re - self.im * rhs.im;
        let im = self.re * rhs.im + self.im * rhs.re;
        Self { re, im }
    }

    #[inline(always)]
    pub fn mul_complex64(self, rhs: Complex64) -> Self {
        let re = self.re * rhs.re - self.im * rhs.im;
        let im = self.re * rhs.im + self.im * rhs.re;
        Self { re, im }
    }

    #[inline(always)]
    pub fn norm_sqr_approx(self) -> f64 {
        let re = self.re.to_f64();
        let im = self.im.to_f64();
        re * re + im * im
    }

    /// Norme² en FloatExp — ne underflow pas pour exp < -1022 (contrairement
    /// à `norm_sqr_approx` qui collapse à 0.0 pour les zooms > 1e308).
    ///
    /// Utilisé par les checks de validité BLA via `BlaTableUnified::lookup_fexp`
    /// pour éviter d'appliquer le skip max à tous les pixels en deep zoom.
    #[inline(always)]
    pub fn norm_sqr_fexp(self) -> FloatExp {
        self.re.sqr() + self.im.sqr()
    }

    #[inline(always)]
    pub fn to_complex64_approx(self) -> Complex64 {
        Complex64::new(self.re.to_f64(), self.im.to_f64())
    }

    /// Normalize both components. Inspired by rust-fractal-core's `reduce()` method
    /// which periodically re-normalizes mantissas to prevent gradual precision loss
    /// during long iteration sequences (called e.g. every 250 iterations).
    #[inline(always)]
    pub fn reduce(&mut self) {
        self.re.reduce();
        self.im.reduce();
    }
}

#[inline(always)]
pub(crate) fn frexp(value: f64) -> (f64, i32) {
    let bits = value.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0 {
        // Zéro ou subnormal : chemin lent (rare — les magnitudes de la boucle
        // perturbation sont normalisées, jamais subnormales).
        if value == 0.0 {
            return (0.0, 0);
        }
        let sign = if bits >> 63 == 0 { 1.0 } else { -1.0 };
        let mant = bits & 0x000f_ffff_ffff_ffff;
        let mut m = mant;
        let mut e = -1022;
        while (m & (1u64 << 52)) == 0 {
            m <<= 1;
            e -= 1;
        }
        let mantissa = sign * (m as f64) / (1u64 << 53) as f64;
        (mantissa, e + 1)
    } else {
        // Normal (cas dominant de la hot-loop) : la mantisse ∈ [0.5, 1) s'obtient
        // en forçant le champ exposant biaisé à 1022 (= 2⁻¹), sans conversion
        // int→f64 ni division. **Bit-identique** à `sign·(1<<52|mant)/2^53` :
        // même significande, exposant réduit de 1 → valeur × 2⁻¹ ∈ [0.5, 1).
        let mantissa = f64::from_bits((bits & 0x800f_ffff_ffff_ffff) | (1022u64 << 52));
        (mantissa, exp - 1022)
    }
}

#[inline(always)]
pub fn pow2i(exp: i32) -> f64 {
    if exp < -1022 {
        return 0.0;
    }
    if exp > 1023 {
        return f64::INFINITY;
    }
    f64::from_bits(((exp + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::{ComplexExp, DeltaResult, FloatExp};
    use num_complex::Complex64;

    #[test]
    fn delta_result_carries_pixel_channels() {
        let result = DeltaResult {
            iteration: 10,
            z_final: Complex64::new(1.0, 2.0),
            glitched: false,
            suspect: false,
            error_bound: 0.0,
            distance: f64::INFINITY,
            is_interior: false,
            phase_changed: false,
            smooth_iteration: 0.0,
        };
        assert_eq!(result.iteration, 10);
        assert_eq!(result.z_final, Complex64::new(1.0, 2.0));
        assert_eq!(result.distance, f64::INFINITY);
        assert!(!result.is_interior);
        assert!(!result.phase_changed);
    }

    #[test]
    fn floatexp_roundtrip() {
        let value = 1.5f64;
        let fx = FloatExp::from_f64(value);
        let back = fx.to_f64();
        let diff = (back - value).abs();
        assert!(diff < 1e-12);
    }

    #[test]
    fn floatexp_add_ignores_tiny() {
        let big = FloatExp::new(1.0, 40);
        let tiny = FloatExp::new(1.0, -80);
        let sum = big + tiny;
        let diff = (sum.to_f64() - big.to_f64()).abs();
        assert!(diff < 1e-9);
    }

    #[test]
    fn complexexp_mul_matches_f64() {
        let a = ComplexExp::from_complex64(Complex64::new(1.0, 2.0));
        let b = ComplexExp::from_complex64(Complex64::new(3.0, 4.0));
        let out = a.mul(b).to_complex64_approx();
        assert!((out.re + 5.0).abs() < 1e-9);
        assert!((out.im - 10.0).abs() < 1e-9);
    }

    #[test]
    fn floatexp_reduce_normalizes() {
        let mut fx = FloatExp {
            mantissa: 4.0,
            exponent: 5,
        };
        fx.reduce();
        // After reduce, mantissa should be in [0.5, 1.0)
        assert!(
            fx.mantissa.abs() >= 0.5 && fx.mantissa.abs() < 1.0,
            "mantissa should be normalized, got {}",
            fx.mantissa
        );
        // Value should be preserved
        let value = fx.to_f64();
        assert!(
            (value - 128.0).abs() < 1e-10,
            "value should be 4*2^5=128, got {}",
            value
        );
    }

    #[test]
    fn floatexp_reduce_zero() {
        let mut fx = FloatExp::zero();
        fx.reduce();
        assert_eq!(fx.mantissa, 0.0);
        assert_eq!(fx.exponent, 0);
    }

    #[test]
    fn complexexp_reduce_preserves_value() {
        let original = ComplexExp::from_complex64(Complex64::new(std::f64::consts::PI, -2.71));
        let mut reduced = original;
        reduced.reduce();
        let orig_f64 = original.to_complex64_approx();
        let reduced_f64 = reduced.to_complex64_approx();
        assert!((orig_f64.re - reduced_f64.re).abs() < 1e-12);
        assert!((orig_f64.im - reduced_f64.im).abs() < 1e-12);
    }

    #[test]
    fn floatexp_sqr() {
        let fx = FloatExp::from_f64(3.0);
        let sq = fx.sqr();
        assert!((sq.to_f64() - 9.0).abs() < 1e-10);
    }

    #[test]
    fn floatexp_div_matches_f64() {
        let a = FloatExp::from_f64(7.0);
        let b = FloatExp::from_f64(2.0);
        assert!((a.div(b).to_f64() - 3.5).abs() < 1e-12);
        // Division preserving exponents beyond f64 range. 2^2000 / 2^1000 = 2^1000
        // → normalized as 0.5·2^1001.
        let big = FloatExp {
            mantissa: 0.5,
            exponent: 2001,
        }; // 2^2000
        let small = FloatExp {
            mantissa: 0.5,
            exponent: 1001,
        }; // 2^1000
        let q = big.div(small);
        assert_eq!(q.exponent, 1001);
        assert!((q.mantissa - 0.5).abs() < 1e-12);
    }

    #[test]
    fn floatexp_sqrt_matches_f64() {
        for &v in &[9.0f64, 2.0, 0.25, 1e-40, 144.0, 0.5] {
            let fx = FloatExp::from_f64(v);
            let got = fx.sqrt().to_f64();
            assert!(
                (got - v.sqrt()).abs() < 1e-12 * v.sqrt().max(1.0),
                "sqrt({v}) got {got} expected {}",
                v.sqrt()
            );
        }
        // sqrt of a huge exp value: (0.5·2^2001) → sqrt = 0.7071·2^1000.
        let huge = FloatExp {
            mantissa: 0.5,
            exponent: 2001,
        }; // = 2^2000
        let sh = huge.sqrt();
        // 2^2000 → sqrt = 2^1000. Normalized: 0.5·2^1001.
        assert!((sh.mantissa - 0.5).abs() < 1e-12);
        assert_eq!(sh.exponent, 1001);
        // Odd stored exponent path: 0.5·2^2002 = 2^2001 → sqrt = 2^1000.5 = √2·2^1000.
        let odd = FloatExp {
            mantissa: 0.5,
            exponent: 2002,
        };
        let so = odd.sqrt();
        // Value should be √2 · 2^1000 → so.mantissa·2^so.exponent.
        // Check ratio so²/odd == 1 in exponent space: (so.exponent*2) == odd exponent region.
        let sq_back = so.sqr();
        assert_eq!(sq_back.exponent, 2002);
        assert!((sq_back.mantissa - 0.5).abs() < 1e-9);
        // Negative / zero mantissa → zero.
        assert_eq!(FloatExp::zero().sqrt().mantissa, 0.0);
        assert_eq!(FloatExp::from_f64(-4.0).sqrt().mantissa, 0.0);
    }

    #[test]
    fn floatexp_min_max() {
        let a = FloatExp::from_f64(3.0);
        let b = FloatExp::from_f64(-5.0);
        assert!((a.min(b).to_f64() + 5.0).abs() < 1e-12);
        assert!((a.max(b).to_f64() - 3.0).abs() < 1e-12);
        // Beyond f64 range: 2^2000 vs 2^3000 (normalized 0.5·2^{2001,3001}).
        let big = FloatExp {
            mantissa: 0.5,
            exponent: 2001,
        };
        let bigger = FloatExp {
            mantissa: 0.5,
            exponent: 3001,
        };
        assert_eq!(big.max(bigger).exponent, 3001);
        assert_eq!(big.min(bigger).exponent, 2001);
    }
}
