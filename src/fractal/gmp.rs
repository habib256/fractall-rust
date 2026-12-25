use num_complex::Complex64;
use rug::Complex;
use rug::Float;
use rug::ops::Pow;

use crate::fractal::{FractalParams, FractalType};

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct ComplexF {
    pub re: Float,
    pub im: Float,
}

#[allow(dead_code)]
impl ComplexF {
    pub fn with_val(prec: u32, re: f64, im: f64) -> Self {
        Self {
            re: Float::with_val(prec, re),
            im: Float::with_val(prec, im),
        }
    }

    pub fn new(re: Float, im: Float) -> Self {
        Self { re, im }
    }

    pub fn norm_sqr(&self) -> Float {
        let mut re2 = self.re.clone();
        re2 *= &self.re;
        let mut im2 = self.im.clone();
        im2 *= &self.im;
        re2 += im2;
        re2
    }

    pub fn add(&self, other: &Self) -> Self {
        let mut re = self.re.clone();
        re += &other.re;
        let mut im = self.im.clone();
        im += &other.im;
        Self { re, im }
    }

    pub fn sub(&self, other: &Self) -> Self {
        let mut re = self.re.clone();
        re -= &other.re;
        let mut im = self.im.clone();
        im -= &other.im;
        Self { re, im }
    }

    pub fn mul(&self, other: &Self) -> Self {
        let mut re = self.re.clone();
        re *= &other.re;
        let mut re_sub = self.im.clone();
        re_sub *= &other.im;
        re -= re_sub;

        let mut im = self.re.clone();
        im *= &other.im;
        let mut im_add = self.im.clone();
        im_add *= &other.re;
        im += im_add;

        Self { re, im }
    }

    pub fn div(&self, other: &Self) -> Self {
        let mut denom = other.re.clone();
        denom *= &other.re;
        let mut denom_add = other.im.clone();
        denom_add *= &other.im;
        denom += denom_add;

        let mut re = self.re.clone();
        re *= &other.re;
        let mut re_add = self.im.clone();
        re_add *= &other.im;
        re += re_add;
        re /= &denom;

        let mut im = self.im.clone();
        im *= &other.re;
        let mut im_sub = self.re.clone();
        im_sub *= &other.im;
        im -= im_sub;
        im /= &denom;

        Self { re, im }
    }

    pub fn conj(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: -self.im.clone(),
        }
    }

    pub fn sin(&self, prec: u32) -> Self {
        let sin_re = self.re.clone().sin();
        let cos_re = self.re.clone().cos();
        let sinh_im = self.im.clone().sinh();
        let cosh_im = self.im.clone().cosh();
        Self {
            re: sin_re * cosh_im,
            im: cos_re * sinh_im,
        }
        .with_prec(prec)
    }

    pub fn pow_u32(&self, mut exp: u32, prec: u32) -> Self {
        let mut base = self.clone();
        let mut result = ComplexF::with_val(prec, 1.0, 0.0);
        while exp > 0 {
            if exp & 1 == 1 {
                result = result.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        result
    }

    pub fn pow_f64(&self, exp: f64, prec: u32) -> Self {
        let r = self.norm_sqr().sqrt();
        if r == 0 {
            return ComplexF::with_val(prec, 0.0, 0.0);
        }
        let theta = self.im.clone().atan2(&self.re);
        let exp_f = Float::with_val(prec, exp);
        let r_pow = r.pow(&exp_f);
        let angle = theta * exp_f;
        let cos_a = angle.clone().cos();
        let sin_a = angle.sin();
        Self {
            re: &r_pow * cos_a,
            im: r_pow * sin_a,
        }
    }

    pub fn to_complex64(&self) -> Complex64 {
        Complex64::new(self.re.to_f64(), self.im.to_f64())
    }

    fn with_prec(self, prec: u32) -> Self {
        Self {
            re: Float::with_val(prec, self.re),
            im: Float::with_val(prec, self.im),
        }
    }
}

#[allow(dead_code)]
pub struct GmpParams {
    pub prec: u32,
    pub iteration_max: u32,
    pub bailout_sqr: Float,
    pub seed: ComplexF,
    pub fractal_type: FractalType,
    pub multibrot_power: f64,
}

#[allow(dead_code)]
impl GmpParams {
    pub fn from_params(params: &FractalParams) -> Self {
        let prec = params.engine.precision_bits.max(64);
        let bailout = Float::with_val(prec, params.bailout);
        let mut bailout_sqr = bailout.clone();
        bailout_sqr *= &bailout;
        Self {
            prec,
            iteration_max: params.iteration_max,
            bailout_sqr,
            seed: ComplexF::with_val(prec, params.seed.re, params.seed.im),
            fractal_type: params.fractal_type,
            multibrot_power: params.formula.multibrot_power,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MpcParams {
    pub prec: u32,
    pub iteration_max: u32,
    pub bailout_sqr: Float,
    pub seed: Complex,
    pub fractal_type: FractalType,
    pub multibrot_power: f64,
}

impl MpcParams {
    pub fn from_params(params: &FractalParams) -> Self {
        // Pour perturbation, utiliser la précision calculée si disponible
        // Sinon utiliser params.precision_bits
        use crate::fractal::perturbation::compute_perturbation_precision_bits;
        let deep_newton = params.fractal_type == FractalType::Newton
            && crate::fractal::view::f64_pixel_grid_collapses(params);
        let prec = if deep_newton
            || matches!(
                params.engine.algorithm_mode,
                crate::fractal::AlgorithmMode::Perturbation | crate::fractal::AlgorithmMode::ReferenceGmp
            )
        {
            compute_perturbation_precision_bits(params)
        } else {
            params.engine.precision_bits.max(64)
        };
        let bailout = Float::with_val(prec, params.bailout);
        let mut bailout_sqr = bailout.clone();
        bailout_sqr *= &bailout;
        Self {
            prec,
            iteration_max: params.iteration_max,
            bailout_sqr,
            seed: Complex::with_val(prec, (params.seed.re, params.seed.im)),
            fractal_type: params.fractal_type,
            multibrot_power: params.formula.multibrot_power,
        }
    }
}

pub fn complex_from_xy(prec: u32, re: Float, im: Float) -> Complex {
    Complex::with_val(prec, (re, im))
}

#[allow(dead_code)]
pub fn complex_from_f64(prec: u32, re: f64, im: f64) -> Complex {
    Complex::with_val(prec, (re, im))
}

pub fn complex_to_complex64(value: &Complex) -> Complex64 {
    let re = value.real().to_f64();
    let im = value.imag().to_f64();
    // S'assurer que les valeurs sont finies, sinon utiliser 0.0
    let re_finite = if re.is_finite() { re } else { 0.0 };
    let im_finite = if im.is_finite() { im } else { 0.0 };
    Complex64::new(re_finite, im_finite)
}

pub fn complex_norm_sqr(value: &Complex, _prec: u32) -> Float {
    let mut re2 = value.real().clone();
    re2 *= value.real();
    let mut im2 = value.imag().clone();
    im2 *= value.imag();
    re2 += im2;
    re2
}

#[cfg(test)]
fn pow_u32_mpc(value: &Complex, mut exp: u32, prec: u32) -> Complex {
    let mut result = Complex::with_val(prec, (1, 0));
    let mut base = value.clone();
    while exp > 0 {
        if exp & 1 == 1 {
            result *= &base;
        }
        exp >>= 1;
        if exp > 0 {
            base *= base.clone();
        }
    }
    result
}

pub fn pow_f64_mpc(value: &Complex, exp: f64, prec: u32) -> Complex {
    let r = complex_norm_sqr(value, prec).sqrt();
    if r == 0 {
        return Complex::with_val(prec, (0, 0));
    }
    // IMPORTANT: Créer des copies avec la précision explicite pour éviter la perte de précision
    let im_prec = Float::with_val(prec, value.imag());
    let re_prec = Float::with_val(prec, value.real());
    let theta = im_prec.atan2(&re_prec);
    let exp_f = Float::with_val(prec, exp);
    let r_pow = r.pow(&exp_f);
    let angle = theta * &exp_f;
    let cos_a = angle.clone().cos();
    let sin_a = angle.sin();
    Complex::with_val(prec, (r_pow.clone() * cos_a, r_pow * sin_a))
}

/// `z ← z^d` des boucles Multibrot GMP, sans allocation par itération :
/// puissance entière par multiplications, demi-entière `k + ½` par
/// `z^k · √z` (branche principale, comme `atan2` : égal à `exp(d·Log z)`),
/// sinon forme polaire générique (`pow_f64_mpc`, qui alloue). Les deux
/// premières n'appellent ni `atan2` ni `pow` ni `sin`/`cos` MPFR.
struct MultibrotPow {
    /// `Some(n)` : `z^n` entier ; `None` + `half` : demi-entier.
    int_power: Option<u32>,
    half: Option<u32>,
    d: f64,
    ops: MpfrOps,
    sq: (Float, Float),
    s: Complex,
    zk: Complex,
}

impl MultibrotPow {
    fn new(d: f64, z: &Complex) -> Self {
        let prec = z.prec().0.max(z.prec().1);
        let int_power = (d >= 1.0 && d <= 64.0 && d == d.floor()).then_some(d as u32);
        let half = if int_power.is_some() {
            None
        } else {
            crate::fractal::iterations::half_integer_power(d)
        };
        Self { int_power, half, d, ops: MpfrOps::new(prec), sq: sqr_scratch(z), s: z.clone(), zk: z.clone() }
    }

    #[inline]
    fn apply(&mut self, z: &mut Complex) {
        use rug::Assign;
        let k = match (self.int_power, self.half) {
            (Some(n), _) => n,
            (None, Some(k)) => k,
            (None, None) => {
                *z = pow_f64_mpc(z, self.d, z.prec().0);
                return;
            }
        };
        // zk = z^k (k ≥ 1) : carré en place puis multiplications.
        if k >= 1 {
            self.zk.assign(&*z);
            if k >= 2 {
                sqr_in_place(&mut self.zk, &mut self.sq);
            }
            for _ in 2..k {
                self.ops.mul_assign(&mut self.zk, z);
            }
        }
        if self.half.is_some() {
            self.s.assign(&*z);
            self.ops.sqrt_assign(&mut self.s);
            if k >= 1 {
                self.ops.mul_assign(&mut self.s, &self.zk);
            }
            std::mem::swap(z, &mut self.s);
        } else {
            std::mem::swap(z, &mut self.zk);
        }
    }
}

pub fn iterate_point_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    match g.fractal_type {
        FractalType::VonKoch | FractalType::Dragon => {
            panic!("vector fractals must be rendered via render_von_koch/render_dragon")
        }
        FractalType::Mandelbrot => mandelbrot_mpc(g, z_pixel),
        FractalType::Julia => julia_mpc(g, z_pixel),
        FractalType::JuliaSin => julia_sin_mpc(g, z_pixel),
        FractalType::Newton => newton_mpc(g, z_pixel),
        FractalType::Phoenix => phoenix_mpc(g, z_pixel),
        FractalType::Buffalo => buffalo_mpc(g, z_pixel),
        FractalType::BarnsleyJulia => barnsley_julia_mpc(g, z_pixel),
        FractalType::BarnsleyMandelbrot => barnsley_mandelbrot_mpc(g, z_pixel),
        FractalType::MagnetJulia => magnet_julia_mpc(g, z_pixel),
        FractalType::MagnetMandelbrot => magnet_mandelbrot_mpc(g, z_pixel),
        FractalType::BurningShip => burning_ship_mpc(g, z_pixel),
        FractalType::Tricorn => tricorn_mpc(g, z_pixel),
        FractalType::Mandelbulb => mandelbulb_mpc(g, z_pixel),
        FractalType::PerpendicularBurningShip => perpendicular_burning_ship_mpc(g, z_pixel),
        FractalType::Celtic => celtic_mpc(g, z_pixel),
        FractalType::AlphaMandelbrot => alpha_mandelbrot_mpc(g, z_pixel),
        FractalType::PickoverStalks => pickover_stalks_mpc(g, z_pixel),
        FractalType::Nova => nova_mpc(g, z_pixel),
        FractalType::Multibrot => multibrot_mpc(g, z_pixel),
        FractalType::BurningShipJulia => burning_ship_julia_mpc(g, z_pixel),
        FractalType::TricornJulia => tricorn_julia_mpc(g, z_pixel),
        FractalType::CelticJulia => celtic_julia_mpc(g, z_pixel),
        FractalType::BuffaloJulia => buffalo_julia_mpc(g, z_pixel),
        FractalType::MultibrotJulia => multibrot_julia_mpc(g, z_pixel),
        FractalType::PerpendicularBurningShipJulia => perpendicular_burning_ship_julia_mpc(g, z_pixel),
        FractalType::AlphaMandelbrotJulia => alpha_mandelbrot_julia_mpc(g, z_pixel),
        FractalType::MandelbrotSin => mandelbrot_sin_mpc(g, z_pixel),
        special @ (FractalType::Buddhabrot
        | FractalType::Lyapunov
        | FractalType::Nebulabrot
        | FractalType::AntiBuddhabrot) => panic!(
            "{special:?} must be rendered via the cancellable dispatcher, not iterate_point_mpc()"
        ),
    }
}

#[allow(dead_code)]
pub fn iterate_point_gmp(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    match g.fractal_type {
        FractalType::VonKoch | FractalType::Dragon => {
            panic!("vector fractals must be rendered via render_von_koch/render_dragon")
        }
        FractalType::Mandelbrot => mandelbrot(g, z_pixel),
        FractalType::Julia => julia(g, z_pixel),
        FractalType::JuliaSin => julia_sin(g, z_pixel),
        FractalType::Newton => newton(g, z_pixel),
        FractalType::Phoenix => phoenix(g, z_pixel),
        FractalType::Buffalo => buffalo(g, z_pixel),
        FractalType::BarnsleyJulia => barnsley_julia(g, z_pixel),
        FractalType::BarnsleyMandelbrot => barnsley_mandelbrot(g, z_pixel),
        FractalType::MagnetJulia => magnet_julia(g, z_pixel),
        FractalType::MagnetMandelbrot => magnet_mandelbrot(g, z_pixel),
        FractalType::BurningShip => burning_ship(g, z_pixel),
        FractalType::Tricorn => tricorn(g, z_pixel),
        FractalType::Mandelbulb => mandelbulb(g, z_pixel),
        FractalType::PerpendicularBurningShip => perpendicular_burning_ship(g, z_pixel),
        FractalType::Celtic => celtic(g, z_pixel),
        FractalType::AlphaMandelbrot => alpha_mandelbrot(g, z_pixel),
        FractalType::PickoverStalks => pickover_stalks(g, z_pixel),
        FractalType::Nova => nova(g, z_pixel),
        FractalType::Multibrot => multibrot(g, z_pixel),
        FractalType::BurningShipJulia => burning_ship_julia(g, z_pixel),
        FractalType::TricornJulia => tricorn_julia(g, z_pixel),
        FractalType::CelticJulia => celtic_julia(g, z_pixel),
        FractalType::BuffaloJulia => buffalo_julia(g, z_pixel),
        FractalType::MultibrotJulia => multibrot_julia(g, z_pixel),
        FractalType::PerpendicularBurningShipJulia => perpendicular_burning_ship_julia(g, z_pixel),
        FractalType::AlphaMandelbrotJulia => alpha_mandelbrot_julia(g, z_pixel),
        FractalType::MandelbrotSin => mandelbrot_sin(g, z_pixel),
        special @ (FractalType::Buddhabrot
        | FractalType::Lyapunov
        | FractalType::Nebulabrot
        | FractalType::AntiBuddhabrot) => panic!(
            "{special:?} must be rendered via the cancellable dispatcher, not iterate_point_gmp()"
        ),
    }
}

#[allow(dead_code)]
fn mandelbrot(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        z = z.mul(&z).add(z_pixel);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        z = z.mul(&z).add(&g.seed);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn julia_sin(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let sin_z = z.sin(g.prec);
        z = g.seed.mul(&sin_z);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn mandelbrot_sin(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let sin_z = z.sin(g.prec);
        z = z_pixel.mul(&sin_z);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn newton(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    let degree = g.seed.re.to_f64().round() as i32;
    let degree = if degree <= 0 { 3 } else { degree } as u32;
    let degree_f = Float::with_val(g.prec, degree);
    let epsilon = Float::with_val(g.prec, 1e-12f64);
    let mut epsilon_sqr = epsilon.clone();
    epsilon_sqr *= &epsilon;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_pow = z.pow_u32(degree, g.prec);
        let z_pow_deriv = z.pow_u32(degree - 1, g.prec);
        let numerator = z_pow.sub(&ComplexF::with_val(g.prec, 1.0, 0.0));
        let mut denom_re = z_pow_deriv.re.clone();
        denom_re *= &degree_f;
        let mut denom_im = z_pow_deriv.im.clone();
        denom_im *= &degree_f;
        let denominator = ComplexF::new(denom_re, denom_im);
        if denominator.norm_sqr() < epsilon_sqr {
            break;
        }
        let z_quot = numerator.div(&denominator);
        z = z.sub(&z_quot);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn phoenix(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut y = ComplexF::with_val(g.prec, 0.0, 0.0);
    let mut i = 0u32;
    let p1 = Float::with_val(g.prec, 0.56667);
    let p2 = Float::with_val(g.prec, -0.5);
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_sq = z.mul(&z);
        let mut z_temp = ComplexF::new({
            let mut re = z_sq.re.clone();
            re += &p1;
            re
        }, z_sq.im);
        let mut zp_re = y.re.clone();
        zp_re *= &p2;
        let mut zp_im = y.im.clone();
        zp_im *= &p2;
        let zp_temp = ComplexF::new(zp_re, zp_im);
        z_temp = z_temp.add(&zp_temp);
        y = z.clone();
        z = z_temp;
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn barnsley_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    let one = ComplexF::with_val(g.prec, 1.0, 0.0);
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        if z.re >= 0 {
            z = z.sub(&one).mul(&g.seed);
        } else {
            z = z.add(&one).mul(&g.seed);
        }
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn barnsley_mandelbrot(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let c = z_pixel;
    let mut i = 0u32;
    let one = ComplexF::with_val(g.prec, 1.0, 0.0);
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        if z.re >= 0 {
            z = z.sub(&one).mul(c);
        } else {
            z = z.add(&one).mul(c);
        }
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn magnet_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    // Magnet1j: z_{n+1} = ((z_n² + c - 1) / (2*z_n + c - 2))²
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    let mut seed_minus_one_re = g.seed.re.clone();
    seed_minus_one_re -= Float::with_val(g.prec, 1.0);
    let seed_minus_one = ComplexF::new(seed_minus_one_re, g.seed.im.clone());
    let mut seed_minus_two_re = g.seed.re.clone();
    seed_minus_two_re -= Float::with_val(g.prec, 2.0);
    let seed_minus_two = ComplexF::new(seed_minus_two_re, g.seed.im.clone());
    let threshold = Float::with_val(g.prec, 1e-24);
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let n = z.mul(&z).add(&seed_minus_one);
        let q = z.mul(&ComplexF::with_val(g.prec, 2.0, 0.0)).add(&seed_minus_two);
        if q.norm_sqr() < threshold {
            break;
        }
        let ratio = n.div(&q);
        z = ratio.mul(&ratio);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn magnet_mandelbrot(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    // Magnet1m: z_{n+1} = ((z_n² + c - 1) / (2*z_n + c - 2))²
    let c = z_pixel;
    let mut z = ComplexF::with_val(g.prec, 0.0, 0.0);
    let mut i = 0u32;
    let mut c_minus_one_re = c.re.clone();
    c_minus_one_re -= Float::with_val(g.prec, 1.0);
    let c_minus_one = ComplexF::new(c_minus_one_re, c.im.clone());
    let mut c_minus_two_re = c.re.clone();
    c_minus_two_re -= Float::with_val(g.prec, 2.0);
    let c_minus_two = ComplexF::new(c_minus_two_re, c.im.clone());
    let threshold = Float::with_val(g.prec, 1e-24);
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let n = z.mul(&z).add(&c_minus_one);
        let q = z.mul(&ComplexF::with_val(g.prec, 2.0, 0.0)).add(&c_minus_two);
        if q.norm_sqr() < threshold {
            break;
        }
        let ratio = n.div(&q);
        z = ratio.mul(&ratio);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn burning_ship(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let re = z.re.clone().abs();
        let im = z.im.clone().abs();
        let mut z_temp = ComplexF::new(re, im);
        z_temp = z_temp.mul(&z_temp);
        z = z_temp.add(z_pixel);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn buffalo(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_sq = z.mul(&z);
        let re_sq = z_sq.re.clone().abs();
        let im_sq = z_sq.im.clone().abs();
        z = ComplexF::new(re_sq + &z_pixel.re, im_sq + &z_pixel.im);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn tricorn(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_conj = z.conj();
        let z_temp = z_conj.mul(&z_conj);
        z = z_temp.add(z_pixel);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn mandelbulb(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_pow = z.pow_u32(8, g.prec);
        z = z_pow.add(z_pixel);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn perpendicular_burning_ship(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let x = z.re.clone();
        let y = z.im.clone();
        let y_abs = y.clone().abs();
        let mut x2 = x.clone();
        x2 *= &x;
        let mut y2 = y_abs.clone();
        y2 *= &y_abs;
        let mut re = x2;
        re -= y2;
        re += &z_pixel.re;

        let mut im = x;
        im *= y_abs;
        im *= Float::with_val(g.prec, -2.0);
        im += &z_pixel.im;

        z = ComplexF::new(re, im);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn celtic(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let x = z.re.clone();
        let y = z.im.clone();
        let mut u = x.clone();
        u *= &x;
        let mut y2 = y.clone();
        y2 *= &y;
        u -= y2;
        let mut v = x;
        v *= y;
        v *= Float::with_val(g.prec, 2.0);
        let mut re = u.abs();
        re += &z_pixel.re;
        let mut im = v;
        im += &z_pixel.im;
        z = ComplexF::new(re, im);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn alpha_mandelbrot(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_sq = z.mul(&z);
        let m = z_sq.add(z_pixel);
        let m_sq = m.mul(&m);
        z = z_sq.add(&m_sq).add(z_pixel);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn pickover_stalks(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    let mut trap_min = Float::with_val(g.prec, 1e10f64);
    let trap_divisor = Float::with_val(g.prec, 0.03f64);
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        z = z.mul(&z).add(z_pixel);
        let re_abs = z.re.clone().abs();
        let im_abs = z.im.clone().abs();
        let trap_distance = if re_abs < im_abs { re_abs } else { im_abs };
        if trap_distance < trap_min {
            trap_min = trap_distance;
        }
        i += 1;
    }
    let mut iter_value: u32;
    if trap_min > Float::with_val(g.prec, 1e-10f64) {
        let log_trap = -(&trap_min / trap_divisor).ln();
        iter_value = (log_trap.to_f64() * 100.0) as u32;
        if iter_value >= g.iteration_max {
            iter_value = g.iteration_max.saturating_sub(1);
        }
    } else {
        iter_value = g.iteration_max.saturating_sub(1);
    }
    (iter_value, z)
}

#[allow(dead_code)]
fn nova(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = ComplexF::with_val(g.prec, 1.0, 0.0);
    let mut i = 0u32;
    let a_relax = ComplexF::with_val(g.prec, 1.0, 0.0);
    let p_poly = 3u32;
    let conv_epsilon = Float::with_val(g.prec, 1e-7f64);
    let mut conv_epsilon_sq = conv_epsilon.clone();
    conv_epsilon_sq *= &conv_epsilon;
    while i < g.iteration_max {
        let z_pow = z.pow_u32(p_poly, g.prec);
        let z_pow_deriv = z.pow_u32(p_poly - 1, g.prec);
        let numerator = z_pow.sub(&ComplexF::with_val(g.prec, 1.0, 0.0));
        let p_poly_f = Float::with_val(g.prec, p_poly);
        let mut denom_re = z_pow_deriv.re.clone();
        denom_re *= &p_poly_f;
        let mut denom_im = z_pow_deriv.im.clone();
        denom_im *= &p_poly_f;
        let denominator = ComplexF::new(denom_re, denom_im);
        let denom_epsilon = Float::with_val(g.prec, 1e-10f64);
        let mut denom_epsilon_sqr = denom_epsilon.clone();
        denom_epsilon_sqr *= &denom_epsilon;
        if denominator.norm_sqr() < denom_epsilon_sqr {
            break;
        }
        let mut newton_step = numerator.div(&denominator);
        newton_step = newton_step.mul(&a_relax);
        let z_prev = z.clone();
        z = z.sub(&newton_step).add(z_pixel);
        let diff = z.sub(&z_prev);
        let diff_sq = diff.norm_sqr();
        let z_sq = z.norm_sqr();
        let one = Float::with_val(g.prec, 1.0);
        let denom = if z_sq < one { one } else { z_sq };
        let mut ratio = diff_sq;
        ratio /= &denom;
        if ratio < conv_epsilon_sq {
            break;
        }
        if z.norm_sqr() > g.bailout_sqr {
            break;
        }
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn multibrot(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    let d = g.multibrot_power;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_pow = z.pow_f64(d, g.prec);
        z = z_pow.add(z_pixel);
        i += 1;
    }
    (i, z)
}

// Julia variants (z_0 = z_pixel, c = g.seed)

#[allow(dead_code)]
fn burning_ship_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let re = z.re.clone().abs();
        let im = z.im.clone().abs();
        let mut z_temp = ComplexF::new(re, im);
        z_temp = z_temp.mul(&z_temp);
        z = z_temp.add(&g.seed);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn tricorn_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_conj = z.conj();
        let z_temp = z_conj.mul(&z_conj);
        z = z_temp.add(&g.seed);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn celtic_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let x = z.re.clone();
        let y = z.im.clone();
        let mut u = x.clone();
        u *= &x;
        let mut y2 = y.clone();
        y2 *= &y;
        u -= y2;
        let mut v = x;
        v *= y;
        v *= Float::with_val(g.prec, 2.0);
        let mut re = u.abs();
        re += &g.seed.re;
        let mut im = v;
        im += &g.seed.im;
        z = ComplexF::new(re, im);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn buffalo_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_sq = z.mul(&z);
        let re_sq = z_sq.re.clone().abs();
        let im_sq = z_sq.im.clone().abs();
        z = ComplexF::new(re_sq + &g.seed.re, im_sq + &g.seed.im);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn multibrot_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    let d = g.multibrot_power;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_pow = z.pow_f64(d, g.prec);
        z = z_pow.add(&g.seed);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn perpendicular_burning_ship_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let x = z.re.clone();
        let y = z.im.clone();
        let y_abs = y.clone().abs();
        let mut x2 = x.clone();
        x2 *= &x;
        let mut y2 = y_abs.clone();
        y2 *= &y_abs;
        let mut re = x2;
        re -= y2;
        re += &g.seed.re;

        let mut im = x;
        im *= y_abs;
        im *= Float::with_val(g.prec, -2.0);
        im += &g.seed.im;

        z = ComplexF::new(re, im);
        i += 1;
    }
    (i, z)
}

#[allow(dead_code)]
fn alpha_mandelbrot_julia(g: &GmpParams, z_pixel: &ComplexF) -> (u32, ComplexF) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && z.norm_sqr() < g.bailout_sqr {
        let z_sq = z.mul(&z);
        let m = z_sq.add(&g.seed);
        let m_sq = m.mul(&m);
        z = z_sq.add(&m_sq).add(&g.seed);
        i += 1;
    }
    (i, z)
}

/// Itère un point avec une formule bytecode quelconque (hybride, opcodes) en
/// GMP pur, phases cyclées : même sémantique de compte que
/// `interp::iterate_bytecode_f64`. [`iterate_point_mpc`] ne connaît que les
/// formules des types.
pub fn iterate_formula_mpc(
    g: &MpcParams,
    formula: &crate::fractal::bytecode::Formula,
    point: &Complex,
) -> (u32, Complex) {
    let seed = Complex::with_val(g.prec, &g.seed);
    let (z0, c) = if crate::fractal::bytecode::Formula::is_julia_for(g.fractal_type) { (point.clone(), seed) } else { (seed, point.clone()) };
    let mut state = crate::fractal::bytecode::interp_gmp::GmpInterpState::new(g.prec, z0);
    let mut it = 0;
    while it < g.iteration_max && mpc_below_bailout(&state.z, g) {
        state.step(formula, &c);
        it += 1;
    }
    (it, state.z)
}

/// Test de boucle `|z|² < bailout²`, décision IDENTIQUE à
/// `complex_norm_sqr(z) < g.bailout_sqr` mais sans payer, à chaque
/// itération, deux multiplications pleine précision et deux allocations :
/// la norme est d'abord estimée en f64 (erreur relative ~2⁻⁵¹), et tant
/// qu'elle reste à plus de 1 % sous le rayon la norme exacte l'est aussi.
/// Près du rayon, au-delà, ou hors de la plage f64 (NaN, infini, dépassement
/// du carré), on retombe sur la comparaison exacte. Même procédé que le test
/// d'évasion de l'orbite de référence (`orbit.rs`).
#[inline]
fn mpc_below_bailout(z: &Complex, g: &MpcParams) -> bool {
    let (re, im) = (z.real().to_f64(), z.imag().to_f64());
    if re * re + im * im < g.bailout_sqr.to_f64() * 0.99 {
        return true;
    }
    complex_norm_sqr(z, g.prec) < g.bailout_sqr
}

/// Carré complexe EN PLACE, arrondi EXACTEMENT comme `mpc_sqr` / `mpc_mul`
/// (chaque composante est l'arrondi au plus près du résultat exact), sans
/// aucune allocation : le profil d'un rendu GMP pur montrait 60 % du temps
/// dans `malloc`/`free` — MPC alloue ses temporaires à CHAQUE appel.
///
/// - `im' = 2·x·y` : un produit MPFR arrondi une fois, doublement exact ;
/// - `re' = x² − y²` : les deux carrés sont calculés EXACTS dans des tampons
///   à précision double (le carré d'un nombre de p bits tient en 2p bits),
///   puis UNE soustraction arrondie à la précision de `z`. Jamais
///   `fl(x²) − fl(y²)` (double arrondi, faux dès que x ≈ y).
///
/// `sq` : deux tampons créés par [`sqr_scratch`] pour la précision de `z`.
/// Valeurs finies seulement (c'est le cas dans les boucles : `z` est sous le
/// rayon d'évasion à l'entrée). Verrou `in_place_square_matches_mpc_sqr`.
#[inline]
pub(crate) fn sqr_in_place(z: &mut Complex, sq: &mut (Float, Float)) {
    use rug::Assign;
    let (re, im) = z.as_mut_real_imag();
    sq.0.assign(re.square_ref());
    sq.1.assign(im.square_ref());
    *im *= &*re;
    *im <<= 1;
    re.assign(&sq.0 - &sq.1);
}

/// Tampons de [`sqr_in_place`] pour un `z` donné (précision double de la
/// plus grande de ses deux composantes).
#[inline]
pub(crate) fn sqr_scratch(z: &Complex) -> (Float, Float) {
    let (pr, pi) = z.prec();
    let p = pr.max(pi).saturating_mul(2);
    (Float::new(p), Float::new(p))
}

/// Opérations complexes sur MPFR à tampons RÉUTILISÉS, pour les juges GMP des
/// types à sinus / division / racine (Julia Sin, Mandelbrot Sin, Magnet
/// Mandelbrot, Nova, Multibrot). MPC alloue ses temporaires à chaque appel
/// (cf. [`sqr_in_place`]) et `mpc_div` / `mpc_sin` paient en plus l'arrondi
/// CORRECT (boucle de Ziv) : ces juges dépassaient le budget de l'axe `types`
/// (40-55 s pour 64×40 pixels, verdicts « n/a »).
///
/// - [`Self::mul_assign`] : produits EXACTS dans des tampons à précision
///   double, puis UN arrondi par composante — même valeur au bit près que
///   `mpc_mul` (verrou `mpfr_mul_matches_mpc_mul`) ;
/// - division, racine, sinus : quelques ulp à la précision de travail, sans
///   garantie d'arrondi correct. Sans conséquence pour un juge à ≥ 256 b dont
///   l'axe vérifie la convergence contre le même juge à 512 b.
pub(crate) struct MpfrOps {
    /// Produits exacts (précision double).
    a: Float,
    b: Float,
    c: Float,
    d: Float,
    /// |q|² de la dernière [`Self::norm_q`] (précision double).
    n: Float,
    /// Temporaires à la précision de travail.
    u: Float,
    v: Float,
    w: Float,
    x: Float,
}

impl MpfrOps {
    pub(crate) fn new(prec: u32) -> Self {
        let p2 = prec.saturating_mul(2);
        Self {
            a: Float::new(p2),
            b: Float::new(p2),
            c: Float::new(p2),
            d: Float::new(p2),
            n: Float::new(p2),
            u: Float::new(prec),
            v: Float::new(prec),
            w: Float::new(prec),
            x: Float::new(prec),
        }
    }

    /// `z ← z·y`, arrondi correct par composante (= `mpc_mul`). Précisions de
    /// `z` et `y` ≤ celle de [`Self::new`].
    #[inline]
    pub(crate) fn mul_assign(&mut self, z: &mut Complex, y: &Complex) {
        use rug::Assign;
        let (zr, zi) = z.as_mut_real_imag();
        let (yr, yi) = (y.real(), y.imag());
        self.a.assign(&*zr * yr);
        self.b.assign(&*zi * yi);
        self.c.assign(&*zr * yi);
        self.d.assign(&*zi * yr);
        zr.assign(&self.a - &self.b);
        zi.assign(&self.c + &self.d);
    }

    /// `|q|²` (exact aux arrondis de la somme près), gardé pour
    /// [`Self::div_assign_by_normed`].
    #[inline]
    pub(crate) fn norm_q(&mut self, q: &Complex) -> &Float {
        use rug::Assign;
        self.a.assign(q.real().square_ref());
        self.b.assign(q.imag().square_ref());
        self.n.assign(&self.a + &self.b);
        &self.n
    }

    /// `z ← z / q` par `z·q̄ / |q|²`, `|q|²` venant de [`Self::norm_q`] sur
    /// ce même `q`.
    #[inline]
    pub(crate) fn div_assign_by_normed(&mut self, z: &mut Complex, q: &Complex) {
        use rug::Assign;
        let (zr, zi) = z.as_mut_real_imag();
        let (qr, qi) = (q.real(), q.imag());
        self.a.assign(&*zr * qr);
        self.b.assign(&*zi * qi);
        self.c.assign(&*zi * qr);
        self.d.assign(&*zr * qi);
        self.a += &self.b;
        self.c -= &self.d;
        zr.assign(&self.a / &self.n);
        zi.assign(&self.c / &self.n);
    }

    /// `z ← sin z = sin x·cosh y + i·cos x·sinh y` (un `sin_cos` et un
    /// `sinh_cosh` MPFR).
    #[inline]
    pub(crate) fn sin_assign(&mut self, z: &mut Complex) {
        use rug::Assign;
        let (zr, zi) = z.as_mut_real_imag();
        // Argument minuscule (|t| < 2^-(p/2+2), zéro compris) : sin t = t,
        // sinh t = t, cos t = cosh t = 1 à moins d'un ulp. Indispensable, pas
        // un confort : l'intérieur de Mandelbrot Sin (|c| < 1) tend vers 0
        // sans jamais l'atteindre en MPFR (exposant illimité), et
        // `mpfr_sinh_cosh` travaille alors à p + log2(1/|t|) bits pour
        // calculer e^t − e^-t — 600 µs par itération au bout de quelques
        // milliers de pas (vue d'accueil 16×10 : 129 s).
        let tiny = |t: &Float| t.get_exp().map_or(true, |e| e < -((t.prec() / 2) as i32) - 2);
        self.u.assign(&*zr);
        if tiny(zr) {
            self.v.assign(1u32);
        } else {
            self.u.sin_cos_mut(&mut self.v);
        }
        self.w.assign(&*zi);
        if tiny(zi) {
            self.x.assign(1u32);
        } else {
            self.w.sinh_cosh_mut(&mut self.x);
        }
        zr.assign(&self.u * &self.x);
        zi.assign(&self.v * &self.w);
    }

    /// `z ← √z`, branche PRINCIPALE (comme `mpc_sqrt` et `atan2` : argument
    /// dans (−π, π], `Im z = −0` du côté −π), forme algébrique.
    #[inline]
    pub(crate) fn sqrt_assign(&mut self, z: &mut Complex) {
        use rug::Assign;
        let (zr, zi) = z.as_mut_real_imag();
        if zr.is_zero() && zi.is_zero() {
            zr.assign(0u32);
            return;
        }
        self.a.assign(zr.square_ref());
        self.b.assign(zi.square_ref());
        self.n.assign(&self.a + &self.b);
        self.n.sqrt_mut();
        self.n += &*zr.as_abs();
        self.n >>= 1u32;
        self.u.assign(self.n.sqrt_ref()); // t
        self.v.assign(&self.u);
        self.v <<= 1u32; // 2t
        if !zr.is_sign_negative() {
            *zi /= &self.v;
            zr.assign(&self.u);
        } else {
            zr.assign(&*zi.as_abs());
            *zr /= &self.v;
            let neg = zi.is_sign_negative();
            zi.assign(&self.u);
            if neg {
                rug::ops::NegAssign::neg_assign(zi);
            }
        }
    }
}

/// Raccourci des cycles EXACTS pour les boucles GMP (même principe que
/// `fractal/cycle.rs`, cf. sa doc) : dès que `z` reprend, à sa précision, la
/// valeur exacte d'un point de contrôle (Brent, test tous les 8 pas), l'orbite
/// est périodique pour toujours — le compteur saute un nombre entier de
/// cycles et la boucle finit les itérations restantes. Même compte et même z
/// final que l'itération complète. Égalité de VALEUR MPFR plus signe des
/// zéros (seule liberté de représentation à précision égale) ; `NaN` ne
/// s'égale jamais. Sert aux rendus GMP qui montrent l'intérieur d'un ensemble
/// (juge de la QA, replis GMP plein cadre) ; la convergence à p bits demande
/// ~p/53 fois plus d'itérations qu'en f64.
struct MpcCycle {
    ck: Complex,
    armed: bool,
    ck_iter: u32,
    ck_next: u32,
}

impl MpcCycle {
    fn new(z: &Complex) -> Self {
        Self {
            ck: Complex::new(z.prec()),
            armed: false,
            ck_iter: 0,
            ck_next: if crate::fractal::cycle::shortcut_enabled() { 8 } else { u32::MAX },
        }
    }

    /// À appeler juste après l'incrément de `i`, avec l'état que lira le pas
    /// suivant. Peut avancer `i` (jamais au-delà de `iteration_max - 1`).
    #[inline]
    fn observe(&mut self, i: &mut u32, iteration_max: u32, z: &Complex) {
        if *i % 8 != 0 || self.ck_next == u32::MAX {
            return;
        }
        let same = |a: &Float, b: &Float| a == b && a.is_sign_negative() == b.is_sign_negative();
        if self.armed && same(z.real(), self.ck.real()) && same(z.imag(), self.ck.imag()) {
            if *i < iteration_max {
                let len = *i - self.ck_iter;
                *i += (iteration_max - 1 - *i) / len * len;
            }
            self.ck_next = u32::MAX;
        } else if *i >= self.ck_next {
            use rug::Assign;
            self.ck.assign(z);
            self.armed = true;
            self.ck_iter = *i;
            self.ck_next = i.saturating_mul(2);
        }
    }
}

// `z ← z² + c` EN PLACE, sans allocation par itération (cf. `sqr_in_place`) :
// même valeur au bit près que `clone` + `mpc_mul`. Ces boucles servent de JUGE
// (`fractall-quality`), de correction par pixel (pixels au-delà du qd, pixels
// Julia signalés) et de rendu GMP plein cadre.
fn mandelbrot_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut sq = sqr_scratch(&z);
    let mut cyc = MpcCycle::new(&z);
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        sqr_in_place(&mut z, &mut sq);
        z += z_pixel;
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut sq = sqr_scratch(&z);
    let mut cyc = MpcCycle::new(&z);
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        sqr_in_place(&mut z, &mut sq);
        z += &g.seed;
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn julia_sin_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut cyc = MpcCycle::new(&z);
    let mut i = 0u32;
    let mut ops = MpfrOps::new(g.prec);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        ops.sin_assign(&mut z);
        ops.mul_assign(&mut z, &g.seed);
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn mandelbrot_sin_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut cyc = MpcCycle::new(&z);
    let mut i = 0u32;
    let mut ops = MpfrOps::new(g.prec);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        ops.sin_assign(&mut z);
        ops.mul_assign(&mut z, z_pixel);
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn newton_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    use rug::Assign;

    let mut z = z_pixel.clone();
    let mut cyc = MpcCycle::new(&z);
    let cut_fixed_points = crate::fractal::cycle::shortcut_enabled();
    let mut i = 0u32;
    let degree = g.seed.real().to_f64().round() as i32;
    let degree = if degree <= 0 { 3 } else { degree } as u32;
    let degree_f = Float::with_val(g.prec, degree);
    let epsilon_sqr = Float::with_val(g.prec, 1e-12f64).square();
    let mut numerator = Complex::new(g.prec);
    let mut denominator = Complex::new(g.prec);
    let mut base = Complex::new(z.prec());
    let mut square_scratch = (degree > 1).then(|| sqr_scratch(&z));
    let square_min = rug::float::exp_min() / 2 + 3;
    let square_max = rug::float::exp_max() / 2 - 3;
    let square_safe = |v: &Float| v.get_exp().is_some_and(|e| e > square_min && e < square_max);
    let mut norm = Float::new(g.prec);
    let mut im_sq = Float::new(g.prec);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        // z^d et z^(d-1) partagent les carrés z², z⁴, … ; chaque
        // accumulateur garde l'ordre des produits de pow_u32_mpc.
        numerator.assign(1);
        denominator.assign(1);
        base.assign(&z);
        let mut exp = degree;
        let mut deriv_exp = degree - 1;
        loop {
            if exp & 1 != 0 {
                numerator *= &base;
            }
            if deriv_exp & 1 != 0 {
                denominator *= &base;
            }
            exp >>= 1;
            if exp == 0 {
                break;
            }
            deriv_exp >>= 1;
            // Les exposants garantissent que x², y² et 2xy restent dans la
            // plage MPFR. MPC traite les extrêmes et les axes signés.
            if let Some(sq) = square_scratch
                .as_mut()
                .filter(|_| square_safe(base.real()) && square_safe(base.imag()))
            {
                sqr_in_place(&mut base, sq);
            } else {
                base.square_mut();
            }
        }
        numerator -= 1;
        let (re, im) = denominator.as_mut_real_imag();
        *re *= &degree_f;
        *im *= &degree_f;
        norm.assign(re.square_ref());
        im_sq.assign(im.square_ref());
        norm += &im_sq;
        if norm < epsilon_sqr {
            break;
        }
        numerator /= &denominator;
        // Le tampon des puissances a la précision de z, y compris si elle
        // diffère de g.prec. Un état fixe exact reste sur la même racine.
        base.assign(&z - &numerator);
        if cut_fixed_points && base.as_ord() == z.as_ord() {
            return (g.iteration_max, base);
        }
        std::mem::swap(&mut z, &mut base);
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn phoenix_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    use rug::Assign;

    let mut z = z_pixel.clone();
    let mut previous = Complex::with_val(g.prec, (0, 0));
    let mut saved = Complex::new(z.prec());
    let coord_prec = z_pixel.prec();
    let mixed_precision = coord_prec != (g.prec, g.prec);
    let scratch_prec = g.prec.max(coord_prec.0).max(coord_prec.1).saturating_mul(2);
    let mut sq = (Float::new(scratch_prec), Float::new(scratch_prec));
    let p1 = Float::with_val(g.prec, 0.56667);
    let p2 = Float::with_val(g.prec, -0.5);
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        saved.assign(&z);
        sqr_in_place(&mut z, &mut sq);
        *z.mut_real() += &p1;
        *previous.mut_real() *= &p2;
        *previous.mut_imag() *= &p2;
        // Le pixel initial peut avoir sa propre précision. Les deux termes
        // sont arrondis à g.prec avant leur somme, comme dans complex_from_xy.
        if mixed_precision && i < 2 {
            z.set_prec(g.prec);
            previous.set_prec(g.prec);
        }
        z += &previous;
        std::mem::swap(&mut previous, &mut saved);
        i += 1;
    }
    (i, z)
}

fn barnsley_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    let one = Float::with_val(g.prec, 1.0);
    let zero = Float::with_val(g.prec, 0.0);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let mut re = z.real().clone();
        if re >= zero {
            re -= &one;
        } else {
            re += &one;
        }
        let im = z.imag().clone();
        let mut z_adj = complex_from_xy(g.prec, re, im);
        z_adj *= &g.seed;
        z = z_adj;
        i += 1;
    }
    (i, z)
}

fn barnsley_mandelbrot_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let c = z_pixel;
    let mut i = 0u32;
    let one = Float::with_val(g.prec, 1.0);
    let zero = Float::with_val(g.prec, 0.0);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let mut re = z.real().clone();
        if re >= zero {
            re -= &one;
        } else {
            re += &one;
        }
        let im = z.imag().clone();
        let mut z_adj = complex_from_xy(g.prec, re, im);
        z_adj *= c;
        z = z_adj;
        i += 1;
    }
    (i, z)
}

fn magnet_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    // Magnet1j: z_{n+1} = ((z_n² + c - 1) / (2*z_n + c - 2))²
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    let mut seed_minus_one_re = g.seed.real().clone();
    seed_minus_one_re -= Float::with_val(g.prec, 1.0);
    let seed_minus_one = complex_from_xy(g.prec, seed_minus_one_re, g.seed.imag().clone());
    let mut seed_minus_two_re = g.seed.real().clone();
    seed_minus_two_re -= Float::with_val(g.prec, 2.0);
    let seed_minus_two = complex_from_xy(g.prec, seed_minus_two_re, g.seed.imag().clone());
    let threshold = Float::with_val(g.prec, 1e-24);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let mut n = z.clone();
        n *= &z;
        n += &seed_minus_one;
        let mut q = z.clone();
        q *= Complex::with_val(g.prec, (2, 0));
        q += &seed_minus_two;
        if complex_norm_sqr(&q, g.prec) < threshold {
            break;
        }
        let ratio = n / q;
        z = ratio.clone();
        z *= &ratio;
        i += 1;
    }
    (i, z)
}

fn magnet_mandelbrot_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    // Magnet1m: z_{n+1} = ((z_n² + c - 1) / (2*z_n + c - 2))²
    let c = z_pixel;
    let mut z = Complex::with_val(g.prec, (0, 0));
    let mut i = 0u32;
    let mut c_minus_one_re = c.real().clone();
    c_minus_one_re -= Float::with_val(g.prec, 1.0);
    let c_minus_one = complex_from_xy(g.prec, c_minus_one_re, c.imag().clone());
    let mut c_minus_two_re = c.real().clone();
    c_minus_two_re -= Float::with_val(g.prec, 2.0);
    let c_minus_two = complex_from_xy(g.prec, c_minus_two_re, c.imag().clone());
    let threshold = Float::with_val(g.prec, 1e-24);
    let mut cyc = MpcCycle::new(&z);
    // Tampons réutilisés : aucune allocation par itération (cf. `MpfrOps`).
    let mut ops = MpfrOps::new(g.prec);
    let mut sq = sqr_scratch(&z);
    let mut n = z.clone();
    let mut q = z.clone();
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        use rug::Assign;
        n.assign(&z);
        sqr_in_place(&mut n, &mut sq);
        n += &c_minus_one;
        q.assign(&z);
        {
            let (qr, qi) = q.as_mut_real_imag();
            *qr <<= 1u32;
            *qi <<= 1u32;
        }
        q += &c_minus_two;
        if *ops.norm_q(&q) < threshold {
            break;
        }
        ops.div_assign_by_normed(&mut n, &q);
        sqr_in_place(&mut n, &mut sq);
        std::mem::swap(&mut z, &mut n);
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn burning_ship_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    // En place (cf. `mandelbrot_mpc`) quand `z` est à la précision `g.prec`
    // — sinon la boucle d'origine, qui ré-arrondit à `g.prec` à chaque tour.
    if z.prec() == (g.prec, g.prec) {
        let mut sq = sqr_scratch(&z);
        let mut cyc = MpcCycle::new(&z);
        while i < g.iteration_max && mpc_below_bailout(&z, g) {
            z.mut_real().abs_mut();
            z.mut_imag().abs_mut();
            sqr_in_place(&mut z, &mut sq);
            z += z_pixel;
            i += 1;
            cyc.observe(&mut i, g.iteration_max, &z);
        }
        return (i, z);
    }
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let re = z.real().clone().abs();
        let im = z.imag().clone().abs();
        let mut z_temp = complex_from_xy(g.prec, re, im);
        z_temp *= z_temp.clone();
        z_temp += z_pixel;
        z = z_temp;
        i += 1;
    }
    (i, z)
}

fn buffalo_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let mut z_sq = z.clone();
        z_sq *= &z;
        let re_sq = z_sq.real().clone().abs();
        let im_sq = z_sq.imag().clone().abs();
        let mut re = re_sq;
        re += z_pixel.real();
        let mut im = im_sq;
        im += z_pixel.imag();
        z = complex_from_xy(g.prec, re, im);
        i += 1;
    }
    (i, z)
}

fn tricorn_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut sq = sqr_scratch(&z);
    let mut cyc = MpcCycle::new(&z);
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        // En place (cf. `mandelbrot_mpc`) : conj exact puis carré.
        z.conj_mut();
        sqr_in_place(&mut z, &mut sq);
        z += z_pixel;
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

// Mandelbulb et Alpha Mandelbrot EN PLACE (2026-11-19) : mêmes arrondis au
// bit près que les versions `clone` + `mpc_mul` (`pow_u32_mpc(z, 8)` = trois
// `mpc_mul(b, b)` correctement arrondis = trois `sqr_in_place`), sans
// allocation par itération. Elles servent de dernier étage à la correction
// des pixels signalés (`render::scalar_reliability`) et de juge.
fn mandelbulb_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut sq = sqr_scratch(&z);
    let mut cyc = MpcCycle::new(&z);
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        sqr_in_place(&mut z, &mut sq);
        sqr_in_place(&mut z, &mut sq);
        sqr_in_place(&mut z, &mut sq);
        z += z_pixel;
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn perpendicular_burning_ship_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let x = z.real().clone();
        let y = z.imag().clone();
        let y_abs = y.clone().abs();
        let mut x2 = x.clone();
        x2 *= &x;
        let mut y2 = y_abs.clone();
        y2 *= &y_abs;
        let mut re = x2;
        re -= y2;
        re += z_pixel.real();

        let mut im = x;
        im *= y_abs;
        im *= Float::with_val(g.prec, -2.0);
        im += z_pixel.imag();

        z = complex_from_xy(g.prec, re, im);
        i += 1;
    }
    (i, z)
}

fn celtic_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let x = z.real().clone();
        let y = z.imag().clone();
        let mut u = x.clone();
        u *= &x;
        let mut y2 = y.clone();
        y2 *= &y;
        u -= y2;
        let mut v = x;
        v *= y;
        v *= Float::with_val(g.prec, 2.0);
        let mut re = u.abs();
        re += z_pixel.real();
        let mut im = v;
        im += z_pixel.imag();
        z = complex_from_xy(g.prec, re, im);
        i += 1;
    }
    (i, z)
}

fn alpha_mandelbrot_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    use rug::Assign;
    let mut z = g.seed.clone();
    let mut sq = sqr_scratch(&z);
    let mut z_sq = Complex::new(z.prec());
    let mut m = Complex::new(z.prec());
    let mut cyc = MpcCycle::new(&z);
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        // s = z² ; m = s + c ; z' = (s + m²) + c — mêmes arrondis, même ordre.
        z_sq.assign(&z);
        sqr_in_place(&mut z_sq, &mut sq);
        m.assign(&z_sq);
        m += z_pixel;
        sqr_in_place(&mut m, &mut sq);
        z.assign(&z_sq);
        z += &m;
        z += z_pixel;
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn pickover_stalks_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    let mut trap_min = Float::with_val(g.prec, 1e10f64);
    let trap_divisor = Float::with_val(g.prec, 0.03f64);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let mut z_next = z.clone();
        z_next *= &z;
        z_next += z_pixel;
        z = z_next;
        let re_abs = z.real().clone().abs();
        let im_abs = z.imag().clone().abs();
        let trap_distance = if re_abs < im_abs { re_abs } else { im_abs };
        if trap_distance < trap_min {
            trap_min = trap_distance;
        }
        i += 1;
    }
    let mut iter_value: u32;
    if trap_min > Float::with_val(g.prec, 1e-10f64) {
        let log_trap = -(&trap_min / trap_divisor).ln();
        iter_value = (log_trap.to_f64() * 100.0) as u32;
        if iter_value >= g.iteration_max {
            iter_value = g.iteration_max.saturating_sub(1);
        }
    } else {
        iter_value = g.iteration_max.saturating_sub(1);
    }
    (iter_value, z)
}

fn nova_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    use rug::Assign;

    let one = Complex::with_val(g.prec, (1, 0));
    let mut z = one.clone();
    let mut square = Complex::new(g.prec);
    let mut step = Complex::new(g.prec);
    let mut denominator = Complex::new(g.prec);
    let mut prev = Complex::new(g.prec);
    let conv_epsilon_sq = Float::with_val(g.prec, 1e-7f64).square();
    let denom_epsilon_sq = Float::with_val(g.prec, 1e-10f64).square();
    let mut i = 0u32;
    let mut cyc = MpcCycle::new(&z);
    let mut sq = sqr_scratch(&z);
    while i < g.iteration_max {
        // z² sert au numérateur et au dénominateur. Les produits par 1+0i
        // reprennent les signes des zéros de pow_u32_mpc et de la relaxation.
        square.assign(&z);
        sqr_in_place(&mut square, &mut sq);
        step.assign(&one * &z);
        step *= &square;
        step -= &one;
        denominator.assign(&one * &square);
        let (re, im) = denominator.as_mut_real_imag();
        *re *= 3;
        *im *= 3;
        if complex_norm_sqr(&denominator, g.prec) < denom_epsilon_sq {
            break;
        }
        step /= &denominator;
        step *= &one;
        prev.assign(&z);
        z -= &step;
        z += z_pixel;
        let z_sq = complex_norm_sqr(&z, g.prec);
        if z_sq > g.bailout_sqr {
            break;
        }
        step.assign(&z - &prev);
        let diff_sq = complex_norm_sqr(&step, g.prec);
        let ratio = if z_sq < 1 { diff_sq } else { diff_sq / z_sq };
        if ratio < conv_epsilon_sq {
            break;
        }
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn multibrot_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = g.seed.clone();
    let mut i = 0u32;
    let d = g.multibrot_power;
    let mut cyc = MpcCycle::new(&z);
    let mut pw = MultibrotPow::new(d, &z);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        pw.apply(&mut z);
        z += z_pixel;
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn burning_ship_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let re = z.real().clone().abs();
        let im = z.imag().clone().abs();
        let mut z_temp = complex_from_xy(g.prec, re, im);
        z_temp *= z_temp.clone();
        z_temp += &g.seed;
        z = z_temp;
        i += 1;
    }
    (i, z)
}

fn tricorn_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let z_conj = z.clone().conj();
        let mut z_temp = z_conj.clone();
        z_temp *= &z_conj;
        z_temp += &g.seed;
        z = z_temp;
        i += 1;
    }
    (i, z)
}

fn celtic_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let x = z.real().clone();
        let y = z.imag().clone();
        let mut u = x.clone();
        u *= &x;
        let mut y2 = y.clone();
        y2 *= &y;
        u -= y2;
        let mut v = x;
        v *= y;
        v *= Float::with_val(g.prec, 2.0);
        let mut re = u.abs();
        re += g.seed.real();
        let mut im = v;
        im += g.seed.imag();
        z = complex_from_xy(g.prec, re, im);
        i += 1;
    }
    (i, z)
}

fn buffalo_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let mut z_sq = z.clone();
        z_sq *= &z;
        let re_sq = z_sq.real().clone().abs();
        let im_sq = z_sq.imag().clone().abs();
        let mut re = re_sq;
        re += g.seed.real();
        let mut im = im_sq;
        im += g.seed.imag();
        z = complex_from_xy(g.prec, re, im);
        i += 1;
    }
    (i, z)
}

fn multibrot_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    let d = g.multibrot_power;
    let mut cyc = MpcCycle::new(&z);
    let mut pw = MultibrotPow::new(d, &z);
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        pw.apply(&mut z);
        z += &g.seed;
        i += 1;
        cyc.observe(&mut i, g.iteration_max, &z);
    }
    (i, z)
}

fn perpendicular_burning_ship_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let x = z.real().clone();
        let y = z.imag().clone();
        let y_abs = y.clone().abs();
        let mut x2 = x.clone();
        x2 *= &x;
        let mut y2 = y_abs.clone();
        y2 *= &y_abs;
        let mut re = x2;
        re -= y2;
        re += g.seed.real();

        let mut im = x;
        im *= y_abs;
        im *= Float::with_val(g.prec, -2.0);
        im += g.seed.imag();

        z = complex_from_xy(g.prec, re, im);
        i += 1;
    }
    (i, z)
}

fn alpha_mandelbrot_julia_mpc(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
    let mut z = z_pixel.clone();
    let mut i = 0u32;
    while i < g.iteration_max && mpc_below_bailout(&z, g) {
        let mut z_sq = z.clone();
        z_sq *= &z;
        let mut m = z_sq.clone();
        m += &g.seed;
        let mut m_sq = m.clone();
        m_sq *= &m;
        let mut z_next = z_sq;
        z_next += &m_sq;
        z_next += &g.seed;
        z = z_next;
        i += 1;
    }
    (i, z)
}

#[cfg(test)]
mod mpc_loop_tests {
    use super::*;
    use crate::fractal::definitions::default_params_for_type;

    fn same(a: &Complex, b: &Complex) -> bool {
        let f = |x: &Float, y: &Float| (x.is_nan() && y.is_nan()) || (x == y && x.prec() == y.prec());
        f(a.real(), b.real()) && f(a.imag(), b.imag())
    }

    /// Les boucles d'avant le 2026-11-06, mot pour mot : norme GMP exacte à
    /// chaque tour, `clone` + `mpc_mul`.
    fn reference(g: &MpcParams, z_pixel: &Complex) -> (u32, Complex) {
        let exact = |z: &Complex| complex_norm_sqr(z, g.prec) < g.bailout_sqr;
        let mut i = 0u32;
        match g.fractal_type {
            FractalType::Mandelbrot => {
                let mut z = g.seed.clone();
                while i < g.iteration_max && exact(&z) {
                    let mut z_sq = z.clone();
                    z_sq *= &z;
                    z_sq += z_pixel;
                    z = z_sq;
                    i += 1;
                }
                (i, z)
            }
            FractalType::Julia => {
                let mut z = z_pixel.clone();
                while i < g.iteration_max && exact(&z) {
                    let mut z_sq = z.clone();
                    z_sq *= &z;
                    z_sq += &g.seed;
                    z = z_sq;
                    i += 1;
                }
                (i, z)
            }
            FractalType::Tricorn => {
                let mut z = g.seed.clone();
                while i < g.iteration_max && exact(&z) {
                    let z_conj = z.clone().conj();
                    let mut z_temp = z_conj.clone();
                    z_temp *= &z_conj;
                    z_temp += z_pixel;
                    z = z_temp;
                    i += 1;
                }
                (i, z)
            }
            FractalType::BurningShip => {
                let mut z = g.seed.clone();
                while i < g.iteration_max && exact(&z) {
                    let re = z.real().clone().abs();
                    let im = z.imag().clone().abs();
                    let mut z_temp = complex_from_xy(g.prec, re, im);
                    z_temp *= z_temp.clone();
                    z_temp += z_pixel;
                    z = z_temp;
                    i += 1;
                }
                (i, z)
            }
            other => panic!("pas de référence pour {other:?}"),
        }
    }

    /// Verrou : les boucles GMP allégées (test d'évasion en f64 d'abord,
    /// carré en place) rendent le MÊME compte d'itérations et le MÊME z final,
    /// au bit près, que les boucles d'origine — elles sont le juge de la QA.
    #[test]
    fn in_place_mpc_loops_match_original_loops_bit_for_bit() {
        for ty in [FractalType::Mandelbrot, FractalType::Julia, FractalType::Tricorn, FractalType::BurningShip] {
            for prec in [64u32, 128, 300, 1024] {
                // Plafonds élevés à basse précision : des points intérieurs y
                // atteignent un cycle exact, le raccourci saute.
                let maxes: &[u32] = if prec <= 128 { &[0, 1, 2, 50, 400, 3001, 20_000] } else { &[0, 1, 2, 50, 400] };
                for &max in maxes {
                    let mut params = default_params_for_type(ty, 16, 12);
                    params.iteration_max = max;
                    params.engine.precision_bits = prec;
                    params.engine.use_gmp = true;
                    params.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
                    let g = MpcParams::from_params(&params);
                    for j in 0..12 {
                        for i in 0..16 {
                            let x = params.center_x + params.span_x * ((i as f64 + 0.5) / 16.0 - 0.5);
                            let y = params.center_y + params.span_y * ((j as f64 + 0.5) / 12.0 - 0.5);
                            let p = Complex::with_val(g.prec, (x, y));
                            let (ia, za) = iterate_point_mpc(&g, &p);
                            let (ib, zb) = reference(&g, &p);
                            assert!(
                                ia == ib && same(&za, &zb),
                                "{ty:?} prec={prec} max={max} point=({x},{y}) : {ia} ≠ {ib} ou z ≠"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn phoenix_mpc_matches_two_state_recurrence() {
        fn reference(g: &MpcParams, pixel: &Complex) -> (u32, Complex) {
            let mut z = pixel.clone();
            let mut previous = Complex::with_val(g.prec, (0, 0));
            let p1 = Float::with_val(g.prec, 0.56667);
            let p2 = Float::with_val(g.prec, -0.5);
            let mut i = 0;
            while i < g.iteration_max && complex_norm_sqr(&z, g.prec) < g.bailout_sqr {
                let mut square = z.clone() * &z;
                *square.mut_real() += &p1;
                let mut memory = previous;
                *memory.mut_real() *= &p2;
                *memory.mut_imag() *= &p2;
                previous = z;
                z = Complex::with_val(g.prec, square) + Complex::with_val(g.prec, memory);
                i += 1;
            }
            (i, z)
        }

        let mut params = default_params_for_type(FractalType::Phoenix, 8, 8);
        for prec in [64, 192, 512] {
            params.engine.precision_bits = prec;
            let mut g = MpcParams::from_params(&params);
            for max in [0, 1, 2, 17, 1200] {
                g.iteration_max = max;
                for xy in [(0., -0.), (-0., 0.), (0.5, 0.25), (-0.4, 0.6), (1.5, 0.), (4., 0.)] {
                    for coord_prec in [(g.prec, g.prec), (80, 110)] {
                        let pixel = Complex::with_val(coord_prec, xy);
                        let (i, z) = phoenix_mpc(&g, &pixel);
                        let (ref_i, ref_z) = reference(&g, &pixel);
                        assert_eq!(i, ref_i, "pixel {xy:?}, max {max}");
                        assert!(same(&z, &ref_z), "pixel {xy:?}, max {max}, prec {coord_prec:?}");
                        assert_eq!(z.real().is_sign_negative(), ref_z.real().is_sign_negative());
                        assert_eq!(z.imag().is_sign_negative(), ref_z.imag().is_sign_negative());
                    }
                }
            }
        }
    }

    #[test]
    fn newton_mpc_matches_separate_powers_and_full_iterations() {
        fn reference_newton(g: &MpcParams, pixel: &Complex, degree: u32) -> (u32, Complex) {
            let mut z = pixel.clone();
            let degree_f = Float::with_val(g.prec, degree);
            let epsilon_sqr = Float::with_val(g.prec, 1e-12f64).square();
            let mut i = 0;
            while i < g.iteration_max && complex_norm_sqr(&z, g.prec) < g.bailout_sqr {
                let numerator = pow_u32_mpc(&z, degree, g.prec) - 1;
                let mut denominator = pow_u32_mpc(&z, degree - 1, g.prec);
                *denominator.mut_real() *= &degree_f;
                *denominator.mut_imag() *= &degree_f;
                if complex_norm_sqr(&denominator, g.prec) < epsilon_sqr {
                    break;
                }
                z -= numerator / denominator;
                i += 1;
            }
            (i, z)
        }

        for degree in [1, 2, 3, 7, 8, 9, 16] {
            let mut p = default_params_for_type(FractalType::Newton, 8, 8);
            p.seed.re = f64::from(degree);
            p.iteration_max = 257;
            for prec in [64, 192] {
                p.engine.precision_bits = prec;
                let g = MpcParams::from_params(&p);
                // Racines, axes signés, pôle, extérieur et voisinage d'un bassin.
                for xy in [(1., -0.), (-1., 0.), (0., 1.), (-0., -0.), (4., 0.), (0.9, -0.4)] {
                    for coord_prec in [(g.prec, g.prec), (80, 110)] {
                        let point = Complex::with_val(coord_prec, xy);
                        let (i, z) = newton_mpc(&g, &point);
                        let (full_i, full_z) = reference_newton(&g, &point, degree);
                        assert_eq!(i, full_i);
                        assert!(same(&z, &full_z));
                        assert_eq!(z.real().is_sign_negative(), full_z.real().is_sign_negative());
                        assert_eq!(z.imag().is_sign_negative(), full_z.imag().is_sign_negative());
                    }
                }
            }
        }
    }

    #[test]
    fn nova_mpc_matches_separate_powers() {
        // Référence MPC indépendante avec les deux puissances historiques.
        fn reference_nova(g: &MpcParams, c: &Complex) -> (u32, Complex) {
            let one = Complex::with_val(g.prec, (1, 0));
            let mut z = one.clone();
            let conv = Float::with_val(g.prec, 1e-7f64).square();
            let pole = Float::with_val(g.prec, 1e-10f64).square();
            for i in 0..g.iteration_max {
                let num = pow_u32_mpc(&z, 3, g.prec) - &one;
                let den = pow_u32_mpc(&z, 2, g.prec) * 3;
                if complex_norm_sqr(&den, g.prec) < pole {
                    return (i, z);
                }
                let next = z.clone() - (num / den) * &one + c;
                let diff = next.clone() - z;
                z = next;
                let norm = complex_norm_sqr(&z, g.prec);
                let denom = if norm < 1 { Float::with_val(g.prec, 1) } else { norm };
                if complex_norm_sqr(&diff, g.prec) / denom < conv
                    || complex_norm_sqr(&z, g.prec) > g.bailout_sqr
                {
                    return (i, z);
                }
            }
            (g.iteration_max, z)
        }
        let mut p = default_params_for_type(FractalType::Nova, 8, 8);
        for prec in [64, 256] {
            p.engine.precision_bits = prec;
            for max in [0, 1, 128] {
                p.iteration_max = max;
                let g = MpcParams::from_params(&p);
                for xy in [(0., -0.), (-1., 0.), (-0.75, 0.1), (0.5, -0.8), (20., 0.)] {
                    let c = Complex::with_val(g.prec, xy);
                    let (i, z) = nova_mpc(&g, &c);
                    let (ref_i, ref_z) = reference_nova(&g, &c);
                    assert_eq!(i, ref_i);
                    assert_eq!(z, ref_z);
                    assert_eq!(z.real().is_sign_negative(), ref_z.real().is_sign_negative());
                    assert_eq!(z.imag().is_sign_negative(), ref_z.imag().is_sign_negative());
                }
            }
        }
    }

    /// `sqr_in_place` rend, composante par composante, EXACTEMENT ce que
    /// rend `mpc_sqr` (et `mpc_mul(z, z)`) : valeurs aléatoires, précisions
    /// variées, composantes presque égales (annulation de x² − y²), zéros
    /// signés, exposants très différents, précisions re ≠ im.
    #[test]
    fn in_place_square_matches_mpc_sqr() {
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut checked = 0u32;
        for prec in [53u32, 64, 100, 128, 256, 300, 1000, 2048] {
            for k in 0..400u32 {
                let mut z = Complex::with_val(prec, (rnd() * 4.0 - 2.0, rnd() * 4.0 - 2.0));
                // Remplit toute la mantisse (pas seulement 53 bits).
                let t = Complex::with_val(prec, (rnd(), rnd()));
                z *= &t;
                z += Complex::with_val(prec, (rnd() - 0.5, rnd() - 0.5));
                match k % 8 {
                    1 => {
                        // x ≈ y à un souffle près : annulation massive.
                        let x = z.real().clone();
                        let mut y = x.clone();
                        y += Float::with_val(prec, rnd()) >> (prec - 3);
                        z = Complex::with_val(prec, (x, y));
                    }
                    2 => z = Complex::with_val(prec, (z.real(), -z.real().clone())),
                    3 => z = Complex::with_val(prec, (0.0, z.imag())),
                    4 => z = Complex::with_val(prec, (z.real(), -0.0)),
                    5 => {
                        let small = z.imag().clone() >> 500u32;
                        z = Complex::with_val(prec, (z.real(), small));
                    }
                    6 => z = Complex::with_val((prec, prec + 37), (z.real(), z.imag())),
                    _ => {}
                }
                let mut a = z.clone();
                let mut sq = sqr_scratch(&a);
                sqr_in_place(&mut a, &mut sq);
                let mut b = z.clone();
                b.square_mut();
                let mut c = z.clone();
                c *= &z;
                let eq = |u: &Complex, v: &Complex| {
                    same(u, v)
                        && u.real().is_sign_negative() == v.real().is_sign_negative()
                        && u.imag().is_sign_negative() == v.imag().is_sign_negative()
                };
                assert!(eq(&a, &b), "prec={prec} k={k} z={z:?} : en place ≠ mpc_sqr");
                assert!(same(&a, &c), "prec={prec} k={k} z={z:?} : en place ≠ mpc_mul");
                checked += 1;
            }
        }
        assert_eq!(checked, 8 * 400);
    }

    /// `MpfrOps` : la multiplication rend EXACTEMENT `mpc_mul` ; division,
    /// racine principale et sinus restent à quelques ulp de MPC (arrondi
    /// correct), branche de la racine comprise de part et d'autre de la
    /// coupure des réels négatifs.
    #[test]
    fn mpfr_ops_match_mpc() {
        let mut s = 0x0F1E_2D3C_4B5A_6978u64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        // Écart relatif à |référence| en ulp de la précision.
        let ulps = |a: &Complex, b: &Complex, prec: u32| -> f64 {
            let mut d = a.clone();
            d -= b;
            let num = complex_norm_sqr(&d, prec).sqrt();
            let den = complex_norm_sqr(b, prec).sqrt();
            if den.is_zero() {
                return if num.is_zero() { 0.0 } else { f64::INFINITY };
            }
            (num / den).to_f64() * 2f64.powi(prec as i32)
        };
        for prec in [64u32, 128, 256, 512] {
            let mut ops = MpfrOps::new(prec);
            for k in 0..300u32 {
                let mut z = Complex::with_val(prec, (rnd() * 6.0 - 3.0, rnd() * 6.0 - 3.0));
                z *= Complex::with_val(prec, (rnd(), rnd()));
                let mut y = Complex::with_val(prec, (rnd() * 4.0 - 2.0, rnd() * 4.0 - 2.0));
                y *= Complex::with_val(prec, (rnd(), rnd()));
                match k % 6 {
                    1 => z = Complex::with_val(prec, (-(rnd() + 0.1), 0.0)),
                    2 => z = Complex::with_val(prec, (-(rnd() + 0.1), -0.0)),
                    3 => z = Complex::with_val(prec, (0.0, rnd() - 0.5)),
                    // Arguments minuscules (raccourci du sinus).
                    4 => z = Complex::with_val(prec, (rnd() * 1e-200, -rnd() * 1e-250)),
                    _ => {}
                }
                let mut a = z.clone();
                ops.mul_assign(&mut a, &y);
                let b = Complex::with_val(prec, &z * &y);
                assert!(same(&a, &b), "prec={prec} k={k}: mul ≠ mpc_mul");

                let mut a = z.clone();
                ops.norm_q(&y);
                ops.div_assign_by_normed(&mut a, &y);
                let b = Complex::with_val(prec, &z / &y);
                assert!(ulps(&a, &b, prec) < 8.0, "prec={prec} k={k}: div");

                let mut a = z.clone();
                ops.sqrt_assign(&mut a);
                let b = Complex::with_val(prec, z.sqrt_ref());
                assert!(ulps(&a, &b, prec) < 8.0, "prec={prec} k={k} z={z:?}: sqrt {a:?} vs {b:?}");

                let mut a = z.clone();
                ops.sin_assign(&mut a);
                let b = Complex::with_val(prec, z.sin_ref());
                assert!(ulps(&a, &b, prec) < 8.0, "prec={prec} k={k}: sin");
            }
        }
    }

    /// Mandelbulb et Alpha Mandelbrot EN PLACE == anciennes boucles `clone` +
    /// `mpc_mul` / `pow_u32_mpc`, au bit près (compte ET z), sur une grille
    /// d'accueil et de bord, plafond bas (pas de raccourci de cycle atteint
    /// par l'ancienne boucle, qui n'en a pas : on compare aussi un plafond
    /// où l'intérieur est raccourci, le compte et z restant identiques).
    #[test]
    fn in_place_alpha_and_mandelbulb_match_clone_loops() {
        fn alpha_ref(g: &MpcParams, c: &Complex) -> (u32, Complex) {
            let mut z = g.seed.clone();
            let mut i = 0u32;
            while i < g.iteration_max && mpc_below_bailout(&z, g) {
                let mut z_sq = z.clone();
                z_sq *= &z;
                let mut m = z_sq.clone();
                m += c;
                let mut m_sq = m.clone();
                m_sq *= &m;
                let mut z_next = z_sq;
                z_next += &m_sq;
                z_next += c;
                z = z_next;
                i += 1;
            }
            (i, z)
        }
        fn bulb_ref(g: &MpcParams, c: &Complex) -> (u32, Complex) {
            let mut z = g.seed.clone();
            let mut i = 0u32;
            while i < g.iteration_max && mpc_below_bailout(&z, g) {
                let mut z_next = pow_u32_mpc(&z, 8, g.prec);
                z_next += c;
                z = z_next;
                i += 1;
            }
            (i, z)
        }
        let mut n = 0;
        for ft in [FractalType::AlphaMandelbrot, FractalType::Mandelbulb] {
            for (cx, cy, span) in [(-0.4, 0.0, 3.0), (-1.2608, -0.35016, 0.01), (-0.7342, -0.2334, 0.01)] {
                for iters in [200u32, 3000] {
                    let mut params = default_params_for_type(ft, 8, 8);
                    params.engine.precision_bits = 160;
                    params.iteration_max = iters;
                    let g = MpcParams::from_params(&params);
                    for j in 0..9 {
                        for k in 0..9 {
                            let c = Complex::with_val(
                                g.prec,
                                (cx + span * (k as f64 / 8.0 - 0.5), cy + span * (j as f64 / 8.0 - 0.5)),
                            );
                            let (a, za) = iterate_point_mpc(&g, &c);
                            let (b, zb) = if ft == FractalType::Mandelbulb {
                                bulb_ref(&g, &c)
                            } else {
                                alpha_ref(&g, &c)
                            };
                            assert_eq!(a, b, "{ft:?} ({cx},{cy}) {j},{k} iters={iters}");
                            assert!(same(&za, &zb), "{ft:?} ({cx},{cy}) {j},{k} : z ≠");
                            n += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(n, 2 * 3 * 2 * 81);
    }

    /// Le test d'évasion en deux temps décide comme la norme exacte, y
    /// compris au ras du rayon, sur le rayon, et hors de la plage f64.
    #[test]
    fn two_stage_bailout_test_decides_like_the_exact_norm() {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 8, 8);
        params.engine.precision_bits = 256;
        params.engine.use_gmp = true;
        params.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
        let g = MpcParams::from_params(&params);
        let r = params.bailout;
        let mut cases: Vec<Complex> = Vec::new();
        let eps = Float::with_val(g.prec, 1) >> 200u32;
        for (a, b) in [(0.0, 0.0), (r, 0.0), (0.0, r), (r * 0.6, r * 0.8), (-r, 0.0), (r * 0.995, 0.0), (r * 1.004, 0.0), (1e200, 1.0), (1e-300, 1e-310), (3.0, 4.0)] {
            let base = Complex::with_val(g.prec, (a, b));
            cases.push(base.clone());
            // Juste sous / juste au-dessus, d'un écart invisible en f64.
            let mut lo = base.clone();
            *lo.mut_real() -= &eps;
            cases.push(lo);
            let mut hi = base;
            *hi.mut_real() += &eps;
            cases.push(hi);
        }
        cases.push(Complex::with_val(g.prec, (f64::NAN, 0.0)));
        cases.push(Complex::with_val(g.prec, (f64::INFINITY, 0.0)));
        cases.push(Complex::with_val(g.prec, (0.0, f64::NEG_INFINITY)));
        for z in &cases {
            assert_eq!(
                mpc_below_bailout(z, &g),
                complex_norm_sqr(z, g.prec) < g.bailout_sqr,
                "décision ≠ pour z = {z:?}"
            );
        }
    }
}
