//! Sauts du second ordre ([`super::bla_quad`]) au-delà de 1e280 : mêmes formules,
//! coefficients et rayons à exposant étendu, donc sans unités réduites.

use num_complex::Complex64;

use super::bla_quad::{steepness, High, Node, Pyramid, HIGH_THETA, WIDEST};
use super::bla_series::{Joint, Limits, Side};
use crate::fractal::perturbation::dd::{ComplexDDExp, DoubleDouble as Dd};
use crate::fractal::perturbation::types::{pow2i, ComplexExp, FloatExp};

/// Exposant d'un zéro : perd toute comparaison.
const NONE: i32 = -(1 << 29);

/// Complexe f64 à exposant commun, étendu. La plus grande composante de `m` est
/// dans `[1, 2)`, ou `m` est nul.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cx {
    pub m: Complex64,
    pub e: i32,
}

impl Cx {
    pub const ZERO: Cx = Cx { m: Complex64::new(0.0, 0.0), e: NONE };

    /// `m·2^e`. Un `m` non fini le reste.
    #[inline(always)]
    pub fn new(m: Complex64, e: i32) -> Cx {
        let top = m.re.abs().max(m.im.abs());
        let k = ((top.to_bits() >> 52) & 0x7ff) as i32;
        if k == 0 {
            return if top == 0.0 { Cx::ZERO } else { Cx::new(m * pow2i(200), e - 200) };
        }
        if k == 0x7ff {
            return Cx { m, e };
        }
        // 2^(1023−k) : biais 2046 − k, hors de [1, 2046] seulement pour k = 2046.
        let f = f64::from_bits(((2046 - k.min(2045)) as u64) << 52);
        Cx { m: m * f, e: e + k.min(2045) - 1023 }
    }

    #[inline(always)]
    pub fn from_f64(z: Complex64) -> Cx {
        Cx::new(z, 0)
    }

    pub fn from_exp(z: ComplexExp) -> Cx {
        let (r, i) = (z.re, z.im);
        let e = match (r.mantissa == 0.0, i.mantissa == 0.0) {
            (true, true) => return Cx::ZERO,
            (true, _) => i.exponent,
            (_, true) => r.exponent,
            _ => r.exponent.max(i.exponent),
        };
        let part = |x: FloatExp| {
            if x.mantissa == 0.0 || x.exponent - e < -1000 { 0.0 } else { x.mantissa * pow2i(x.exponent - e) }
        };
        Cx::new(Complex64::new(part(r), part(i)), e)
    }

    /// Valeur f64 (0 si elle sous-déborde).
    #[inline(always)]
    pub fn to_f64(self) -> Complex64 {
        if self.e < -1020 { Complex64::new(0.0, 0.0) } else { self.m * pow2i(self.e.min(1023)) }
    }

    #[inline(always)]
    pub fn mul(self, o: Cx) -> Cx {
        Cx::new(self.m * o.m, self.e + o.e)
    }

    #[inline(always)]
    pub fn add(self, o: Cx) -> Cx {
        let (a, b) = if self.e >= o.e { (self, o) } else { (o, self) };
        let k = a.e - b.e;
        if k > 120 {
            return a;
        }
        Cx::new(a.m + b.m * pow2i(-k), a.e)
    }

    #[inline(always)]
    pub fn abs(self) -> FloatExp {
        FloatExp::new(self.m.norm_sqr().sqrt(), self.e)
    }

    /// `|re| + |im|`.
    #[inline(always)]
    pub fn l1(self) -> FloatExp {
        FloatExp::new(self.m.re.abs() + self.m.im.abs(), self.e)
    }
}

/// [`Cx`] en double-double.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CxDd {
    pub re: Dd,
    pub im: Dd,
    pub e: i32,
}

/// `x·f`, `f` puissance de 2.
#[inline(always)]
fn scale(x: Dd, f: f64) -> Dd {
    Dd { hi: x.hi * f, lo: x.lo * f }
}

impl CxDd {
    pub const ZERO: CxDd = CxDd { re: Dd::ZERO, im: Dd::ZERO, e: NONE };

    #[inline(always)]
    pub fn new(re: Dd, im: Dd, e: i32) -> CxDd {
        let c = Cx::new(Complex64::new(re.hi, im.hi), 0);
        if c.e == NONE {
            return CxDd::ZERO;
        }
        let f = pow2i(-c.e);
        CxDd { re: scale(re, f), im: scale(im, f), e: e + c.e }
    }

    pub fn from_exp(z: ComplexDDExp) -> CxDd {
        let (r, i) = (z.re, z.im);
        let e = match (r.mantissa.hi == 0.0, i.mantissa.hi == 0.0) {
            (true, true) => return CxDd::ZERO,
            (true, _) => i.exponent,
            (_, true) => r.exponent,
            _ => r.exponent.max(i.exponent),
        };
        // Sous 2⁻⁹⁰⁰ de l'autre, une composante ne pèse plus rien.
        let part = |x: Dd, xe: i32| {
            if x.hi == 0.0 || xe - e < -900 { Dd::ZERO } else { scale(x, pow2i(xe - e)) }
        };
        CxDd::new(part(r.mantissa, r.exponent), part(i.mantissa, i.exponent), e)
    }

    /// Parties hautes.
    #[inline(always)]
    pub fn hi(self) -> Cx {
        Cx { m: Complex64::new(self.re.hi, self.im.hi), e: self.e }
    }

    /// Valeur double-double (0 sous 2⁻⁹¹⁰).
    #[inline(always)]
    pub fn to_dd(self) -> (Dd, Dd) {
        let f = if self.e < -910 { 0.0 } else { pow2i(self.e.min(1000)) };
        (scale(self.re, f), scale(self.im, f))
    }

    #[inline(always)]
    pub fn mul(self, o: CxDd) -> CxDd {
        let re = self.re.mul(o.re).sub(self.im.mul(o.im));
        let im = self.re.mul(o.im).add(self.im.mul(o.re));
        CxDd::new(re, im, self.e + o.e)
    }

    #[inline(always)]
    pub fn add(self, o: CxDd) -> CxDd {
        let (a, b) = if self.e >= o.e { (self, o) } else { (o, self) };
        let k = a.e - b.e;
        if k > 240 {
            return a;
        }
        let f = pow2i(-k);
        CxDd::new(a.re.add(scale(b.re, f)), a.im.add(scale(b.im, f)), a.e)
    }

}

/// Coefficients linéaires au-delà du f64.
pub(crate) trait Fine: Copy + Send + Sync {
    /// Plus court saut gardé : `2^FIRST` pas (cf. `bla_quad::Coef::FIRST`).
    const FIRST: usize;
    /// Termes d'ordre supérieur (cf. `bla_quad::Coef::High`).
    type High: High;
    /// Point de la référence.
    type Point: Copy + Sync;
    fn exp(z: Self::Point) -> Cx;
    fn single(z: Self::Point) -> Self;
    fn merge(x: &Self, y: &Self) -> Self;
}

/// Ordre des sauts double-double, et le `|c|` sous lequel on s'en tient au second :
/// là un saut coûte plus (exposants à part) qu'un rayon plus large n'épargne, mesuré
/// sur 21 vues au-delà de 1e280.
const ORDER: usize = 5;
const HIGH_LEAST: f64 = 1e-283;

impl Fine for () {
    const FIRST: usize = 5;
    type High = [Complex64; 0];
    type Point = ComplexExp;
    #[inline(always)]
    fn exp(z: ComplexExp) -> Cx {
        Cx::from_exp(z)
    }
    fn single(_: ComplexExp) {}
    fn merge(_: &(), _: &()) {}
}

/// `A`, `B` et `C` en double-double.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FineDd {
    a: CxDd,
    b: CxDd,
    c: CxDd,
}

impl Fine for FineDd {
    const FIRST: usize = 5;
    type High = [Complex64; ORDER - 1];
    type Point = ComplexDDExp;
    fn exp(z: ComplexDDExp) -> Cx {
        CxDd::from_exp(z).hi()
    }
    fn single(z: ComplexDDExp) -> Self {
        let z = CxDd::from_exp(z);
        let one = CxDd { re: Dd::from_f64(1.0), im: Dd::ZERO, e: 0 };
        FineDd { a: CxDd { e: z.e + 1, ..z }, b: one, c: one }
    }
    fn merge(x: &Self, y: &Self) -> Self {
        let c = y.a.mul(x.c).add(y.c.mul(x.a).mul(x.a));
        FineDd { a: y.a.mul(x.a), b: y.a.mul(x.b).add(y.b), c }
    }
}

/// `δ' = A·δ + B·c + C·δ² + D·δc + E·c²` pour `|δ| < r`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepExp<F: Fine = ()> {
    pub a: Cx,
    pub b: Cx,
    pub c: Cx,
    pub d: Cx,
    pub e: Cx,
    pub r: FloatExp,
    pub r2: FloatExp,
    /// `|A|`, majoré de la part quadratique, sur `2^a.e` (ordre 2 seulement).
    pub slope: f64,
    pub l: u32,
    high: F::High,
    /// Pente des termes au-delà du degré 2, sur `2^a.e` (cf. `bla_quad::steepness`).
    rest: f64,
    fine: F,
}

impl<F: Fine> Node for StepExp<F> {
    type Radius = FloatExp;
    const NEVER: FloatExp = FloatExp { mantissa: 0.0, exponent: 0 };
    #[inline(always)]
    fn radius(&self) -> FloatExp {
        self.r2
    }
}

impl StepExp<FineDd> {
    /// `δ'` en double-double, et la somme des `|·|₁` de ses parts en `δ` et en `c`.
    /// Mantisses entre 1 et 2 : rien à renormaliser avant la fin.
    #[inline(always)]
    pub fn apply_dd(&self, d: CxDd, dc: CxDd) -> (CxDd, FloatExp) {
        let (dm, cm) = (d.hi().m, dc.hi().m);
        let (a, b) = (&self.fine.a, &self.fine.b);
        let bend = self.c.m * dm * pow2i(self.c.e + d.e - a.e) + self.d.m * cm * pow2i(self.d.e + dc.e - a.e);
        let tilt = self.e.m * cm * pow2i(self.e.e + dc.e - b.e);
        let plus = |x: &CxDd, y: Complex64| (x.re.add(Dd::from_f64(y.re)), x.im.add(Dd::from_f64(y.im)));
        let mul = |(x, y): (Dd, Dd), o: CxDd, f: f64| {
            (scale(x.mul(o.re).sub(y.mul(o.im)), f), scale(x.mul(o.im).add(y.mul(o.re)), f))
        };
        let (ea, eb) = (a.e + d.e, b.e + dc.e);
        let e = ea.max(eb);
        let u = mul(plus(a, bend), d, pow2i(ea - e));
        let v = mul(plus(b, tilt), dc, pow2i(eb - e));
        let moved = u.0.hi.abs() + u.1.hi.abs() + v.0.hi.abs() + v.1.hi.abs();
        (CxDd::new(u.0.add(v.0), u.1.add(v.1), e), FloatExp::new(moved, e))
    }

    /// [`Self::apply_dd`] à l'ordre du nœud, et la pente ([`Self::curve`]).
    #[inline(always)]
    pub fn apply_high(&self, d: CxDd, dc: CxDd, err: FloatExp) -> (CxDd, FloatExp, f64) {
        let cm = dc.hi().m;
        let (a, b) = (&self.fine.a, &self.fine.b);
        let (bow, tilt, slope) = self.curve(d.hi(), dc.hi(), err);
        let lean = self.e.m * cm * pow2i(self.e.e + dc.e - b.e);
        let plus = |x: &CxDd, y: Complex64| (x.re.add(Dd::from_f64(y.re)), x.im.add(Dd::from_f64(y.im)));
        let mul = |(x, y): (Dd, Dd), o: CxDd, f: f64| {
            (scale(x.mul(o.re).sub(y.mul(o.im)), f), scale(x.mul(o.im).add(y.mul(o.re)), f))
        };
        let c = &self.fine.c;
        let square = mul((c.re, c.im), d, pow2i(c.e + d.e - a.e));
        let p = plus(a, bow + tilt);
        let p = (p.0.add(square.0), p.1.add(square.1));
        let (ea, eb) = (a.e + d.e, b.e + dc.e);
        let e = ea.max(eb);
        let u = mul(p, d, pow2i(ea - e));
        let v = mul(plus(b, lean), dc, pow2i(eb - e));
        let moved = u.0.hi.abs() + u.1.hi.abs() + v.0.hi.abs() + v.1.hi.abs();
        (CxDd::new(u.0.add(v.0), u.1.add(v.1), e), FloatExp::new(moved, e), slope)
    }
}

impl<F: Fine> StepExp<F> {
    #[inline(always)]
    pub fn fine(&self) -> &F {
        &self.fine
    }

    /// Ce que `A` gagne par les degrés ≥ 3 en `δ` et par `D·c`, et un majorant de
    /// `|∂δ'/∂δ|` à moins de `err` (au plus un demi-rayon) de `δ` ; sur `2^a.e`.
    /// Dans le rayon ces termes sont petits devant `A` : leur sous-débordement ne
    /// compte pas.
    #[inline(always)]
    fn curve(&self, d: Cx, dc: Cx, err: FloatExp) -> (Complex64, Complex64, f64) {
        let t = d.m * (pow2i(d.e - self.r.exponent) / self.r.mantissa);
        // (Un zéro n'a pas d'exposant utile : il donnerait 0·∞.)
        let on = |e: i32| if err.mantissa == 0.0 { 0.0 } else { err.mantissa * pow2i(err.exponent + e) };
        let spread = on(-self.r.exponent) / self.r.mantissa;
        let mut bow = Complex64::new(0.0, 0.0);
        for h in self.high.terms().iter().skip(1).rev() {
            bow = bow * t + h;
        }
        let tilt = self.d.m * dc.m * pow2i(self.d.e + dc.e - self.a.e);
        let bent = self.c.m * d.m * pow2i(self.c.e + d.e - self.a.e);
        let far = t.norm_sqr().sqrt() + spread;
        let wide = self.c.m.norm_sqr().sqrt() * on(self.c.e - self.a.e);
        let slope = (self.a.m + bent * 2.0 + tilt).norm_sqr().sqrt() + wide + self.rest * far * far;
        (self.a.m * (bow * (t * t)), tilt, slope * (1.0 + 1e-14))
    }

    /// `(A·δ + C·δ² + D·δc, B·c + E·c²)` dans le cadre `2^e`, et `e`.
    #[inline(always)]
    pub fn apply(&self, d: Cx, dc: Cx) -> (Complex64, Complex64, i32) {
        // Dans le rayon, les termes quadratiques sont petits devant A et B : leur
        // sous-débordement ne compte pas.
        let p = self.a.m
            + self.c.m * d.m * pow2i(self.c.e + d.e - self.a.e)
            + self.d.m * dc.m * pow2i(self.d.e + dc.e - self.a.e);
        let q = self.b.m + self.e.m * dc.m * pow2i(self.e.e + dc.e - self.b.e);
        let (ea, eb) = (self.a.e + d.e, self.b.e + dc.e);
        let e = ea.max(eb);
        (p * d.m * pow2i(ea - e), q * dc.m * pow2i(eb - e), e)
    }
}

#[derive(Clone, Copy)]
struct Rule {
    epsilon: FloatExp,
    /// Plus grande part des termes quadratiques.
    theta: FloatExp,
    /// Celle des termes en `c`, tenus en f64.
    tilt: f64,
    /// Plus grand `|c|`.
    g: FloatExp,
    /// Degrés au-delà du second.
    high: bool,
}

fn real(x: f64) -> FloatExp {
    FloatExp::from_f64(x)
}

impl Rule {
    fn bent<F: Fine>(&self, n: &StepExp<F>) -> FloatExp {
        let (a, b, c) = (n.a.abs(), n.b.abs(), n.c.abs());
        let room = self.theta - self.g * (n.d.abs().div(a) + n.e.abs().div(b));
        room * a.div(c)
    }

    fn close<F: Fine>(&self, mut n: StepExp<F>, r: FloatExp) -> StepExp<F> {
        let fine = [n.a, n.b, n.c, n.d, n.e].iter().all(|z| z.m.is_finite());
        n.r = if fine && r.mantissa > 0.0 && r.mantissa.is_finite() { r } else { FloatExp::zero() };
        n.r2 = n.r.sqr();
        n.slope = n.a.m.norm() * (1.0 + 9e-6);
        n
    }

    fn single<F: Fine>(&self, z: F::Point) -> StepExp<F> {
        let two_z = F::exp(z);
        let two_z = Cx { m: two_z.m, e: two_z.e + 1 };
        let one = Cx::from_f64(Complex64::new(1.0, 0.0));
        let n = StepExp { a: two_z, b: one, c: one, d: Cx::ZERO, e: Cx::ZERO, r: FloatExp::zero(), r2: FloatExp::zero(), slope: 0.0, l: 1, high: F::High::ZERO, rest: 0.0, fine: F::single(z) };
        let mut n = self.close(n, self.theta * two_z.abs());
        if let Some(h) = n.high.terms_mut().first_mut().filter(|_| n.r.mantissa > 0.0) {
            // `C·r/A` = θ, tourné de `1/A`.
            *h = (Complex64::new(1.0, 0.0) / two_z.m) * (n.r.mantissa * pow2i(n.r.exponent - two_z.e));
        }
        n
    }

    /// Cf. `bla_quad::Rule::merge`.
    fn merge<F: Fine>(&self, x: &StepExp<F>, y: &StepExp<F>) -> StepExp<F> {
        let two = Cx::from_f64(Complex64::new(2.0, 0.0));
        let ya = y.c.mul(x.a);
        let n = StepExp {
            a: y.a.mul(x.a),
            b: y.a.mul(x.b).add(y.b),
            c: y.a.mul(x.c).add(ya.mul(x.a)),
            d: y.a.mul(x.d).add(ya.mul(x.b).mul(two)).add(y.d.mul(x.a)),
            e: y.a.mul(x.e).add(y.c.mul(x.b).mul(x.b)).add(y.d.mul(x.b)).add(y.e),
            r: FloatExp::zero(),
            r2: FloatExp::zero(),
            slope: 0.0,
            l: x.l + y.l,
            high: F::High::ZERO,
            rest: 0.0,
            fine: F::merge(&x.fine, &y.fine),
        };
        let (nax, nbx, nay) = (x.a.abs(), x.b.abs(), y.a.abs());
        let (na, nb) = (n.a.abs(), n.b.abs());
        if [nax, nay, na, nb, x.r, y.r].iter().any(|v| v.mantissa == 0.0) {
            return n;
        }
        if self.high {
            return self.merge_high(n, x, y);
        }
        let (cx, dx, ex) = (x.c.abs(), x.d.abs(), x.e.abs());
        let g = self.g;
        let inside = (y.r * (real(1.0) - self.theta) - nbx * g).div(nax);
        let k = y.c.abs().div(nay) * 2.0 * (real(1.0) + self.theta);
        let h = k * nbx.div(nax) + y.d.abs().div(nay * nax);
        let p = cx * k;
        let q = g * (cx * h + dx * k);
        let t = g * g * (dx * h + ex * k + ex * h * na.div(nb));
        let room = self.epsilon - t;
        if room.mantissa <= 0.0 {
            return n;
        }
        let exact = (room * 2.0).div(q + (q * q + p * room * 4.0).sqrt());
        let r = x.r.min(inside).min(exact).min(self.bent(&n));
        self.close(n, r)
    }

    /// Cf. `bla_quad::Rule::merge_high`.
    fn merge_high<F: Fine>(&self, mut n: StepExp<F>, x: &StepExp<F>, y: &StepExp<F>) -> StepExp<F> {
        let g = self.g;
        let (nax, nbx, nay) = (x.a.abs(), x.b.abs(), y.a.abs());
        let (na, nb) = (n.a.abs(), n.b.abs());
        let r = x.r.min((y.r * (real(1.0) - self.theta) - nbx * g).div(nax));
        if !(r.mantissa > 0.0) {
            return n;
        }
        let part = |p: FloatExp, q: FloatExp| if q.mantissa == 0.0 { 0.0 } else { p.div(q).to_f64() };
        let (mut high, turn, mut f) = (x.high, part(r, x.r), 1.0);
        for h in high.terms_mut() {
            f *= turn;
            *h *= f;
        }
        let share = r.div(y.r);
        let joint = Joint {
            x: Side { h: high.terms(), dl: part(x.d.abs() * g, nax) },
            y: Side { h: y.high.terms(), dl: part(y.d.abs() * g, nay) },
            ex: part(x.e.abs() * g, nbx),
            lambda: x.a.m * (share.mantissa * pow2i((x.a.e + share.exponent).min(1000))),
            drift: part(nbx * g, y.r),
            dl: part(n.d.abs() * g, na),
            el: part(n.e.abs() * g, nb),
            b: part(nb * g, nay * y.r),
        };
        let limits = Limits { epsilon: self.epsilon.to_f64(), theta: self.theta.to_f64(), tilt: self.tilt };
        let Some((high, t)) = <F::High as High>::compose(joint, limits) else { return n };
        n.high = high;
        n.rest = steepness(high.terms()) * n.a.m.norm();
        self.close(n, r * t)
    }
}

/// Table du second ordre à exposant étendu.
pub(crate) struct QuadTableExp<F: Fine = ()> {
    pub(super) steps: Pyramid<StepExp<F>>,
    pub epsilon: f64,
    /// Degrés au-delà du second : `apply_high` au lieu d'`apply_dd`.
    pub high: bool,
}

impl<F: Fine> QuadTableExp<F> {
    /// `z` : référence partant de 0 ; `c_max` : plus grand `|c|`.
    pub fn build(z: &[F::Point], c_max: FloatExp, epsilon: f64) -> Self {
        Self::build_with(z.len(), |i| z[i], c_max, epsilon)
    }

    /// [`Self::build`], point par point.
    pub fn build_with(len: usize, z: impl Fn(usize) -> F::Point + Sync, c_max: FloatExp, epsilon: f64) -> Self {
        let theta = (epsilon / (8.0 * f64::EPSILON)).clamp(4.0 * epsilon, WIDEST);
        // Ordre supérieur : `C` a la précision de `A` ; les degrés suivants, `D` et `E`
        // celle du f64, d'où leur part `tilt`.
        let tilt = theta;
        let high = !F::High::ZERO.terms().is_empty() 
            && c_max.to_f64() > HIGH_LEAST
            && crate::fractal::perturbation::delta::high_order_enabled();
        let theta = if high { (epsilon / (8.0 * f64::EPSILON)).sqrt().min(HIGH_THETA) } else { theta };
        let rule = Rule { epsilon: real(epsilon), theta: real(theta), tilt, g: c_max, high };
        QuadTableExp { steps: Pyramid::build(len, F::FIRST, |i| rule.single(z(i)), |x, y| rule.merge(x, y)), epsilon, high }
    }

    #[inline(always)]
    pub fn aligned(&self, m: usize) -> bool {
        self.steps.aligned(m)
    }

    #[inline(always)]
    pub fn lookup(&self, m: usize, d_sqr: FloatExp) -> Option<&StepExp<F>> {
        self.steps.lookup(m, |r2| d_sqr < r2)
    }

    /// Écart (en log2) entre deux indices d'où part un saut.
    pub fn first(&self) -> usize {
        F::FIRST
    }

    /// Plus grand `r²` par indice de départ `1 + (k << first)`, majoré d'un rien ;
    /// 0 où aucun saut ne part.
    pub fn reach(&self, len: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; (len >> F::FIRST) + 2];
        self.steps.for_each(|m, n| {
            let at = &mut out[(m - 1) >> F::FIRST];
            *at = at.max(n.r2.to_f64() * (1.0 + 1e-12));
        });
        out
    }

    pub fn for_each_radius(&self, mut f: impl FnMut(usize, FloatExp)) {
        self.steps.for_each(|m, n| f(m, n.r));
    }
}
