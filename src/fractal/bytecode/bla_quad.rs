//! Table de sauts du SECOND ORDRE pour `z² + c` : `l` pas de perturbation d'un
//! coup par `δ' = A·δ + B·c + C·δ² + D·δc + E·c²`.
//!
//! Un pas direct est exactement quadratique. La BLA linéaire abandonne δ² dès le
//! premier pas : son rayon vaut `ε·|Z|`. Ici seule la composition de deux nœuds
//! abandonne des termes, de degré 3 : le rayon est en `√ε`, et il reste 4 à 10
//! fois moins de pas directs à faire, à erreur `l·ε` égale.
//!
//! Unités réduites : `δ = s·d`, `c = s·g`, avec `s` une puissance de 2 voisine du
//! plus grand `|c|` de la vue. `A²`, qui entre dans `C`, sortirait du f64 dès
//! 1e154 ; `s·A²` jamais.
//!
//! `A` et `B` portent la précision de la boucle (`N` : f64 ou double-double). Les
//! termes quadratiques valent au plus `θ` fois les linéaires : le f64 leur suffit.
//!
//! Les nœuds partent de l'indice 1, pas de 0 : `Z₀ = 0` rend le premier pas
//! purement quadratique, et chaque rebase y ramène. Alignés sur 0, ils
//! laisseraient refaire à pas comptés le début de la référence.

use num_complex::Complex64;
use rayon::prelude::*;

use crate::fractal::perturbation::dd::DoubleDouble as Dd;
use crate::fractal::perturbation::qd::{ComplexQd, Qd};

/// Coefficient linéaire d'un nœud.
pub(crate) trait Coef: Copy + Send + Sync {
    /// Plus court saut gardé : `2^FIRST` pas. En dessous, les pas directs en voies
    /// coûtent moins.
    const FIRST: usize;
    /// Ce que l'arrondi de la référence pèse à la sortie du saut : `Σ |Z|·|A|` des
    /// pas restants. Suivi seulement là où cet arrondi compte (quad-double).
    type Gain: Copy + Send + Sync;
    fn gain(two_z: f64) -> Self::Gain;
    fn chain(ay: f64, x: Self::Gain, y: Self::Gain) -> Self::Gain;
    const ONE: Self;
    fn mul(self, o: Self) -> Self;
    fn add(self, o: Self) -> Self;
    fn hi(self) -> Complex64;
}

impl Coef for Complex64 {
    const FIRST: usize = 5;
    type Gain = ();
    fn gain(_: f64) {}
    fn chain(_: f64, _: (), _: ()) {}
    const ONE: Self = Complex64::new(1.0, 0.0);
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn hi(self) -> Complex64 {
        self
    }
}

/// Complexe double-double.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cdd {
    pub re: Dd,
    pub im: Dd,
}

impl Coef for Cdd {
    const FIRST: usize = 3;
    type Gain = ();
    fn gain(_: f64) {}
    fn chain(_: f64, _: (), _: ()) {}
    const ONE: Self = Cdd { re: Dd { hi: 1.0, lo: 0.0 }, im: Dd::ZERO };
    fn mul(self, o: Self) -> Self {
        Cdd {
            re: self.re.mul(o.re).sub(self.im.mul(o.im)),
            im: self.re.mul(o.im).add(self.im.mul(o.re)),
        }
    }
    fn add(self, o: Self) -> Self {
        Cdd { re: self.re.add(o.re), im: self.im.add(o.im) }
    }
    fn hi(self) -> Complex64 {
        Complex64::new(self.re.hi, self.im.hi)
    }
}

impl Coef for ComplexQd {
    const FIRST: usize = 3;
    /// `|Z'| ≤ |Z|² + 2`, `|c| ≤ 2`.
    type Gain = f64;
    fn gain(two_z: f64) -> f64 {
        0.25 * two_z * two_z + 2.0
    }
    fn chain(ay: f64, x: f64, y: f64) -> f64 {
        ay * x + y
    }
    const ONE: Self = ComplexQd { re: Qd([1.0, 0.0, 0.0, 0.0]), im: Qd::ZERO };
    fn mul(self, o: Self) -> Self {
        ComplexQd::mul(self, o)
    }
    fn add(self, o: Self) -> Self {
        ComplexQd::add(self, o)
    }
    fn hi(self) -> Complex64 {
        ComplexQd::hi(self)
    }
}

/// `l` pas à partir de l'indice du nœud, valables pour `|δ|² < r2`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Step<N: Coef> {
    pub a: N,
    pub b: N,
    /// `s·C`, `s·D`, `s·E`.
    pub c: Complex64,
    pub d: Complex64,
    pub e: Complex64,
    /// Rayon : au carré pour δ, et en unités réduites.
    pub r2: f64,
    pub r: f64,
    pub l: u32,
    pub gain: N::Gain,
}

/// `|z|` sans débordement ; une racine dans le cas courant.
#[inline(always)]
pub(crate) fn abs(z: Complex64) -> f64 {
    let s = z.norm_sqr();
    if s >= f64::MIN_POSITIVE && s.is_finite() { s.sqrt() } else { z.re.hypot(z.im) }
}

impl<N: Coef> Step<N> {
    /// `P` et `Q` de `δ' = P·δ + Q·c` : partie quadratique à ajouter à `A` et à
    /// `B`. `w = δ/s`, `g = c/s`.
    #[inline(always)]
    pub fn bend(&self, w: Complex64, g: Complex64) -> (Complex64, Complex64) {
        (self.c * w + self.d * g, self.e * g)
    }
}

/// Ce qui borne les rayons.
#[derive(Clone, Copy)]
struct Rule {
    epsilon: f64,
    /// Plus grande part des termes quadratiques.
    theta: f64,
    /// Plus grand `|g|`.
    g: f64,
    s: f64,
}

impl Rule {
    /// Plus grand `|d|` où les termes quadratiques restent sous `θ` fois les
    /// linéaires.
    fn bent(&self, a: f64, b: f64, c: f64, d: f64, e: f64) -> f64 {
        let room = self.theta - self.g * (d / a + e / b);
        if c == 0.0 { f64::INFINITY } else { room * (a / c) }
    }

    fn close<N: Coef>(&self, mut n: Step<N>, r: f64) -> Step<N> {
        let fine = [n.c, n.d, n.e, n.a.hi(), n.b.hi()].iter().all(|z| z.is_finite());
        n.r = if r > 0.0 && fine { r } else { 0.0 };
        n.r2 = (n.r * self.s) * (n.r * self.s);
        n
    }

    fn single<N: Coef>(&self, two_z: N) -> Step<N> {
        let zero = Complex64::new(0.0, 0.0);
        let c = Complex64::new(self.s, 0.0);
        let n = Step { a: two_z, b: N::ONE, c, d: zero, e: zero, r2: 0.0, r: 0.0, l: 1, gain: N::gain(abs(two_z.hi())) };
        self.close(n, self.bent(abs(two_z.hi()), 1.0, self.s, 0.0, 0.0))
    }

    /// `y ∘ x`. Termes abandonnés, avec `u = L + q` la sortie de `x` (`L`
    /// linéaire, `q` quadratique, `|q| ≤ θ·|L|`) : `C_y·(2Lq + q²) + D_y·q·g`.
    fn merge<N: Coef>(&self, x: Step<N>, y: Step<N>) -> Step<N> {
        let (ax, bx, ay) = (x.a.hi(), x.b.hi(), y.a.hi());
        let a = y.a.mul(x.a);
        let b = y.a.mul(x.b).add(y.b);
        let c = ay * x.c + (y.c * ax) * ax;
        let d = ay * x.d + (y.c * ax) * bx * 2.0 + y.d * ax;
        let e = ay * x.e + (y.c * bx) * bx + y.d * bx + y.e;
        let n = Step { a, b, c, d, e, r2: 0.0, r: 0.0, l: x.l + y.l, gain: N::chain(abs(ay), x.gain, y.gain) };
        let (nax, nbx, nay) = (abs(ax), abs(bx), abs(ay));
        let (cx, dx, ex) = (abs(x.c), abs(x.d), abs(x.e));
        let (na, nb) = (abs(a.hi()), abs(b.hi()));
        // Sortie de `x` dans le rayon de `y`.
        let inside = (y.r * (1.0 - self.theta) - nbx * self.g) / nax;
        // Erreur relative à |A·d| + |B·g| : `p·d² + q·d + t ≤ ε`.
        let k = 2.0 * (1.0 + self.theta) * abs(y.c) / nay;
        let h = k * nbx / nax + abs(y.d) / (nay * nax);
        // `p ~ s²` sortirait du f64 sous 1e-154 : seule sa racine est formée.
        let p_root = cx.sqrt() * k.sqrt();
        let q = self.g * (cx * h + dx * k);
        let t = self.g * self.g * (dx * h + ex * k + ex * h * (na / nb));
        let room = self.epsilon - t;
        let exact = if room > 0.0 { 2.0 * room / (q + q.hypot(2.0 * p_root * room.sqrt())) } else { 0.0 };
        let bent = self.bent(na, nb, abs(c), abs(d), abs(e));
        let r = x.r.min(inside).min(exact).min(bent);
        // (Un NaN n'est jamais retenu par `min`.)
        let sound = !(inside.is_nan() || exact.is_nan() || bent.is_nan());
        self.close(n, if sound { r } else { 0.0 })
    }
}

/// Nœuds par niveau : `levels[k][j]` part de l'indice `1 + j·2^(first + k)` et fait
/// `2^(first + k)` pas.
pub(crate) struct Pyramid<S> {
    levels: Vec<Vec<S>>,
    first: usize,
}

impl<S: Send + Sync> Pyramid<S> {
    /// `single(i)` : le pas d'indice `i`, pour `1 ≤ i < len − 1`.
    pub fn build(
        len: usize,
        first: usize,
        single: impl Fn(usize) -> S + Sync,
        merge: impl Fn(&S, &S) -> S + Sync,
    ) -> Self {
        fn node<S>(single: &impl Fn(usize) -> S, merge: &impl Fn(&S, &S) -> S, from: usize, level: usize) -> S {
            if level == 0 {
                return single(from);
            }
            let x = node(single, merge, from, level - 1);
            merge(&x, &node(single, merge, from + (1 << (level - 1)), level - 1))
        }
        let mut levels: Vec<Vec<S>> = vec![(0..len.saturating_sub(2) >> first)
            .into_par_iter()
            .with_min_len(64)
            .map(|j| node(&single, &merge, 1 + (j << first), first))
            .collect()];
        while levels.last().is_some_and(|l| l.len() > 1) {
            let below = &levels[levels.len() - 1];
            let next = below.par_chunks_exact(2).with_min_len(512).map(|p| merge(&p[0], &p[1])).collect();
            levels.push(next);
        }
        Pyramid { levels, first }
    }

    /// Un nœud commence-t-il à l'indice `m` ?
    #[inline(always)]
    pub fn aligned(&self, m: usize) -> bool {
        m != 0 && (m - 1) & ((1 << self.first) - 1) == 0
    }

    /// Le plus long saut permis à l'indice `m`.
    #[inline(always)]
    pub fn lookup(&self, m: usize, fits: impl Fn(&S) -> bool) -> Option<&S> {
        if !self.aligned(m) {
            return None;
        }
        let at = m - 1;
        let top = (at.trailing_zeros() as usize - self.first).min(self.levels.len() - 1);
        (0..=top).rev().filter_map(|k| self.levels[k].get(at >> (k + self.first))).find(|n| fits(n))
    }

    /// `f(indice, nœud)` pour chaque nœud.
    pub fn for_each(&self, mut f: impl FnMut(usize, &S)) {
        for (k, nodes) in self.levels.iter().enumerate() {
            nodes.iter().enumerate().for_each(|(j, n)| f(1 + (j << (k + self.first)), n));
        }
    }
}

/// Table du second ordre, coefficients linéaires `N`.
pub(crate) struct QuadTable<N: Coef> {
    steps: Pyramid<Step<N>>,
    pub epsilon: f64,
    /// `1/s`.
    pub up: f64,
}

/// Part des termes quadratiques au-delà de laquelle un saut n'est plus « presque
/// linéaire » (2⁻²⁰) : le traqueur majore `|A|` d'autant.
pub(crate) const WIDEST: f64 = 9.5367431640625e-7;

impl<N: Coef> QuadTable<N> {
    /// `two_z(i)` = `2·Z[i]`, pour `i < len`. `c_max` : plus grand `|c|`. `None`
    /// si l'échelle sort du f64.
    pub fn build(len: usize, two_z: impl Fn(usize) -> N + Sync, c_max: f64, epsilon: f64) -> Option<Self> {
        if !(1e-290..1e3).contains(&c_max) {
            return None;
        }
        let s = c_max.log2().floor().exp2();
        // La part quadratique, en f64, ne doit pas peser plus que ε.
        let theta = (epsilon / (8.0 * f64::EPSILON)).clamp(4.0 * epsilon, WIDEST);
        let rule = Rule { epsilon, theta, g: c_max / s, s };
        let steps = Pyramid::build(len, N::FIRST, |i| rule.single(two_z(i)), |x, y| rule.merge(*x, *y));
        Some(QuadTable { steps, epsilon, up: 1.0 / s })
    }

    #[inline(always)]
    pub fn aligned(&self, m: usize) -> bool {
        self.steps.aligned(m)
    }

    #[inline(always)]
    pub fn lookup(&self, m: usize, fits: impl Fn(&Step<N>) -> bool) -> Option<&Step<N>> {
        self.steps.lookup(m, fits)
    }

    /// `f(indice, r²)` pour chaque nœud.
    pub fn for_each_radius(&self, mut f: impl FnMut(usize, f64)) {
        self.steps.for_each(|m, n| f(m, n.r2));
    }
}

#[cfg(test)]
#[path = "bla_quad_tests.rs"]
mod tests;
