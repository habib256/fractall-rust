//! Tronc commun : des pixels voisins menés d'un bloc tant qu'ils se ressemblent.
//!
//! En vue profonde, deux pixels voisins restent à une distance infime l'un de l'autre
//! pendant presque toute leur orbite. L'écart `δ` d'un groupe se suit donc comme UN
//! polynôme de la position `u` dans le groupe (`|u| ≤ 1`), par les mêmes pas directs
//! et les mêmes sauts que les pixels. Quand ses termes de degré supérieur à
//! [`DEGREE`] cessent d'être négligeables, le groupe se coupe en quatre ; sous
//! [`FEW`] pixels, chacun reprend seul, là où le tronc s'arrête.
//!
//! Borne d'erreur : celle des pixels (`ShadowTracker`), plus tout terme abandonné. Un
//! pas multiplie l'erreur par `2|w|·|1 + x(u)|`, `w` au centre : prendre partout le
//! pire `u` gonflerait la borne sans fin sur une orbite lente. Le groupe retient donc
//! `s = Σ x`, un polynôme lui aussi, et l'erreur en `u` vaut au plus
//! `err·exp(Re s(u))` : chaque pixel retrouve sa propre pente à la sortie.
//!
//! Le choix des rebases est celui du centre : n'importe lequel est juste, seule la
//! borne en dépend.

use num_complex::Complex64;

use super::bla_quad::steepness;
use super::bla_quad_exp::Cx;
use super::reliability::{GAMMA, U};
use crate::fractal::perturbation::types::{pow2i, FloatExp};

/// Coefficients d'un polynôme.
const N: usize = 16;
/// Son degré.
const DEGREE: usize = N - 1;
/// Groupe trop petit pour être suivi ou coupé.
const FEW: usize = 16;
/// Arrondis d'une somme de `N` produits, en `γ`.
const SUMS: f64 = (N / 4 + 1) as f64;
/// Part du rayon d'évasion que le groupe ne dépasse pas.
const INSIDE: f64 = 0.99;
/// Plus grand écart relatif des pentes d'un groupe, d'un pas à l'autre.
const WIDE: f64 = 0.3;
/// Coefficient négligé devant la taille du polynôme (2⁻⁵⁹ ; compté dans la borne).
const FAINT: f64 = U / 64.0;

type C = Complex64;
const ZERO: C = C::new(0.0, 0.0);

/// Un saut, en vraies unités : `δ' = A·δ + B·c + C·δ² + D·δc + E·c² + A·r·(h₃t³ + …)`,
/// `t = δ/r`.
pub(super) struct Hop {
    pub a: Cx,
    pub b: Cx,
    pub c: Cx,
    pub d: Cx,
    pub e: Cx,
    pub r: FloatExp,
    /// `h₂ … h₅` (`h₂` ignoré : il se déduit de `C`).
    pub high: [C; 4],
    pub l: u32,
}

/// Référence et sauts d'une frame.
pub(super) trait Path {
    fn len(&self) -> usize;
    fn z(&self, m: usize) -> Cx;
    fn atom_truncated(&self) -> bool;
    fn max(&self) -> u32;
    fn bailout(&self) -> f64;
    fn epsilon(&self) -> f64;
    /// Plus long saut de l'indice `m` : au plus `room` pas, niveau sous `cap`, rayon
    /// au-dessus de `need`. Et son niveau.
    fn hop(&self, m: usize, room: usize, cap: u32, need: FloatExp) -> Option<(Hop, u32)>;
}

/// Là où un pixel reprend seul : `δ` et sa borne dans le cadre `2^e`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Start {
    pub idx: usize,
    pub n: u32,
    pub m: usize,
    pub delta: C,
    pub err: f64,
    pub e: i32,
}

/// `|re| + |im|`.
#[inline(always)]
fn l1(z: C) -> f64 {
    z.re.abs() + z.im.abs()
}

/// `|z|`, pour des nombres voisins de 1.
#[inline(always)]
fn abs(z: C) -> f64 {
    z.norm_sqr().sqrt()
}

/// `Σ a_k·u^k`, `k ≤ deg` ; les coefficients suivants sont nuls.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
struct Poly {
    re: [f64; N],
    im: [f64; N],
    deg: usize,
}

impl Poly {
    const ZERO: Poly = Poly { re: [0.0; N], im: [0.0; N], deg: 0 };

    #[inline(always)]
    fn at(&self, k: usize) -> C {
        C::new(self.re[k], self.im[k])
    }

    #[inline(always)]
    fn set(&mut self, k: usize, z: C) {
        (self.re[k], self.im[k]) = (z.re, z.im);
    }

    #[inline(always)]
    fn sizes(&self) -> [f64; N] {
        let mut out = [0.0; N];
        for k in 0..N {
            out[k] = self.re[k].abs() + self.im[k].abs();
        }
        out
    }

    /// Majorant de ce que les termes en `u` ajoutent.
    #[inline(always)]
    fn tail(&self) -> f64 {
        let l = self.sizes();
        (1..N / 2).fold(0.0, |s, k| s + l[k]) + (N / 2..N).fold(0.0, |s, k| s + l[k])
    }

    #[inline(always)]
    fn scale(&mut self, f: f64) {
        for k in 0..N {
            self.re[k] *= f;
            self.im[k] *= f;
        }
    }

    /// `x·self + y·o`.
    #[inline(always)]
    fn mix(&self, x: C, o: &Poly, y: C) -> Poly {
        let mut out = Poly { deg: self.deg.max(o.deg), ..Poly::ZERO };
        for k in 0..N {
            let (a, b, c, d) = (self.re[k], self.im[k], o.re[k], o.im[k]);
            out.re[k] = (x.re * a - x.im * b) + (y.re * c - y.im * d);
            out.im[k] = (x.re * b + x.im * a) + (y.re * d + y.im * c);
        }
        out
    }

    /// `self·o` au degré [`DEGREE`], et un majorant de ce qui le dépasse.
    #[inline(always)]
    fn mul(&self, o: &Poly) -> (Poly, f64) {
        // `o` derrière `N` zéros : chaque ligne du produit en lit `N` de front.
        let (mut r, mut i) = ([0.0; 2 * N], [0.0; 2 * N]);
        r[N..].copy_from_slice(&o.re);
        i[N..].copy_from_slice(&o.im);
        let mut out = Poly { deg: (self.deg + o.deg).min(DEGREE), ..Poly::ZERO };
        for j in 0..=self.deg.min(DEGREE) {
            let (a, b) = (self.re[j], self.im[j]);
            let r: &[f64; N] = r[N - j..].first_chunk().unwrap();
            let i: &[f64; N] = i[N - j..].first_chunk().unwrap();
            for k in 0..N {
                out.re[k] += a * r[k] - b * i[k];
                out.im[k] += a * i[k] + b * r[k];
            }
        }
        (out, self.beyond(o))
    }

    /// [`Self::mul`] par lui-même : chaque paire une fois.
    #[inline(always)]
    fn square(&self) -> (Poly, f64) {
        // Lignes lues et écrites par quatre, zéros compris.
        let (mut r, mut i) = ([0.0; N + 4], [0.0; N + 4]);
        r[..N].copy_from_slice(&self.re);
        i[..N].copy_from_slice(&self.im);
        let (mut u, mut v) = ([0.0; N + 4], [0.0; N + 4]);
        for j in 0..=self.deg.min(DEGREE / 2) {
            let (a, b) = (r[j], i[j]);
            (u[2 * j], v[2 * j]) = (u[2 * j] + (a * a - b * b), v[2 * j] + 2.0 * (a * b));
            let (a, b) = (2.0 * a, 2.0 * b);
            let last = self.deg.min(DEGREE - j);
            let mut k = j + 1;
            while k <= last {
                let (x, y): (&[f64; 4], &[f64; 4]) = (r[k..].first_chunk().unwrap(), i[k..].first_chunk().unwrap());
                let p: &mut [f64; 4] = u[j + k..].first_chunk_mut().unwrap();
                for l in 0..4 {
                    p[l] += a * x[l] - b * y[l];
                }
                let q: &mut [f64; 4] = v[j + k..].first_chunk_mut().unwrap();
                for l in 0..4 {
                    q[l] += a * y[l] + b * x[l];
                }
                k += 4;
            }
        }
        let mut out = Poly { deg: (2 * self.deg).min(DEGREE), ..Poly::ZERO };
        out.re.copy_from_slice(&u[..N]);
        out.im.copy_from_slice(&v[..N]);
        (out, self.beyond(self))
    }

    /// Majorant des termes de `self·o` au-delà du degré [`DEGREE`].
    #[inline(always)]
    fn beyond(&self, o: &Poly) -> f64 {
        if self.deg + o.deg <= DEGREE {
            return 0.0;
        }
        let (x, y) = (self.sizes(), o.sizes());
        let (mut above, mut cut) = (0.0, 0.0);
        for j in 1..N {
            above += y[N - j];
            cut += x[j] * above;
        }
        cut
    }

    /// Oublie les derniers coefficients sous `floor` ; rend leur somme.
    #[inline(always)]
    fn trim(&mut self, floor: f64) -> f64 {
        let mut lost = 0.0;
        while self.deg > 0 {
            let size = l1(self.at(self.deg));
            if size > floor {
                break;
            }
            lost += size;
            self.set(self.deg, ZERO);
            self.deg -= 1;
        }
        lost
    }
}

/// Position d'un groupe : `c = 2^e·(at + size·u)`.
#[derive(Clone, Copy)]
struct Place {
    at: C,
    size: f64,
    e: i32,
}

/// Groupe de pixels : `δ = 2^e·a(u)` à `2^e·err·exp(Re s(u))` près.
#[derive(Clone, Copy)]
struct Trunk {
    a: Poly,
    e: i32,
    err: f64,
    n: u32,
    m: usize,
    /// `|a₀|`, et un majorant du reste.
    a0: f64,
    t: f64,
    /// Pente cumulée, relative au centre ; coefficient constant nul.
    s: Poly,
    /// Majorant de `exp|s(u)|`.
    grow: f64,
}

#[derive(PartialEq, Eq)]
enum Halt {
    /// Le polynôme ne suffit plus.
    Split,
    /// Rien à gagner à couper : fin de l'orbite, de la référence, borne emballée.
    Leave,
}

impl Trunk {
    /// Un pas multiplie l'erreur par `|1 + x(u)|`, `x = y·a + z·u` sans son terme
    /// constant, `|x| ≤ most`. Rend le facteur au centre et un majorant de
    /// `exp(−Re x)`.
    #[inline(always)]
    fn lean(&mut self, a: &Poly, y: C, z: C, most: f64) -> (f64, f64) {
        if !(most <= WIDE) {
            // Trop ample pour le logarithme : au pire, sans rien retenir.
            return (1.0 + most, 1.0);
        }
        for k in 1..N {
            self.s.re[k] += y.re * a.re[k] - y.im * a.im[k];
            self.s.im[k] += y.re * a.im[k] + y.im * a.re[k];
        }
        self.s.set(1, self.s.at(1) + z);
        let t = self.s.tail();
        // `e^t ≤ (1 + t/4 + t²/16)⁴` jusqu'à 7 ; `t ≤ 4` avant ce pas (cf. `absorb`).
        let q = 1.0 + t * 0.25 * (1.0 + t * 0.25);
        self.grow = (q * q) * (q * q);
        // `|1 + x| ≤ exp(Re x)·(1 + 0,67·|x|²)` pour `|x| ≤ 0,3`.
        (1.0 + 0.67 * most * most, 1.0 + 1.2 * most)
    }

    /// Remet `s` à zéro, au pire, avant qu'il ne sorte du domaine de `grow`.
    #[inline(always)]
    fn absorb(&mut self) {
        if !(self.grow < 81.0) {
            self.err *= self.grow * (1.0 + 1e-9);
            (self.s, self.grow) = (Poly::ZERO, 1.0);
        }
    }

    /// Plus grande erreur du groupe.
    #[inline(always)]
    fn worst(&self) -> f64 {
        self.err * self.grow
    }

    /// Après un changement de `a` : ses tailles, son degré utile, son cadre.
    #[inline(always)]
    fn settle(&mut self) {
        let t = self.a.tail();
        self.err += self.a.trim(FAINT * (l1(self.a.at(0)) + t)) * self.grow;
        (self.a0, self.t) = (abs(self.a.at(0)), t);
        let top = self.a0 + t;
        if (1e-3..1e3).contains(&top) || !(top > 0.0 && top.is_finite()) {
            return;
        }
        let k = ((top.to_bits() >> 52) as i32 - 1023).clamp(-1000, 1000);
        let f = pow2i(-k);
        self.a.scale(f);
        self.err *= f;
        self.e += k;
        (self.a0, self.t) = (abs(self.a.at(0)), t * f);
    }

    /// `Z + a₀` : `(w, k)`, `w·2^k`.
    #[inline(always)]
    fn full(&self, z: Cx) -> (C, i32) {
        let k = z.e.max(self.e);
        (z.m * pow2i(z.e - k) + self.a.at(0) * pow2i(self.e - k), k)
    }

    /// Pas direct. Rien ne change s'il est refusé.
    #[inline(always)]
    fn step(&mut self, c: &Place, p: &impl Path) -> Result<(), Halt> {
        let len = p.len();
        if self.m + 2 >= len && !p.atom_truncated() {
            return Err(Halt::Leave);
        }
        let (z, e) = (p.z(self.m), self.e);
        let (ez, es) = (z.e + 1 + e, 2 * e);
        let top = ez.max(es).max(c.e);
        let (f1, f2, f3) = (pow2i(ez - top), pow2i(es - top), pow2i(c.e - top));
        let (square, cut) = self.a.square();
        let (a0, t) = (self.a0, self.t);
        // Arrondis : un produit et deux sommes par coefficient ; [`SUMS`]
        // pour ceux du carré.
        let moved = abs(z.m) * f1 * (a0 + t) + f2 * (a0 * a0 + SUMS * t * (2.0 * a0 + t)) + f3 * (abs(c.at) + c.size);
        if !(cut * f2 <= U * moved) {
            return Err(Halt::Split);
        }
        let (w, k) = self.full(z);
        let (near, f) = (abs(w), pow2i(e - k));
        // Pentes trop différentes : la borne commune serait creuse.
        if !(t * f <= WIDE * near) {
            return Err(Halt::Split);
        }
        let y = w.conj() * (f / (near * near));
        let mut next = *self;
        let (more, back) = next.lean(&self.a, y, ZERO, t * f / near);
        // (Départ : `w` nul, rien à amplifier.)
        let reach = if near > 0.0 { near * more } else { 0.0 };
        let own = self.err * 2.0 * reach * pow2i(k + e - top);
        let worst = self.worst();
        let local = GAMMA * moved + cut * f2;
        next.err = (own + worst * worst * f2 * back + local * next.grow) * (1.0 + 1e-14);
        next.absorb();
        next.a = self.a.mix(z.m * f1, &square, C::new(f2, 0.0));
        next.a.set(0, next.a.at(0) + c.at * f3);
        next.a.set(1, next.a.at(1) + c.size * f3);
        next.a.deg = next.a.deg.max(1);
        (next.e, next.n, next.m) = (top, self.n + 1, self.m + 1);
        next.settle();
        let z = p.z(next.m);
        let (w, k) = next.full(z);
        let (near, f) = (abs(w), pow2i(next.e - k));
        if k > 60 || !((near + (next.t + next.worst()) * f) * pow2i(k) < INSIDE * p.bailout()) {
            return Err(Halt::Split);
        }
        if next.m + 1 >= len || near < next.a0 * f {
            next.a.scale(f);
            next.a.set(0, w);
            next.err = next.err * f + U * (l1(z.m) * pow2i(z.e - k) + l1(w)) * next.grow;
            (next.e, next.m) = (k, 0);
            next.settle();
        }
        *self = next;
        Ok(())
    }

    /// Saut. `Ok(false)` : aucun ne convient, il faut un pas direct.
    #[inline(always)]
    fn jump(&mut self, c: &Place, p: &impl Path) -> Result<bool, Halt> {
        let (a0, t, e) = (self.a0, self.t, self.e);
        let (size, worst) = (a0 + t, self.worst());
        let need = FloatExp::new(size.max(2.0 * worst) * (1.0 + 1e-12), e);
        let last = p.len() - 1 - p.atom_truncated() as usize;
        let room = last.saturating_sub(self.m).min((p.max() - self.n) as usize);
        let mut cap = u32::MAX;
        while let Some((h, level)) = p.hop(self.m, room, cap, need) {
            cap = level;
            let turn = pow2i(e - h.r.exponent) / h.r.mantissa;
            let inv = C::new(1.0, 0.0) / h.a.m;
            let h2 = h.c.m * inv * (h.r.mantissa * pow2i(h.c.e + h.r.exponent - h.a.e));
            let lean = h.d.m * inv * pow2i(h.d.e + c.e - h.a.e);
            // `bow = h₂t + h₃t² + …`, puis les termes en `δc`.
            let mut unit = self.a;
            unit.scale(turn);
            let high = [h2, h.high[1], h.high[2], h.high[3]];
            let least = high.iter().rposition(|h| *h != ZERO).map_or(0, |k| k + 1);
            let (mut bow, mut lost) = (Poly::ZERO, 0.0);
            for h in high[..least].iter().rev() {
                bow.set(0, bow.at(0) + h);
                let (next, cut) = unit.mul(&bow);
                lost = lost * (size * turn) + cut;
                bow = next;
            }
            bow.set(0, bow.at(0) + lean * c.at);
            bow.set(1, bow.at(1) + lean * c.size);
            bow.deg = bow.deg.max(1);
            lost += bow.trim(FAINT);
            let (bent, cut) = bow.mul(&self.a);
            let lost = cut + lost * size;
            let tilt = h.e.m / h.b.m * pow2i(h.e.e + c.e - h.b.e);
            let (ea, eb) = (h.a.e + e, h.b.e + c.e);
            let top = ea.max(eb);
            let (fa, fb) = (pow2i(ea - top), pow2i(eb - top));
            let (na, nb) = (abs(h.a.m) * fa, abs(h.b.m) * fb);
            // (La part quadratique vaut au plus 2⁻⁹ de la linéaire.)
            let moved = 1.01 * (na * size + nb * (abs(c.at) + c.size));
            let trust = p.epsilon() * h.l as f64;
            if !(na * lost <= 0.25 * trust * moved) {
                return Err(Halt::Split);
            }
            // `∂δ'/∂δ` : le degré 2 suit `u`, la suite est majorée.
            let main = 1.0 + h2 * unit.at(0) * 2.0 + lean * c.at;
            let (near, far) = (abs(main), (size + worst) * turn);
            let over = main.conj() / (near * near);
            let most = (2.0 * abs(h2) * t * turn + abs(lean) * c.size) / near;
            let mut next = *self;
            let (more, back) = next.lean(&unit, h2 * 2.0 * over, lean * over * c.size, most);
            let rest = 2.0 * abs(h2) * worst * turn + steepness(&high) * far * far;
            let slope = (near * more + rest * back) * (1.0 + 1e-13);
            let local = (trust + 2.0 * GAMMA) * moved + na * lost;
            next.err = slope * self.err * na + local * next.grow;
            next.absorb();
            let (ma, mb) = (h.a.m * fa, h.b.m * fb);
            next.a = self.a.mix(ma, &bent, ma);
            let side = mb * tilt;
            next.a.set(0, next.a.at(0) + (mb + side * c.at) * c.at);
            next.a.set(1, next.a.at(1) + (mb + side * c.at * 2.0) * c.size);
            next.a.set(2, next.a.at(2) + side * (c.size * c.size));
            next.a.deg = next.a.deg.max(2);
            (next.e, next.n, next.m) = (top, self.n + h.l, self.m + h.l as usize);
            next.settle();
            let (w, k) = next.full(p.z(next.m));
            let far = (abs(w) + (next.t + next.worst()) * pow2i(next.e - k)) * pow2i(k.min(1000));
            if far < INSIDE * p.bailout() {
                *self = next;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Avance le groupe aussi loin que possible.
    #[inline(always)]
    fn grow(&mut self, c: &Place, p: &impl Path) -> Halt {
        loop {
            // (Une borne qui dépasse `δ` de loin ne sera pas garantie : autant laisser
            // chaque pixel finir.)
            if self.n >= p.max() || !(self.worst() < 1e60) || self.e > 60 {
                return Halt::Leave;
            }
            match self.jump(c, p) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(h) => return h,
            }
            if let Err(h) = self.step(c, p) {
                return h;
            }
        }
    }

    /// Le même groupe vu de `to`, une partie de `from`.
    fn narrow(&self, from: &Place, to: &Place) -> Trunk {
        let (s, q) = ((to.at - from.at) / from.size, to.size / from.size);
        let shift = |mut a: Poly| {
            for i in 0..DEGREE {
                for j in (i..DEGREE).rev() {
                    a.set(j, a.at(j) + s * a.at(j + 1));
                }
            }
            let mut f = 1.0;
            for k in 1..N {
                f *= q;
                a.set(k, a.at(k) * f);
            }
            a
        };
        let mut t = Trunk { a: shift(self.a), s: shift(self.s), ..*self };
        t.err *= t.s.at(0).re.exp() * (1.0 + 1e-9);
        t.s.set(0, ZERO);
        let wide = t.s.tail();
        t.grow = wide.exp() * (1.0 + 1e-9);
        t.absorb();
        // Chaque coefficient passe par `DEGREE` produits et sommes au plus, et la
        // place elle-même est arrondie.
        let wide = s.norm() + q;
        let mass = self.a.sizes()[1..].iter().rev().fold(0.0, |m, a| (m + a) * wide);
        t.err += (U * l1(self.a.at(0)) + N as f64 * GAMMA * mass) * t.grow;
        t.settle();
        t
    }

    /// `δ` et sa borne en `u` (`|u| ≤ 1`).
    fn at(&self, u: C) -> (C, f64) {
        let sum = |a: &Poly| (1..N).rev().fold(ZERO, |s, k| (s + a.at(k)) * u);
        let err = self.err * sum(&self.s).re.exp() * (1.0 + 1e-9);
        (self.a.at(0) + sum(&self.a), err + U * l1(self.a.at(0)) + N as f64 * GAMMA * self.t)
    }
}

/// Plus petit disque simple couvrant les pixels `who`.
fn cover(c: &[C], who: &[u32], e: i32) -> Place {
    let far = f64::INFINITY;
    let (mut lo, mut hi) = (C::new(far, far), C::new(-far, -far));
    for p in who.iter().map(|&k| c[k as usize]) {
        lo = C::new(lo.re.min(p.re), lo.im.min(p.im));
        hi = C::new(hi.re.max(p.re), hi.im.max(p.im));
    }
    // La coupe utilise « > ». Entre deux flottants consécutifs, un milieu
    // arrondi au plus grand renverrait tout le groupe dans le même quart.
    let mid = |a: f64, b: f64| {
        let m = (a + b) * 0.5;
        if m >= b { a } else { m }
    };
    let at = C::new(mid(lo.re, hi.re), mid(lo.im, hi.im));
    let size = who.iter().fold(0.0f64, |s, &k| s.max((c[k as usize] - at).norm()));
    Place { at, size: size * (1.0 + 1e-12), e }
}

/// Côté d'un pavé, en pixels : la plus grande tuile. Une tuile plus petite n'en suit
/// que sa branche.
const SIDE: usize = 64;

/// Pavé de l'image, suivi d'un tronc. Il contient TOUS ses pixels, demandés ou non : le
/// résultat d'un pixel ne dépend ni des autres pixels demandés, ni des tuiles.
pub(crate) struct Block<P> {
    pub dcs: Vec<P>,
    /// `(rang dans dcs, rang du pixel dans la demande)`.
    pub wanted: Vec<(u32, u32)>,
}

/// Pavés des pixels `cells` d'une image `size`.
pub(crate) fn blocks<P>(
    cells: impl Iterator<Item = (usize, usize)>,
    size: (usize, usize),
    dc_at: impl Fn(usize, usize) -> P,
) -> Vec<Block<P>> {
    let mut at: std::collections::BTreeMap<(usize, usize), Vec<(u32, u32)>> = Default::default();
    for (k, (i, j)) in cells.enumerate() {
        let wide = SIDE.min(size.0 - i / SIDE * SIDE);
        at.entry((j / SIDE, i / SIDE)).or_default().push(((j % SIDE * wide + i % SIDE) as u32, k as u32));
    }
    at.into_iter()
        .map(|((y, x), wanted)| {
            let (x, y) = (x * SIDE, y * SIDE);
            let (to_x, to_y) = ((x + SIDE).min(size.0), (y + SIDE).min(size.1));
            let dcs = (y..to_y).flat_map(|j| (x..to_x).map(move |i| (i, j))).map(|(i, j)| dc_at(i, j)).collect();
            Block { dcs, wanted }
        })
        .collect()
}

/// Suit les pixels `c·2^e` d'un pavé, et ajoute à `out` le départ de ceux qui sont
/// demandés. `None` : annulé.
pub(super) fn starts(
    p: &impl Path,
    c: &[C],
    e: i32,
    wanted: &[(u32, u32)],
    out: &mut Vec<Start>,
    cancelled: impl Fn() -> bool,
) -> Option<()> {
    #[cfg(target_arch = "x86_64")]
    if cfg!(all(target_feature = "avx2", target_feature = "fma")) || crate::fractal::eft::avx2_fma_dispatch() {
        // SAFETY : `avx2` et `fma` à la compilation, ou détectés.
        return unsafe { starts_avx2(p, c, e, wanted, out, cancelled) };
    }
    follow(p, c, e, wanted, out, cancelled)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn starts_avx2(
    p: &impl Path,
    c: &[C],
    e: i32,
    wanted: &[(u32, u32)],
    out: &mut Vec<Start>,
    cancelled: impl Fn() -> bool,
) -> Option<()> {
    follow(p, c, e, wanted, out, cancelled)
}

#[inline(always)]
fn follow(
    p: &impl Path,
    c: &[C],
    e: i32,
    wanted: &[(u32, u32)],
    out: &mut Vec<Start>,
    cancelled: impl Fn() -> bool,
) -> Option<()> {
    const NOBODY: u32 = u32::MAX;
    let mut slot = vec![NOBODY; c.len()];
    wanted.iter().for_each(|&(at, idx)| slot[at as usize] = idx);
    let mut who: Vec<u32> = (0..c.len() as u32).collect();
    let root = Trunk { a: Poly::ZERO, e, err: 0.0, n: 0, m: 0, a0: 0.0, t: 0.0, s: Poly::ZERO, grow: 1.0 };
    let mut stack = vec![(0, c.len(), cover(c, &who, e), root)];
    while let Some((from, to, place, mut t)) = stack.pop() {
        if cancelled() {
            return None;
        }
        let group = &mut who[from..to];
        if group.iter().all(|&k| slot[k as usize] == NOBODY) {
            continue;
        }
        let small = group.len() <= FEW || !(place.size > 0.0);
        if small || t.grow(&place, p) == Halt::Leave {
            for &k in group.iter().filter(|&&k| slot[k as usize] != NOBODY) {
                let u = if place.size > 0.0 { (c[k as usize] - place.at) / place.size } else { ZERO };
                let (delta, err) = t.at(u);
                out.push(Start { idx: slot[k as usize] as usize, n: t.n, m: t.m, delta, err, e: t.e });
            }
            continue;
        }
        // Quatre quarts.
        let right = |k: &u32| c[*k as usize].re > place.at.re;
        let above = |k: &u32| c[*k as usize].im > place.at.im;
        group.sort_unstable_by_key(|k| (above(k), right(k), *k));
        let mut a = from;
        for part in group.chunk_by(|x, y| (above(x), right(x)) == (above(y), right(y))) {
            let small = cover(c, part, e);
            stack.push((a, a + part.len(), small, t.narrow(&place, &small)));
            a += part.len();
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_coordinates_can_still_split() {
        let lo = 1.0 + f64::EPSILON;
        let hi = lo + f64::EPSILON;
        assert_eq!((lo + hi) * 0.5, hi);
        let c = [C::new(lo, -hi), C::new(hi, -lo)];
        let place = cover(&c, &[0, 1], 0);
        assert!(lo <= place.at.re && place.at.re < hi);
        assert!(-hi <= place.at.im && place.at.im < -lo);
    }

    fn sample(seed: u64, deg: usize) -> Poly {
        let mut x = seed;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 12) as f64 / (1u64 << 52) as f64 - 0.5
        };
        let mut a = Poly { deg, ..Poly::ZERO };
        (0..=deg).for_each(|k| a.set(k, C::new(next(), next())));
        a
    }

    /// Le carré est le produit par soi-même, à tout degré.
    #[test]
    fn square_is_the_product() {
        for deg in 0..N {
            let a = sample(7 + deg as u64, deg);
            let ((x, cut), (y, same)) = (a.square(), a.mul(&a));
            assert!(x.deg == y.deg && cut == same && (cut > 0.0) == (2 * deg > DEGREE));
            for k in 0..N {
                assert!((x.at(k) - y.at(k)).norm() < 1e-14, "degré {deg}, terme {k}");
            }
        }
    }
}
