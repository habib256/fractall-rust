//! Noyaux de [`scalar_batch`](super) : un pas de chaque type sur `L` voies.
//! Chaque `step` recopie, opération par opération, la boucle scalaire citée ;
//! les démonstrations des bornes d'erreur sont là-bas.

use num_complex::Complex64;

use super::{cmp, run, select, Kernel, M, St};
use crate::fractal::bytecode::direct_simd::V;
use crate::fractal::{FractalParams, FractalType};
use crate::render::scalar_newton as nw;
use crate::render::scalar_phoenix as ph;
use crate::render::scalar_pickover::{undetermined, LOST};
use crate::render::scalar_reliability::{
    self as sr, E_MAX, E_MAX_NL, MB_FLOOR, SIN_FLOOR, SPLIT_X, SPLIT_Y, U64,
};

#[inline(always)]
fn lt<const L: usize>(a: V<L>, b: V<L>) -> M<L> {
    cmp(a, b, |a, b| a < b)
}
#[inline(always)]
fn le<const L: usize>(a: V<L>, b: V<L>) -> M<L> {
    cmp(a, b, |a, b| a <= b)
}
/// `v` scalaire diffusé.
#[inline(always)]
fn k<const L: usize>(v: f64) -> V<L> {
    V::splat(v)
}
#[inline(always)]
fn div<const L: usize>(a: V<L>, b: V<L>) -> V<L> {
    a.zip(b, |a, b| a / b)
}
/// `(ar + i·ai)²` comme `Complex::mul` : les deux produits croisés sont le
/// même flottant, leur somme son double exact.
#[inline(always)]
fn csqr<const L: usize>(ar: V<L>, ai: V<L>) -> (V<L>, V<L>) {
    let t = ar * ai;
    (ar * ar - ai * ai, t + t)
}
#[inline(always)]
fn norm2<const L: usize>(a: V<L>, b: V<L>) -> V<L> {
    a * a + b * b
}
/// `scalar_reliability::sq_bound_unreliable`.
#[inline(always)]
fn sq_unreliable<const L: usize>(n2: V<L>, b2: f64, two_r_emax_sq: f64, g: V<L>) -> M<L> {
    let d = n2 - k(b2);
    le(d * d, g * k(two_r_emax_sq)).or(lt(g, k(E_MAX_NL * E_MAX_NL)).not())
}

/// Constantes communes aux types suivis.
#[derive(Clone, Copy)]
struct Ctx<'a> {
    p: &'a FractalParams,
    b2: f64,
    two_r_emax_sq: f64,
}

impl Ctx<'_> {
    /// `z₀`, son erreur, et la sortie au pas 0 déterminée ou non (`start` :
    /// la boucle scalaire fait-elle ce test ?).
    #[inline(always)]
    fn start<const L: usize>(&self, s: &mut St<L>, l: usize, z: Complex64, e: f64, start: bool) {
        s.zr.0[l] = z.re;
        s.zi.0[l] = z.im;
        s.n2.0[l] = z.norm_sqr();
        s.e.0[l] = e;
        if start && sr::start_undetermined(z.norm_sqr(), e, self.p.bailout) {
            s.bad.0[l] = !0;
        }
    }
    #[inline(always)]
    fn stop<const L: usize>(&self, n2: V<L>) -> M<L> {
        lt(n2, k(self.b2)).not()
    }
    fn tracked(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        sr::iterate_tracked_at(self.p, c, extra)
    }
}

/// `scalar_reliability::magnet_f64`. `p` = `s−1`, `s−2` (réels), `Im s`, et
/// les erreurs des deux constantes.
#[derive(Clone, Copy)]
struct Magnet<'a>(Ctx<'a>, bool);

impl<const L: usize> Kernel<L> for Magnet<'_> {
    const EACH: bool = true;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64) {
        let err = sr::pixel_error(self.0.p, c) + extra;
        let (z0, seed, e0, e_s) = if self.1 {
            (c, self.0.p.seed, err, 0.0)
        } else {
            (Complex64::new(0.0, 0.0), c, 0.0, err)
        };
        self.0.start(s, l, z0, e0, true);
        let (a, b) = (seed.re - 1.0, seed.re - 2.0);
        s.p[0].0[l] = a;
        s.p[1].0[l] = b;
        s.p[2].0[l] = seed.im;
        s.p[3].0[l] = U64 * (a.abs() + seed.im.abs()) + e_s;
        s.p[4].0[l] = U64 * (b.abs() + seed.im.abs()) + e_s;
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let [s1r, s2r, si, s1, s2] = s.p;
        let (zr, zi, e, u) = (s.zr, s.zi, s.e, k::<L>(U64));
        let (sqr, sqi) = csqr(zr, zi);
        let (nr, ni) = (sqr + s1r, sqi + si);
        let (two, z0) = (k(2.0), k(0.0));
        let qr = (two * zr - z0 * zi) + s2r;
        let qi = (two * zi + z0 * zr) + si;
        let qq = norm2(qr, qi);
        let pole = lt(qq, k(1e-24));
        let rr = div(nr * qr + ni * qi, qq);
        let ri = div(ni * qr - nr * qi, qq);
        let n2p = s.n2;
        (s.zr, s.zi) = csqr(rr, ri);
        s.n2 = norm2(s.zr, s.zi);
        // Borne.
        let r2 = norm2(rr, ri);
        let r1 = rr.abs() + ri.abs();
        let rho_n = k(2.0 * U64) * n2p + u * (nr.abs() + ni.abs()) + s1;
        let rho_q = u * (qr.abs() + qi.abs()) + s2;
        let den = (qq.sqrt() * k(1.0 - 4.0 * U64) - (two * e + rho_q) * k(1.0 + 4.0 * U64)) * k(1.0 - 2.0 * U64);
        let b = rho_n + r1 * rho_q + k(4.0 * U64) * r1 * (k(2.0 * E_MAX_NL) + rho_q);
        let w = norm2(zr - rr, zi - ri).sqrt();
        let er = div(e * (two * w + e) + b, den) + k(4.0 * U64) * r1;
        let e = (er * (two * r2.sqrt() + er) + k(2.0 * U64) * r2) * k(1.0 + 64.0 * U64);
        s.e = e;
        s.bad = s
            .bad
            .or(lt(k(1e-10), den).not())
            .or(sq_unreliable(s.n2, self.0.b2, self.0.two_r_emax_sq, e * e));
        (self.0.stop(s.n2), pole)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        self.0.tracked(c, extra)
    }
}

/// `scalar_reliability::sin_f64`. `p` = `k`, `(|k| + e_k)` et le coefficient
/// des arrondis, marges comprises.
#[derive(Clone, Copy)]
struct Sin<'a>(Ctx<'a>, bool);

impl<const L: usize> Kernel<L> for Sin<'_> {
    const EACH: bool = true;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64) {
        let err = sr::pixel_error(self.0.p, c) + extra;
        let (z0, k, e0, e_k) =
            if self.1 { (c, self.0.p.seed, err, 0.0) } else { (self.0.p.seed, c, 0.0, err) };
        self.0.start(s, l, z0, e0, true);
        s.p[0].0[l] = k.re;
        s.p[1].0[l] = k.im;
        s.p[2].0[l] = (k.norm() + e_k) * (1.0 + 1e-12);
        s.p[3].0[l] = (e_k + 10.0 * U64 * (k.re.abs() + k.im.abs())) * (1.0 + 1e-12);
    }
    #[inline(always)]
    fn step(&self, st: &mut St<L>) -> (M<L>, M<L>) {
        let [kr, ki, kk, a_coef, _] = st.p;
        let (s, c, sh, ch) = crate::fractal::vsin::parts_lanes(st.zr.0, st.zi.0);
        let (s, c, sh, ch) = (V(s), V(c), V(sh), V(ch));
        let (wr, wi) = (s * ch, c * sh);
        st.zr = kr * wr - ki * wi;
        st.zi = kr * wi + ki * wr;
        st.n2 = norm2(st.zr, st.zi);
        let e = st.e;
        let cos_abs = k(1.0 + 16.0 * U64) * (c * c + sh * sh).sqrt();
        let w1 = s.abs() * ch + c.abs() * sh.abs();
        let add = a_coef * w1.zip(k(SIN_FLOOR), f64::max);
        let e = (kk * e * (cos_abs + k(0.5 * 1.29) * ch * e) + add) * k(1.0 + 16.0 * U64);
        st.e = e;
        st.bad = st.bad.or(sq_unreliable(st.n2, self.0.b2, self.0.two_r_emax_sq, e * e));
        (self.0.stop(st.n2), M::NONE)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        self.0.tracked(c, extra)
    }
}

/// `scalar_reliability::alpha_f64`. `p` = `c`, `e_c`, `|c|₁`.
#[derive(Clone, Copy)]
struct Alpha<'a>(Ctx<'a>, bool);

impl<const L: usize> Kernel<L> for Alpha<'_> {
    const EACH: bool = false;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64) {
        let err = sr::pixel_error(self.0.p, c) + extra;
        let (z0, c, e0, e_c) =
            if self.1 { (c, self.0.p.seed, err, 0.0) } else { (self.0.p.seed, c, 0.0, err) };
        self.0.start(s, l, z0, e0, e0 > 0.0);
        s.e.0[l] = e0 * e0;
        s.p[0].0[l] = c.re;
        s.p[1].0[l] = c.im;
        s.p[2].0[l] = e_c;
        s.p[3].0[l] = c.re.abs() + c.im.abs();
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let [cr, ci, e_c, c1, _] = s.p;
        let g = s.e;
        let (sr_, si_) = csqr(s.zr, s.zi);
        let (mr, mi) = (sr_ + cr, si_ + ci);
        let (qr, qi) = csqr(mr, mi);
        s.zr = (sr_ + qr) + cr;
        s.zi = (si_ + qi) + ci;
        let n2p = s.n2;
        s.n2 = norm2(s.zr, s.zi);
        let one = k(1.0);
        let k_m = k(2.0 * SPLIT_X * SPLIT_Y);
        let dm_max = E_MAX_NL * (2.0 * self.0.p.bailout + E_MAX_NL) + 1.0;
        let gs = g * (k(4.0 * SPLIT_X * SPLIT_X) * n2p + k(4.0 * SPLIT_X * SPLIT_Y) * g)
            + k(SPLIT_Y * 4.0 * U64 * U64) * n2p * n2p;
        let mm = norm2(mr, mi);
        let dm = e_c + k(0.5 * U64) * (one + mm);
        let b = k(SPLIT_X * SPLIT_X) * (one + k(4.0) * (mr + mm)) + k_m * dm * dm;
        let add = dm * (one + mm + k(dm_max)) + e_c + k(2.0 * U64) * (n2p + mm + c1);
        let g = gs * (b + k_m * gs) + k(SPLIT_Y) * add * add;
        s.e = g;
        s.bad = s.bad.or(sq_unreliable(s.n2, self.0.b2, self.0.two_r_emax_sq, g));
        (self.0.stop(s.n2), M::NONE)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        self.0.tracked(c, extra)
    }
}

/// `scalar_reliability::mandelbulb_f64`. `p` = `c`, `e_c`.
#[derive(Clone, Copy)]
struct Bulb<'a>(Ctx<'a>);

impl<const L: usize> Kernel<L> for Bulb<'_> {
    const EACH: bool = false;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64) {
        self.0.start(s, l, self.0.p.seed, 0.0, false);
        s.p[0].0[l] = c.re;
        s.p[1].0[l] = c.im;
        s.p[2].0[l] = sr::pixel_error(self.0.p, c) + extra;
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let [cr, ci, e_c, _, _] = s.p;
        let g = s.e;
        let (a, b) = csqr(s.zr, s.zi);
        let (a, b) = csqr(a, b);
        let (a, b) = csqr(a, b);
        s.zr = a + cr;
        s.zi = b + ci;
        let n2p = s.n2;
        s.n2 = norm2(s.zr, s.zi);
        let q = k(SPLIT_X) * n2p + k(SPLIT_Y) * g;
        let q2 = q * q;
        let q7 = q2 * q2 * q2 * q;
        let n4 = n2p * n2p;
        let add = k(16.0 * U64) * n4 * n4 + e_c + k(U64) * (s.zr.abs() + s.zi.abs());
        let g = k(SPLIT_X * 64.0) * g * q7 + k(SPLIT_Y) * add * add;
        s.e = g;
        s.bad = s.bad.or(sq_unreliable(s.n2, self.0.b2, self.0.two_r_emax_sq, g));
        (self.0.stop(s.n2), M::NONE)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        self.0.tracked(c, extra)
    }
}

/// `scalar_reliability::barnsley_f64`. `p` = `c`, `|c|`, `k_w`.
#[derive(Clone, Copy)]
struct Barnsley<'a>(Ctx<'a>, bool);

impl<const L: usize> Kernel<L> for Barnsley<'_> {
    const EACH: bool = false;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, z: Complex64, extra: f64) {
        let err = sr::pixel_error(self.0.p, z) + extra;
        let (c, e_c) = if self.1 { (self.0.p.seed, 0.0) } else { (z, err) };
        self.0.start(s, l, z, err, true);
        s.p[0].0[l] = c.re;
        s.p[1].0[l] = c.im;
        s.p[2].0[l] = c.norm();
        s.p[3].0[l] = e_c + 2.0 * U64 * (c.re.abs() + c.im.abs());
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let [cr, ci, c_abs, k_w, _] = s.p;
        let (re, im, e, zero) = (s.zr, s.zi, s.e, k(0.0));
        let right = le(zero, re);
        let wr = select(right, re - k(1.0), re + k(1.0));
        let wi = select(right, im - zero, im + zero);
        s.zr = wr * cr - wi * ci;
        s.zi = wr * ci + wi * cr;
        s.n2 = norm2(s.zr, s.zi);
        let crossed = le(re.abs(), e);
        let e = c_abs * e + (wr.abs() + wi.abs()) * k_w;
        s.e = e;
        let r = k(self.0.p.bailout);
        let lo = (r - e).map(|v| if v > 0.0 { v } else { 0.0 });
        let hi = r + e;
        let ring = le(lo * lo, s.n2).and(le(s.n2, hi * hi));
        s.bad = s.bad.or(crossed).or(ring).or(lt(e, k(E_MAX)).not());
        (self.0.stop(s.n2), M::NONE)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        self.0.tracked(c, extra)
    }
}

/// `scalar_reliability::multibrot_half_f64` pour `d = 2 + ½`. `p` = `c`, `e_c`.
#[derive(Clone, Copy)]
struct Multibrot<'a>(Ctx<'a>, bool);

impl<const L: usize> Kernel<L> for Multibrot<'_> {
    const EACH: bool = true;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, zp: Complex64, extra: f64) {
        let err = sr::pixel_error(self.0.p, zp) + extra;
        let (z0, c, e0, e_c) =
            if self.1 { (zp, self.0.p.seed, err, 0.0) } else { (self.0.p.seed, zp, 0.0, err) };
        self.0.start(s, l, z0, e0, true);
        s.p[0].0[l] = c.re;
        s.p[1].0[l] = c.im;
        s.p[2].0[l] = e_c;
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let [cr, ci, e_c, _, _] = s.p;
        let (x, y, n2p, e, zero) = (s.zr, s.zi, s.n2, s.e, k(0.0));
        // `iterations::csqrt_principal` ; n = |z|² est déjà là. Hors de la
        // plage de la racine directe (sauf z = 0) : pixel refait en scalaire.
        let origin = le(x.abs() + y.abs(), zero);
        let in_range = lt(k(1e-290), n2p).and(lt(n2p, k(1e290)));
        let special = in_range.or(origin).not();
        let a = n2p.sqrt();
        let t = (k(0.5) * (a + x.abs())).sqrt();
        let t2 = k(2.0) * t;
        let right = le(zero, x);
        // y/(2t) à droite, |y|/(2t) à gauche : une seule division.
        let q = div(select(right, y, y.abs()), t2);
        let ts = t.zip(y, f64::copysign);
        let sre = select(origin, zero, select(right, t, q));
        let sim = select(origin, y, select(right, q, ts));
        let (zzr, zzi) = csqr(x, y);
        let pr = sre * zzr - sim * zzi;
        let pi = sre * zzi + sim * zzr;
        let finite = lt(pr.abs(), k(f64::INFINITY)).and(lt(pi.abs(), k(f64::INFINITY)));
        let special = special.or(finite.not());
        s.zr = pr + cr;
        s.zi = pi + ci;
        s.n2 = norm2(s.zr, s.zi);
        let (kf, d) = (2.0f64, 2.5f64);
        let rnd = k((6.0 + 2.0 * kf) * U64) * (pr.abs() + pi.abs())
            + k(U64) * (s.zr.abs() + s.zi.abs())
            + e_c
            + k(MB_FLOOR);
        let p1 = k(d) * a * a.sqrt();
        let p2 = k(d * (d - 1.0)) * (a + k(E_MAX_NL)).sqrt();
        let mut prop = e * (p1 + e * p2);
        let cut = le(y.abs(), e).and(lt(x, e));
        if cut.any() {
            let t = a + e;
            prop = select(cut, k(2.0) * (t * t) * t.sqrt(), prop);
        }
        let e = (prop + rnd) * k(1.0 + (64.0 + 4.0 * kf) * U64);
        s.e = e;
        s.bad = s.bad.or(sq_unreliable(s.n2, self.0.b2, self.0.two_r_emax_sq, e * e));
        (self.0.stop(s.n2), special)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        self.0.tracked(c, extra)
    }
}

/// `scalar_phoenix::phoenix_f64`. `e` = `a` ; `x` = `br`, `bi`, `d`, `|y|²`,
/// `max a`.
#[derive(Clone, Copy)]
struct Phoenix<'a>(Ctx<'a>);

impl<const L: usize> Kernel<L> for Phoenix<'_> {
    const EACH: bool = false;
    const HAS_Y: bool = true;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64) {
        let e0 = sr::pixel_error(self.0.p, c) + extra;
        self.0.start(s, l, c, e0, true);
        s.e.0[l] = e0 * e0;
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let r = self.0.p.bailout;
        let c = ph::BatchCoefs::new(r);
        let fma = |a: V<L>, b: V<L>, c: V<L>| -> V<L> {
            V(std::array::from_fn(|l| ph::fma(a.0[l], b.0[l], c.0[l])))
        };
        let (zr, zi, n2p) = (s.zr, s.zi, s.n2);
        let t = zr * zi;
        let nzr = (zr * zr - zi * zi + k(ph::P1)) + s.yr * k(ph::P2);
        let nzi = (t + t) + s.yi * k(ph::P2);
        (s.yr, s.yi, s.zr, s.zi) = (zr, zi, nzr, nzi);
        s.n2 = norm2(nzr, nzi);
        let [br, bi, d, n2y, a_max] = s.x;
        let a = s.e;
        let rho = fma(k(c.rho_1), n2p, fma(k(c.rho_y), n2y, k(c.rho_0)));
        let w = rho * rho;
        // `Ell::step`.
        let re_zb = fma(zr, br, -(zi * bi));
        let rest = fma(k(c.d), d, fma(k(c.zb), re_zb, w));
        let na = fma(a, fma(k(c.aa), a, fma(k(c.n2), n2p, k(c.k2))), rest);
        s.x = [
            fma(zr, a, k(c.b) * br),
            fma(zi, a, -(k(c.b) * bi)),
            k(c.kd) * a,
            n2p,
            a_max.zip(na, |m, a| if a > m { a } else { m }),
        ];
        s.e = na;
        // `Ell::undetermined`, `n2_err` = 0.
        let m = (s.n2 - k(self.0.b2)).abs() - k(0.0);
        let und = le(m, k(0.0))
            .or(le(m * m, na * k(self.0.two_r_emax_sq)))
            .or(lt(na, k(E_MAX_NL * E_MAX_NL)).not());
        s.bad = s.bad.or(le(k(c.b2_safe), s.n2).and(und));
        (self.0.stop(s.n2), M::NONE)
    }
    #[inline(always)]
    fn finish(&self, s: &St<L>, l: usize, i: u32) -> (u32, bool) {
        let bad = s.bad.0[l] != 0 || !(s.x[4].0[l] < E_MAX_NL * E_MAX_NL) || s.e.0[l].is_nan();
        (i, bad)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        self.0.tracked(c, extra)
    }
}

/// `iterations::iterate_point` d'un type non suivi.
/// `iterations::nova` (p = 3). `p` = le pixel.
#[derive(Clone, Copy)]
struct Nova<'a>(&'a FractalParams, nw::Bound);

impl<const L: usize> Kernel<L> for Nova<'_> {
    const EACH: bool = true;
    const COUNTS_EXIT: bool = false;
    const TESTS_START: bool = false;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64) {
        s.zr.0[l] = 1.0;
        s.zi.0[l] = 0.0;
        s.n2.0[l] = 1.0;
        s.e.0[l] = 0.0;
        s.p[0].0[l] = c.re;
        s.p[1].0[l] = c.im;
        s.p[2].0[l] = sr::pixel_error(self.0, c) + extra;
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let (zr, zi, zero, one, three) = (s.zr, s.zi, k(0.0), k(1.0), k(3.0));
        let (qr, qi) = csqr(zr, zi);
        let nr = (qr * zr - qi * zi) - one;
        let ni = (qr * zi + qi * zr) - zero;
        let dr = three * qr - zero * qi;
        let di = three * qi + zero * qr;
        let dd = norm2(dr, di);
        let flat = lt(dd, k(1e-20));
        let sr_ = div(nr * dr + ni * di, dd);
        let si_ = div(ni * dr - nr * di, dd);
        let (tr, ti) = (zr - sr_, zi - si_);
        s.zr = tr + s.p[0];
        s.zi = ti + s.p[1];
        let diff = norm2(s.zr - zr, s.zi - zi);
        let n2 = norm2(s.zr, s.zi);
        let denom = select(lt(n2, one), one, n2);
        let converged = lt(div(diff, denom), k(1e-7 * 1e-7));
        // Borne (`scalar_newton::nova_f64`, opération par opération ; `bad` y
        // est collant, `e` n'est lue que tant qu'il est faux).
        let b = self.1;
        let (a, q, e, r) = (s.n2.sqrt(), three * s.n2, s.e, self.0.bailout);
        let inv = div(one, a);
        let sa = norm2(sr_, si_).sqrt();
        let rs = k(2.0 * U64) * a + k(b.step) * sa;
        let near = le(e * k(b.radius), a);
        let pole = lt(q * (k(b.pole_e) * e * inv + k(b.pole_u)), (q - k(nw::NOVA_POLE)).abs());
        let inv2 = inv * inv;
        let prop = e * (k(b.d1) * (sa + rs) * inv + k(b.second / 3.0) * e * (inv2 * inv2));
        let rnd = rs + k(U64) * ((tr.abs() + ti.abs()) + (s.zr.abs() + s.zi.abs())) + s.p[2];
        let en = (prop + rnd) * k(1.0 + 64.0 * U64);
        let esc = le((n2 - k(r * r)).abs(), en * k(2.0 * r + E_MAX_NL)).or(lt(en, k(E_MAX_NL)).not());
        s.bad = s.bad.or(near.not()).or(pole.not()).or(esc);
        // Convergence : indéterminée seulement si |z' − z| < 2·seuil ou si
        // l'erreur atteint le quart du seuil (sinon |z' − z| − seuil ≥ seuil
        // ≥ 1e-7 dépasse la marge) — deux racines épargnées presque partout.
        let eps = nw::NOVA_CONV;
        let close = lt(diff, k(4.0 * eps * eps) * denom).or(lt(k(0.25 * eps), e + en));
        if close.and(s.bad.not()).any() {
            let (df, lim) = (diff.sqrt(), k(eps) * denom.sqrt());
            s.bad = s.bad.or(le((df - lim).abs(), (e + en) * k(1.0 + 1e-6) + k(8.0 * U64) * (df + lim)));
        }
        s.e = en;
        s.n2 = n2;
        (converged.or(lt(k(self.0.bailout * self.0.bailout), n2)), flat)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        sr::iterate_tracked_at(self.0, c, extra)
    }
}

/// `iterations::pickover_stalks`. `p` = le pixel, `x[0]` = distance minimale.
#[derive(Clone, Copy)]
struct Pickover<'a>(&'a FractalParams, f64);

impl<const L: usize> Kernel<L> for Pickover<'_> {
    const EACH: bool = false;
    #[inline(always)]
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64) {
        s.zr.0[l] = self.0.seed.re;
        s.zi.0[l] = self.0.seed.im;
        s.n2.0[l] = self.0.seed.norm_sqr();
        s.e.0[l] = 0.0;
        s.p[0].0[l] = c.re;
        s.p[1].0[l] = c.im;
        s.p[2].0[l] = (sr::pixel_error(self.0, c) + extra) + 2.0 * U64 * (c.re.abs() + c.im.abs());
        for x in &mut s.x[..3] {
            x.0[l] = 1e10;
        }
    }
    #[inline(always)]
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>) {
        let (qr, qi) = csqr(s.zr, s.zi);
        s.zr = qr + s.p[0];
        s.zi = qi + s.p[1];
        let e = s.e * (k(2.0) * s.n2.sqrt() + s.e) + (k(2.0 * U64) * s.n2 + s.p[2]);
        s.e = e;
        s.n2 = norm2(s.zr, s.zi);
        // Une composante NaN : `f64::min` rend l'autre — l'ordre des deux
        // sélections fait de même sur les seules sorties non finies.
        let (a, b) = (s.zr.abs(), s.zi.abs());
        let min = |x: V<L>, m: V<L>| select(lt(x, m), x, m);
        s.x[0] = min(b, min(a, s.x[0]));
        let t = min(a, b);
        s.x[1] = min(t - e, s.x[1]);
        s.x[2] = min(t + e, s.x[2]);
        let near = lt(e * (k(2.0 * self.0.bailout) + e), (s.n2 - k(self.1)).abs()).not();
        s.bad = s.bad.or(lt(e, k(LOST)).not()).or(near);
        (lt(s.n2, k(self.1)).not(), M::NONE)
    }
    #[inline(always)]
    fn finish(&self, s: &St<L>, l: usize, _i: u32) -> (u32, bool) {
        let n = self.0.iteration_max;
        let bad = s.bad.0[l] != 0 || undetermined(s.x[1].0[l], s.x[2].0[l], n);
        (crate::fractal::iterations::pickover_value(s.x[0].0[l], n), bad)
    }
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool) {
        sr::iterate_tracked_at(self.0, c, extra)
    }
}

pub(super) fn dispatch(p: &FractalParams, pts: super::Lot<'_>, out: &mut [(u32, Complex64, bool)]) {
    let r = p.bailout;
    let c = Ctx { p, b2: r * r, two_r_emax_sq: (2.0 * r + E_MAX_NL) * (2.0 * r + E_MAX_NL) };
    match p.fractal_type {
        FractalType::MagnetJulia => run(Magnet(c, true), pts, p, out),
        FractalType::MagnetMandelbrot => run(Magnet(c, false), pts, p, out),
        FractalType::AlphaMandelbrot => run(Alpha(c, false), pts, p, out),
        FractalType::AlphaMandelbrotJulia => run(Alpha(c, true), pts, p, out),
        FractalType::MandelbrotSin => run(Sin(c, false), pts, p, out),
        FractalType::JuliaSin => run(Sin(c, true), pts, p, out),
        FractalType::Mandelbulb => run(Bulb(c), pts, p, out),
        FractalType::BarnsleyJulia => run(Barnsley(c, true), pts, p, out),
        FractalType::BarnsleyMandelbrot => run(Barnsley(c, false), pts, p, out),
        FractalType::Multibrot => run(Multibrot(c, false), pts, p, out),
        FractalType::MultibrotJulia => run(Multibrot(c, true), pts, p, out),
        FractalType::Phoenix => run(Phoenix(c), pts, p, out),
        FractalType::Nova => run(Nova(p, nw::Bound::new(3, U64)), pts, p, out),
        FractalType::PickoverStalks => run(Pickover(p, r * r), pts, p, out),
        other => unreachable!("{other:?} : type sans noyau par voies (`supported`)"),
    }
}
