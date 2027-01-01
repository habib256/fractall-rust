//! Voies au-delà de 1e280 (`z² + c`), où `δ` sort du f64.
//!
//! `δ` n'est minuscule qu'au début, et après un rebase près d'une fermeture de
//! période. Tant que `|δ| < 2⁻³⁸⁰`, le pixel avance seul, à exposant étendu, et
//! surtout par sauts ([`QuadTableExp`]). Au-dessus, il rejoint les voies f64 : `dc`
//! (< 2⁻⁹³⁰) et les sous-débordements (2⁻¹⁰⁷⁴) y sont négligés, bien en dessous de
//! l'arrondi que la borne compte à chaque pas (≥ 2⁻⁵¹·|δ|² ≥ 2⁻⁸¹¹).

use std::sync::atomic::{AtomicBool, Ordering};

use num_complex::Complex64;

use super::trunk::{self, Block, Hop, Path, Start};
use super::{dispatch, reach_by_index, Lane, LanePixel, Lanes};
use crate::fractal::bytecode::bla_quad_exp::{Cx, QuadTableExp};
use crate::fractal::bytecode::pixel_loop::PixelLoopLimits;
use crate::fractal::bytecode::reliability::{GAMMA, U};
use crate::fractal::perturbation::orbit::ReferenceOrbit;
use crate::fractal::perturbation::types::{pow2i, ComplexExp, FloatExp};

/// `|δ|²` à partir duquel un pixel vit dans les voies (2⁻⁷⁶⁰).
const ORDINARY: f64 = f64::from_bits((1023 - 760) << 52);
/// Borne emballée : le pixel est perdu, sa valeur se mène comme elle peut.
const LOST: f64 = 1e30;

#[inline(always)]
fn l1(z: Complex64) -> f64 {
    z.re.abs() + z.im.abs()
}

/// Référence d'une frame : ses points en f64 (voies) et à exposant étendu.
pub(crate) struct ExpReference {
    at: Vec<[f64; 4]>,
    z: Vec<ComplexExp>,
    table: QuadTableExp,
}

impl ExpReference {
    /// `None` : référence périodique, trop courte, ou qui ne part pas de 0.
    pub(crate) fn new(orbit: &ReferenceOrbit, c_max: FloatExp, epsilon: f64) -> Option<Self> {
        let (zf, z) = (&orbit.z_ref_f64, &orbit.z_ref);
        if zf.len() < 4 || z.len() != zf.len() || orbit.cycle_period != 0 || zf[0] != Complex64::new(0.0, 0.0) {
            return None;
        }
        let table = QuadTableExp::build(z, c_max, epsilon);
        let mut at = reach_by_index(zf, None);
        at.iter_mut().for_each(|a| a[2] = ORDINARY);
        table.for_each_radius(|m, r| at[m][2] = at[m][2].max(r.sqr().to_f64()));
        Some(ExpReference { at, z: z.clone(), table })
    }
}

pub(crate) struct Ctx<'a> {
    r: &'a ExpReference,
    max: u32,
    bailout: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct Px {
    idx: usize,
    n: u32,
    m: usize,
    delta: Cx,
    dc: Cx,
    dc_l1: FloatExp,
    err: FloatExp,
    lost: bool,
    /// `Z[m] + δ` et `|δ|²` en f64.
    z: Complex64,
    d_sqr: f64,
}

impl Px {
    #[inline(always)]
    fn at(&self, c: &Ctx, m: usize) -> Complex64 {
        Complex64::new(c.r.at[m][0], c.r.at[m][1])
    }

    #[inline(always)]
    fn refresh(&mut self, c: &Ctx) {
        let d = self.delta.to_f64();
        (self.z, self.d_sqr) = (self.at(c, self.m) + d, d.norm_sqr());
        self.lost |= !(self.err < FloatExp::from_f64(LOST));
    }

    /// Saut du second ordre : gardes de la boucle f64.
    #[inline(always)]
    fn jump(&mut self, c: &Ctx) -> bool {
        let table = &c.r.table;
        if !table.aligned(self.m) {
            return false;
        }
        let (d, dc) = (self.delta, self.dc);
        let Some(node) = table.lookup(self.m, FloatExp::new(d.m.norm_sqr(), 2 * d.e)) else { return false };
        let (n, m) = (self.n + node.l, self.m + node.l as usize);
        if n > c.max || m + 1 >= c.r.at.len() || !(self.lost || self.err * 2.0 <= node.r) {
            return false;
        }
        let (ad, bd, e) = node.apply(d, dc);
        let next = Cx::new(ad + bd, e);
        let z = self.at(c, m) + next.to_f64();
        if !(z.norm_sqr() < c.bailout * c.bailout) {
            return false;
        }
        if !self.lost {
            // `2·|C|·err ≤ |C|·r` est déjà dans `slope`.
            let local = (l1(ad) + l1(bd)) * (table.epsilon * node.l as f64 + 2.0 * GAMMA);
            let carried = node.slope * self.err.mantissa * pow2i(node.a.e + self.err.exponent - e);
            self.err = FloatExp::new(carried + local, e);
        }
        (self.n, self.m, self.delta) = (n, m, next);
        self.refresh(c);
        true
    }

    /// Pas direct dans le cadre de `δ`. `false`, sans rien changer : `Z` minuscule
    /// ou rebase possible, le pas revient à [`Self::step`].
    #[inline(always)]
    fn step_in_frame(&mut self, c: &Ctx) -> bool {
        /// `|Z|²` au-dessus duquel `δ²` et `dc` peuvent sous-déborder.
        const PLAIN: f64 = f64::from_bits((1023 - 600) << 52);
        let (z, d) = (self.at(c, self.m), self.delta);
        let next = self.at(c, self.m + 1);
        let lag = self.dc.e - d.e;
        if !(z.norm_sqr() > PLAIN) || self.lost || lag > 900 || self.m + 2 >= c.r.at.len() || d.e > 0 {
            return false;
        }
        let up = pow2i(d.e);
        let (linear, square) = (z * d.m * 2.0, d.m * d.m * up);
        let moved = Cx::new(linear + square + self.dc.m * pow2i(lag), d.e);
        let (f, nz) = (moved.to_f64(), next.norm_sqr());
        if !(nz > PLAIN && 16.0 * f.norm_sqr() < nz) {
            return false;
        }
        let e = self.err.mantissa * pow2i(self.err.exponent - d.e);
        if !(e < 1e200) {
            return false;
        }
        let local = GAMMA * (l1(linear) + d.m.norm_sqr() * up + l1(self.dc.m) * pow2i(lag));
        let grown = e * (2.0 * (z + d.m * up).norm_sqr().sqrt() + e * up) + local;
        self.err = FloatExp::new(grown, d.e);
        (self.n, self.m, self.delta) = (self.n + 1, self.m + 1, moved);
        self.refresh(c);
        true
    }

    /// Pas direct à exposant étendu, rebase compris.
    fn step(&mut self, c: &Ctx) {
        let (z, d) = (Cx::from_exp(c.r.z[self.m]), self.delta);
        let two_z_d = Cx { m: z.m, e: z.e + 1 }.mul(d);
        if !self.lost {
            let local = (two_z_d.l1() + d.abs().sqr() + self.dc_l1) * GAMMA;
            self.err = self.err * (z.add(d).abs() * 2.0 + self.err) + local;
        }
        self.delta = two_z_d.add(d.mul(d)).add(self.dc);
        (self.n, self.m) = (self.n + 1, self.m + 1);
        let z_ref = Cx::from_exp(c.r.z[self.m]);
        let full = z_ref.add(self.delta);
        if self.m + 1 >= c.r.at.len() || full.abs() < self.delta.abs() {
            self.err = self.err + (z_ref.l1() + full.l1()) * U;
            (self.delta, self.m) = (full, 0);
        }
        self.refresh(c);
    }
}

impl Lane for Px {
    type Point = ComplexExp;
    type Ctx<'a> = Ctx<'a>;

    fn new(idx: usize, _: &Ctx, dc: ComplexExp) -> Self {
        let dc = Cx::from_exp(dc);
        let zero = Complex64::new(0.0, 0.0);
        let err = FloatExp::zero();
        Px { idx, n: 0, m: 0, delta: Cx::ZERO, dc, dc_l1: dc.l1(), err, lost: false, z: zero, d_sqr: 0.0 }
    }

    fn resume(c: &Ctx, dc: ComplexExp, s: &Start) -> Self {
        let mut p = <Px as Lane>::new(s.idx, c, dc);
        (p.n, p.m, p.delta, p.err) = (s.n, s.m, Cx::new(s.delta, s.e), FloatExp::new(s.err, s.e));
        p.refresh(c);
        p
    }

    fn idle(c: &Ctx) -> Self {
        <Px as Lane>::new(usize::MAX, c, ComplexExp::zero())
    }

    #[inline(always)]
    fn settle(&mut self, c: &Ctx) -> bool {
        loop {
            // (`NaN` compris.)
            if self.n >= c.max || !(self.z.norm_sqr() < c.bailout * c.bailout) {
                return false;
            }
            if self.jump(c) {
                continue;
            }
            if self.d_sqr >= ORDINARY && self.m + 2 < c.r.at.len() {
                return true;
            }
            if !self.step_in_frame(c) {
                self.step(c);
            }
        }
    }

    fn result(&self, _: &Ctx) -> LanePixel {
        let bound = if self.lost { f32::INFINITY } else { self.err.to_f64() as f32 };
        LanePixel { iteration: self.n, z: self.z, bound, exhausted: false }
    }

    #[inline(always)]
    fn put(&self, v: &mut Lanes, l: usize, c: &Ctx) {
        let d = self.delta.to_f64();
        (v.dr[l], v.di[l]) = (d.re, d.im);
        (v.cr[l], v.ci[l], v.dc_abs[l]) = (0.0, 0.0, 0.0);
        let z = self.at(c, self.m);
        (v.zr[l], v.zi[l]) = (z.re, z.im);
        (v.zn[l], v.dn[l]) = (self.z.norm_sqr(), self.d_sqr);
        v.err[l] = if self.lost { f64::INFINITY } else { self.err.to_f64() };
        v.live[l] = if self.idx != usize::MAX { u64::MAX } else { 0 };
        v.m[l] = self.m as u64;
    }

    #[inline(always)]
    fn get(&mut self, v: &Lanes, l: usize) {
        self.m = v.m[l] as usize;
        let d = Complex64::new(v.dr[l], v.di[l]);
        (self.delta, self.d_sqr) = (Cx::from_f64(d), v.dn[l]);
        // `Z[m]` de la voie est à jour : c'est celui du prochain pas.
        self.z = Complex64::new(v.zr[l], v.zi[l]) + d;
        self.lost |= !(v.err[l] < LOST);
        self.err = if self.lost { FloatExp::from_f64(LOST) } else { FloatExp::from_f64(v.err[l]) };
    }

    #[inline(always)]
    fn place(&mut self) -> (&mut usize, &mut u32, &mut usize) {
        (&mut self.idx, &mut self.n, &mut self.m)
    }

    #[inline(always)]
    fn frame<'a>(c: &'a Ctx<'_>) -> (&'a [[f64; 4]], u32, f64) {
        (&c.r.at, c.max, c.bailout * c.bailout)
    }
}

impl Path for Ctx<'_> {
    fn len(&self) -> usize {
        self.r.at.len()
    }
    #[inline(always)]
    fn z(&self, m: usize) -> Cx {
        Cx::from_exp(self.r.z[m])
    }
    /// Toute référence s'y reprend à sa fin (cf. [`Px::step`]).
    fn atom_truncated(&self) -> bool {
        true
    }
    fn max(&self) -> u32 {
        self.max
    }
    fn bailout(&self) -> f64 {
        self.bailout
    }
    fn epsilon(&self) -> f64 {
        self.r.table.epsilon
    }
    #[inline(always)]
    fn hop(&self, m: usize, room: usize, cap: u32, need: FloatExp) -> Option<(Hop, u32)> {
        let need = need.sqr();
        let (n, k) = self.r.table.steps.below(m, room, cap, |r2| need < r2)?;
        let high = [Complex64::new(0.0, 0.0); 4];
        Some((Hop { a: n.a, b: n.b, c: n.c, d: n.d, e: n.e, r: n.r, high, l: n.l }, k))
    }
}

/// Pixels `dcs`, ensemble au début s'ils ont leurs pavés, sur le fil appelant. `None` : annulé.
pub(crate) fn iterate(
    r: &ExpReference,
    dcs: &[ComplexExp],
    limits: PixelLoopLimits,
    blocks: &[Block<ComplexExp>],
    cancel: &AtomicBool,
) -> Option<Vec<LanePixel>> {
    let c = Ctx { r, max: limits.iteration_max, bailout: limits.bailout };
    let mut starts = Vec::new();
    for b in blocks {
        let all: Vec<Cx> = b.dcs.iter().map(|&z| Cx::from_exp(z)).collect();
        let e = all.iter().map(|z| z.e).max().unwrap_or(0);
        let at: Vec<_> = all.iter().map(|z| z.m * pow2i(z.e - e)).collect();
        trunk::starts(&c, &at, e, &b.wanted, &mut starts, || cancel.load(Ordering::Relaxed))?;
    }
    dispatch::<Px>(&c, dcs, &starts, cancel)
}
