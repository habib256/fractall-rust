//! Étage dd en voies quand `dc` et les coefficients de saut quittent le f64.
//!
//! Même partage que `pixel_loop_lanes::exp` : sauts et pas à `|δ| < 2⁻³⁸⁰`
//! se font pixel par pixel, à exposant étendu ; les pas ordinaires, de loin les
//! plus nombreux, à huit de front. `dc` sous 2⁻⁹¹⁰ y est négligé, l'arrondi compté
//! à chaque pas (≥ 2⁻¹⁰²·|δ|² ≥ 2⁻⁸⁶²) étant bien plus grand.

use std::sync::atomic::{AtomicUsize, Ordering};

use num_complex::Complex64;

use super::{add_fast, DdOrbit, LaneResult, L};
use crate::fractal::bytecode::bla_quad_exp::{CxDd, FineDd, QuadTableExp};
use crate::fractal::bytecode::direct_simd::{DdV, LaneNum, V};
use crate::fractal::bytecode::pixel_loop::PixelLoopLimits;
use crate::fractal::bytecode::reliability::{reliability_runaway, GAMMA_DD, U_DD};
use crate::fractal::perturbation::dd::{ComplexDDExp, DoubleDouble as Dd};
use crate::fractal::perturbation::types::{pow2i, FloatExp};

/// Plus petit `max(|re|, |im|)` des voies : 2⁻³⁸⁰.
const ORDINARY: i32 = -380;
/// Demi-largeur relative de la bande où la norme f64 ne tranche pas l'évasion.
const BAND: f64 = 2.842_170_943_040_401e-14; // 2^-45

struct Ctx<'a> {
    z: DdOrbit<'a>,
    table: &'a QuadTableExp<FineDd>,
    /// Cf. `QuadTableExp::reach`.
    #[allow(dead_code)]
    reach: &'a [f64],
    max: u32,
    bailout: f64,
    track: bool,
    stop: FloatExp,
}

impl Ctx<'_> {
    fn exact(&self, m: usize) -> CxDd {
        CxDd::from_exp(self.z.exact[m])
    }
}

/// Un pixel à exposant étendu.
#[derive(Clone, Copy)]
struct Px {
    idx: usize,
    n: u32,
    m: usize,
    d: CxDd,
    dc: CxDd,
    err: FloatExp,
}

const FREE: usize = usize::MAX;

impl Px {
    fn new(idx: usize, dc: CxDd) -> Self {
        Px { idx, n: 0, m: 0, d: CxDd::ZERO, dc, err: FloatExp::zero() }
    }

    /// Après chaque avance : rebase, puis évasion, plafond ou emballement.
    #[inline(always)]
    fn arrive(&mut self, c: &Ctx) -> Option<LaneResult> {
        // Cas courant : loin d'un rebase et du cercle.
        if self.d.e >= -500 && self.m + 1 < c.z.plain.len() && self.n < c.max && self.err < c.stop {
            let (w, h) = (&c.z.plain[self.m], self.d.hi().m * pow2i(self.d.e.min(1000)));
            let (x, y) = (w[0] + h.re, w[2] + h.im);
            let far = x.abs() + y.abs() > 1.5 * (h.re.abs() + h.im.abs());
            if far && x * x + y * y < c.bailout * c.bailout * (1.0 - BAND) {
                return None;
            }
        }
        let z = self.z_near(c);
        let mut full = z.add(self.d);
        let size = |x: CxDd| FloatExp::new(x.hi().m.norm_sqr(), 2 * x.e);
        if self.m + 1 >= c.z.plain.len() || size(full) < size(self.d) {
            // Fermeture de période : `Z` peut être minuscule.
            let z = c.exact(self.m);
            full = z.add(self.d);
            if c.track {
                self.err = self.err + (z.hi().l1() + full.hi().l1()) * U_DD;
            }
            (self.d, self.m) = (full, 0);
        }
        let (a, b) = full.to_dd();
        let (n2, b2) = (a.hi * a.hi + b.hi * b.hi, c.bailout * c.bailout);
        let escaped = if (n2 - b2).abs() > BAND * b2 {
            !(n2 < b2)
        } else {
            a.sqr().add(b.sqr()).sub(Dd::from_f64(b2)).hi >= 0.0
        };
        let z = Complex64::new(a.hi, b.hi);
        if !(self.err < c.stop) {
            return Some((self.n, z, f32::INFINITY));
        }
        (escaped || self.n >= c.max).then(|| (self.n, z, self.err.to_f64() as f32))
    }

    /// `Z[m]` : le f64 suffit, sauf minuscule.
    #[inline(always)]
    fn z_near(&self, c: &Ctx) -> CxDd {
        let z = c.z.plain[self.m];
        if z[0].abs().max(z[2].abs()) < 1e-150 {
            return c.exact(self.m);
        }
        CxDd::new(Dd { hi: z[0], lo: z[1] }, Dd { hi: z[2], lo: z[3] }, 0)
    }

    /// Saut, et sa pente ; `None` : aucun ne convient.
    #[inline(always)]
    fn jump(&mut self, c: &Ctx) -> Option<FloatExp> {
        let h = self.d.hi();
        let node = c.table.lookup(self.m, FloatExp::new(h.m.norm_sqr(), 2 * h.e))?;
        let (n, m) = (self.n + node.l, self.m + node.l as usize);
        if n > c.max || m >= c.z.plain.len() || !(self.err * 2.0 <= node.r) {
            return None;
        }
        let (next, moved, slope) = if c.table.high {
            node.apply_high(self.d, self.dc, self.err)
        } else {
            let (next, moved) = node.apply_dd(self.d, self.dc);
            (next, moved, node.slope)
        };
        // Saut qui peut passer par-dessus l'évasion : pas direct.
        let w = c.z.plain[m];
        if !((w[0] * w[0] + w[2] * w[2]).sqrt() * (1.0 + 1e-15) + moved.to_f64() < c.bailout * (1.0 - BAND)) {
            return None;
        }
        let slope = FloatExp::new(slope, node.a.e);
        if c.track {
            let local = moved * (c.table.epsilon * node.l as f64 + 2.0 * GAMMA_DD);
            self.err = self.err * slope + local;
        }
        (self.n, self.m, self.d) = (n, m, next);
        Some(slope)
    }

    fn step(&mut self, c: &Ctx) {
        let (z, d) = (self.z_near(c), self.d);
        let two_z = CxDd { e: z.e + 1, ..z };
        if c.track {
            let h = d.hi().l1();
            let local = (two_z.hi().l1() * h + h * h + self.dc.hi().l1()) * GAMMA_DD;
            self.err = self.err * (z.add(d).hi().abs() * 2.0 + self.err) + local;
        }
        self.d = two_z.add(d).mul(d).add(self.dc);
        (self.n, self.m) = (self.n + 1, self.m + 1);
    }

    /// Mène le pixel jusqu'à un pas ordinaire (`None`) ou à sa fin.
    #[inline(always)]
    fn settle(&mut self, c: &Ctx) -> Option<LaneResult> {
        loop {
            if !(c.table.aligned(self.m) && self.jump(c).is_some()) {
                if self.d.e >= ORDINARY {
                    return None;
                }
                self.step(c);
            }
            if let Some(r) = self.arrive(c) {
                return Some(r);
            }
        }
    }
}

/// Mène seul le pixel central depuis la fin de la référence ([`super::central`]).
pub(super) fn central(
    z: DdOrbit,
    table: &QuadTableExp<FineDd>,
    limits: &PixelLoopLimits,
    start: &super::Start,
) -> Result<(u32, Complex64), bool> {
    let stop = FloatExp::from_f64(reliability_runaway());
    let c = Ctx { z, table, reach: &[], max: limits.iteration_max, bailout: limits.bailout, track: true, stop };
    let last = z.exact.len() - 1;
    let mut p = Px::new(0, CxDd::ZERO);
    (p.n, p.d) = (last as u32, c.exact(last));
    p.err = start.err + p.d.hi().l1() * U_DD;
    // Part de la borne due à l'erreur de départ : ce qu'un étage plus précis, qui lit
    // la même référence, aurait au moins.
    let mut from_ref = start.err;
    loop {
        let (near, size) = (c.exact(p.m).add(p.d).hi().abs().to_f64(), p.err.to_f64());
        if size > 1e-3 && from_ref.to_f64() > 0.9 * size {
            return Err(true);
        }
        // Dans la bande d'erreur du cercle, l'évasion n'est pas déterminée.
        if (near - c.bailout).abs() <= size + 1e-12 * c.bailout {
            return Err(false);
        }
        if let Some((n, w, bound)) = p.arrive(&c) {
            let sure = bound.is_finite() && (n >= c.max || size < 0.01 * w.norm());
            return if sure { Ok((n, w)) } else { Err(false) };
        }
        let (before, m) = (p.err, p.m);
        let full = c.exact(m).add(p.d).hi().abs();
        // Un saut ne quitte pas le voisinage de la référence : sa pente vaut celle de
        // `marks` à un facteur bien moindre que 4 près.
        let jumped = if c.table.aligned(m) { p.jump(&c) } else { None };
        let (slope, added) = match jumped {
            Some(slope) => (slope, start.marks[(p.m - 1) >> 5] * 4.0),
            None => {
                p.step(&c);
                let w = &c.z.plain[p.m];
                (full * 2.0 + before, start.unit * (w[0].abs() + w[2].abs() + start.c_abs))
            }
        };
        from_ref = from_ref * slope;
        p.err = p.err + added;
    }
}

/// Version portable de [`rounds::drive`].
fn drive<const M: u8>(c: &Ctx, dcs: &[ComplexDDExp], queue: &AtomicUsize) -> Vec<(usize, LaneResult)> {
    let zero = <DdV<L, M> as LaneNum<L>>::splat(Dd::ZERO);
    let (mut dr, mut di, mut cr, mut ci) = (zero, zero, zero, zero);
    let mut px = [Px::new(FREE, CxDd::ZERO); L];
    // Borne d'une voie en f64 : `|δ| ≥ 2⁻³⁸⁰`, elle y tient toujours.
    let mut err = [0.0f64; L];
    // Voies à servir hors du tour vectoriel.
    let mut call = [true; L];
    let mut drained = false;
    let mut out = Vec::new();
    loop {
        for l in 0..L {
            if !call[l] {
                continue;
            }
            let p = &mut px[l];
            if p.idx != FREE {
                let part = |v: &DdV<L, M>| Dd { hi: v.hi().0[l], lo: v.lo().0[l] };
                p.d = CxDd::new(part(&dr), part(&di), 0);
                p.err = FloatExp::from_f64(err[l]);
            }
            loop {
                if p.idx != FREE {
                    let Some(r) = p.settle(c) else { break };
                    out.push((p.idx, r));
                }
                let next = if drained { dcs.len() } else { queue.fetch_add(1, Ordering::Relaxed) };
                let Some(&dc) = dcs.get(next) else {
                    drained = true;
                    *p = Px::new(FREE, CxDd::ZERO);
                    break;
                };
                *p = Px::new(next, CxDd::from_exp(dc));
                let (re, im) = p.dc.to_dd();
                cr.set_lane(l, re);
                ci.set_lane(l, im);
            }
            let (re, im) = p.d.to_dd();
            dr.set_lane(l, re);
            di.set_lane(l, im);
            err[l] = p.err.to_f64();
            call[l] = false;
        }
        if px.iter().all(|p| p.idx == FREE) {
            return out;
        }
        // δ' = (2Z + δ)·δ + dc.
        let mut z = [[0.0f64; L]; 4];
        for l in 0..L {
            let w = &c.z.plain[px[l].m];
            for k in 0..4 {
                z[k][l] = w[k];
            }
        }
        let two = V::<L>::splat(2.0);
        let zr = DdV::<L, M>::from_parts(V(z[0]) * two, V(z[1]) * two);
        let zi = DdV::<L, M>::from_parts(V(z[2]) * two, V(z[3]) * two);
        let (pr, pi) = (add_fast(zr, dr), add_fast(zi, di));
        let nr = add_fast(add_fast(pr.mul(dr), pi.mul(di).neg()), cr);
        let ni = add_fast(add_fast(pr.mul(di), pi.mul(dr)), ci);
        let mut e2 = [0.0; L];
        for l in 0..L {
            let (x, y) = (z[0][l] + dr.hi().0[l], z[2][l] + di.hi().0[l]);
            let d1 = dr.hi().0[l].abs() + di.hi().0[l].abs();
            let local = GAMMA_DD * (2.0 * (z[0][l].abs() + z[2][l].abs()) * d1 + d1 * d1);
            e2[l] = err[l] * (2.0 * (x * x + y * y).sqrt() + err[l]) + local;
        }
        (dr, di) = (nr, ni);
        let (len, inner) = (c.z.plain.len(), c.bailout * c.bailout * (1.0 - BAND));
        for l in 0..L {
            let p = &mut px[l];
            if p.idx == FREE {
                p.m = 0;
                continue;
            }
            err[l] = if c.track { e2[l] } else { 0.0 };
            (p.n, p.m) = (p.n + 1, p.m + 1);
            let w = &c.z.plain[p.m];
            let (u, v) = (dr.hi().0[l], di.hi().0[l]);
            let (x, y) = (w[0] + u, w[2] + v);
            let d1 = u.abs() + v.abs();
            // Rebase possible : |Z + δ|₁ < √2·|δ|₁.
            let near = x.abs() + y.abs() < 1.5 * d1;
            let event = near
                | (p.m + 1 >= len)
                | (p.n >= c.max)
                | !(x * x + y * y < inner)
                | !(err[l] < 1e30);
            if event {
                p.d = CxDd::new(Dd { hi: u, lo: dr.lo().0[l] }, Dd { hi: v, lo: di.lo().0[l] }, 0);
                p.err = FloatExp::from_f64(if err[l].is_nan() { f64::MAX } else { err[l].min(f64::MAX) });
                if let Some(r) = p.arrive(c) {
                    out.push((p.idx, r));
                    p.idx = FREE;
                    call[l] = true;
                    continue;
                }
                let (re, im) = p.d.to_dd();
                dr.set_lane(l, re);
                di.set_lane(l, im);
                err[l] = p.err.to_f64();
            }
            call[l] = c.table.aligned(p.m) || dr.hi().0[l].abs().max(di.hi().0[l].abs()) < pow2i(ORDINARY + 1);
        }
    }
}

/// Un fil : points de `queue` jusqu'à épuisement.
pub(super) fn worker(
    z: DdOrbit,
    (table, reach): (&QuadTableExp<FineDd>, &[f64]),
    dcs: &[ComplexDDExp],
    queue: &AtomicUsize,
    limits: &PixelLoopLimits,
    track: bool,
) -> Vec<(usize, LaneResult)> {
    let stop = if track { FloatExp::from_f64(reliability_runaway()) } else { FloatExp::from_f64(f64::MAX) };
    let c = Ctx { z, table, reach, max: limits.iteration_max, bailout: limits.bailout, track, stop };
    #[cfg(target_arch = "x86_64")]
    if cfg!(all(target_feature = "avx2", target_feature = "fma")) || crate::fractal::eft::avx2_fma_dispatch() {
        // SAFETY : `avx2` et `fma` à la compilation, ou détectés.
        return unsafe { rounds::drive(&c, dcs, queue) };
    }
    drive::<0>(&c, dcs, queue)
}

#[cfg(target_arch = "x86_64")]
#[path = "pixel_loop_dd_rounds.rs"]
mod rounds;

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
pub(super) fn both_drives(
    z: DdOrbit,
    table: &QuadTableExp<FineDd>,
    dcs: &[ComplexDDExp],
    limits: &PixelLoopLimits,
) -> [Vec<(usize, LaneResult)>; 2] {
    let reach = table.reach(z.plain.len());
    let stop = FloatExp::from_f64(reliability_runaway());
    let c = Ctx { z, table, reach: &reach, max: limits.iteration_max, bailout: limits.bailout, track: true, stop };
    let queue = || AtomicUsize::new(0);
    // SAFETY : l'appelant a détecté `avx2` et `fma`.
    [drive::<0>(&c, dcs, &queue()), unsafe { rounds::drive(&c, dcs, &queue()) }]
}
