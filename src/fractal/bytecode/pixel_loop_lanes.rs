//! Perturbation f64 de Mandelbrot par voies : 8 pixels de front.
//!
//! La boucle mono-pixel (`pixel_loop`) est une chaîne de dépendance : le pas
//! direct attend le précédent. Ici chaque voie avance à son propre indice de
//! référence et fait EXACTEMENT la suite d'opérations de la boucle mono-pixel
//! tracée — même compte, même `z`, même borne d'erreur, bit pour bit (verrou
//! `lanes_match_single_pixel_loop_bit_for_bit`).
//!
//! Le tour vectoriel ne connaît que le pas direct et le rebase. Saut BLA, fin de
//! référence, sortie : un ÉVÉNEMENT, traité voie par voie en scalaire
//! ([`Px::settle`]). Le plus grand rayon BLA utilisable à chaque indice est rangé
//! avec l'orbite : savoir qu'aucun saut n'est possible ne coûte qu'une
//! comparaison, sans lire la table.
//!
//! La production saute par la table du second ordre ([`QuadTable`]), qui laisse 4 à
//! 10 fois moins de pas directs ; la table linéaire de la boucle mono-pixel sert
//! le verrou bit à bit.
//!
//! Les pixels voisins font d'abord leur chemin commun d'un bloc ([`trunk`]) ; une voie
//! reprend chacun là où il s'en sépare.

use num_complex::Complex64;
use std::sync::atomic::{AtomicBool, Ordering};

use super::bla_dual::{BlaTableUnified, BLA_SKIP_LEVELS};
use super::bla_quad::{self, QuadTable};
use super::bla_quad_exp::Cx;
use super::pixel_loop::PixelLoopLimits;
use super::trunk::{self, Block, Hop, Path, Start};
use super::reliability::{ShadowTracker, StepCount, StepObserver, GAMMA, U};
use crate::fractal::perturbation::orbit::ReferenceOrbit;
use crate::fractal::perturbation::types::{pow2i, FloatExp};

const L: usize = 8;

/// Orbite et rayons d'une frame, par indice : `[re, im, r²max, 0]`.
pub(crate) struct LaneReference {
    at: Vec<[f64; 4]>,
    atom_truncated: bool,
}

/// Résultat d'un pixel : `exhausted` = référence épuisée avant le plafond.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LanePixel {
    pub iteration: u32,
    pub z: Complex64,
    pub bound: f32,
    pub exhausted: bool,
}

/// Table de sauts d'une frame.
#[derive(Clone, Copy)]
pub(crate) enum Jumps<'a> {
    Linear(&'a BlaTableUnified),
    Quad(&'a QuadTable<Complex64>),
}

impl LaneReference {
    /// `None` : référence périodique, trop courte, ou qui ne part pas de 0.
    pub(crate) fn new(orbit: &ReferenceOrbit, bla: Jumps) -> Option<Self> {
        let z = &orbit.z_ref_f64;
        if z.len() < 4 || orbit.cycle_period != 0 || z[0] != Complex64::new(0.0, 0.0) {
            return None;
        }
        let at = match bla {
            Jumps::Linear(bla) => reach_by_index(z, Some(bla)),
            Jumps::Quad(table) => {
                let mut at = reach_by_index(z, None);
                table.for_each_radius(|m, r2| at[m][2] = at[m][2].max(r2));
                at
            }
        };
        Some(Self { at, atom_truncated: orbit.atom_truncated })
    }
}

/// Orbite et plus grand r² d'un saut par indice : `[re, im, r²max, 0]` (`−1` :
/// aucun saut).
pub(crate) fn reach_by_index(z: &[Complex64], bla: Option<&BlaTableUnified>) -> Vec<[f64; 4]> {
    let mut at: Vec<[f64; 4]> = z.iter().map(|z| [z.re, z.im, -1.0, 0.0]).collect();
    let levels = bla.map_or(&[][..], |b| &b.levels);
    // Mêmes niveaux que `lookup` : tous ceux qui sont alignés sur l'indice.
    for (level, nodes) in levels.iter().enumerate().skip(BLA_SKIP_LEVELS) {
        for (k, node) in nodes.iter().enumerate() {
            if let Some(a) = at.get_mut(k << level) {
                a[2] = a[2].max(node.r2);
            }
        }
    }
    at
}

/// Réglages communs aux pixels d'un appel.
struct Ctx<'a> {
    r: &'a LaneReference,
    bla: Jumps<'a>,
    max: u32,
    bailout_sqr: f64,
    epsilon: f64,
}

/// État d'une voie entre deux tours vectoriels.
#[derive(Clone, Copy)]
struct Px {
    idx: usize,
    n: u32,
    m: usize,
    delta: Complex64,
    dc: Complex64,
    track: ShadowTracker,
    /// `|Z[m] + δ|²` et `|δ|²`.
    z_sqr: f64,
    d_sqr: f64,
    exhausted: bool,
}

impl Px {
    fn new(idx: usize, dc: Complex64, epsilon: f64) -> Self {
        Px {
            idx,
            n: 0,
            m: 0,
            delta: Complex64::new(0.0, 0.0),
            dc,
            track: ShadowTracker::new(dc, epsilon),
            z_sqr: 0.0,
            d_sqr: 0.0,
            exhausted: false,
        }
    }

    #[inline(always)]
    fn z_ref(&self, c: &Ctx) -> Complex64 {
        let a = c.r.at[self.m.min(c.r.at.len() - 1)];
        Complex64::new(a[0], a[1])
    }

    #[inline(always)]
    fn busy(&self) -> bool {
        self.idx != usize::MAX
    }

    fn result(&self, c: &Ctx) -> LanePixel {
        LanePixel {
            iteration: self.n,
            z: self.z_ref(c) + self.delta,
            bound: self.track.error_bound(),
            exhausted: self.exhausted,
        }
    }

    /// Mène la voie jusqu'à ce qu'un pas direct ordinaire soit possible
    /// (`true`), ou jusqu'à la fin du pixel (`false`).
    #[inline(always)]
    fn settle(&mut self, c: &Ctx) -> bool {
        loop {
            // (`NaN` compris.)
            if self.exhausted || self.n >= c.max || !(self.z_sqr < c.bailout_sqr) {
                return false;
            }
            let usable = c.r.at.get(self.m).is_some_and(|a| self.d_sqr < a[2]);
            if usable && self.jump(c) {
                continue;
            }
            if usable || self.m + 2 >= c.r.at.len() {
                count(2, 1);
                self.step(c);
                continue;
            }
            return true;
        }
    }

    /// Saut BLA : mêmes gardes que la boucle mono-pixel. `false` : refusé.
    #[inline(always)]
    fn jump(&mut self, c: &Ctx) -> bool {
        let bla = match c.bla {
            Jumps::Linear(bla) => bla,
            Jumps::Quad(table) => return self.quad_jump(c, table),
        };
        let Some(node) = bla.lookup(self.m, self.d_sqr) else { return false };
        let (n, m, len) = (self.n + node.l, self.m + node.l as usize, c.r.at.len());
        if n > c.max || m >= len || (c.r.atom_truncated && m + 1 >= len) {
            return false;
        }
        let (a, b, d, dc) = (node.a, node.b, self.delta, self.dc);
        let ad = Complex64::new(a.m00 * d.re + a.m01 * d.im, a.m10 * d.re + a.m11 * d.im);
        let bd = Complex64::new(b.m00 * dc.re + b.m01 * dc.im, b.m10 * dc.re + b.m11 * dc.im);
        let cand = ad + bd;
        let z_sqr = (node.z_land + cand).norm_sqr();
        if node.l >= 2 && z_sqr >= c.bailout_sqr {
            return false;
        }
        self.track.bla(&a, &b, ad, bd, node.l);
        (self.n, self.m, self.delta) = (n, m, cand);
        self.z_sqr = if cand.is_finite() { z_sqr } else { f64::NAN };
        self.d_sqr = cand.norm_sqr();
        true
    }

    /// Saut du second ordre : mêmes gardes, et l'erreur accumulée doit tenir
    /// dans le rayon.
    #[inline(always)]
    fn quad_jump(&mut self, c: &Ctx, table: &QuadTable<Complex64>) -> bool {
        let (size, err) = (bla_quad::abs(self.delta) * table.up, self.track.err * table.up);
        let Some((node, l)) = table.longest(self.m, size) else { return false };
        let (n, m, len) = (self.n + l as u32, self.m + l, c.r.at.len());
        // Lu avant le nœud : les deux attentes se recouvrent.
        let Some(&z) = c.r.at.get(m) else { return false };
        // Borne emballée : le pixel sera refait, sa valeur se mène comme elle peut.
        let near = 2.0 * err <= node.r || !(self.track.err < 1e30);
        if n > c.max || m >= len || (c.r.atom_truncated && m + 1 >= len) || !near {
            return false;
        }
        let (d, dc) = (self.delta, self.dc);
        let (p, q, slope) = node.bend_high(d * table.up, dc * table.up, size, err);
        let (ad, bd) = ((node.a + p) * d, (node.b + q) * dc);
        let cand = ad + bd;
        let z_sqr = (Complex64::new(z[0], z[1]) + cand).norm_sqr();
        if z_sqr >= c.bailout_sqr {
            return false;
        }
        self.track.quad(slope, ad, bd, l as u32);
        (self.n, self.m, self.delta) = (n, m, cand);
        self.z_sqr = if cand.is_finite() { z_sqr } else { f64::NAN };
        self.d_sqr = cand.norm_sqr();
        true
    }

    /// Pas direct, fin de référence comprise.
    #[inline(always)]
    fn step(&mut self, c: &Ctx) {
        let two_z_delta = self.z_ref(c) * 2.0 * self.delta;
        self.track.direct(self.z_sqr, two_z_delta, self.d_sqr);
        self.delta = two_z_delta + self.delta * self.delta + self.dc;
        self.n += 1;
        self.m += 1;
        let z_ref = self.z_ref(c);
        let z = z_ref + self.delta;
        (self.z_sqr, self.d_sqr) = (z.norm_sqr(), self.delta.norm_sqr());
        if !self.delta.is_finite() {
            self.z_sqr = f64::NAN;
        } else if self.m + 1 >= c.r.at.len() && !c.r.atom_truncated {
            self.exhausted = self.n < c.max;
        } else if self.m + 1 >= c.r.at.len() || self.z_sqr < self.d_sqr {
            self.track.rebase(z_ref, z);
            (self.delta, self.m, self.d_sqr) = (z, 0, self.z_sqr);
        }
    }
}

/// Un pixel entre deux tours vectoriels, au tier de `P`.
trait Lane: Copy {
    type Point: Copy;
    type Ctx<'a>;
    fn new(idx: usize, c: &Self::Ctx<'_>, dc: Self::Point) -> Self;
    /// Pixel repris là où son tronc commun s'arrête.
    fn resume(c: &Self::Ctx<'_>, dc: Self::Point, s: &Start) -> Self;
    fn idle(c: &Self::Ctx<'_>) -> Self;
    fn settle(&mut self, c: &Self::Ctx<'_>) -> bool;
    fn result(&self, c: &Self::Ctx<'_>) -> LanePixel;
    fn put(&self, v: &mut Lanes, l: usize, c: &Self::Ctx<'_>);
    fn get(&mut self, v: &Lanes, l: usize);
    /// `(idx, n, m)`.
    fn place(&mut self) -> (&mut usize, &mut u32, &mut usize);
    /// `(référence, plafond, R²)`.
    fn frame<'a>(c: &'a Self::Ctx<'_>) -> (&'a [[f64; 4]], u32, f64);
}

impl Lane for Px {
    type Point = Complex64;
    type Ctx<'a> = Ctx<'a>;
    #[inline(always)]
    fn new(idx: usize, c: &Ctx, dc: Complex64) -> Self {
        Px::new(idx, dc, c.epsilon)
    }
    #[inline(always)]
    fn resume(c: &Ctx, dc: Complex64, s: &Start) -> Self {
        let mut p = Px::new(s.idx, dc, c.epsilon);
        let f = pow2i(s.e);
        (p.n, p.m, p.delta, p.track.err) = (s.n, s.m, s.delta * f, s.err * f);
        (p.z_sqr, p.d_sqr) = ((p.z_ref(c) + p.delta).norm_sqr(), p.delta.norm_sqr());
        p
    }
    fn idle(c: &Ctx) -> Self {
        Px::new(usize::MAX, Complex64::new(0.0, 0.0), c.epsilon)
    }
    #[inline(always)]
    fn settle(&mut self, c: &Ctx) -> bool {
        Px::settle(self, c)
    }
    fn result(&self, c: &Ctx) -> LanePixel {
        Px::result(self, c)
    }
    #[inline(always)]
    fn put(&self, v: &mut Lanes, l: usize, c: &Ctx) {
        v.put(l, self, c);
    }
    #[inline(always)]
    fn get(&mut self, v: &Lanes, l: usize) {
        v.get(l, self);
    }
    #[inline(always)]
    fn place(&mut self) -> (&mut usize, &mut u32, &mut usize) {
        (&mut self.idx, &mut self.n, &mut self.m)
    }
    #[inline(always)]
    fn frame<'a>(c: &'a Ctx<'_>) -> (&'a [[f64; 4]], u32, f64) {
        (&c.r.at, c.max, c.bailout_sqr)
    }
}

/// Voies en tableaux.
#[repr(C, align(32))]
struct Lanes {
    dr: [f64; L],
    di: [f64; L],
    cr: [f64; L],
    ci: [f64; L],
    zr: [f64; L],
    zi: [f64; L],
    zn: [f64; L],
    dn: [f64; L],
    err: [f64; L],
    dc_abs: [f64; L],
    /// Tous les bits à 1 : voie occupée (sinon aucun saut ne l'arrête).
    live: [u64; L],
    m: [u64; L],
}

impl Lanes {
    #[inline(always)]
    fn put(&mut self, l: usize, p: &Px, c: &Ctx) {
        let z = p.z_ref(c);
        (self.dr[l], self.di[l]) = (p.delta.re, p.delta.im);
        (self.cr[l], self.ci[l]) = (p.dc.re, p.dc.im);
        (self.zr[l], self.zi[l]) = (z.re, z.im);
        (self.zn[l], self.dn[l]) = (p.z_sqr, p.d_sqr);
        (self.err[l], self.dc_abs[l]) = (p.track.err, p.track.dc_abs());
        self.live[l] = if p.busy() { u64::MAX } else { 0 };
        self.m[l] = p.m as u64;
    }

    #[inline(always)]
    fn get(&self, l: usize, p: &mut Px) {
        p.m = self.m[l] as usize;
        p.delta = Complex64::new(self.dr[l], self.di[l]);
        (p.z_sqr, p.d_sqr) = (self.zn[l], self.dn[l]);
        p.track.err = self.err[l];
    }
}

/// Un pas direct et son rebase sur toutes les voies ; rend le masque de celles où
/// il se passe autre chose ensuite. Mêmes opérations IEEE, dans le même ordre,
/// que `pixel_loop` : aucune fusion multiplication-addition.
trait Round {
    fn round(v: &mut Lanes, at: &[[f64; 4]], bailout_sqr: f64) -> u32;
}

struct Portable;

impl Round for Portable {
    #[inline(always)]
    fn round(v: &mut Lanes, at: &[[f64; 4]], bailout_sqr: f64) -> u32 {
        let mut event = 0;
        for l in 0..L {
            let [ar, ai, rm, _] = at[v.m[l] as usize + 1];
            let (dr, di) = (v.dr[l], v.di[l]);
            let (tr, ti) = (v.zr[l] * 2.0, v.zi[l] * 2.0);
            let (pr, pi) = (tr * dr - ti * di, tr * di + ti * dr);
            let nr = pr + (dr * dr - di * di) + v.cr[l];
            let ni = pi + (dr * di + di * dr) + v.ci[l];
            let local = GAMMA * (pr.abs() + pi.abs() + v.dn[l] + v.dc_abs[l]);
            let err = v.err[l] * (2.0 * v.zn[l].sqrt() + v.err[l]) + local;
            let (zr, zi) = (ar + nr, ai + ni);
            let (zn, dn) = (zr * zr + zi * zi, nr * nr + ni * ni);
            let back = zn < dn;
            let pick = |a: f64, b: f64| if back { a } else { b };
            v.err[l] = pick(err + U * ((ar.abs() + ai.abs()) + (zr.abs() + zi.abs())), err);
            (v.dr[l], v.di[l]) = (pick(zr, nr), pick(zi, ni));
            (v.zr[l], v.zi[l]) = (pick(0.0, ar), pick(0.0, ai));
            (v.zn[l], v.dn[l]) = (zn, pick(zn, dn));
            v.m[l] = if back { 0 } else { v.m[l] + 1 };
            let reach = f64::from_bits(pick(at[0][2], rm).to_bits() & v.live[l]);
            event |= ((!(zn < bailout_sqr) | (v.dn[l] < reach)) as u32) << l;
        }
        event
    }
}

/// [`Portable`] en AVX2, deux moitiés de quatre voies.
#[cfg(target_arch = "x86_64")]
struct Avx2;

#[cfg(target_arch = "x86_64")]
impl Round for Avx2 {
    #[inline(always)]
    fn round(v: &mut Lanes, at: &[[f64; 4]], bailout_sqr: f64) -> u32 {
        use std::arch::x86_64::*;
        debug_assert!(v.m.iter().all(|&m| m + 1 < at.len() as u64));
        let mut event = 0;
        // SAFETY : AVX2 présent (seuls `iterate` et les verrous choisissent ce
        // type, après détection) ; `m + 1` est dans `at` : `run` rend
        // la main au plus tard quand `m + 2` en sort (`until`), et un rebase
        // ramène `m` à 0 ; tableaux de `L` éléments alignés sur 32 octets.
        unsafe {
            let sign = _mm256_set1_pd(-0.0);
            let abs = |x| _mm256_andnot_pd(sign, x);
            let (add, sub, mul) = (|a, b| _mm256_add_pd(a, b), |a, b| _mm256_sub_pd(a, b), |a, b| _mm256_mul_pd(a, b));
            for h in (0..L).step_by(4) {
                let get = |a: &[f64; L]| _mm256_load_pd(a.as_ptr().add(h));
                // Deux colonnes de 128 bits par voie, sans mélange coûteux.
                let row = |k: usize| at.as_ptr().add(v.m[h + k] as usize + 1) as *const f64;
                let (p0, p1, p2, p3) = (row(0), row(1), row(2), row(3));
                let pair = |a, b| _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(_mm_loadu_pd(a)), _mm_loadu_pd(b));
                let (z02, z13) = (pair(p0, p2), pair(p1, p3));
                let (ar, ai) = (_mm256_unpacklo_pd(z02, z13), _mm256_unpackhi_pd(z02, z13));
                let rm = _mm256_unpacklo_pd(pair(p0.add(2), p2.add(2)), pair(p1.add(2), p3.add(2)));

                let (dr, di, err) = (get(&v.dr), get(&v.di), get(&v.err));
                let (zr, zi) = (get(&v.zr), get(&v.zi));
                let (tr, ti) = (add(zr, zr), add(zi, zi));
                let (pr, pi) = (sub(mul(tr, dr), mul(ti, di)), add(mul(tr, di), mul(ti, dr)));
                let cross = mul(dr, di);
                let nr = add(add(pr, sub(mul(dr, dr), mul(di, di))), get(&v.cr));
                let ni = add(add(pi, add(cross, cross)), get(&v.ci));
                let local = mul(
                    _mm256_set1_pd(GAMMA),
                    add(add(add(abs(pr), abs(pi)), get(&v.dn)), get(&v.dc_abs)),
                );
                let root = _mm256_sqrt_pd(get(&v.zn));
                let err = add(mul(err, add(add(root, root), err)), local);
                let (zr, zi) = (add(ar, nr), add(ai, ni));
                let (zn, dn) = (add(mul(zr, zr), mul(zi, zi)), add(mul(nr, nr), mul(ni, ni)));
                let back = _mm256_cmp_pd::<_CMP_LT_OQ>(zn, dn);
                let set = |a: &mut [f64; L], x| _mm256_store_pd(a.as_mut_ptr().add(h), x);
                let m = v.m.as_mut_ptr().add(h) as *mut __m256i;
                let next = _mm256_add_epi64(_mm256_load_si256(m), _mm256_set1_epi64x(1));
                // Le rebase est rare (quelques-uns par pixel) : pas payé à chaque tour.
                let (mut dn, mut rm) = (dn, rm);
                if _mm256_movemask_pd(back) == 0 {
                    set(&mut v.err, err);
                    set(&mut v.dr, nr);
                    set(&mut v.di, ni);
                    set(&mut v.zr, ar);
                    set(&mut v.zi, ai);
                    _mm256_store_si256(m, next);
                } else {
                    let pick = |a, b| _mm256_blendv_pd(b, a, back);
                    let shift = mul(_mm256_set1_pd(U), add(add(abs(ar), abs(ai)), add(abs(zr), abs(zi))));
                    set(&mut v.err, pick(add(err, shift), err));
                    set(&mut v.dr, pick(zr, nr));
                    set(&mut v.di, pick(zi, ni));
                    set(&mut v.zr, _mm256_andnot_pd(back, ar));
                    set(&mut v.zi, _mm256_andnot_pd(back, ai));
                    _mm256_store_si256(m, _mm256_andnot_si256(_mm256_castpd_si256(back), next));
                    (dn, rm) = (pick(zn, dn), pick(_mm256_set1_pd(at[0][2]), rm));
                }
                set(&mut v.zn, zn);
                set(&mut v.dn, dn);
                let live = _mm256_load_pd(v.live.as_ptr().add(h) as *const f64);
                let out = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_NLT_UQ>(zn, _mm256_set1_pd(bailout_sqr)),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(dn, _mm256_and_pd(rm, live)),
                );
                event |= (_mm256_movemask_pd(out) as u32) << h;
            }
        }
        event
    }
}

/// Référence et sauts d'ordre 5, lus par le tronc commun.
struct Shared<'a, 'b> {
    c: &'a Ctx<'b>,
    table: &'a QuadTable<Complex64>,
    /// Exposant de `1/s`.
    up: i32,
}

impl Path for Shared<'_, '_> {
    fn len(&self) -> usize {
        self.c.r.at.len()
    }
    #[inline(always)]
    fn z(&self, m: usize) -> Cx {
        let a = &self.c.r.at[m];
        Cx::from_f64(Complex64::new(a[0], a[1]))
    }
    fn atom_truncated(&self) -> bool {
        self.c.r.atom_truncated
    }
    fn max(&self) -> u32 {
        self.c.max
    }
    fn bailout(&self) -> f64 {
        self.c.bailout_sqr.sqrt()
    }
    fn epsilon(&self) -> f64 {
        self.c.epsilon
    }
    #[inline(always)]
    fn hop(&self, m: usize, room: usize, cap: u32, need: FloatExp) -> Option<(Hop, u32)> {
        let steps = &self.table.steps;
        if !steps.aligned(m) {
            return None;
        }
        let need = need.mantissa * pow2i((need.exponent + self.up).min(1000));
        let (n, k) = steps.below(m, room, cap, |r| need < r)?;
        let x = |z| Cx::new(z, self.up);
        let (a, b) = (Cx::from_f64(n.a), Cx::from_f64(n.b));
        let r = FloatExp::new(n.r, -self.up);
        Some((Hop { a, b, c: x(n.c), d: x(n.d), e: x(n.e), r, high: n.high, l: n.l }, k))
    }
}

/// Départ de chaque pixel demandé, au bout de son tronc commun.
fn shared_starts(
    c: &Ctx,
    table: &QuadTable<Complex64>,
    blocks: &[Block<Complex64>],
    cancel: &AtomicBool,
) -> Option<Vec<Start>> {
    let exponent = |x: f64| Cx::from_f64(Complex64::new(x, 0.0)).e;
    let path = Shared { c, table, up: exponent(table.up) };
    let mut out = Vec::new();
    for b in blocks {
        let e = exponent(b.dcs.iter().fold(0.0, |t, z| z.re.abs().max(z.im.abs()).max(t))).max(-1000);
        let down = pow2i(-e);
        let at: Vec<_> = b.dcs.iter().map(|z| z * down).collect();
        trunk::starts(&path, &at, e, &b.wanted, &mut out, || cancel.load(Ordering::Relaxed))?;
    }
    Some(out)
}

/// Itère les pixels `dcs`, ensemble au début s'ils ont leurs pavés ([`trunk`]). `None`
/// si `cancel`.
pub(crate) fn iterate(
    r: &LaneReference,
    bla: Jumps,
    dcs: &[Complex64],
    limits: PixelLoopLimits,
    epsilon: f64,
    blocks: &[Block<Complex64>],
    cancel: &AtomicBool,
) -> Option<Vec<LanePixel>> {
    let c = Ctx { r, bla, max: limits.iteration_max, bailout_sqr: limits.bailout * limits.bailout, epsilon };
    let starts = match bla {
        Jumps::Quad(table) if !blocks.is_empty() => shared_starts(&c, table, blocks, cancel)?,
        _ => Vec::new(),
    };
    dispatch::<Px>(&c, dcs, &starts, cancel)
}

/// Pas d'un pixel par ces sauts (essai qui choisit entre eux et Harmonic LA).
pub(crate) fn count_steps(r: &LaneReference, bla: Jumps, dc: Complex64, limits: PixelLoopLimits) -> StepCount {
    let c = Ctx { r, bla, max: limits.iteration_max, bailout_sqr: limits.bailout * limits.bailout, epsilon: U };
    let mut p = Px::new(0, dc, U);
    let mut count = StepCount::default();
    while !p.exhausted && p.n < c.max && p.z_sqr < c.bailout_sqr {
        if r.at.get(p.m).is_some_and(|a| p.d_sqr < a[2]) && p.jump(&c) {
            count.jumps += 1;
        } else {
            p.step(&c);
            count.direct += 1;
        }
    }
    count
}

/// Limites que les voies respectent : aucun plafond de pas propre.
pub(crate) fn limits_supported(l: &PixelLoopLimits) -> bool {
    let free = |cap: u32| cap == 0 || cap >= l.iteration_max;
    free(l.max_perturb_iterations) && free(l.max_bla_steps)
}

/// [`run`] sur le meilleur jeu d'instructions du CPU.
fn dispatch<P: Lane>(c: &P::Ctx<'_>, dcs: &[P::Point], starts: &[Start], cancel: &AtomicBool) -> Option<Vec<LanePixel>> {
    #[cfg(target_arch = "x86_64")]
    if cfg!(all(target_feature = "avx2", target_feature = "fma")) || crate::fractal::eft::avx2_fma_dispatch() {
        // SAFETY : `avx2` et `fma` à la compilation, ou détectés.
        return unsafe { run_avx2::<P>(c, dcs, starts, cancel) };
    }
    run::<Portable, P>(c, dcs, starts, cancel)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn run_avx2<P: Lane>(c: &P::Ctx<'_>, dcs: &[P::Point], starts: &[Start], cancel: &AtomicBool) -> Option<Vec<LanePixel>> {
    run::<Avx2, P>(c, dcs, starts, cancel)
}

#[inline(always)]
fn run<R: Round, P: Lane>(c: &P::Ctx<'_>, dcs: &[P::Point], starts: &[Start], cancel: &AtomicBool) -> Option<Vec<LanePixel>> {
    const FREE: usize = usize::MAX;
    let (at, max, bailout_sqr) = P::frame(c);
    let mut out = vec![LanePixel::default(); dcs.len()];
    let idle = P::idle(c);
    let mut px = [idle; L];
    let zero = [0.0; L];
    let mut v = Lanes {
        dr: zero, di: zero, cr: zero, ci: zero, zr: zero, zi: zero, zn: zero, dn: zero, err: zero,
        dc_abs: zero, live: [0; L], m: [0; L],
    };
    // Tour courant ; pour chaque voie, celui de son dernier passage ici et celui
    // où elle doit y revenir (plafond, fin de référence si rien n'a rebasé).
    let (mut now, mut since, mut until) = (0u64, [0u64; L], [0u64; L]);
    let (mut next, mut live) = (0, 0usize);
    let mut event = (1u32 << L) - 1;
    loop {
        while event != 0 {
            let l = event.trailing_zeros() as usize;
            event &= event - 1;
            count(1, 1);
            let p = &mut px[l];
            if *p.place().0 != FREE {
                p.get(&v, l);
                *p.place().1 += (now - since[l]) as u32;
            }
            // Fin d'un pixel : la voie prend le suivant.
            while *p.place().0 == FREE || !p.settle(c) {
                let idx = *p.place().0;
                if idx != FREE {
                    out[idx] = p.result(c);
                    live -= 1;
                }
                if next == dcs.len() {
                    *p = idle;
                    break;
                }
                if cancel.load(Ordering::Relaxed) {
                    return None;
                }
                *p = match starts.get(next) {
                    Some(s) => P::resume(c, dcs[s.idx], s),
                    None => P::new(next, c, dcs[next]),
                };
                (next, live) = (next + 1, live + 1);
            }
            p.put(&mut v, l, c);
            let (idx, n, m) = p.place();
            let end = (at.len() - 2 - *m) as u64;
            (since[l], until[l]) = (now, now + if *idx != FREE { end.min((max - *n) as u64) } else { end });
        }
        if live == 0 {
            return Some(out);
        }
        let stop = until.iter().fold(u64::MAX, |a, &b| a.min(b));
        let from = now;
        while event == 0 && now < stop {
            event = R::round(&mut v, at, bailout_sqr);
            now += 1;
        }
        count(0, now - from);
        for l in 0..L {
            event |= ((until[l] <= now) as u32) << l;
        }
    }
}

#[path = "pixel_loop_lanes_exp.rs"]
pub(crate) mod exp;

#[cfg(test)]
static COUNTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[inline(always)]
fn count(_k: usize, _n: u64) {
    #[cfg(test)]
    COUNTS[_k].fetch_add(_n, Ordering::Relaxed);
}

#[cfg(test)]
#[path = "pixel_loop_lanes_tests.rs"]
mod tests;
