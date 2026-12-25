//! Rejeu d'une orbite dont le nombre de pas est CONNU, en voies vectorielles,
//! pour en tirer les canaux annexes (dérivée, pièges d'orbite, Wings).
//!
//! Connaître le compte supprime tout test par pas : les voies avancent par
//! blocs de `min(pas restants)`. Le z final rendu permet à l'appelant de
//! vérifier que l'orbite rejouée est bien celle du rendu.

use num_complex::Complex64;

use crate::fractal::bytecode::direct_simd::{LaneNum, V};
use crate::fractal::bytecode::{Op, Phase};
use crate::fractal::orbit_traps::{OrbitTrapType, WINGS_RADIUS_SQR, WINGS_SINH2};

/// Voies du rejeu.
pub(super) const LANES: usize = 8;

/// Ce qu'un rejeu accumule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Want {
    pub distance: bool,
    pub trap: Option<OrbitTrapType>,
}

/// Une formule est conforme si aucun opcode ne conjugue ni ne plie : une
/// dérivée complexe suffit. Sinon il faut les deux colonnes du jacobien.
pub(super) fn conformal(phases: &[Phase]) -> bool {
    let bends = |op: &Op| matches!(op, Op::AbsX | Op::AbsY | Op::NegX | Op::NegY);
    !phases.iter().any(|p| p.ops.iter().any(bends))
}

/// Canaux d'un pixel rejoué.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Replayed {
    pub z: Complex64,
    /// Point d'avant le dernier pas.
    pub before: Complex64,
    /// `|ẑᵀ·J|`, `J` = jacobien de z par rapport au pixel (= `|dz|` si conforme).
    pub stretch: f64,
    pub trap: f64,
    pub wings_sum: f64,
    pub wings_count: u32,
}

/// Orbite à rejouer : convention de `iterate_via_bytecode`.
#[derive(Clone, Copy)]
pub(super) struct Orbit<'a, S> {
    pub phases: &'a [Phase],
    /// Graine (Mandelbrot-like) ou constante (Julia).
    pub other: (S, S),
    pub julia: bool,
}

/// Accumulateurs f64 des canaux, une voie par pixel. `D` : 0 sans dérivée,
/// 1 conforme, 2 deux colonnes. `T` : pièges et Wings.
#[derive(Clone, Copy)]
pub(super) struct Acc<const L: usize, const D: u8, const T: bool> {
    /// Colonnes ∂z/∂x et ∂z/∂y (la seconde seulement si `D == 2`).
    dx: [V<L>; 2],
    dy: [V<L>; 2],
    trap: V<L>,
    wsum: V<L>,
    wcount: V<L>,
}

impl<const L: usize, const D: u8, const T: bool> Acc<L, D, T> {
    #[inline(always)]
    pub fn new() -> Self {
        let zero = V::splat(0.0);
        Self { dx: [zero; 2], dy: [zero; 2], trap: V::splat(f64::INFINITY), wsum: zero, wcount: zero }
    }

    /// Voie `l` au départ de l'orbite. Un départ fixe (Mandelbrot-like) ne dit
    /// rien du pixel : z₀ = 0 donnait une distance nulle à tout piège passant
    /// par l'origine, donc une image sans piège.
    #[inline(always)]
    pub fn start(&mut self, l: usize, julia: bool, z: Complex64, trap: Option<OrbitTrapType>) {
        self.dx[0].0[l] = if julia { 1.0 } else { 0.0 };
        self.dx[1].0[l] = 0.0;
        self.dy[0].0[l] = 0.0;
        self.dy[1].0[l] = if julia { 1.0 } else { 0.0 };
        self.trap.0[l] = f64::INFINITY;
        (self.wsum.0[l], self.wcount.0[l]) = (0.0, 0.0);
        if T {
            let mut one = Acc::<1, 0, true>::new();
            one.point(V([z.re]), V([z.im]), trap, julia);
            self.trap.0[l] = one.trap.0[0];
            self.wsum.0[l] = one.wsum.0[0];
            self.wcount.0[l] = one.wcount.0[0];
        }
    }

    /// Dérivée d'une phase, d'après le z de DÉBUT de phase (`x`, `y`).
    #[inline(always)]
    pub fn derive(&mut self, phase: &Phase, mut x: V<L>, mut y: V<L>, julia: bool) {
        if D == 0 {
            return;
        }
        let columns = if D == 2 { 2 } else { 1 };
        let (mut sx, mut sy, mut sdx, mut sdy) = (x, y, self.dx, self.dy);
        let two = V::splat(2.0);
        for op in &phase.ops {
            match op {
                Op::Sqr => {
                    for k in 0..columns {
                        let (a, b) = (self.dx[k], self.dy[k]);
                        self.dx[k] = (x * a - y * b) * two;
                        self.dy[k] = (x * b + y * a) * two;
                    }
                    (x, y) = (x * x - y * y, x * y + y * x);
                }
                Op::Mul => {
                    for k in 0..columns {
                        let (a, b) = (self.dx[k], self.dy[k]);
                        self.dx[k] = (sx * a - sy * b) + (x * sdx[k] - y * sdy[k]);
                        self.dy[k] = (sx * b + sy * a) + (x * sdy[k] + y * sdx[k]);
                    }
                    (x, y) = (x * sx - y * sy, x * sy + y * sx);
                }
                Op::Store => (sx, sy, sdx, sdy) = (x, y, self.dx, self.dy),
                Op::AbsX => {
                    for k in 0..columns {
                        self.dx[k] = self.dx[k].neg_where_negative(x);
                    }
                    x = x.abs();
                }
                Op::AbsY => {
                    for k in 0..columns {
                        self.dy[k] = self.dy[k].neg_where_negative(y);
                    }
                    y = y.abs();
                }
                Op::NegX => {
                    for k in 0..columns {
                        self.dx[k] = -self.dx[k];
                    }
                    x = -x;
                }
                Op::NegY => {
                    for k in 0..columns {
                        self.dy[k] = -self.dy[k];
                    }
                    y = -y;
                }
                Op::Rot { cos_theta, sin_theta } => {
                    let (u, v) = (V::splat(*cos_theta), V::splat(*sin_theta));
                    for k in 0..columns {
                        let (a, b) = (self.dx[k], self.dy[k]);
                        (self.dx[k], self.dy[k]) = (a * u - b * v, a * v + b * u);
                    }
                    (x, y) = (x * u - y * v, x * v + y * u);
                }
                Op::Add => {
                    if !julia {
                        self.dx[0] = self.dx[0] + V::splat(1.0);
                        if D == 2 {
                            self.dy[1] = self.dy[1] + V::splat(1.0);
                        }
                    }
                }
            }
        }
    }

    /// Point de l'orbite ; `counts` : il compte pour le piège.
    #[inline(always)]
    pub fn point(&mut self, x: V<L>, y: V<L>, trap: Option<OrbitTrapType>, counts: bool) {
        if !T {
            return;
        }
        let min = |a: f64, b: f64| if b < a { b } else { a };
        if let (Some(trap), true) = (trap, counts) {
            let d = match trap {
                OrbitTrapType::Point => x * x + y * y,
                OrbitTrapType::Line { angle } => (V::splat(angle.sin()) * x + V::splat(-angle.cos()) * y).abs(),
                OrbitTrapType::Cross => x.abs().zip(y.abs(), min),
                OrbitTrapType::Circle { center, radius } => {
                    let (u, v) = (x - V::splat(center.re), y - V::splat(center.im));
                    ((u * u + v * v).sqrt() - V::splat(radius)).abs()
                }
            };
            self.trap = self.trap.zip(d, min);
        }
        // Wings : moyenne de √(sinh²x + sinh²y) sur les points du disque |z| ≤ 2.
        let (x2, y2) = (x * x, y * y);
        let sinh2 = |t: V<L>| {
            let mut p = V::splat(WINGS_SINH2[0]);
            for &c in &WINGS_SINH2[1..] {
                p = p * t + V::splat(c);
            }
            p * t
        };
        let inside = (x2 + y2).map(|n| if n <= WINGS_RADIUS_SQR { 1.0 } else { 0.0 });
        let s = (sinh2(x2) + sinh2(y2)).sqrt().zip(inside, |s, i| if i != 0.0 { s } else { 0.0 });
        self.wsum = self.wsum + s;
        self.wcount = self.wcount + inside;
    }

    #[inline(always)]
    pub fn finish(&self, l: usize, before: Complex64, z: Complex64, trap: Option<OrbitTrapType>) -> Replayed {
        let dot = |k: usize| z.re * self.dx[k].0[l] + z.im * self.dy[k].0[l];
        let stretch = match D {
            0 => 0.0,
            1 => self.dx[0].0[l].hypot(self.dy[0].0[l]),
            _ => dot(0).hypot(dot(1)) / z.norm(),
        };
        let raw = self.trap.0[l];
        Replayed {
            z,
            before,
            stretch,
            trap: if matches!(trap, Some(OrbitTrapType::Point)) { raw.sqrt() } else { raw },
            wings_sum: self.wsum.0[l],
            wings_count: self.wcount.0[l] as u32,
        }
    }
}

/// Rejoue `steps[i]` itérations du point `i`.
#[inline(always)]
fn lanes<N: LaneNum<L>, const L: usize, const D: u8, const T: bool>(
    orbit: Orbit<'_, N::Scalar>,
    points: &[(N::Scalar, N::Scalar)],
    steps: &[u32],
    trap: Option<OrbitTrapType>,
    out: &mut [Replayed],
) {
    const FREE: usize = usize::MAX;
    let Orbit { phases, other, julia } = orbit;
    let cycle = phases.len();
    let at = |p: (V<L>, V<L>), l: usize| Complex64::new(p.0 .0[l], p.1 .0[l]);
    let mut before = (V::splat(0.0), V::splat(0.0));
    let hi = |s: N::Scalar| N::splat(s).hi().0[0];
    let mut idx = [FREE; L];
    let mut left = [0u32; L];
    let (mut x, mut y) = (N::splat(other.0), N::splat(other.1));
    let (mut cx, mut cy) = (x, y);
    let mut acc = Acc::<L, D, T>::new();
    let (mut next, mut phase) = (0usize, 0usize);
    loop {
        for l in 0..L {
            // Le bloc s'arrête à la première voie finie : `before` est à jour.
            if idx[l] != FREE && left[l] == 0 {
                out[idx[l]] = acc.finish(l, at(before, l), at((x.hi(), y.hi()), l), trap);
                idx[l] = FREE;
            }
            // Les voies partagent la phase courante : recharge en début de cycle.
            if idx[l] == FREE && phase == 0 && next < points.len() {
                let p = points[next];
                let (z0, c) = if julia { (p, other) } else { (other, p) };
                x.set_lane(l, z0.0);
                y.set_lane(l, z0.1);
                cx.set_lane(l, c.0);
                cy.set_lane(l, c.1);
                acc.start(l, julia, Complex64::new(hi(z0.0), hi(z0.1)), trap);
                (idx[l], left[l]) = (next, steps[next]);
                next += 1;
            }
        }
        let active = (0..L).filter(|&l| idx[l] != FREE).map(|l| left[l]).min();
        let Some(mut block) = active else {
            if next >= points.len() {
                return;
            }
            phase = 0;
            continue;
        };
        if cycle > 1 {
            block = block.min((cycle - phase) as u32);
        }
        for _ in 0..block {
            let p = &phases[phase];
            before = (x.hi(), y.hi());
            acc.derive(p, before.0, before.1, julia);
            let (mut sx, mut sy) = (x, y);
            for op in &p.ops {
                match op {
                    Op::Sqr => (x, y) = (x.sqr().sub(y.sqr()), x.mul(y).twice()),
                    Op::Mul => (x, y) = (x.mul(sx).sub(y.mul(sy)), x.mul(sy).add(y.mul(sx))),
                    Op::Store => (sx, sy) = (x, y),
                    Op::AbsX => x = x.abs(),
                    Op::AbsY => y = y.abs(),
                    Op::NegX => x = x.neg(),
                    Op::NegY => y = y.neg(),
                    Op::Rot { cos_theta, sin_theta } => {
                        let (u, v) = (N::from_f64(*cos_theta), N::from_f64(*sin_theta));
                        (x, y) = (x.mul(u).sub(y.mul(v)), x.mul(v).add(y.mul(u)));
                    }
                    Op::Add => (x, y) = (x.add(cx), y.add(cy)),
                }
            }
            acc.point(x.hi(), y.hi(), trap, true);
            phase = if phase + 1 == cycle { 0 } else { phase + 1 };
        }
        for l in 0..L {
            if idx[l] != FREE {
                left[l] -= block;
            }
        }
    }
}

#[inline(always)]
fn select<N: LaneNum<LANES>>(
    orbit: Orbit<'_, N::Scalar>,
    points: &[(N::Scalar, N::Scalar)],
    steps: &[u32],
    want: Want,
    out: &mut [Replayed],
) {
    match (want.distance, want.trap.is_some()) {
        (true, false) if conformal(orbit.phases) => lanes::<N, LANES, 1, false>(orbit, points, steps, None, out),
        (true, false) => lanes::<N, LANES, 2, false>(orbit, points, steps, None, out),
        (false, _) => lanes::<N, LANES, 0, true>(orbit, points, steps, want.trap, out),
        (true, true) => lanes::<N, LANES, 2, true>(orbit, points, steps, want.trap, out),
    }
}

/// Point d'entrée d'une arithmétique, avec sa copie AVX2 + FMA pour les
/// binaires baseline (mêmes opérations IEEE, mêmes bits).
macro_rules! replay_entry {
    ($name:ident, $avx2:ident, $num:ty, $num_fma:ty) => {
        pub(super) fn $name(
            orbit: Orbit<'_, <$num as LaneNum<LANES>>::Scalar>,
            points: &[(<$num as LaneNum<LANES>>::Scalar, <$num as LaneNum<LANES>>::Scalar)],
            steps: &[u32],
            want: Want,
        ) -> Vec<Replayed> {
            assert_eq!(points.len(), steps.len());
            let mut out = vec![Replayed::default(); points.len()];
            #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
            if crate::fractal::eft::avx2_fma_dispatch() {
                // SAFETY : `avx2` et `fma` présents (détection `cpuid`, lue une fois).
                unsafe { $avx2(orbit, points, steps, want, &mut out) };
                return out;
            }
            select::<$num>(orbit, points, steps, want, &mut out);
            out
        }

        #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
        #[target_feature(enable = "avx2,fma")]
        fn $avx2(
            orbit: Orbit<'_, <$num as LaneNum<LANES>>::Scalar>,
            points: &[(<$num as LaneNum<LANES>>::Scalar, <$num as LaneNum<LANES>>::Scalar)],
            steps: &[u32],
            want: Want,
            out: &mut [Replayed],
        ) {
            select::<$num_fma>(orbit, points, steps, want, out);
        }
    };
}

use crate::fractal::bytecode::direct_simd::{DdV, QdV};
replay_entry!(replay_f64, replay_f64_avx2, V<LANES>, V<LANES>);
replay_entry!(replay_dd, replay_dd_avx2, DdV<LANES>, DdV<LANES, { crate::fractal::bytecode::direct_simd::TP_FMA }>);
replay_entry!(replay_qd, replay_qd_avx2, QdV<LANES>, QdV<LANES, { crate::fractal::bytecode::direct_simd::TP_FMA }>);
