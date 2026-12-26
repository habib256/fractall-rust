//! Orbites chaotiques BORNÉES : prouver qu'elles ne s'évadent jamais au lieu
//! de les itérer jusqu'au plafond (2026-12-26).
//!
//! Hors des familles holomorphes, un ensemble de Mandelbrot à pliage (Buffalo,
//! Burning Ship, Celtic…) contient des régions pleines de paramètres dont
//! l'orbite est chaotique ET bornée. Aucun cycle à reconnaître, et chaque pas
//! coûte environ un bit : à 5 000 itérations ces pixels faisaient l'essentiel
//! du temps de correction, pour rendre… le plafond.
//!
//! Le plan est découpé en cases. Partant de celles qui contiennent l'orbite, on
//! ajoute toutes celles que leur image touche (arithmétique d'intervalles,
//! arrondie vers l'extérieur), jusqu'à ce que plus rien ne s'ajoute : l'ensemble
//! est alors envoyé dans lui-même. S'il tient dans le cercle d'évasion, aucune
//! orbite qui y entre n'en sort : le compte est le plafond, PROUVÉ, quel que
//! soit le plafond. Sinon rien n'est affirmé et le pixel suit les étages longs.
//!
//! Le même calcul vaut pour une boîte de paramètres : les pixels voisins sont
//! prouvés ensemble, puis séparés quand les cases deviennent fines.

use rayon::prelude::*;

use super::{Op, Phase};

/// Demi-côté du carré découpé : une orbite bornée de `z^d + c` (|c| ≤ 2, pliages
/// et rotations compris) ne dépasse pas 2.
const HALF: f64 = 2.0;
/// Élargissement de chaque image. Les valeurs intermédiaires restent sous 1e5
/// ([`supported`]) : leurs arrondis f64 pèsent moins de 1e-10.
const SLACK: f64 = 1e-9;
/// Cases par côté, du premier essai au dernier.
const COARSEST: usize = 64;
const FINEST: usize = 8192;
/// Part du coût des orbites qu'un essai peut dépenser.
const SHARE: f64 = 0.15;
/// Pixels de l'échantillon, et part de preuves en dessous de laquelle l'effort
/// diminue en proportion.
const SAMPLE: usize = 256;
const GOOD_HITS: f64 = 0.3;
/// Prix d'une case, en ns.
const CELL_NS: f64 = 32.0;

/// Intervalle fermé.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Iv(f64, f64);

impl Iv {
    #[inline(always)]
    fn add(self, o: Iv) -> Iv {
        Iv(self.0 + o.0, self.1 + o.1)
    }
    #[inline(always)]
    fn neg(self) -> Iv {
        Iv(-self.1, -self.0)
    }
    #[inline(always)]
    fn mul(self, o: Iv) -> Iv {
        let (a, b, c, d) = (self.0 * o.0, self.0 * o.1, self.1 * o.0, self.1 * o.1);
        Iv(a.min(b).min(c.min(d)), a.max(b).max(c.max(d)))
    }
    #[inline(always)]
    fn abs(self) -> Iv {
        let low = if self.0 <= 0.0 && self.1 >= 0.0 { 0.0 } else { self.0.abs().min(self.1.abs()) };
        Iv(low, self.0.abs().max(self.1.abs()))
    }
    #[inline(always)]
    fn square(self) -> Iv {
        let a = self.abs();
        Iv(a.0 * a.0, a.1 * a.1)
    }
    fn hull(self, v: f64) -> Iv {
        Iv(self.0.min(v), self.1.max(v))
    }
    fn width(self) -> f64 {
        self.1 - self.0
    }
}

/// Rectangle du plan complexe.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x: Iv,
    y: Iv,
}

impl Rect {
    fn around(points: impl Iterator<Item = (f64, f64)>) -> Rect {
        let none = Iv(f64::INFINITY, f64::NEG_INFINITY);
        points.fold(Rect { x: none, y: none }, |r, (x, y)| Rect { x: r.x.hull(x), y: r.y.hull(y) })
    }
    fn width(&self) -> f64 {
        self.x.width().max(self.y.width())
    }
    #[inline(always)]
    fn times(self, o: Rect) -> Rect {
        Rect {
            x: self.x.mul(o.x).add(self.y.mul(o.y).neg()),
            y: self.x.mul(o.y).add(self.y.mul(o.x)),
        }
    }
}

/// Rectangle contenant l'image de `z` par une phase, pour tout `c`.
#[inline(always)]
fn image(phase: &Phase, z: Rect, c: Rect) -> Rect {
    let (mut z, mut store) = (z, z);
    for op in &phase.ops {
        match op {
            Op::Sqr => {
                let xy = z.x.mul(z.y);
                z = Rect { x: z.x.square().add(z.y.square().neg()), y: xy.add(xy) };
            }
            Op::Store => store = z,
            Op::Mul => z = z.times(store),
            Op::Rot { cos_theta, sin_theta } => {
                z = z.times(Rect { x: Iv(*cos_theta, *cos_theta), y: Iv(*sin_theta, *sin_theta) });
            }
            Op::AbsX => z.x = z.x.abs(),
            Op::AbsY => z.y = z.y.abs(),
            Op::NegX => z.x = z.x.neg(),
            Op::NegY => z.y = z.y.neg(),
            Op::Add => z = Rect { x: z.x.add(c.x), y: z.y.add(c.y) },
        }
    }
    let slack = Iv(-SLACK, SLACK);
    Rect { x: z.x.add(slack), y: z.y.add(slack) }
}

/// La formule peut-elle avoir des orbites chaotiques bornées sur une région
/// pleine (pliage), et ses intermédiaires restent-ils petits ?
pub fn supported(phases: &[Phase]) -> bool {
    let folds = phases.iter().flat_map(|p| &p.ops).any(|op| matches!(op, Op::AbsX | Op::AbsY));
    let small = |p: &Phase| {
        p.ops.iter().filter(|op| matches!(op, Op::Sqr | Op::Mul)).count() <= 3
            && p.ops.iter().all(|op| !matches!(op, Op::Rot { cos_theta, sin_theta } if cos_theta.hypot(*sin_theta) > 2.0))
    };
    folds && phases.len() <= 8 && phases.iter().all(small)
}

/// Cases atteintes, un plan de bits par phase ; réutilisé d'un essai à l'autre.
#[derive(Default)]
struct Grid {
    bits: Vec<u64>,
    /// Cases dont l'image reste à ajouter : colonne, puis ligne (les lignes de
    /// la phase `p` commencent à `p·n`).
    stack: Vec<(u16, u16)>,
    /// Mots non nuls de `bits`, à effacer avant l'essai suivant (tout effacer
    /// coûterait plus que l'essai sur un petit ensemble).
    touched: Vec<u32>,
}

impl Grid {
    /// Ajoute les cases que `r` touche. `false` : `r` sort du carré ou du cercle.
    #[inline(always)]
    fn cover(&mut self, r: Rect, n: usize, phase: usize, bailout: f64) -> bool {
        let scale = n as f64 / (2.0 * HALF);
        let inside = r.x.0 > -HALF && r.y.0 > -HALF && r.x.1 < HALF && r.y.1 < HALF;
        let (x, y) = (r.x.abs().1, r.y.abs().1);
        if !inside || x * x + y * y >= bailout * bailout * (1.0 - 1e-12) {
            return false;
        }
        // (`scale` est une puissance de 2 et `v + HALF` arrondi à 4e-16 près :
        // couvert par SLACK.)
        let cell = |v: f64| (((v + HALF) * scale) as usize).min(n - 1);
        let (i0, i1) = (cell(r.x.0), cell(r.x.1));
        let words = n / 64;
        for j in cell(r.y.0)..=cell(r.y.1) {
            let line = phase * n + j;
            for k in i0 / 64..=i1 / 64 {
                let mut new = !0u64;
                if k == i0 / 64 {
                    new &= !0 << (i0 % 64);
                }
                if k == i1 / 64 {
                    new &= !0 >> (63 - i1 % 64);
                }
                let word = &mut self.bits[line * words + k];
                if *word == 0 {
                    self.touched.push((line * words + k) as u32);
                }
                new &= !*word;
                *word |= new;
                while new != 0 {
                    self.stack.push(((k * 64) as u16 + new.trailing_zeros() as u16, line as u16));
                    new &= new - 1;
                }
            }
        }
        true
    }

    /// Les orbites issues de `z`, pour tout paramètre de `c`, restent-elles
    /// dans un ensemble de cases (`n` par côté) envoyé dans lui-même ? `budget` :
    /// cases encore permises, diminué de celles traitées.
    fn trapped(&mut self, phases: &[Phase], mut z: Rect, c: Rect, bailout: f64, n: usize, budget: &mut usize) -> bool {
        let cell = 2.0 * HALF / n as f64;
        for w in self.touched.drain(..) {
            self.bits[w as usize] = 0;
        }
        let words = phases.len() * n * (n / 64);
        if self.bits.len() < words {
            self.bits.resize(words, 0);
        }
        self.stack.clear();
        // Le début de l'orbite, hors de l'ensemble limite, coûterait des cases :
        // suivi tant que son rectangle reste petit.
        let mut phase = 0;
        for _ in 0..1000 {
            let next = image(&phases[phase], z, c);
            if !(next.width() < cell / 4.0) {
                break;
            }
            let (x, y) = (next.x.abs().1, next.y.abs().1);
            if x.max(y) >= HALF || x * x + y * y >= bailout * bailout * (1.0 - 1e-12) {
                return false;
            }
            (z, phase) = (next, (phase + 1) % phases.len());
        }
        if !self.cover(z, n, phase, bailout) {
            return false;
        }
        while let Some((i, line)) = self.stack.pop() {
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            let (phase, j) = (line as usize / n, line as usize % n);
            let side = |k: usize| Iv(k as f64 * cell - HALF, (k + 1) as f64 * cell - HALF);
            let r = image(&phases[phase], Rect { x: side(i as usize), y: side(j) }, c);
            if !self.cover(r, n, (phase + 1) % phases.len(), bailout) {
                return false;
            }
        }
        true
    }
}

/// Pixel à prouver : abscisse et ordonnée dans l'image, point du plan.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub at: (u32, u32),
    pub point: (f64, f64),
}

/// Ce qu'un essai regarde.
#[derive(Clone, Copy)]
pub struct Search<'a> {
    pub phases: &'a [Phase],
    /// Le point est `z₀` et `other` le paramètre ; sinon l'inverse.
    pub julia: bool,
    pub other: (f64, f64),
    pub bailout: f64,
    /// Coût (ns) d'un de ces pixels par les étages longs.
    pub pixel_ns: f64,
    pub cancel: &'a std::sync::atomic::AtomicBool,
}

impl Search<'_> {
    /// Pixels de `pixels` dont l'orbite est prouvée bornée. Déterministe : ni le
    /// nombre de fils ni la durée n'y entrent.
    pub fn prove(&self, pixels: Vec<Candidate>) -> Vec<Candidate> {
        if pixels.is_empty() || !supported(self.phases) {
            return Vec::new();
        }
        // Au bord d'une vue zoomée tout s'évade, plus tard que le plafond ou
        // non : quelques pixels isolés disent s'il y a quoi que ce soit à prouver.
        let mut share = SHARE;
        if pixels.len() > 8 * SAMPLE {
            let stride = pixels.len() / SAMPLE;
            let sample: Vec<_> = pixels.iter().copied().step_by(stride).collect();
            let hits = sample.par_iter().filter(|p| !self.descend(vec![**p], COARSEST, SHARE).is_empty()).count();
            share *= (hits as f64 / sample.len() as f64 / GOOD_HITS).min(1.0);
            if hits == 0 {
                return Vec::new();
            }
        }
        self.descend(pixels, COARSEST, share)
    }

    fn descend(&self, pixels: Vec<Candidate>, mut n: usize, share: f64) -> Vec<Candidate> {
        thread_local!(static GRID: std::cell::RefCell<Grid> = Default::default());
        let points = Rect::around(pixels.iter().map(|p| p.point));
        let other = Rect::around(std::iter::once(self.other));
        let (z, c) = if self.julia { (points, other) } else { (other, points) };
        // Cases que ces pixels peuvent se payer : une part de ce que leurs
        // orbites coûteraient (un essai fin réussit une fois sur trois).
        let mut budget = (share * self.pixel_ns * pixels.len() as f64 / CELL_NS) as usize;
        loop {
            let stop = self.cancel.load(std::sync::atomic::Ordering::Relaxed);
            if stop || n > FINEST || budget == 0 {
                return Vec::new();
            }
            if pixels.len() > 1 && points.width() > SPREAD * 2.0 * HALF / n as f64 {
                break;
            }
            let before = budget;
            if GRID.with_borrow_mut(|g| g.trapped(self.phases, z, c, self.bailout, n, &mut budget)) {
                return pixels;
            }
            // Un ensemble déjà vaste en demande quatre fois plus au palier suivant.
            if 4 * (before - budget) > budget {
                return Vec::new();
            }
            n *= 2;
        }
        // Boîte trop large pour ces cases : quatre quarts.
        let bounds = |f: fn(&Candidate) -> u32| {
            let (lo, hi) = pixels.iter().map(f).fold((u32::MAX, 0), |(a, b), v| (a.min(v), b.max(v)));
            lo + (hi - lo).div_ceil(2)
        };
        let (mx, my) = (bounds(|p| p.at.0), bounds(|p| p.at.1));
        let mut parts: [Vec<Candidate>; 4] = Default::default();
        for p in pixels {
            parts[(p.at.0 >= mx) as usize + 2 * (p.at.1 >= my) as usize].push(p);
        }
        let [a, b, c, d] = parts;
        let one = |p: Vec<Candidate>| if p.is_empty() { p } else { self.descend(p, n, share) };
        let ((mut a, b), (c, d)) =
            rayon::join(|| rayon::join(|| one(a), || one(b)), || rayon::join(|| one(c), || one(d)));
        a.extend(b.into_iter().chain(c).chain(d));
        a
    }
}

/// Largeur maximale d'une boîte de pixels, en cases.
const SPREAD: f64 = 1.0;

#[cfg(test)]
#[path = "trapping_tests.rs"]
mod tests;
