//! Blocs de pixels INTÉRIEURS prouvés d'un coup, sans les itérer.
//!
//! Une orbite attirée par un cycle met des milliers de pas à se refermer au bit
//! près (`interp_batch`, raccourci des cycles) : 36/(1 − |λ|) tours de cycle.
//! Sur seahorse 1e7 à 160 000 itérations, 63 % des pixels et 99 % du temps.
//!
//! Preuve, pour `z ↦ z^d + c` et `z ↦ conj(z)² + c` : si `f_c^p` (holomorphe ; `p`
//! pair avec la conjugaison) envoie un disque fermé strictement dans lui-même, il
//! y a un cycle attractif dans ce disque (Schwarz) ; un cycle attractif attire
//! l'orbite d'un point critique, et 0 est le seul point critique fini à ses images
//! près : l'orbite de 0 est bornée, donc ne s'évade jamais. Rien à dire du
//! transitoire. Le compte est le plafond, exactement.
//!
//! Un bloc est un disque de paramètres `|δc| ≤ ρ`. Le cycle s'y déplace avec `c` :
//! ce déplacement est suivi au premier ordre (`a·δc + b·conj(δc)`), le rayon ne
//! porte que le reste, quadratique en ρ. Le produit des `d·|z|^(d−1)` EST |λ|
//! (modules de dérivées complexes) : un bloc va jusque près du bord de sa
//! composante. Rien n'est conclu d'un échec. Le `z` rendu est un point du cycle,
//! pas celui du plafond : aucune couleur ne le lit.

use num_complex::Complex64;

use super::reliability::U;

/// Plafond sous lequel itérer coûte moins que prouver.
pub(crate) const MIN_ITERATIONS: u32 = 512;
/// Pas menés au plus pour connaître les périodes candidates d'un point.
const PROBE: u32 = 4096;
/// Pas de Newton consacrés au plus à un point : au huitième de ce qu'il
/// coûterait à itérer, sans descendre sous de quoi régler une période de 1000.
fn newton_steps(cap: u32) -> u32 {
    (cap / 8).max(8192)
}

/// Côté des blocs essayés d'abord.
const BLOCK: usize = 16;
/// Disques de marge : les calculs de rayon arrondissent au plus près.
const UP: f64 = 1.0 + 1e-13;

/// Module sans `hypot` : les orbites restent loin des sous-normaux qui comptent.
trait Mag {
    fn mag(self) -> f64;
}

impl Mag for Complex64 {
    #[inline(always)]
    fn mag(self) -> f64 {
        self.norm_sqr().sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Map {
    pub degree: u32,
    pub conj: bool,
}

/// Cycle attractif trouvé : période et un de ses points.
#[derive(Clone, Copy, Debug)]
struct Cycle {
    period: u32,
    at: Complex64,
}

impl Map {
    /// Carte du rendu, si la preuve s'y applique.
    pub(crate) fn of(params: &crate::fractal::FractalParams) -> Option<Self> {
        use crate::fractal::FractalType as T;
        if params.is_hybrid_formula() || params.seed != Complex64::new(0.0, 0.0) || params.bailout < 2.0 {
            return None;
        }
        let map = |degree, conj| Some(Map { degree, conj });
        match params.fractal_type {
            T::Mandelbrot => map(2, false),
            T::Tricorn => map(2, true),
            T::Multibrot => {
                let d = params.formula.multibrot_power;
                if d.fract() == 0.0 && (2.0..=16.0).contains(&d) { map(d as u32, false) } else { None }
            }
            _ => None,
        }
    }

    /// `z^(d−1)`.
    #[inline(always)]
    fn low_power(self, z: Complex64) -> Complex64 {
        let mut w = z;
        for _ in 2..self.degree {
            w *= z;
        }
        w
    }

    #[inline(always)]
    fn step(self, z: Complex64, c: Complex64) -> Complex64 {
        let w = self.low_power(z) * z;
        (if self.conj { w.conj() } else { w }) + c
    }

    /// Pas du point et de sa dérivée (holomorphe tous les deux pas si `conj`).
    #[inline(always)]
    fn step_d(self, z: Complex64, d: Complex64, c: Complex64) -> (Complex64, Complex64) {
        let low = self.low_power(z);
        let (w, e) = (low * z, low * d * self.degree as f64);
        if self.conj { (w.conj() + c, e.conj()) } else { (w + c, e) }
    }

    /// `d·m^(d−1)` et `(m + t)^d − m^d − d·m^(d−1)·t` (sans annulation).
    #[inline(always)]
    fn orders(self, m: f64, t: f64) -> (f64, f64) {
        // R₁ = 0 ; R_{n+1} = (m + t)·R_n + n·m^(n−1)·t².
        let (mut rest, mut slope) = (0.0, 1.0);
        for n in 1..self.degree {
            rest = (m + t) * rest + slope * t * t;
            slope = slope * m / n as f64 * (n + 1) as f64;
        }
        (slope, rest)
    }

    /// Déplacement du point au premier ordre, `δz = a·δc + b·conj(δc)`.
    #[inline(always)]
    fn drift(self, z: Complex64, (a, b): (Complex64, Complex64)) -> (Complex64, Complex64) {
        let slope = self.low_power(z) * self.degree as f64;
        let (a, b) = (slope * a, slope * b);
        if self.conj { (b.conj() + 1.0, a.conj()) } else { (a + 1.0, b) }
    }

    /// Newton sur `f^p(w) = w` depuis `w` : le cycle et son |λ|².
    /// `left` : pas encore permis.
    fn refine(self, c: Complex64, mut w: Complex64, period: u32, left: &mut u32) -> Option<(Cycle, f64)> {
        let period = if self.conj && period % 2 == 1 { period * 2 } else { period };
        let mut last = f64::INFINITY;
        for turn in 0..24 {
            *left = left.checked_sub(period)?;
            let (mut z, mut d) = (w, Complex64::new(1.0, 0.0));
            for _ in 0..period {
                (z, d) = self.step_d(z, d, c);
            }
            // Au passage de l'orbite critique près de 0, la dérivée vaut
            // λ(1 − λ/2) ; près d'un cycle déjà connu, λ : loin de là, rien
            // d'attractif à attendre, et l'échec ne coûte qu'un tour.
            if turn == 0 && !(d.norm_sqr() < 9.0) {
                return None;
            }
            let step = (z - w) / (d - 1.0);
            let size = step.mag();
            // Le pas a cessé de décroître : arrondi atteint. (À voir AVANT le
            // test de divergence, qui rejetterait un cycle trouvé.)
            if size < 1e-9 && (size < 1e-15 || size >= 0.25 * last) {
                return Some((Cycle { period, at: w }, d.norm_sqr()));
            }
            // (Forme niée : un NaN sort aussi.)
            if !(size < 4.0) || (turn > 5 && size > 0.5 * last) {
                return None;
            }
            w -= step;
            last = size;
        }
        None
    }

    /// Cycle attractif du paramètre `c`, cherché aux passages de l'orbite
    /// critique au plus près de 0.
    fn find(self, c: Complex64, cap: u32) -> Option<Cycle> {
        const KEEP: usize = 6;
        let mut near = [(0u32, Complex64::new(0.0, 0.0)); KEEP];
        let mut count = 0;
        let mut best = f64::INFINITY;
        let mut z = Complex64::new(0.0, 0.0);
        for n in 1..=cap.min(PROBE) {
            z = self.step(z, c);
            let m = z.norm_sqr();
            if !(m < 1e3) {
                return None;
            }
            if m < best {
                best = m;
                near[count % KEEP] = (n, z);
                count += 1;
            }
        }
        // Départ : le passage lui-même, dans le bassin de Newton d'une petite
        // composante ; l'orbite finale sinon.
        near.sort_unstable_by_key(|p| p.0);
        let mut left = newton_steps(cap);
        near.iter()
            .filter(|p| p.0 > 0)
            // (Un cycle répulsif trouvé du premier point l'est aussi du second.)
            .filter_map(|&(p, at)| self.refine(c, at, p, &mut left).or_else(|| self.refine(c, z, p, &mut left)))
            .find(|y| y.1 < 1.0)
            .map(|y| y.0)
    }

    /// Tout paramètre à moins de `rho` de `c` a-t-il un cycle attractif de cette
    /// période près de `cycle.at` ?
    fn proves(self, c: Complex64, rho: f64, cycle: Cycle) -> bool {
        let deg = self.degree as f64;
        let dc = c.mag();
        let round = 4.0 * deg * U;
        let zero = Complex64::new(0.0, 0.0);
        // Dérive du cycle avec `c` : point fixe de la récurrence sur un tour.
        let (mut z, mut d, mut ab) = (cycle.at, Complex64::new(1.0, 0.0), (zero, zero));
        for _ in 0..cycle.period {
            ab = self.drift(z, ab);
            (z, d) = self.step_d(z, d, c);
        }
        if !(d.norm_sqr() < 1.0) {
            return false;
        }
        let start = (ab.0 / (1.0 - d), ab.1 / (1.0 - d));
        let reach = |ab: (Complex64, Complex64)| (ab.0.mag() + ab.1.mag()) * rho * UP;
        // Développement du reste r_p en r₀ : l·r + k·r² + s, pour choisir r₀.
        let (mut l, mut k, mut s) = (1.0f64, 0.0f64, 0.0f64);
        (z, ab) = (cycle.at, start);
        for _ in 0..cycle.period {
            let (m, h) = (z.mag(), reach(ab));
            let (slope, _) = self.orders(m + h, 0.0);
            let bend = slope * (deg - 1.0) / (2.0 * (m + h));
            k = slope * k + bend * l * l;
            l *= slope;
            s = slope * s + self.orders(m, h).1 + round * (slope * (m + h) + dc);
            ab = self.drift(z, ab);
            z = self.step(z, c);
        }
        let gap = 1.0 - l;
        if !(gap > 0.0) || !(4.0 * k * s < gap * gap) {
            return false;
        }
        // Milieu géométrique des deux racines de k·r² − gap·r + s, puis le
        // sommet : là où la marge est la plus grande.
        let vertex = gap / (2.0 * k);
        [vertex, (s / k).sqrt()].into_iter().any(|r0| {
            let mut r = r0;
            (z, ab) = (cycle.at, start);
            for _ in 0..cycle.period {
                let (m, h) = (z.mag() * UP, reach(ab));
                // |(z + h + r)^d − z^d − d·z^(d−1)·h| : le terme linéaire en h
                // est porté par la dérive.
                let (slope, rest) = self.orders(m, h + r);
                r = (slope * r + rest + round * (slope * (m + h) + dc)) * UP;
                ab = self.drift(z, ab);
                z = self.step(z, c);
                if !(r + h < 2.0) {
                    return false;
                }
            }
            let slip = reach((ab.0 - start.0, ab.1 - start.1));
            ((z - cycle.at).mag() + slip + r) * UP < r0
        })
    }
}

/// Points d'une tuile et leur case.
pub(crate) struct Tile<'a> {
    pub map: Map,
    pub points: &'a [Complex64],
    /// (ligne, colonne) dans la tuile, lignes croissantes.
    pub cells: &'a [(u32, u32)],
    /// Erreur de chaque point (vide : nulle), arrondi du calcul exclu.
    pub errors: &'a [f64],
    pub cap: u32,
}

/// Issue d'un bloc.
#[derive(Clone, Copy, PartialEq)]
enum Found {
    /// Tout le bloc est prouvé (ou n'a rien à calculer).
    Proved,
    /// Son centre est attiré par un cycle, mais le bloc déborde.
    Inside,
    Outside,
}

struct Search<'a> {
    tile: &'a Tile<'a>,
    /// Case → indice de point + 1.
    grid: Vec<u32>,
    side: (usize, usize),
    /// Cycles vus dans la tuile, le plus récent en dernier.
    known: Vec<Cycle>,
    proved: Vec<Option<Complex64>>,
}

impl Tile<'_> {
    /// Pour chaque point : `Some(z)` si son orbite est prouvée bornée.
    pub(crate) fn prove(&self) -> Vec<Option<Complex64>> {
        let side = self.cells.iter().fold((0, 0), |s, c| (s.0.max(c.1 as usize + 1), s.1.max(c.0 as usize + 1)));
        let mut grid = vec![0; side.0 * side.1];
        for (k, &(j, i)) in self.cells.iter().enumerate() {
            grid[j as usize * side.0 + i as usize] = k as u32 + 1;
        }
        let mut s = Search { tile: self, grid, side, known: Vec::new(), proved: vec![None; self.points.len()] };
        // D'abord les blocs entiers, qui font connaître les cycles ; puis les
        // blocs manqués, découpés s'ils touchent l'intérieur.
        let wide = side.0.div_ceil(BLOCK);
        let found: Vec<Found> = (0..side.1.div_ceil(BLOCK) * wide)
            .map(|b| s.block(b % wide * BLOCK, b / wide * BLOCK, BLOCK, true))
            .collect();
        for (b, &f) in found.iter().enumerate() {
            let near = |ok: bool, d: usize| ok && matches!(found.get(b.wrapping_sub(d)), Some(Found::Proved));
            let after = |ok: bool, d: usize| ok && matches!(found.get(b + d), Some(Found::Proved));
            let col = b % wide;
            let touches = near(col > 0, 1) || near(true, wide) || after(col + 1 < wide, 1) || after(true, wide);
            if f == Found::Inside || (f == Found::Outside && touches) {
                s.split(col * BLOCK, b / wide * BLOCK, BLOCK);
            }
        }
        s.proved
    }

    /// Points que l'itération a menés loin sans conclure : un par un, tant que
    /// cela réussit (des orbites chaotiques longues, rien n'est à prouver).
    pub(crate) fn prove_each(&self) -> Vec<Option<Complex64>> {
        let mut known = Vec::new();
        // Un essai vaut quelques milliers de pas : un succès en paie d'autant
        // plus d'échecs que le plafond est haut.
        let gain = (self.cap / 4096) as i32;
        let mut score = 32 + gain;
        self.points
            .iter()
            .enumerate()
            .map(|(k, &c)| {
                if score <= 0 {
                    return None;
                }
                let rho = self.radius(k);
                let cycle = self
                    .map
                    .from_known(c, &known, self.cap)
                    .filter(|&y| self.map.proves(c, rho, y))
                    .or_else(|| self.map.find(c, self.cap).filter(|&y| self.map.proves(c, rho, y)));
                score = (score + if cycle.is_some() { gain } else { -1 }).min(32 + gain);
                note(&mut known, cycle?);
                cycle.map(|y| y.at)
            })
            .collect()
    }

    /// Incertitude du point `k`.
    fn radius(&self, k: usize) -> f64 {
        self.errors.get(k).copied().unwrap_or(0.0) + 8.0 * U * (self.points[k].mag() + 1.0)
    }
}

impl Map {
    /// Un cycle déjà vu, suivi jusqu'à `c`.
    fn from_known(self, c: Complex64, known: &[Cycle], cap: u32) -> Option<Cycle> {
        let mut left = newton_steps(cap);
        let mut tries = known.iter().rev().filter_map(|y| self.refine(c, y.at, y.period, &mut left));
        tries.find(|y| y.1 < 1.0).map(|y| y.0)
    }
}

/// Garde les deux derniers cycles de périodes différentes.
fn note(known: &mut Vec<Cycle>, cycle: Cycle) {
    known.retain(|k| k.period != cycle.period);
    known.push(cycle);
    if known.len() > 2 {
        known.remove(0);
    }
}

impl Search<'_> {
    fn block(&mut self, x: usize, y: usize, size: usize, search: bool) -> Found {
        let (w, h) = self.side;
        let (x1, y1) = ((x + size).min(w), (y + size).min(h));
        let cells = move || (y..y1).flat_map(move |j| (x..x1).map(move |i| j * w + i));
        let middle = self.grid[(y + (y1 - y) / 2) * w + x + (x1 - x) / 2];
        let Some(k) = middle.checked_sub(1).or_else(|| cells().find_map(|a| self.grid[a].checked_sub(1))) else {
            return Found::Proved;
        };
        let (tile, map) = (self.tile, self.tile.map);
        let c = tile.points[k as usize];
        let known = map.from_known(c, &self.known, tile.cap);
        let Some(cycle) = known.or_else(|| if search { map.find(c, tile.cap) } else { None }) else {
            return Found::Outside;
        };
        note(&mut self.known, cycle);
        let rho = cells().filter_map(|a| self.grid[a].checked_sub(1)).fold(0.0f64, |r, k| {
            r.max((tile.points[k as usize] - c).mag() * UP + tile.radius(k as usize))
        });
        if !map.proves(c, rho, cycle) {
            return Found::Inside;
        }
        for a in cells() {
            if let Some(k) = self.grid[a].checked_sub(1) {
                self.proved[k as usize] = Some(cycle.at);
            }
        }
        Found::Proved
    }

    fn split(&mut self, x: usize, y: usize, size: usize) {
        let half = size / 2;
        for (x, y) in [(x, y), (x + half, y), (x, y + half), (x + half, y + half)] {
            if x < self.side.0 && y < self.side.1 {
                let found = self.block(x, y, half, false);
                if half > 1 && (found == Found::Inside || (found == Found::Outside && half > 4)) {
                    self.split(x, y, half);
                }
            }
        }
    }
}

/// `FRACTALL_INTERIOR_PROOF=0` : les points intérieurs sont itérés (lu une fois).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_INTERIOR_PROOF").as_deref(), Ok("0") | Ok("off")))
}

/// Plafond à partir duquel les points encore bornés à `cap / 8` sont essayés un
/// par un avant d'être menés au bout.
const STAGED: u32 = 16_384;

/// Compte, `z` final et drapeau « non fiable » de chaque point d'une tuile :
/// blocs prouvés, puis `run(points, erreurs, plafond)` sur les autres.
pub(crate) fn settle(
    map: Map,
    points: &[Complex64],
    cells: &[(u32, u32)],
    errors: &[f64],
    cap: u32,
    run: impl Fn(&[Complex64], &[f64], u32) -> Vec<(u32, Complex64, bool)>,
) -> Vec<(u32, Complex64, bool)> {
    let done = |z: Option<Complex64>| z.map(|z| (cap, z, false));
    let mut out: Vec<Option<(u32, Complex64, bool)>> =
        Tile { map, points, cells, errors, cap }.prove().into_iter().map(done).collect();
    let pick = |todo: &[usize]| -> (Vec<Complex64>, Vec<f64>) {
        let errors = if errors.is_empty() { Vec::new() } else { todo.iter().map(|&k| errors[k]).collect() };
        (todo.iter().map(|&k| points[k]).collect(), errors)
    };
    let left = |out: &[Option<_>]| (0..out.len()).filter(|&k| out[k].is_none()).collect::<Vec<usize>>();
    if cap >= STAGED {
        let short = cap / 8;
        let todo = left(&out);
        let (p, e) = pick(&todo);
        for (&k, r) in todo.iter().zip(run(&p, &e, short)) {
            // (Évadé pile au plafond court : repris comme les autres.)
            out[k] = (r.0 < short).then_some(r);
        }
        let todo = left(&out);
        let (points, errors) = pick(&todo);
        let tile = Tile { map, points: &points, cells: &[], errors: &errors, cap };
        for (&k, z) in todo.iter().zip(tile.prove_each()) {
            out[k] = done(z);
        }
    }
    let todo = left(&out);
    let (p, e) = pick(&todo);
    for (&k, r) in todo.iter().zip(run(&p, &e, cap)) {
        out[k] = Some(r);
    }
    out.into_iter().flatten().collect()
}

#[cfg(test)]
#[path = "interior_tests.rs"]
mod tests;
