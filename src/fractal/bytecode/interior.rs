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

use super::direct_dd::DirectNum;
use super::reliability::U;

/// Plafond sous lequel itérer coûte moins que prouver.
pub(crate) const MIN_ITERATIONS: u32 = 512;
/// Pas permis à la recherche du cycle d'un point.
#[derive(Clone, Copy)]
struct Effort {
    /// Pas de l'orbite critique, pour connaître les périodes candidates.
    probe: u32,
    /// Pas de Newton.
    newton: u32,
    /// Prix d'un pas ici, en pas du noyau qui itère les pixels.
    price: u32,
}

impl Effort {
    /// `share` : part du plafond qu'un essai peut coûter.
    fn new<N: DirectNum>(cap: u32, share: u32) -> Self {
        let deep = N::UNIT < 1e-20;
        let probe = if deep { cap / 8 } else { 0 };
        let price = if !deep { 2 } else if N::UNIT > 1e-40 { 6 } else { 24 };
        // Sans descendre sous de quoi régler une période de 1000.
        Effort { probe: probe.max(4096).min(cap), newton: (cap / share).max(8192), price }
    }
}

/// Côté des blocs essayés d'abord.
pub(crate) const BLOCK: usize = 16;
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

/// Point du plan dans le nombre `N` : f64, ou plus pour une vue profonde. Les
/// dérivées et les rayons restent en f64.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pt<N> {
    pub re: N,
    pub im: N,
}

impl<N: DirectNum> Pt<N> {
    #[inline(always)]
    fn low(z: Complex64) -> Self {
        Pt { re: N::from_f64(z.re), im: N::from_f64(z.im) }
    }
    #[inline(always)]
    pub(crate) fn hi(self) -> Complex64 {
        Complex64::new(self.re.hi(), self.im.hi())
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Pt { re: self.re.add(o.re), im: self.im.add(o.im) }
    }
    /// `self − o`, la différence faite dans `N`. Après annulation, la composante
    /// de tête d'un nombre long peut être nulle : lire aussi la suite.
    #[inline(always)]
    fn minus(self, o: Self) -> Complex64 {
        let near = |v: N| v.hi() + v.sub(N::from_f64(v.hi())).hi();
        Complex64::new(near(self.re.sub(o.re)), near(self.im.sub(o.im)))
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Pt {
            re: self.re.mul(o.re).sub(self.im.mul(o.im)),
            im: self.re.mul(o.im).add(self.im.mul(o.re)),
        }
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        Pt { re: self.re.sqr().sub(self.im.sqr()), im: self.re.mul(self.im).twice() }
    }
}

impl From<Complex64> for Pt<f64> {
    fn from(z: Complex64) -> Self {
        Pt { re: z.re, im: z.im }
    }
}

impl DirectNum for f64 {
    const UNIT: f64 = U;
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn hi(self) -> f64 {
        self
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    fn sqr(self) -> Self {
        self * self
    }
    #[inline(always)]
    fn twice(self) -> Self {
        2.0 * self
    }
    #[inline(always)]
    fn neg(self) -> Self {
        -self
    }
    #[inline(always)]
    fn abs(self) -> Self {
        f64::abs(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Map {
    pub degree: u32,
    pub conj: bool,
}

/// Cycle attractif trouvé : période et un de ses points.
#[derive(Clone, Copy, Debug)]
struct Cycle<N> {
    period: u32,
    at: Pt<N>,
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
    fn step<N: DirectNum>(self, z: Pt<N>, c: Pt<N>) -> Pt<N> {
        let mut w = z.sqr();
        for _ in 2..self.degree {
            w = w.mul(z);
        }
        if self.conj {
            w.im = w.im.neg();
        }
        w.add(c)
    }

    /// Dérivée après un pas depuis `z` (holomorphe tous les deux pas si `conj`).
    #[inline(always)]
    fn slope(self, z: Complex64, d: Complex64) -> Complex64 {
        let e = self.low_power(z) * d * self.degree as f64;
        if self.conj { e.conj() } else { e }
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
    fn refine<N: DirectNum>(self, c: Pt<N>, mut w: Pt<N>, period: u32, left: &mut u32) -> Option<(Cycle<N>, f64)> {
        let period = if self.conj && period % 2 == 1 { period * 2 } else { period };
        let mut last = f64::INFINITY;
        for turn in 0..24 {
            *left = left.checked_sub(period)?;
            let (mut z, mut d) = (w, Complex64::new(1.0, 0.0));
            for _ in 0..period {
                d = self.slope(z.hi(), d);
                z = self.step(z, c);
            }
            // Au passage de l'orbite critique près de 0, la dérivée vaut
            // λ(1 − λ/2) ; près d'un cycle déjà connu, λ : loin de là, rien
            // d'attractif à attendre, et l'échec ne coûte qu'un tour.
            if turn == 0 && !(d.norm_sqr() < 9.0) {
                return None;
            }
            let step = z.minus(w) / (d - 1.0);
            let size = step.mag();
            // Le pas a cessé de décroître : arrondi atteint. (À voir AVANT le
            // test de divergence, qui rejetterait un cycle trouvé.)
            // Relatif au point : dans une petite copie, tout le cycle tient dans
            // 1e-27 et un pas de cette taille n'a encore rien trouvé. De loin,
            // Newton ne fait que diviser le pas par deux : ce n'est pas l'arrêt.
            // Arrivé, il est quadratique : un pas mille fois trop grand est de
            // l'arrondi.
            let near = size < 1e-9 * w.hi().mag() && size >= 1e-4 * last;
            let stuck = turn > 5 && size < 1e-9 && size >= 0.7 * last;
            if size < 8.0 * N::UNIT || near || stuck {
                return Some((Cycle { period, at: w }, d.norm_sqr()));
            }
            // (Forme niée : un NaN sort aussi.)
            if !(size < 4.0) || (turn > 5 && size > 0.7 * last) {
                return None;
            }
            w = w.add(Pt::low(-step));
            last = size;
        }
        None
    }

    /// Cycle attractif du paramètre `c`, cherché aux passages de l'orbite
    /// critique au plus près de 0.
    fn find<N: DirectNum>(self, c: Pt<N>, effort: Effort) -> Option<Cycle<N>> {
        const KEEP: usize = 6;
        let zero = Pt::low(Complex64::new(0.0, 0.0));
        let mut near = [(0u32, zero); KEEP];
        let mut count = 0;
        let mut best = f64::INFINITY;
        let mut z = zero;
        for n in 1..=effort.probe {
            z = self.step(z, c);
            let m = z.hi().norm_sqr();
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
        let mut left = effort.newton;
        near.iter()
            .filter(|p| p.0 > 0)
            // (Un cycle répulsif trouvé du premier point l'est aussi du second.)
            .filter_map(|&(p, at)| self.refine(c, at, p, &mut left).or_else(|| self.refine(c, z, p, &mut left)))
            .find(|y| y.1 < 1.0)
            .map(|y| y.0)
    }

    /// Tout paramètre à moins de `rho` de `c` a-t-il un cycle attractif de cette
    /// période près de `cycle.at` ?
    fn proves<N: DirectNum>(self, c: Pt<N>, rho: f64, cycle: Cycle<N>) -> bool {
        let deg = self.degree as f64;
        let dc = c.hi().mag();
        // Arrondi du point (dans `N`), et du terme linéaire (en f64).
        let (round, soft) = (4.0 * deg * N::UNIT, 4.0 * deg * U);
        let zero = Complex64::new(0.0, 0.0);
        // Dérive du cycle avec `c` : point fixe de la récurrence sur un tour.
        let (mut z, mut d, mut ab) = (cycle.at, Complex64::new(1.0, 0.0), (zero, zero));
        for _ in 0..cycle.period {
            ab = self.drift(z.hi(), ab);
            d = self.slope(z.hi(), d);
            z = self.step(z, c);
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
            let (m, h) = (z.hi().mag(), reach(ab));
            let (slope, _) = self.orders(m + h, 0.0);
            let bend = slope * (deg - 1.0) / (2.0 * (m + h));
            k = slope * k + bend * l * l;
            l *= slope;
            s = slope * s + self.orders(m, h).1 + round * (slope * m + dc) + soft * slope * h;
            ab = self.drift(z.hi(), ab);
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
                let (m, h) = (z.hi().mag() * UP, reach(ab));
                // |(z + h + r)^d − z^d − d·z^(d−1)·h| : le terme linéaire en h
                // est porté par la dérive.
                let (slope, rest) = self.orders(m, h + r);
                r = (slope * r + rest + round * (slope * m + dc) + soft * slope * h) * UP;
                ab = self.drift(z.hi(), ab);
                z = self.step(z, c);
                if !(r + h < 2.0) {
                    return false;
                }
            }
            let slip = reach((ab.0 - start.0, ab.1 - start.1));
            (z.minus(cycle.at).mag() + slip + r) * UP < r0
        })
    }
}

/// Points d'une tuile et leur case.
pub(crate) struct Tile<'a, N> {
    pub map: Map,
    pub points: &'a [Pt<N>],
    /// (ligne, colonne) dans la tuile, lignes croissantes.
    pub cells: &'a [(u32, u32)],
    /// Erreur de chaque point (vide : nulle), arrondi du calcul exclu.
    pub errors: &'a [f64],
    pub cap: u32,
    /// Cases des blocs où chercher (vide : tous) — une par bloc suffit.
    pub hints: &'a [(u32, u32)],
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

struct Search<'a, N> {
    tile: &'a Tile<'a, N>,
    effort: Effort,
    /// Case → indice de point + 1.
    grid: Vec<u32>,
    side: (usize, usize),
    /// Cycles vus dans la tuile, le plus récent en dernier.
    known: Vec<Cycle<N>>,
    proved: Vec<Option<Complex64>>,
}

impl<N: DirectNum> Tile<'_, N> {
    /// Pour chaque point : `Some(z)` si son orbite est prouvée bornée.
    pub(crate) fn prove(&self) -> Vec<Option<Complex64>> {
        let side = self.cells.iter().fold((0, 0), |s, c| (s.0.max(c.1 as usize + 1), s.1.max(c.0 as usize + 1)));
        let mut grid = vec![0; side.0 * side.1];
        for (k, &(j, i)) in self.cells.iter().enumerate() {
            grid[j as usize * side.0 + i as usize] = k as u32 + 1;
        }
        let effort = Effort::new::<N>(self.cap, if N::UNIT < 1e-20 { 2 } else { 8 });
        let mut s = Search { tile: self, effort, grid, side, known: Vec::new(), proved: vec![None; self.points.len()] };
        // D'abord les blocs entiers, qui font connaître les cycles ; puis les
        // blocs manqués, découpés s'ils touchent l'intérieur.
        let wide = side.0.div_ceil(BLOCK);
        let found: Vec<Found> = (0..side.1.div_ceil(BLOCK) * wide)
            .map(|b| {
                let (x, y) = (b % wide, b / wide);
                let hinted = |&(j, i): &(u32, u32)| (i as usize / BLOCK, j as usize / BLOCK) == (x, y);
                if !self.hints.is_empty() && !self.hints.iter().any(hinted) {
                    return Found::Outside;
                }
                s.block(x * BLOCK, y * BLOCK, BLOCK, true)
            })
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
        let effort = Effort::new::<N>(self.cap, 8);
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
                    .from_known(c, &known, effort)
                    .filter(|&y| self.map.proves(c, rho, y))
                    .or_else(|| self.map.find(c, effort).filter(|&y| self.map.proves(c, rho, y)));
                score = (score + if cycle.is_some() { gain } else { -1 }).min(32 + gain);
                note(&mut known, cycle?);
                cycle.map(|y| y.at.hi())
            })
            .collect()
    }

    /// Incertitude du point `k`.
    fn radius(&self, k: usize) -> f64 {
        self.errors.get(k).copied().unwrap_or(0.0) + 8.0 * N::UNIT * (self.points[k].hi().mag() + 1.0)
    }
}

impl Map {
    /// Un cycle déjà vu, suivi jusqu'à `c`.
    fn from_known<N: DirectNum>(self, c: Pt<N>, known: &[Cycle<N>], effort: Effort) -> Option<Cycle<N>> {
        let mut left = effort.newton;
        let mut tries = known.iter().rev().filter_map(|y| self.refine(c, y.at, y.period, &mut left));
        tries.find(|y| y.1 < 1.0).map(|y| y.0)
    }
}

/// Garde les deux derniers cycles de périodes différentes.
fn note<N>(known: &mut Vec<Cycle<N>>, cycle: Cycle<N>) {
    known.retain(|k| k.period != cycle.period);
    known.push(cycle);
    if known.len() > 2 {
        known.remove(0);
    }
}

impl<N: DirectNum> Search<'_, N> {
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
        let known = map.from_known(c, &self.known, self.effort);
        let Some(cycle) = known.or_else(|| if search { map.find(c, self.effort) } else { None }) else {
            return Found::Outside;
        };
        note(&mut self.known, cycle);
        let rho = cells().filter_map(|a| self.grid[a].checked_sub(1)).fold(0.0f64, |r, k| {
            r.max(tile.points[k as usize].minus(c).mag() * UP + tile.radius(k as usize))
        });
        if !map.proves(c, rho, cycle) {
            return Found::Inside;
        }
        for a in cells() {
            if let Some(k) = self.grid[a].checked_sub(1) {
                self.proved[k as usize] = Some(cycle.at.hi());
            }
        }
        Found::Proved
    }

    fn split(&mut self, x: usize, y: usize, size: usize) {
        let half = size / 2;
        // Un essai fait ~8 tours du cycle : que le bloc en épargne davantage.
        let turns = self.known.last().map_or(0, |y| y.period) as u64 * 8 * self.effort.price as u64;
        if (half * half) as u64 * (self.tile.cap as u64) < turns {
            return;
        }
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
    let exact: Vec<Pt<f64>> = points.iter().map(|&z| z.into()).collect();
    let mut out: Vec<Option<(u32, Complex64, bool)>> =
        Tile { map, points: &exact, cells, errors, cap, hints: &[] }.prove().into_iter().map(done).collect();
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
        let points: Vec<_> = todo.iter().map(|&k| exact[k]).collect();
        let errors = pick(&todo).1;
        let tile = Tile { map, points: &points, cells: &[], errors: &errors, cap, hints: &[] };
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
