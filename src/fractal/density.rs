//! Échantillonnage des rendus de densité (Buddhabrot, Nebulabrot,
//! Anti-Buddhabrot).
//!
//! Ces trois types ne calculent pas une valeur par pixel : ils tirent des
//! paramètres `c` sur le **domaine canonique** du plan des paramètres, itèrent
//! l'orbite de chacun, et projettent les points visités dans la fenêtre
//! affichée. La fenêtre ne sert qu'à PROJETER — elle ne définit pas où l'on
//! échantillonne, sans quoi naviguer régénérerait un champ différent à chaque
//! déplacement.
//!
//! ## Deux régimes d'échantillonnage
//!
//! - **Uniforme** : les `c` sont tirés uniformément sur le domaine. Estimateur
//!   non biaisé et trivialement parallèle, mais la fraction des trajectoires
//!   qui atteignent la fenêtre décroît comme sa SURFACE : au-delà d'un zoom
//!   ~×100 l'image est affamée, puis vide. C'est le régime historique, conservé
//!   tant que la vue couvre une part suffisante du domaine.
//! - **Metropolis-Hastings** (Boswell, *The Metropolis-Hastings Algorithm and
//!   the Buddhabrot*) : une chaîne de Markov échantillonne les `c` selon leur
//!   CONTRIBUTION à la fenêtre. Une fois qu'une chaîne a trouvé un `c` qui
//!   contribue, ses mutations locales en trouvent d'autres — la fenêtre reste
//!   nourrie quel que soit le zoom.
//!
//! ## Non-biais
//!
//! La chaîne converge vers `π(c) ∝ f(c)`, où `f(c)` compte les points de
//! l'orbite tombant dans la fenêtre. Or la densité recherchée est
//! `D(p) = ∫ h_p(c) dc` (`h_p` = points tombant dans le pixel `p`), et
//! `∫ h_p = Z · E_π[h_p / f]`. Chaque état de la chaîne est donc projeté avec
//! le **poids `1/f`** : chaque pas dépose exactement une unité de masse,
//! répartie sur les points de son orbite. Sans ce poids, l'image serait
//! proportionnelle à `f · D` — les zones denses seraient doublement comptées.
//!
//! ## Amorçage recuit
//!
//! Une chaîne ne peut démarrer que depuis un `c` qui contribue déjà, ce qui est
//! précisément introuvable par tirage uniforme en zoom profond. L'amorçage
//! interpole donc la fenêtre depuis le domaine canonique jusqu'à la vue cible
//! (`K ≈ log2(zoom)` étapes, centre ET échelle) : à l'étape 0 la « fenêtre »
//! est le domaine entier, donc toute orbite retenue contribue ; chaque étape
//! resserre d'un facteur ~2 et la chaîne migre. Une chaîne qui perd toute
//! contribution est déclarée morte et abandonne son budget.
//!
//! ## Déterminisme
//!
//! Les chaînes sont indépendantes, graine dérivée de leur indice, et la masse
//! est accumulée en **virgule fixe** dans des `AtomicU64` : l'addition entière
//! commute, donc l'image ne dépend ni du nombre de threads ni de leur ordre.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use num_complex::Complex64;
use rayon::prelude::*;
use rug::{Complex, Float};

use super::FractalParams;
use super::density_params::{DepositFilter, DensityRegime};
mod session;
mod trajectory;
pub mod diagnostics;
pub use session::*;
use trajectory::{Points, Trajectory};

/// Domaine canonique des `c` : la vue par défaut des types de densité.
pub(crate) const SAMPLE_CENTER_X: f64 = -0.5;
pub(crate) const SAMPLE_CENTER_Y: f64 = 0.0;
pub(crate) const SAMPLE_SPAN_X: f64 = 4.0;
pub(crate) const SAMPLE_SPAN_Y: f64 = 3.0;

/// Résolution de l'accumulateur en virgule fixe. Un pas de chaîne dépose
/// `WEIGHT_SCALE` unités de masse au total, réparties sur ses points.
const WEIGHT_SCALE: u64 = 1 << 20;

/// Longueur visée de la phase de mesure d'une chaîne (cf. [`MetropolisPlan`]).
const CHAIN_LENGTH: usize = 1024;

/// Le régime Metropolis n'est engagé que si la vue est nettement plus petite
/// que le domaine : en deçà, le tirage uniforme ne souffre d'aucune famine et
/// reste préférable (aucune corrélation de chaîne, aucun amorçage à payer).
const METROPOLIS_MIN_ZOOM: f64 = 4.0;

/// Générateur historique (LCG) du régime uniforme. Conservé tel quel : la vue
/// par défaut doit rester reproductible au tirage près.
pub(crate) struct Rng {
    seed: u32,
}

impl Rng {
    pub(crate) fn new(seed: u32) -> Self {
        Self { seed }
    }

    fn next(&mut self) -> u32 {
        self.seed = self.seed.wrapping_mul(1103515245).wrapping_add(12345);
        self.seed
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next() & 0x7FFF_FFFF) as f64 / 2147483647.0
    }
}

/// Générateur des chaînes de Markov. Le LCG historique a des bits de poids
/// faible trop corrélés pour les millions de tirages d'une chaîne.
#[derive(Clone, serde::Serialize, serde::Deserialize, Debug)]
struct ChainRng {
    state: u64,
}

impl ChainRng {
    fn new(seed: u64) -> Self {
        // SplitMix64 pour décorréler des graines consécutives.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self {
            state: (z ^ (z >> 31)) | 1,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Ce qui distingue les trois types : durée d'orbite, sortie retenue et
/// quelques particularités historiques d'arrêt.
#[derive(Clone, Copy)]
pub(crate) struct OrbitSpec {
    pub iter_max: u32,
    pub bailout_sq: f64,
    /// Anti-Buddhabrot : un débordement numérique compte comme une évasion.
    pub nan_counts_as_escape: bool,
    /// `true` = on garde les orbites qui s'échappent (Buddhabrot, Nebulabrot),
    /// `false` = celles qui restent prisonnières (Anti-Buddhabrot).
    pub keep_escaped: bool,
}

/// Issue d'une orbite.
#[derive(Clone, Copy, Default)]
struct Trace {
    /// L'orbite est-elle du côté retenu par [`OrbitSpec::keep_escaped`] ?
    kept: bool,
    escape_iter: u32,
    /// Orbite exactement périodique, trajectoire abrégée
    /// ([`Sampler::trace_compact`]) : ses `period` derniers points se répètent
    /// encore, `missing` points en tout.
    period: usize,
    missing: usize,
}

impl Trace {
    /// La trajectoire en morceaux de même nombre de passages (cf. `turns`).
    fn parts<'a>(&self, points: Points<'a>) -> [(Points<'a>, u64); 3] {
        if self.missing == 0 {
            let (all, none) = points.split_at(points.len());
            return [(all, 1), (none, 1), (none, 1)];
        }
        let (head, cycle) = points.split_at(points.len() - self.period);
        let (more, less) = cycle.split_at(self.missing % self.period);
        let turns = 1 + (self.missing / self.period) as u64;
        [(head, 1), (more, turns + 1), (less, turns)]
    }

    /// Nombre de passages de l'orbite au point `i` d'une trajectoire de `len`.
    #[inline(always)]
    fn turns(&self, i: usize, len: usize) -> u64 {
        if self.missing == 0 || i + self.period < len {
            return 1;
        }
        let k = i + self.period - len;
        1 + (self.missing / self.period + usize::from(k < self.missing % self.period)) as u64
    }
}

/// Destination des projections pendant la phase de mesure — `None` pendant
/// l'amorçage, qui ne dépose rien.
type DensitySink<'a> = Option<(&'a Density, fn(u32) -> u32, usize)>;

/// Fenêtre de l'étape d'amorçage, dans le même système.
#[derive(Clone, Copy)]
struct Window {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    filter: DepositFilter,
}

/// Ce qu'une orbite vaut pour une fenêtre.
#[derive(Clone, Copy, Default)]
struct Score {
    /// Cible de la chaîne : somme d'un noyau qui vaut 1 dans la fenêtre et
    /// décroît continûment au dehors.
    soft: f64,
    /// Points réellement DANS la fenêtre — ceux qui seront projetés.
    hits: u32,
}

impl Window {
    /// Distance d'un point à la fenêtre, en demi-largeurs de celle-ci : nulle à
    /// l'intérieur, 1 à une fenêtre de distance.
    #[inline(always)]
    fn distance(&self, point: (f64, f64)) -> f64 {
        let half_x = (self.max_x - self.min_x) * 0.5;
        let half_y = (self.max_y - self.min_y) * 0.5;
        let center_x = (self.min_x + self.max_x) * 0.5;
        let center_y = (self.min_y + self.max_y) * 0.5;
        let dx = ((point.0 - center_x).abs() - half_x).max(0.0) / half_x.max(f64::MIN_POSITIVE);
        let dy = ((point.1 - center_y).abs() - half_y).max(0.0) / half_y.max(f64::MIN_POSITIVE);
        (dx * dx + dy * dy).sqrt()
    }

    /// Une cible strictement binaire (« l'orbite touche-t-elle la fenêtre ? »)
    /// ne guide pas la chaîne : au zoom où une orbite ne dépose qu'un ou deux
    /// points, resserrer la fenêtre éteint la population avant d'arriver.
    ///
    /// La cible reste donc le NOMBRE de points touchés — un point dedans pèse
    /// toujours plus que toutes les quasi-touches réunies — augmenté d'un terme
    /// de proximité minuscule. Ce terme ne départage que des orbites à égalité
    /// de touches, et leur donne la pente à remonter vers la fenêtre. Un
    /// noyau de proximité de plein poids échoue : la masse des points
    /// extérieurs domine, et la population converge vers des orbites qui
    /// frôlent la fenêtre sans jamais y entrer (mesuré : plus rien dès ×1000).
    ///
    /// Sommes d'ENTIERS (portés par des f64, sous 2⁵³) : exactes, donc
    /// indépendantes de l'ordre — un cycle compté (`trace.missing`) vaut au bit
    /// près le même cycle itéré, et les points se somment par voies.
    fn score(&self, trajectory: &Trajectory, trace: &Trace) -> Score {
        let mut sum = [0.0; 3];
        for (points, turns) in trace.parts(trajectory.points()) {
            let part = self.score_points(points);
            sum = std::array::from_fn(|k| sum[k] + turns as f64 * part[k]);
        }
        let [mass, near, hits] = sum;
        Score { soft: mass / Self::MASS + near / Self::NEAR, hits: hits as u32 }
    }

    /// Unités des deux sommes de [`Window::score_points`].
    const MASS: f64 = (1u64 << 30) as f64;
    const NEAR: f64 = (1u64 << 50) as f64;

    /// `[masse, proximité, touches]` de points visités une fois.
    #[inline]
    fn score_points(&self, points: Points) -> [f64; 3] {
        /// Poids du terme de proximité, assez petit pour que la somme sur une
        /// orbite entière reste très en dessous d'une seule touche.
        const PROXIMITY: f64 = 1.0e-6 * Window::NEAR;
        /// `(v + ROUND) − ROUND` : entier le plus proche, sans SSE4.1.
        const ROUND: f64 = 6755399441055744.0;
        const LANES: usize = 8;

        // Proximité d'un point du dehors ; hors plage ou NaN : une unité.
        let near = |p: (f64, f64)| {
            let spread = 1.0 + self.distance(p);
            let v = (PROXIMITY / (spread * spread) + ROUND) - ROUND;
            if v > 1.0 { v } else { 1.0 }
        };
        if self.filter == DepositFilter::Bilinear {
            let mut sum = [0.0; 3];
            for point in points.iter().filter(|p| p.0.is_finite() && p.1.is_finite()) {
                let (x,y) = (point.0 - 0.5, point.1 - 0.5);
                let (ix,iy) = (x.floor(), y.floor());
                let (fx,fy) = (x-ix,y-iy);
                let mass: f64 = [(ix,iy,(1.0-fx)*(1.0-fy)), (ix+1.0,iy,fx*(1.0-fy)),
                 (ix,iy+1.0,(1.0-fx)*fy), (ix+1.0,iy+1.0,fx*fy)]
                    .iter().filter(|(x,y,_)| *x >= self.min_x && *x < self.max_x && *y >= self.min_y && *y < self.max_y)
                    .map(|(_,_,w)| w).sum();
                if mass > 0.0 {
                    sum[0] += ((mass * Self::MASS + ROUND) - ROUND).max(1.0);
                    sum[2] += 1.0;
                } else {
                    sum[1] += near(point);
                }
            }
            return sum;
        }
        let within =
            |p: (f64, f64)| (p.0 >= self.min_x) & (p.0 < self.max_x) & (p.1 >= self.min_y) & (p.1 < self.max_y);
        let one = |p: (f64, f64)| {
            let inside = within(p);
            let n = near(p);
            (if inside { 1.0 } else { 0.0 }, if inside { 0.0 } else { n })
        };
        let (mut hits, mut away) = ([0.0; LANES], [0.0; LANES]);
        let (chunks, last) = points.lanes::<LANES>();
        for (x, y) in chunks {
            // Paquet entier dans la fenêtre : ni racine ni division.
            let inside: [bool; LANES] = std::array::from_fn(|l| within((x[l], y[l])));
            if inside.iter().fold(true, |a, b| a & b) {
                hits[0] += LANES as f64;
                continue;
            }
            let v: [(f64, f64); LANES] = std::array::from_fn(|l| one((x[l], y[l])));
            for l in 0..LANES {
                hits[l] += v[l].0;
                away[l] += v[l].1;
            }
        }
        let (mut hits, mut away) = (hits.iter().sum::<f64>(), away.iter().sum::<f64>());
        for point in last.iter() {
            let (h, a) = one(point);
            hits += h;
            away += a;
        }
        [hits * Self::MASS, away, hits]
    }
}

/// Tirage des `c` et itération des orbites, pour une arithmétique donnée.
trait Sampler: Sync {
    type Point: Clone + Send;

    /// Tirage uniforme du régime historique (deux appels au LCG).
    fn uniform_legacy(&self, rng: &mut Rng) -> Self::Point;
    fn in_domain(&self, point: &Self::Point) -> bool;

    /// Tirage uniforme sur le domaine canonique pour les chaînes.
    fn uniform_chain(&self, rng: &mut ChainRng) -> Self::Point;

    /// Déplace `c` d'un rayon log-uniforme, exprimé en **spans de la vue
    /// cible** (donc minuscule en zoom profond : la haute précision de `c` doit
    /// survivre au déplacement).
    fn mutate(&self, c: &Self::Point, radius_spans: f64, rng: &mut ChainRng) -> Self::Point;

    /// Itère l'orbite de `c` et remplit `out` des points visités, en fraction
    /// de pixel de la vue cible.
    fn trace(&self, c: &Self::Point, spec: &OrbitSpec, out: &mut Trajectory) -> Trace;

    /// [`Sampler::trace`] sans écrire les tours répétés d'une orbite
    /// exactement périodique (`Trace::missing`).
    fn trace_compact(&self, c: &Self::Point, spec: &OrbitSpec, out: &mut Trajectory) -> Trace {
        self.trace(c, spec, out)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Arithmétique f64
// ─────────────────────────────────────────────────────────────────────────────

struct F64Sampler {
    center_x: f64,
    center_y: f64,
    span_x: f64,
    span_y: f64,
    scale_x: f64,
    scale_y: f64,
    /// Abandon des orbites EXACTEMENT périodiques (cf. [`F64Sampler::trace`]).
    cycle_cut: bool,
    cancel: Arc<AtomicBool>,
    minimum_escape: u32,
    transient: u32,
}

impl F64Sampler {
    fn new(params: &FractalParams) -> Self {
        let span_x = params.span_x;
        let span_y = params.span_y;
        Self {
            center_x: params.center_x,
            center_y: params.center_y,
            span_x,
            span_y,
            scale_x: f64::from(params.width) / span_x,
            scale_y: f64::from(params.height) / span_y,
            cycle_cut: crate::fractal::cycle::shortcut_enabled(),
            cancel: Arc::new(AtomicBool::new(false)),
            minimum_escape: if params.fractal_type==crate::fractal::FractalType::Buddhabrot {params.density.minimum_escape} else {0},
            transient: params.density.transient,
        }
    }

    #[inline]
    fn project(&self, z: Complex64) -> (f64, f64) {
        (
            (z.re - self.center_x + self.span_x * 0.5) * self.scale_x,
            (z.im - self.center_y + self.span_y * 0.5) * self.scale_y,
        )
    }
}

impl Sampler for F64Sampler {
    type Point = Complex64;
    fn in_domain(&self, p: &Complex64) -> bool { (-2.5..=1.5).contains(&p.re) && (-1.5..=1.5).contains(&p.im) }

    fn uniform_legacy(&self, rng: &mut Rng) -> Complex64 {
        let x = SAMPLE_CENTER_X + (rng.next_f64() - 0.5) * SAMPLE_SPAN_X;
        let y = SAMPLE_CENTER_Y + (rng.next_f64() - 0.5) * SAMPLE_SPAN_Y;
        Complex64::new(x, y)
    }

    fn uniform_chain(&self, rng: &mut ChainRng) -> Complex64 {
        let x = SAMPLE_CENTER_X + (rng.next_f64() - 0.5) * SAMPLE_SPAN_X;
        let y = SAMPLE_CENTER_Y + (rng.next_f64() - 0.5) * SAMPLE_SPAN_Y;
        Complex64::new(x, y)
    }

    fn mutate(&self, c: &Complex64, radius_spans: f64, rng: &mut ChainRng) -> Complex64 {
        let (dx, dy) = mutation_offset(radius_spans, rng);
        Complex64::new(c.re + dx * self.span_x, c.im + dy * self.span_x)
    }

    fn trace(&self, c: &Complex64, spec: &OrbitSpec, out: &mut Trajectory) -> Trace {
        self.run(c, spec, out, false)
    }

    fn trace_compact(&self, c: &Complex64, spec: &OrbitSpec, out: &mut Trajectory) -> Trace {
        self.run(c, spec, out, self.transient == 0)
    }
}

impl F64Sampler {
    fn run(&self, c: &Complex64, spec: &OrbitSpec, out: &mut Trajectory, compact: bool) -> Trace {
        out.clear();
        let mut z = Complex64::new(0.0, 0.0);
        let mut escaped = false;
        let mut escape_iter = 0u32;
        let (mut period, mut missing) = (0usize, 0usize);
        // Dès que `z` reprend BIT POUR BIT une valeur déjà visitée (Brent, test
        // tous les 8 pas), l'orbite est exactement périodique : elle ne
        // s'échappera jamais.
        // - Orbites échappées seules retenues (Buddhabrot, Nebulabrot) : on
        //   l'abandonne. Elle coûtait `iter_max` itérations et autant de points
        //   pour être jetée — l'essentiel du temps d'un tirage uniforme.
        // - Orbites prisonnières retenues (Anti-Buddhabrot) : le reste de la
        //   trajectoire est la répétition du cycle, recopiée ou — `compact` —
        //   seulement comptée.
        let mut checkpoint = [u64::MAX; 2];
        let (mut checkpoint_iter, mut checkpoint_next) = (0u32, 8u32);

        let mut next = 0;
        'orbit: while next < spec.iter_max {
            if next % 64 == 0 && self.cancel.load(Ordering::Relaxed) { out.clear(); return Trace::default(); }
            // Par huit points : la place est réservée une fois.
            let first = next;
            next = spec.iter_max.min(first + trajectory::BLOCK as u32);
            let (xs, ys) = out.room();
            for k in 0..(next - first) as usize {
                z = z * z + c;
                (xs[k], ys[k]) = self.project(z);
                // Une norme sous la borne est finie : un seul test par pas.
                if z.norm_sqr() <= spec.bailout_sq {
                    continue;
                }
                let finite = z.re.is_finite() && z.im.is_finite();
                escaped = finite || spec.nan_counts_as_escape;
                escape_iter = if finite { first + k as u32 + 1 } else { 0 };
                out.grow(k + finite as usize);
                break 'orbit;
            }
            out.grow((next - first) as usize);
            let iter = next - 1;

            if self.cycle_cut && iter % 8 == 7 {
                let bits = [z.re.to_bits(), z.im.to_bits()];
                if bits == checkpoint {
                    if !spec.keep_escaped {
                        period = (iter - checkpoint_iter) as usize;
                        missing = (spec.iter_max - iter - 1) as usize;
                    }
                    break;
                }
                if iter >= checkpoint_next {
                    checkpoint = bits;
                    checkpoint_iter = iter;
                    checkpoint_next = iter.saturating_mul(2);
                }
            }
        }

        if missing > 0 && !compact {
            out.repeat(period, missing);
            missing = 0;
        }
        if !spec.keep_escaped { out.skip(self.transient as usize); }
        Trace {
            kept: escaped == spec.keep_escaped && (!escaped || escape_iter >= self.minimum_escape) && !out.is_empty(),
            escape_iter,
            period,
            missing,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Arithmétique MPC — vues dont un pixel n'est plus résolvable en f64
// ─────────────────────────────────────────────────────────────────────────────

struct MpcSampler {
    center_x: Float,
    center_y: Float,
    span_x: Float,
    span_y: Float,
    width: f64,
    height: f64,
    bailout_sq: Float,
    prec: u32,
    cancel: Arc<AtomicBool>,
    minimum_escape: u32,
    transient: u32,
}

impl MpcSampler {
    fn new(params: &FractalParams, spec: &OrbitSpec) -> Self {
        let prec = crate::fractal::perturbation::compute_perturbation_precision_bits(params)
            .max(params.engine.precision_bits)
            .max(64);
        let parse = |hp: Option<&String>, fallback: f64| {
            hp.and_then(|value| Float::parse(value).ok())
                .map(|value| Float::with_val(prec, value))
                .unwrap_or_else(|| Float::with_val(prec, fallback))
        };
        Self {
            center_x: parse(params.center_x_hp.as_ref(), params.center_x),
            center_y: parse(params.center_y_hp.as_ref(), params.center_y),
            span_x: parse(params.span_x_hp.as_ref(), params.span_x),
            span_y: parse(params.span_y_hp.as_ref(), params.span_y),
            width: f64::from(params.width),
            height: f64::from(params.height),
            bailout_sq: Float::with_val(prec, spec.bailout_sq),
            prec,
            cancel: Arc::new(AtomicBool::new(false)),
            minimum_escape: if params.fractal_type==crate::fractal::FractalType::Buddhabrot {params.density.minimum_escape} else {0},
            transient: params.density.transient,
        }
    }

    #[inline]
    fn project(&self, z: &Complex) -> (f64, f64) {
        let mut x = Float::with_val(self.prec, z.real());
        x -= &self.center_x;
        x /= &self.span_x;
        x += 0.5;
        let mut y = Float::with_val(self.prec, z.imag());
        y -= &self.center_y;
        y /= &self.span_y;
        y += 0.5;
        (x.to_f64() * self.width, y.to_f64() * self.height)
    }

    #[inline]
    fn norm_sqr(&self, z: &Complex) -> Float {
        let mut re2 = z.real().clone();
        re2 *= z.real();
        let mut im2 = z.imag().clone();
        im2 *= z.imag();
        let mut sum = Float::with_val(self.prec, re2);
        sum += im2;
        sum
    }
}

impl Sampler for MpcSampler {
    type Point = Complex;
    fn in_domain(&self, p: &Complex) -> bool { p.real() >= &-2.5 && p.real() <= &1.5 && p.imag() >= &-1.5 && p.imag() <= &1.5 }

    fn uniform_legacy(&self, rng: &mut Rng) -> Complex {
        let mut x = Float::with_val(self.prec, SAMPLE_SPAN_X);
        x *= rng.next_f64() - 0.5;
        x += SAMPLE_CENTER_X;
        let mut y = Float::with_val(self.prec, SAMPLE_SPAN_Y);
        y *= rng.next_f64() - 0.5;
        y += SAMPLE_CENTER_Y;
        Complex::with_val(self.prec, (x, y))
    }

    fn uniform_chain(&self, rng: &mut ChainRng) -> Complex {
        let mut x = Float::with_val(self.prec, SAMPLE_SPAN_X);
        x *= rng.next_f64() - 0.5;
        x += SAMPLE_CENTER_X;
        let mut y = Float::with_val(self.prec, SAMPLE_SPAN_Y);
        y *= rng.next_f64() - 0.5;
        y += SAMPLE_CENTER_Y;
        Complex::with_val(self.prec, (x, y))
    }

    fn mutate(&self, c: &Complex, radius_spans: f64, rng: &mut ChainRng) -> Complex {
        let (dx, dy) = mutation_offset(radius_spans, rng);
        // Le déplacement est calculé DANS le span : à 1e-40, un offset f64
        // s'évanouirait à l'addition.
        let mut x = Float::with_val(self.prec, &self.span_x * dx);
        x += c.real();
        let mut y = Float::with_val(self.prec, &self.span_x * dy);
        y += c.imag();
        Complex::with_val(self.prec, (x, y))
    }

    fn trace(&self, c: &Complex, spec: &OrbitSpec, out: &mut Trajectory) -> Trace {
        out.clear();
        let mut z = Complex::with_val(self.prec, (0.0, 0.0));
        let mut escaped = false;
        let mut escape_iter = 0u32;

        for iter in 0..spec.iter_max {
            if iter % 64 == 0 && self.cancel.load(Ordering::Relaxed) { out.clear(); return Trace::default(); }
            let mut next = z.clone();
            next *= &z;
            next += c;
            z = next;

            if !z.real().is_finite() || !z.imag().is_finite() {
                escaped = spec.nan_counts_as_escape;
                break;
            }

            let mag2 = self.norm_sqr(&z);

            out.push(self.project(&z));

            if mag2 > self.bailout_sq {
                escaped = true;
                escape_iter = iter + 1;
                break;
            }
        }

        if !spec.keep_escaped { out.skip(self.transient as usize); }
        Trace {
            kept: escaped == spec.keep_escaped && (!escaped || escape_iter >= self.minimum_escape) && !out.is_empty(),
            escape_iter,
            ..Trace::default()
        }
    }
}

/// Déplacement log-uniforme : couvre trois décades d'échelles autour de la
/// fenêtre courante, pour explorer aussi bien la structure fine que la
/// structure large sans réglage par scène.
#[inline]
fn mutation_offset(radius_spans: f64, rng: &mut ChainRng) -> (f64, f64) {
    const RATIO: f64 = 1.0e-3;
    let hi = radius_spans * 0.5;
    let lo = hi * RATIO;
    let radius = lo * (-RATIO.ln() * rng.next_f64()).exp();
    let angle = std::f64::consts::TAU * rng.next_f64();
    (radius * angle.cos(), radius * angle.sin())
}

// ─────────────────────────────────────────────────────────────────────────────
// Accumulation
// ─────────────────────────────────────────────────────────────────────────────

/// Accumulateur en virgule fixe : `channels` plans de `width × height`.
struct Density {
    channels: Vec<Vec<AtomicU64>>,
    width: usize,
    height: usize,
    filter: DepositFilter,
    overflow: AtomicBool,
    thresholds: [u32; 3],
    groups: Vec<Vec<AtomicU64>>,
    /// Case de diagnostic (16 × 12) de chaque colonne et de chaque ligne.
    coarse_x: Vec<u8>,
    coarse_y: Vec<u8>,
    /// Cumuls propres à chaque fil rayon, versés dans `channels` et `groups` par
    /// [`Density::gather`].
    locals: Vec<std::sync::Mutex<Local>>,
    /// Chaque fil a ses propres plans : sur des plans partagés, chaque point
    /// déposé fait changer de cœur une ligne de cache. Mais il faut les mettre
    /// à zéro et les verser : perdant si peu de points tombent dans l'image.
    own_planes: bool,
    /// Points déposés, connus après [`Density::gather`].
    touches: u64,
}

/// Cumuls d'un seul fil.
#[derive(Default)]
struct Local {
    /// Un plan par canal ; vide tant que le fil n'a rien déposé.
    planes: Vec<Vec<u64>>,
    /// Cases de diagnostic par groupe, en quatre jeux : une orbite proche d'un
    /// cycle retombe sans cesse dans la même case, et sur un seul jeu chaque
    /// addition attendrait la précédente.
    cells: Vec<[[u64; 192]; 4]>,
    touches: u64,
}

/// `cell += mass` ; vrai si la somme déborde.
#[inline(always)]
fn pour(cell: &mut u64, mass: u64) -> bool {
    let (sum, over) = cell.overflowing_add(mass);
    *cell = sum;
    over
}

/// Mémoire des plans propres aux fils, au plus.
const LOCAL_BYTES: usize = 256 << 20;
/// Plans par fil si un lot dépose plus d'un point pour tant de cases de ces plans.
const OWN_PLANES_RATIO: u64 = 2;

impl Density {
    fn new(channels: usize, width: usize, height: usize) -> Self {
        Self {
            channels: (0..channels)
                .map(|_| (0..width * height).map(|_| AtomicU64::new(0)).collect())
                .collect(),
            width,
            height,
            filter: DepositFilter::Point,
            overflow: AtomicBool::new(false),
            thresholds: [50, 500, 5000],
            groups: (0..4).map(|_| (0..192).map(|_|AtomicU64::new(0)).collect()).collect(),
            coarse_x: (0..width).map(|x| (x * 16 / width).min(15) as u8).collect(),
            coarse_y: (0..height).map(|y| ((y * 12 / height).min(11) * 16) as u8).collect(),
            locals: (0..rayon::current_num_threads()).map(|_| Default::default()).collect(),
            own_planes: false,
            touches: 0,
        }
    }

    /// Choisit entre plans partagés et plans par fil, d'après les points déposés
    /// par un lot semblable. L'image n'en dépend pas : ce sont des sommes d'entiers.
    fn expect(&mut self, touches: u64) {
        let cells = self.locals.len() * self.channels.len() * self.width * self.height;
        self.own_planes = cells * 8 <= LOCAL_BYTES && touches > cells as u64 / OWN_PLANES_RATIO;
    }

    /// Verse les cumuls des fils dans `channels` et `groups`. À appeler avant de les lire.
    fn gather(&mut self) {
        let locals: Vec<Local> =
            std::mem::take(&mut self.locals).into_iter().map(|l| l.into_inner().unwrap_or_default()).collect();
        for (k, plane) in self.channels.iter_mut().enumerate() {
            let from: Vec<&[u64]> = locals.iter().filter_map(|l| l.planes.get(k)).map(|p| &p[..]).collect();
            let overflow = &self.overflow;
            const ROW: usize = 16_384;
            plane.par_chunks_mut(ROW).enumerate().for_each(|(part, cells)| {
                for local in &from {
                    for (cell, &mass) in cells.iter_mut().zip(&local[part * ROW..]) {
                        if pour(cell.get_mut(), mass) {
                            overflow.store(true, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
        self.touches = locals.iter().map(|l| l.touches).sum();
        for (g, group) in self.groups.iter().enumerate() {
            for set in locals.iter().filter_map(|l| l.cells.get(g)).flatten() {
                for (cell, &mass) in group.iter().zip(set).filter(|(_, m)| **m > 0) {
                    self.bump(cell, mass);
                }
            }
        }
    }

    /// Dépose `weight` sur chaque point de la trajectoire tombant dans la
    /// fenêtre, pour chaque canal sélectionné par `mask`.
    fn splat(&self, trajectory: &Trajectory, weight: u64, mask: u32, group: usize) {
        self.splat_trace(trajectory, &Trace::default(), 1, weight, mask, group);
    }

    /// [`Density::splat`] d'une trajectoire abrégée : les points du cycle
    /// pèsent autant de fois que l'orbite y repasse, le tout `repeat` fois. Renvoie `true` si un point
    /// au moins tombe dans la fenêtre.
    fn splat_trace(&self, trajectory: &Trajectory, trace: &Trace, repeat: u64, weight: u64, mask: u32, group: usize) -> bool {
        if weight == 0 || mask == 0 {
            return false;
        }
        let mut hit = false;
        let own = rayon::current_thread_index().and_then(|i| self.locals.get(i)).and_then(|l| l.try_lock().ok());
        let mut own = own.map(|mut own| {
            if own.cells.is_empty() {
                if self.own_planes {
                    own.planes = vec![vec![0; self.width * self.height]; self.channels.len()];
                }
                own.cells = vec![[[0; 192]; 4]; self.groups.len()];
            }
            own
        });
        if let Some(own) = own.as_mut().filter(|_| self.filter == DepositFilter::Point) {
            let own = &mut **own;
            for (points, turns) in trace.parts(trajectory.points()) {
                match weight.checked_mul(turns).and_then(|m| m.checked_mul(repeat)) {
                    Some(mass) => {
                        let touches = self.splat_points(points, mass, mask, &mut own.cells[group], &mut own.planes);
                        own.touches += touches;
                        hit |= touches > 0;
                    }
                    None => self.overflow.store(true, Ordering::Relaxed),
                }
            }
            return hit;
        }
        // Cumul local des 192 cases de diagnostic : partagées par tous les
        // fils, elles étaient le point de contention de CHAQUE dépôt.
        let mut coarse = [0u64; 192];
        let mut own = own.as_mut().filter(|_| self.own_planes).map(|own| &mut own.planes[..]);
        for (i, point) in trajectory.points().iter().enumerate() {
            let turns = trace.turns(i, trajectory.len()) * repeat;
            if self.filter == DepositFilter::Bilinear {
                let (x,y) = (point.0 - 0.5, point.1 - 0.5);
                if !x.is_finite() || !y.is_finite() { continue; }
                let (ix,iy) = (x.floor(), y.floor());
                let (fx,fy) = (x-ix,y-iy);
                let fractions = [(1.0-fx)*(1.0-fy), fx*(1.0-fy), (1.0-fx)*fy, fx*fy];
                let mut left = weight;
                for (i, fraction) in fractions.into_iter().enumerate() {
                    let mass = if i == 3 { left } else { ((weight as f64 * fraction).floor() as u64).min(left) };
                    left -= mass;
                    hit |= self.add(ix + (i%2) as f64, iy + (i/2) as f64, mass, turns, mask, &mut coarse, &mut own);
                }
            } else {
                hit |= self.add(point.0, point.1, weight, turns, mask, &mut coarse, &mut own);
            }
        }
        for (cell, &mass) in self.groups[group].iter().zip(&coarse) {
            if mass > 0 {
                self.bump(cell, mass);
            }
        }
        hit
    }

    /// Dépose `mass` sur chacun de ces points, triés par paquets : le côté de la
    /// fenêtre où tombe un point est imprévisible, et une erreur de prédiction
    /// coûte plus que le pas d'orbite qui l'a produit.
    fn splat_points(
        &self,
        points: Points,
        mass: u64,
        mask: u32,
        cells: &mut [[u64; 192]; 4],
        planes: &mut [Vec<u64>],
    ) -> u64 {
        const LANES: usize = 8;
        let (w, h) = (self.width as f64, self.height as f64);
        let (mut touches, mut over) = (0, false);
        // `[0, w)` ⇔ `floor(x)` dans l'image, NaN compris (cf. `add`).
        let inside = |x: f64, y: f64| (x >= 0.0) & (x < w) & (y >= 0.0) & (y < h);
        // Partie entière d'un point de l'image, par les bits de `x + 2⁵²` :
        // `as` n'a pas d'équivalent vectoriel (il sature et teste NaN).
        const SHIFT: f64 = (1u64 << 52) as f64;
        let floor = |x: f64| {
            let near = x + SHIFT;
            (near.to_bits() & 0xffff_ffff) - u64::from(near - SHIFT > x)
        };
        let (chunks, last) = points.lanes::<LANES>();
        let (mut rest_x, mut rest_y) = ([-1.0; LANES], [-1.0; LANES]);
        rest_x[..last.len()].copy_from_slice(last.x);
        rest_y[..last.len()].copy_from_slice(last.y);
        for (x, y) in chunks.chain((last.len() > 0).then_some((&rest_x, &rest_y))) {
            let keep: [u64; LANES] = std::array::from_fn(|l| (inside(x[l], y[l]) as u64) << l);
            let mut keep = keep.iter().fold(0, |a, b| a | b);
            if keep == 0 {
                continue;
            }
            touches += keep.count_ones() as u64;
            // Hors de l'image : la case 0, jamais lue.
            let at = |v: &[f64; LANES]| -> [u64; LANES] {
                std::array::from_fn(|l| floor(if v[l] >= 0.0 { v[l] } else { 0.0 }))
            };
            let (x, y) = (at(x), at(y));
            let deposit = |l: usize, cells: &mut [[u64; 192]; 4], planes: &mut [Vec<u64>]| {
                let (x, y) = (x[l] as usize, y[l] as usize);
                let mut over = pour(&mut cells[l % 4][(self.coarse_y[y] + self.coarse_x[x]) as usize], mass);
                let at = y * self.width + x;
                if self.own_planes {
                    for (_, plane) in planes.iter_mut().enumerate().filter(|(k, _)| mask & (1 << k) != 0) {
                        over |= pour(&mut plane[at], mass);
                    }
                } else {
                    for (_, plane) in self.channels.iter().enumerate().filter(|(k, _)| mask & (1 << k) != 0) {
                        self.bump(&plane[at], mass);
                    }
                }
                over
            };
            if keep == (1 << LANES) - 1 {
                for l in 0..LANES {
                    over |= deposit(l, cells, planes);
                }
                continue;
            }
            while keep != 0 {
                over |= deposit(keep.trailing_zeros() as usize % LANES, cells, planes);
                keep &= keep - 1;
            }
        }
        if over {
            self.overflow.store(true, Ordering::Relaxed);
        }
        touches
    }

    /// Dépose `turns` fois `mass` dans la case de `(x, y)`. Un point à gauche
    /// ou au-dessus de la fenêtre (coordonnée dans `]-1, 0[`) doit être REJETÉ,
    /// pas replié sur la première colonne : pour une largeur entière `w`,
    /// `floor(x) ∈ [0, w)` ⇔ `x ∈ [0, w)` (NaN rejeté des deux côtés), et sur
    /// `[0, w)` la troncature `as usize` EST le `floor`, fonction LOGICIELLE
    /// sans SSE4.1 (binaires baseline x86-64 des releases).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn add(
        &self,
        x: f64,
        y: f64,
        mass: u64,
        turns: u64,
        mask: u32,
        coarse: &mut [u64; 192],
        own: &mut Option<&mut [Vec<u64>]>,
    ) -> bool {
        if !(x >= 0.0 && y >= 0.0 && x < self.width as f64 && y < self.height as f64) {
            return false;
        }
        let Some(mass) = mass.checked_mul(turns) else {
            self.overflow.store(true, Ordering::Relaxed);
            return true;
        };
        let (px, py) = (x as usize, y as usize);
        let cell = &mut coarse[(self.coarse_y[py] + self.coarse_x[px]) as usize];
        match cell.checked_add(mass) {
            Some(sum) => *cell = sum,
            None => self.overflow.store(true, Ordering::Relaxed),
        }
        let at = py * self.width + px;
        match own {
            Some(planes) => {
                for (_, plane) in planes.iter_mut().enumerate().filter(|(k, _)| mask & (1 << k) != 0) {
                    let (sum, over) = plane[at].overflowing_add(mass);
                    plane[at] = sum;
                    if over {
                        self.overflow.store(true, Ordering::Relaxed);
                    }
                }
            }
            None => {
                for (_, plane) in self.channels.iter().enumerate().filter(|(k, _)| mask & (1 << k) != 0) {
                    self.bump(&plane[at], mass);
                }
            }
        }
        true
    }

    /// Addition atomique ; un débordement est signalé (l'accumulateur est alors
    /// jeté par l'appelant).
    #[inline]
    fn bump(&self, cell: &AtomicU64, mass: u64) {
        if cell.fetch_add(mass, Ordering::Relaxed).checked_add(mass).is_none() {
            self.overflow.store(true, Ordering::Relaxed);
        }
    }

    /// Masse par pixel, en unités « points d'orbite » : le régime uniforme y
    /// retrouve exactement ses comptes entiers.
    fn into_mass(self) -> Vec<Vec<f64>> {
        self.channels
            .into_iter()
            .map(|plane| {
                plane
                    .into_iter()
                    .map(|cell| cell.into_inner() as f64 / WEIGHT_SCALE as f64)
                    .collect()
            })
            .collect()
    }
}

/// Fenêtre cible en fraction de pixel.
fn target_window(width: usize, height: usize) -> Window {
    Window {
        min_x: 0.0,
        max_x: width as f64,
        min_y: 0.0,
        max_y: height as f64,
        filter: DepositFilter::Point,
    }
}

/// Géométrie de l'amorçage : de combien la fenêtre cible doit être dilatée
/// pour englober le domaine canonique. Calculée une fois, en haute précision
/// quand la vue l'exige — à 1e-40 le rapport ne tient plus dans un `f64` naïf.
///
/// Les fenêtres intermédiaires sont **concentriques** sur la vue cible et
/// décroissent géométriquement : la suite est donc emboîtée, chaque étape
/// contenant la suivante. Une interpolation qui déplacerait aussi le centre
/// paraît plus directe mais échoue : sur une vue décentrée, les dernières
/// étapes translatent la fenêtre de plusieurs dizaines de largeurs alors
/// qu'elle ne mesure plus qu'une largeur — aucune chaîne ne peut suivre un
/// saut pareil, et la population s'éteint (mesuré : plus rien dès ×10 000).
struct AnnealGeometry {
    cover_x: f64,
    cover_y: f64,
}

impl AnnealGeometry {
    fn new(params: &FractalParams, mpc: Option<&MpcSampler>) -> Self {
        let (ratio_x, ratio_y, offset_x, offset_y) = match mpc {
            Some(sampler) => {
                let prec = sampler.prec;
                let ratio_x = Float::with_val(prec, SAMPLE_SPAN_X) / &sampler.span_x;
                let ratio_y = Float::with_val(prec, SAMPLE_SPAN_Y) / &sampler.span_y;
                let offset_x =
                    Float::with_val(prec, SAMPLE_CENTER_X - &sampler.center_x) / &sampler.span_x;
                let offset_y =
                    Float::with_val(prec, SAMPLE_CENTER_Y - &sampler.center_y) / &sampler.span_y;
                (
                    ratio_x.to_f64(),
                    ratio_y.to_f64(),
                    offset_x.to_f64(),
                    offset_y.to_f64(),
                )
            }
            None => (
                SAMPLE_SPAN_X / params.span_x,
                SAMPLE_SPAN_Y / params.span_y,
                (SAMPLE_CENTER_X - params.center_x) / params.span_x,
                (SAMPLE_CENTER_Y - params.center_y) / params.span_y,
            ),
        };
        // Dilatation qui, centrée sur la vue, contient tout le domaine.
        Self {
            cover_x: (ratio_x + 2.0 * offset_x.abs()).max(1.0),
            cover_y: (ratio_y + 2.0 * offset_y.abs()).max(1.0),
        }
    }

    /// Fenêtre de l'étape `t ∈ [0, 1]` : `t = 0` englobe le domaine canonique,
    /// `t = 1` est exactement la vue.
    fn window(&self, t: f64, width: usize, height: usize) -> Window {
        let rest = 1.0 - t;
        let half_x = 0.5 * self.cover_x.powf(rest) * width as f64;
        let half_y = 0.5 * self.cover_y.powf(rest) * height as f64;
        let (center_x, center_y) = (0.5 * width as f64, 0.5 * height as f64);
        Window {
            min_x: center_x - half_x,
            max_x: center_x + half_x,
            min_y: center_y - half_y,
            max_y: center_y + half_y,
            filter: DepositFilter::Point,
        }
    }

    /// Largeur de la fenêtre de l'étape, en spans de la vue cible : c'est
    /// l'échelle de départ des mutations à cette étape.
    fn span_at(&self, t: f64) -> f64 {
        self.cover_x.powf(1.0 - t)
    }

    fn is_usable(&self) -> bool {
        self.cover_x.is_finite() && self.cover_y.is_finite()
    }
}

/// Budget d'une exécution Metropolis. Tout est dérivé du nombre d'échantillons
/// du régime uniforme : le coût total reste comparable.
struct MetropolisPlan {
    chains: usize,
    stages: usize,
    steps_per_stage: usize,
    burn_in: usize,
    chain_steps: usize,
}

impl MetropolisPlan {
    /// Une étape d'amorçage par octave de zoom : la fenêtre se resserre d'un
    /// facteur ~2 à chaque fois, ce qu'une chaîne peut suivre par mutations
    /// locales.
    ///
    /// À budget CONSTANT, la longueur des chaînes arbitre entre mélange et
    /// indépendance : trop courtes, elles restent où l'amorçage les a laissées
    /// et n'ont pas amorti son coût ; trop longues, elles explorent bien mais
    /// sont trop peu nombreuses pour couvrir l'image. Mesuré contre un tirage
    /// uniforme à très gros budget (corrélation à ×8, erreur relative à ×40),
    /// l'optimum est large et plat autour du millier de pas :
    ///
    /// | pas    |   64 |  256 |  512 | 1024 | 4096 |
    /// |--------|------|------|------|------|------|
    /// | corr   | 0,81 | 0,93 | 0,95 | 0,96 | 0,96 |
    /// | erreur | 0,18 | 0,15 | 0,15 | 0,15 | 0,18 |
    fn new(num_samples: usize, cover: f64) -> Self {
        let stages = (cover.max(2.0).log2().ceil() as usize).clamp(2, 192);
        let steps_per_stage = 32;
        let warmup = stages * steps_per_stage;
        let per_chain = warmup + CHAIN_LENGTH + CHAIN_LENGTH / 8;
        let chains = (num_samples / per_chain.max(1)).clamp(32, 65_536);
        let budget = (num_samples / chains).saturating_sub(warmup).max(64);
        let burn_in = budget / 8;
        Self {
            chains,
            stages,
            steps_per_stage,
            burn_in,
            chain_steps: budget - burn_in,
        }
    }
}

/// Régime d'échantillonnage. `Auto` est le seul utilisé en production ; les
/// deux régimes forcés servent à les comparer entre eux sur une vue où ils sont
/// tous deux viables.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Auto,
    Uniform,
    Metropolis,
}

/// Forçage manuel du régime (`FRACTALL_DENSITY_SAMPLING=uniform|metropolis`) :
/// sert à comparer les deux échantillonneurs sur une même scène, et de porte de
/// sortie si l'un d'eux se comporte mal sur une vue particulière.
fn forced_mode() -> Option<Mode> {
    match std::env::var("FRACTALL_DENSITY_SAMPLING").ok()?.as_str() {
        "uniform" | "uniforme" => Some(Mode::Uniform),
        "metropolis" | "mh" => Some(Mode::Metropolis),
        _ => None,
    }
}

/// Sélection du régime. Publique pour que les tests puissent l'interroger.
pub(crate) fn uses_metropolis(params: &FractalParams) -> bool {
    let span_x = params
        .span_x_hp
        .as_ref()
        .and_then(|hp| Float::parse(hp).ok())
        .map(|parsed| Float::with_val(128, parsed))
        .unwrap_or_else(|| Float::with_val(128, params.span_x));
    if !span_x.is_finite() || span_x <= 0 {
        return false;
    }
    Float::with_val(128, SAMPLE_SPAN_X) / span_x > METROPOLIS_MIN_ZOOM
}

/// Accumule la densité des orbites dans `channels` plans.
///
/// `channel_mask` sélectionne les plans nourris par une orbite selon son
/// itération d'évasion (Nebulabrot expose trois profondeurs ; les autres types
/// renvoient toujours `1`).
pub(crate) fn accumulate(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    spec: &OrbitSpec,
    num_samples: usize,
    channels: usize,
    channel_mask: fn(u32) -> u32,
    use_mpc: bool,
) -> Option<Vec<Vec<f64>>> {
    accumulate_with_mode(
        params,
        cancel,
        spec,
        num_samples,
        channels,
        channel_mask,
        use_mpc,
        Mode::Auto,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_with_mode(
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    spec: &OrbitSpec,
    num_samples: usize,
    channels: usize,
    channel_mask: fn(u32) -> u32,
    use_mpc: bool,
    mode: Mode,
) -> Option<Vec<Vec<f64>>> {
    let width = params.width as usize;
    let height = params.height as usize;
    let mut density = Density::new(channels, width, height);

    let completed = if use_mpc {
        let mut sampler = MpcSampler::new(params, spec);
        sampler.cancel = cancel.clone();
        let geometry = AnnealGeometry::new(params, Some(&sampler));
        drive(
            &sampler,
            &geometry,
            params,
            cancel,
            spec,
            num_samples,
            channel_mask,
            &density,
            mode,
        )
    } else {
        let mut sampler = F64Sampler::new(params);
        sampler.cancel = cancel.clone();
        let geometry = AnnealGeometry::new(params, None);
        drive(
            &sampler,
            &geometry,
            params,
            cancel,
            spec,
            num_samples,
            channel_mask,
            &density,
            mode,
        )
    };

    density.gather();
    (completed && !cancel.load(Ordering::Relaxed) && !density.overflow.load(Ordering::Relaxed)).then(|| density.into_mass())
}

#[allow(clippy::too_many_arguments)]
fn drive<S: Sampler>(
    sampler: &S,
    geometry: &AnnealGeometry,
    params: &FractalParams,
    cancel: &Arc<AtomicBool>,
    spec: &OrbitSpec,
    num_samples: usize,
    channel_mask: fn(u32) -> u32,
    density: &Density,
    mode: Mode,
) -> bool {
    let metropolis = match forced_mode().unwrap_or(mode) {
        Mode::Auto => uses_metropolis(params),
        Mode::Uniform => false,
        Mode::Metropolis => true,
    };
    if metropolis && geometry.is_usable() {
        run_metropolis(
            sampler,
            geometry,
            cancel,
            spec,
            num_samples,
            channel_mask,
            density,
        )
    } else {
        run_uniform(sampler, cancel, spec, num_samples, channel_mask, density)
    }
}

/// Régime historique : un tirage uniforme par échantillon, poids unitaire.
fn run_uniform<S: Sampler>(
    sampler: &S,
    cancel: &Arc<AtomicBool>,
    spec: &OrbitSpec,
    num_samples: usize,
    channel_mask: fn(u32) -> u32,
    density: &Density,
) -> bool {
    let cancelled = AtomicBool::new(false);

    (0..num_samples).into_par_iter().for_each(|sample_idx| {
        if sample_idx % 10_000 == 0 && cancel.load(Ordering::Relaxed) {
            cancelled.store(true, Ordering::Relaxed);
            return;
        }
        if cancelled.load(Ordering::Relaxed) {
            return;
        }

        let mut rng = Rng::new((sample_idx as u32).wrapping_mul(12345).wrapping_add(42));
        let c = sampler.uniform_legacy(&mut rng);

        TRAJECTORY.with(|buf| {
            let mut trajectory = buf.borrow_mut();
            let trace = sampler.trace_compact(&c, spec, &mut trajectory);
            if trace.kept {
                density.splat_trace(&trajectory, &trace, 1, WEIGHT_SCALE, channel_mask(trace.escape_iter), 0);
            }
        });
    });

    !cancelled.load(Ordering::Relaxed)
}

/// État courant d'une chaîne.
#[derive(Clone)]
struct ChainState<P> {
    point: P,
    trajectory: Trajectory,
    trace: Trace,
    /// Contribution à la fenêtre de l'étape courante.
    contribution: Score,
    /// Échelle de mutation, en fenêtres de l'étape courante. Adaptée au fil des
    /// pas : la sensibilité `dz/dc` varie de plusieurs ordres de grandeur d'une
    /// scène à l'autre, aucun rayon fixe ne convient partout.
    radius_scale: f64,
}

/// Régime Metropolis-Hastings : amorçage recuit par population de chaînes,
/// puis échantillonnage pondéré `1/contribution`.
///
/// L'amorçage progresse par étapes SYNCHRONISÉES. Une chaîne qui perd toute
/// contribution en resserrant la fenêtre est perdue pour de bon — mesuré ~25 %
/// d'attrition par étape, soit zéro survivant au bout d'une dizaine d'octaves.
/// À chaque barrière, les chaînes mortes sont donc **ré-échantillonnées** sur
/// une survivante (Monte-Carlo séquentiel) : la population reste entière
/// jusqu'à la vue cible, à n'importe quelle profondeur.
fn run_metropolis<S: Sampler>(
    sampler: &S,
    geometry: &AnnealGeometry,
    cancel: &Arc<AtomicBool>,
    spec: &OrbitSpec,
    num_samples: usize,
    channel_mask: fn(u32) -> u32,
    density: &Density,
) -> bool {
    let plan = MetropolisPlan::new(num_samples, geometry.cover_x.max(geometry.cover_y));
    let (width, height) = (density.width, density.height);
    let final_window = target_window(width, height);
    let cancelled = AtomicBool::new(false);

    let mut states: Vec<Option<ChainState<S::Point>>> = vec![None; plan.chains];
    let mut rngs: Vec<ChainRng> = (0..plan.chains)
        .map(|chain| ChainRng::new(chain as u64))
        .collect();

    for stage in 0..plan.stages {
        if cancel.load(Ordering::Relaxed) {
            return false;
        }
        let t = stage as f64 / (plan.stages - 1).max(1) as f64;
        let window = geometry.window(t, width, height);
        let stage_span = geometry.span_at(t);

        states
            .par_iter_mut()
            .zip(rngs.par_iter_mut())
            .for_each(|(state, rng)| {
                if cancelled.load(Ordering::Relaxed) {
                    return;
                }
                if let Some(state) = state.as_mut() {
                    state.contribution = window.score(&state.trajectory, &state.trace);
                }
                TRAJECTORY.with(|buf| {
                    step_chain(
                        sampler,
                        spec,
                        &window,
                        stage_span,
                        plan.steps_per_stage,
                        rng,
                        state,
                        &mut buf.borrow_mut(),
                        None,
                        cancel,
                    );
                });
            });

        if std::env::var("FRACTALL_MH_DEBUG").is_ok() {
            let alive = states
                .iter()
                .filter(|state| {
                    state
                        .as_ref()
                        .is_some_and(|state| state.contribution.hits > 0)
                })
                .count();
            eprintln!(
                "[MH] stage {stage}/{} live_chains={alive}/{} window={stage_span:.3e} spans",
                plan.stages, plan.chains
            );
        }
        if !resample(&mut states) {
            // Aucune chaîne ne contribue à cette échelle : la fenêtre visée est
            // vide de densité, il n'y a rien à tracer.
            return !cancelled.load(Ordering::Relaxed);
        }
    }

    states
        .par_iter_mut()
        .zip(rngs.par_iter_mut())
        .for_each(|(state, rng)| {
            if cancel.load(Ordering::Relaxed) {
                cancelled.store(true, Ordering::Relaxed);
                return;
            }
            if cancelled.load(Ordering::Relaxed) {
                return;
            }
            if let Some(state) = state.as_mut() {
                state.contribution = final_window.score(&state.trajectory, &state.trace);
            }
            TRAJECTORY.with(|buf| {
                let mut trajectory = buf.borrow_mut();
                // Rodage : le noyau finit de s'ajuster à la fenêtre CIBLE avant
                // qu'on ne dépose quoi que ce soit. Sans lui, une chaîne au
                // rayon mal réglé reste bloquée des milliers de pas sur le même
                // état — dont elle redépose la masse à chaque pas, ce qui crible
                // l'image de points chauds.
                step_chain(
                    sampler,
                    spec,
                    &final_window,
                    1.0,
                    plan.burn_in,
                    rng,
                    state,
                    &mut trajectory,
                    None,
                    cancel,
                );
                step_chain(
                    sampler,
                    spec,
                    &final_window,
                    1.0,
                    plan.chain_steps,
                    rng,
                    state,
                    &mut trajectory,
                    Some((density, channel_mask, 0)),
                    cancel,
                );
            });
        });

    !cancelled.load(Ordering::Relaxed)
}

/// Remplace les chaînes éteintes par une copie d'une survivante. La source est
/// choisie par une fonction de l'indice, pas par un tirage : la population
/// reconstituée ne dépend donc pas de l'ordre d'exécution.
///
/// Renvoie `false` si plus aucune chaîne ne contribue.
fn resample<P: Clone>(states: &mut [Option<ChainState<P>>]) -> bool {
    let alive: Vec<usize> = states
        .iter()
        .enumerate()
        .filter(|(_, state)| {
            state
                .as_ref()
                .is_some_and(|state| state.contribution.hits > 0)
        })
        .map(|(index, _)| index)
        .collect();
    if alive.is_empty() {
        return false;
    }
    for index in 0..states.len() {
        let dead = states[index]
            .as_ref()
            .is_none_or(|state| state.contribution.hits == 0);
        if dead {
            let source = alive[index.wrapping_mul(2_654_435_761) % alive.len()];
            states[index] = states[source].clone();
        }
    }
    true
}

/// Dépose `held` fois l'orbite d'un état de chaîne. Poids `1/f` : chaque pas
/// dépose au plus une unité de masse au total, ce qui corrige le biais
/// d'échantillonnage de la chaîne. Un état qui touche la fenêtre a `soft ≥ 1`
/// (filtre ponctuel), donc un poids borné.
fn deposit<P>(sink: DensitySink<'_>, state: Option<&ChainState<P>>, held: u64) {
    let (Some((density, mask, group)), Some(state)) = (sink, state) else { return };
    if held == 0 {
        return;
    }
    let escape_iter = state.trace.escape_iter;
    let mask = if density.channels.len() == 3 {
        density.thresholds.iter().enumerate().fold(0, |m, (i, t)| m | if escape_iter <= *t { 1 << i } else { 0 })
    } else {
        mask(escape_iter)
    };
    let weight = (WEIGHT_SCALE as f64 / state.contribution.soft).round() as u64;
    density.splat_trace(&state.trajectory, &state.trace, held, weight, mask, group);
}

/// Avance la chaîne de `steps` pas sur `window`. Quand `sink` est fourni,
/// l'état courant est projeté à CHAQUE pas — accepté ou non : c'est l'état de
/// la chaîne, pas la proposition, qui échantillonne la distribution cible.
#[allow(clippy::too_many_arguments)]
fn step_chain<S: Sampler>(
    sampler: &S,
    spec: &OrbitSpec,
    window: &Window,
    radius_spans: f64,
    steps: usize,
    rng: &mut ChainRng,
    current: &mut Option<ChainState<S::Point>>,
    proposal: &mut Trajectory,
    sink: DensitySink<'_>,
    cancel: &Arc<AtomicBool>,
) -> (u64, u64, u64) {
    /// Fraction des propositions tirées à neuf sur tout le domaine : évite
    /// qu'une chaîne reste piégée dans un bassin isolé.
    const RESTART_RATE: f64 = 0.1;
    /// Adaptation de l'échelle de mutation (Robbins-Monro) : on grandit après
    /// une acceptation, on rétrécit après un rejet. Le point fixe est un taux
    /// d'acceptation d'environ 18 %, dans la plage utile d'une marche
    /// aléatoire. L'adaptation doit être RAPIDE : chaque étape d'amorçage
    /// resserre la fenêtre, et une chaîne n'y dispose que de quelques dizaines
    /// de pas pour retrouver la bonne échelle.
    const GROW: f64 = 1.4;
    const SHRINK: f64 = 0.93;
    const SCALE_BOUNDS: (f64, f64) = (1.0e-12, 8.0);

    let mut stats = (0,0,0);
    // Pas passés sur l'état courant, pas encore déposés : une proposition
    // rejetée redépose la même orbite, autant le faire une seule fois.
    let mut held = 0u64;
    for step in 0..steps {
        // Une chaîne profonde peut occuper plusieurs secondes en MPC : elle
        // doit rester interruptible sans attendre sa fin.
        if step % 64 == 0 && cancel.load(Ordering::Relaxed) {
            return stats;
        }
        let scale = current.as_ref().map_or(1.0, |state| state.radius_scale);
        let restart = current.is_none() || rng.next_f64() < RESTART_RATE;
        let candidate = match (restart, current.as_ref()) {
            (false, Some(state)) => sampler.mutate(&state.point, radius_spans * scale, rng),
            _ => sampler.uniform_chain(rng),
        };

        let trace = if sampler.in_domain(&candidate) {sampler.trace_compact(&candidate, spec, proposal)} else {proposal.clear();Trace::default()};
        let contribution = if trace.kept {
            window.score(proposal, &trace)
        } else {
            Score::default()
        };

        // Proposition symétrique (déplacement isotrope ou tirage uniforme) :
        // le rapport des probabilités de transition vaut 1, l'acceptation se
        // réduit au rapport des contributions. Une chaîne sans contribution
        // accepte le premier candidat viable — c'est son amorçage.
        let accept = match current.as_ref() {
            None => contribution.soft > 0.0,
            Some(state) if state.contribution.soft <= 0.0 => contribution.soft > 0.0,
            Some(state) => {
                contribution.soft >= state.contribution.soft
                    || contribution.soft / state.contribution.soft > rng.next_f64()
            }
        };

        stats.0 += 1;
        if accept {
            stats.1 += 1;
            deposit(sink, current.as_ref(), std::mem::take(&mut held));
            if let Some(state) = current.as_mut() {
                std::mem::swap(&mut state.trajectory, proposal);
                state.point = candidate;
                state.trace = trace;
                state.contribution = contribution;
            } else {
                *current = Some(ChainState {
                    point: candidate,
                    trajectory: std::mem::take(proposal),
                    trace,
                    contribution,
                    radius_scale: 1.0,
                });
            }
        }

        // ⚠️ L'adaptation est réservée à l'amorçage. Un noyau qui s'ajuste au
        // taux d'acceptation local égalise le pas de la marche DANS LA FENÊTRE,
        // c'est-à-dire qu'il annule exactement le jacobien `dz/dc` — or c'est
        // lui qui fait la densité. Mesuré : image quasi uniforme et corrélation
        // 0,06 avec le tirage uniforme dès ×40. Pendant la mesure, le noyau est
        // donc figé (il reste propre à chaque chaîne, ce qui préserve la
        // réversibilité de chacune).
        if sink.is_none() {
            if let Some(state) = current.as_mut() {
                let adjusted = state.radius_scale * if accept { GROW } else { SHRINK };
                state.radius_scale = adjusted.clamp(SCALE_BOUNDS.0, SCALE_BOUNDS.1);
            }
        }

        if sink.is_some() && current.as_ref().is_some_and(|state| state.contribution.hits > 0) {
            stats.2 += 1;
            held += 1;
        }
    }
    deposit(sink, current.as_ref(), held);
    stats
}

thread_local! {
    static TRAJECTORY: std::cell::RefCell<Trajectory> =
        const { std::cell::RefCell::new(Trajectory::new()) };
}

#[cfg(test)]
mod cycle_cut_tests {
    use super::*;
    use crate::fractal::definitions::default_params_for_type;
    use crate::fractal::FractalType;

    #[test]
    fn proximity_to_zero_does_not_prove_an_orbit_is_bounded() {
        let params = default_params_for_type(FractalType::Buddhabrot, 64, 48);
        let c = Complex64::new(-0.023293804616416836, -0.7626456622642637);
        let mut z = Complex64::default();
        for _ in 0..51 { z = z * z + c; }
        assert!(z.norm_sqr() < 0.25, "historical shortcut rejected this orbit");
        let spec = OrbitSpec { iter_max: 200, bailout_sq: 16.0,
            nan_counts_as_escape: false, keep_escaped: true };
        let mut path = Trajectory::new();
        let trace = F64Sampler::new(&params).trace(&c, &spec, &mut path);
        assert!(trace.kept);
        assert_eq!(trace.escape_iter, 95);
        let sampler = MpcSampler::new(&params, &spec);
        let trace = sampler.trace(&Complex::with_val(sampler.prec, (c.re, c.im)), &spec, &mut path);
        assert!(trace.kept);
        assert_eq!(trace.escape_iter, 95);
    }

    #[test]
    fn escape_depth_is_an_iteration_count() {
        let params = default_params_for_type(FractalType::Nebulabrot, 8, 8);
        let spec = OrbitSpec { iter_max: 2, bailout_sq: 4.0,
            nan_counts_as_escape: false, keep_escaped: true };
        let mut path = Trajectory::new();
        assert_eq!(F64Sampler::new(&params).trace(&Complex64::new(3.0, 0.0), &spec, &mut path).escape_iter, 1);
        let sampler = MpcSampler::new(&params, &spec);
        assert_eq!(sampler.trace(&Complex::with_val(sampler.prec, (3, 0)), &spec, &mut path).escape_iter, 1);
    }

    /// Abandonner une orbite exactement périodique ne change l'issue d'AUCUN
    /// tirage : même verdict `kept`, même itération d'évasion, et — pour les
    /// orbites retenues, les seules dont la trajectoire est lue — mêmes
    /// points. L'Anti-Buddhabrot (orbites prisonnières retenues) n'est pas
    /// raccourci du tout.
    #[test]
    fn abandoning_periodic_orbits_changes_no_outcome() {
        let params = default_params_for_type(FractalType::Nebulabrot, 64, 48);
        let mut on = F64Sampler::new(&params);
        on.cycle_cut = true;
        let mut off = F64Sampler::new(&params);
        off.cycle_cut = false;
        let spec = |iter_max: u32, keep_escaped: bool| OrbitSpec {
            iter_max,
            bailout_sq: 16.0,
            nan_counts_as_escape: !keep_escaped,
            keep_escaped,
        };
        let specs = [
            spec(5000, true),
            spec(2000, true),
            spec(7, true),
            spec(3000, false),
        ];
        let mut rng = ChainRng::new(0x5EED_CAFE);
        let mut points: Vec<Complex64> = (0..3000).map(|_| on.uniform_chain(&mut rng)).collect();
        points.extend([
            Complex64::new(0.0, 0.0),
            Complex64::new(-1.0, 0.0),
            Complex64::new(-0.1226, 0.7449),
            Complex64::new(0.25, 0.0),
            Complex64::new(-0.75, 0.0),
            Complex64::new(-2.0, 0.0),
            Complex64::new(-1.7548776662466927, 0.0),
        ]);
        let (mut a, mut b) = (Trajectory::new(), Trajectory::new());
        let mut abandoned = 0usize;
        for s in &specs {
            for c in &points {
                let ta = on.trace(c, s, &mut a);
                let tb = off.trace(c, s, &mut b);
                assert_eq!(ta.kept, tb.kept, "kept ≠ pour c={c:?}");
                assert_eq!(ta.escape_iter, tb.escape_iter, "escape_iter ≠ pour c={c:?}");
                if ta.kept {
                    assert!(
                        a.len() == b.len()
                            && a.points().iter().zip(b.points().iter()).all(|(p, q)| {
                                p.0.to_bits() == q.0.to_bits() && p.1.to_bits() == q.1.to_bits()
                            }),
                        "trajectoire retenue ≠ pour c={c:?}"
                    );
                } else if a.len() < b.len() {
                    assert!(s.keep_escaped, "une orbite prisonnière retenue a été raccourcie");
                    abandoned += 1;
                }
            }
        }
        assert!(abandoned > 300, "raccourci inopérant : {abandoned} orbites abandonnées");
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// Coût de l'orbite, de la note et du dépôt sur de vraies chaînes, à un fil.
    #[test]
    #[ignore]
    fn bench_steps() {
        let mut p = crate::fractal::default_params_for_type(crate::fractal::FractalType::AntiBuddhabrot, 640, 360);
        (p.center_x, p.center_y) = (-0.426422119140625, -0.152142333984375);
        (p.span_x, p.span_y) = (4.0 / 64.0 * 16.0 / 9.0, 4.0 / 64.0);
        p.iteration_max = 1000;
        let s = F64Sampler::new(&p);
        let spec = OrbitSpec { iter_max: 1000, bailout_sq: 4.0, nan_counts_as_escape: true, keep_escaped: false };
        let mut rng = ChainRng::new(3);
        let mut all = Vec::new();
        let mut buf = Trajectory::new();
        let w = target_window(640, 360);
        let g = AnnealGeometry::new(&p, None);
        let cancel = Arc::new(AtomicBool::new(false));
        while all.len() < 2000 {
            let mut st = None;
            for k in 0..14 { let u = k as f64 / 13.0; let w = g.window(u, 640, 360);
                if let Some(s) = st.as_mut() { let s: &mut ChainState<Complex64> = s; s.contribution = w.score(&s.trajectory, &s.trace); }
                step_chain(&s, &spec, &w, g.span_at(u), 64, &mut rng, &mut st, &mut buf, None, &cancel); }
            for _ in 0..50 { step_chain(&s, &spec, &w, 1.0, 1, &mut rng, &mut st, &mut buf, None, &cancel);
              if let Some(s) = st.as_ref() { all.push((s.point, s.trajectory.clone(), Trace { kept: true, escape_iter: 0, period: s.trace.period, missing: s.trace.missing })); } }
        }
        let points: usize = all.iter().map(|a| a.1.len()).sum();
        let hits: u64 = all.iter().map(|a| w.score(&a.1, &a.2).hits as u64).sum();
        println!("{points} points, {hits} touches (cycles comptés)");
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| for _ in 0..2 {
            let time = |name: &str, f: &mut dyn FnMut()| { let t = std::time::Instant::now(); f(); println!("{name} {:.2} ns/point", t.elapsed().as_nanos() as f64 / points as f64); };
            time("orbite", &mut || for a in &all { std::hint::black_box(s.trace_compact(&a.0, &spec, &mut buf)); });
            time("note", &mut || for a in &all { std::hint::black_box(w.score(&a.1, &a.2)); });
            let d = Density::new(1, 640, 360);
            time("depot", &mut || for a in &all { std::hint::black_box(d.splat_trace(&a.1, &a.2, 1, 77, 1, 0)); });
        });
    }
}
