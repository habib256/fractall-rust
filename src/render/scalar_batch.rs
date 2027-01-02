//! Boucles f64 des types HORS BYTECODE par voies : 8 pixels de front.
//!
//! Les boucles de `scalar_reliability` (Magnet, Alpha, Mandelbulb, Barnsley,
//! Phoenix, Multibrot demi-entier) et de `iterations` (Nova, Pickover) étaient
//! bornées par la LATENCE de leur chaîne racine → division, un pixel par fil.
//! Ici chaque opération s'applique à [`LANES`] pixels, sans branchement, et
//! une voie est rechargée dès qu'elle sort — même principe que
//! `bytecode::interp_batch` pour les formules à opcodes.
//!
//! **Bit-identique au scalaire** : mêmes opérations IEEE dans le même ordre
//! (y compris les `± 0·x` de `Complex::mul` par un réel), même compte, même
//! `z`, même drapeau « non fiable », même cadence du raccourci des cycles
//! exacts (verrou `batch_matches_scalar_loops_bit_for_bit`). Les sorties
//! rares (pôle de Magnet, racine hors plage) ne sont pas portées : le pixel
//! est refait par la boucle scalaire de référence.

use num_complex::Complex64;

use crate::fractal::bytecode::direct_simd::V;
use crate::fractal::{FractalParams, FractalType};
use crate::render::scalar_reliability as sr;

#[path = "scalar_batch_kernels.rs"]
mod kernels;

/// Pixels de front (deux registres `ymm` par grandeur).
const LANES: usize = 8;

/// Masque par voie (`!0` = vrai), forme que LLVM garde dans les registres.
#[derive(Clone, Copy)]
struct M<const L: usize>([u64; L]);

impl<const L: usize> M<L> {
    const NONE: Self = M([0; L]);
    #[inline(always)]
    fn or(self, o: Self) -> Self {
        M(std::array::from_fn(|l| self.0[l] | o.0[l]))
    }
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        M(std::array::from_fn(|l| self.0[l] & o.0[l]))
    }
    #[inline(always)]
    fn not(self) -> Self {
        M(std::array::from_fn(|l| !self.0[l]))
    }
    #[inline(always)]
    fn any(self) -> bool {
        self.0.iter().fold(0, |a, b| a | b) != 0
    }
}

/// Comparaison voie par voie.
#[inline(always)]
fn cmp<const L: usize>(a: V<L>, b: V<L>, f: impl Fn(f64, f64) -> bool) -> M<L> {
    M(std::array::from_fn(|l| if f(a.0[l], b.0[l]) { !0 } else { 0 }))
}

#[inline(always)]
fn select<const L: usize>(m: M<L>, a: V<L>, b: V<L>) -> V<L> {
    V(std::array::from_fn(|l| if m.0[l] != 0 { a.0[l] } else { b.0[l] }))
}

/// État des voies. `p` : constantes du pixel, `x` : état annexe — leur sens
/// dépend du noyau.
#[derive(Clone, Copy)]
struct St<const L: usize> {
    zr: V<L>,
    zi: V<L>,
    /// `|z|²` tel que la boucle le compare à `R²`.
    n2: V<L>,
    /// Pas précédent (Phoenix ; 0 ailleurs).
    yr: V<L>,
    yi: V<L>,
    /// Borne d'erreur (`E` ou `E²`).
    e: V<L>,
    p: [V<L>; 5],
    x: [V<L>; 5],
    bad: M<L>,
}

/// Pas d'un type. Toutes les méthodes sont `inline(always)` : elles doivent
/// se fondre dans la copie `avx2,fma` de [`drive`].
trait Kernel<const L: usize>: Copy {
    /// Le raccourci de cycle observe chaque pas (`observe_each`) ou un sur 8.
    const EACH: bool;
    /// `y` fait partie de l'état comparé par le raccourci de cycle.
    const HAS_Y: bool = false;
    /// Faux si le pas qui sort n'est pas compté (Nova).
    const COUNTS_EXIT: bool = true;
    /// La boucle teste-t-elle `|z| < R` avant le premier pas ?
    const TESTS_START: bool = true;
    /// Charge le pixel `c` dans la voie `l` (`y`, `x`, `bad` déjà à zéro).
    /// `extra` : cf. `scalar_reliability::iterate_tracked_at`.
    fn load(&self, s: &mut St<L>, l: usize, c: Complex64, extra: f64);
    /// Un pas : `(sorties, voies à refaire en scalaire)`.
    fn step(&self, s: &mut St<L>) -> (M<L>, M<L>);
    /// Valeur d'itération et drapeau du pixel sorti après `i` pas.
    #[inline(always)]
    fn finish(&self, s: &St<L>, l: usize, i: u32) -> (u32, bool) {
        (i, s.bad.0[l] != 0)
    }
    /// Boucle scalaire de référence.
    fn scalar(&self, c: Complex64, extra: f64) -> (u32, Complex64, bool);
}

/// Orbite à reprendre : `z` après `it` pas, à `e` près, du pixel `point` (à
/// l'arrondi d'un pixel près).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Resume {
    pub point: Complex64,
    pub it: u32,
    pub z: Complex64,
    pub e: f64,
}

/// Les points d'un lot.
#[derive(Clone, Copy)]
enum Points<'a> {
    /// Depuis le début : pixel, erreur au-delà de l'arrondi (vide : aucune).
    Fresh(&'a [Complex64], &'a [f64]),
    Mid(&'a [Resume]),
}

impl Points<'_> {
    fn len(&self) -> usize {
        match self {
            Points::Fresh(p, _) => p.len(),
            Points::Mid(m) => m.len(),
        }
    }
    #[inline(always)]
    fn get(&self, i: usize) -> (Complex64, f64) {
        match self {
            Points::Fresh(p, extra) => (p[i], extra.get(i).copied().unwrap_or(0.0)),
            Points::Mid(m) => (m[i].point, 0.0),
        }
    }
}

/// Itère `points` par `k`. `stop_bad` : un pixel signalé sort au relevé
/// suivant (32 pas au plus : rien à tester à chaque pas), son compte et son `z` sont ceux
/// de ce pas. `out` reçoit `(itérations, z, non_fiable)`.
#[cfg_attr(
    all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))),
    inline(always)
)]
fn drive<K: Kernel<L>, const L: usize>(
    k: K,
    points: Points<'_>,
    iteration_max: u32,
    (b2, stop_bad): (f64, bool),
    out: &mut [(u32, Complex64, bool)],
) {
    const FREE: usize = usize::MAX;
    const NEVER: u32 = u32::MAX;
    // Mêmes échéances que `CycleCut` : relevé au pas 8, puis 16, 32…
    let first_ck = if crate::fractal::cycle::shortcut_enabled() { 8 } else { NEVER };
    let zero = V::splat(0.0);
    // Même sentinelle que `CycleCut` : aucun calcul ne produit ce NaN-là.
    let never = f64::from_bits(u64::MAX);
    let nan = V::splat(never);
    let mut s = St {
        zr: zero,
        zi: zero,
        n2: zero,
        yr: zero,
        yi: zero,
        e: zero,
        p: [zero; 5],
        x: [zero; 5],
        bad: M::NONE,
    };
    // Point de contrôle du cycle (NaN : ne se compare égal à rien).
    let (mut ckr, mut cki, mut ckyr, mut ckyi) = (nan, nan, nan, nan);
    let mut idx = [FREE; L];
    let mut live = M::<L>::NONE;
    let mut it = [0u32; L];
    let mut ck_at = [0u32; L];
    let mut cke = [0.0f64; L];
    let mut ck_next = [NEVER; L];
    let mut next = 0usize;
    loop {
        for l in 0..L {
            while idx[l] == FREE && next < points.len() {
                let (c, extra) = points.get(next);
                s.yr.0[l] = 0.0;
                s.yi.0[l] = 0.0;
                for v in s.x.iter_mut() {
                    v.0[l] = 0.0;
                }
                s.bad.0[l] = 0;
                k.load(&mut s, l, c, extra);
                it[l] = 0;
                if let Points::Mid(m) = points {
                    let m = &m[next];
                    (s.zr.0[l], s.zi.0[l], s.n2.0[l]) = (m.z.re, m.z.im, m.z.norm_sqr());
                    (s.e.0[l], s.bad.0[l], it[l]) = (m.e, 0, m.it);
                }
                if iteration_max == 0 || (K::TESTS_START && !(s.n2.0[l] < b2)) {
                    let (i, bad) = k.finish(&s, l, 0);
                    out[next] = (i, Complex64::new(s.zr.0[l], s.zi.0[l]), bad);
                } else {
                    idx[l] = next;
                    live.0[l] = !0;
                    ck_next[l] = first_ck.max((it[l] / 8 + 1) * 8);
                    ckr.0[l] = never;
                }
                next += 1;
            }
        }
        // Pas à faire avant la prochaine échéance (plafond, relevé de cycle).
        let mut budget = if stop_bad { 32 } else { u32::MAX };
        for l in 0..L {
            if idx[l] != FREE {
                budget = budget.min(iteration_max.min(ck_next[l]) - it[l]);
            }
        }
        if !live.any() {
            break;
        }
        // Boucle chaude sur une COPIE de l'état : aucune voie n'y est
        // indexée dynamiquement, tout tient en registres.
        let mut t = s;
        let mut done = 0u32;
        let (stop, special) = loop {
            let (stop, special) = k.step(&mut t);
            done += 1;
            let eq = |a: f64, b: f64| a == b;
            let mut hit = cmp(t.zr, ckr, eq).and(cmp(t.zi, cki, eq));
            if K::HAS_Y {
                hit = hit.and(cmp(t.yr, ckyr, eq)).and(cmp(t.yi, ckyi, eq));
            }
            if done == budget || stop.or(special).or(hit).and(live).any() {
                break (stop, special);
            }
        };
        s = t;
        for l in 0..L {
            if idx[l] == FREE {
                continue;
            }
            it[l] += done;
            let z = Complex64::new(s.zr.0[l], s.zi.0[l]);
            let mut leave = None;
            if special.0[l] != 0 {
                let (c, extra) = points.get(idx[l]);
                leave = Some(match points {
                    Points::Fresh(..) => k.scalar(c, extra),
                    Points::Mid(_) => (it[l], z, true),
                });
            } else if stop.0[l] != 0 {
                let (i, bad) = k.finish(&s, l, it[l] - (!K::COUNTS_EXIT) as u32);
                leave = Some((i, z, bad));
            } else if stop_bad && s.bad.0[l] != 0 {
                leave = Some((k.finish(&s, l, it[l]).0, z, true));
            } else {
                // `CycleCut::check` au bit près.
                let bits = |a: f64, b: f64| a.to_bits() == b.to_bits();
                let same = bits(z.re, ckr.0[l])
                    && bits(z.im, cki.0[l])
                    && (!K::HAS_Y || (bits(s.yr.0[l], ckyr.0[l]) && bits(s.yi.0[l], ckyi.0[l])));
                if same && (K::EACH || it[l] % 8 == 0) {
                    // Orbite reprise : le cycle ne vaut que si sa borne se referme aussi.
                    let closed = matches!(points, Points::Fresh(..)) || s.e.0[l] <= cke[l];
                    if closed && it[l] < iteration_max {
                        let len = it[l] - ck_at[l];
                        it[l] += (iteration_max - 1 - it[l]) / len * len;
                    }
                    ck_next[l] = if closed { NEVER } else { it[l].saturating_mul(2) };
                    ckr.0[l] = never;
                } else if it[l] >= ck_next[l] {
                    (ckr.0[l], cki.0[l]) = (z.re, z.im);
                    (ckyr.0[l], ckyi.0[l]) = (s.yr.0[l], s.yi.0[l]);
                    (ck_at[l], cke[l]) = (it[l], s.e.0[l]);
                    ck_next[l] = it[l].saturating_mul(2);
                }
                if it[l] >= iteration_max {
                    let (i, bad) = k.finish(&s, l, it[l]);
                    leave = Some((i, z, bad));
                }
            }
            if let Some(r) = leave {
                out[idx[l]] = r;
                idx[l] = FREE;
                live.0[l] = 0;
            }
        }
    }
}

/// [`drive`] compilée avec `avx2,fma` (binaire baseline sur CPU récent) :
/// mêmes opérations, mêmes bits.
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[target_feature(enable = "avx2,fma")]
fn drive_avx2<K: Kernel<L>, const L: usize>(
    k: K,
    points: Points<'_>,
    iteration_max: u32,
    stop: (f64, bool),
    out: &mut [(u32, Complex64, bool)],
) {
    drive::<K, L>(k, points, iteration_max, stop, out)
}

/// Points, arrêt au signalement.
type Lot<'a> = (Points<'a>, bool);

fn run<K: Kernel<LANES>>(k: K, (points, stop_bad): Lot<'_>, p: &FractalParams, out: &mut [(u32, Complex64, bool)]) {
    let stop = (p.bailout * p.bailout, stop_bad);
    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    if crate::fractal::eft::avx2_fma_dispatch() {
        // SAFETY : `avx2` et `fma` présents (détection `cpuid`, lue une fois).
        return unsafe { drive_avx2::<K, LANES>(k, points, p.iteration_max, stop, out) };
    }
    drive::<K, LANES>(k, points, p.iteration_max, stop, out)
}

/// Ce rendu passe-t-il par les voies ? Mêmes conditions que la boucle
/// scalaire suivie pour les types suivis ; un type qui l'est est itéré par la
/// même boucle quand le suivi est coupé (le drapeau est alors ignoré).
pub(crate) fn supported(params: &FractalParams) -> bool {
    if params.channels.enable_orbit_traps
        || params.channels.enable_distance_estimation
        || params.channels.enable_interior_detection
    {
        return false;
    }
    match params.fractal_type {
        FractalType::BarnsleyJulia
        | FractalType::BarnsleyMandelbrot
        | FractalType::AlphaMandelbrot
        | FractalType::AlphaMandelbrotJulia
        | FractalType::Mandelbulb
        | FractalType::MagnetJulia
        | FractalType::MagnetMandelbrot
        | FractalType::Phoenix
        | FractalType::Nova
        | FractalType::PickoverStalks => true,
        // Sous le rayon d'évasion, toute voie est dans le domaine du sinus.
        FractalType::MandelbrotSin | FractalType::JuliaSin => params.bailout <= crate::fractal::vsin::Y_MAX,
        // Seule la puissance 2,5 (défaut) : le noyau en déroule les produits.
        FractalType::Multibrot | FractalType::MultibrotJulia => sr::tracked_half_power(params) == Some(2),
        _ => false,
    }
}

/// Itère `points` ([`supported`] doit être vrai) : `(itérations, z, non
/// fiable)` par point, identiques à `scalar_reliability::iterate_tracked`
/// (types suivis) ou `iterations::iterate_point` (Pickover).
/// `extra` (vide : aucune) : erreur de chaque point au-delà de l'arrondi du
/// pixel.
pub(crate) fn iterate(params: &FractalParams, points: &[Complex64], extra: &[f64]) -> Vec<(u32, Complex64, bool)> {
    iterate_until_flagged(params, points, extra, false)
}

/// [`iterate`] ; `stop_bad` : un pixel non fiable s'arrête au relevé qui suit son signalement
/// (compte et `z` provisoires — à refaire).
pub(crate) fn iterate_until_flagged(
    params: &FractalParams,
    points: &[Complex64],
    extra: &[f64],
    stop_bad: bool,
) -> Vec<(u32, Complex64, bool)> {
    let mut out = vec![(0u32, Complex64::new(0.0, 0.0), false); points.len()];
    kernels::dispatch(params, (Points::Fresh(points, extra), stop_bad), &mut out);
    out
}

/// Le type peut-il reprendre une orbite en cours ([`resume`]) ? Son état est `z` et
/// sa borne, et la sortie ne dépend que de `|z|`. (Alpha Mandelbrot et Mandelbulb le
/// pourraient ; leur transitoire couvre presque toute l'orbite, ils n'y gagnent rien.)
pub(crate) fn resumable(params: &FractalParams) -> bool {
    use FractalType as T;
    let kind = matches!(
        params.fractal_type,
        T::MandelbrotSin
            | T::JuliaSin
            | T::MagnetMandelbrot
            | T::MagnetJulia
            | T::Multibrot
            | T::MultibrotJulia
    );
    kind && supported(params)
}

/// Mène `orbits` à leur fin, sur tous les fils ; une orbite signalée s'arrête.
pub(crate) fn resume(params: &FractalParams, orbits: &[Resume]) -> Vec<(u32, Complex64, bool)> {
    use rayon::prelude::*;
    let mut out = vec![(0u32, Complex64::new(0.0, 0.0), false); orbits.len()];
    out.par_chunks_mut(64).zip(orbits.par_chunks(64)).for_each(|(out, orbits)| {
        kernels::dispatch(params, (Points::Mid(orbits), true), out);
    });
    out
}

#[cfg(test)]
#[path = "scalar_batch_tests.rs"]
mod tests;
