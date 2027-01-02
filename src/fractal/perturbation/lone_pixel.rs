//! Quelques pixels Mandelbrot isolés que même le quad-double refuse : une orbite
//! directe chacun, à erreur suivie, sur trois cœurs ([`super::orbit_par`]).
//!
//! C'est le plus souvent le pixel central d'une image de dimensions impaires,
//! quand le centre de vue porte plus de chiffres que la vue n'en demande : posé
//! presque exactement sur un point périodique, il exige des dizaines de
//! milliers de bits que ses voisins n'exigent pas. Le mener en virgule fixe puis
//! en GMP, sur un fil et deux fois par précision, prenait de 20 s à plus d'une
//! heure dans une image qui en demande deux.
//!
//! La précision descend à mesure que l'erreur croît : un seul passage suffit
//! dès que la précision de départ couvre l'orbite. Au-delà de
//! [`work::pixel_budget`], le pixel garde sa valeur approchée et un
//! avertissement.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use num_complex::Complex64;
use rug::{Complex, Float};

use super::orbit_par::ParSqr;
use super::sampling::DcGmpContext;
use super::types::FloatExp;
use crate::fractal::bytecode::direct_dd::E_MAX;
use crate::fractal::{work, FractalParams};

/// Au plus autant de pixels : au-delà, un fil par pixel vaut mieux.
pub(super) const MAX_PIXELS: usize = 3;
/// Bits gardés sous l'erreur présente.
const GUARD: i64 = 40;
/// Précision plancher.
const FLOOR: i64 = 128;

/// ns d'un pas à `bits` sur trois cœurs (machine de référence).
fn step_ns(bits: f64) -> f64 {
    100.0 + 0.3 * bits * (1.0 + (bits / 40_000.0).powf(0.6))
}

/// Fin d'un passage.
enum Pass {
    Done(u32, Complex64),
    /// Précision épuisée à cette itération.
    Spent(u32),
    /// Budget épuisé.
    Over,
}

/// Preuve, au fil de l'orbite, qu'elle ne s'évadera pas.
///
/// Un point `w₀` du disque `|w| ≤ ρ` s'écarte de l'orbite calculée `ẑ` d'au plus
/// `e_k + t_k`, `e_k` étant l'erreur de celle-ci et `t₀ = ρ`, `t₁ = ρ²`,
/// `t_{k+1} ≤ t_k·(2|ẑ_k| + 2e_k + t_k)`. Avec `g_k = Π(2|ẑ_i| + 2e_i)` pour
/// `1 ≤ i < k` et `s_k = Σ g_i/(2|ẑ_i| + 2e_i)`, on a `t_k ≤ 2ρ²·g_k` tant que
/// `2ρ²·s_k ≤ ln 2`. Au retour `q = |ẑ_n| + e_n`, avec `ρ = 2q` : si
/// `8q·g_n ≤ 1`, le disque revient dans lui-même, et l'orbite partie de 0 y repasse
/// sans fin.
struct Trap {
    g: FloatExp,
    s: FloatExp,
    /// Plus grand `g_k`, plus grand `|ẑ_k| + e_k`.
    peak: FloatExp,
    far: f64,
}

impl Trap {
    fn new() -> Self {
        Trap { g: FloatExp::from_f64(1.0), s: FloatExp::zero(), peak: FloatExp::from_f64(1.0), far: 0.0 }
    }

    /// Au point `n ≥ 1`, de module au plus `size`, avant d'en partir.
    #[inline]
    fn closed(&self, size: FloatExp, e: FloatExp, bailout: f64) -> bool {
        let q = (size + e) * (1.0 + 1e-12);
        if (q * self.g).to_f64() > 0.125 {
            return false;
        }
        let r2 = q * q * 8.0;
        (r2 * self.s).to_f64() < 0.69 && self.far + (r2 * self.peak).to_f64() < 0.99 * bailout
    }

    /// Au retour `n`, l'orbite refait-elle la même période assez de fois pour que
    /// l'erreur `f` de [`Patience`] s'y épuise ? Rend le nombre de périodes faites
    /// alors. Majorant d'un retour au suivant : `q' = q + 2q²·g`.
    fn legs(&self, size: FloatExp, e: FloatExp, f: FloatExp) -> Option<u32> {
        let (first, mut f) = (size + e, f);
        let mut q = first;
        for legs in 1..64 {
            let r2 = q * q * 2.0;
            if (r2 * self.s).to_f64() > 0.69 || (r2 * self.peak).to_f64() > 0.5 {
                return None;
            }
            // Un pas ne reprend pas plus de `GUARD + 64` bits (cf. `Patience::step`).
            f = f * self.g * FloatExp::new(1.0, -(GUARD as i32 + 74));
            if f.to_f64() > 1.0 {
                return Some(legs + 1);
            }
            q = first + r2 * self.g;
        }
        None
    }

    /// Quitte le point `ẑ_n`, `n ≥ 1`.
    #[inline]
    fn leave(&mut self, size: FloatExp, e: FloatExp) {
        let twice = (size + e) * (2.0 + 1e-12);
        self.s = self.s + self.g.div(twice);
        self.g = self.g * twice;
        self.peak = self.peak.max(self.g);
        self.far = self.far.max(twice.to_f64());
    }
}

/// Jusqu'où mener un passage.
///
/// Un retour près de 0 rend à l'orbite les bits qu'elle avait perdus : un centre
/// posé près d'un point périodique dure alors bien plus que sa précision de départ
/// ne le dit, sans rien qui annonce sa fin. `f` suit l'erreur SANS ces reprises.
/// Une fois `f` épuisée, l'orbite ne continue que si le plafond est proche, ou
/// jusqu'à la fin de la référence, où se tient le retour qui peut la prouver
/// prisonnière. La règle ne dépend que de la vue, jamais du temps.
struct Patience {
    f: FloatExp,
    spent: Option<u32>,
}

impl Patience {
    #[inline]
    fn step(&mut self, n: u32, slope: FloatExp, local: f64, prec: u32) {
        if self.spent.is_some() {
            return;
        }
        let bits = ((GUARD - self.f.exponent as i64).max(FLOOR) + 63) >> 6 << 6;
        let bits = if self.f.mantissa == 0.0 { prec } else { (bits as u32).min(prec) };
        self.f = self.f * slope + FloatExp::new(local, -(bits as i32));
        if !(self.f.to_f64() < E_MAX) {
            self.spent = Some(n);
        }
    }

    /// L'orbite peut-elle finir à l'itération `n` ?
    fn allows(&self, n: u32, iteration_max: u32, length: &AtomicU32, wait: impl Fn() -> bool) -> bool {
        let Some(spent) = self.spent else { return true };
        if iteration_max - spent <= spent / 2 {
            return true;
        }
        loop {
            match length.load(Ordering::Relaxed) {
                0 if wait() => continue,
                length => return n <= length,
            }
        }
    }
}

/// Orbite de `c` depuis 0, à `prec` bits au départ, payée sur `left`. `None` si annulé.
/// `length` : longueur de l'orbite de référence, 0 tant qu'elle n'est pas connue
/// (cf. [`Patience`]).
fn pass(
    c: &Complex,
    prec: u32,
    params: &FractalParams,
    length: &AtomicU32,
    left: &mut f64,
    cancel: &AtomicBool,
) -> Option<Pass> {
    let (iteration_max, bailout) = (params.iteration_max, params.bailout);
    let mut cost = step_ns(prec as f64);
    let mut z = Complex::new(prec);
    let (mut t1, mut t2) = (Float::new(prec), Float::new(prec));
    let mut par = ParSqr::new(prec);
    // Borne absolue de l'erreur sur `z`.
    let mut e = FloatExp::zero();
    let c_abs = c.real().to_f64().hypot(c.imag().to_f64());
    let (mut n, mut bits) = (0u32, prec);
    let mut unit = FloatExp::new(1.0, -(prec as i32));
    let mut trap = Trap::new();
    let mut patience = Patience { f: FloatExp::zero(), spent: None };
    // Fin au pas `n`, si elle est permise.
    let end = |p: &Patience, n: u32, done: Pass| {
        let wait = || {
            std::thread::sleep(std::time::Duration::from_micros(100));
            !cancel.load(Ordering::Relaxed)
        };
        match p.spent {
            Some(spent) if !p.allows(n, iteration_max, length, wait) => Some(Pass::Spent(spent)),
            _ => Some(done),
        }
    };
    loop {
        let at = Complex64::new(z.real().to_f64(), z.imag().to_f64());
        let size = at.norm() * (1.0 + 1e-15);
        let err = e.to_f64();
        if !(err < E_MAX) {
            return Some(Pass::Spent(patience.spent.unwrap_or(n)));
        }
        if (size - bailout).abs() <= err + 1e-12 * bailout {
            // La norme f64 ne tranche pas : `|z|² − R²` à pleine précision.
            let mut gap = Float::with_val(bits + 64, z.real().square_ref());
            gap += Float::with_val(bits + 64, z.imag().square_ref());
            gap -= bailout * bailout;
            if gap.to_f64().abs() <= 2.1 * bailout * err + 1e-300 {
                return Some(Pass::Spent(patience.spent.unwrap_or(n)));
            }
            if gap.is_sign_positive() {
                return end(&patience, n, Pass::Done(n, at));
            }
        } else if size > bailout {
            return end(&patience, n, Pass::Done(n, at));
        }
        if n >= iteration_max {
            return end(&patience, n, Pass::Done(n, at));
        }
        if n & 0xff == 0 {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(spent) = patience.spent {
                // Longueur encore inconnue : rien ne presse de conclure.
                if length.load(Ordering::Relaxed) != 0 && !patience.allows(n, iteration_max, length, || false) {
                    return Some(Pass::Spent(spent));
                }
            }
        }
        // `z` minuscule (retour de période) : hors du f64.
        let modulus = if size < 1e-280 {
            FloatExp::from_gmp(z.real()).abs() + FloatExp::from_gmp(z.imag()).abs()
        } else {
            FloatExp::from_f64(size)
        };
        if n > 0 {
            if size < 0.1 {
                if trap.closed(modulus, e, bailout) {
                    return end(&patience, n, Pass::Done(iteration_max, at));
                }
                if patience.spent.is_none() {
                    if let Some(legs) = trap.legs(modulus, e, patience.f) {
                        // Bornée jusque-là, et la patience n'irait pas plus loin.
                        let spent = n.saturating_mul(legs);
                        if spent < iteration_max && iteration_max - spent > spent / 2 {
                            return Some(Pass::Spent(spent));
                        }
                    }
                }
            }
            trap.leave(modulus, e);
        }
        let slope = modulus * 2.0 + e;
        let next = e * slope;
        // Précision du pas : `GUARD` bits sous l'erreur qu'il hérite. Un retour près de
        // 0 l'écrase : s'en tenir à celle d'avant y perdrait tout ce qu'il regagne.
        if next.mantissa != 0.0 {
            let need = (GUARD - next.exponent as i64).max(FLOOR);
            let want = (((need + 63) >> 6 << 6) as u32).min(prec);
            if want != bits {
                bits = want;
                z.set_prec(bits);
                t1.set_prec(bits);
                t2.set_prec(bits);
                unit = FloatExp::new(1.0, -(bits as i32));
                cost = step_ns(bits as f64);
            }
        }
        *left -= cost;
        if *left < 0.0 {
            return Some(Pass::Over);
        }
        match par.as_mut() {
            Some(par) => par.step(&mut z, c, &mut t1, &mut t2),
            None => super::orbit::fast_sqr_step(&mut z, c, &mut t1, &mut t2),
        }
        // Moins de dix opérations arrondies, d'opérandes ≤ 2|z|² + |c|.
        let rounding = 24.0 * (size * size + c_abs) + 1e-290;
        let local = unit * rounding;
        patience.step(n, slope, rounding, prec);
        e = next + local;
        n += 1;
    }
}

/// Bits que portent les chiffres écrits du centre de vue.
fn center_bits(params: &FractalParams) -> f64 {
    let digits = |hp: &Option<String>| {
        let mantissa = hp.as_deref().unwrap_or("").split(['e', 'E']).next().unwrap_or("");
        mantissa.bytes().filter(u8::is_ascii_digit).count()
    };
    digits(&params.center_x_hp).max(digits(&params.center_y_hp)) as f64 * std::f64::consts::LOG2_10
}

/// Mène `idx` à son compte exact. `Ok(None)` : au-delà du budget d'un pixel.
/// `Err(())` : annulé.
pub(super) fn exact(
    params: &FractalParams,
    idx: usize,
    length: &AtomicU32,
    cancel: &AtomicBool,
) -> Result<Option<(u32, Complex64)>, ()> {
    let width = params.width.max(1) as usize;
    let start = (super::compute_perturbation_precision_bits(params) as u64 * 3 / 2).max(512);
    // Un centre se donne avec les chiffres qu'exige ce qu'il vise : les passages moins
    // précis que ceux-ci échouent, autant commencer par le dernier qu'on tenterait —
    // sur une part du budget, le reste revenant à l'ordre ordinaire.
    let described = 1.5 * center_bits(params) + 512.0;
    let mut prec = start;
    while 2.0 * prec as f64 <= described.min(params.iteration_max as f64) {
        prec *= 2;
    }
    let mut left = work::pixel_budget() * if prec > start { 0.25 } else { 1.0 };
    let mut steps = params.iteration_max as f64;
    let mut rate = 0.0;
    loop {
        // Itérations que ces bits portent, au rythme du passage précédent. La
        // précision descend : le pas moyen coûte moins de la moitié du premier.
        let reach = if rate > 0.0 { (prec as f64 / rate).min(steps) } else { 0.0 };
        if 0.4 * reach * step_ns(prec as f64) > left || prec > i32::MAX as u64 / 4 {
            return Ok(None);
        }
        let bits = prec as u32;
        let center = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
            Some(Ok(v)) => Float::with_val(bits + 64, v),
            _ => Float::with_val(bits + 64, f),
        };
        let (cx, cy) = (center(&params.center_x_hp, params.center_x), center(&params.center_y_hp, params.center_y));
        let (re, im) = super::direct_point(params, &cx, &cy, &DcGmpContext::new(params, bits + 64), idx, width);
        let c = Complex::with_val(bits, (re, im));
        // `c` arrondi : compté dans l'erreur de chaque pas.
        match pass(&c, bits, params, length, &mut left, cancel).ok_or(())? {
            Pass::Done(n, z) => return Ok(Some((n, z))),
            Pass::Over if prec > start && rate == 0.0 => (prec, left) = (start, work::pixel_budget()),
            Pass::Over => return Ok(None),
            Pass::Spent(n) => {
                rate = prec as f64 / n.max(1) as f64;
                // Le compte est au moins `n` ; doubler, sans dépasser ce que le
                // plafond exige.
                steps = params.iteration_max as f64;
                let cap = 1.1 * rate * steps + 256.0;
                prec = (2 * prec).min(cap as u64).max(prec + prec / 2);
                // Un centre est choisi pour que son orbite s'évade ou se referme
                // dans ce que ses chiffres décrivent. Au-delà, le point est
                // quelconque et rien n'annonce une fin avant le plafond : autant
                // renoncer tout de suite si le plafond est hors budget.
                if prec as f64 > described && 0.4 * steps * step_ns(cap) > left {
                    return Ok(None);
                }
            }
        }
    }
}

/// Chiffres du centre au-delà de ceux de la vue à partir desquels le pixel central
/// est mené d'avance (corpus : il l'exige dès 1,25, jamais sous 1,1).
const DEEPER: f64 = 1.15;
/// Précision de vue sous laquelle l'orbite de référence est trop brève pour rien
/// recouvrir.
const AHEAD_BITS: u32 = 800;

/// Pixel central mené PENDANT l'orbite de référence, qui n'occupe que trois cœurs.
/// Même calcul que [`exact`], donc même issue ; abandonné si personne n'en veut.
pub(super) struct Ahead {
    pub idx: usize,
    pub iteration_max: u32,
    stop: Arc<AtomicBool>,
    length: Arc<AtomicU32>,
    thread: Option<std::thread::JoinHandle<Result<Option<(u32, Complex64)>, ()>>>,
}

impl Ahead {
    /// `None` si le centre ne porte guère plus de chiffres que la vue, si aucun
    /// pixel n'est posé dessus, ou si la machine n'a pas les cœurs.
    /// `FRACTALL_CENTRAL_AHEAD=0` : jamais.
    pub(super) fn start(params: &FractalParams) -> Option<Self> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_CENTRAL_AHEAD").as_deref(), Ok("0") | Ok("off")));
        let (w, h) = (params.width as usize, params.height as usize);
        let sampling = crate::fractal::wisdom::sampling_plan(params);
        let wanted = on
            && w & h & 1 == 1
            && params.fractal_type == crate::fractal::FractalType::Mandelbrot
            && !params.is_hybrid_formula()
            && (params.seed.re, params.seed.im) == (0.0, 0.0)
            && !params.engine.find_nucleus
            && sampling.aa_jitter.is_none()
            && sampling.aa_uniform == [0.0, 0.0]
            && crate::fractal::bytecode::reliability::reliability_mode()
                == crate::fractal::bytecode::reliability::ReliabilityMode::Escalate
            && rayon::current_num_threads() >= 8;
        let prec = super::compute_perturbation_precision_bits(params);
        if !wanted || prec < AHEAD_BITS || center_bits(params) < DEEPER * prec as f64 {
            return None;
        }
        let (idx, stop, view) = (h / 2 * w + w / 2, Arc::new(AtomicBool::new(false)), params.clone());
        let length = Arc::new(AtomicU32::new(0));
        let (flag, until) = (Arc::clone(&stop), Arc::clone(&length));
        let thread = std::thread::Builder::new()
            .name("fractall-central".into())
            .spawn(move || exact(&view, idx, &until, &flag))
            .ok()?;
        Some(Ahead { idx, iteration_max: params.iteration_max, stop, length, thread: Some(thread) })
    }

    /// L'orbite de référence est finie, longue de `n` points.
    pub(super) fn reference_done(&self, n: usize) {
        self.length.store(n.clamp(1, u32::MAX as usize) as u32, Ordering::Relaxed);
    }

    /// L'issue de [`exact`], attendue au besoin.
    pub(super) fn join(mut self, cancel: &AtomicBool) -> Result<Option<(u32, Complex64)>, ()> {
        let thread = self.thread.take().ok_or(())?;
        while !thread.is_finished() {
            if cancel.load(Ordering::Relaxed) {
                return Err(());
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        thread.join().map_err(|_| ())?
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Coût réel d'un pas, pour [`step_ns`].
    #[test]
    #[ignore]
    fn bench_step() {
        crate::fractal::gmp_kernels::tune();
        for bits in [256u32, 512, 1000, 2000, 2100, 2560, 3072, 4000, 5000, 6000, 8000, 16000, 32000, 64000, 128000, 512000] {
            let c = Complex::with_val(bits, (-0.12, 0.74));
            for par in [false, true] {
            let mut z = Complex::new(bits);
            let (mut a, mut b) = (Float::new(bits), Float::new(bits));
            let mut par = if par { ParSqr::new(bits) } else { None };
            let n = (300_000_000 / bits).min(100_000);
            let t = std::time::Instant::now();
            for _ in 0..n {
                match par.as_mut() {
                    Some(p) => p.step(&mut z, &c, &mut a, &mut b),
                    None => super::super::orbit::fast_sqr_step(&mut z, &c, &mut a, &mut b),
                }
            }
            println!("{bits} : {:.0} ns, modèle {:.0}", t.elapsed().as_nanos() as f64 / n as f64, step_ns(bits as f64));
            }
        }
    }

    use crate::fractal::{default_params_for_type, FractalType};

    /// Points chaotiques : même compte et même z que le GMP pur à une précision
    /// trois fois suffisante ; hors budget, aucune valeur inventée.
    #[test]
    fn exact_orbit_matches_plain_gmp() {
        let mut escaped = 0;
        for (cx, cy, cap) in [
            // Antenne et vallée : l'orbite perd ~1 bit par pas.
            ("-1.9", "1e-300", 4000),
            ("-1.99999", "1e-900", 9000),
            ("-1.543689012692076361570855971801747986525203297650983935240", "1e-200", 6000),
            ("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139", 20000),
            // Intérieur : borné jusqu'au plafond.
            ("-0.1", "0.2", 3000),
        ] {
            let mut p = default_params_for_type(FractalType::Mandelbrot, 1, 1);
            (p.center_x, p.center_y) = (cx.parse().unwrap(), cy.parse().unwrap());
            (p.center_x_hp, p.center_y_hp) = (Some(cx.into()), Some(cy.into()));
            p.iteration_max = cap;
            let (n, z) = exact(&p, 0, &AtomicU32::new(1), &AtomicBool::new(false)).unwrap().expect("dans le budget");
            let bits = 3 * cap.max(4000);
            let c = Complex::with_val(bits, (Float::parse(cx).unwrap(), Float::parse(cy).unwrap()));
            let mut w = Complex::new(bits);
            let mut k = 0;
            while k < cap && w.real().to_f64().hypot(w.imag().to_f64()) < p.bailout {
                w.square_mut();
                w += &c;
                k += 1;
            }
            let w = Complex64::new(w.real().to_f64(), w.imag().to_f64());
            assert_eq!(n, k, "{cx} {cy}");
            assert!((z - w).norm() <= 2.0 * E_MAX.max(1e-12 * w.norm()), "{cx} {cy} : {z} ≠ {w}");
            escaped += (n < cap) as usize;
        }
        assert!(escaped >= 3);
    }

    /// Compte en GMP pur, à `bits` bits.
    fn plain(c: &Complex, cap: u32, bailout: f64) -> u32 {
        let bits = c.prec().0;
        let mut z = Complex::new(bits);
        let (mut a, mut b) = (Float::new(bits), Float::new(bits));
        (0..cap)
            .find(|_| {
                let out = z.real().to_f64().hypot(z.imag().to_f64()) >= bailout;
                if !out {
                    super::super::orbit::fast_sqr_step(&mut z, c, &mut a, &mut b);
                }
                out
            })
            .unwrap_or(cap)
    }

    /// Autour d'un minibrot profond, dedans et dehors : la preuve de captivité ne
    /// retient aucune orbite qui s'évade, et le pixel central d'une vue bien plus
    /// large a le compte du GMP, par l'étage dd comme par l'orbite directe.
    #[test]
    fn centres_around_a_minibrot_match_plain_gmp() {
        use super::super::nucleus;
        let prec = 900;
        let f = |s: &str| Float::with_val(prec, Float::parse(s).unwrap());
        let found = nucleus::find_nucleus(
            &f("-0.743643887037158704752191506114774"),
            &f("0.131825904205311970493132056385139"),
            20_000,
            &f("1e-28"),
            prec,
        )
        .expect("minibrot");
        let (n, size) = (found.period, nucleus::hybrid_size_mat2(&found.center_x, &found.center_y, found.period, prec).unwrap());
        assert!(n > 100, "{n}");
        let cap = 30 * n;
        let (mut caught, mut escaped, mut settled) = (0, 0, 0);
        for (x, y) in [
            (0.0, 0.0), (1e-9, 0.0), (0.05, 0.02), (0.1, -0.1), (0.2, 0.0), (-0.5, 0.1), (0.0, 0.6), (-0.9, 0.0),
            (0.26, 0.0), (0.3, 0.0), (0.5, 0.5), (-1.3, 0.1), (-1.9, 0.01), (-2.1, 0.0), (3.0, 1.0),
            (5.0, -3.0), (-12.0, 5.0), (0.0, 10.0), (0.0, -20.0), (40.0, 0.0), (200.0, -90.0),
        ] {
            let (s, [a, b, c, d]) = (size.size.to_gmp(prec), size.k);
            // `size` prend `dz/dc` pour la dérivée en `z` : un facteur `1/|K|` de trop peu.
            let unit = a * a + c * c;
            let (a, b, c, d) = (a / unit, b / unit, c / unit, d / unit);
            let re = Float::with_val(prec, &found.center_x + Float::with_val(prec, &s * (a * x + b * y)));
            let im = Float::with_val(prec, &found.center_y + Float::with_val(prec, &s * (c * x + d * y)));
            let mut p = default_params_for_type(FractalType::Mandelbrot, 5, 5);
            (p.center_x, p.center_y) = (re.to_f64(), im.to_f64());
            (p.center_x_hp, p.center_y_hp) = (Some(re.to_string()), Some(im.to_string()));
            p.iteration_max = cap;
            let z = Complex::with_val(3000, (Float::parse(re.to_string()).unwrap(), Float::parse(im.to_string()).unwrap()));
            let want = plain(&z, cap, p.bailout);
            (p.span_x, p.span_y) = (1e-28, 1e-28);
            (p.span_x_hp, p.span_y_hp) = (None, None);
            let none = AtomicBool::new(false);
            if let Some((got, _)) = exact(&p, 12, &AtomicU32::new(n + 1), &none).unwrap() {
                assert_eq!(got, want, "orbite directe, {x} {y}");
                settled += 1;
            }
            assert_eq!(crate::render::render_escape_time(&p).iterations[12], want, "rendu, {x} {y}");
            caught += (want == cap) as usize;
            escaped += (want < cap) as usize;
        }
        assert!(caught >= 6 && escaped >= 5 && settled >= 12, "{caught} captives, {escaped} évadées, {settled} réglées");
    }

    /// L'orbite menée d'avance rend ce que rend l'orbite menée après coup.
    #[test]
    fn ahead_matches_the_plain_call() {
        let digits = "7".repeat(700);
        let mut p = default_params_for_type(FractalType::Mandelbrot, 5, 5);
        (p.center_x_hp, p.center_y_hp) = (Some(format!("-1.{digits}")), Some("1e-400".into()));
        p.center_x = -1.7777777777777777;
        p.center_y = 0.0;
        (p.span_x_hp, p.span_y_hp) = (Some("1e-250".into()), Some("1e-250".into()));
        (p.span_x, p.span_y) = (1e-250, 1e-250);
        p.iteration_max = 3000;
        let none = AtomicBool::new(false);
        let want = exact(&p, 12, &AtomicU32::new(700), &none).unwrap();
        if rayon::current_num_threads() >= 8 {
            let ahead = Ahead::start(&p).expect("centre bien plus précis que la vue");
            std::thread::sleep(std::time::Duration::from_millis(5));
            ahead.reference_done(700);
            assert_eq!(ahead.join(&none).unwrap().map(|r| r.0), want.map(|r| r.0));
        }
        p.width = 6;
        assert!(Ahead::start(&p).is_none());
    }

    /// Champ d'une scène du corpus.
    fn field(text: &str, key: &str) -> String {
        let line = text.lines().find(|l| l.split('=').next().unwrap().trim() == key).unwrap();
        line.split('=').nth(1).unwrap().trim().trim_matches('"').to_string()
    }

    /// Pixel central des scènes où l'erreur de la référence passe l'arrondi du
    /// double-double : compte de production contre GMP pur.
    #[test]
    fn central_pixels_beyond_the_reference_match_plain_gmp() {
        for (text, bits) in [
            (include_str!("../../../toml/e1000.toml"), 16_000u32),
            (include_str!("../../../toml/test3.toml"), 16_000),
        ] {
            let (x, y) = (field(text, "real"), field(text, "imag"));
            let mut p = default_params_for_type(FractalType::Mandelbrot, 5, 5);
            crate::fractal::ViewHp::from_center_and_zoom(&x, &y, &field(text, "zoom"), 5, 5, bits).unwrap().write_to_params(&mut p);
            p.iteration_max = field(text, "iterations").parse().unwrap();
            let c = Complex::with_val(bits, (Float::parse(&x).unwrap(), Float::parse(&y).unwrap()));
            assert_eq!(crate::render::render_escape_time(&p).iterations[12], plain(&c, p.iteration_max, p.bailout));
        }
    }

    /// Centres du corpus prouvés captifs ou menés au plafond, comparés au GMP pur.
    #[test]
    #[ignore]
    fn corpus_centres_match_plain_gmp() {
        crate::fractal::gmp_kernels::tune();
        for (text, bits) in [
            (include_str!("../../../toml/wfs4.toml"), 12_000u32),
            (include_str!("../../../toml/wfs2.toml"), 12_000),
            (include_str!("../../../toml/wfs_extended.toml"), 16_000),
            (include_str!("../../../toml/infinity.toml"), 9_000),
            (include_str!("../../../toml/glitch_test_7.toml"), 50_000),
        ] {
            let c = Complex::with_val(bits, (Float::parse(field(text, "real")).unwrap(), Float::parse(field(text, "imag")).unwrap()));
            let cap: u32 = field(text, "iterations").parse().unwrap();
            let expected = plain(&c, cap, 25.0);
            assert_eq!(expected, cap, "centre du corpus à {bits} bits");
            let mut p = default_params_for_type(FractalType::Mandelbrot, 5, 5);
            crate::fractal::ViewHp::from_center_and_zoom(
                &field(text, "real"), &field(text, "imag"), &field(text, "zoom"), 5, 5, bits,
            ).unwrap().write_to_params(&mut p);
            p.iteration_max = cap;
            assert_eq!(crate::render::render_escape_time(&p).iterations[12], expected);
        }
    }
}
