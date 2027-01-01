//! Barnsley par SAUTS exacts (2026-12-27) : la correction longue des pixels que
//! le double-double refuse.
//!
//! La carte `z' = (z ∓ 1)·c` est AFFINE par morceaux. Les signes `s₀…s₍ₘ₋₁₎` de
//! `m` pas une fois connus,
//!
//! `z₍ₖ₊ₘ₎ = cᵐ·z₍ₖ₎ − Σ sⱼ·cᵐ⁻ʲ`
//!
//! une seule multiplication complexe longue et `m` additions remplacent `m`
//! multiplications. Les signes se lisent sur une orbite f64 repartie de la
//! valeur exacte à chaque saut, erreur bornée : un signe ou une évasion que le
//! f64 ne tranche pas arrête le saut là, et la valeur longue décide.
//!
//! Nombres : virgule fixe à `f` bits de fraction (entiers GMP), erreur `e` en
//! unités `2^−f`. Un compte `n` exige `n·log₂|c|` bits ; `f` diminue le long de
//! l'orbite à mesure que `e` grandit.
//!
//! Même sémantique de compte et même garantie que `bytecode::direct_fixed`.

use std::sync::atomic::{AtomicBool, Ordering};

use num_complex::Complex64;
use rayon::prelude::*;
use rug::integer::Order;
use rug::{Assign, Float, Integer};

use crate::fractal::bytecode::direct_dd::{DirectDdResult, E_MAX};
use crate::fractal::perturbation::{direct_point, perf_enabled, DcGmpContext};
use super::scalar_reliability::parse_at;
use crate::fractal::{work, FractalParams, FractalType, PlaneTransform};

/// `FRACTALL_BARNSLEY_JUMPS=0` : étages en virgule fixe, un produit par pas (A/B).
/// Lu une fois.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FRACTALL_BARNSLEY_JUMPS").map_or(true, |v| v != "0"))
}

/// Rayon d'évasion et |c| maximaux.
const MAX_ABS: f64 = 1000.0;
/// Bits par chiffre des tables : la somme de quatre chiffres signés tient dans
/// un `i32`, sans retenue.
const B: u32 = 29;
/// Pas au plus dans un saut.
const MAX_JUMP: usize = 64;
/// Erreur f64 au-delà de laquelle un saut s'arrête : un signe indécis coupe le
/// saut suivant une fois sur ~2¹² pas.
const SHADOW_MAX: f64 = 1.0 / 4096.0;
/// Bits en dessous desquels un passage préalable n'épargne rien.
const FIRST_BITS: u32 = 500;
/// Bits de garde sous l'erreur, à la descente comme au dernier passage.
const GUARD: f64 = 40.0;

type Pair = [Integer; 2];

/// Puissances `c¹…c^M` groupées par [`GROUP`] : toutes les sommes signées de
/// chaque groupe (au signe global près), en chiffres signés de 29 bits, poids
/// FORT en tête — tronquer, c'est lire moins loin. Et de quoi suivre l'orbite
/// f64.
struct Table {
    /// Chiffres d'une composante.
    len: usize,
    /// `[groupe][combinaison][re, im][chiffre]`.
    sums: Vec<i32>,
    /// Chaque puissance seule, même écriture.
    single: Vec<i32>,
    /// Erreur de chaque puissance, en unités `2^−f` (module).
    err: Vec<f64>,
    /// Somme des erreurs des j premières.
    err_sum: Vec<f64>,
    /// Majorant de `|c|ʲ`, j = 0…M.
    pow: Vec<f64>,
    /// Part de l'erreur f64 née APRÈS le départ du saut, j = 0…M.
    noise: Vec<f64>,
    c: Complex64,
}

/// Puissances par groupe, et sommes gardées : la première y est toujours `+`.
const GROUP: usize = 4;
const COMBOS: usize = 1 << (GROUP - 1);

/// Valeur f64 (arrondi ≤ 2⁻⁵² relatif) d'un entier à `f` bits de fraction.
fn real(v: &Integer, f: u32) -> f64 {
    let (m, x) = v.to_f64_exp();
    m * 2f64.powi((x as i64 - f as i64).clamp(-1070, 1000) as i32)
}

fn norm(z: &Pair, f: u32) -> f64 {
    real(&z[0], f).hypot(real(&z[1], f))
}

/// Tampons d'un fil.
#[derive(Default)]
struct Scratch {
    t: [Integer; 4],
    words: Vec<u64>,
    sum: [Vec<i64>; 2],
}

/// `z ← (z·p) >> f`, trois produits. Erreur ≤ 2 unités (deux planchers).
fn mul_shift(z: &mut Pair, p: &Pair, f: u32, t: &mut [Integer; 4]) {
    let [a, b, s, q] = t;
    a.assign(&z[0] * &p[0]);
    b.assign(&z[1] * &p[1]);
    s.assign(&z[0] + &z[1]);
    q.assign(&p[0] + &p[1]);
    *s *= &*q;
    *s -= &*a;
    *s -= &*b;
    *a -= &*b;
    z[0].assign(&*a >> f);
    z[1].assign(&*s >> f);
}

/// Chiffres signés de `v` (|v| < 2^(29·len − 1)), poids fort en tête.
fn to_digits(v: &Integer, out: &mut [i32], words: &mut Vec<u64>) {
    const MASK: u64 = (1 << B) - 1;
    words.clear();
    words.resize((out.len() * B as usize).div_ceil(64) + 1, 0);
    // (Mots de 64 bits : GMP les copie ; plus courts, il les refait bit à bit.)
    v.write_digits(words, Order::Lsf);
    let neg = v.is_negative();
    let mut carry = 0i64;
    for (k, o) in out.iter_mut().rev().enumerate() {
        let (at, shift) = (k * B as usize / 64, (k * B as usize % 64) as u32);
        let low = words[at] >> shift;
        let window = if shift > 64 - B { low | words[at + 1] << (64 - shift) } else { low };
        let t = (window & MASK) as i64 + carry;
        carry = (t >= 1 << (B - 1)) as i64;
        let d = t - (carry << B);
        *o = if neg { -d } else { d } as i32;
    }
}

/// Entier de chiffres sommés sans retenue, poids fort en tête.
fn from_sums(sums: &mut [i64], out: &mut Integer, words: &mut Vec<u64>) {
    const MASK: i64 = (1 << B) - 1;
    let mut carry = 0i64;
    for s in sums.iter_mut().rev() {
        let t = *s + carry;
        *s = t & MASK;
        carry = t >> B;
    }
    // Complément : négatif si la retenue sortante l'est.
    let neg = carry < 0;
    if neg {
        let mut one = 1;
        for s in sums.iter_mut().rev() {
            let t = MASK - *s + one;
            *s = t & MASK;
            one = t >> B;
        }
        carry = -carry - 1 + one;
    }
    words.clear();
    let (mut buffer, mut held) = (0u128, 0u32);
    for d in sums.iter().rev().copied().chain([carry]) {
        // (La dernière retenue tient dans 35 bits.)
        buffer |= (d as u128) << held;
        held += B;
        if held >= 64 {
            words.push(buffer as u64);
            buffer >>= 64;
            held -= 64;
        }
    }
    words.push(buffer as u64);
    words.push((buffer >> 64) as u64);
    out.assign_digits(words, Order::Lsf);
    if neg {
        *out *= -1;
    }
}

impl Table {
    /// `c` à `f` bits (tronqué : erreur ≤ 2 unités en module), `f` multiple de 32.
    fn new(c: &Pair, f: u32, jump: usize, bailout: f64, scratch: &mut Scratch) -> Self {
        let cf = Complex64::new(real(&c[0], f), real(&c[1], f));
        let abs = (cf.re.hypot(cf.im) + 2f64.powi(-(f.min(1000) as i32))) * (1.0 + 1e-14);
        // Bits de `|c|^M` devant la virgule, et un chiffre de signe.
        let grow = (jump as f64 * abs.log2()).max(0.0).max(abs.log2() + 1.0);
        let len = (f / B) as usize + (grow / B as f64) as usize + 2;
        let groups = jump / GROUP;
        let mut table = Table {
            len,
            sums: vec![0; 2 * len * COMBOS * groups],
            single: vec![0; 2 * len * jump],
            err: Vec::with_capacity(jump),
            err_sum: vec![0.0],
            pow: vec![1.0],
            noise: vec![0.0],
            c: cf,
        };
        let mut p = c.clone();
        let mut err = 2.0;
        for j in 0..jump {
            if j > 0 {
                mul_shift(&mut p, c, f, &mut scratch.t);
                err = (err * abs + 2.0 * table.pow[j] + 3.0) * (1.0 + 1e-14);
            }
            let (re, im) = table.single[2 * len * j..2 * len * (j + 1)].split_at_mut(len);
            to_digits(&p[0], re, &mut scratch.words);
            to_digits(&p[1], im, &mut scratch.words);
            table.err.push(err);
            table.err_sum.push(table.err_sum[j] + err);
            table.pow.push(table.pow[j] * abs * (1.0 + 1e-15));
            // Un pas f64 : `z − s`, le produit et l'arrondi de `c`, |z − s| ≤ R + 1.
            table.noise.push((table.noise[j] * abs + 1.4e-15 * (bailout + 1.0) * abs) * (1.0 + 1e-14));
        }
        for (g, sums) in table.sums.chunks_exact_mut(2 * len * COMBOS).enumerate() {
            let one = |k: usize| &table.single[2 * len * (GROUP * g + k)..2 * len * (GROUP * g + k + 1)];
            for (mask, out) in sums.chunks_exact_mut(2 * len).enumerate() {
                for (o, first) in out.chunks_exact_mut(len).zip([0, len]) {
                    let part: [&[i32]; GROUP] = std::array::from_fn(|k| &one(k)[first..first + len]);
                    let [a, b, c, d] = part;
                    let minus = |k: usize| -((mask >> k & 1) as i32);
                    let (p, q, r) = (minus(0), minus(1), minus(2));
                    // `(v ^ m) − m` : `±v`.
                    for ((((o, a), b), c), d) in o.iter_mut().zip(a).zip(b).zip(c).zip(d) {
                        *o = a + ((b ^ p) - p) + ((c ^ q) - q) + ((d ^ r) - r);
                    }
                }
            }
        }
        table
    }

    fn jump(&self) -> usize {
        self.err.len()
    }

    /// Chiffres de tête, `lo` abandonnés, de `c^(j+1)`.
    fn power(&self, j: usize, lo: usize) -> [&[i32]; 2] {
        let e = &self.single[2 * self.len * j..2 * self.len * (j + 1)];
        let (re, im) = e.split_at(self.len);
        [&re[..self.len - lo], &im[..self.len - lo]]
    }

    /// Groupe `g`, signes `mask` des trois dernières contre la première.
    fn group(&self, g: usize, mask: usize, lo: usize) -> [&[i32]; 2] {
        let at = 2 * self.len * (COMBOS * g + mask);
        let (re, im) = self.sums[at..at + 2 * self.len].split_at(self.len);
        [&re[..self.len - lo], &im[..self.len - lo]]
    }
}

/// `sum ← sum ± d`, chiffre à chiffre.
#[inline(always)]
fn accumulate(sum: &mut [i64], d: &[i32], minus: bool) {
    if minus {
        for (s, &d) in sum.iter_mut().zip(d) {
            *s -= d as i64;
        }
    } else {
        for (s, &d) in sum.iter_mut().zip(d) {
            *s += d as i64;
        }
    }
}

/// `|z| ≥ R` pour le vrai point, à `e` unités près ? `None` : indéterminé.
fn outside(z: &Pair, e: f64, f: u32, bailout: f64) -> Option<bool> {
    let n = norm(z, f);
    if (n - bailout).abs() > e * 2f64.powi(-(f.min(1000) as i32)) + 1e-12 * bailout {
        return Some(n > bailout);
    }
    // La norme f64 ne tranche pas (cercle d'évasion à travers la vue).
    let prec = 2 * f + 128;
    let square = Integer::from(z[0].square_ref()) + Integer::from(z[1].square_ref());
    let r2 = Float::with_val(prec, bailout).square() << (2 * f);
    let gap = Float::with_val(prec, square) - r2;
    let slack = Float::with_val(prec, (2.0 * bailout + 1.0) * (e + 1.0) * 2.0) << f;
    (Float::with_val(prec, gap.abs_ref()) > slack).then_some(gap > 0)
}

/// Une orbite de `z` (à `f` bits, erreur ≤ 2 unités), les puissances de `c` dans
/// `table`. `on_axis` : `Re z` exactement nul au départ.
fn orbit(
    mut z: Pair,
    mut f: u32,
    table: &Table,
    on_axis: bool,
    iteration_max: u32,
    bailout: f64,
    scratch: &mut Scratch,
) -> DirectDdResult {
    let mut e = 2.0f64;
    let mut it = 0u32;
    // Chiffres de poids faible abandonnés.
    let mut lo = 0usize;
    // `c^m` en entiers, pour la longueur de saut et la précision courantes.
    let mut power: Pair = Default::default();
    let mut loaded = (0usize, usize::MAX);
    let mut addend = Integer::new();
    loop {
        let done = |z: &Pair, ok: bool| DirectDdResult {
            iteration: it,
            z: Complex64::new(real(&z[0], f), real(&z[1], f)),
            reliable: ok,
        };
        if it >= iteration_max {
            return done(&z, true);
        }
        let unit = 2f64.powi(-(f.min(1000) as i32));
        let err0 = e * unit;
        match outside(&z, e, f, bailout) {
            Some(true) => return done(&z, err0 < E_MAX.max(0.01 * norm(&z, f))),
            Some(false) if err0 < E_MAX => {}
            _ => return done(&z, false),
        }
        // Signes des pas à venir, sur l'orbite f64.
        let (mut x, mut y) = (real(&z[0], f), real(&z[1], f));
        let start = (err0 + 4.5e-16 * (x.abs() + y.abs())) * (1.0 + 1e-12);
        let most = table.jump().min((iteration_max - it) as usize);
        let mut m = 0;
        // Bit j : `s = +1` au pas j.
        let mut signs = 0u64;
        while m < most {
            let err = start * table.pow[m] + table.noise[m];
            if m > 0 {
                let room = bailout - err;
                if err > SHADOW_MAX || room <= 0.0 || (x * x + y * y) * (1.0 + 1e-15) >= room * room {
                    break;
                }
            }
            if x.abs() <= err {
                if m > 0 {
                    break;
                }
                // Au départ du saut la valeur longue tranche.
                let known = e < 1e300 && Integer::from(z[0].abs_ref()) > Float::with_val(64, e);
                if !known && !(it == 0 && on_axis) {
                    return done(&z, false);
                }
                signs = !z[0].is_negative() as u64;
            } else {
                signs |= ((x >= 0.0) as u64) << m;
            }
            let u = if signs >> m & 1 == 1 { x - 1.0 } else { x + 1.0 };
            (x, y) = (u * table.c.re - y * table.c.im, u * table.c.im + y * table.c.re);
            m += 1;
        }
        // Le saut, par groupes entiers dès qu'il le peut — sauf vers une évasion.
        if m > GROUP && m < most && x.abs() <= bailout && y.abs() <= bailout {
            let cut = m - m % GROUP;
            if (x * x + y * y).sqrt() * (1.0 + 1e-15) < bailout - (start * table.pow[m] + table.noise[m]) {
                m = cut;
            }
        }
        if loaded != (m, lo) {
            let [re, im] = table.power(m - 1, lo);
            for (p, d) in power.iter_mut().zip([re, im]) {
                let sum = &mut scratch.sum[0];
                sum.clear();
                sum.extend(d.iter().map(|&d| d as i64));
                from_sums(sum, p, &mut scratch.words);
            }
            loaded = (m, lo);
        }
        let moved = norm(&z, f);
        mul_shift(&mut z, &power, f, &mut scratch.t);
        for sum in scratch.sum.iter_mut() {
            sum.clear();
            sum.resize(table.len - lo, 0);
        }
        // Exposant k (de 1 à m) : signe du pas m − k.
        let plus = |k: usize| signs >> (m - k) & 1 == 1;
        let groups = m / GROUP;
        for g in 0..groups {
            let first = plus(GROUP * g + 1);
            let mask = (1..GROUP).fold(0, |s, k| s | ((plus(GROUP * g + 1 + k) != first) as usize) << (k - 1));
            for (sum, d) in scratch.sum.iter_mut().zip(table.group(g, mask, lo)) {
                accumulate(sum, d, first);
            }
        }
        for k in GROUP * groups + 1..=m {
            for (sum, d) in scratch.sum.iter_mut().zip(table.power(k - 1, lo)) {
                accumulate(sum, d, plus(k));
            }
        }
        let lost = table.err_sum[m];
        for (v, sum) in z.iter_mut().zip(scratch.sum.iter_mut()) {
            from_sums(sum, &mut addend, &mut scratch.words);
            *v += &addend;
        }
        // Erreurs de table : à la pleine précision ; tronquées, une unité par
        // composante en plus.
        let shrink = 2f64.powi(-((lo as i32 * B as i32).min(1000)));
        let cut = if lo > 0 { 1.5 } else { 0.0 };
        let power_err = table.err[m - 1] * shrink + cut;
        e = (e * (table.pow[m] + power_err * unit) + moved * power_err + lost * shrink + cut * (groups + m % GROUP) as f64 + 2.0)
            * (1.0 + 1e-12);
        it += m as u32;
        // Descente : les bits sous l'erreur ne portent plus rien.
        let spare = ((e.log2() - GUARD) / B as f64).floor().max(0.0) as usize;
        // (Avant que `e` ne déborde en f64 : au plus 2^(24·29).)
        if spare >= ((f / B) as usize / 16).clamp(1, 24) && f > B * (spare as u32 + 3) {
            for v in z.iter_mut() {
                *v >>= spare as u32 * B;
            }
            lo += spare;
            f -= spare as u32 * B;
            e = e * 2f64.powi(-(spare as i32 * B as i32)) + 1.5;
        }
    }
}

/// Modèle (ns·fil, tous les fils pris) d'un pas d'une orbite commencée à `f`
/// bits, table et descente comprises. Mesuré de 600 à 48 000 bits.
fn step_ns(f: f64) -> f64 {
    let w = f / 64.0;
    140.0 + 0.4 * w + 9e-4 * w * w
}

/// Corrige `flagged` ; rend les pixels garantis et ceux que le budget laisse.
///
/// Un pas coûte presque autant à 500 bits qu'à 1 500 : chaque pixel est mené
/// d'emblée aux bits d'une orbite entière, ou d'abord au tiers, au neuvième…
/// quand ceux-ci dépassent [`FIRST_BITS`]. `tried` : bits que ces pixels ont
/// déjà épuisés ailleurs.
pub(crate) fn correct(
    params: &FractalParams,
    mut flagged: Vec<usize>,
    tried: u32,
    cancel: &AtomicBool,
) -> (Vec<(usize, u32, Complex64)>, Vec<usize>) {
    flagged.sort_unstable();
    let mut left = work::frame_budget();
    let mut fixed = Vec::with_capacity(flagged.len());
    let widest = widest_bits(params);
    let mut split = 0u32;
    while widest / 3f64.powi(split as i32 + 1) > FIRST_BITS.max(tried) as f64 {
        split += 1;
    }
    loop {
        let t = std::time::Instant::now();
        let bits = widest / 3f64.powi(split as i32);
        // Au plus : toutes les orbites jusqu'au plafond.
        let most = flagged.len() as f64 * params.iteration_max as f64 * step_ns(bits);
        if flagged.is_empty() || cancel.load(Ordering::Relaxed) || 0.3 * most > left {
            break;
        }
        let round = Round::new(params, bits, 1.0 / 3f64.powi(split as i32));
        let tried: Vec<DirectDdResult> = flagged
            .par_iter()
            .with_max_len(4)
            .map_init(Scratch::default, |scratch, &idx| {
                if cancel.load(Ordering::Relaxed) {
                    return REFUSED;
                }
                round.pixel(idx, scratch)
            })
            .collect();
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let its: u64 = tried.iter().map(|r| r.iteration as u64).sum();
        let cost = its as f64 * step_ns(bits);
        left -= cost;
        let before = flagged.len();
        let mut next = Vec::new();
        for (idx, r) in flagged.into_iter().zip(tried) {
            if r.reliable {
                fixed.push((idx, r.iteration, r.z));
            } else {
                next.push(idx);
            }
        }
        flagged = next;
        if perf_enabled() {
            eprintln!(
                "[BARNSLEY-JUMPS] bits<={bits:.0} px={before} kept={} iters={its} model={:.3}s time={:.3}s",
                before - flagged.len(),
                cost * 1e-9 / rayon::current_num_threads() as f64,
                t.elapsed().as_secs_f64()
            );
        }
        if split == 0 {
            break;
        }
        split -= 1;
    }
    (fixed, flagged)
}

/// Travail probable de [`correct`], avant tout calcul : des orbites arrêtées aux
/// six dixièmes du plafond.
pub(crate) fn likely_work(params: &FractalParams, pixels: usize) -> f64 {
    let most = params.iteration_max as f64;
    pixels as f64 * 0.6 * most * step_ns(widest_bits(params))
}

/// Coût modèle (ns) d'une orbite menée au plafond, passages refusés compris.
pub(crate) fn capped_ns(params: &FractalParams) -> f64 {
    1.3 * params.iteration_max as f64 * step_ns(widest_bits(params))
}

/// Bits qu'exige une orbite menée au plafond.
pub(crate) fn widest_bits(params: &FractalParams) -> f64 {
    rate_bound(params) * params.iteration_max as f64 + 3.0 * GUARD
}

/// Travail qu'exigent `flagged`, tiré des comptes CORRIGÉS : le même que la carte
/// graphique ait servi ou non, donc le même choix automatique d'itérations.
pub(super) fn work_of(params: &FractalParams, flagged: &[usize], iterations: &[u32]) -> f64 {
    let bits = widest_bits(params);
    flagged.iter().map(|&i| iterations[i] as f64).sum::<f64>() * step_ns(bits)
}

const REFUSED: DirectDdResult = DirectDdResult { iteration: 0, z: Complex64::new(0.0, 0.0), reliable: false };

/// Majorant de `log₂|c|` sur la vue (0 si |c| ≤ 1).
pub(crate) fn rate_bound(p: &FractalParams) -> f64 {
    let abs = if p.fractal_type == FractalType::BarnsleyJulia {
        p.seed.re.hypot(p.seed.im)
    } else {
        // Un paramètre hors du cercle d'évasion ne garde pas son orbite ; les
        // vues hors de Mu ont leurs points n'importe où dedans.
        let far = p.center_x.hypot(p.center_y) + p.span_x.abs().hypot(p.span_y.abs());
        if p.plane_transform == PlaneTransform::Mu && p.transform_matrix().is_none() { far.min(p.bailout) } else { p.bailout }
    };
    (abs * (1.0 + 1e-9)).log2().max(0.0)
}

/// Un passage : chaque pixel à `part` des bits de son orbite entière.
struct Round<'a> {
    params: &'a FractalParams,
    part: f64,
    /// Précision du point : au-dessus de celle de tout pixel.
    prec: u32,
    center: (Float, Float),
    dc: DcGmpContext,
    /// Julia : la constante, et ses puissances, sont communes à l'image.
    shared: Option<(u32, Table)>,
}

impl<'a> Round<'a> {
    fn new(params: &'a FractalParams, bits: f64, part: f64) -> Self {
        let prec = bits as u32 + 128;
        let mut round = Round { params, part, prec, center: center(params, prec), dc: DcGmpContext::new(params, prec), shared: None };
        if params.fractal_type == FractalType::BarnsleyJulia {
            let f = round.bits(params.seed.re.hypot(params.seed.im));
            let c = [params.seed.re, params.seed.im].map(|v| fixed(&Float::with_val(64, v), f));
            if let [Some(re), Some(im)] = c {
                round.shared = Some((f, Table::new(&[re, im], f, MAX_JUMP, params.bailout, &mut Scratch::default())));
            }
        }
        round
    }

    /// Bits de fraction pour `|c| = abs`, multiple de 32.
    fn bits(&self, abs: f64) -> u32 {
        let whole = self.params.iteration_max as f64 * (abs * (1.0 + 1e-9)).log2().max(0.0) + 3.0 * GUARD;
        ((whole * self.part).max(FIRST_BITS as f64 / 2.0) as u32).next_multiple_of(B)
    }

    fn pixel(&self, idx: usize, scratch: &mut Scratch) -> DirectDdResult {
        let p = self.params;
        let width = p.width.max(1) as usize;
        let (px, py) = direct_point(p, &self.center.0, &self.center.1, &self.dc, idx, width);
        let at = Complex64::new(px.to_f64(), py.to_f64());
        let julia = p.fractal_type == FractalType::BarnsleyJulia;
        if !julia && at.norm() >= 2.0 * p.bailout.max(1.0) {
            return DirectDdResult { iteration: 0, z: at, reliable: true };
        }
        let f = self.shared.as_ref().map_or_else(|| self.bits(at.norm()), |s| s.0);
        let (Some(x), Some(y)) = (fixed(&px, f), fixed(&py, f)) else { return REFUSED };
        // Une abscisse nulle doit l'être vraiment : jugée à précision double.
        let on_axis = x == 0 && {
            let prec = 2 * self.prec;
            let (cx, cy) = center(p, prec);
            direct_point(p, &cx, &cy, &DcGmpContext::new(p, prec), idx, width).0.is_zero()
        };
        let z = [x, y];
        let own;
        let table = match &self.shared {
            Some((_, table)) => table,
            None if julia => return REFUSED,
            None => {
                if z[1] == 0 && on_axis && py.is_zero() {
                    // `c = z₀ = 0` : point fixe.
                    return DirectDdResult { iteration: p.iteration_max, reliable: true, ..REFUSED };
                }
                own = Table::new(&z, f, jump_length(at.norm(), f, p.iteration_max), p.bailout, scratch);
                &own
            }
        };
        orbit(z, f, table, on_axis, p.iteration_max, p.bailout, scratch)
    }
}

fn center(p: &FractalParams, prec: u32) -> (Float, Float) {
    (parse_at(prec, &p.center_x_hp, p.center_x), parse_at(prec, &p.center_y_hp, p.center_y))
}

/// `v` tronqué à `f` bits de fraction ; `None` hors du domaine.
fn fixed(v: &Float, f: u32) -> Option<Integer> {
    if !v.is_finite() || !(v.to_f64().abs() < MAX_ABS) {
        return None;
    }
    Float::with_val(v.prec().max(64), v << f).to_integer_round(rug::float::Round::Zero).map(|r| r.0)
}

/// Longueur des sauts, multiple de [`GROUP`] : la table coûte un produit et
/// demi par puissance, l'orbite un produit par saut.
fn jump_length(abs: f64, f: u32, iteration_max: u32) -> usize {
    let rate = abs.log2().max(1e-3);
    let steps = (f as f64 / rate).min(iteration_max as f64);
    // Au-delà l'orbite f64 ne porte plus les signes.
    let window = 32.0 / rate;
    let m = (0.8 * steps.sqrt()).min(window).clamp(GROUP as f64, MAX_JUMP as f64) as usize;
    m - m % GROUP
}

#[cfg(test)]
#[path = "barnsley_jumps_tests.rs"]
mod tests;
