//! Boucle de l'orbite de référence sur le moteur en virgule fixe (`orbit_pipe`) :
//! choix de la précision de chaque tronçon, rangement des points.
//!
//! La règle de précision est celle d'`orbit_descent` : un pas qui demande plus de
//! bits que le tronçon n'en porte l'arrête, et le suivant repart plus large.

use num_complex::Complex64;
use rug::{Complex, Float};

use super::orbit_descent::{AtomPeriod, Growth};
use super::orbit_fixed::{bits_of, digits, room, Part, Point, MAX_DIGITS, MAX_GUARD, MAX_STAGES};
use super::orbit_pipe::{enabled, Next, Pipe};
use super::orbit_qd::QdOrbit;
use super::types::{ComplexExp, FloatExp};

/// Un tronçon plus court n'a pas payé son départ.
const SHORT: u32 = 24;
/// Pas visés entre deux départs : assez de chiffres de garde pour y arriver.
const LONG: usize = 300;
/// Pas MPFR après quatre tronçons courts de suite (orbite collée à un axe,
/// chaos rapide).
const REST: u32 = 512;
/// Chiffres (30 000 bits) au-delà desquels les produits rapides de GMP gagnent.
const WIDEST: usize = 600;
const _: () = assert!(WIDEST <= MAX_DIGITS);

/// État du choix, porté par `OrbitTail` : l'orbite prolongée est l'orbite fraîche.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Steps {
    /// Bits demandés au plus pendant le dernier tronçon.
    recent: i64,
    short: u8,
    /// Chiffres de garde des blocs, moins un.
    guard: u8,
    rest_until: u32,
}

pub(super) struct Engine {
    pipe: Pipe,
    prec: u32,
    /// Chiffres au-delà desquels les pas MPFR sont plus rapides.
    widest: usize,
    small: i64,
    /// Tronçons, pas, chiffres·pas, temps : ligne de diagnostic.
    stats: [u64; 4],
}

impl Drop for Engine {
    fn drop(&mut self) {
        let [runs, steps, digits, ns] = self.stats;
        if runs > 0 && super::perf_enabled() {
            eprintln!("[ORBIT FIXED] runs={runs} steps={steps} digits={} time={:.3}s", digits / steps.max(1), ns as f64 * 1e-9);
        }
    }
}

/// Où vont les points.
pub(super) struct Out<'a> {
    pub z_ref: &'a mut Vec<ComplexExp>,
    pub z_ref_f64: &'a mut Vec<Complex64>,
    pub z_ref_lo: Option<&'a mut Vec<Complex64>>,
    pub z_ref_qd: Option<&'a mut QdOrbit>,
    pub growth: &'a mut Growth,
    pub atom: Option<&'a mut AtomPeriod>,
    pub atom_hit: bool,
}

fn to_f64(p: Part) -> f64 {
    let power = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
    match p.e {
        -1021..=1023 => p.m * power(p.e),
        // Sous-normal : un seul arrondi.
        -1200..-1021 => p.m * power(p.e + 400) * power(-400),
        ..-1200 => 0.0 * p.m,
        _ => f64::INFINITY.copysign(p.m),
    }
}

impl Engine {
    /// `None` : moteur coupé, ou `c` si petit que l'erreur absolue de la virgule
    /// fixe dépasserait celle d'un pas MPFR.
    pub(super) fn new(c: &Complex, prec: u32, real_start: bool) -> Option<Self> {
        let size = |v: &Float| v.get_exp().map_or(i64::MIN, |e| e as i64);
        let small = 1i64.saturating_sub(size(c.real()).max(size(c.imag())));
        if !enabled() || small > 64 || small < -2 {
            return None;
        }
        let real = real_start && c.imag().is_zero();
        let cores = Pipe::cores();
        // Un étage par cœur ; à un ou deux cœurs la chaîne ne paie pas.
        let most = if cores < 3 { 1 } else { cores.min(MAX_STAGES) };
        let widest = if most == 1 { 400 } else { WIDEST };
        Some(Self { pipe: Pipe::new(c, real, cores, most), widest, prec, small: small.max(0), stats: [0; 4] })
    }

    /// Le pas qui quitte `z` (point `i`) se fait-il en virgule fixe ?
    pub(super) fn ready(&self, steps: &Steps, i: u32, growth: &Growth, z: ComplexExp) -> bool {
        i >= steps.rest_until && self.width(steps, growth.after(z, self.prec).1) <= self.widest
    }

    fn width(&self, steps: &Steps, need: i64) -> usize {
        digits(need.max(steps.recent), self.small)
    }

    /// Avance de `limit` pas au plus depuis le point `i`. Rend (pas faits, dernier
    /// point déjà rangé).
    pub(super) fn run(&mut self, steps: &mut Steps, z: &mut Complex, i: u32, limit: u32, out: &mut Out) -> (u32, bool) {
        let (after, need) = out.growth.after(*out.z_ref.last().unwrap(), self.prec);
        *out.growth = after;
        let start = std::time::Instant::now();
        let n = self.width(steps, need);
        let held = bits_of(n, self.small);
        let mut most = need;
        let prec = self.prec.min(49 * n as u32);
        let guard = steps.guard as usize + 1;
        let mut wider = false;
        let wanted = out.z_ref_qd.is_some();
        let (done, stored) = self.pipe.run(z, n, guard, prec, limit as usize, wanted, |p: &Point, last| {
            let exp = |p: Part| FloatExp { mantissa: p.m, exponent: p.e };
            let at = ComplexExp { re: exp(p.re), im: exp(p.im) };
            let f = Complex64::new(to_f64(p.re), to_f64(p.im));
            let from = *out.z_ref.last().unwrap();
            out.z_ref.push(at);
            out.z_ref_f64.push(f);
            if let Some(lo) = out.z_ref_lo.as_mut() {
                lo.push(Complex64::new(p.re.lo, p.im.lo));
            }
            if let Some(qd) = out.z_ref_qd.as_mut() {
                qd.push(&Complex::with_val(343, (p.digits[0].to_float(), p.digits[1].to_float())));
            }
            if let Some(atom) = out.atom.as_mut() {
                let first = out.z_ref.len() == 2;
                if atom.step(from, at) && !first {
                    out.atom_hit = true;
                    return Next::Stop;
                }
            }
            if last || !(f.re * f.re + f.im * f.im < super::orbit::REFERENCE_BAILOUT_SQR * 0.99) {
                return Next::Stop;
            }
            let (after, need) = out.growth.after(at, self.prec);
            if need > held {
                wider = true;
                return Next::Stop;
            }
            most = most.max(need);
            *out.growth = after;
            Next::Go
        });
        let done = done as u32;
        for (sum, v) in self.stats.iter_mut().zip([1, done as u64, (n * done as usize) as u64, start.elapsed().as_nanos() as u64]) {
            *sum += v;
        }
        steps.recent = most;
        if done == limit {
            steps.guard -= (done as usize > LONG && steps.guard > 0) as u8;
        } else if stored && !wider && !out.atom_hit && done > 0 {
            // Gardes pleines : l'amplification par pas est connue.
            let want = |g: &usize| room(*g) * done as usize >= LONG * room(guard);
            steps.guard = (1..MAX_GUARD).find(want).unwrap_or(MAX_GUARD) as u8 - 1;
        }
        if done < limit {
            steps.short = if done < SHORT { steps.short + 1 } else { 0 };
            if steps.short == 4 {
                (steps.short, steps.rest_until) = (0, i + done + REST);
            }
        }
        (done, stored)
    }
}
