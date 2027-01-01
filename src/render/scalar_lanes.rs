//! Étages double-double et quad-double des types **Sin** (Mandelbrot Sin,
//! Julia Sin) et **Magnet** (Mandelbrot, Julia) en **voies vectorielles** —
//! 2026-11-20. Un pas par type ([`sin_step`], [`magnet_step`]) sur un
//! pilote commun ([`drive`]).
//!
//! Magnet : même schéma, la division `n/q` devient UNE réciproque `1/|q|²`
//! en voies ([`div`]) ; qd scalaire ~600 ns/itération.
//!
//! Le pas Sin (`z' = k·sin z`) coûte un `sin_cos` et un `sinh_cosh` : en dd
//! scalaire ~190 ns/itération, en qd scalaire ~2 µs — une longue suite
//! d'opérations dd/qd, bornée par le DÉBIT d'un seul pixel à la fois
//! (bord Mandelbrot Sin 256×160 : 3,4 s de dd et 2,3 s de qd sur 7 s).
//! Ici `L` pixels avancent de front, chaque composante étant un vecteur
//! [`V<L>`] (arithmétique sans branchement de `bytecode::direct_simd` :
//! [`DdV`], [`QdV`]) ; les fonctions transcendantes sont écrites pour des
//! voies (réduction d'argument par voie, tables lues voie par voie).
//!
//! Mêmes réductions que `dd_trig` / `scalar_qd::QdTrig` (tables GMP,
//! `ln 2` de Cody-Waite, `e^±a` d'un seul polynôme en parties paire et
//! impaire, Estrin), mêmes bornes que `sin_dd_step` / `sin_qd_step` — les
//! constantes d'erreur sont vérifiées pour CETTE arithmétique contre MPFR
//! 512 b (`sin_lanes_trig_matches_mpfr_within_bounds`) : les bits diffèrent
//! des versions scalaires (renormalisation qd sans branchement, ordre des
//! produits), pas le modèle d'erreur.
//!
//! Pas algébriques (Magnet, Alpha Mandelbrot, Mandelbulb, Barnsley,
//! Multibrot 2,5) : `scalar_lanes_steps`.
//!
//! Trois étages : dd, **td** ([`td_stage`], 2026-12-24 : ~98 % des
//! pixels Sin que le dd refuse, au tiers du prix du qd), qd. Les fils tirent
//! leurs points d'une file commune ([`lanes_par`]).
//!
//! Un pixel déclaré fiable a un compte EXACT (borne rigoureuse), donc le
//! compte du GMP pur ; son z final n'est garanti qu'à la borne près.

use std::sync::atomic::{AtomicUsize, Ordering};

use num_complex::Complex64;
use rayon::prelude::*;
use rug::float::Constant;
use rug::Float;

use crate::fractal::bytecode::direct_dd::{dd_from_gmp, qd_from_gmp, td_from_gmp, DD_UNIT};
use crate::fractal::bytecode::direct_simd::{DdV, LaneNum, QdV, Td, TdV, TP_FMA, U_TD, V};
use crate::fractal::cycle::CycleCut;
use crate::fractal::perturbation::dd::DoubleDouble as Dd;
use crate::fractal::perturbation::qd::Qd;
use crate::fractal::{FractalParams, FractalType};
use crate::render::scalar_qd::{step_ok, Cqd, UQ};
use crate::render::scalar_reliability::{tracked_any_power, tracked_half_power};

#[path = "scalar_lanes_num.rs"]
mod num;
pub(crate) use num::{div, SinNum};
#[path = "scalar_lanes_settle.rs"]
mod settle;
pub(crate) use settle::lanes_settled;
use settle::{td_enabled, Driven, Mid, Orbits, CALM, CALM_GROWTH};
#[path = "scalar_lanes_steps.rs"]
mod steps;
use steps::{alpha_step, any_power_step, barnsley_step, newton_step, magnet_step, mandelbulb_step, multibrot_step};

const SIN_MAX_ARG: f64 = 1e9;
const HYP_MAX_ARG: f64 = 700.0;
const SIN_FLOOR: f64 = 1e-60;
/// Coefficients au plus (qd : 13).
const MAX_COEF: usize = 13;

/// Tables d'un type de nombre (construites une fois en GMP 512 b).
pub(crate) struct SinTables<S> {
    pi64: S,
    sin_tab: Vec<S>,
    cos_tab: Vec<S>,
    /// `(−1)ⁱ/(2i+1)!`, `(−1)ⁱ/(2i)!`.
    sin_coef: Vec<S>,
    cos_coef: Vec<S>,
    ln2_hi: f64,
    ln2_lo: S,
    /// Niveaux de réduction de l'exponentielle : `(échelle 2^k, J, exp(j/2^k)
    /// indexé j + J)`.
    exp_levels: Vec<(f64, i32, Vec<S>)>,
    /// `1/(2i)!`, `1/(2i+1)!`.
    exp_even: Vec<S>,
    exp_odd: Vec<S>,
}

fn build_tables<S>(conv: impl Fn(&Float) -> S, sin_terms: usize, level_bits: &[u32], exp_terms: usize) -> SinTables<S> {
    const P: u32 = 512;
    let pi = Float::with_val(P, Constant::Pi);
    let pi64 = Float::with_val(P, &pi / 64u32);
    let inv = |n: u32, neg: bool| -> S {
        let f = Float::with_val(P, rug::Integer::from(rug::Integer::factorial(n)));
        let mut v = Float::with_val(P, 1u32) / f;
        if neg {
            v = -v;
        }
        conv(&v)
    };
    let ln2 = Float::with_val(P, Constant::Log2);
    let ln2_hi = Float::with_val(40, &ln2).to_f64();
    let mut exp_levels = Vec::new();
    let mut prev = 0.0f64;
    for &b in level_bits {
        let scale = 2f64.powi(b as i32);
        // |s| ≤ ln2/2 au premier niveau, ≤ 1/(2·échelle précédente) ensuite.
        let jmax = if prev == 0.0 { (scale * 0.3466).ceil() } else { scale / (2.0 * prev) } as i32 + 1;
        let tab = (-jmax..=jmax)
            .map(|j| conv(&Float::with_val(P, Float::with_val(P, j) / scale).exp()))
            .collect();
        exp_levels.push((scale, jmax, tab));
        prev = scale;
    }
    SinTables {
        pi64: conv(&pi64),
        sin_tab: (0..128u32).map(|k| conv(&Float::with_val(P, &pi64 * k).sin())).collect(),
        cos_tab: (0..128u32).map(|k| conv(&Float::with_val(P, &pi64 * k).cos())).collect(),
        sin_coef: (0..sin_terms).map(|i| inv(2 * i as u32 + 1, i % 2 == 1)).collect(),
        cos_coef: (0..sin_terms).map(|i| inv(2 * i as u32, i % 2 == 1)).collect(),
        ln2_hi,
        ln2_lo: conv(&Float::with_val(P, &ln2 - ln2_hi)),
        exp_levels,
        exp_even: (0..exp_terms / 2).map(|i| inv(2 * i as u32, false)).collect(),
        exp_odd: (0..exp_terms / 2).map(|i| inv(2 * i as u32 + 1, false)).collect(),
    }
}


#[inline(always)]
fn vselect<const L: usize>(m: &[bool; L], a: V<L>, b: V<L>) -> V<L> {
    V(std::array::from_fn(|l| if m[l] { a.0[l] } else { b.0[l] }))
}

#[inline(always)]
fn vmap<const L: usize>(v: V<L>, f: impl Fn(f64) -> f64) -> V<L> {
    let mut r = [0.0; L];
    for l in 0..L {
        r[l] = f(v.0[l]);
    }
    V(r)
}

/// Coefficients pleins, les termes d'indice ≥ `full` (Horner f64) ajoutés au
/// dernier.
#[inline(always)]
fn load_coef<N: SinNum<L>, const L: usize>(c: &[N::Scalar], full: usize, uh: V<L>) -> [N; MAX_COEF]
where
    N::Scalar: Send + Sync + 'static,
{
    let mut t: [N; MAX_COEF] = [N::splat(c[0]); MAX_COEF];
    for i in 1..full {
        t[i] = N::splat(c[i]);
    }
    let mut tail = V::splat(0.0);
    for i in (full..c.len()).rev() {
        tail = (tail + N::splat(c[i]).hi()) * uh;
    }
    t[full - 1] = t[full - 1].add(N::from_hi(tail));
    t
}

/// `(Σ aᵢ·uⁱ, Σ bᵢ·uⁱ)` à la Estrin, puissances de `u` partagées. Les termes
/// d'indice ≥ `full` sont sommés en f64 (Horner) puis ajoutés au dernier
/// coefficient plein : leur erreur est ~2⁻⁵² fois leur valeur, sous l'unité
/// `N::U` par le choix de `full` (`sin_lanes_trig_matches_mpfr_within_bounds`).
#[inline(always)]
fn series_pair<N: SinNum<L>, const L: usize>(a: &[N::Scalar], b: &[N::Scalar], full: usize, u: N) -> (N, N)
where
    N::Scalar: Send + Sync + 'static,
{
    let uh = u.hi();
    let (mut a, mut b) = (load_coef::<N, L>(a, full, uh), load_coef::<N, L>(b, full, uh));
    let mut n = full;
    let mut p = u;
    while n > 1 {
        let half = n / 2;
        for i in 0..half {
            a[i] = a[2 * i].add_fast(a[2 * i + 1].mul(p));
            b[i] = b[2 * i].add_fast(b[2 * i + 1].mul(p));
        }
        if n % 2 == 1 {
            a[half] = a[n - 1];
            b[half] = b[n - 1];
            n = half + 1;
        } else {
            n = half;
        }
        if n > 1 {
            p = p.sqr();
        }
    }
    (a[0], b[0])
}

/// `2^m` par voie, `m` entier, `|m| ≤ 1010` (HYP_MAX_ARG) : l'exposant est
/// écrit directement (`powi` était un appel de bibliothèque par voie).
#[inline(always)]
fn exp2i<const L: usize>(m: V<L>) -> V<L> {
    // m + 1,5·2⁵² : les bits de poids faible portent m en complément à deux.
    vmap(m, |m| f64::from_bits((m + 6_755_399_441_055_744.0).to_bits().wrapping_add(1023) << 52))
}

/// Table lue voie par voie.
#[inline(always)]
fn gather<N: LaneNum<L>, const L: usize>(tab: &[N::Scalar], idx: [usize; L]) -> N {
    let mut r = N::splat(tab[idx[0]]);
    for l in 1..L {
        r.set_lane(l, tab[idx[l]]);
    }
    r
}

/// `(sin x, cos x)` par voie ; voies hors domaine (`|x| ≥ 1e9`) : `ok = false`.
#[inline(always)]
pub(crate) fn sin_cos<N: SinNum<L>, const L: usize>(x: N) -> (N, N, [bool; L])
where
    N::Scalar: Send + Sync + 'static,
{
    let t = N::tables();
    let xh = x.hi();
    let mut ok = [true; L];
    let mut k = [0.0; L];
    let mut j = [0usize; L];
    for l in 0..L {
        ok[l] = xh.0[l].abs() < SIN_MAX_ARG;
        k[l] = if ok[l] { (xh.0[l] * (64.0 / std::f64::consts::PI)).round_ties_even() } else { 0.0 };
        j[l] = (k[l] as i64 & 127) as usize;
    }
    let tt = x.sub_fast(N::splat(t.pi64).mul(N::from_hi(V(k))));
    let u = tt.sqr();
    let (s, c) = series_pair::<N, L>(&t.sin_coef, &t.cos_coef, N::SIN_FULL, u);
    let s = s.mul(tt);
    let sj: N = gather(&t.sin_tab, j);
    let cj: N = gather(&t.cos_tab, j);
    (sj.mul(c).add_fast(cj.mul(s)), cj.mul(c).sub_fast(sj.mul(s)), ok)
}

/// `(exp a, exp −a)` par voie, `|a| < 700`.
#[inline(always)]
pub(crate) fn exp_pm<N: SinNum<L>, const L: usize>(a: N) -> (N, N)
where
    N::Scalar: Send + Sync + 'static,
{
    let t = N::tables();
    let m = vmap(a.hi(), |h| (h * std::f64::consts::LOG2_E).round_ties_even());
    let mut s = a
        .sub_fast(N::from_hi(vmap(m, |m| m * t.ln2_hi)))
        .sub_fast(N::splat(t.ln2_lo).mul(N::from_hi(m)));
    let mut pos: Option<(N, N)> = None;
    for (scale, jmax, tab) in &t.exp_levels {
        let jf = vmap(s.hi(), |h| (h * scale).round_ties_even().clamp(-(*jmax as f64), *jmax as f64));
        s = s.sub_fast(N::from_hi(vmap(jf, |j| j / scale)));
        let mut ip = [0usize; L];
        let mut im = [0usize; L];
        for l in 0..L {
            ip[l] = (jmax + jf.0[l] as i32) as usize;
            im[l] = (jmax - jf.0[l] as i32) as usize;
        }
        let (tp, tm): (N, N) = (gather(tab, ip), gather(tab, im));
        pos = Some(match pos {
            None => (tp, tm),
            Some((p, q)) => (p.mul(tp), q.mul(tm)),
        });
    }
    let (tp, tm) = pos.expect("au moins un niveau");
    let r2 = s.sqr();
    let (ev, od) = series_pair::<N, L>(&t.exp_even, &t.exp_odd, N::EXP_FULL, r2);
    let od = od.mul(s);
    (ev.add_fast(od).mul(tp).scale(exp2i(m)), ev.sub_fast(od).mul(tm).scale(exp2i(-m)))
}

/// `(sinh y, cosh y)` par voie ; voies hors domaine (`|y| ≥ 700`) : `ok = false`.
#[inline(always)]
pub(crate) fn sinh_cosh<N: SinNum<L>, const L: usize>(y: N) -> (N, N, [bool; L])
where
    N::Scalar: Send + Sync + 'static,
{
    let yh = y.hi();
    let mut a = y.abs();
    let mut ok = [true; L];
    let mut sign = [1.0; L];
    let ah = a.hi();
    for l in 0..L {
        ok[l] = ah.0[l] < HYP_MAX_ARG;
        if !ok[l] {
            a.set_lane(l, N::scalar_zero());
        }
        if yh.0[l] < 0.0 {
            sign[l] = -1.0;
        }
    }
    let (e, ie) = exp_pm::<N, L>(a);
    let half = V::splat(0.5);
    let sh = e.sub_fast(ie).scale(half * V(sign));
    let ch = e.add_fast(ie).scale(half);
    (sh, ch, ok)
}

/// Pas Sin vectoriel `z' = k·sin z` (cf. `sin_dd_step` / `sin_qd_step`) :
/// met à jour `(x, y)` et la borne `e`, renvoie `|z'|` par voie (NaN hors
/// domaine des fonctions).
#[inline(always)]
fn sin_step<N: SinNum<L>, const L: usize>(
    x: &mut N,
    y: &mut N,
    kx: &N,
    ky: &N,
    e: &mut [f64; L],
    e_k: &[f64; L],
) -> [f64; L]
where
    N::Scalar: Send + Sync + 'static,
{
    let u = N::U;
    let (sx, cx, ok1) = sin_cos::<N, L>(*x);
    let (sh, ch, ok2) = sinh_cosh::<N, L>(*y);
    let wr = sx.mul(ch);
    let wi = cx.mul(sh);
    let nx = kx.mul(wr).sub_fast(ky.mul(wi));
    let ny = kx.mul(wi).add_fast(ky.mul(wr));
    let (xh, yh) = (x.hi(), y.hi());
    let (sv, cv, shv, chv) = (sx.hi(), cx.hi(), sh.hi(), ch.hi());
    let (kxh, kyh) = (kx.hi(), ky.hi());
    let (nxh, nyh) = (nx.hi(), ny.hi());
    *x = nx;
    *y = ny;
    let mut norm = [0.0; L];
    for l in 0..L {
        let (s, c, shf, chf) = (sv.0[l], cv.0[l], shv.0[l], chv.0[l]);
        let cos_abs = (c * c + shf * shf).sqrt();
        let sin1 = (s.abs() * chf + c.abs() * shf.abs()).max(SIN_FLOOR);
        let eps_sin = 2.0
            * (N::SIN_ERR * (1.0 + xh.0[l].abs()) + N::HYP_ERR * (1.0 + yh.0[l].abs()) + 2.0)
            * u
            * chf;
        let (kr, ki) = (kxh.0[l], kyh.0[l]);
        let k_abs = (kr * kr + ki * ki).sqrt();
        let k1 = kr.abs() + ki.abs();
        let el = e[l];
        let ok = ok1[l] && ok2[l];
        e[l] = if ok {
            ((k_abs + e_k[l]) * el * (cos_abs + 0.5 * el * chf * (1.0 + 2.0 * el))
                + (e_k[l] + 4.0 * u * k1) * (sin1 + eps_sin)
                + k_abs * eps_sin)
                * (1.0 + 1e-12)
        } else {
            f64::INFINITY
        };
        let (h, v) = (nxh.0[l], nyh.0[l]);
        norm[l] = if ok { (h * h + v * v).sqrt() } else { f64::NAN };
    }
    norm
}

/// Période des relevés de cycle (celle de `CycleCut::observe`) : les voies sont
/// chargées en phase, elles y arrivent ensemble et les pas entre deux relevés ne
/// regardent aucune voie une à une.
const PACE: u32 = 8;

/// Les voies sont-elles regardées une à une après chaque pas ? Newton et Nova y ont
/// des sorties propres ; Alpha y gagne 10 % (son pas est court).
const fn each_step(kind: u8) -> bool {
    matches!(kind, NEWTON | NOVA | ALPHA)
}

/// Itération tracée de `points`, `L` pixels de front, par le pas `KIND`.
/// `julia` : le point est `z₀` (borne initiale `U·|z₀|`) et `k` = `other` ;
/// sinon `z₀` = `other` et `k` = le point (erreur `e_k = U·|k|`).
/// Les points sont tirés de `queue`, partagée par les fils ([`lanes_par`]) ;
/// renvoie `(indice, résultat)`.
/// Sémantique d'un pixel : celle des pas scalaires dans `scalar_qd::lanes`
/// (sortie, fiabilité, raccourci de cycle sur l'état complet borne comprise).
#[cfg_attr(
    all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))),
    inline(always)
)]
fn drive<N, const L: usize, const KIND: u8>(
    work: Orbits<'_, N::Scalar>,
    queue: &AtomicUsize,
    other: (N::Scalar, N::Scalar),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    power: f64,
) -> Driven<N::Scalar>
where
    N: SinNum<L>,
    N::Scalar: Send + Sync + 'static,
{
    const FREE: usize = usize::MAX;
    let u = N::U;
    let b2 = bailout * bailout;
    let Orbits { points, mids, until: after, pause } = work;
    let (mut out, mut paused) = (Vec::new(), Vec::new());
    // Borne au dernier relevé ([`CALM`]).
    let mut e_mark = [0.0f64; L];
    let mut until = [0u32; L];
    let mut drained = false;
    // Pas faits, modulo [`PACE`].
    let mut tick = 0u32;
    let mut idx = [FREE; L];
    let mut x = N::splat(other.0);
    let mut y = N::splat(other.1);
    let mut kx = N::splat(other.0);
    let mut ky = N::splat(other.1);
    let mut e = [0.0f64; L];
    let mut e_k = [0.0f64; L];
    let mut it = [0u32; L];
    let mut cyc: [CycleCut<9>; L] = std::array::from_fn(|_| CycleCut::new());
    loop {
        for l in 0..L {
            loop {
                if idx[l] != FREE {
                    let (h, v) = (x.hi().0[l], y.hi().0[l]);
                    let n2 = h * h + v * v;
                    // Point de départ : sortie déterminée comme celle d'un pas.
                    let ok0 = it[l] > 0 || step_ok(n2.sqrt(), bailout, e[l]);
                    if ok0 && it[l] < iteration_max && n2 < b2 {
                        break;
                    }
                    out.push((idx[l], (it[l], Complex64::new(h, v), ok0)));
                    idx[l] = FREE;
                }
                // Une voie ne se recharge qu'au même rythme que les autres (`tick`).
                if tick % PACE != 0 && !each_step(KIND) {
                    break;
                }
                // File vide : ne plus toucher au compteur partagé (sinon chaque
                // voie libre y écrit à chaque pas pendant toute la fin d'étage).
                if drained {
                    break;
                }
                let next = queue.fetch_add(1, Ordering::Relaxed);
                let Some(&p) = points.get(next) else {
                    drained = true;
                    break;
                };
                idx[l] = next;
                cyc[l] = CycleCut::new();
                it[l] = 0;
                let ph = (N::splat(p.0).hi().0[0], N::splat(p.1).hi().0[0]);
                let pa = (ph.0 * ph.0 + ph.1 * ph.1).sqrt();
                if KIND == BARNSLEY_M {
                    // `z₀` ET `c` = le point.
                    x.set_lane(l, p.0);
                    y.set_lane(l, p.1);
                    kx.set_lane(l, p.0);
                    ky.set_lane(l, p.1);
                    e[l] = u * pa;
                    e_k[l] = u * pa;
                } else if julia {
                    x.set_lane(l, p.0);
                    y.set_lane(l, p.1);
                    e[l] = u * pa;
                    e_k[l] = 0.0;
                } else {
                    x.set_lane(l, other.0);
                    y.set_lane(l, other.1);
                    kx.set_lane(l, p.0);
                    ky.set_lane(l, p.1);
                    e[l] = 0.0;
                    e_k[l] = u * pa;
                }
                (e_mark[l], until[l]) = (0.0, after.get(next).copied().unwrap_or(0));
                if let Some(m) = mids.get(next) {
                    x.set_lane(l, m.x);
                    y.set_lane(l, m.y);
                    (it[l], e[l]) = (m.it, m.e);
                }
            }
        }
        if idx.iter().all(|&k| k == FREE) {
            if drained {
                break;
            }
            tick = 0;
            continue;
        }
        let live: [bool; L] = std::array::from_fn(|l| idx[l] != FREE);
        // Pas à faire avant qu'une voie n'ait un relevé ou n'atteigne le plafond.
        let mut budget = PACE - tick % PACE;
        for l in 0..L {
            if live[l] {
                budget = budget.min(iteration_max - it[l]);
            }
        }
        let mut done = 0;
        // Un pas sur toutes les voies (une voie libre calcule pour rien).
        // ⚠️ Appel DIRECT, jamais un `impl Fn` : l'enveloppe `Fn::call` d'une
        // fonction passée en valeur est compilée à part, SANS les cibles de
        // `kind_lanes_avx2` — le pas y tournait en SSE2 (étages ×2-3).
        let (exit, before, norm) = loop {
            let mut exit = [Exit::No; L];
            let before = (x.hi(), y.hi());
            let norm = match KIND {
                SIN => sin_step::<N, L>(&mut x, &mut y, &kx, &ky, &mut e, &e_k),
                MAGNET => magnet_step::<N, L>(&mut x, &mut y, &kx, &ky, &mut e, &e_k),
                ALPHA => alpha_step::<N, L>(&mut x, &mut y, &kx, &ky, &mut e, &e_k),
                BARNSLEY | BARNSLEY_M => barnsley_step::<N, L>(&mut x, &mut y, &kx, &ky, &mut e, &e_k),
                MULTIBROT => multibrot_step::<N, L>(&mut x, &mut y, &kx, &ky, &mut e, &e_k),
                ANY_POWER => any_power_step::<N, L>(&mut x, &mut y, &kx, &ky, &mut e, &e_k, power),
                NEWTON => newton_step::<N, L, false>(&mut x, &mut y, &kx, &ky, &mut e, &e_k, &mut exit),
                NOVA => newton_step::<N, L, true>(&mut x, &mut y, &kx, &ky, &mut e, &e_k, &mut exit),
                _ => mandelbulb_step::<N, L>(&mut x, &mut y, &kx, &ky, &mut e, &e_k),
            };
            done += 1;
            if each_step(KIND) {
                break (exit, before, norm);
            }
            // Rien à décider sur aucune voie : pas suivant, sans regarder une à une.
            let (h, v) = (x.hi(), y.hi());
            let mut due = false;
            for l in 0..L {
                let inside = h.0[l] * h.0[l] + v.0[l] * v.0[l] < b2;
                due |= live[l] & !(inside & step_ok(norm[l], bailout, e[l]));
            }
            if due || done == budget {
                break (exit, before, norm);
            }
        };
        tick += done;
        for l in 0..L {
            if idx[l] == FREE {
                continue;
            }
            it[l] += done - 1;
            // Sorties de Newton / Nova dont le pas n'est pas compté.
            let done = match exit[l] {
                Exit::No => None,
                Exit::Before => Some((before.0 .0[l], before.1 .0[l], true)),
                Exit::After => Some((x.hi().0[l], y.hi().0[l], step_ok(norm[l], bailout, e[l]))),
                Exit::Unknown => Some((x.hi().0[l], y.hi().0[l], false)),
            };
            if let Some((h, v, ok)) = done {
                out.push((idx[l], (it[l], Complex64::new(h, v), ok)));
                idx[l] = FREE;
                continue;
            }
            if KIND == NOVA && norm[l] > bailout {
                // L'évasion de Nova ne compte pas son pas.
                let ok = step_ok(norm[l], bailout, e[l]);
                out.push((idx[l], (it[l], Complex64::new(x.hi().0[l], y.hi().0[l]), ok)));
                idx[l] = FREE;
                continue;
            }
            it[l] += 1;
            if !step_ok(norm[l], bailout, e[l]) {
                out.push((idx[l], (it[l], Complex64::new(x.hi().0[l], y.hi().0[l]), false)));
                idx[l] = FREE;
            } else {
                if it[l] % PACE == 0 {
                    let (a, b) = (x.words(l), y.words(l));
                    cyc[l].observe(&mut it[l], iteration_max, [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], e[l]]);
                }
                if pause && it[l] % CALM == 0 && it[l] < iteration_max && norm[l] < bailout {
                    if it[l] >= until[l] && e[l] <= CALM_GROWTH * e_mark[l] {
                        paused.push((idx[l], Mid { it: it[l], x: x.lane(l), y: y.lane(l), e: e[l] }));
                        idx[l] = FREE;
                    }
                    e_mark[l] = e[l];
                }
            }
        }
    }
    (out, paused)
}

/// Sortie d'un pas de Newton / Nova autre que l'évasion.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Exit {
    No,
    /// Pôle : la boucle s'arrête AVANT le pas.
    Before,
    /// Convergence (Nova) : `z'` rendu, pas non compté.
    After,
    /// Seuil à portée d'erreur.
    Unknown,
}

/// Type traité en voies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LaneKind {
    Sin,
    Magnet,
    Alpha,
    Mandelbulb,
    /// `c` = la graine.
    Barnsley,
    /// `c` = `z₀` = le point.
    BarnsleyM,
    /// Puissance 2,5.
    Multibrot,
    /// Puissance `d > 0` non entière quelconque (bits de `d`).
    AnyPower(u64),
    /// `k` = le degré.
    Newton,
    Nova,
}

/// [`LaneKind`] en constante de monomorphisation de [`drive`].
const SIN: u8 = 0;
const MAGNET: u8 = 1;
const ALPHA: u8 = 2;
const MANDELBULB: u8 = 3;
const BARNSLEY: u8 = 4;
const BARNSLEY_M: u8 = 5;
const MULTIBROT: u8 = 6;
const NEWTON: u8 = 7;
const NOVA: u8 = 8;
const ANY_POWER: u8 = 9;

/// [`drive`] sans aiguillage. ⚠️ UNE fonction par pas (jamais tous les pas
/// inlinés dans une même copie : la compilation baseline en était 3× plus
/// longue).
#[inline(never)]
fn drive_base<N, const L: usize, const KIND: u8>(
    work: Orbits<'_, N::Scalar>,
    queue: &AtomicUsize,
    other: (N::Scalar, N::Scalar),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    power: f64,
) -> Driven<N::Scalar>
where
    N: SinNum<L>,
    N::Scalar: Send + Sync + 'static,
{
    drive::<N, L, KIND>(work, queue, other, julia, iteration_max, bailout, power)
}

/// [`drive`] compilée avec `avx2,fma` (binaire baseline sur CPU récent),
/// mêmes opérations IEEE donc mêmes bits (cf. `direct_simd::direct_dd_lanes`).
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[target_feature(enable = "avx2,fma")]
fn drive_avx2<N, const L: usize, const KIND: u8>(
    work: Orbits<'_, N::Scalar>,
    queue: &AtomicUsize,
    other: (N::Scalar, N::Scalar),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    power: f64,
) -> Driven<N::Scalar>
where
    N: SinNum<L>,
    N::Scalar: Send + Sync + 'static,
{
    drive::<N, L, KIND>(work, queue, other, julia, iteration_max, bailout, power)
}

/// Itération tracée des points de `queue` par le pas `kind` (cf. [`drive`]).
fn kind_lanes<N, const L: usize>(
    kind: LaneKind,
    work: Orbits<'_, N::Scalar>,
    queue: &AtomicUsize,
    other: (N::Scalar, N::Scalar),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
) -> Driven<N::Scalar>
where
    N: SinNum<L>,
    N::Scalar: Send + Sync + 'static,
{
    let power = if let LaneKind::AnyPower(d) = kind { f64::from_bits(d) } else { 0.0 };
    macro_rules! go {
        ($kind:expr) => {
            drive_base::<N, L, { $kind }>(work, queue, other, julia, iteration_max, bailout, power)
        };
    }
    match kind {
        LaneKind::Sin => go!(SIN),
        LaneKind::Magnet => go!(MAGNET),
        LaneKind::Alpha => go!(ALPHA),
        LaneKind::Mandelbulb => go!(MANDELBULB),
        LaneKind::Barnsley => go!(BARNSLEY),
        LaneKind::BarnsleyM => go!(BARNSLEY_M),
        LaneKind::Multibrot => go!(MULTIBROT),
        LaneKind::AnyPower(_) => go!(ANY_POWER),
        LaneKind::Newton => go!(NEWTON),
        LaneKind::Nova => go!(NOVA),
    }
}

/// [`kind_lanes`] par les copies [`drive_avx2`].
///
/// # Safety
/// Le CPU doit avoir `avx2` et `fma`.
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
unsafe fn kind_lanes_avx2<N, const L: usize>(
    kind: LaneKind,
    work: Orbits<'_, N::Scalar>,
    queue: &AtomicUsize,
    other: (N::Scalar, N::Scalar),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
) -> Driven<N::Scalar>
where
    N: SinNum<L>,
    N::Scalar: Send + Sync + 'static,
{
    let power = if let LaneKind::AnyPower(d) = kind { f64::from_bits(d) } else { 0.0 };
    macro_rules! go {
        ($kind:expr) => {
            // SAFETY : condition de cette fonction.
            unsafe { drive_avx2::<N, L, { $kind }>(work, queue, other, julia, iteration_max, bailout, power) }
        };
    }
    match kind {
        LaneKind::Sin => go!(SIN),
        LaneKind::Magnet => go!(MAGNET),
        LaneKind::Alpha => go!(ALPHA),
        LaneKind::Mandelbulb => go!(MANDELBULB),
        LaneKind::Barnsley => go!(BARNSLEY),
        LaneKind::BarnsleyM => go!(BARNSLEY_M),
        LaneKind::Multibrot => go!(MULTIBROT),
        LaneKind::AnyPower(_) => go!(ANY_POWER),
        LaneKind::Newton => go!(NEWTON),
        LaneKind::Nova => go!(NOVA),
    }
}

/// `FRACTALL_SIN_LANES=0` : étages scalaires (`*_dd_step` /
/// `*_qd_step`) au lieu des voies vectorielles (A/B). Lu une fois.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FRACTALL_SIN_LANES").map_or(true, |v| v != "0"))
}

/// Pas, convention Julia et second opérande d'un type traité en voies.
pub(crate) fn kind_for(params: &FractalParams) -> Option<(LaneKind, bool, Complex64)> {
    Some(match params.fractal_type {
        FractalType::MandelbrotSin => (LaneKind::Sin, false, params.seed),
        FractalType::JuliaSin => (LaneKind::Sin, true, params.seed),
        FractalType::MagnetMandelbrot => (LaneKind::Magnet, false, Complex64::new(0.0, 0.0)),
        FractalType::MagnetJulia => (LaneKind::Magnet, true, params.seed),
        FractalType::AlphaMandelbrot => (LaneKind::Alpha, false, params.seed),
        FractalType::AlphaMandelbrotJulia => (LaneKind::Alpha, true, params.seed),
        FractalType::Newton => {
            let d = crate::render::scalar_newton::tracked_degree(params)?;
            (LaneKind::Newton, true, Complex64::new(d as f64, 0.0))
        }
        FractalType::Nova => {
            crate::render::scalar_newton::tracked_degree(params)?;
            (LaneKind::Nova, false, Complex64::new(1.0, 0.0))
        }
        FractalType::Mandelbulb => (LaneKind::Mandelbulb, false, params.seed),
        FractalType::BarnsleyJulia => (LaneKind::Barnsley, true, params.seed),
        FractalType::BarnsleyMandelbrot => (LaneKind::BarnsleyM, true, params.seed),
        FractalType::Multibrot | FractalType::MultibrotJulia => {
            // Les demi-entières autres que 2,5 (défaut) restent en scalaire.
            let julia = params.fractal_type == FractalType::MultibrotJulia;
            let kind = match tracked_any_power(params) {
                Some(d) => LaneKind::AnyPower(d.to_bits()),
                None => (tracked_half_power(params) == Some(2)).then_some(LaneKind::Multibrot)?,
            };
            (kind, julia, params.seed)
        }
        _ => return None,
    })
}

/// Étage triple-double sur `points` (point exact du pixel, arrondi en qd) :
/// la plupart des pixels au-delà du dd n'ont besoin que de quelques dizaines
/// de bits de plus. `None` : type sans étage td, ou étage coupé.
pub(crate) fn td_stage(params: &FractalParams, points: &[Cqd], lost: &[u32]) -> Option<Vec<(u32, Complex64, bool)>> {
    let (kind, julia, other) = kind_for(params).filter(|_| enabled() && td_enabled())?;
    let pts: Vec<(Td, Td)> = points.iter().map(|p| (Td::from_qd(p.re), Td::from_qd(p.im))).collect();
    let other = (Td::from_f64(other.re), Td::from_f64(other.im));
    Some(lanes_settled::<TdV<8>, TdV<8, TP_FMA>, 8>(params, kind, &pts, other, julia, lost))
}

/// [`kind_lanes`] sur tous les fils, points tirés d'une file COMMUNE : une
/// voie libérée reprend n'importe quel point restant, il n'y a de voies vides
/// qu'à la toute fin de l'étage. (Par paquets fixes, une orbite plafonnée
/// tenait seule son paquet ; 14 pixels qd tombaient sur un seul fil.)
///
/// `NF` : le même nombre avec `two_prod` par FMA, pour la copie `avx2,fma`.
fn lanes_par<N, NF, const L: usize>(
    kind: LaneKind,
    work: Orbits<'_, N::Scalar>,
    other: (N::Scalar, N::Scalar),
    julia: bool,
    iteration_max: u32,
    bailout: f64,
    out: &mut [(u32, Complex64, bool)],
) -> Vec<(usize, Mid<N::Scalar>)>
where
    N: SinNum<L>,
    NF: SinNum<L, Scalar = N::Scalar>,
    N::Scalar: Send + Sync + 'static,
{
    let queue = AtomicUsize::new(0);
    let worker = |_: usize| {
        #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
        if crate::fractal::eft::avx2_fma_dispatch() {
            // SAFETY : `avx2` et `fma` présents (détection `cpuid`, lue une fois).
            return unsafe {
                kind_lanes_avx2::<NF, L>(kind, work, &queue, other, julia, iteration_max, bailout)
            };
        }
        kind_lanes::<N, L>(kind, work, &queue, other, julia, iteration_max, bailout)
    };
    let threads = rayon::current_num_threads().max(1).min(work.points.len());
    let parts: Vec<_> = (0..threads).into_par_iter().with_max_len(1).map(worker).collect();
    let mut paused = Vec::new();
    for (done, rest) in parts {
        for (i, r) in done {
            out[i] = r;
        }
        paused.extend(rest);
    }
    paused
}

#[cfg(test)]
#[path = "scalar_lanes_tests.rs"]
mod tests;
