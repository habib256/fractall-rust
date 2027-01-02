//! Étage dd de la perturbation Mandelbrot en voies vectorielles : 8 pixels de
//! front ([`DdV`]), points tirés d'une file commune à tous les fils.
//!
//! La boucle mono-pixel (`super::fast`) est une chaîne de dépendance : 10-15
//! ns par tour, quel que soit le nombre d'unités de calcul libres. Ici chaque
//! voie avance à son propre indice de référence ; un tour est le MÊME calcul
//! pour toutes, qu'elle fasse un pas direct ou un saut BLA :
//! `δ' = P·δ + Q·dc` avec `(P, Q) = (2·Z[m] + δ, 1)` ou `(A, B)`
//! (matrices conformes : `A = [a, −b ; b, a]`).
//!
//! Mêmes décisions que `super::fast` (rebase F3, évasion, saut) et même borne
//! d'erreur (`ShadowTrackerDd`), mais PAS les mêmes bits : un pixel déclaré
//! fiable a le même compte d'itérations. Les sommes `2Z + δ`, `Pδ + Qdc` ont
//! une erreur relative aux OPÉRANDES, que `γ·(2|Z||δ| + |δ|² + |dc|)` (normes
//! L1) compte déjà : ≤ 2⁻¹⁰²·² contre `γ` = 2⁻¹⁰².
//!
//! δ et dc sont stockés multipliés par `2^s` (dc ~ O(1)), comme dans
//! `super::fast`. Aucune garde de sous-débordement n'est nécessaire : tout
//! produit minuscule s'ajoute à `dc·2^s` ~ O(1).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use num_complex::Complex64;
use rayon::prelude::*;

use super::{BlaTableDd, ComplexDDExp, FloatExp};
use crate::fractal::bytecode::bla_quad::Cdd;
use crate::fractal::bytecode::bla_quad_exp::{FineDd, QuadTableExp};
use crate::fractal::bytecode::bla_dual::BLA_SKIP_LEVELS;
use crate::fractal::bytecode::pixel_loop::PixelLoopLimits;
use crate::fractal::bytecode::direct_simd::{quick_two_sum, two_sum, DdV, LaneNum, V};
use crate::fractal::bytecode::reliability::{reliability_runaway, GAMMA_DD, U_DD};
use crate::fractal::perturbation::dd::DoubleDouble as Dd;
use crate::fractal::perturbation::types::{frexp, pow2i};

const L: usize = 8;

/// Résultat d'un pixel : itérations, z final, borne d'erreur (`≥` seuil
/// d'emballement ou `+∞` : non fiable).
pub(crate) type LaneResult = (u32, Complex64, f32);

/// Orbite de référence en dd « nu » : `[re.hi, re.lo, im.hi, im.lo]`.
pub(crate) fn plain_orbit(z: &[ComplexDDExp]) -> Vec<[f64; 4]> {
    z.par_iter()
        .with_min_len(4096)
        .map(|z| {
            let (r, i) = (z.re.to_dd(), z.im.to_dd());
            [r.hi, r.lo, i.hi, i.lo]
        })
        .collect()
}

/// Table de sauts : second ordre en production ([`deep`]), linéaire (celle de la
/// boucle mono-pixel) dans les verrous et avec `FRACTALL_BLA_ORDER=1`.
pub(crate) enum DdTable {
    Linear(BlaTableDd),
    Quad(QuadTableExp<FineDd>, Vec<f64>),
}

impl DdTable {
    /// Table d'une vue où `|dc| ≤ c_max`.
    pub(crate) fn for_view(z: &[ComplexDDExp], c_max: FloatExp, epsilon: f64, quad: bool) -> Self {
        if quad {
            let table = QuadTableExp::build(z, c_max, epsilon);
            let reach = table.reach(z.len());
            return DdTable::Quad(table, reach);
        }
        DdTable::Linear(BlaTableDd::build_mandelbrot(z, c_max.to_f64(), epsilon))
    }
}

/// Un saut `δ' = P·δ + Q·dc` prêt à appliquer.
struct Jump {
    p: Cdd,
    q: Cdd,
    /// `|∂δ'/∂δ|` et `|Q|`.
    sa: f64,
    sb: f64,
    l: u32,
}

/// Saut permis à l'indice `m` : `δ` (partie haute) vaut `(x, y)·2^−s`.
#[inline(always)]
fn jump(table: &DdTable, m: usize, (x, y): (f64, f64), s: i32) -> Option<Jump> {
    match table {
        DdTable::Linear(table) => {
            if m != 0 && (m.trailing_zeros() as usize) < BLA_SKIP_LEVELS {
                return None;
            }
            // |δ|² à exposant étendu.
            let kd = frexp(x.abs().max(y.abs())).1;
            let g = pow2i(-kd);
            let (x, y) = (x * g, y * g);
            let node = table.lookup_fexp(m, FloatExp::new(x * x + y * y, 2 * (kd - s)))?;
            let (a, b) = (&node.a, &node.b);
            Some(Jump {
                p: Cdd { re: a.m00, im: a.m10 },
                q: Cdd { re: b.m00, im: b.m10 },
                sa: a.m00.hi.hypot(a.m10.hi),
                sb: b.m00.hi.hypot(b.m10.hi),
                l: node.l,
            })
        }
        DdTable::Quad(..) => None,
    }
}

/// Exposant d'échelle du pixel, `None` si `dc` sort du domaine des voies
/// (sous 2⁻⁹⁰⁰ : [`deep`]).
fn scale_of(dc: ComplexDDExp) -> Option<i32> {
    let e = [dc.re, dc.im].iter().filter(|x| x.mantissa.hi != 0.0).map(|x| x.exponent).max().unwrap_or(0);
    (e >= -900).then_some(if e < -300 { -e } else { 0 })
}

/// `dc` (ou son absence de composante) à l'échelle `2^s`.
fn scaled(x: crate::fractal::perturbation::dd::DoubleDoubleExp, s: i32) -> Dd {
    if x.mantissa.hi == 0.0 || x.exponent + s < -1000 {
        return Dd::ZERO;
    }
    let f = pow2i(x.exponent + s);
    Dd { hi: x.mantissa.hi * f, lo: x.mantissa.lo * f }
}

/// Somme dd à erreur relative aux opérandes (un `two_sum` sur deux).
#[inline(always)]
fn add_fast<const M: u8>(a: DdV<L, M>, b: DdV<L, M>) -> DdV<L, M> {
    let (s, e) = two_sum(a.hi(), b.hi());
    let (hi, lo) = quick_two_sum(s, e + (a.lo() + b.lo()));
    DdV::from_parts(hi, lo)
}

#[inline(always)]
fn scale<const M: u8>(a: DdV<L, M>, f: V<L>) -> DdV<L, M> {
    DdV::from_parts(a.hi() * f, a.lo() * f)
}

/// Itère les pixels de `queue` (indices dans `dcs`). `(indice, résultat)`.
#[cfg_attr(
    all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))),
    inline(always)
)]
fn drive<const M: u8>(
    z_ref: &[[f64; 4]],
    bla: Option<&DdTable>,
    dcs: &[ComplexDDExp],
    queue: &AtomicUsize,
    iteration_max: u32,
    bailout: f64,
    track: bool,
) -> Vec<(usize, LaneResult)> {
    const FREE: usize = usize::MAX;
    /// Demi-largeur relative de la bande où la norme f64 ne décide pas.
    const BAND: f64 = 2.842_170_943_040_401e-14; // 2^-45
    let ref_len = z_ref.len();
    let b2 = bailout * bailout;
    // Sans suivi : la borne reste nulle, chaque pixel va à son terme.
    let stop = if track { reliability_runaway() } else { f64::INFINITY };
    let eps = match bla {
        Some(DdTable::Linear(t)) => t.epsilon,
        _ => 0.0,
    };
    let zero = <DdV<L, M> as LaneNum<L>>::splat(Dd::ZERO);
    let (mut dr, mut di, mut cr, mut ci) = (zero, zero, zero, zero);
    let (mut up, mut down) = (V::<L>::splat(1.0), V::<L>::splat(1.0));
    let mut s = [0i32; L];
    let (mut n, mut m) = ([0u32; L], [0usize; L]);
    let (mut err, mut dc_abs, mut dc_l1) = ([0.0f64; L], [0.0f64; L], [0.0f64; L]);
    let mut idx = [FREE; L];
    let mut drained = false;
    let mut out = Vec::new();
    loop {
        // Voies finies (plafond) puis recharge.
        for l in 0..L {
            if idx[l] != FREE && n[l] < iteration_max {
                continue;
            }
            if idx[l] != FREE {
                let z = z_ref[m[l].min(ref_len - 1)];
                let (u, v) = (dr.hi().0[l] * down.0[l], di.hi().0[l] * down.0[l]);
                out.push((idx[l], (n[l], Complex64::new(z[0] + u, z[2] + v), err[l] as f32)));
                idx[l] = FREE;
            }
            if drained {
                continue;
            }
            let next = queue.fetch_add(1, Ordering::Relaxed);
            let Some(&dc) = dcs.get(next) else {
                drained = true;
                continue;
            };
            let sl = scale_of(dc).unwrap_or(0);
            idx[l] = next;
            s[l] = sl;
            up.0[l] = pow2i(sl);
            down.0[l] = pow2i(-sl);
            dr.set_lane(l, Dd::ZERO);
            di.set_lane(l, Dd::ZERO);
            let (re, im) = (scaled(dc.re, sl), scaled(dc.im, sl));
            cr.set_lane(l, re);
            ci.set_lane(l, im);
            dc_abs[l] = (re.hi.hypot(im.hi)) * down.0[l];
            dc_l1[l] = (re.hi.abs() + im.hi.abs()) * down.0[l];
            (n[l], m[l], err[l]) = (0, 0, 0.0);
        }
        if idx.iter().all(|&k| k == FREE) {
            break;
        }
        // Z[m] de chaque voie, δ à l'échelle 1, `Z + δ` (valeur f64).
        let mut z = [[0.0f64; L]; 4];
        for l in 0..L {
            let w = &z_ref[m[l]];
            for k in 0..4 {
                z[k][l] = w[k];
            }
        }
        let (ur, ui) = (scale(dr, down), scale(di, down));
        let mut zzr = [0.0; L];
        let mut zzi = [0.0; L];
        let mut nz = [0.0; L];
        let mut d_l1 = [0.0; L];
        let mut attention = [false; L];
        for l in 0..L {
            let (uh, vh) = (ur.hi().0[l], ui.hi().0[l]);
            zzr[l] = (z[0][l] + uh) + (z[1][l] + ur.lo().0[l]);
            zzi[l] = (z[2][l] + vh) + (z[3][l] + ui.lo().0[l]);
            nz[l] = zzr[l] * zzr[l] + zzi[l] * zzi[l];
            d_l1[l] = uh.abs() + vh.abs();
            // Rebase possible : |Z + δ|₁ < √2·|δ|₁ (majorant de |zz| < |δ|).
            let near = zzr[l].abs() + zzi[l].abs() < 1.5 * d_l1[l];
            attention[l] = near | (m[l] + 1 >= ref_len) | !(nz[l] < b2 * (1.0 - BAND));
        }
        for l in 0..L {
            if !attention[l] || idx[l] == FREE {
                continue;
            }
            let zr0 = Dd { hi: z[0][l], lo: z[1][l] };
            let zi0 = Dd { hi: z[2][l], lo: z[3][l] };
            let a = zr0.add(Dd { hi: ur.hi().0[l], lo: ur.lo().0[l] });
            let b = zi0.add(Dd { hi: ui.hi().0[l], lo: ui.lo().0[l] });
            let rebase = m[l] + 1 >= ref_len || {
                // Normes ramenées à l'échelle de δ.
                let k = d_l1[l];
                let inv = 1.0 / k;
                let (p, q) = (a.hi * inv, b.hi * inv);
                let (x, y) = (ur.hi().0[l] * inv, ui.hi().0[l] * inv);
                k > 0.0 && p * p + q * q < x * x + y * y
            };
            if rebase {
                let f = up.0[l];
                dr.set_lane(l, Dd { hi: a.hi * f, lo: a.lo * f });
                di.set_lane(l, Dd { hi: b.hi * f, lo: b.lo * f });
                m[l] = 0;
                err[l] += U_DD * (zr0.hi.abs() + zi0.hi.abs() + a.hi.abs() + b.hi.abs());
                d_l1[l] = a.hi.abs() + b.hi.abs();
                (zzr[l], zzi[l]) = (a.hi, b.hi);
                nz[l] = a.hi * a.hi + b.hi * b.hi;
                for z in &mut z {
                    z[l] = 0.0;
                }
            }
            let n2 = a.hi * a.hi + b.hi * b.hi;
            let escaped = if (n2 - b2).abs() > BAND * b2 {
                n2 > b2
            } else {
                let t = a.sqr().add(b.sqr()).sub(Dd::from_f64(b2));
                t.hi >= 0.0
            };
            if escaped {
                out.push((idx[l], (n[l], Complex64::new(a.hi, b.hi), if err[l].is_nan() { f32::INFINITY } else { err[l] as f32 })));
                idx[l] = FREE;
            }
        }
        // Une voie libérée est rechargée au tour suivant ; d'ici là elle
        // calcule dans le vide depuis m = 0.
        let (ur, ui) = (scale(dr, down), scale(di, down));
        let two = V::<L>::splat(2.0);
        let zr = DdV::<L, M>::from_parts(V(z[0]) * two, V(z[1]) * two);
        let zi = DdV::<L, M>::from_parts(V(z[2]) * two, V(z[3]) * two);
        let (mut pr, mut pi) = (add_fast(zr, ur), add_fast(zi, ui));
        let mut step = [1u32; L];
        let (mut cqr, mut cqi) = (cr, ci);
        let mut e2 = [0.0; L];
        for l in 0..L {
            // `nz` sous-déborde sous |zz| ~ 1e-150 : norme L1.
            let z1 = zzr[l].abs() + zzi[l].abs();
            let z_abs = if nz[l] < 1e-290 { z1 } else { nz[l].sqrt() };
            let zl1 = z[0][l].abs() + z[2][l].abs();
            let local = GAMMA_DD * (2.0 * zl1 * d_l1[l] + d_l1[l] * d_l1[l] + dc_abs[l]);
            e2[l] = err[l] * (2.0 * z_abs + err[l]) + local;
        }
        if let Some(table) = bla {
            let mut any = false;
            let (mut qr, mut qi) = (zero, zero);
            for l in 0..L {
                if idx[l] == FREE {
                    continue;
                }
                let Some(node) = jump(table, m[l], (dr.hi().0[l], di.hi().0[l]), s[l]) else { continue };
                if n[l].saturating_add(node.l) > iteration_max || m[l] + node.l as usize >= ref_len {
                    continue;
                }
                let (sa, sb) = (node.sa, node.sb);
                // Saut qui peut passer par-dessus l'évasion : pas direct (cf.
                // `super::overshoots`, ici par majorant de |δ'|).
                let w = &z_ref[m[l] + node.l as usize];
                if !(w[0].hypot(w[2]) + sa * d_l1[l] + sb * dc_l1[l] < bailout * (1.0 - BAND)) {
                    continue;
                }
                any = true;
                pr.set_lane(l, node.p.re);
                pi.set_lane(l, node.p.im);
                qr.set_lane(l, node.q.re);
                qi.set_lane(l, node.q.im);
                e2[l] = sa * err[l] + (eps * node.l as f64 + GAMMA_DD) * (sa * d_l1[l] + sb * dc_l1[l]);
                step[l] = node.l;
            }
            if any {
                let br = add_fast(qr.mul(cr), qi.mul(ci).neg());
                let bi = add_fast(qr.mul(ci), qi.mul(cr));
                for l in 0..L {
                    if step[l] > 1 {
                        cqr.set_lane(l, Dd { hi: br.hi().0[l], lo: br.lo().0[l] });
                        cqi.set_lane(l, Dd { hi: bi.hi().0[l], lo: bi.lo().0[l] });
                    }
                }
            }
        }
        let nr = add_fast(add_fast(pr.mul(dr), pi.mul(di).neg()), cqr);
        let ni = add_fast(add_fast(pr.mul(di), pi.mul(dr)), cqi);
        (dr, di) = (nr, ni);
        for l in 0..L {
            err[l] = if track { e2[l] } else { 0.0 };
            if idx[l] == FREE {
                m[l] = 0;
                continue;
            }
            n[l] += step[l];
            m[l] += step[l] as usize;
            if !(err[l] < stop) {
                out.push((idx[l], (n[l], Complex64::new(zzr[l], zzi[l]), f32::INFINITY)));
                idx[l] = FREE;
                m[l] = 0;
            }
        }
    }
    out
}

/// [`drive`] compilée avec `avx2,fma` (binaire baseline sur CPU récent).
#[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
#[target_feature(enable = "avx2,fma")]
fn drive_avx2(
    z_ref: &[[f64; 4]],
    bla: Option<&DdTable>,
    dcs: &[ComplexDDExp],
    queue: &AtomicUsize,
    iteration_max: u32,
    bailout: f64,
    track: bool,
) -> Vec<(usize, LaneResult)> {
    drive::<{ crate::fractal::bytecode::direct_simd::TP_FMA }>(z_ref, bla, dcs, queue, iteration_max, bailout, track)
}

/// `FRACTALL_DD_LANES=0` : correction dd par la boucle mono-pixel (A/B).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("FRACTALL_DD_LANES").as_deref(), Ok("0") | Ok("off")))
}

/// Les voies savent-elles itérer ces pixels ? Mêmes conditions d'entrée que
/// `super::fast` (référence partant de 0, sans période de Brent, `dc` ≥
/// 2⁻⁹⁰⁰), suivi en mode escalade, aucun plafond de pas sous `iteration_max`,
/// CPU à FMA (sans lui, la boucle mono-pixel reste la plus rapide).
pub(crate) fn supported(
    ref_orbit: &super::ReferenceOrbit,
    dcs: &[ComplexDDExp],
    limits: &PixelLoopLimits,
    deep: bool,
) -> bool {
    use crate::fractal::bytecode::reliability::{reliability_mode, ReliabilityMode};
    let z = &ref_orbit.z_ref_dd;
    let free = |cap: u32| cap == 0 || cap >= limits.iteration_max;
    enabled()
        && super::fast_dd_enabled()
        && (crate::fractal::eft::fma_inline() || crate::fractal::eft::avx2_fma_dispatch())
        && reliability_mode() == ReliabilityMode::Escalate
        && z.len() >= 2
        && ref_orbit.cycle_period == 0
        && z[0].re.mantissa.hi == 0.0
        && z[0].im.mantissa.hi == 0.0
        && free(limits.max_perturb_iterations)
        && free(limits.max_bla_steps)
        && (deep || dcs.iter().all(|&dc| scale_of(dc).is_some()))
}

/// Référence : points en dd « nu » ([`plain_orbit`]) et à exposant étendu.
#[derive(Clone, Copy)]
pub(crate) struct DdOrbit<'a> {
    pub plain: &'a [[f64; 4]],
    pub exact: &'a [ComplexDDExp],
}

/// Un fil : points de `queue` jusqu'à épuisement.
fn worker(
    orbit: DdOrbit,
    bla: Option<&DdTable>,
    dcs: &[ComplexDDExp],
    queue: &AtomicUsize,
    limits: &PixelLoopLimits,
    track: bool,
) -> Vec<(usize, LaneResult)> {
    let z_ref = orbit.plain;
    if let Some(DdTable::Quad(table, reach)) = bla {
        return deep::worker(orbit, (table, reach), dcs, queue, limits, track);
    }
    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    if crate::fractal::eft::avx2_fma_dispatch() {
        // SAFETY : `avx2` et `fma` présents (détection `cpuid`, lue une fois).
        return unsafe { drive_avx2(z_ref, bla, dcs, queue, limits.iteration_max, limits.bailout, track) };
    }
    drive::<0>(z_ref, bla, dcs, queue, limits.iteration_max, limits.bailout, track)
}

/// Une passe sur `dcs`, sur tous les fils ou sur le fil appelant.
fn pass(
    z_ref: DdOrbit,
    bla: Option<&DdTable>,
    dcs: &[ComplexDDExp],
    limits: &PixelLoopLimits,
    parallel: bool,
    track: bool,
) -> Vec<LaneResult> {
    let queue = AtomicUsize::new(0);
    let mut out = vec![(0u32, Complex64::new(0.0, 0.0), 0.0f32); dcs.len()];
    let parts: Vec<_> = if parallel {
        let threads = rayon::current_num_threads().max(1).min(dcs.len());
        (0..threads).into_par_iter().with_max_len(1).map(|_| worker(z_ref, bla, dcs, &queue, limits, track)).collect()
    } else {
        vec![worker(z_ref, bla, dcs, &queue, limits, track)]
    };
    for (i, mut r) in parts.into_iter().flatten() {
        if track && r.0 < limits.iteration_max {
            r.2 = super::dd_escape_bound(r.2, r.1);
        }
        out[i] = r;
    }
    out
}

/// Pixels dd tracés (cf. [`supported`]) : avec BLA, puis second essai, par la
/// table `fine` (`DD_FINE_EPSILON`), de ceux que la borne ne détermine pas — la
/// boucle mono-pixel le fait sans BLA, pour les mêmes pixels garantis.
/// `parallel` : sur tous les fils ; sinon sur le
/// fil appelant (tuile du rendu plein cadre). `track` faux : valeurs menées à
/// leur terme sans borne ni second essai.
pub(crate) fn iterate(
    z_ref: DdOrbit,
    bla: Option<&DdTable>,
    fine: impl FnOnce() -> Arc<DdTable>,
    dcs: &[ComplexDDExp],
    limits: &PixelLoopLimits,
    parallel: bool,
    track: bool,
) -> Vec<LaneResult> {
    let runaway = reliability_runaway() as f32;
    let mut out = pass(z_ref, bla, dcs, limits, parallel, track);
    let retry = track && bla.is_some() && super::dd_retry_without_bla();
    let redo: Vec<usize> = (0..out.len())
        .filter(|&k| retry && !(out[k].2 < runaway))
        .collect();
    if redo.is_empty() {
        return out;
    }
    let again = pass(z_ref, Some(&fine()), &redo.iter().map(|&k| dcs[k]).collect::<Vec<_>>(), limits, parallel, true);
    for (&k, r) in redo.iter().zip(again) {
        out[k] = r;
    }
    out
}

/// Départ du pixel central à la fin de la référence (cf. `perturbation::central`).
pub(crate) struct Start<'a> {
    /// Erreur héritée du dernier point.
    pub err: FloatExp,
    /// Erreur de la référence aux points `1 + 32·k`.
    pub marks: &'a [FloatExp],
    /// Arrondi relatif d'un pas de la référence, et `|c|`.
    pub unit: FloatExp,
    pub c_abs: f64,
}

/// Compte et z du pixel central ; `Err(vrai)` : perdu par la seule erreur de la
/// référence. `None` : table linéaire, non traitée.
pub(crate) fn central(
    z: DdOrbit,
    table: &DdTable,
    limits: &PixelLoopLimits,
    start: &Start,
) -> Option<Result<(u32, Complex64), bool>> {
    match table {
        DdTable::Quad(table, _) => Some(deep::central(z, table, limits, start)),
        DdTable::Linear(_) => None,
    }
}

#[path = "pixel_loop_dd_lanes_deep.rs"]
mod deep;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::bytecode::bla_dd::DD_BLA_EPSILON;
    use crate::fractal::perturbation::dd::DoubleDoubleExp;
    use crate::fractal::perturbation::orbit::compute_reference_orbit;
    use crate::fractal::{default_params_for_type, FractalType};

    type Scene = (super::super::ReferenceOrbit, DdTable, Vec<ComplexDDExp>);

    /// Orbite dd, table BLA et `dc` d'une grille `w × h` (`iters` au plafond).
    fn scene(cx: &str, cy: &str, zoom: f64, iters: u32, w: u32, h: u32) -> Scene {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        (p.center_x, p.center_y) = (cx.parse().unwrap(), cy.parse().unwrap());
        (p.center_x_hp, p.center_y_hp) = (Some(cx.into()), Some(cy.into()));
        let span = 4.0 / zoom;
        (p.span_x, p.span_y) = (span * w as f64 / h as f64, span);
        (p.span_x_hp, p.span_y_hp) = (None, None);
        p.iteration_max = iters;
        p.engine.use_dd_tier = true;
        p.engine.precision_bits = crate::fractal::perturbation::compute_perturbation_precision_bits(&p);
        let (orbit, _, _) = compute_reference_orbit(&p, None, false).expect("orbite");
        let c_norm = span / h as f64 * ((w * w + h * h) as f64).sqrt();
        let table = DdTable::for_view(&orbit.z_ref_dd, FloatExp::from_f64(c_norm), DD_BLA_EPSILON, false);
        let (xr, yr) = crate::fractal::perturbation::effective_spans_dd(&p);
        let f = |i: u32, n: u32| DoubleDoubleExp::from_f64((i as f64 + 0.5) / n as f64 - 0.5);
        let dcs = (0..w * h)
            .map(|k| ComplexDDExp { re: xr.mul(f(k % w, w)), im: yr.mul(f(k / w, h)) })
            .collect();
        (orbit, table, dcs)
    }

    const DRAGON: (&str, &str) = (
        "-0.749999987350877481864108888020013802837969258626230419972587823828734338471228477079750588709551510361714463695461745528645748607681279674273355384334270208362211787387351792878073779449767292692440",
        "0.001000038688236832013124581230049849132759425863378894883003211011278068229551274712347955044740933397589760194545872789087012331273586364914484522575986336846199522726507205442204060303594956029930",
    );
    const SPIRAL: (&str, &str) = (
        "-0.0494700290631040937516922267273536301187457124882248793181049402326421947726869034279915499747594190000000000000000000",
        "-0.6747875758446753640113920531305976563347707068224034806979997947909941983454845111514208499540310299999999999999999880",
    );

    fn linear(t: Option<&DdTable>) -> Option<&BlaTableDd> {
        t.map(|t| match t {
            DdTable::Linear(t) => t,
            _ => panic!("table linéaire attendue"),
        })
    }

    fn key(r: &LaneResult) -> (u32, u64, u64, u32) {
        (r.0, r.1.re.to_bits(), r.1.im.to_bits(), r.2.to_bits())
    }

    /// Voies contre boucle mono-pixel : même compte et même z (à la borne
    /// près) sur tout pixel que les deux garantissent, presque aucun pixel
    /// garanti perdu — avec et sans BLA, à l'échelle 1 et mise à l'échelle,
    /// orbite atom-tronquée comprise. Un fil == tous les fils au bit près.
    #[test]
    fn dd_lanes_agree_with_single_pixel_loop() {
        let runaway = reliability_runaway() as f32;
        let mut refused = 0;
        for (c, zoom, iters, bla) in [
            // Bord parabolique (éléphants) : rebases incessants, beaucoup de
            // pixels au-delà du dd.
            (("0.27631692275258796", "0.0085"), 1e7, 60000, false),
            (("-0.743643887037158704752191506114774", "0.131825904205311970493132056385139"), 1e8, 20000, true),
            (SPIRAL, 1e30, 40000, true),
            (SPIRAL, 1e100, 20000, true),
            (DRAGON, 3.7e191, 30000, true),
        ] {
            let (orbit, table, dcs) = scene(c.0, c.1, zoom, iters, 40, 25);
            let limits = PixelLoopLimits::uncapped(iters, 25.0);
            assert!(supported(&orbit, &dcs, &limits, false) || !crate::fractal::eft::fma_runtime());
            let bla = bla.then_some(&table);
            let z = plain_orbit(&orbit.z_ref_dd);
            let got = pass(DdOrbit { plain: &z, exact: &orbit.z_ref_dd }, bla, &dcs, &limits, true, true);
            let (mut both, mut escaped, mut lost, mut counts) = (0, 0, 0, std::collections::HashSet::new());
            for (dc, g) in dcs.iter().zip(&got) {
                let (r, bound) = super::super::tracked_once(&orbit, linear(bla), *dc, ComplexDDExp::ZERO, limits, true);
                let bound = if r.iteration < iters { super::super::dd_escape_bound(bound, r.z_final) } else { bound };
                if bound < runaway && g.2 < runaway {
                    assert_eq!(r.iteration, g.0, "{zoom:e}");
                    let tol = 4.0 * (bound.max(g.2) as f64) + 1e-12 * r.z_final.norm();
                    assert!((r.z_final - g.1).norm() <= tol, "{zoom:e} : {} ≠ {} (borne {bound:e})", r.z_final, g.1);
                    both += 1;
                    escaped += (g.0 < iters) as usize;
                    counts.insert(g.0);
                }
                lost += (bound < runaway && !(g.2 < runaway)) as usize;
                refused += !(g.2 < runaway) as usize;
            }
            eprintln!("{zoom:e} : {both} communs, {escaped} évadés, {} comptes, {lost} perdus", counts.len());
            assert!(both > 500 && lost * 200 <= both, "{zoom:e} : {both} communs, {lost} perdus");
            let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
            let one = pool.install(|| pass(DdOrbit { plain: &z, exact: &orbit.z_ref_dd }, bla, &dcs[..200], &limits, true, true));
            assert!(one.iter().zip(&got).all(|(a, b)| key(a) == key(b)), "{zoom:e} : dépend du nombre de fils");
        }
        assert!(refused > 0, "aucun pixel au-delà du dd : le traqueur n'est pas exercé");
    }

    /// Second essai : la table fine garantit les pixels que le dd garantit sans
    /// BLA, avec les mêmes comptes, en bien moins de pas.
    #[test]
    fn fine_table_replaces_the_retry_without_bla() {
        use crate::fractal::bytecode::bla_dd::DD_FINE_EPSILON;
        let runaway = reliability_runaway() as f32;
        for (c, zoom, iters, quad) in [(SPIRAL, 1e30, 40000, false), (SPIRAL, 1e30, 40000, true), (SPIRAL, 1e100, 20000, true), (DRAGON, 3.7e191, 30000, true)] {
            let (orbit, _, dcs) = scene(c.0, c.1, zoom, iters, 40, 25);
            let limits = PixelLoopLimits::uncapped(iters, 25.0);
            let c_norm = dcs.iter().map(|d| d.to_complex64_approx().norm()).fold(0.0, f64::max);
            let fine = DdTable::for_view(&orbit.z_ref_dd, FloatExp::from_f64(c_norm), DD_FINE_EPSILON, quad);
            let z = plain_orbit(&orbit.z_ref_dd);
            let plain = pass(DdOrbit { plain: &z, exact: &orbit.z_ref_dd }, None, &dcs, &limits, true, true);
            let quick = pass(DdOrbit { plain: &z, exact: &orbit.z_ref_dd }, Some(&fine), &dcs, &limits, true, true);
            if quad {
                // Table du premier essai, elle aussi du second ordre.
                let first = DdTable::for_view(&orbit.z_ref_dd, FloatExp::from_f64(c_norm), DD_BLA_EPSILON, true);
                for (p, q) in plain.iter().zip(pass(DdOrbit { plain: &z, exact: &orbit.z_ref_dd }, Some(&first), &dcs, &limits, true, true)) {
                    assert!(!(p.2 < runaway && q.2 < runaway) || p.0 == q.0, "{zoom:e} : {} ≠ {}", p.0, q.0);
                }
            }
            let mut lost = 0;
            for (p, q) in plain.iter().zip(&quick).filter(|(p, _)| p.2 < runaway) {
                lost += !(q.2 < runaway) as usize;
                assert!(!(q.2 < runaway) || p.0 == q.0, "{zoom:e} : {} ≠ {}", p.0, q.0);
            }
            assert!(lost <= 2, "{zoom:e} : {lost} pixels perdus");
        }
    }

    /// `dc` sous le f64 : boucle [`deep`] contre la boucle mono-pixel sans saut.
    #[test]
    fn deep_lanes_agree_with_single_pixel_loop() {
        let runaway = reliability_runaway() as f32;
        // e401 du corpus : orbite atom-tronquée, structure complète.
        let text = include_str!("../../../toml/e401.toml");
        let field = |k: &str| {
            let l = text.lines().find(|l| l.starts_with(k)).unwrap();
            l.split_once('=').unwrap().1.trim().trim_matches('"').to_string()
        };
        let (w, h, iters) = (40, 25, field("iterations").parse().unwrap());
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        let (re, im) = (field("real"), field("imag"));
        let view = crate::fractal::view::ViewHp::from_center_and_zoom(&re, &im, &field("zoom"), w, h, 1600);
        view.expect("vue").write_to_params(&mut p);
        (p.center_x_hp, p.center_y_hp) = (Some(re), Some(im));
        p.iteration_max = iters;
        p.engine.use_dd_tier = true;
        p.engine.precision_bits = crate::fractal::perturbation::compute_perturbation_precision_bits(&p);
        let (orbit, _, _) = compute_reference_orbit(&p, None, false).expect("orbite");
        let c_max = crate::fractal::perturbation::delta::bla_c_norm_fexp(&p);
        // Pixel central : l'arrondi d'une orbite de 1 478 bits est sous le f64, et ne
        // doit pas passer pour une erreur ; à 53 bits près, il en est une.
        let centre = |unit| crate::fractal::perturbation::delta::central_bound(&p, &orbit, iters, num_complex::Complex64::ZERO, unit);
        assert_eq!(centre(2f64.powi(-53)), 0.0);
        assert_eq!(centre(0.0), f32::INFINITY);
        let (xr, yr) = crate::fractal::perturbation::effective_spans_dd(&p);
        let f = |i: u32, n: u32| DoubleDoubleExp::from_f64((i as f64 + 0.5) / n as f64 - 0.5);
        let dcs: Vec<_> = (0..w * h)
            .map(|k| ComplexDDExp { re: xr.mul(f(k % w, w)), im: yr.mul(f(k / w, h)) })
            .collect();
        let limits = PixelLoopLimits::uncapped(iters, 25.0);
        // Étage qd à exposant étendu, jugé contre le dd là où celui-ci garantit.
        use crate::fractal::bytecode::pixel_loop_qd::deep as qd;
        let zq = crate::fractal::perturbation::orbit_qd::build_qd_orbit(&orbit, orbit.z_ref_dd.len()).expect("orbite qd");
        let wide = || qd::DeepOrbit { z: &zq.z, tiny: &zq.tiny, prec: zq.prec };
        let (table, cancel) = (wide().table(c_max), std::sync::atomic::AtomicBool::new(false));
        let frame = qd::Frame { orbit: wide(), table: Some(&table), iteration_max: iters, bailout: 25.0, cancel: &cancel };
        let mut scratch = rug::Float::new(2000);
        let mut same = 0;
        for dc in dcs.iter().step_by(37) {
            let (r, bound) = super::super::tracked_once(&orbit, None, *dc, ComplexDDExp::ZERO, limits, true);
            let part = |x: &DoubleDoubleExp| {
                let v = rug::Float::with_val(2000, x.mantissa.hi) + x.mantissa.lo;
                v >> (-x.exponent) as u32
            };
            let exact = rug::Complex::with_val(2000, (part(&dc.re), part(&dc.im)));
            let ((it, z, err), _) = qd::iterate(&frame, qd::CxQd::from_complex(&exact, &mut scratch));
            assert!(err < 1e30);
            if (bound as f64) < 1e-3 {
                assert_eq!(r.iteration, it);
                assert!((r.z_final - z).norm() <= 4.0 * (bound.max(err) as f64) + 1e-12 * z.norm());
                same += 1;
            }
        }
        assert!(same > 15, "{same} pixels jugés");
        let z = plain_orbit(&orbit.z_ref_dd);
        let z = DdOrbit { plain: &z, exact: &orbit.z_ref_dd };
        for epsilon in [DD_BLA_EPSILON, crate::fractal::bytecode::bla_dd::DD_FINE_EPSILON] {
            let table = DdTable::for_view(&orbit.z_ref_dd, c_max, epsilon, true);
            let DdTable::Quad(exp, _) = &table else { panic!("table à exposant étendu attendue") };
            // Tour AVX2 et version portable : mêmes bits.
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let [a, b] = deep::both_drives(z, exp, &dcs, &limits).map(|mut v| {
                    v.sort_by_key(|r| r.0);
                    v.iter().map(|r| (r.0, key(&r.1))).collect::<Vec<_>>()
                });
                assert_eq!(a, b);
            }
            let got = pass(z, Some(&table), &dcs, &limits, true, true);
            let (mut both, mut lost, mut counts) = (0, 0, std::collections::HashSet::new());
            for (dc, g) in dcs.iter().zip(&got).step_by(3) {
                let (r, bound) =
                    super::super::tracked_once(&orbit, None, *dc, ComplexDDExp::ZERO, limits, true);
                let bound = if r.iteration < iters { super::super::dd_escape_bound(bound, r.z_final) } else { bound };
                if bound < runaway && g.2 < runaway {
                    assert_eq!(r.iteration, g.0, "{epsilon:e}");
                    let tol = 4.0 * (bound.max(g.2) as f64) + 1e-12 * r.z_final.norm();
                    assert!((r.z_final - g.1).norm() <= tol, "{} ≠ {} (borne {bound:e})", r.z_final, g.1);
                    both += 1;
                    counts.insert(g.0);
                }
                lost += (bound < runaway && !(g.2 < runaway)) as usize;
            }
            eprintln!("{epsilon:e} : {both} communs, {lost} perdus, {} comptes", counts.len());
            assert!(both > 250 && lost * 50 <= both && counts.len() > 20, "{both} communs, {lost} perdus");
        }
    }

    /// Binaire baseline : la copie `avx2,fma` rend les bits du chemin sans
    /// aiguillage.
    #[cfg(all(target_arch = "x86_64", not(all(target_feature = "avx2", target_feature = "fma"))))]
    #[test]
    fn avx2_dd_lanes_match_baseline_lanes() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let (orbit, table, dcs) = scene(SPIRAL.0, SPIRAL.1, 1e100, 20000, 20, 10);
        let z = plain_orbit(&orbit.z_ref_dd);
        let sorted = |mut v: Vec<(usize, LaneResult)>| {
            v.sort_by_key(|r| r.0);
            v.iter().map(|r| (r.0, key(&r.1))).collect::<Vec<_>>()
        };
        for bla in [Some(&table), None] {
            let a = sorted(drive::<0>(&z, bla, &dcs, &AtomicUsize::new(0), 20000, 25.0, true));
            // SAFETY : `avx2` et `fma` détectés ci-dessus.
            let b = sorted(unsafe { drive_avx2(&z, bla, &dcs, &AtomicUsize::new(0), 20000, 25.0, true) });
            assert_eq!(a, b);
        }
    }
}
