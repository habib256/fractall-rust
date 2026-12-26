//! Cartes hors bytecode en virgule fixe : Barnsley et Multibrot demi-entier
//! (2026-12-26). Mêmes nombres, même file et même descente que les phases
//! polynomiales ; seul le pas change.

use super::{add_step, step_ulps, Lanes, Row, Work, B, LANES};
use num_complex::Complex64;

/// Sous ce module, `1/z` sortirait de la virgule fixe : orbite refusée.
const TINY: f64 = 1.0 / (1u64 << 24) as f64;
/// Chiffres au plus du noyau court, seul à porter la racine.
pub(super) const MID: usize = 72;
/// Nombres de travail de [`half_power_step`], gardés d'un pas à l'autre.
pub(super) const SCRATCH: usize = 8;
/// Chiffres lus par [`value`].
const READ: usize = 6;
/// Ce que [`value`] ignore : ≤ 2⁻¹⁴⁰·1,01.
const UNREAD: f64 = 1.0 / (1u128 << 100) as f64 / (1u64 << 39) as f64;

/// Valeur f64 (erreur relative ~2⁻⁵⁰, plus [`UNREAD`]) : `head` ne donne
/// qu'une précision absolue de 2⁻⁵⁶.
#[inline(always)]
fn value<const N: usize, V: Lanes>(a: &[V; N]) -> [f64; LANES] {
    let mut r = [0.0; LANES];
    // Du plus petit au plus grand : les sommes partielles restent exactes à
    // l'arrondi de la valeur près.
    for i in N.saturating_sub(READ)..N {
        let d = a[i].store();
        for l in 0..LANES {
            r[l] = r[l] / (1u64 << B) as f64 + d[l] as f64;
        }
    }
    r
}

/// Un pas `(z ∓ 1)·c`, signe de `Re z`. L'erreur `e` (unités de `2^−28(n−1)`)
/// croît d'exactement `|c|` ; signe indéterminé : orbite refusée, sauf un départ
/// EXACTEMENT sur l'axe (`on_axis`, premier pas seulement : `Re z = 0 ≥ 0`).
#[inline(always)]
pub(super) fn barnsley_step<const N: usize, V: Lanes>(
    x: &mut [V; N],
    y: &mut [V; N],
    c: (&[V; N], &[V; N]),
    c_abs: &[f64; LANES],
    e: &mut [f64; LANES],
    on_axis: &mut [bool; LANES],
    unit: f64,
    lo: usize,
) {
    let (xv, yv) = (value(x), value(y));
    let local = step_ulps(N - lo);
    let mut shift: Row = [0; LANES];
    for l in 0..LANES {
        let sure = xv[l].abs() > (e[l] * unit) * (1.0 + 1e-9) + UNREAD || on_axis[l];
        shift[l] = if xv[l] >= 0.0 { -1 } else { 1 };
        let w = (xv[l].abs() - 1.0).hypot(yv[l]) + 1e-12;
        let grown = e[l] * (c_abs[l] + 2.0 * unit) + 2.0 * w + local;
        // (Voie libre : z = 0, valeur sans objet.)
        e[l] = if sure || (xv[l] == 0.0 && c_abs[l] == 0.0) { grown } else { f64::INFINITY };
    }
    *on_axis = [false; LANES];
    x[N - 1] = x[N - 1].add(V::load(&shift));
    V::mul_call(x, y, c.0, c.1, lo);
}

/// `h` : trois chiffres de tête d'une valeur f64, |v| < 2³⁰.
fn split(v: f64) -> [i64; 3] {
    let b = (1u64 << B) as f64;
    let p = v.round();
    let q = ((v - p) * b).round();
    let r = (((v - p) * b - q) * b).round();
    [r as i64, q as i64, p as i64]
}

/// Un pas `z^k·√z + c`, branche principale.
///
/// Racine par Newton sur `h ≈ 1/(2√z)` (`h ← h + h·(½ − 2zh²)`), graine f64,
/// précision doublée à chaque tour ; puis `s₀ = z·2h` sur la moitié des
/// chiffres et une correction `√z ≈ s₀ + h·r`, `r = z − s₀²` exact. L'erreur
/// de la racine n'est pas supposée : avec `s₀ = √z(1 + η)` et `2h√z = 1 + δ`,
/// elle vaut `r/(2√z)·(η/2 + δ)`, et `η`, `δ` se lisent sur `r` et sur la
/// troncature de `s₀`.
///
/// Propagation : cf. `render::scalar_reliability::multibrot_half_f64` (dérivée
/// exacte ; disque touchant la coupure de `√` : refusé, sauf un départ
/// EXACTEMENT dessus — `on_axis`, premier pas seulement, racine `+i√|x|`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn half_power_step<const N: usize, V: Lanes>(
    k: u32,
    x: &mut [V; N],
    y: &mut [V; N],
    c: (&[V; N], &[V; N]),
    e: &mut [f64; LANES],
    on_axis: &mut [bool; LANES],
    unit: f64,
    lo: usize,
    work: &mut Work<V::Half, N>,
    [hx, hy, qx, qy, tx, ty, sx, sy]: &mut [[V; N]; SCRATCH],
) {
    let n = N - lo;
    let nil = V::load(&[0; LANES]);
    // Seuls les chiffres `lo..` comptent.
    for i in lo..N {
        (hx[i], hy[i]) = (nil, nil);
    }
    let half = V::load(&[1 << (B - 1); LANES]);
    let (xv, yv) = (value(x), value(y));
    let mut a = [0.0f64; LANES];
    let mut ok = [true; LANES];
    let mut seeds = [[[0i64; LANES]; 3]; 2];
    for l in 0..LANES {
        a[l] = xv[l].hypot(yv[l]);
        ok[l] = a[l] >= TINY;
        let h = if ok[l] {
            let s = crate::fractal::iterations::csqrt_principal(Complex64::new(xv[l], yv[l]));
            s.conj() / (2.0 * a[l])
        } else {
            Complex64::new(0.5, 0.0)
        };
        for (seed, v) in seeds.iter_mut().zip([h.re, h.im]) {
            let s = split(v);
            for i in 0..3 {
                seed[i][l] = s[i];
            }
        }
    }
    for i in 0..3 {
        (hx[N - 3 + i], hy[N - 3 + i]) = (V::load(&seeds[0][i]), V::load(&seeds[1][i]));
    }
    let bits = B as f64 * (n - 1) as f64;
    // Bits justes de `h` ; la correction finale les double encore.
    let mut good = 47.0;
    let mut digits = 4.min(n);
    while 2.0 * good < bits + 6.0 {
        good = 2.0 * good - 2.0;
        digits = (((good + 20.0) / B as f64) as usize + 2).min(n);
        let l = N - digits;
        for i in l..N {
            (qx[i], qy[i]) = (hx[i], hy[i]);
        }
        V::sqr_call(qx, qy, l, work);
        V::mul_call(qx, qy, x, y, l);
        for i in l..N {
            (qx[i], qy[i]) = (nil.sub(qx[i].add(qx[i])), nil.sub(qy[i].add(qy[i])));
        }
        qx[N - 2] = qx[N - 2].add(half);
        V::mul_call(qx, qy, hx, hy, l);
        add_step(hx, qx, l);
        add_step(hy, qy, l);
    }
    let l = N - digits;
    for i in lo..N {
        (sx[i], sy[i]) = if i < l { (nil, nil) } else { (x[i], y[i]) };
        (tx[i], ty[i]) = (hx[i].add(hx[i]), hy[i].add(hy[i]));
    }
    V::mul_call(sx, sy, tx, ty, l);
    let (rx, ry) = (qx, qy);
    rx[lo..].copy_from_slice(&sx[lo..]);
    ry[lo..].copy_from_slice(&sy[lo..]);
    V::sqr_call(rx, ry, lo, work);
    for i in lo..N {
        (rx[i], ry[i]) = (nil.sub(rx[i]), nil.sub(ry[i]));
    }
    add_step(rx, x, lo);
    add_step(ry, y, lo);
    // |r| en unités de 2^−bits/2 : `r²` est à l'échelle d'une unité.
    let mut rn = [0.0f64; LANES];
    let mut weight = 2f64.powi(-((bits / 2.0) as i32));
    for i in lo..N {
        let (p, q) = (rx[i].store(), ry[i].store());
        for l in 0..LANES {
            rn[l] += weight * (p[l].abs() + q[l].abs()) as f64;
        }
        weight *= (1u64 << B) as f64;
    }
    V::mul_call(rx, ry, hx, hy, lo);
    add_step(sx, rx, lo);
    add_step(sy, ry, lo);
    // z^k, puis z^k·√z, puis c.
    tx[lo..].copy_from_slice(&x[lo..]);
    ty[lo..].copy_from_slice(&y[lo..]);
    V::sqr_call(x, y, lo, work);
    for _ in 2..k {
        V::mul_call(x, y, tx, ty, lo);
    }
    V::mul_call(x, y, sx, sy, lo);
    add_step(x, c.0, lo);
    add_step(y, c.1, lo);

    let local = step_ulps(n);
    let half_scale = 2f64.powi((bits / 2.0) as i32 - (B as usize * (digits - 1)) as i32);
    for l in 0..LANES {
        let (a, err) = (a[l] * (1.0 + 1e-14) + UNREAD, e[l] * unit);
        if xv[l] == 0.0 && yv[l] == 0.0 && c.0[N - 1].store()[l] == 0 && e[l] == 0.0 {
            continue; // voie libre
        }
        let cut = !on_axis[l] && yv[l].abs() <= err + UNREAD && xv[l] < err + UNREAD;
        let root = a.sqrt();
        // η et δ − η, à l'échelle 2^−bits/2.
        let eta = 0.51 * rn[l] / a;
        let tau = 2.0 * step_ulps(digits) * half_scale / root;
        let small = 2f64.powi(-((bits / 2.0) as i32)) * (eta + tau) < 0.01;
        if !ok[l] || cut || !small {
            e[l] = f64::INFINITY;
            continue;
        }
        let e_root = rn[l] / (2.0 * root) * (1.6 * eta + 1.1 * tau) + local * (1.0 + 0.6 / root);
        let (mut e_pow, mut pow) = (local, a * a);
        for _ in 2..k {
            e_pow = e_pow * a + local;
            pow *= a;
        }
        let t = a + err;
        let spread = (k as f64 + 0.5) * t.powi(k as i32 - 1) * t.sqrt();
        e[l] = (e[l] * spread + e_pow * (root + e_root * unit) + pow * e_root + 2.0 * local) * (1.0 + 1e-12);
    }
    *on_axis = [false; LANES];
}
