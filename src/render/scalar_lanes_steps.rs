//! Pas ALGÉBRIQUES des étages en voies ([`scalar_lanes`](super)) : Magnet,
//! Alpha Mandelbrot, Mandelbulb. Chaque pas met à jour `(x, y)` et la borne
//! `e`, et renvoie `|z'|` par voie ; même propagation que les pas scalaires
//! `*_dd_step` de `scalar_reliability`, en unités `N::U`.

use super::{div, SinNum};
use crate::fractal::bytecode::direct_simd::V;

/// Pas Magnet vectoriel (cf. `magnet_dd_step` / `scalar_qd::magnet_qd_step`,
/// arrondis relatifs aux OPÉRANDES) : `n = z² + (k − 1)`, `q = 2z + (k − 2)`,
/// `z' = (n/q)²` avec UNE division (`1/|q|²`). `k` = la graine (Julia) ou le
/// pixel (Mandelbrot, erreur `e_k` additive dans `k − 1`, `k − 2`).
/// `E' = ∞` si `|q|` n'est pas séparé de 0 (le GMP décide la sortie au pôle).
#[inline(always)]
pub(super) fn magnet_step<N: SinNum<L>, const L: usize>(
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
    let one = N::from_hi(V::splat(1.0));
    let two = N::from_hi(V::splat(2.0));
    let (s1x, s2x) = (kx.sub(one), kx.sub(two));
    let nr = x.sqr().sub(y.sqr()).add(s1x);
    let ni = x.mul(*y).twice().add(*ky);
    let qr = x.twice().add(s2x);
    let qi = y.twice().add(*ky);
    let qq = qr.sqr().add(qi.sqr());
    let pr = nr.mul(qr).add(ni.mul(qi));
    let pi = ni.mul(qr).sub(nr.mul(qi));
    let iqq = div::<N, L>(one, qq);
    let rr = pr.mul(iqq);
    let ri = pi.mul(iqq);
    let nx = rr.sqr().sub(ri.sqr());
    let ny = rr.mul(ri).twice();
    let (xh, yh) = (x.hi(), y.hi());
    let (nrh, nih, qqh) = (nr.hi(), ni.hi(), qq.hi());
    let (s1h, s2h, kyh) = (s1x.hi(), s2x.hi(), ky.hi());
    let (rrh, rih) = (rr.hi(), ri.hi());
    let (nxh, nyh) = (nx.hi(), ny.hi());
    *x = nx;
    *y = ny;
    let mut norm = [0.0; L];
    for l in 0..L {
        let (zr, zi) = (xh.0[l], yh.0[l]);
        let z2 = zr * zr + zi * zi;
        let n_abs = (nrh.0[l] * nrh.0[l] + nih.0[l] * nih.0[l]).sqrt();
        let s1a = (s1h.0[l] * s1h.0[l] + kyh.0[l] * kyh.0[l]).sqrt();
        let s2a = (s2h.0[l] * s2h.0[l] + kyh.0[l] * kyh.0[l]).sqrt();
        let q_abs = qqh.0[l].sqrt();
        let (r0, r1) = (rrh.0[l], rih.0[l]);
        let r_abs = (r0 * r0 + r1 * r1).sqrt();
        let el = e[l];
        let rho_n = u * (3.0 * z2 + n_abs + s1a) + e_k[l];
        let rho_q = u * (2.0 * z2.sqrt() + q_abs + s2a) + e_k[l];
        let den = q_abs - 2.0 * el - rho_q;
        let (wr, wi) = (zr - r0, zi - r1);
        let w = (wr * wr + wi * wi).sqrt();
        let er = (el * (2.0 * w + el) + rho_n + r_abs * rho_q + 8.0 * u * r_abs * (2.0 * el + rho_q)) / den
            + 8.0 * u * r_abs;
        e[l] = if den > 1e-10 && qqh.0[l] >= 1e-20 {
            er * (2.0 * r_abs + er) + 2.0 * u * r_abs * r_abs
        } else {
            f64::INFINITY
        };
        let (h, v) = (nxh.0[l], nyh.0[l]);
        norm[l] = (h * h + v * v).sqrt();
    }
    norm
}

/// `(x + iy)²`.
#[inline(always)]
fn csqr<N: SinNum<L>, const L: usize>(x: N, y: N) -> (N, N)
where
    N::Scalar: Send + Sync + 'static,
{
    (x.sqr().sub_fast(y.sqr()), x.mul(y).scale(V::splat(2.0)))
}

/// `|x + iy|` des parties hautes (|z| < R ≪ 1e150 : pas de débordement).
#[inline(always)]
fn abs_hi<const L: usize>(x: V<L>, y: V<L>) -> [f64; L] {
    let mut r = [0.0; L];
    for l in 0..L {
        r[l] = (x.0[l] * x.0[l] + y.0[l] * y.0[l]).sqrt();
    }
    r
}

/// Pas Alpha Mandelbrot `s = z²`, `m = s + c`, `z' = s + m² + c`
/// (cf. `alpha_dd_step` : `Δs·(1 + 2m + Δm) + δ·(2m + Δm) + Δc`).
#[inline(always)]
pub(super) fn alpha_step<N: SinNum<L>, const L: usize>(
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
    let a = abs_hi(x.hi(), y.hi());
    let c_abs = abs_hi(kx.hi(), ky.hi());
    let (sx, sy) = csqr::<N, L>(*x, *y);
    let (mx, my) = (sx.add_fast(*kx), sy.add_fast(*ky));
    let (qx, qy) = csqr::<N, L>(mx, my);
    *x = sx.add_fast(qx).add_fast(*kx);
    *y = sy.add_fast(qy).add_fast(*ky);
    let (mxh, myh) = (mx.hi(), my.hi());
    let bm = abs_hi(mxh, myh);
    for l in 0..L {
        let (a, ca, bm, ec, el) = (a[l], c_abs[l], bm[l], e_k[l], e[l]);
        let es = el * (2.0 * a + el) + 2.0 * u * a * a;
        let dm = ec + u * (a * a + ca);
        let em = es + dm;
        let (pr, pi) = (1.0 + 2.0 * mxh.0[l], 2.0 * myh.0[l]);
        let f = (pr * pr + pi * pi).sqrt() + em;
        e[l] = es * f + dm * (2.0 * bm + em) + ec + 2.0 * u * (a * a + bm * bm + ca);
    }
    abs_hi(x.hi(), y.hi())
}

/// Pas Mandelbulb (puissance 8) `z' = z⁸ + c` (cf. `mandelbulb_dd_step`).
#[inline(always)]
pub(super) fn mandelbulb_step<N: SinNum<L>, const L: usize>(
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
    let a = abs_hi(x.hi(), y.hi());
    let c_abs = abs_hi(kx.hi(), ky.hi());
    let (sx, sy) = csqr::<N, L>(*x, *y);
    let (sx, sy) = csqr::<N, L>(sx, sy);
    let (sx, sy) = csqr::<N, L>(sx, sy);
    *x = sx.add_fast(*kx);
    *y = sy.add_fast(*ky);
    let n = abs_hi(x.hi(), y.hi());
    for l in 0..L {
        let (a, el) = (a[l], e[l]);
        let t = a + el;
        let t2 = t * t;
        let t7 = t2 * t2 * t2 * t;
        let a2 = a * a;
        let a8 = a2 * a2 * a2 * a2;
        e[l] = 8.0 * el * t7 + 16.0 * u * a8 + e_k[l] + u * (a8 + c_abs[l] + n[l]);
    }
    n
}
