//! Pas ALGÉBRIQUES des étages en voies ([`scalar_lanes`](super)) : Magnet,
//! Alpha Mandelbrot, Mandelbulb, Barnsley, Multibrot 2,5. Chaque pas met à jour `(x, y)` et la borne
//! `e`, et renvoie `|z'|` par voie ; même propagation que les pas scalaires
//! `*_dd_step` de `scalar_reliability`, en unités `N::U`.

use super::{div, exp_pm, sin_cos, Exit, SinNum, HYP_MAX_ARG};
use crate::render::scalar_newton::{Bound, NEWTON_POLE, NOVA_CONV, NOVA_POLE};
use crate::render::scalar_reliability::{E_MAX, MB_FLOOR, MB_SQRT_ERR};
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
    let v2 = V::splat(2.0);
    let (s1x, s2x) = (kx.sub_fast(one), kx.sub_fast(two));
    let nr = x.sqr().sub_fast(y.sqr()).add_fast(s1x);
    let ni = x.mul(*y).scale(v2).add_fast(*ky);
    let qr = x.scale(v2).add_fast(s2x);
    let qi = y.scale(v2).add_fast(*ky);
    let qq = qr.sqr().add_fast(qi.sqr());
    let pr = nr.mul(qr).add_fast(ni.mul(qi));
    let pi = ni.mul(qr).sub_fast(nr.mul(qi));
    let iqq = div::<N, L>(one, qq);
    let rr = pr.mul(iqq);
    let ri = pi.mul(iqq);
    let nx = rr.sqr().sub_fast(ri.sqr());
    let ny = rr.mul(ri).scale(v2);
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

/// Pas de Newton (`NOVA` faux : degré dans `kx`, pas de constante) ou de Nova
/// (degré 3, `+ k`) : `z' = z − (z^d − 1)/(d·z^(d−1)) + k`, avec UNE division
/// (`1/(d·|p|²)`, `p = z^(d−1)`). Borne et sorties : cf. `scalar_newton`, dont
/// les constantes sont majorées ici (sommes relatives aux OPÉRANDES : le `− 1`
/// du numérateur compte `(a^d + 1)·u/|q| ≤ u·(2a/d + |s|)`).
#[inline(always)]
pub(super) fn newton_step<N: SinNum<L>, const L: usize, const NOVA: bool>(
    x: &mut N,
    y: &mut N,
    kx: &N,
    ky: &N,
    e: &mut [f64; L],
    e_k: &[f64; L],
    exit: &mut [Exit; L],
) -> [f64; L]
where
    N::Scalar: Send + Sync + 'static,
{
    let u = N::U;
    let one = N::from_hi(V::splat(1.0));
    let d = if NOVA { 3 } else { kx.hi().0[0] as u32 };
    let df = N::from_hi(V::splat(d as f64));
    let mul = |a: (N, N), b: (N, N)| {
        (a.0.mul(b.0).sub_fast(a.1.mul(b.1)), a.0.mul(b.1).add_fast(a.1.mul(b.0)))
    };
    // p = z^(d−1), du bit de poids fort au bit de poids faible.
    let z = (*x, *y);
    let m = d - 1;
    let mut p = z;
    for bit in (0..31 - m.leading_zeros()).rev() {
        p = csqr::<N, L>(p.0, p.1);
        if m >> bit & 1 == 1 {
            p = mul(p, z);
        }
    }
    let zd = mul(p, z);
    let n = (zd.0.sub_fast(one), zd.1);
    let pp = p.0.sqr().add_fast(p.1.sqr());
    let inv = div::<N, L>(one, pp.mul(df));
    let (sx, sy) = mul(n, (p.0, p.1.neg()));
    let (sx, sy) = (sx.mul(inv), sy.mul(inv));
    let (tx, ty) = (x.sub_fast(sx), y.sub_fast(sy));
    let (nx, ny) = if NOVA { (tx.add_fast(*kx), ty.add_fast(*ky)) } else { (tx, ty) };
    let a = abs_hi(x.hi(), y.hi());
    let s = abs_hi(sx.hi(), sy.hi());
    let t = abs_hi(tx.hi(), ty.hi());
    let k_abs = abs_hi(kx.hi(), ky.hi());
    let norm = abs_hi(nx.hi(), ny.hi());
    // Convergence : signe de `G = |z' − z|² − ε²·max(1, |z'|²)`, formé en
    // pleine précision — en vue profonde `G` varie d'un pixel à l'autre bien
    // en dessous de l'arrondi f64 des deux modules.
    let (dx, dy) = (nx.sub(*x), ny.sub(*y));
    let diff2 = dx.sqr().add(dy.sqr());
    let n2 = nx.sqr().add_fast(ny.sqr());
    let eps = N::from_hi(V::splat(NOVA_CONV));
    let big: [bool; L] = std::array::from_fn(|l| n2.hi().0[l] >= 1.0);
    let lim2 = eps.sqr().mul(N::select(&big, n2, one));
    let (gap, diff2, lim2) = (diff2.sub(lim2).approx(), diff2.hi(), lim2.hi());
    let pph = pp.hi();
    let b = Bound::new(d, 4.0 * u);
    let pole = if NOVA { NOVA_POLE } else { NEWTON_POLE };
    for l in 0..L {
        let (a, s, el) = (a[l], s[l], e[l]);
        let q = d as f64 * pph.0[l].sqrt();
        let far = !(el * b.radius <= a);
        // (`q` est lu sur les parties hautes : arrondi f64 compris.)
        if far || !((q - pole).abs() > q * (b.pole_e * el / a + 1e-14)) {
            e[l] = f64::INFINITY;
            exit[l] = Exit::Unknown;
            continue;
        }
        if q < pole {
            exit[l] = Exit::Before;
            continue;
        }
        let rs = 16.0 * u * a + 2.0 * b.step * s;
        let prop = el * (b.d1 * (s + rs) * (1.0 + 1e-12) / a + b.second * el / (q * a * a));
        let (kl, ek) = if NOVA { (k_abs[l], e_k[l]) } else { (0.0, 0.0) };
        let en = (prop + rs + 2.0 * u * (a + s + t[l] + kl) + ek) * (1.0 + 1e-12);
        e[l] = en;
        if NOVA {
            // Erreur de G : 2|z' − z|·w + w² (w : erreur de z' − z), celle du
            // second membre, et les arrondis.
            let w = (el + en) * (1.0 + 1e-12) + 4.0 * u * (a + norm[l]);
            let (d2, l2) = (diff2.0[l], lim2.0[l]);
            let err = w * (2.0 * d2.sqrt() * (1.0 + 1e-12) + w)
                + 2.2 * NOVA_CONV * NOVA_CONV * en * (norm[l] + en)
                + 16.0 * u * (d2 + l2);
            if !(gap.0[l].abs() > err * (1.0 + 1e-12)) {
                exit[l] = Exit::Unknown;
            } else if gap.0[l] < 0.0 {
                exit[l] = Exit::After;
            }
        }
    }
    (*x, *y) = (nx, ny);
    norm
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

/// Pas Barnsley `z' = (z ∓ 1)·c`, borne linéarisée (cf. `barnsley_dd_step`) :
/// `E' = ∞` si le signe de `Re z` n'est pas déterminé ou au-delà de `E_MAX`.
#[inline(always)]
pub(super) fn barnsley_step<N: SinNum<L>, const L: usize>(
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
    let xh = x.hi();
    let mut one = [0.0; L];
    for l in 0..L {
        one[l] = if xh.0[l] >= 0.0 { -1.0 } else { 1.0 };
    }
    let wx = x.add_fast(N::from_hi(V(one)));
    let wy = *y;
    *x = wx.mul(*kx).sub_fast(wy.mul(*ky));
    *y = wx.mul(*ky).add_fast(wy.mul(*kx));
    let (wxh, wyh, kxh, kyh) = (wx.hi(), wy.hi(), kx.hi(), ky.hi());
    let k_abs = abs_hi(kxh, kyh);
    for l in 0..L {
        let w1 = wxh.0[l].abs() + wyh.0[l].abs();
        let k1 = kxh.0[l].abs() + kyh.0[l].abs();
        // `z ∓ 1` : arrondi relatif aux opérandes |z| et 1, propagé par |c|.
        let ew = u * (xh.0[l].abs() + 1.0);
        let e2 = k_abs[l] * (e[l] + ew) * (1.0 + 1e-12) + w1 * (e_k[l] + 4.0 * u * k1);
        let ok = xh.0[l].abs() > e[l] && e2 < E_MAX;
        e[l] = if ok { e2 } else { f64::INFINITY };
    }
    abs_hi(x.hi(), y.hi())
}

/// `√x` par voie, `x ≥ 0` : racine f64 puis pas de Newton à correction f64
/// (~52 bits chacun), un de moins que de composantes. `√0 = 0`.
#[inline(always)]
fn sqrt<N: SinNum<L>, const L: usize>(x: N) -> N
where
    N::Scalar: Send + Sync + 'static,
{
    let xh = x.hi();
    let (mut s0, mut half_inv) = ([0.0; L], [0.0; L]);
    for l in 0..L {
        let pos = xh.0[l] > 0.0;
        let r = (if pos { xh.0[l] } else { 1.0 }).sqrt();
        s0[l] = if pos { r } else { 0.0 };
        half_inv[l] = if pos { 0.5 / r } else { 0.0 };
    }
    let mut s = N::from_hi(V(s0));
    for _ in 1..N::WORDS {
        let r = x.sub(s.sqr());
        s = s.add(N::from_hi(r.approx() * V(half_inv)));
    }
    s
}

/// `z²·√z`, branche principale (cf. `csqrt_dd`, `multibrot_dd_pow`).
#[inline(always)]
pub(super) fn pow_five_halves<N: SinNum<L>, const L: usize>(x: N, y: N) -> (N, N)
where
    N::Scalar: Send + Sync + 'static,
{
    let half = V::splat(0.5);
    let r = sqrt::<N, L>(x.sqr().add_fast(y.sqr()));
    let t = sqrt::<N, L>(r.add_fast(x.abs()).scale(half));
    // z = 0 : t = 0, y = 0 — diviseur remplacé par 1.
    let th = t.hi();
    let mut t2 = t.scale(V::splat(2.0));
    for l in 0..L {
        if th.0[l] == 0.0 {
            t2.set_lane(l, N::scalar_one());
        }
    }
    let q = div::<N, L>(y, t2);
    let (xh, yh) = (x.hi(), y.hi());
    let (mut right, mut sign) = ([false; L], [1.0; L]);
    for l in 0..L {
        right[l] = xh.0[l] >= 0.0;
        sign[l] = if yh.0[l].is_sign_negative() { -1.0 } else { 1.0 };
    }
    let sx = N::select(&right, t, q.abs());
    let sy = N::select(&right, q, t.scale(V(sign)));
    let (zx, zy) = csqr::<N, L>(x, y);
    (sx.mul(zx).sub_fast(sy.mul(zy)), sx.mul(zy).add_fast(sy.mul(zx)))
}

/// Pas Multibrot `z' = z²·√z + c` (cf. `multibrot_dd_step`, k = 2).
#[inline(always)]
pub(super) fn multibrot_step<N: SinNum<L>, const L: usize>(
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
    let (xh, yh) = (x.hi(), y.hi());
    let a = abs_hi(xh, yh);
    let c_abs = abs_hi(kx.hi(), ky.hi());
    let (px, py) = pow_five_halves::<N, L>(*x, *y);
    let p_abs = abs_hi(px.hi(), py.hi());
    *x = px.add_fast(*kx);
    *y = py.add_fast(*ky);
    let rho = (MB_SQRT_ERR + 4.0 * 2.0 + 2.0) * u;
    for l in 0..L {
        // |ẑ| et parties hautes : ~2⁻⁵¹ relatif.
        let a = a[l] * (1.0 + 1e-14);
        let el = e[l];
        let t = a + el;
        let st = t.sqrt();
        let cut = yh.0[l].abs() * (1.0 - 1e-14) <= el && xh.0[l] < el + xh.0[l].abs() * 1e-14;
        let prop = if cut { 2.0 * (t * t) * st } else { 2.5 * el * t * st };
        let rnd = rho * (a * a) * a.sqrt() + u * (p_abs[l] + c_abs[l]) + e_k[l] + MB_FLOOR;
        e[l] = (prop + rnd) * (1.0 + 1e-12);
    }
    abs_hi(x.hi(), y.hi())
}

/// `z^d = exp(d·Log z)` par voie, `d > 0` non entier (coupure de `Log` :
/// l'axe réel négatif), et l'erreur relative en unités `N::U`
/// (`lane_any_power_matches_mpfr`). `Log z` = la valeur f64 `w₀` corrigée par
/// `u = z·e^(−w₀) − 1` (~2⁻⁵¹ : `u − u²/2 + u³/3` à 2⁻²⁰⁴ près).
/// Voie à 0 ou hors du domaine des fonctions : erreur infinie.
#[inline(always)]
pub(super) fn any_power<N: SinNum<L>, const L: usize>(x: N, y: N, d: f64) -> (N, N, [f64; L])
where
    N::Scalar: Send + Sync + 'static,
{
    let (xh, yh) = (x.hi(), y.hi());
    let (mut lm, mut th, mut rho) = ([0.0; L], [0.0; L], [f64::INFINITY; L]);
    for l in 0..L {
        let n2 = xh.0[l] * xh.0[l] + yh.0[l] * yh.0[l];
        if !(1e-280..1e280).contains(&n2) {
            continue;
        }
        let (a, t) = (0.5 * n2.ln(), yh.0[l].atan2(xh.0[l]));
        if a.abs() * d.max(1.0) >= HYP_MAX_ARG - 1.0 {
            continue;
        }
        (lm[l], th[l]) = (a, t);
        // e^±a : HYP_ERR sur (sh, ch), le double sur leur somme ; sin et cos.
        let f = |a: f64, t: f64| 2.0 * N::HYP_ERR * (1.0 + a) + 2.0 * N::SIN_ERR * (1.0 + t) + 4.0;
        let (a, t) = (a.abs(), t.abs());
        rho[l] = d * (f(a, t) + 4.0 * (1.0 + a + t)) + f(d * a, d * t);
    }
    let (w0, t0) = (N::from_hi(V(lm)), N::from_hi(V(th)));
    let half = V::splat(0.5);
    let third = N::from_hi(V::splat(1.0 / 3.0));
    let dv = N::from_hi(V::splat(d));
    let (mut wr, mut wi) = (w0.neg(), t0.neg());
    // Deux exponentielles complexes, e^(−w₀) puis z^d : en boucle, pour que
    // leur corps (énorme en qd) ne soit compilé qu'une fois.
    for last in [false, true] {
        let (p, _) = exp_pm::<N, L>(wr);
        let (s, c, _) = sin_cos::<N, L>(wi);
        let (re, im) = (p.mul(c), p.mul(s));
        if last {
            (wr, wi) = (re, im);
            break;
        }
        // u = z·e^(−w₀) − 1.
        let ur = x.mul(re).sub_fast(y.mul(im)).sub(N::from_hi(V::splat(1.0)));
        let ui = y.mul(re).add_fast(x.mul(im));
        let u2r = ur.sqr().sub_fast(ui.sqr());
        let u2i = ur.mul(ui).scale(V::splat(2.0));
        let u3r = u2r.mul(ur).sub_fast(u2i.mul(ui)).mul(third);
        let u3i = u2r.mul(ui).add_fast(u2i.mul(ur)).mul(third);
        wr = w0.add(ur.sub(u2r.scale(half)).add(u3r)).mul(dv);
        wi = t0.add(ui.sub(u2i.scale(half)).add(u3i)).mul(dv);
    }
    (wr, wi, rho)
}

/// Pas Multibrot `z' = z^d + c`, `d > 0` non entier quelconque : même
/// propagation que `scalar_reliability::multibrot_any_dd_step`.
#[inline(always)]
pub(super) fn any_power_step<N: SinNum<L>, const L: usize>(
    x: &mut N,
    y: &mut N,
    kx: &N,
    ky: &N,
    e: &mut [f64; L],
    e_k: &[f64; L],
    d: f64,
) -> [f64; L]
where
    N::Scalar: Send + Sync + 'static,
{
    let u = N::U;
    let (xh, yh) = (x.hi(), y.hi());
    let a = abs_hi(xh, yh);
    let c_abs = abs_hi(kx.hi(), ky.hi());
    let (px, py, rho) = any_power::<N, L>(*x, *y, d);
    let zero: [bool; L] = std::array::from_fn(|l| xh.0[l] == 0.0 && yh.0[l] == 0.0);
    let z0 = N::from_hi(V::splat(0.0));
    let (px, py) = (N::select(&zero, z0, px), N::select(&zero, z0, py));
    let p_abs = abs_hi(px.hi(), py.hi());
    *x = px.add_fast(*kx);
    *y = py.add_fast(*ky);
    for l in 0..L {
        let el = e[l];
        let up = a[l] * (1.0 + 1e-14);
        let cut = yh.0[l].abs() * (1.0 - 1e-14) <= el && xh.0[l] < el + xh.0[l].abs() * 1e-14;
        let prop = if cut {
            2.0 * (up + el).powf(d)
        } else if d < 1.0 {
            el * d * (a[l] * (1.0 - 1e-13) - el).max(0.0).powf(d - 1.0)
        } else {
            el * d * (up + el).powf(d - 1.0)
        };
        let rnd = if zero[l] { 0.0 } else { rho[l] * u * p_abs[l] };
        e[l] = (prop + rnd + u * (p_abs[l] + c_abs[l]) + e_k[l] + MB_FLOOR) * (1.0 + 1e-9);
    }
    abs_hi(x.hi(), y.hi())
}
