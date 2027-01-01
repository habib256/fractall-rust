use super::*;

/// Orbite de `c`, en quad-double.
fn orbit(c: (f64, f64), n: usize) -> Vec<ComplexQd> {
    let c = ComplexQd { re: Qd::from_f64(c.0), im: Qd::from_f64(c.1) };
    let mut z = vec![ComplexQd::ZERO];
    for i in 1..n {
        z.push(z[i - 1].mul(z[i - 1]).add(c));
    }
    let bounded = z.iter().take_while(|z| z.hi().norm() < 4.0).count();
    z.truncate(bounded);
    z
}

fn qd(z: Complex64) -> ComplexQd {
    ComplexQd { re: Qd::from_f64(z.re), im: Qd::from_f64(z.im) }
}

/// Chaque nœud, au bord de son rayon, rend `l` pas exacts à `l·ε` près
/// (relativement à `|A·δ| + |B·c|`, ce que compte le traqueur).
fn check<N: Coef>(from: impl Fn(ComplexQd) -> N + Sync, to: impl Fn(N) -> ComplexQd, epsilon: f64, rounding: f64) {
    let mut jumped = 0u64;
    let mut worst = 0.0f64;
    // Intérieur presque neutre, bord chaotique, spirale.
    for (c, n) in [((-0.7499, 0.001), 3000), ((-1.543689, 0.0), 1200), ((-0.743643887, 0.131825904), 2500)] {
        let z = orbit(c, n);
        let n = z.len();
        for c_max in [1e-9, 3e-20, 1e-60, 1e-200] {
            let t = QuadTable::build(n, |i| from(z[i].mul_pow2(2.0)), c_max, epsilon).unwrap();
            for (k, nodes) in t.steps.levels.iter().enumerate() {
                for (j, node) in nodes.iter().enumerate().step_by(1 + nodes.len() / 40) {
                    if node.r == 0.0 {
                        continue;
                    }
                    let m = 1 + (j << (k + N::FIRST));
                    let turn = Complex64::from_polar(1.0, (j * 7 + k) as f64);
                    let size = (0.99 * node.r / t.up).min(1e-3);
                    let (d, dc) = (turn * size, turn * turn * (0.99 * c_max));
                    let (p, q, _) = node.bend_high(d * t.up, dc * t.up, size * t.up, 0.0);
                    let (a, b) = (to(node.a).add(qd(p)).mul(qd(d)), to(node.b).add(qd(q)).mul(qd(dc)));
                    let got = a.add(b);
                    let mut want = qd(d);
                    for z in &z[m..m + node.l as usize] {
                        want = z.mul_pow2(2.0).add(want).mul(want).add(qd(dc));
                    }
                    let gap = want.add(got.mul_pow2(-1.0)).hi().norm() / (a.hi().norm() + b.hi().norm());
                    let allowed = node.l as f64 * epsilon + rounding;
                    worst = worst.max(gap / allowed);
                    assert!(gap <= allowed, "c={c:?} |c|≤{c_max:e} l={} : {gap:e} > {allowed:e}", node.l);
                    jumped += node.l as u64;
                }
            }
        }
    }
    println!("pas sautés {jumped}, pire erreur {worst:.3} de la borne");
    assert!(jumped > 50_000, "{jumped}");
}

/// Troncature et arrondi des nœuds, dans les trois arithmétiques.
#[test]
fn jumps_match_direct_steps_within_the_tracked_error() {
    let dd = |q: Qd| Dd { hi: q.0[0], lo: q.0[1] };
    let up = |d: Dd| Qd([d.hi, d.lo, 0.0, 0.0]);
    // Arrondi : ce que chaque traqueur ajoute par saut.
    use crate::fractal::bytecode::reliability::{GAMMA, GAMMA_DD};
    check(|z| z.hi(), qd, 2f64.powi(-53), 2.0 * GAMMA);
    let (to_dd, from_dd) = (
        |z: ComplexQd| Cdd { re: dd(z.re), im: dd(z.im) },
        |z: Cdd| ComplexQd { re: up(z.re), im: up(z.im) },
    );
    check(to_dd, from_dd, 2f64.powi(-80), 2.0 * GAMMA_DD);
    check(to_dd, from_dd, 2f64.powi(-112), 2.0 * GAMMA_DD);
    check(|z| z, |z| z, 2f64.powi(-136), 2f64.powi(-149));
}

/// Des termes du second ordre viennent des rayons bien plus grands que `ε·|Z|`.
#[test]
fn radii_exceed_the_linear_ones() {
    let z = orbit((-0.743643887, 0.131825904), 2500);
    let t = QuadTable::build(z.len(), |i| z[i].hi() * 2.0, 1e-40, 2f64.powi(-53)).unwrap();
    let wide = t.steps.levels[0].iter().filter(|n| n.r / t.up > 1e-11).count();
    assert!(wide * 3 > t.steps.levels[0].len(), "{wide} / {}", t.steps.levels[0].len());
}

/// Les degrés 3 à 5 élargissent les rayons du second ordre, sans en réduire.
#[test]
fn higher_orders_widen_the_radii() {
    let z = orbit((-0.743643887, 0.131825904), 2500);
    let table = |high| QuadTable::build_to(z.len(), |i| z[i].hi() * 2.0, 1e-40, 2f64.powi(-53), high).unwrap();
    let (low, high) = (table(false), table(true));
    let radii = |t: &QuadTable<Complex64>, k: usize| -> Vec<f64> { t.steps.levels[k].iter().map(|n| n.r).collect() };
    for k in 0..4 {
        let (a, b) = (radii(&low, k), radii(&high, k));
        assert!(a.iter().zip(&b).all(|(a, b)| b >= a), "niveau {k}");
        let wide = a.iter().zip(&b).filter(|(a, b)| **b > 30.0 * **a).count();
        assert!(wide * 2 > a.len(), "niveau {k} : {wide} / {}", a.len());
    }
}

/// Coefficients à exposant étendu (f64 et dd) contre les pas exacts en GMP : même
/// marge que ci-dessus, de part et d'autre de 2⁻¹⁰²².
#[test]
fn extended_jumps_match_direct_steps_within_the_tracked_error() {
    use crate::fractal::bytecode::bla_quad_exp::{Cx, CxDd, FineDd, QuadTableExp};
    use crate::fractal::bytecode::reliability::{GAMMA, GAMMA_DD};
    use crate::fractal::perturbation::dd::{ComplexDDExp, DoubleDoubleExp};
    use crate::fractal::perturbation::types::{ComplexExp, FloatExp};
    use rug::{Complex, Float};
    const P: u32 = 400;
    let fexp = |x: &Float| {
        let (m, e) = x.to_f64_exp();
        FloatExp::new(m, e)
    };
    let big = |z: Cx| Complex::with_val(P, (z.m.re, z.m.im)) << z.e.max(-1_000_000);
    let big_dd = |z: CxDd| {
        let part = |d: Dd| Float::with_val(P, d.hi) + d.lo;
        Complex::with_val(P, (part(z.re), part(z.im))) << z.e.max(-1_000_000)
    };
    let mut jumped = [0u64; 2];
    for (c, n) in [((-0.7499, 0.001), 3000), ((-1.543689, 0.0), 1200), ((-0.743643887, 0.131825904), 2500)] {
        let exact: Vec<Complex> = {
            let c = Complex::with_val(P, c);
            let mut z = vec![Complex::new(P)];
            for i in 1..n {
                z.push(Complex::with_val(P, z[i - 1].square_ref()) + &c);
            }
            let bounded = z.iter().take_while(|z| Complex::with_val(53, *z).abs().real().to_f64() < 4.0).count();
            z.truncate(bounded);
            z
        };
        let low: Vec<ComplexExp> =
            exact.iter().map(|z| ComplexExp { re: fexp(z.real()), im: fexp(z.imag()) }).collect();
        let high: Vec<ComplexDDExp> = exact
            .iter()
            .map(|z| ComplexDDExp { re: DoubleDoubleExp::from_gmp(z.real()), im: DoubleDoubleExp::from_gmp(z.imag()) })
            .collect();
        for exp in [-700, -1020, -5000] {
            let c_max = FloatExp::new(0.7, exp);
            let mut check = |kind: usize, m: usize, l: u32, d: &Complex, dc: &Complex, got: Complex, size: Float, allowed: f64| {
                let mut want = d.clone();
                for z in &exact[m..m + l as usize] {
                    let slope = Complex::with_val(P, z * 2u32) + &want;
                    want = slope * want + dc;
                }
                let gap = (Complex::with_val(P, &want - &got).abs().real().clone() / size).to_f64();
                assert!(gap <= allowed, "c={c:?} 2^{exp} type {kind} l={l} : {gap:e} > {allowed:e}");
                jumped[kind] += l as u64;
            };
            let f = QuadTableExp::<()>::build(&low, c_max, 2f64.powi(-53));
            let t = QuadTableExp::<FineDd>::build(&high, c_max, 2f64.powi(-80));
            for m in (1..exact.len()).step_by(32) {
                let turn = Complex64::from_polar(1.0, m as f64);
                let dc = Cx::new(turn * turn * 0.69, exp);
                // Du plus long saut au plus court, au bord du rayon.
                for k in [2, 40, 200, 400, 690] {
                    let d = Cx::new(turn, -k);
                    let size = FloatExp::new(d.m.norm_sqr(), 2 * d.e);
                    if let Some(node) = f.lookup(m, size) {
                        let (a, b, e) = node.apply(d, dc);
                        let got = big(Cx { m: a + b, e });
                        let size = Float::with_val(P, a.norm() + b.norm()) << e;
                        check(0, m, node.l, &big(d), &big(dc), got, size, node.l as f64 * f.epsilon + 2.0 * GAMMA);
                    }
                    if let Some(node) = t.lookup(m, size) {
                        let wide = |x: Cx| CxDd { re: Dd::from_f64(x.m.re), im: Dd::from_f64(x.m.im), e: x.e };
                        let (next, moved) = if t.high {
                            let (next, moved, _) = node.apply_high(wide(d), wide(dc), FloatExp::zero());
                            (next, moved)
                        } else {
                            node.apply_dd(wide(d), wide(dc))
                        };
                        let size = Float::with_val(P, moved.mantissa) << moved.exponent;
                        check(1, m, node.l, &big(d), &big(dc), big_dd(next), size, node.l as f64 * t.epsilon + 2.0 * GAMMA_DD);
                    }
                }
            }
        }
    }
    println!("pas sautés : {jumped:?}");
    assert!(jumped.iter().all(|&j| j > 20_000), "{jumped:?}");
}
