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
            for (k, nodes) in t.levels.iter().enumerate() {
                for (j, node) in nodes.iter().enumerate().step_by(1 + nodes.len() / 40) {
                    if node.r == 0.0 {
                        continue;
                    }
                    let m = 1 + (j << (k + N::FIRST));
                    let turn = Complex64::from_polar(1.0, (j * 7 + k) as f64);
                    let size = (0.99 * node.r / t.up).min(1e-3);
                    let (d, dc) = (turn * size, turn * turn * (0.99 * c_max));
                    let (p, q) = node.bend(d * t.up, dc * t.up);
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
    let wide = t.levels[0].iter().filter(|n| n.r / t.up > 1e-11).count();
    assert!(wide * 3 > t.levels[0].len(), "{wide} / {}", t.levels[0].len());
}
