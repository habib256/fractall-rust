//! Fin en f64 des orbites calmées des étages en voies.

use num_complex::Complex64;

use super::{lanes_par, LaneKind, SinNum};
use crate::fractal::FractalParams;
use crate::render::scalar_batch as batch;

/// Orbite suspendue après `it` pas : état complet et borne.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mid<S> {
    pub(super) it: u32,
    pub(super) x: S,
    pub(super) y: S,
    pub(super) e: f64,
}

/// Orbites à mener : un point par pixel.
#[derive(Clone, Copy)]
pub(super) struct Orbits<'a, S> {
    pub(super) points: &'a [(S, S)],
    /// État d'où reprendre chacune (vide : du début).
    pub(super) mids: &'a [Mid<S>],
    /// Pas avant lequel ne pas suspendre chacune (vide : aucun).
    pub(super) until: &'a [u32],
    /// Suspendre celles dont la borne ne croît plus ([`CALM`]).
    pub(super) pause: bool,
}

/// Une orbite est calme si sa borne n'a pas crû de plus de `CALM_GROWTH` en `CALM`
/// pas : le transitoire chaotique qui exigeait l'étage est passé.
pub(super) const CALM: u32 = 64;
pub(super) const CALM_GROWTH: f64 = 16.0;

/// Orbites finies et suspendues, avec leur indice.
pub(super) type Driven<S> = (Vec<(usize, (u32, Complex64, bool))>, Vec<(usize, Mid<S>)>);

/// [`lanes_par`], les orbites calmées étant finies en f64 tracé.
///
/// Beaucoup de pixels bornés n'exigent la précision de l'étage que pendant un
/// transitoire chaotique ; ils gagnent ensuite un cycle, où l'erreur ne croît plus.
/// La boucle f64 reprend alors leur état et leur borne (arrondi du passage compris) :
/// un pixel qu'elle garantit borné l'est par la même borne, sans rupture. Les autres
/// reprennent à l'étage là où ils s'étaient arrêtés — ceux qui s'évadent aussi : leur
/// `z` final colore l'image, il garde la précision de l'étage.
///
/// `lost` : pas où un étage plus court a perdu chaque orbite — inutile d'essayer
/// avant (vide : essayer dès qu'elle est calme).
pub(crate) fn lanes_settled<N, NF, const L: usize>(
    params: &FractalParams,
    kind: LaneKind,
    points: &[(N::Scalar, N::Scalar)],
    other: (N::Scalar, N::Scalar),
    julia: bool,
    lost: &[u32],
) -> Vec<(u32, Complex64, bool)>
where
    N: SinNum<L>,
    NF: SinNum<L, Scalar = N::Scalar>,
    N::Scalar: Send + Sync + 'static,
{
    run::<N, NF, L>(params, kind, points, other, (julia, settle_enabled()), lost).0
}

/// Résultats, et nombre d'orbites finies en f64.
fn run<N, NF, const L: usize>(
    params: &FractalParams,
    kind: LaneKind,
    points: &[(N::Scalar, N::Scalar)],
    other: (N::Scalar, N::Scalar),
    (julia, on): (bool, bool),
    lost: &[u32],
) -> (Vec<(u32, Complex64, bool)>, usize)
where
    N: SinNum<L>,
    NF: SinNum<L, Scalar = N::Scalar>,
    N::Scalar: Send + Sync + 'static,
{
    let (n, r) = (params.iteration_max, params.bailout);
    let pause = on && batch::resumable(params);
    let mut finished = 0;
    let mut out = vec![(0u32, Complex64::new(0.0, 0.0), false); points.len()];
    let hi = |s: N::Scalar| N::splat(s).approx().0[0];
    let (mut left, mut left_points, mut mids): (Vec<usize>, Vec<_>, Vec<Mid<N::Scalar>>) = Default::default();
    let mut until = lost.to_vec();
    for round in 0.. {
        let pause = pause && round < ROUNDS;
        let first = round == 0;
        let work = Orbits { points: if first { points } else { &left_points }, mids: &mids, until: &until, pause };
        let mut ends = vec![(0u32, Complex64::new(0.0, 0.0), false); work.points.len()];
        let paused = lanes_par::<N, NF, L>(kind, work, other, julia, n, r, &mut ends);
        let index = |k: usize| if first { k } else { left[k] };
        for (k, end) in ends.into_iter().enumerate() {
            out[index(k)] = end;
        }
        let states: Vec<batch::Resume> = paused
            .iter()
            .map(|(k, m)| {
                let (z, p) = (Complex64::new(hi(m.x), hi(m.y)), points[index(*k)]);
                let e = (m.e + 4.0 * f64::EPSILON * (z.re.abs() + z.im.abs())) * (1.0 + 1e-12);
                batch::Resume { point: Complex64::new(hi(p.0), hi(p.1)), it: m.it, z, e }
            })
            .collect();
        let mut again = Vec::new();
        for (&(k, m), end) in paused.iter().zip(batch::resume(params, &states)) {
            if end.2 || end.0 < n {
                again.push((index(k), m, end.0));
            } else {
                out[index(k)] = (end.0, end.1, true);
                finished += 1;
            }
        }
        if again.is_empty() {
            break;
        }
        left = again.iter().map(|a| a.0).collect();
        left_points = left.iter().map(|&i| points[i]).collect();
        mids = again.iter().map(|a| a.1).collect();
        until = again.iter().map(|a| a.2).collect();
    }
    (out, finished)
}

/// Essais de fin en f64 par orbite.
const ROUNDS: u32 = 12;

/// `FRACTALL_SCALAR_SETTLE=0` : chaque orbite finie dans l'étage qui l'a commencée
/// (mêmes comptes). Lu une fois.
fn settle_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FRACTALL_SCALAR_SETTLE").map_or(true, |v| v != "0"))
}

/// `FRACTALL_SCALAR_TD=0` : pas d'étage triple-double, les pixels que le dd
/// ne détermine pas vont droit au qd (A/B). Lu une fois.
pub(super) fn td_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FRACTALL_SCALAR_TD").map_or(true, |v| v != "0"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::bytecode::direct_simd::{Td, TdV, TP_FMA};
    use crate::fractal::{default_params_for_type, FractalType};

    /// Finir une orbite calmée en f64 ne change aucun compte garanti et n'en perd aucun.
    #[test]
    fn settled_orbits_keep_every_certified_count() {
        use FractalType as T;
        let views = [
            (T::MagnetMandelbrot, 1.3, 1.1, 1.2),
            (T::MandelbrotSin, 1.0, 0.2, 0.9),
            (T::Multibrot, -0.5, 0.5, 0.8),
        ];
        let mut ended = 0;
        for (ft, cx, cy, span) in views {
            let mut p = default_params_for_type(ft, 64, 64);
            p.iteration_max = 3000;
            let (kind, julia, other) = super::super::kind_for(&p).unwrap();
            let td = Td::from_f64;
            let points: Vec<_> = (0..41 * 41)
                .map(|i| {
                    let at = |k: i32| span * (f64::from(k) / 41.0 - 0.5);
                    (td(cx + at(i % 41)), td(cy + at(i / 41)))
                })
                .collect();
            let go = |on| {
                let other = (td(other.re), td(other.im));
                run::<TdV<8>, TdV<8, TP_FMA>, 8>(&p, kind, &points, other, (julia, on), &[])
            };
            let ((plain, none), (fast, some)) = (go(false), go(true));
            assert_eq!(none, 0);
            ended += some;
            println!("{ft:?} : {some} orbites finies en f64");
            for (a, b) in plain.iter().zip(&fast) {
                assert!(!a.2 || (b.2 && a.0 == b.0), "{ft:?} : {a:?} {b:?}");
                assert!(!a.2 || a.0 == 3000 || a.1 == b.1, "{ft:?} : {a:?} {b:?}");
            }
            let capped = plain.iter().filter(|r| r.0 == 3000).count();
            assert!(capped > 20 && capped < points.len(), "{ft:?} : vue sans structure ({capped})");
        }
        assert!(ended > 100, "{ended}");
    }

    /// Un pixel abandonné en cours de f64 doit pouvoir y être refait en entier : le
    /// type a un noyau par voies (Newton n'en a pas, et plantait sur son pixel central).
    #[test]
    fn provisional_counts_need_a_batch_kernel() {
        for ft in (1..=33).filter_map(FractalType::from_id) {
            let p = default_params_for_type(ft, 41, 25);
            let provisional = crate::render::scalar_reliability::restarts_from_scratch(&p);
            assert!(!provisional || batch::supported(&p), "{ft:?}");
        }
        let mut p = default_params_for_type(FractalType::Newton, 41, 25);
        p.iteration_max = 2500;
        assert!(crate::render::render_escape_time(&p).iterations.iter().any(|&i| i == 2500));
    }

    /// Reprise au milieu d'une orbite : le f64 ne garantit jamais un compte faux,
    /// quel que soit l'écart de l'état reçu tant que sa borne le couvre.
    #[test]
    fn resumed_orbits_never_certify_a_wrong_count() {
        let mut p = default_params_for_type(FractalType::MagnetMandelbrot, 64, 64);
        p.iteration_max = 2000;
        let start = Complex64::new(0.0, 0.0);
        let mut sure = 0;
        for i in 0..1500 {
            let c = Complex64::new(0.5 + 0.0013 * f64::from(i), 1.0 + 0.0007 * f64::from(i % 97));
            let (it, _, bad) = batch::iterate(&p, &[c], &[])[0];
            // Zéro est l'état exact au pas 0 ; on l'écarte de moins que sa borne.
            let z = start + Complex64::new(3e-9, -2e-9);
            let (jt, _, lost) = batch::resume(&p, &[batch::Resume { point: c, it: 0, z, e: 4e-9 }])[0];
            if !bad && !lost {
                assert_eq!(it, jt, "{c}");
                sure += 1;
            }
        }
        assert!(sure > 300, "{sure}");
    }
}
