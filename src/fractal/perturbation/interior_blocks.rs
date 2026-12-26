//! Points intérieurs d'une vue profonde, prouvés par blocs ([`interior`]).
//!
//! Le `c` d'un pixel y demande plus que 53 bits : le cycle est suivi en
//! double-double, puis en quad-double, depuis le point exact (centre HP + dc en
//! GMP). Ne sert que les blocs dont un pixel, itéré normalement, a atteint le
//! plafond : rien à payer sur une vue sans intérieur.

use num_complex::Complex64;
use rug::Float;

use super::{compute_perturbation_precision_bits, direct_point, effective_pixel_size, DcGmpContext};
use crate::fractal::bytecode::direct_dd::{dd_from_gmp, qd_from_gmp, DirectNum};
use crate::fractal::bytecode::interior::{self, Map, Pt, Tile};
use crate::fractal::{FractalParams, PlaneTransform};

pub(super) struct Frame<'a> {
    params: &'a FractalParams,
    map: Map,
    center: (Float, Float),
    dc: DcGmpContext,
    /// Quad-double : le double-double n'a plus de marge sous le pixel.
    long: bool,
}

/// Pixel sous lequel le double-double (2⁻¹⁰⁴), puis le quad-double (2⁻²⁰⁶),
/// n'ont plus les ~15 bits de marge qu'exige une composante de quelques pixels.
const DD_PIXEL: f64 = 1e-26;
const QD_PIXEL: f64 = 1e-56;

impl<'a> Frame<'a> {
    pub(super) fn new(params: &'a FractalParams) -> Option<Self> {
        let map = Map::of(params)?;
        let pixel = effective_pixel_size(params);
        if params.iteration_max < interior::MIN_ITERATIONS || !(pixel > QD_PIXEL) || !interior::enabled() {
            return None;
        }
        let prec = compute_perturbation_precision_bits(params);
        let parse = |hp: &Option<String>, f: f64| match hp.as_deref().map(Float::parse) {
            Some(Ok(v)) => Float::with_val(prec, v),
            _ => Float::with_val(prec, f),
        };
        let center = (parse(&params.center_x_hp, params.center_x), parse(&params.center_y_hp, params.center_y));
        Some(Frame { params, map, center, dc: DcGmpContext::new(params, prec), long: pixel < DD_PIXEL })
    }

    /// Compte, `z`, borne et « référence épuisée » de chaque pixel de `todo`
    /// (colonne, ligne dans la tuile). `run` itère des pixels ; un par bloc
    /// d'abord, dont ceux au plafond désignent les blocs à prouver.
    pub(super) fn settle<B: Copy + Default>(
        &self,
        origin: (usize, usize),
        todo: &[(usize, usize)],
        run: impl Fn(&[(usize, usize)]) -> Option<Vec<(u32, Complex64, B, bool)>>,
    ) -> Option<Vec<(u32, Complex64, B, bool)>> {
        let cap = self.params.iteration_max;
        let scouts = scouts(todo);
        let first: Vec<_> = scouts.iter().map(|&k| todo[k]).collect();
        let mut out = vec![None; todo.len()];
        let mut capped = Vec::new();
        for (&k, r) in scouts.iter().zip(run(&first)?) {
            if r.0 >= cap {
                capped.push(todo[k]);
            }
            out[k] = Some(r);
        }
        if !capped.is_empty() {
            for (slot, z) in out.iter_mut().zip(self.prove(origin, todo, &capped)) {
                *slot = slot.or(z.map(|z| (cap, z, B::default(), false)));
            }
        }
        let left: Vec<usize> = (0..todo.len()).filter(|&k| out[k].is_none()).collect();
        let cells: Vec<_> = left.iter().map(|&k| todo[k]).collect();
        for (&k, r) in left.iter().zip(run(&cells)?) {
            out[k] = Some(r);
        }
        out.into_iter().collect()
    }

    /// Pour chaque pixel de `todo` : un point de son cycle s'il est prouvé
    /// intérieur. `capped` : pixels itérés jusqu'au plafond.
    fn prove(
        &self,
        (x0, y0): (usize, usize),
        todo: &[(usize, usize)],
        capped: &[(usize, usize)],
    ) -> Vec<Option<Complex64>> {
        if self.long {
            self.prove_in((x0, y0), todo, capped, qd_from_gmp)
        } else {
            self.prove_in((x0, y0), todo, capped, dd_from_gmp)
        }
    }

    fn prove_in<N: DirectNum>(
        &self,
        (x0, y0): (usize, usize),
        todo: &[(usize, usize)],
        capped: &[(usize, usize)],
        conv: impl Fn(&Float) -> N,
    ) -> Vec<Option<Complex64>> {
        let width = self.params.width.max(1) as usize;
        let point = |i: usize, j: usize| {
            direct_point(self.params, &self.center.0, &self.center.1, &self.dc, (y0 + j) * width + x0 + i, width)
        };
        // Colonnes et lignes séparables : deux conversions GMP par rang.
        let separable = self.params.plane_transform == PlaneTransform::Mu
            && self.dc.rot.is_none()
            && self.dc.aa_jitter.is_none();
        let points: Vec<Pt<N>> = if separable {
            let (w, h) = todo.iter().fold((0, 0), |s, p| (s.0.max(p.0 + 1), s.1.max(p.1 + 1)));
            let xs: Vec<N> = (0..w).map(|i| conv(&point(i, 0).0)).collect();
            let ys: Vec<N> = (0..h).map(|j| conv(&point(0, j).1)).collect();
            todo.iter().map(|&(i, j)| Pt { re: xs[i], im: ys[j] }).collect()
        } else {
            let both = |&(i, j): &(usize, usize)| {
                let (re, im) = point(i, j);
                Pt { re: conv(&re), im: conv(&im) }
            };
            todo.iter().map(both).collect()
        };
        let cell = |p: &(usize, usize)| (p.1 as u32, p.0 as u32);
        let cells: Vec<_> = todo.iter().map(cell).collect();
        let hints: Vec<_> = capped.iter().map(cell).collect();
        let cap = self.params.iteration_max;
        Tile { map: self.map, points: &points, cells: &cells, errors: &[], cap, hints: &hints }.prove()
    }
}

/// Un pixel de `todo` par bloc, le plus central : indices dans `todo`.
fn scouts(todo: &[(usize, usize)]) -> Vec<usize> {
    let mut best: std::collections::BTreeMap<(usize, usize), (usize, usize)> = Default::default();
    for (k, &(i, j)) in todo.iter().enumerate() {
        let half = interior::BLOCK / 2;
        let off = (i % interior::BLOCK).abs_diff(half) + (j % interior::BLOCK).abs_diff(half);
        let slot = best.entry((j / interior::BLOCK, i / interior::BLOCK)).or_insert((usize::MAX, k));
        *slot = (*slot).min((off, k));
    }
    best.into_values().map(|b| b.1).collect()
}
