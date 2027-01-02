//! Orbite de référence **quad-double** (~212 b) pour le tier qd de la
//! correction de fiabilité (TODO G14.1 h).
//!
//! Source : les points de contrôle GMP de la capture paresseuse de la partie
//! basse (`high_precision_data`, un `Z` toutes les `LO_CHECKPOINT_INTERVAL`
//! itérations) rejoués EN PARALLÈLE par tranches avec `fast_sqr_step` — les
//! MÊMES opérations que la boucle d'orbite, donc les mêmes `Z` au bit près —
//! puis arrondis en qd. Jamais d'orbite GMP complète recalculée quand ces
//! points existent.
//!
//! Repli (orbite sans points de contrôle : capture eager
//! `FRACTALL_LAZY_LO=0`, frame dd) : orbite GMP séquentielle de même longueur
//! à `max(précision, QD_MIN_ORBIT_PREC)` bits.

use std::sync::Arc;

use rayon::prelude::*;
use rug::{Complex, Float};

use super::orbit::{fast_orbit_sqr_enabled, fast_sqr_step, ReferenceOrbit, LO_CHECKPOINT_INTERVAL};
use super::qd::ComplexQd;
use crate::fractal::bytecode::pixel_loop_qd::deep::{CxQd, TINY};

/// Précision minimale d'une orbite RE-CALCULÉE pour le tier qd (repli) :
/// au-dessus des ~212 b du qd, pour que l'orbite ne soit pas le plancher.
pub const QD_MIN_ORBIT_PREC: u32 = 256;

/// Orbite qd + précision (bits) de l'orbite GMP dont elle provient — le
/// traqueur qd compte l'arrondi de la référence (2^-prec par pas) quand
/// celle-ci est moins précise que le qd.
#[derive(Clone, Debug)]
pub(crate) struct QdOrbit {
    pub z: Vec<ComplexQd>,
    pub prec: u32,
    /// Points minuscules, à exposant étendu (cf. `deep::DeepOrbit`), par indice.
    pub tiny: Vec<(usize, CxQd)>,
}

impl QdOrbit {
    pub fn new(prec: u32) -> Self {
        QdOrbit { z: Vec::new(), prec, tiny: Vec::new() }
    }

    /// Les `n` premiers points.
    pub fn prefix(&self, n: usize) -> Self {
        let tiny = self.tiny.iter().take_while(|t| t.0 < n).cloned().collect();
        QdOrbit { z: self.z[..n.min(self.z.len())].to_vec(), prec: self.prec, tiny }
    }

    /// Ajoute le point suivant.
    pub fn push(&mut self, z: &Complex) {
        let mut scratch = Float::new(self.prec);
        let q = read(z, self.z.len(), &mut scratch, &mut self.tiny);
        self.z.push(q);
    }
}

/// `z` en qd ; minuscule, il est aussi rangé dans `tiny`.
fn read(z: &Complex, at: usize, scratch: &mut Float, tiny: &mut Vec<(usize, CxQd)>) -> ComplexQd {
    let q = ComplexQd::from_complex(z, scratch);
    if q.re.hi().abs().max(q.im.hi().abs()) < TINY {
        tiny.push((at, CxQd::from_complex(z, scratch)));
    }
    q
}

/// Orbite qd de `orbit` (longueur `n` = celle de l'orbite primaire).
pub(crate) fn build_qd_orbit(orbit: &ReferenceOrbit, n: usize) -> Option<Arc<QdOrbit>> {
    if n == 0 {
        return None;
    }
    if let Some(qd) = orbit.z_ref_qd.as_ref().filter(|q| q.z.len() == n) {
        return Some(qd.clone());
    }
    let iv = LO_CHECKPOINT_INTERVAL;
    let lazy_ok = orbit.data_storage_interval == iv
        && orbit.z_ref_gmp.is_empty()
        && orbit.high_precision_data.len() == n.div_ceil(iv)
        && fast_orbit_sqr_enabled();
    if lazy_ok {
        // Une orbite à précision descendante vaut une orbite entière à celle-ci.
        let prec = orbit.cref_gmp.prec().0;
        let mut z = vec![ComplexQd::ZERO; n];
        let tiny = z
            .par_chunks_mut(iv)
            .enumerate()
            .flat_map_iter(|(k, chunk)| {
                let mut scratch = Float::new(prec);
                let (mut tiny, mut at) = (Vec::new(), k * iv);
                orbit.replay_chunk(k, chunk, |z, _| {
                    at += 1;
                    read(z, at - 1, &mut scratch, &mut tiny)
                });
                tiny
            })
            .collect();
        return Some(Arc::new(QdOrbit { z, prec, tiny }));
    }
    // Repli : orbite séquentielle (Mandelbrot z0 = 0, c = cref).
    let prec = orbit.cref_gmp.prec().0.max(QD_MIN_ORBIT_PREC);
    let c = Complex::with_val(prec, &orbit.cref_gmp);
    let mut zg = Complex::new(prec);
    let (mut t1, mut t2) = (Float::new(prec), Float::new(prec));
    let mut scratch = Float::new(prec);
    let mut z = Vec::with_capacity(n);
    let mut tiny = Vec::new();
    z.push(read(&zg, 0, &mut scratch, &mut tiny));
    for i in 1..n {
        fast_sqr_step(&mut zg, &c, &mut t1, &mut t2);
        z.push(read(&zg, i, &mut scratch, &mut tiny));
    }
    Some(Arc::new(QdOrbit { z, prec, tiny }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::perturbation::orbit::compute_reference_orbit;
    use crate::fractal::{default_params_for_type, FractalType};

    /// Prise au passage ou relue des points de contrôle : les mêmes bits.
    #[test]
    fn eager_orbit_matches_the_replayed_one() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 41, 25);
        // Centre à exposant long : ses décimales au-delà du f64 comptent.
        p.center_x_hp = Some("-1.7490863748149414571890".into());
        p.center_y_hp = Some("0".into());
        (p.span_x, p.span_y) = (4e-20, 4e-20);
        p.iteration_max = 5000;
        p.engine.precision_bits = 17_000;
        let (mut orbit, _, _) = compute_reference_orbit(&p, None, false).unwrap();
        let n = orbit.z_ref.len();
        assert!(n > 2 * LO_CHECKPOINT_INTERVAL, "orbite trop courte : {n}");
        let eager = orbit.z_ref_qd.take().expect("capture au passage");
        assert_eq!(eager.z.len(), n);
        let replayed = build_qd_orbit(&orbit, n).unwrap();
        assert_eq!(eager.prec, replayed.prec);
        assert_eq!(eager.z, replayed.z);
        assert_eq!(eager.tiny.len(), replayed.tiny.len());
    }
}
