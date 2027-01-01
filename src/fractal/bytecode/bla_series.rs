//! Composition de deux sauts à l'ordre `P` en `δ` (cf. [`super::bla_quad`]).
//!
//! Un nœud fait `δ' = A·δ·(1 + h₂t + h₃t² + … + h_P·t^(P−1)) + D·δc + B·c + E·c²`,
//! avec `t = δ/r`, `r` son rayon. Tout est ici relatif à `A` et à `r` : les
//! nombres restent voisins de 1 quelle que soit la profondeur, et les tables f64 et
//! à exposant étendu partagent le calcul.
//!
//! Seules les puissances de `δ` montent à l'ordre `P` : `c` est à l'échelle du
//! pixel, des dizaines d'ordres de grandeur sous `δ` là où le rayon compte. Les
//! termes abandonnés — degré > `P` en `δ`, degré ≥ 3 où `c` entre — sont majorés
//! un à un, et le rayon réduit jusqu'à ce que leur somme tienne sous
//! `ε·(|A·δ| + |B·c|)`.

use num_complex::Complex64;

/// Un des deux sauts.
pub(crate) struct Side<'a> {
    /// `h₂ … h_P` au rayon 1.
    pub h: &'a [Complex64],
    /// `|D|·g/|A|`.
    pub dl: f64,
}

/// Le composé `y ∘ x`.
pub(crate) struct Joint<'a> {
    pub x: Side<'a>,
    pub y: Side<'a>,
    /// `|E_x|·g/|B_x|`.
    pub ex: f64,
    /// `A_x·r/r_y`, de module ≤ 1 : la sortie de `x` dans l'unité de `y`.
    pub lambda: Complex64,
    /// `|B_x|·g/r_y`.
    pub drift: f64,
    /// `|D|·g/|A|` et `|E|·g/|B|` du composé, `|B|·g/(|A_y|·r_y)`.
    pub dl: f64,
    pub el: f64,
    pub b: f64,
}

/// Ce que la composition doit respecter.
#[derive(Clone, Copy)]
pub(crate) struct Limits {
    /// Erreur relative abandonnée par composition.
    pub epsilon: f64,
    /// Plus grande part des termes non linéaires en `δ`.
    pub theta: f64,
    /// Celle des coefficients tenus en f64 même quand `A`, `B` et `C` sont plus
    /// précis : `D`, `E` et les degrés ≥ 3.
    pub tilt: f64,
}

/// Plus haut ordre accepté.
pub(crate) const MOST: usize = 6;

impl Joint<'_> {
    /// Majorant des termes abandonnés où `c` entre, pour `|δ| = t·r`, relativement à
    /// `|A·δ| + |B·c|`. Croît avec `t`.
    fn mixed(&self, t: f64) -> f64 {
        let (x, y, l) = (&self.x, &self.y, self.lambda.norm());
        // Non linéarité pure de x.
        let bow = x.h.iter().rev().fold(0.0, |s, h| (s + h.norm()) * t);
        let full = 1.0 + bow;
        let drift = self.drift * (1.0 + self.ex);
        let most = l * t * (full + x.dl) + drift;
        let y2 = y.h[0].norm();
        // Termes en δ, sur |A·δ|.
        let mut with_d = y2 * 2.0 * (bow * self.drift + l * full * t * x.dl + full * self.drift * self.ex)
            + y2 * x.dl * (l * t * x.dl + 2.0 * drift)
            + y.dl * (bow + x.dl);
        // Termes en c seul, sur |B·c|.
        let mut alone = y2 * self.drift * self.drift * self.ex * (2.0 + self.ex) + y.dl * self.drift * self.ex;
        let (mut low, mut pure) = (most, drift * drift);
        for (j, h) in y.h.iter().enumerate().skip(1) {
            // Degré j + 2 : (p + m)^j − p^j, avec `low = most^(j−2)`.
            let (k, h) = (j as f64 + 2.0, h.norm());
            pure *= drift;
            with_d += h * k * low * (x.dl * most + drift * (k - 1.0) * (full + x.dl));
            alone += h * k * pure;
            low *= most;
        }
        with_d + if alone > 0.0 { alone / self.b } else { 0.0 }
    }

    /// Coefficients `h₂ … h_P` du composé, et la part `t ≤ 1` du rayon proposé qu'il
    /// garde. `None` : aucun rayon ne convient.
    pub fn compose<const H: usize>(&self, limits: Limits) -> Option<([Complex64; H], f64)> {
        let p = H + 1;
        debug_assert!(p <= MOST && self.x.h.len() == H && self.y.h.len() == H);
        let zero = Complex64::new(0.0, 0.0);
        // `σ(t) = t·(1 + h₂t + …)`, indices = degrés.
        let (mut sigma, mut size) = ([zero; MOST + 1], [0.0; MOST + 1]);
        (sigma[1], size[1]) = (Complex64::new(1.0, 0.0), 1.0);
        for (k, h) in self.x.h.iter().enumerate() {
            (sigma[k + 2], size[k + 2]) = (*h, h.norm());
        }
        let total: f64 = size.iter().sum();
        // σ^j tronquée au degré P, ses majorants, et la somme `tail` de ceux du reste.
        let (mut power, mut bound, mut tail) = (sigma, size, 0.0);
        let (mut out, mut dropped, mut scale) = (sigma, 0.0, Complex64::new(1.0, 0.0));
        for (j, h) in self.y.h.iter().enumerate().map(|(j, h)| (j + 2, h)) {
            let (mut next, mut above) = ([zero; MOST + 1], [0.0; MOST + 1]);
            tail *= total;
            for a in j - 1..=p {
                for b in 1..=p {
                    if a + b <= p {
                        next[a + b] += power[a] * sigma[b];
                        above[a + b] += bound[a] * size[b];
                    } else {
                        tail += bound[a] * size[b];
                    }
                }
            }
            (power, bound) = (next, above);
            scale *= self.lambda;
            let y = h * scale;
            dropped += y.norm() * tail;
            for k in j..=p {
                out[k] += y * power[k];
            }
        }
        // Degrés > P : au plus `dropped·t^P`.
        let mut t: f64 = 1.0;
        let pure = 0.75 * limits.epsilon;
        if !(dropped <= pure) {
            t = (pure / dropped).powf(1.0 / p as f64) * (1.0 - 1e-12);
        }
        // Un polynôme à coefficients positifs, nul en 0, est sous sa corde.
        let bow = |t: f64| out[2..=p].iter().rev().fold(0.0, |s, h| (s + h.norm()) * t);
        let (room, share) = (limits.theta - self.dl, bow(t));
        if !(room > 0.0 && self.dl <= limits.tilt && self.el <= limits.tilt) {
            return None;
        }
        if !(share <= room) {
            t *= room / share;
        }
        // (Rien ne lie `h₃` à `h₂²` : `h₂` peut s'annuler. Somme ≤ `beyond·t²`, `t ≤ 1`.)
        let beyond: f64 = out[3..=p].iter().map(|h| h.norm()).sum();
        if !(beyond * t * t <= limits.tilt) {
            t = (limits.tilt / beyond).sqrt() * (1.0 - 1e-12);
        }
        let (all, mixed) = (0.25 * limits.epsilon, self.mixed(t));
        if !(mixed <= all) {
            let least = self.mixed(0.0);
            if !(least < all) {
                return None;
            }
            t *= (all - least) / (mixed - least);
        }
        // (`NaN` compris.)
        if !(t > 0.0 && t <= 1.0) {
            return None;
        }
        let mut h = [zero; H];
        let mut f = 1.0;
        for (to, from) in h.iter_mut().zip(&out[2..]) {
            f *= t;
            *to = from * f;
        }
        Some((h, t))
    }
}
