use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Type d'Orbit Trap (forme géométrique pour détecter la proximité de l'orbite)
#[derive(Clone, Copy, Debug, PartialEq, Default, Serialize, Deserialize)]
#[allow(dead_code)]
pub enum OrbitTrapType {
    /// Distance minimale à un point (généralement l'origine)
    #[default]
    Point,
    /// Distance minimale à une ligne (horizontale, verticale, ou diagonale)
    Line { angle: f64 }, // angle en radians
    /// Distance minimale à une croix (ligne horizontale + verticale)
    Cross,
    /// Distance minimale à un cercle
    Circle { center: Complex64, radius: f64 },
}

impl OrbitTrapType {
    #[allow(dead_code)]
    pub fn all() -> &'static [OrbitTrapType] {
        static TRAPS: OnceLock<Vec<OrbitTrapType>> = OnceLock::new();
        TRAPS.get_or_init(|| vec![
            OrbitTrapType::Point,
            OrbitTrapType::Line { angle: 0.0 }, // Horizontal
            OrbitTrapType::Line { angle: std::f64::consts::PI / 2.0 }, // Vertical
            OrbitTrapType::Cross,
            OrbitTrapType::Circle { center: Complex64::new(0.0, 0.0), radius: 1.0 },
        ])
    }
    
    #[allow(dead_code)]
    pub fn name(self) -> &'static str {
        match self {
            OrbitTrapType::Point => "Point",
            OrbitTrapType::Line { angle: 0.0 } => "Line (H)",
            OrbitTrapType::Line { angle: _ } => "Line",
            OrbitTrapType::Cross => "Cross",
            OrbitTrapType::Circle { .. } => "Circle",
        }
    }
}

/// Disque des points retenus par la moyenne Wings, |z|² ≤ 4. Au-delà l'orbite
/// file vers l'infini : `sinh` du seul point d'évasion (|z| jusqu'à R², 625)
/// écrasait la moyenne, et l'image se réduisait au compte d'itérations.
pub(crate) const WINGS_RADIUS_SQR: f64 = 4.0;

/// `sinh²(x) = t·P(t)`, `t = x²` (série `2^(2k−1)·t^k/(2k)!`) : erreur < 3e-10 sur
/// le disque Wings (valeurs jusqu'à 13). Par paires : évaluée à la file, la série
/// coûtait autant que l'orbite.
const WINGS_SINH2: [f64; 11] = [
    1.0,
    0.3333333333333333,
    0.044444444444444446,
    0.0031746031746031746,
    0.00014109347442680775,
    4.275559831115387e-06,
    9.39683479366019e-08,
    1.5661391322766984e-09,
    2.0472406957865337e-11,
    2.1549902060910883e-13,
    1.8657923862260506e-15,
];

/// `sinh²(x)` d'après `t = x²`, sur un flottant ou des voies (mêmes bits).
#[inline(always)]
pub(crate) fn wings_sinh2<T>(t: T, k: impl Fn(f64) -> T) -> T
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Mul<Output = T>,
{
    let c = |i: usize| k(WINGS_SINH2[i]);
    let pair = |i: usize| c(i) + c(i + 1) * t;
    let t2 = t * t;
    let t4 = t2 * t2;
    let low = (pair(0) + pair(2) * t2) + (pair(4) + pair(6) * t2) * t4;
    (low + (pair(8) + c(10) * t2) * (t4 * t4)) * t
}

fn wings_term(z: Complex64) -> Option<f64> {
    if z.norm_sqr() > WINGS_RADIUS_SQR || !z.is_finite() {
        return None;
    }
    let sinh2 = |x: f64| wings_sinh2(x * x, |c| c);
    Some((sinh2(z.re) + sinh2(z.im)).sqrt())
}

/// Données d'orbite pour orbit traps
#[derive(Clone, Debug)]
pub struct OrbitData {
    /// Points de l'orbite (stockés jusqu'à escape ou max_iterations)
    pub points: Vec<Complex64>,
    // Prefix of the orbit already reduced for RGB rendering. Raw requests
    // retain every point and leave this prefix empty.
    wings_sum: f64,
    wings_points: usize,
    /// Distance minimale à l'orbit trap détectée
    pub min_distance: f64,
    /// Type d'orbit trap utilisé
    pub trap_type: OrbitTrapType,
}

impl OrbitData {
    pub fn new(trap_type: OrbitTrapType) -> Self {
        Self {
            points: Vec::new(),
            wings_sum: 0.0,
            wings_points: 0,
            min_distance: f64::INFINITY,
            trap_type,
        }
    }
    
    pub fn is_empty(&self) -> bool {
        self.points.is_empty() && self.min_distance.is_infinite()
    }

    fn wings_stats(&self) -> (f64, usize) {
        let terms = self.points.iter().filter_map(|&z| wings_term(z));
        terms.fold((self.wings_sum, self.wings_points), |(sum, n), t| (sum + t, n + 1))
    }

    pub(crate) fn wings_average(&self) -> Option<f64> {
        let (sum, count) = self.wings_stats();
        (count > 0).then(|| sum / count as f64)
    }

    pub(crate) fn reduce_for_color(mut self) -> Self {
        (self.wings_sum, self.wings_points) = self.wings_stats();
        self.points = Vec::new();
        self
    }

    /// Statistiques déjà réduites (rejeu en voies, `render::channels`).
    pub(crate) fn reduced(trap_type: OrbitTrapType, min_distance: f64, wings_sum: f64, wings_points: usize) -> Self {
        Self { points: Vec::new(), wings_sum, wings_points, min_distance, trap_type }
    }

    /// Départ d'une orbite. Un départ FIXE (graine Mandelbrot-like) ne compte
    /// pas pour le piège : z₀ = 0 donnait une distance nulle à tout pixel dès
    /// que le piège passe par l'origine.
    pub fn start(&mut self, z: Complex64, is_pixel: bool) {
        if is_pixel {
            self.add_point(z);
        } else {
            self.points.push(z);
        }
    }

    /// Ajoute un point à l'orbite et calcule la distance à l'orbit trap
    pub fn add_point(&mut self, z: Complex64) {
        self.points.push(z);
        self.min_distance = self.min_distance.min(self.compute_distance(z));
    }

    /// Calcule la distance de z à l'orbit trap
    fn compute_distance(&self, z: Complex64) -> f64 {
        match self.trap_type {
            OrbitTrapType::Point => {
                // Distance à l'origine
                z.norm()
            }
            OrbitTrapType::Line { angle } => {
                // Distance à une ligne passant par l'origine avec angle donné
                // Ligne: ax + by = 0 où (a, b) = (sin(angle), -cos(angle))
                let a = angle.sin();
                let b = -angle.cos();
                (a * z.re + b * z.im).abs()
            }
            OrbitTrapType::Cross => {
                // Distance minimale à la croix (ligne horizontale ou verticale)
                z.re.abs().min(z.im.abs())
            }
            OrbitTrapType::Circle { center, radius } => {
                // Distance au cercle = |distance au centre - rayon|
                let dist_to_center = (z - center).norm();
                (dist_to_center - radius).abs()
            }
        }
    }
}

/// Calcule la distance minimale à un orbit trap pour une orbite complète
#[allow(dead_code)]
pub fn compute_orbit_trap_distance(
    orbit: &[Complex64],
    trap_type: OrbitTrapType,
) -> (f64, u32) {
    let mut min_distance = f64::INFINITY;
    let mut min_iter = 0;
    
    for (i, &z) in orbit.iter().enumerate() {
        let distance = match trap_type {
            OrbitTrapType::Point => z.norm(),
            OrbitTrapType::Line { angle } => {
                let a = angle.sin();
                let b = -angle.cos();
                (a * z.re + b * z.im).abs()
            }
            OrbitTrapType::Cross => z.re.abs().min(z.im.abs()),
            OrbitTrapType::Circle { center, radius } => {
                let dist_to_center = (z - center).norm();
                (dist_to_center - radius).abs()
            }
        };
        
        if distance < min_distance {
            min_distance = distance;
            min_iter = i as u32;
        }
    }
    
    (min_distance, min_iter)
}
