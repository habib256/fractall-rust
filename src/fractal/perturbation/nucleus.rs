//! Nucleus finder pour Mandelbrot (port fidèle de Fraktaler-3.1
//! `hybrid_period` + `hybrid_center`, cf. `fraktaler-3-3.1/src/hybrid.cc:417`).
//!
//! À deep zoom, l'utilisateur cible un point near-minibrot dont l'orbite
//! escape avant `iteration_max`. La perturbation tronque alors l'orbite
//! référence → image uniforme ou GMP-fallback prohibitif.
//!
//! Solution F3 :
//! 1. Détecter la période du minibrot voisin via le critère ball-arithmetic /
//!    atom-domain : `|z|² < s² · |dz|²` où `s` est l'échelle de vue (`~ 1/zoom`)
//!    et `dz` la dérivée de l'itération par rapport à `c`. Plus précis que
//!    le min-|z| heuristique : la criterion encode directement la définition
//!    de l'atome (boule centrée sur le nucleus de taille s/|dz|).
//! 2. Newton-raffiner le centre vers `z_period(c) = 0` (le centre périodique
//!    passe par 0). Une fois `c` raffiné, l'orbite référence est non-escape
//!    et la perturbation fonctionne pour tous les pixels voisins.
//!
//! Limitations :
//! - Mandelbrot z² + c uniquement (pas BS/Tricorn/Multibrot).
//! - Une passe de période ou de Newton coûte une orbite de référence.

use rug::{Assign, Complex, Float};

use super::orbit_par::ParSqr;
use num_complex::Complex64;

use crate::fractal::perturbation::types::{ComplexExp, FloatExp};

/// Résultat de la recherche de nucleus.
#[derive(Clone, Debug)]
pub struct NucleusResult {
    /// Centre raffiné du minibrot.
    pub center_x: Float,
    pub center_y: Float,
    /// Période détectée du minibrot.
    pub period: u32,
    /// Nombre d'itérations Newton avant convergence.
    pub newton_steps: u32,
    /// `true` si Newton a convergé. Lu via debug log uniquement aujourd'hui ;
    /// gardé pour exposer la qualité de convergence au caller (GUI futur,
    /// QA harness).
    pub converged: bool,
}

/// Détecte la période du minibrot le plus proche via le critère atom-domain F3
/// (`fraktaler-3-3.1/src/hybrid.cc::hybrid_period`).
///
/// Itère `z_{n+1} = z_n² + c` et `dz_{n+1} = 2 z_n dz_n + 1` (dérivée par
/// rapport à `c`). Retourne la première itération `n ≥ 4` où :
///
///   |z_n|² < s² · |dz_n|²
///
/// `s` est l'échelle de vue (~ `1 / zoom` ou `view_radius`). Le critère encode
/// la définition même d'un atome de période n : z_n est dans une boule de
/// rayon `s / |dz_n|` autour du nucleus, dont la taille `s/|dz|` est l'estimée
/// linéaire de la taille de l'atome via le théorème d'Alexander.
///
/// Retourne `None` si l'orbite escape avant qu'une période ne soit détectée,
/// ou si `max_iter` est atteint. C'est un signal que l'utilisateur est hors
/// d'atteinte d'un atome dans le champ visuel — la perturbation classique
/// reste alors la meilleure stratégie.
pub fn find_period_atom_domain(
    cx: &Float,
    cy: &Float,
    max_iter: u32,
    s: &Float,
    prec: u32,
) -> Option<u32> {
    first_period(cx, cy, max_iter, s, prec).map(|(n, _)| n)
}

/// [`find_period_atom_domain`], avec l'orbite arrêtée sur cette période : c'est
/// la première passe de Newton.
fn first_period(cx: &Float, cy: &Float, max_iter: u32, s: &Float, prec: u32) -> Option<(u32, Orbit)> {
    let mut orbit = Orbit::new(cx, cy, prec);
    let s = FloatExp::from_gmp(s);
    let s_sqr = s * s;
    for n in 1..=max_iter {
        orbit.step();
        // Bailout très large (F3 : 10^10000) : au-delà, pas de période.
        if orbit.at.re.abs().max(orbit.at.im.abs()) > FloatExp::from_f64(1e60) {
            return None;
        }
        // F3 ne pose aucune borne inférieure sur n : pour un centre près du
        // cardioïde (période 1) ou de la bulbe principale (période 2),
        // retourner ces périodes courtes est correct. Le critère est lui-même
        // strict (un orbite chaotique ne satisfait pas |z|² < s²|dz|²).
        if orbit.at.norm_sqr_fexp() < s_sqr * orbit.d.norm_sqr_fexp() {
            return Some((n, orbit));
        }
    }
    None
}

/// Orbite de 0 sous `z² + c` avec sa dérivée `d = dz/dc`. `z` porte toute la
/// précision ; `d`, qui ne sert qu'au critère de période et à la PENTE de
/// Newton, se contente d'une mantisse f64 : la dériver en GMP doublait à
/// triplait le prix du pas, et empêchait d'employer celui de l'orbite de
/// référence (`orbit_par`).
struct Orbit {
    c: Complex,
    z: Complex,
    /// `z` arrondi.
    at: ComplexExp,
    d: ComplexExp,
    par: Option<ParSqr>,
    tmp: (Float, Float),
}

impl Orbit {
    fn new(cx: &Float, cy: &Float, prec: u32) -> Self {
        Orbit {
            c: Complex::with_val(prec, (cx, cy)),
            z: Complex::new(prec),
            at: ComplexExp::zero(),
            d: ComplexExp::zero(),
            par: ParSqr::new(prec),
            tmp: (Float::new(prec), Float::new(prec)),
        }
    }

    fn step(&mut self) {
        let mut d = self.at.mul(self.d);
        (d.re, d.im) = (d.re * 2.0 + FloatExp::from_f64(1.0), d.im * 2.0);
        self.d = d;
        match self.par.as_mut() {
            Some(par) => par.step(&mut self.z, &self.c, &mut self.tmp.0, &mut self.tmp.1),
            None => super::orbit::fast_sqr_step(&mut self.z, &self.c, &mut self.tmp.0, &mut self.tmp.1),
        }
        self.at = ComplexExp::from_gmp(&self.z);
    }
}

/// Newton-raffine le centre vers le nucleus exact de période `period`.
/// Suit `hybrid_center` de F3.cc : itère `c := c - z_period(c) / z'_period(c)`.
///
/// S'arrête quand un pas ne corrige plus que l'arrondi de l'orbite. L'arrondi
/// de `z_period` est amplifié autant que `z'_period` : le pas ne descend jamais
/// sous quelques milliers d'unités de `2^-prec`, et le critère de F3 (`|z|` ET
/// le pas sous `2^(8-prec)`) n'était à peu près jamais atteint — les 64 passes
/// tournaient toutes.
pub fn newton_refine_center(
    cx_in: &Float,
    cy_in: &Float,
    period: u32,
    prec: u32,
    max_steps: u32,
) -> NucleusResult {
    refine(cx_in, cy_in, period, prec, max_steps, None)
}

/// [`newton_refine_center`] ; `first` : orbite du centre de départ, déjà menée
/// à la période.
fn refine(
    cx_in: &Float,
    cy_in: &Float,
    period: u32,
    prec: u32,
    max_steps: u32,
    mut first: Option<Orbit>,
) -> NucleusResult {
    let mut result = NucleusResult {
        center_x: Float::with_val(prec, cx_in),
        center_y: Float::with_val(prec, cy_in),
        period,
        newton_steps: 0,
        converged: false,
    };
    // Pas plus petit que ce que l'orbite peut encore résoudre.
    let resolution = FloatExp::new(1.0, 8 - prec as i32);
    let settled = FloatExp::new(1.0, 40 - prec as i32);
    let mut last: Option<FloatExp> = None;
    while result.newton_steps < max_steps {
        let orbit = match first.take() {
            Some(done) => done,
            None => {
                let mut orbit = Orbit::new(&result.center_x, &result.center_y, prec);
                for _ in 0..period {
                    orbit.step();
                    // Parti trop loin : l'orbite s'évade, le pas n'aurait aucun sens.
                    if orbit.at.re.abs().max(orbit.at.im.abs()) > FloatExp::from_f64(1e60) {
                        return result;
                    }
                }
                orbit
            }
        };
        let slope = orbit.d.norm_sqr_fexp();
        if slope.mantissa == 0.0 {
            return result;
        }
        // z / d = z · conj(d) / |d|².
        let conj = ComplexExp { re: orbit.d.re, im: orbit.d.im * -1.0 };
        let q = orbit.at.mul(conj);
        let (dx, dy) = (q.re.div(slope), q.im.div(slope));
        let size = dx.abs().max(dy.abs());
        result.newton_steps += 1;
        // Sous 2^(40-prec) la convergence est quadratique : un pas qui ne
        // décroît plus de moitié ne porte que de l'arrondi.
        if size < settled && last.is_some_and(|l| !(size * 2.0 < l)) {
            result.converged = true;
            return result;
        }
        result.center_x -= dx.to_gmp(prec);
        result.center_y -= dy.to_gmp(prec);
        // Convergence quadratique : la contraction suivante est le carré de
        // celle-ci, à la précision de la pente (f64) près. Inutile d'itérer
        // une orbite de plus pour constater un pas sous la résolution.
        let next = last.map_or(size, |l| {
            let ratio = size.div(l);
            size * (ratio * ratio).max(FloatExp::new(1.0, -30))
        });
        if size < resolution || (size < last.unwrap_or(size) && next < resolution) {
            result.converged = true;
            return result;
        }
        last = Some(size);
    }
    result
}

/// Pipeline complet : détecte la période via le critère atom-domain puis
/// Newton-raffine le centre. Retourne `None` si aucune période n'est trouvée
/// ou si la dérivée Newton est trop petite pour converger.
///
/// `s` est l'échelle de vue (~ `max(span_x, span_y) / 2`). À zoom courant,
/// l'utilisateur regarde une fenêtre de cette taille, donc on cherche le
/// nucleus dont l'atome remplit cette fenêtre — pas un nucleus plus petit
/// (qui serait subpixel) ni plus gros (qui ne serait pas centré).
pub fn find_nucleus(
    cx: &Float,
    cy: &Float,
    max_iter: u32,
    s: &Float,
    prec: u32,
) -> Option<NucleusResult> {
    let (period, orbit) = first_period(cx, cy, max_iter, s, prec)?;
    let result = refine(cx, cy, period, prec, 64, Some(orbit));
    // Accepte le résultat même non strictement convergé : Newton améliore
    // souvent le centre suffisamment pour que la perturbation fonctionne,
    // sans atteindre l'epsilon sub-précision (qui est parfois inatteignable
    // par rounding pour des minibrots à orbites longues).
    Some(result)
}

/// Résultat de `hybrid_size_mat2` : taille canonique du minibrot et matrice
/// 2×2 de transformation (orientation + scaling).
///
/// `size` est la taille naturelle du minibrot (1/zoom canonique pour qu'il
/// remplisse l'écran). `k` est la matrice row-major `[[K00, K01], [K10, K11]]`
/// qui encode la rotation/déformation du minibrot dans le plan c.
///
/// Pour Mandelbrot (quadratique conformal), `K` se réduit à `(1/β²) · R` où
/// `R` est une rotation pure. L'angle se récupère via `atan2(K[2], K[0])`.
#[derive(Clone, Copy, Debug)]
pub struct HybridSize {
    pub size: FloatExp,
    pub k: [f64; 4],
}

impl HybridSize {
    /// Angle de rotation extrait de `K` (radians, CCW dans le plan c).
    /// Pour Mandelbrot, `K = scale * R(θ)` avec `R[0][0] = cos θ`,
    /// `R[1][0] = sin θ`, d'où `θ = atan2(K[2], K[0])`.
    #[inline]
    pub fn rotation_radians(&self) -> f64 {
        self.k[2].atan2(self.k[0])
    }

    /// Angle de rotation en degrés.
    #[inline]
    pub fn rotation_degrees(&self) -> f64 {
        self.rotation_radians().to_degrees()
    }
}

/// Port fidèle de `hybrid_size` (`fraktaler-3-3.1/src/hybrid.cc:544`)
/// spécialisé pour Mandelbrot z² + c (degré 2).
///
/// Itère `period - 1` fois `Z := Z² + C` à partir de `Z = C`, en propageant
/// la matrice Jacobienne `L = ∂Z/∂c` via dual-numbers 2D, et accumule
/// `b += L⁻¹` à chaque étape. À la sortie :
///
/// - `λ = sqrt|det L_period|` — taux de divergence local.
/// - `β = sqrt|det b|` — magnitude de l'accumulateur.
/// - `size = 1 / (λ² · β)` (degré d=2 → d/(d-1) = 2).
/// - `K = inv(transp(b)) / β` — matrice de transformation.
///
/// Retourne `None` si l'orbite escape, si `det L_j` ou `det b` est nul
/// (singularité — typiquement period 2 sur c=-1, atome dégénéré), ou si
/// `K` contient des composantes non-finies.
///
/// **Coût** : une orbite de référence.
pub fn hybrid_size_mat2(cx: &Float, cy: &Float, period: u32, prec: u32) -> Option<HybridSize> {
    if period == 0 {
        return None;
    }
    // Le jacobien de `z² + c` est conforme : `L` et `b` sont des complexes.
    let mut orbit = Orbit::new(cx, cy, prec);
    orbit.step();
    let mut b = ComplexExp::from_complex64(Complex64::new(1.0, 0.0));
    for _ in 1..period {
        orbit.step();
        // Orbite divergente : pas de noyau stable.
        if orbit.at.re.abs().max(orbit.at.im.abs()) > FloatExp::from_f64(1e60) {
            return None;
        }
        let det = orbit.d.norm_sqr_fexp();
        if det.mantissa == 0.0 {
            return None;
        }
        b = b.add(ComplexExp { re: orbit.d.re.div(det), im: orbit.d.im.div(det) * -1.0 });
    }
    // λ² = |L|², β = |b|, size = 1/(λ²·β).
    let det_b = b.norm_sqr_fexp();
    let beta = floatexp_sqrt(det_b);
    let llb = orbit.d.norm_sqr_fexp() * beta;
    // Atome dégénéré (période 2, c = −1) : pas de transformation exploitable,
    // l'appelant garde le centre brut.
    if beta.mantissa == 0.0 || llb.mantissa == 0.0 {
        return None;
    }
    let size = FloatExp::from_f64(1.0).div(llb);
    // K = inv(transp(b)) / β.
    let scale = det_b * beta;
    let (re, im) = (b.re.div(scale).to_f64(), b.im.div(scale).to_f64());
    let k = [re, -im, im, re];
    k.iter().all(|x| x.is_finite()).then_some(HybridSize { size, k })
}

/// Racine carrée d'un `FloatExp` (assume `value` ≥ 0). Normalise pour gérer
/// les exposants impairs (sqrt nécessite exposant pair côté mantissa).
#[inline]
fn floatexp_sqrt(value: FloatExp) -> FloatExp {
    if value.mantissa <= 0.0 {
        return FloatExp::zero();
    }
    // mantissa ∈ [0.5, 1). On veut sqrt(mantissa * 2^exp).
    // Si exp pair : sqrt(mantissa) * 2^(exp/2). Si exp impair :
    // sqrt(2*mantissa) * 2^((exp-1)/2).
    if value.exponent % 2 == 0 {
        FloatExp::new(value.mantissa.sqrt(), value.exponent / 2)
    } else {
        FloatExp::new((value.mantissa * 2.0).sqrt(), (value.exponent - 1) / 2)
    }
}

// ─── G4 jalon 5f : nucleus PHASE-AWARE (formules hybrides) ───────────────────
// Port F3 `hybrid_period`/`hybrid_center`/`hybrid_size` pour une `Formula`
// bytecode arbitraire (phases cycliques, ops non-conformes abs/neg). Le
// Jacobien J = ∂(zx,zy)/∂(cx,cy) est un **mat2 de GMP Floats** — les abs
// cassent la conformité, le dz complexe des variantes z²+c ne suffit plus.
// Les variantes historiques restent le path single-phase Mandelbrot
// (bit-identiques, goldens). Différences vs F3 : la détection de période
// itère en FULL GMP (comme notre `find_period_atom_domain`) au lieu de la
// perturbation floatexp F3 — plus lent mais exact et sans dépendance aux
// références ; critère identique (K=I) : `|J⁻¹·z| < s` ⟺
// `|adj(J)·z|² < s²·det(J)²` (sans inversion).

use crate::fractal::bytecode::{Formula, Op, Phase};

/// État valeur + Jacobien mat2 GMP pour itérer une formule avec dérivées.
/// `j` (row-major `[j00, j01, j10, j11]`) est ∂(zx,zy)/∂(seed) : seed = c
/// (mode période/Newton, `add_j=true` → `Op::Add` fait J += I) ou seed = z₀
/// (mode size, `add_j=false` → J₀ = I, c constant).
struct GmpDualMat2 {
    zx: Float,
    zy: Float,
    j: [Float; 4],
    /// Copies `Op::Store` (consommées par `Op::Mul`).
    sx: Float,
    sy: Float,
    sj: [Float; 4],
    prec: u32,
}

impl GmpDualMat2 {
    fn new(prec: u32, zx: Float, zy: Float, j: [Float; 4]) -> Self {
        Self {
            sx: zx.clone(),
            sy: zy.clone(),
            sj: j.clone(),
            zx,
            zy,
            j,
            prec,
        }
    }

    /// `M(w)·J` où `M(w) = [[wx, −wy],[wy, wx]]` (matrice de multiplication
    /// complexe par w) — brique de la chain rule pour Sqr/Mul/Rot.
    fn cmul_mat(prec: u32, wx: &Float, wy: &Float, j: &[Float; 4]) -> [Float; 4] {
        let m = |a: &Float, b: &Float, c: &Float, d: &Float| -> Float {
            let t1 = Float::with_val(prec, a * b);
            let t2 = Float::with_val(prec, c * d);
            t1 - t2
        };
        let p = |a: &Float, b: &Float, c: &Float, d: &Float| -> Float {
            let t1 = Float::with_val(prec, a * b);
            let t2 = Float::with_val(prec, c * d);
            t1 + t2
        };
        [
            m(wx, &j[0], wy, &j[2]), // j00' = wx·j00 − wy·j10
            m(wx, &j[1], wy, &j[3]),
            p(wy, &j[0], wx, &j[2]), // j10' = wy·j00 + wx·j10
            p(wy, &j[1], wx, &j[3]),
        ]
    }

    /// Applique toutes les ops d'une phase (une itération), avec chain rule.
    fn step_phase(&mut self, phase: &Phase, cx: &Float, cy: &Float, add_j: bool) {
        let prec = self.prec;
        for op in &phase.ops {
            match op {
                Op::Sqr => {
                    // J' = M(2z)·J puis z' = z² (valeurs PRÉ-step).
                    let two_zx = Float::with_val(prec, &self.zx * 2u32);
                    let two_zy = Float::with_val(prec, &self.zy * 2u32);
                    self.j = Self::cmul_mat(prec, &two_zx, &two_zy, &self.j);
                    let x2 = Float::with_val(prec, &self.zx * &self.zx);
                    let y2 = Float::with_val(prec, &self.zy * &self.zy);
                    let xy = Float::with_val(prec, &self.zx * &self.zy);
                    self.zx = x2 - y2;
                    self.zy = Float::with_val(prec, &xy * 2u32);
                }
                Op::Mul => {
                    // z' = z·s : J' = M(s)·J + M(z)·Js (valeurs PRÉ-step).
                    let ja = Self::cmul_mat(prec, &self.sx, &self.sy, &self.j);
                    let jb = Self::cmul_mat(prec, &self.zx, &self.zy, &self.sj);
                    for k in 0..4 {
                        self.j[k] = Float::with_val(prec, &ja[k] + &jb[k]);
                    }
                    let ac = Float::with_val(prec, &self.zx * &self.sx);
                    let bd = Float::with_val(prec, &self.zy * &self.sy);
                    let ad = Float::with_val(prec, &self.zx * &self.sy);
                    let bc = Float::with_val(prec, &self.zy * &self.sx);
                    self.zx = ac - bd;
                    self.zy = ad + bc;
                }
                Op::Store => {
                    self.sx.assign(&self.zx);
                    self.sy.assign(&self.zy);
                    for k in 0..4 {
                        self.sj[k].assign(&self.j[k]);
                    }
                }
                Op::AbsX => {
                    if self.zx.is_sign_negative() {
                        self.zx = -self.zx.clone();
                        self.j[0] = -self.j[0].clone();
                        self.j[1] = -self.j[1].clone();
                    }
                }
                Op::AbsY => {
                    if self.zy.is_sign_negative() {
                        self.zy = -self.zy.clone();
                        self.j[2] = -self.j[2].clone();
                        self.j[3] = -self.j[3].clone();
                    }
                }
                Op::NegX => {
                    self.zx = -self.zx.clone();
                    self.j[0] = -self.j[0].clone();
                    self.j[1] = -self.j[1].clone();
                }
                Op::NegY => {
                    self.zy = -self.zy.clone();
                    self.j[2] = -self.j[2].clone();
                    self.j[3] = -self.j[3].clone();
                }
                Op::Add => {
                    self.zx += cx;
                    self.zy += cy;
                    if add_j {
                        self.j[0] += 1u32;
                        self.j[3] += 1u32;
                    }
                }
                Op::Rot {
                    cos_theta,
                    sin_theta,
                } => {
                    let rx = Float::with_val(prec, *cos_theta);
                    let ry = Float::with_val(prec, *sin_theta);
                    self.j = Self::cmul_mat(prec, &rx, &ry, &self.j);
                    let ac = Float::with_val(prec, &self.zx * &rx);
                    let bd = Float::with_val(prec, &self.zy * &ry);
                    let ad = Float::with_val(prec, &self.zx * &ry);
                    let bc = Float::with_val(prec, &self.zy * &rx);
                    self.zx = ac - bd;
                    self.zy = ad + bc;
                }
            }
        }
    }

    fn norm_sqr(&self) -> Float {
        let x2 = Float::with_val(self.prec, &self.zx * &self.zx);
        let y2 = Float::with_val(self.prec, &self.zy * &self.zy);
        x2 + y2
    }

    fn det_j(&self) -> Float {
        let a = Float::with_val(self.prec, &self.j[0] * &self.j[3]);
        let b = Float::with_val(self.prec, &self.j[1] * &self.j[2]);
        a - b
    }
}

/// Degré d'une phase (F3 `param.cc:948` : sqr → ×2, mul → + stored, store →
/// snapshot). Mandelbrot/BS/Tricorn/… = 2 ; Multibrot n = n.
fn phase_degree(phase: &Phase) -> f64 {
    let mut q: f64 = 1.0;
    let mut sq: f64 = 1.0;
    for op in &phase.ops {
        match op {
            Op::Sqr => q *= 2.0,
            Op::Store => sq = q,
            Op::Mul => q += sq,
            _ => {}
        }
    }
    q.max(1.0)
}

/// Période atom-domain pour une formule hybride (mode d/dC, mat2).
/// Critère F3 (K=I) : `|adj(J)·z|² < s²·det(J)²`.
pub fn find_period_atom_domain_formula(
    formula: &Formula,
    cx: &Float,
    cy: &Float,
    max_iter: u32,
    s: &Float,
    prec: u32,
) -> Option<u32> {
    let n_phases = formula.phases.len().max(1);
    let bailout_sqr = Float::with_val(prec, 1e120);
    let s_sqr = Float::with_val(prec, s * s);
    let zero = Float::with_val(prec, 0);
    let mut st = GmpDualMat2::new(
        prec,
        zero.clone(),
        zero.clone(),
        [zero.clone(), zero.clone(), zero.clone(), zero.clone()],
    );

    for n in 1..=max_iter {
        let ph = &formula.phases[((n - 1) as usize) % n_phases];
        st.step_phase(ph, cx, cy, true);

        let z_norm = st.norm_sqr();
        if z_norm > bailout_sqr {
            return None;
        }
        // adj(J)·z = (j11·zx − j01·zy, −j10·zx + j00·zy)
        let vx = {
            let a = Float::with_val(prec, &st.j[3] * &st.zx);
            let b = Float::with_val(prec, &st.j[1] * &st.zy);
            a - b
        };
        let vy = {
            let a = Float::with_val(prec, &st.j[0] * &st.zy);
            let b = Float::with_val(prec, &st.j[2] * &st.zx);
            a - b
        };
        let lhs = {
            let a = Float::with_val(prec, &vx * &vx);
            let b = Float::with_val(prec, &vy * &vy);
            a + b
        };
        let det = st.det_j();
        let rhs = {
            let d2 = Float::with_val(prec, &det * &det);
            Float::with_val(prec, &s_sqr * &d2)
        };
        if lhs < rhs {
            return Some(n);
        }
    }
    None
}

/// Newton 2D vers `z_period(c) = 0` pour une formule hybride (F3
/// `hybrid_center` : solve J·Δ = −z par itération, mat2 GMP).
pub fn newton_refine_center_formula(
    formula: &Formula,
    cx_in: &Float,
    cy_in: &Float,
    period: u32,
    prec: u32,
    max_steps: u32,
) -> NucleusResult {
    let n_phases = formula.phases.len().max(1);
    let mut cx = cx_in.clone();
    let mut cy = cy_in.clone();

    let exp_target: i32 = 16i32.saturating_sub(2i32.saturating_mul(prec as i32));
    let mut epsilon_sqr = Float::with_val(prec, 1.0);
    if exp_target >= 0 {
        epsilon_sqr <<= exp_target as u32;
    } else {
        epsilon_sqr >>= (-exp_target) as u32;
    }

    let mut best_z_norm_sqr: Option<Float> = None;
    let mut best_cx = cx.clone();
    let mut best_cy = cy.clone();
    let mut converged = false;
    let mut steps_done = 0;
    // Un pas qui ne décroît plus ne porte que l'arrondi de l'orbite
    // (cf. `newton_refine_center`).
    let settled = Float::with_val(64, 1.0) >> (2 * prec.max(41) - 80);
    let mut last: Option<Float> = None;

    for step in 0..max_steps {
        let zero = Float::with_val(prec, 0);
        let mut st = GmpDualMat2::new(
            prec,
            zero.clone(),
            zero.clone(),
            [zero.clone(), zero.clone(), zero.clone(), zero.clone()],
        );
        for i in 0..period {
            let ph = &formula.phases[(i as usize) % n_phases];
            st.step_phase(ph, &cx, &cy, true);
        }
        // Best-seen sur |z_period|² (mirror variante z²+c).
        let z_norm = st.norm_sqr();
        let improved = match &best_z_norm_sqr {
            None => true,
            Some(b) => z_norm < *b,
        };
        if improved {
            best_z_norm_sqr = Some(z_norm.clone());
            best_cx.assign(&cx);
            best_cy.assign(&cy);
        }
        // Newton : Δ = −J⁻¹·z ⇒ u = −(j11·x − j01·y)/det ; v = −(−j10·x + j00·y)/det.
        let det = st.det_j();
        if det == 0 {
            break;
        }
        let u = {
            let a = Float::with_val(prec, &st.j[3] * &st.zx);
            let b = Float::with_val(prec, &st.j[1] * &st.zy);
            let num = a - b;
            -(num / &det)
        };
        let v = {
            let a = Float::with_val(prec, &st.j[0] * &st.zy);
            let b = Float::with_val(prec, &st.j[2] * &st.zx);
            let num = a - b;
            -(num / &det)
        };
        cx += &u;
        cy += &v;
        steps_done = step + 1;
        let delta = {
            let a = Float::with_val(prec, &u * &u);
            let b = Float::with_val(prec, &v * &v);
            a + b
        };
        let stalled = delta < settled && last.as_ref().is_some_and(|l| Float::with_val(prec, &delta * 4u32) >= *l);
        last = Some(delta.clone());
        if delta < epsilon_sqr || stalled {
            converged = true;
            // Le dernier pas améliore par construction (delta sous epsilon).
            best_cx.assign(&cx);
            best_cy.assign(&cy);
            break;
        }
    }

    NucleusResult {
        center_x: best_cx,
        center_y: best_cy,
        period,
        newton_steps: steps_done,
        converged,
    }
}

/// Size + matrice K pour un nucleus de formule hybride (port F3 `hybrid_size`,
/// aligné sur la SÉMANTIQUE VALIDÉE de `hybrid_size_mat2` z²+c : J₀ = I et
/// récurrence d/dC (`Op::Add` fait J += I — la lettre F3 met dC=0, mais notre
/// variante z²+c historique, validée corpus P1.6.b sur les minibrots
/// non-axis-aligned, inclut le +I ; [M,M] doit lui être identique) ; degré =
/// moyenne géométrique des degrés de phase ; `b += inv(l)` par pas ;
/// `s = 1/(λ^d·β)` ; `K = inv(transp(b))/β`.
pub fn hybrid_size_mat2_formula(
    formula: &Formula,
    cx: &Float,
    cy: &Float,
    period: u32,
    prec: u32,
) -> Option<HybridSize> {
    if period == 0 {
        return None;
    }
    let n_phases = formula.phases.len().max(1);
    let one = Float::with_val(prec, 1);
    let zero = Float::with_val(prec, 0);
    // Z₀ = C, J₀ = I (d/dZ).
    let mut st = GmpDualMat2::new(
        prec,
        cx.clone(),
        cy.clone(),
        [one.clone(), zero.clone(), zero.clone(), one.clone()],
    );
    // b = I ; log-degré accumulé (phase 0 comprise, F3 init log_degree = log(deg[0])).
    let mut b = [one.clone(), zero.clone(), zero.clone(), one];
    let mut log_degree = phase_degree(&formula.phases[0]).ln();
    let bailout_sqr = Float::with_val(prec, 1e120);

    for jstep in 1..period {
        let ph = &formula.phases[(jstep as usize) % n_phases];
        st.step_phase(ph, cx, cy, true);
        log_degree += phase_degree(ph).ln();
        if st.norm_sqr() > bailout_sqr {
            return None;
        }
        // b += inv(l) où l = J courant.
        let det = st.det_j();
        if det == 0 {
            return None;
        }
        // inv(l) = adj(l)/det = [[j11, −j01],[−j10, j00]]/det
        let inv = [
            Float::with_val(prec, &st.j[3] / &det),
            Float::with_val(prec, -Float::with_val(prec, &st.j[1] / &det)),
            Float::with_val(prec, -Float::with_val(prec, &st.j[2] / &det)),
            Float::with_val(prec, &st.j[0] / &det),
        ];
        for k in 0..4 {
            b[k] += &inv[k];
        }
    }

    let degree = (log_degree / period as f64).exp().max(1.0 + 1e-9);
    let d = degree / (degree - 1.0);

    // λ = √|det l| ; β = √|det b| — en FloatExp (les dets débordent f64).
    let gmp_to_fexp = |f: &Float| -> FloatExp {
        let (m, e) = f.to_f64_exp();
        FloatExp::new(m, e)
    };
    let det_l = st.det_j();
    let det_b = {
        let a = Float::with_val(prec, &b[0] * &b[3]);
        let bb = Float::with_val(prec, &b[1] * &b[2]);
        a - bb
    };
    let det_l_fexp = {
        let mut v = gmp_to_fexp(&det_l);
        if v.mantissa < 0.0 {
            v.mantissa = -v.mantissa;
        }
        v
    };
    let det_b_fexp = {
        let mut v = gmp_to_fexp(&det_b);
        if v.mantissa < 0.0 {
            v.mantissa = -v.mantissa;
        }
        v
    };
    if det_l_fexp.mantissa == 0.0 || det_b_fexp.mantissa == 0.0 {
        return None;
    }
    let lambda = floatexp_sqrt(det_l_fexp);
    let beta = floatexp_sqrt(det_b_fexp);
    // llb = exp(log(λ)·d)·β ; size = 1/llb. log(λ) via mantisse+exposant.
    let log_lambda = lambda.mantissa.ln() + (lambda.exponent as f64) * std::f64::consts::LN_2;
    let log_llb =
        log_lambda * d + beta.mantissa.ln() + (beta.exponent as f64) * std::f64::consts::LN_2;
    // size = exp(−log_llb) → FloatExp via base 2.
    let log2_size = -log_llb / std::f64::consts::LN_2;
    let e = log2_size.floor();
    let size = FloatExp::new(2.0_f64.powf(log2_size - e), e as i32);

    // K = inv(transp(b))/β. transp(b) = [b0, b2, b1, b3] ;
    // inv = adj/det ; adj(transp) = [[b3, −b1],[−b2, b0]]... en f64 via ratios
    // normalisés par β (les b peuvent déborder f64 → normaliser par det_b).
    let beta_f = beta;
    let k = {
        // inv(transp(b)) = adj(transp(b))/det(transp(b)) ; det(transp) = det_b.
        // adj(transp(b)) row-major = [b[3], -b[2], -b[1], b[0]].
        let db = det_b;
        let el = |num: &Float, neg: bool| -> f64 {
            let r = Float::with_val(prec, num / &db);
            let r_fexp = gmp_to_fexp(&r);
            // divisé ensuite par β : (r/β) en FloatExp → f64
            let scaled = FloatExp::new(r_fexp.mantissa, r_fexp.exponent).div(beta_f);
            let v = scaled.to_f64();
            if neg {
                -v
            } else {
                v
            }
        };
        [
            el(&b[3], false),
            el(&b[2], true),
            el(&b[1], true),
            el(&b[0], false),
        ]
    };

    Some(HybridSize { size, k })
}

/// Pipeline complet phase-aware : période atom-domain (mat2) → Newton →
/// (size/K au caller). Mirror de `find_nucleus`.
pub fn find_nucleus_formula(
    formula: &Formula,
    cx: &Float,
    cy: &Float,
    max_iter: u32,
    s: &Float,
    prec: u32,
) -> Option<NucleusResult> {
    let period = find_period_atom_domain_formula(formula, cx, cy, max_iter, s, prec)?;
    let result = newton_refine_center_formula(formula, cx, cy, period, prec, 64);
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Jalon 5f — verrou [M,M]** : la formule hybride [Mandelbrot,
    /// Mandelbrot] via l'interpréteur mat2 DOIT trouver la même période et le
    /// même centre (à epsilon près) que le path z²+c historique sur un
    /// satellite connu.
    #[test]
    fn formula_mm_nucleus_matches_z2c() {
        use crate::fractal::bytecode::compile_hybrid_formula;
        use crate::fractal::FractalType;
        let prec = 128u32;
        let cx = Float::with_val(prec, -1.7548);
        let cy = Float::with_val(prec, 0.0002);
        let s = Float::with_val(prec, 1e-3);

        let p_z2c = find_period_atom_domain(&cx, &cy, 1000, &s, prec).expect("période z²+c");
        let f = compile_hybrid_formula(&[FractalType::Mandelbrot, FractalType::Mandelbrot], 2.0)
            .expect("formule [M,M]");
        let p_mm =
            find_period_atom_domain_formula(&f, &cx, &cy, 1000, &s, prec).expect("période [M,M]");
        assert_eq!(p_mm, p_z2c, "période mat2 ≠ z²+c");

        let r_z2c = newton_refine_center(&cx, &cy, p_z2c, prec, 64);
        let r_mm = newton_refine_center_formula(&f, &cx, &cy, p_mm, prec, 64);
        let dx = Float::with_val(prec, &r_mm.center_x - &r_z2c.center_x)
            .abs()
            .to_f64();
        let dy = Float::with_val(prec, &r_mm.center_y - &r_z2c.center_y)
            .abs()
            .to_f64();
        assert!(
            dx < 1e-20 && dy < 1e-20,
            "centres divergent : dx={dx:e} dy={dy:e}"
        );

        // Size/K : mêmes valeurs (J conforme ⇒ mat2 ≡ complexe).
        let s_z2c =
            hybrid_size_mat2(&r_z2c.center_x, &r_z2c.center_y, p_z2c, prec).expect("size z²+c");
        let s_mm = hybrid_size_mat2_formula(&f, &r_mm.center_x, &r_mm.center_y, p_mm, prec)
            .expect("size [M,M]");
        let ratio = s_mm.size.div(s_z2c.size).to_f64();
        assert!(
            (ratio - 1.0).abs() < 1e-6,
            "size mat2/z²+c = {ratio} (attendu 1)"
        );
        for k in 0..4 {
            assert!(
                (s_mm.k[k] - s_z2c.k[k]).abs() < 1e-6,
                "K[{k}] : {} vs {}",
                s_mm.k[k],
                s_z2c.k[k]
            );
        }
    }

    /// **Jalon 5f — nucleus GENUINE [M,BS]** : le blob lisse du set hybride
    /// (trouvé au jalon 5e, ~(-0.4744, -0.6327), taille ~1e-6) est un
    /// mini-set du hybride. Le pipeline formule doit trouver sa période,
    /// converger vers un centre proche, et donner une taille plausible.
    #[test]
    fn formula_mbs_nucleus_finds_blob() {
        use crate::fractal::bytecode::compile_hybrid_formula;
        use crate::fractal::FractalType;
        let prec = 192u32;
        // Point PRÈS du blob (pas son centre exact) — le finder doit s'y caler.
        let cx = Float::with_val(prec, -0.474404979221344);
        let cy = Float::with_val(prec, -0.6327382500546773);
        let s = Float::with_val(prec, 2e-6);
        let f = compile_hybrid_formula(&[FractalType::Mandelbrot, FractalType::BurningShip], 2.0)
            .expect("formule [M,BS]");
        let period = find_period_atom_domain_formula(&f, &cx, &cy, 20000, &s, prec)
            .expect("période blob [M,BS]");
        assert!(period > 0);
        let r = newton_refine_center_formula(&f, &cx, &cy, period, prec, 64);
        // Le centre raffiné doit rester dans le voisinage du blob (~qq 1e-6).
        let dx = Float::with_val(prec, &r.center_x - &cx).abs().to_f64();
        let dy = Float::with_val(prec, &r.center_y - &cy).abs().to_f64();
        assert!(
            dx < 1e-4 && dy < 1e-4,
            "centre parti trop loin : dx={dx:e} dy={dy:e} (period={period})"
        );
        // Vérité indépendante : le centre trouvé est PÉRIODIQUE — itérer la
        // formule period fois depuis 0 en GMP pur (interp valeur seule) doit
        // revenir ~0 (|z_period| ≪ taille du blob).
        let zero = Float::with_val(prec, 0);
        let mut st = GmpDualMat2::new(
            prec,
            zero.clone(),
            zero.clone(),
            [zero.clone(), zero.clone(), zero.clone(), zero.clone()],
        );
        for i in 0..period {
            let ph = &f.phases[(i as usize) % f.phases.len()];
            st.step_phase(ph, &r.center_x, &r.center_y, true);
        }
        let z_end = st.norm_sqr().to_f64().sqrt();
        assert!(
            z_end < 1e-9,
            "|z_period({period})| = {z_end:e} au centre raffiné (attendu ~0)"
        );
        // Size finie positive (la sonde au BORD du blob peut converger vers un
        // satellite bien plus petit que le blob lui-même — correct : le
        // voisinage d'un bord contient des minibrots arbitrairement petits).
        let hs = hybrid_size_mat2_formula(&f, &r.center_x, &r.center_y, period, prec)
            .expect("size [M,BS]");
        let sz = hs.size.to_f64();
        assert!(
            sz.is_finite() && sz > 0.0 && sz < 1e-2,
            "size {sz:e} non plausible"
        );
        assert!(
            hs.k.iter().all(|v| v.is_finite()),
            "K non finie : {:?}",
            hs.k
        );
        eprintln!(
            "[MBS-NUCLEUS] period={period} newton_steps={} converged={} size={sz:e} K={:?}",
            r.newton_steps, r.converged, hs.k
        );
    }

    #[test]
    fn nucleus_main_cardioid_seed_converges_to_zero() {
        // Le seed (0, 0) est près du nucleus période 1 (le cardioïde central).
        // Newton doit converger vers (-0.25, 0) — le centre de la période-1
        // bulbe, mais en réalité la cardioïde n'a pas de "nucleus" classique.
        // Test plus simple : period 1, point près de 0, doit converger.
        let prec = 256u32;
        let cx = Float::with_val(prec, 0.1);
        let cy = Float::with_val(prec, 0.0);
        let res = newton_refine_center(&cx, &cy, 1, prec, 64);
        // z_1(c) = c, donc Newton c := c - c / 1 = 0. Doit converger en 1 step.
        assert!(res.converged, "Newton should converge for period 1");
    }

    #[test]
    fn nucleus_period_2_converges_to_minus_one() {
        // Période 2 : z_1 = c, z_2 = c² + c = c(c+1). Pour z_2 = 0 → c = 0 ou c = -1.
        // Démarrer près de -1 doit converger vers -1.
        let prec = 256u32;
        let cx = Float::with_val(prec, -0.9);
        let cy = Float::with_val(prec, 0.0);
        let res = newton_refine_center(&cx, &cy, 2, prec, 64);
        assert!(res.converged);
        let actual = res.center_x.to_f64();
        assert!(
            (actual - (-1.0)).abs() < 1e-10,
            "Expected -1, got {}",
            actual
        );
    }

    #[test]
    fn atom_domain_detects_period_3_satellite() {
        // L'atom de période 3 vit autour de c = -1.754877666... (un minibrot
        // sur la branche négative). Près de ce point, l'atom-domain criterion
        // doit fire à n = 3.
        let prec = 128u32;
        let cx = Float::with_val(prec, -1.7548776);
        let cy = Float::with_val(prec, 0.0);
        // Échelle de vue ~ 0.01 — taille typique d'une vue centrée sur ce
        // minibrot. s grand permet à la condition de fire dès la période
        // minimale.
        let s = Float::with_val(prec, 0.01);
        let period = find_period_atom_domain(&cx, &cy, 100, &s, prec);
        assert_eq!(
            period,
            Some(3),
            "Expected period 3 for c ≈ -1.7548776, got {:?}",
            period
        );
    }

    #[test]
    fn atom_domain_returns_none_for_escaping_orbit() {
        // c = 1.0 escape immédiatement (z_2 = 2, z_3 = 5...). Aucune période
        // ne doit être détectée.
        let prec = 64u32;
        let cx = Float::with_val(prec, 1.0);
        let cy = Float::with_val(prec, 0.0);
        let s = Float::with_val(prec, 1e-3);
        let period = find_period_atom_domain(&cx, &cy, 100, &s, prec);
        assert_eq!(period, None);
    }

    #[test]
    fn hybrid_size_period_1_returns_identity() {
        // Period 1 sur c=0 : loop ne s'exécute pas. L = I, b = I.
        // size = 1/(λ²·β) = 1, K = I (à arrondi près).
        let prec = 128u32;
        let cx = Float::with_val(prec, 0);
        let cy = Float::with_val(prec, 0);
        let hs = hybrid_size_mat2(&cx, &cy, 1, prec).expect("period 1 should succeed");
        assert!((hs.size.to_f64() - 1.0).abs() < 1e-12);
        assert!((hs.k[0] - 1.0).abs() < 1e-12);
        assert!(hs.k[1].abs() < 1e-12);
        assert!(hs.k[2].abs() < 1e-12);
        assert!((hs.k[3] - 1.0).abs() < 1e-12);
        assert!(hs.rotation_radians().abs() < 1e-12);
    }

    #[test]
    fn hybrid_size_period_2_at_minus_one_is_degenerate() {
        // c=-1 period 2 : après iter 1, L = -I et inv(L) = -I, donc b = 0.
        // Atome dégénéré — la fonction renvoie None (F3 a la même limite mais
        // gère via safety check 10*size0 > size).
        let prec = 128u32;
        let cx = Float::with_val(prec, -1);
        let cy = Float::with_val(prec, 0);
        let hs = hybrid_size_mat2(&cx, &cy, 2, prec);
        assert!(hs.is_none(), "expected None for degenerate period 2 c=-1");
    }

    #[test]
    fn hybrid_size_period_3_axis_aligned_minibrot() {
        // Minibrot période 3 à c ≈ -1.7548776662... : axis-aligned (cy=0 →
        // dérivées symétriques en cy). La rotation doit être ≈ 0 ou π.
        let prec = 192u32;
        let cx = Float::with_val(prec, -1.7548776662466927_f64);
        let cy = Float::with_val(prec, 0);
        let hs = hybrid_size_mat2(&cx, &cy, 3, prec).expect("period 3 should succeed");
        // Le minibrot est axis-aligned → composantes off-diagonales ≈ 0.
        assert!(
            hs.k[1].abs() < 1e-6,
            "off-diagonal K[0][1] should be ~0, got {}",
            hs.k[1]
        );
        assert!(
            hs.k[2].abs() < 1e-6,
            "off-diagonal K[1][0] should be ~0, got {}",
            hs.k[2]
        );
        // Rotation extraite ≈ 0 (modulo π).
        let theta = hs.rotation_radians().abs();
        let theta_mod_pi = theta % std::f64::consts::PI;
        assert!(
            theta_mod_pi.min(std::f64::consts::PI - theta_mod_pi) < 1e-6,
            "rotation should be ≈ 0 or π, got {} rad",
            hs.rotation_radians()
        );
        // size > 0 et fini.
        let s = hs.size.to_f64();
        assert!(
            s.is_finite() && s > 0.0,
            "size should be positive finite, got {}",
            s
        );
    }

    #[test]
    fn hybrid_size_returns_none_for_escaping_orbit() {
        // c=1 escape immédiatement — hybrid_size doit retourner None.
        let prec = 64u32;
        let cx = Float::with_val(prec, 1);
        let cy = Float::with_val(prec, 0);
        let hs = hybrid_size_mat2(&cx, &cy, 10, prec);
        assert!(hs.is_none(), "escaping orbit should yield None");
    }

    #[test]
    fn atom_domain_full_pipeline_period_3() {
        // Pipeline complet : find_nucleus depuis un point proche du minibrot
        // période 3 doit retourner cx ≈ -1.7548776662..., converged.
        let prec = 192u32;
        let cx = Float::with_val(prec, -1.7548);
        let cy = Float::with_val(prec, 0.0);
        let s = Float::with_val(prec, 0.01);
        let res = find_nucleus(&cx, &cy, 100, &s, prec).expect("should find nucleus");
        assert_eq!(res.period, 3);
        let expected = -1.7548776662466927_f64;
        assert!(
            (res.center_x.to_f64() - expected).abs() < 1e-12,
            "Expected x ≈ {}, got {}",
            expected,
            res.center_x.to_f64()
        );
    }
}
