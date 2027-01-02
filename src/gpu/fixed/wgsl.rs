//! Noyau WGSL des étages en virgule fixe (cf. `super`) : un pas de la carte à
//! `n` chiffres de 28 bits, entièrement déroulé — chaque chiffre est un registre.
//!
//! Mêmes entiers que `bytecode::direct_fixed` : colonnes du produit au-dessus de
//! la garde, retenues arrondies, chiffres signés. La borne d'erreur est la même
//! formule, en f32 arrondis VERS LE HAUT : `em·2^ex` unités de dernière place.

use std::fmt::Write;

use crate::fractal::bytecode::direct_fixed::{self as fx, Map};
use crate::fractal::bytecode::{Op, Phase};

/// États rendus par le noyau.
pub(super) const RUNNING: u32 = 0;
/// À juger par l'hôte après la phase `k` du cycle : `JUDGE + k`.
pub(super) const JUDGE: u32 = 1;
/// Le noyau ne sait pas trancher un signe : pixel rendu au processeur.
pub(super) const UNDECIDED: u32 = 16;
/// L'orbite descend au palier suivant.
pub(super) const DROP: u32 = 32;
pub(super) const CAP: u32 = 64;
/// Posé par l'hôte : le z de départ est à lire.
pub(super) const START: u32 = 128;

/// Erreur absolue au-delà de laquelle l'hôte tranche (`E_MAX` = 1e-3, un peu
/// avant).
pub(super) const ABS_LIMIT: &str = "9.9e-4";
/// Compense les arrondis f32 d'une mise à jour de la borne.
pub(super) const UP: &str = "1.000001";

/// La carte a-t-elle un noyau ?
pub(super) fn supported(map: Map) -> bool {
    match map {
        Map::Phases(phases) => {
            let products = |p: &Phase| p.ops.iter().filter(|op| matches!(op, Op::Sqr | Op::Mul | Op::Rot { .. })).count();
            phases.len() <= 4 && phases.iter().all(|p| products(p) <= 4 && p.ops.last().is_some_and(|op| matches!(op, Op::Add)))
        }
        Map::Barnsley => true,
        Map::HalfPower(k) => k <= 4,
    }
}

/// Clé du noyau : la carte, sans la largeur.
pub(super) fn key(map: Map) -> String {
    match map {
        Map::Phases(phases) => format!("{:?}", phases.iter().map(|p| &p.ops).collect::<Vec<_>>()),
        Map::Barnsley => "barnsley".into(),
        Map::HalfPower(k) => format!("half{k}"),
    }
}

// (Les préfixes de chiffres évitent `u`, `i` et `f` : `u32` est un type.)
struct Gen {
    s: String,
    n: usize,
}

macro_rules! put {
    ($g:expr, $($a:tt)*) => {{ let _ = writeln!($g.s, $($a)*); }};
}
pub(super) use put;

impl Gen {
    /// `out` ← Σ `a[i]·b[k−i]`, colonne `k`, chiffres déjà en 64 bits ; carré si
    /// `b` est vide.
    fn column(&mut self, out: &str, a: &str, b: &str, k: usize, lo: usize) {
        let n = self.n - lo;
        let first = (k + 1).saturating_sub(n);
        let sum = |b: &str, range: std::ops::Range<usize>| {
            let terms: Vec<String> = range.map(|i| format!("{a}{} * {b}{}", lo + i, lo + k - i)).collect();
            if terms.is_empty() { "0li".into() } else { terms.join(" + ") }
        };
        if b.is_empty() {
            put!(self, "var {out} = {};", sum(a, first..k.div_ceil(2)));
            put!(self, "{out} += {out};");
            if k % 2 == 0 {
                put!(self, "{out} += {a}{0} * {a}{0};", lo + k / 2);
            }
        } else {
            put!(self, "let {out} = {};", sum(b, first..k.min(n - 1) + 1));
        }
    }

    /// `x + iy` ← son carré, ou son produit par `u + iv`, plus `c` si `add` ;
    /// chiffres `lo..` seulement. Trois carrés ou trois produits réels ; le chiffre
    /// écrit ne sert plus aux colonnes suivantes.
    fn product(&mut self, (x, y): (&str, &str), by: Option<(&str, &str)>, add: bool, lo: usize) {
        let n = self.n - lo;
        put!(self, "{{");
        for i in lo..self.n {
            // Lus et élargis UNE fois : le coût de naga est quadratique en nombre
            // d'expressions (1,4 s à 98 chiffres quand chaque produit relisait les
            // siens).
            put!(self, "let lx{i} = i64({x}{i}); let ly{i} = i64({y}{i}); let s{i} = i64({x}{i} + {y}{i});");
        }
        if let Some((u, v)) = by {
            for i in lo..self.n {
                put!(self, "let mx{i} = i64({u}{i}); let my{i} = i64({v}{i}); let w{i} = i64({u}{i} + {v}{i});");
            }
        }
        put!(self, "var cr = 0li; var ci = 0li;");
        let (u, v, w) = by.map_or(("", "", ""), |_| ("mx", "my", "w"));
        for k in n - 2..2 * n - 1 {
            put!(self, "{{");
            self.column("p", "lx", u, k, lo);
            self.column("q", "ly", v, k, lo);
            self.column("r", "s", w, k, lo);
            let c = |name: &str| if add && k + 1 >= n { format!(" + i64({name}{})", lo + k + 1 - n) } else { String::new() };
            put!(self, "let tr = p - q + cr{};", c("cu"));
            put!(self, "let ti = r - p - q + ci{};", c("cv"));
            put!(self, "cr = (tr + 134217728li) >> 28u; ci = (ti + 134217728li) >> 28u;");
            if k + 1 >= n {
                let m = lo + k + 1 - n;
                put!(self, "{x}{m} = i32(tr - (cr << 28u)); {y}{m} = i32(ti - (ci << 28u));");
            }
            put!(self, "}}");
        }
        put!(self, "}}");
    }

    /// `a` ← `a + b`, retenues propagées.
    fn sum(&mut self, a: &str, b: &str, lo: usize) {
        put!(self, "{{ var c = 0; var t = 0;");
        for i in lo..self.n {
            if i + 1 < self.n {
                put!(self, "t = {a}{i} + {b}{i} + c; c = (t + 134217728) >> 28u; {a}{i} = t - (c << 28u);");
            } else {
                put!(self, "{a}{i} = {a}{i} + {b}{i} + c;");
            }
        }
        put!(self, "}}");
    }

    /// `|a|`. Quatre chiffres de tête nuls mais pas tous : signe laissé à l'hôte.
    fn abs(&mut self, a: &str) {
        let n = self.n;
        put!(self, "{{ var h = {a}{};", n - 4);
        for i in n - 3..n {
            put!(self, "h = select(h, {a}{i}, {a}{i} != 0);");
        }
        let low: Vec<String> = (0..n - 4).map(|i| format!("{a}{i}")).collect();
        put!(self, "if (h == 0 && ({}) != 0) {{ st = {UNDECIDED}u; break; }}", low.join(" | "));
        put!(self, "let m = h >> 31u;");
        for i in 0..n {
            put!(self, "{a}{i} = ({a}{i} ^ m) - m;");
        }
        put!(self, "}}");
    }

    fn neg(&mut self, a: &str) {
        for i in 0..self.n {
            put!(self, "{a}{i} = -{a}{i};");
        }
    }

    /// `xf`, `yf`, `n2` et `nn`, un majorant de |z|.
    fn norm(&mut self) {
        let (t, q) = (self.n - 1, self.n - 2);
        put!(self, "xf = f32(x{t}) + f32(x{q}) * W; yf = f32(y{t}) + f32(y{q}) * W;");
        put!(self, "n2 = xf * xf + yf * yf; nn = sqrt(n2) * 1.000002 + 2e-7;");
    }

    /// Fin d'une phase : compte, évasion, erreur, plafond.
    fn judge(&mut self, phase: usize) {
        put!(self, "it++;");
        self.norm();
        put!(self, "if (!(n2 < P.near2) || !(em * su < {ABS_LIMIT})) {{ st = {}u; break; }}", JUDGE + phase as u32);
        put!(self, "if (it >= P.itmax) {{ st = {CAP}u; break; }}");
    }

    fn phase(&mut self, k: usize, phase: &Phase) {
        let (mut fresh, mut added) = (true, false);
        for (j, op) in phase.ops.iter().enumerate() {
            if !fresh && matches!(op, Op::Sqr | Op::Mul | Op::Rot { .. } | Op::Store) {
                self.norm();
                fresh = true;
            }
            match op {
                Op::Sqr => {
                    added = matches!(phase.ops.get(j + 1), Some(Op::Add));
                    put!(self, "em = (em * (2.0 * nn + em * su) + LOCAL * unit) * {UP};");
                    self.product(("x", "y"), None, added, 0);
                    fresh = false;
                }
                Op::Store => {
                    for i in 0..self.n {
                        put!(self, "a{i} = x{i}; b{i} = y{i};");
                    }
                    put!(self, "sn = nn; se = em;");
                }
                Op::Mul => {
                    put!(self, "em = (em * (sn + se * su) + nn * se + LOCAL * unit) * {UP};");
                    self.product(("x", "y"), Some(("a", "b")), false, 0);
                    fresh = false;
                }
                Op::Rot { cos_theta, sin_theta } => {
                    let size = cos_theta.hypot(*sin_theta) * (1.0 + 1e-6);
                    put!(self, "em = (em * f32({size:e}) + (2.0 * nn + LOCAL) * unit) * {UP};");
                    self.product(("x", "y"), Some((&format!("rc{k}_{j}_"), &format!("rs{k}_{j}_"))), false, 0);
                    fresh = false;
                }
                Op::AbsX => self.abs("x"),
                Op::AbsY => self.abs("y"),
                Op::NegX => self.neg("x"),
                Op::NegY => self.neg("y"),
                Op::Add => {
                    if !std::mem::take(&mut added) {
                        self.sum("x", "cu", 0);
                        self.sum("y", "cv", 0);
                    }
                    put!(self, "em = (em + LOCAL * unit) * {UP};");
                }
            }
        }
        self.judge(k);
    }

    /// `(z ∓ 1)·c` : l'erreur croît de `|c|` ; signe de `Re z` indécis : hôte.
    fn barnsley(&mut self) {
        let t = self.n - 1;
        put!(self, "{{ let xv = f32(x{t}) + W * (f32(x{}) + W * f32(x{}));", t - 1, t - 2);
        put!(self, "if (!(abs(xv) * 0.999999 > em * su * 1.000001 + 1e-15)) {{ st = {UNDECIDED}u; break; }}");
        put!(self, "x{t} += select(1, -1, xv > 0.0);");
        put!(self, "let d = abs(xv) - 1.0; let far = sqrt(d * d + yf * yf) * 1.000002 + 4e-7;");
        put!(self, "em = (em * ca + (2.0 * far + LOCAL) * unit) * {UP}; }}");
        self.product(("x", "y"), Some(("cu", "cv")), false, 0);
        self.judge(0);
    }

    /// `z^k·√z + c` : l'algorithme et la borne de
    /// `direct_fixed::maps::half_power_step`, graine f32 au lieu de f64. L'erreur
    /// de la racine se lit sur `z − s²`, elle n'est jamais supposée.
    fn half_power(&mut self, k: u32) {
        let n = self.n;
        let bits = 28.0 * (n - 1) as f64;
        let local = 4.0 * n as f64;
        let power = |e: f64| f64::exp2(e.clamp(-126.0, 100.0));
        put!(self, "{{ let xv = f32(x{}) + W * (f32(x{}) + W * (f32(x{}) + W * f32(x{})));", n - 1, n - 2, n - 3, n - 4);
        put!(self, "let yv = f32(y{}) + W * (f32(y{}) + W * (f32(y{}) + W * f32(y{})));", n - 1, n - 2, n - 3, n - 4);
        put!(self, "let a = sqrt(xv * xv + yv * yv) * 1.000002 + 1e-20; let err = em * su * 1.000001 + 1e-20;");
        // Trop près de 0, ou disque d'erreur sur la coupure.
        put!(self, "if (!(a > 6e-8) || (abs(yv) * 0.999999 <= err && xv < err)) {{ st = {UNDECIDED}u; break; }}");
        put!(self, "let re = sqrt(max(0.5 * (a + abs(xv)), 0.0)); let im = abs(yv) / (2.0 * re);");
        put!(self, "var h = vec2<f32>(select(im, re, xv >= 0.0), -select(re, im, xv >= 0.0) * select(-1.0, 1.0, yv >= 0.0)) / (2.0 * a);");
        for i in 0..n {
            put!(self, "var hx{i} = 0; var hy{i} = 0; var qx{i} = 0; var qy{i} = 0;");
        }
        put!(self, "{{ let p = round(h); let q = round((h - p) * 268435456.0);");
        put!(self, "hx{0} = i32(p.x); hy{0} = i32(p.y); hx{1} = i32(q.x); hy{1} = i32(q.y); }}", n - 1, n - 2);
        // Bits justes de h, doublés à chaque tour ; la correction finale aussi.
        let (mut good, mut digits) = (18.0, 3.min(n));
        while 2.0 * good < bits + 6.0 {
            good = 2.0 * good - 2.0;
            digits = (((good + 20.0) / 28.0) as usize + 2).min(n);
            let l = n - digits;
            for i in l..n {
                put!(self, "qx{i} = hx{i}; qy{i} = hy{i};");
            }
            self.product(("qx", "qy"), None, false, l);
            self.product(("qx", "qy"), Some(("x", "y")), false, l);
            for i in l..n {
                put!(self, "qx{i} = -2 * qx{i}; qy{i} = -2 * qy{i};");
            }
            put!(self, "qx{} += 134217728;", n - 2);
            self.product(("qx", "qy"), Some(("hx", "hy")), false, l);
            self.sum("hx", "qx", l);
            self.sum("hy", "qy", l);
        }
        let l = n - digits;
        for i in 0..n {
            let z = |v: &str| if i < l { "0".into() } else { format!("{v}{i}") };
            put!(self, "var sx{i} = {}; var sy{i} = {}; let tx{i} = 2 * hx{i}; let ty{i} = 2 * hy{i};", z("x"), z("y"));
        }
        self.product(("sx", "sy"), Some(("tx", "ty")), false, l);
        for i in 0..n {
            put!(self, "qx{i} = sx{i}; qy{i} = sy{i};");
        }
        self.product(("qx", "qy"), None, false, 0);
        for i in 0..n {
            put!(self, "qx{i} = -qx{i}; qy{i} = -qy{i};");
        }
        self.sum("qx", "x", 0);
        self.sum("qy", "y", 0);
        // |z − s²| en unités de 2^(−bits/2).
        put!(self, "var rn = 1e-30;");
        for i in 0..n {
            let weight = power(28.0 * i as f64 - bits / 2.0);
            put!(self, "rn += f32({weight:e}) * f32(abs(qx{i}) + abs(qy{i}));");
        }
        self.product(("qx", "qy"), Some(("hx", "hy")), false, 0);
        self.sum("sx", "qx", 0);
        self.sum("sy", "qy", 0);
        for i in 0..n {
            put!(self, "let zx{i} = x{i}; let zy{i} = y{i};");
        }
        self.product(("x", "y"), None, false, 0);
        for _ in 2..k {
            self.product(("x", "y"), Some(("zx", "zy")), false, 0);
        }
        self.product(("x", "y"), Some(("sx", "sy")), false, 0);
        self.sum("x", "cu", 0);
        self.sum("y", "cv", 0);
        let tau = 2.0 * 4.0 * digits as f64 * power(bits / 2.0 - 28.0 * (digits - 1) as f64);
        put!(self, "let root = sqrt(a) * 1.000001; let eta = 0.52 * rn / a; let tau = f32({tau:e}) * 1.00001 / root;");
        put!(self, "if (!(eta + tau < f32({:e}))) {{ st = {UNDECIDED}u; break; }}", 0.01 * power((bits / 2.0).min(60.0)));
        put!(self, "let e_root = rn / (2.0 * root) * (1.61 * eta + 1.11 * tau) + LOCAL * (1.0 + 0.61 / root);");
        put!(self, "var e_pow = f32({local:e}); var pow = a * a; let t = a + err; var spread = {}.5 * sqrt(t) * t;", k);
        for _ in 2..k {
            put!(self, "e_pow = e_pow * a + LOCAL; pow *= a; spread *= t;");
        }
        put!(self, "let fresh = e_pow * (root + e_root * f32({:e})) + pow * e_root + 2.0 * LOCAL;", power(-bits));
        put!(self, "em = (em * spread + fresh * unit) * 1.00001; }}");
        self.judge(0);
    }
}

/// Début commun des noyaux à `n` chiffres : liaisons et constantes.
pub(super) fn header(n: usize) -> String {
    format!("struct Params {{ slots: u32, lo: u32, steps: u32, itmax: u32, count: u32, limit: i32, drop: i32, near2: f32,
  from_point: u32, julia: u32, ys: u32, others: u32, first: u32, jump: u32, build: u32, pad: u32 }}
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> zs: array<i32>;
@group(0) @binding(2) var<storage, read> cs: array<i32>;
@group(0) @binding(3) var<storage, read> list: array<u32>;
@group(0) @binding(4) var<storage, read_write> state: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> report: array<u32>;
@group(0) @binding(6) var<storage, read> at: array<vec2<u32>>;
const W = f32({:e});
const LOCAL = f32({:e});
fn p2(k: i32) -> f32 {{
  return select(bitcast<f32>(u32(clamp(k, -126, 127) + 127) << 23u), 0.0, k < -126);
}}",
        1.0 / (1u64 << 28) as f64,
        4.0 * n as f64
    ) + "\n"
}

/// Entrée commune : état du pixel `slot`.
fn entry(n: usize) -> String {
    let bits = fx::frac_bits(n);
    format!("@compute @workgroup_size({GROUP}) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
if (id.x >= P.count) {{ return; }}
let slot = list[id.x]; let S = P.slots; let lo = P.lo; let top = lo + {n}u;
let was = state[slot];
// Plusieurs envois se suivent sans l'hôte : seul le premier reprend un arrêté.
if (P.first == 0u && was.w != {RUNNING}u) {{ return; }}
var em = bitcast<f32>(was.x); var ex = bitcast<i32>(was.y); var it = was.z; var st = {RUNNING}u;
let pt = at[slot];
var su = p2(ex - {bits}); var unit = p2(-ex);"
    ) + "\n"
}

/// Fin commune d'une itération : mantisse de la borne ramenée, palier fini.
fn rescale(bits: u32) -> String {
    format!("if (em >= 1.0995116e12) {{
em *= 9.094947e-13; ex += 40; su = p2(ex - {bits}); unit = p2(-ex);
if (ex >= P.limit) {{ st = {DROP}u; break; }}
}}
}}"
    ) + "\n"
}

/// Fin commune : état et compte rendu ; `digits` : trois chiffres de tête de x et y.
pub(super) fn ending(digits: [[String; 3]; 2]) -> String {
    let mut s = String::from("state[slot] = vec4<u32>(bitcast<u32>(em), bitcast<u32>(ex), it, st);\n");
    // Les états d'abord, puis le détail (lu par l'hôte pour les seuls arrêtés).
    let _ = writeln!(s, "report[id.x] = st; let out = P.count + id.x * {DETAIL}u;");
    let values = ["it".to_string(), "bitcast<u32>(em)".into(), "bitcast<u32>(ex)".into()];
    let digits = digits.into_iter().flatten().map(|d| format!("bitcast<u32>({d})"));
    for (k, v) in values.into_iter().chain(digits).enumerate() {
        let _ = writeln!(s, "report[out + {k}u] = {v};");
    }
    s + "}\n"
}

/// Texte du noyau de `map` à `n` chiffres. `None` : une constante de rotation
/// ne tient pas dans la virgule fixe.
pub(super) fn shader(map: Map, n: usize) -> Option<String> {
    let mut g = Gen { s: String::with_capacity(64 * n * n + 8192), n };
    let bits = fx::frac_bits(n);
    let phases = if let Map::Phases(p) = map { p } else { &[] };
    g.s.push_str(&header(n));
    for (k, phase) in phases.iter().enumerate() {
        for (j, op) in phase.ops.iter().enumerate() {
            if let Op::Rot { cos_theta, sin_theta } = op {
                for (name, v) in [("rc", cos_theta), ("rs", sin_theta)] {
                    for (i, d) in fx::digits_of(&rug::Float::with_val(64, *v), n)?.iter().enumerate() {
                        put!(g, "const {name}{k}_{j}_{i} = i32({d});");
                    }
                }
            }
        }
    }
    g.s.push_str(&entry(n));
    for i in 0..n {
        put!(g, "var x{i} = zs[(lo + {i}u) * S + slot]; var y{i} = zs[(top + lo + {i}u) * S + slot];");
        put!(g, "let px{i} = cs[pt.x * top + lo + {i}u]; let py{i} = cs[P.ys + pt.y * top + lo + {i}u];");
        put!(g, "let ox{i} = cs[P.others + lo + {i}u]; let oy{i} = cs[P.others + top + lo + {i}u];");
        put!(g, "let cu{i} = select(px{i}, ox{i}, P.julia != 0u); let cv{i} = select(py{i}, oy{i}, P.julia != 0u);");
        put!(g, "if (was.w == {START}u) {{ x{i} = select(ox{i}, px{i}, P.from_point != 0u); y{i} = select(oy{i}, py{i}, P.from_point != 0u); }}");
    }
    if phases.iter().flat_map(|p| &p.ops).any(|op| matches!(op, Op::Store)) {
        for i in 0..n {
            put!(g, "var a{i} = 0; var b{i} = 0;");
        }
        put!(g, "var sn = 0.0; var se = 0.0;");
    }
    put!(g, "var xf = 0.0; var yf = 0.0; var n2 = 0.0; var nn = 0.0;");
    g.norm();
    if matches!(map, Map::Barnsley) {
        let (t, q) = (n - 1, n - 2);
        put!(g, "let cx = f32(cu{t}) + f32(cu{q}) * W; let cy = f32(cv{t}) + f32(cv{q}) * W;");
        put!(g, "let ca = sqrt(cx * cx + cy * cy) * 1.000002 + 4e-7;");
    }
    put!(g, "for (var k = 0u; k < P.steps; k++) {{");
    match map {
        Map::Phases(phases) => phases.iter().enumerate().for_each(|(k, p)| g.phase(k, p)),
        Map::Barnsley => g.barnsley(),
        Map::HalfPower(k) => g.half_power(k),
    }
    g.s.push_str(&rescale(bits));
    // Au palier suivant : unités plus grandes, plus la troncature des chiffres.
    put!(g, "if (st == {DROP}u) {{ ex -= P.drop; em = (em + 2.0 * p2(-ex)) * {UP}; }}");
    for i in 0..n {
        put!(g, "zs[(lo + {i}u) * S + slot] = x{i}; zs[(top + lo + {i}u) * S + slot] = y{i};");
    }
    g.s.push_str(&ending(["x", "y"].map(|v| [1, 2, 3].map(|b| format!("{v}{}", n - b)))));
    Some(g.s)
}

/// Mots du détail d'un pixel : itération, borne, chiffres de tête de z.
pub(super) const DETAIL: usize = 9;
pub(super) const GROUP: usize = 64;
