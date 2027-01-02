//! Noyau WGSL des GRANDES largeurs (2027-01-01) : le même calcul que `wgsl`, un
//! pixel porté par plusieurs fils et ses chiffres en mémoire PARTAGÉE du groupe.
//!
//! Déroulé, un pas à 144 chiffres demande 700 registres (255 par fil) et des
//! centaines de kilo-octets d'instructions : la carte tombe au dixième de sa vitesse
//! et la compilation prend 10 s. Ici le produit se fait par TUILES de `T × T`
//! chiffres, `2T` lectures pour `T²` produits, en boucles : le code tient dans le
//! cache et ne dépend pas de la largeur.
//!
//! Un nombre occupe `B` blocs de `T` cases ; ses `n` chiffres en occupent le haut,
//! les `pad` (de 1 à `T`) premières cases restent nulles. Un LOT est une diagonale de tuiles
//! d'un des trois produits réels ; les fils, un par bloc, les mènent en trois tours, et
//! chacun rend des chiffres, retenues propagées. Les retenues d'un bloc au suivant
//! s'ajoutent à son premier chiffre sans se propager : |chiffre| ≤ 2²⁷ + 16.
//!
//! BARNSLEY avance ici par SAUTS de [`JUMP`] pas au plus (`render::barnsley_jumps`, la
//! carte est affine par morceaux) : un produit long par saut au lieu d'un par pas.
//!
//! Les colonnes gardées sont au moins celles du processeur (deux sous le premier
//! chiffre) : même borne d'erreur.

use super::wgsl::{self, put, ABS_LIMIT, CAP, DROP, JUDGE, RUNNING, UNDECIDED, UP};
use crate::fractal::bytecode::direct_fixed::{self as fx, Map};
use crate::fractal::bytecode::{Op, Phase};
use std::fmt::Write;

/// Côté d'une tuile.
const T: usize = 12;
/// Mémoire partagée qu'un groupe peut prendre, en mots (le minimum garanti par les
/// cartes de bureau : 32 Kio).
const SHARED: usize = 32 << 10 >> 2;

/// Place d'un pixel de `map` à `n` chiffres.
struct Layout {
    /// Blocs, et fils par pixel : les lots d'un produit font alors trois tours
    /// presque égaux.
    blocks: usize,
    items: usize,
    carry: usize,
    stride: usize,
    /// Mots du facteur gardé.
    factor: usize,
    /// Pixels d'un groupe.
    pixels: usize,
}

impl Layout {
    fn new(map: Map, n: usize) -> Self {
        let phases = if let Map::Phases(p) = map { p } else { &[] };
        let blocks = (n + 1).div_ceil(T);
        let len = blocks * T;
        let stored = phases.iter().flat_map(|p| &p.ops).any(|op| matches!(op, Op::Store));
        let items = 3 * len;
        let carry = items + blocks * (2 * T + 1);
        let stride = carry + 5 * (blocks + 1);
        let factor = if stored || matches!(map, Map::Barnsley) { 3 * len } else { 0 };
        // Les fils vont par 32 : le groupe qui en laisse le moins d'oisifs.
        let waste = |p: &usize| ((p * blocks).next_multiple_of(32) * 1000 / (p * blocks), *p);
        let most = (SHARED / (stride + factor)).min(128 / blocks).max(1);
        let pixels = (1..=most).min_by_key(waste).unwrap_or(1);
        Layout { blocks, items, carry, stride, factor, pixels }
    }
}

/// Pixels d'un groupe.
pub(super) fn pixels(map: Map, n: usize) -> usize {
    Layout::new(map, n).pixels
}

/// Arrondi d'une retenue : 2²⁷.
const ROUND: &str = "134217728";

struct Gen {
    s: String,
    /// Côté de tuile, fils par pixel, blocs, cases par nombre, cases vides.
    t: usize,
    w: usize,
    blocks: usize,
    len: usize,
    pad: usize,
    /// Places des lots et des retenues.
    items: usize,
    carry: usize,
    /// Les retenues du produit sont à part.
    parked: bool,
}

impl Gen {
    fn barrier(&mut self) {
        put!(self, "workgroupBarrier();");
    }

    /// Ouvre le travail sur le bloc de ce fil, `p`, première case `at`.
    fn each_block(&mut self) {
        put!(self, "{{ let p = l; let at = o + p * {}u;", self.t);
    }

    /// Place de la retenue qui entre dans le bloc `p` de la composante `v`.
    fn carry_in(&self, v: usize) -> String {
        format!("M[o + {}u + p]", self.carry + v * (self.blocks + 1))
    }

    /// Chaîne de retenue d'un bloc : la case `c` de la composante `to` ← `value` ; la
    /// retenue sortante va au compte `v`. Les cases vides restent nulles, le chiffre de
    /// tête garde tout.
    fn chain(&mut self, v: usize, to: usize, c: usize, value: &str) {
        let (t, pad, last) = (self.t, self.pad, self.blocks - 1);
        let at = to * self.len + c;
        put!(self, "{{ let x = {value} + c{v};");
        if c + 1 == t {
            put!(self, "c{v} = select((x + {ROUND}) >> 28u, 0, p == {last}u);");
            put!(self, "M[o + {}u + p + 1u] = c{v};", self.carry + v * (self.blocks + 1));
        } else {
            put!(self, "c{v} = (x + {ROUND}) >> 28u;");
        }
        if c < pad {
            put!(self, "M[at + {at}u] = select(x - (c{v} << 28u), 0, p * {t}u < {}u); }}", pad - c);
        } else {
            put!(self, "M[at + {at}u] = x - (c{v} << 28u); }}");
        }
    }

    /// Troisième nombre ← ±x ± y. `keep` : les signes `mx`, `my` restent à x et y.
    fn total(&mut self, keep: bool) {
        let (t, l) = (self.t, self.len);
        if keep {
            // Les signes se lisent sur les chiffres que ce pas récrit.
            self.barrier();
        }
        put!(self, "if (on) {{");
        self.each_block();
        put!(self, "var c2 = 0;");
        for c in 0..t {
            let (kx, ky) = if c == 0 { (format!(" + {}", self.carry_in(0)), format!(" + {}", self.carry_in(1))) } else { Default::default() };
            put!(self, "let x{c} = ((M[at + {c}u]{kx}) ^ mx) - mx; let y{c} = ((M[at + {}u]{ky}) ^ my) - my;", l + c);
            if keep {
                put!(self, "M[at + {c}u] = x{c}; M[at + {}u] = y{c};", l + c);
            }
            self.chain(2, 2, c, &format!("x{c} + y{c}"));
        }
        if keep {
            put!(self, "{} = 0; {} = 0;", self.carry_in(0), self.carry_in(1));
        }
        put!(self, "}} }}");
        self.barrier();
    }

    /// Les lots de ce fil : produits de `M` par lui-même, ou par `A`.
    fn tiles(&mut self, square: bool) {
        // Diagonales B−1 (moitié haute seule) à 2B−2, trois produits chacune.
        // `t` et `w` : parties réelle et imaginaire de ce bloc, accumulées.
        for c in 0..self.t {
            put!(self, "t{c} = 0; w{c} = 0;");
        }
        for round in 0..3 {
            self.item(square, round);
            self.barrier();
            self.collect(round);
            self.barrier();
        }
    }

    /// Le lot de ce fil au tour `round`, rangé dans sa boîte.
    fn item(&mut self, square: bool, round: usize) {
        let (t, len, nb) = (self.t, self.len, self.blocks);
        put!(self, "if (on) {{ let q = l + {}u;", round * nb);
        put!(self, "let v = q % 3u; let d = {}u + q / 3u; let base = o + v * {len}u;", nb - 1);
        for c in 0..2 * t - 1 {
            put!(self, "var u{c} = 0li;");
        }
        let bounds = if square { "2u * i <= d" } else { "i <= d - first" };
        put!(self, "let ins = o + {}u + v * {}u;", self.carry, nb + 1);
        put!(self, "let first = d - {}u; for (var i = first; {bounds}; i++) {{", nb - 1);
        put!(self, "let a = base + i * {t}u; let b = {} + (d - i) * {t}u;", if square { "base" } else { "r + v * LEN" });
        if square {
            put!(self, "let twice = select(0u, 1u, 2u * i != d);");
        }
        for c in 0..t {
            let (mut a, mut b) = (format!("M[a + {c}u]"), format!("{}[b + {c}u]", if square { "M" } else { "A" }));
            if c == 0 {
                a += " + M[ins + i]";
                if square {
                    b += " + M[ins + d - i]";
                }
            }
            put!(self, "let a{c} = ({a}){}; let b{c} = {b};", if square { " << twice" } else { "" });
        }
        for c in 0..2 * t - 1 {
            let terms: Vec<String> =
                (0..t).filter(|&i| c >= i && c - i < t).map(|i| format!("i64(a{i}) * i64(b{})", c - i)).collect();
            put!(self, "u{c} += {};", terms.join(" + "));
        }
        put!(self, "}}");
        put!(self, "let to = o + {}u + l * {}u; var c = 0li;", self.items, 2 * t + 1);
        for c in 0..2 * t - 1 {
            if c + 1 == t {
                put!(self, "c = select(c, 0li, d == {}u);", nb - 1);
            }
            put!(self, "{{ let x = u{c} + c; c = (x + {ROUND}li) >> 28u; M[to + {c}u] = (i32(x) << 4u) >> 4u; }}");
        }
        put!(self, "{{ let x = c; c = (x + {ROUND}li) >> 28u; M[to + {}u] = (i32(x) << 4u) >> 4u; M[to + {}u] = i32(c); }}", 2 * t - 1, 2 * t);
        put!(self, "}}");
    }

    /// Ce que le bloc `l` prend aux lots du tour. Sa case `m` vient de la colonne
    /// `m + B·T − 1` : le lot (v, diagonale B−1+l) à partir de T−1, le suivant à partir
    /// de −1, et les deux retenues du précédent.
    fn collect(&mut self, round: usize) {
        let (t, nb) = (self.t, self.blocks);
        let (from, to) = (round * nb, (round + 1) * nb);
        put!(self, "if (on) {{ let last = min({to}u, 3u * l + 6u);");
        put!(self, "for (var q = max({from}u, 3u * max(l, 1u) - 3u); q < last; q++) {{");
        // Produits dans l'ordre x², y², (x + y)² : réel p − q, imaginaire r − p − q.
        put!(self, "let v = q % 3u; let d = q / 3u; let re = select(select(0, -1, v == 1u), 1, v == 0u); let im = select(-1, 1, v == 2u);");
        put!(self, "let box = o + {}u + (q - {from}u) * {}u;", self.items, 2 * t + 1);
        put!(self, "if (d < l) {{");
        for c in 0..2 {
            put!(self, "{{ let x = M[box + {}u]; t{c} += re * x; w{c} += im * x; }}", 2 * t - 1 + c);
        }
        put!(self, "}} else {{ let at = box + (l + 1u - d) * {t}u;");
        put!(self, "if (d == l) {{ let x = M[at - 1u]; t0 += re * x; w0 += im * x; }}");
        for c in 1..t {
            put!(self, "{{ let x = M[at + {}u]; t{c} += re * x; w{c} += im * x; }}", c - 1);
        }
        put!(self, "}} }} }}");
    }

    /// x, y ← le produit assemblé, plus `c` si `add` ; `park` : ses retenues vont à part,
    /// [`Self::sum`] suit.
    fn combine(&mut self, add: bool, park: bool) {
        let k = if park { 3 } else { 0 };
        put!(self, "if (on) {{");
        self.each_block();
        put!(self, "var c{k} = 0; var c{} = 0;", k + 1);
        for c in 0..self.t {
            let of = |name: &str| if add { format!(" + {name}{c}") } else { String::new() };
            self.chain(k, 0, c, &format!("t{c}{}", of("cu")));
            self.chain(k + 1, 1, c, &format!("w{c}{}", of("cv")));
        }
        put!(self, "}} }}");
        self.barrier();
    }

    /// `±z + c`, retenues de z lues à part.
    fn sum(&mut self) {
        let (t, l) = (self.t, self.len);
        // D'autres fils lisent peut-être encore les signes.
        self.barrier();
        put!(self, "if (on) {{");
        self.each_block();
        put!(self, "var c0 = 0; var c1 = 0;");
        put!(self, "let kx = {}; let ky = {};", self.carry_in(3), self.carry_in(4));
        for c in 0..t {
            put!(self, "let x{c} = ((M[at + {}u]{}) ^ mx) - mx;", c, if c == 0 { " + kx" } else { "" });
            put!(self, "let y{c} = ((M[at + {}u]{}) ^ my) - my;", l + c, if c == 0 { " + ky" } else { "" });
            self.chain(0, 0, c, &format!("x{c} + cu{c}"));
            self.chain(1, 1, c, &format!("y{c} + cv{c}"));
        }
        put!(self, "}} }}");
        self.barrier();
    }

    /// `xf`, `yf`, `n2` et `nn`, un majorant de |z|.
    fn norm(&mut self) {
        let l = self.len;
        let digit = |k: usize| format!("f32(M[o + {k}u])");
        put!(self, "xf = {} + {} * W; yf = {} + {} * W;", digit(l - 1), digit(l - 2), digit(2 * l - 1), digit(2 * l - 2));
        put!(self, "n2 = xf * xf + yf * yf; nn = sqrt(n2) * 1.000002 + 2e-7;");
    }

    /// Signe qui rend positive la composante `c`. Quatre chiffres de tête nuls mais pas
    /// tous : laissé à l'hôte. (Une retenue en attente ne touche pas ces quatre-là.)
    fn abs(&mut self, c: usize) {
        let (l, pad, nb) = (self.len, self.pad, self.blocks);
        let (at, k) = (c * l, if self.parked { 3 + c } else { c });
        put!(self, "if (on) {{ var h = M[o + {}u];", at + l - 4);
        for i in l - 3..l {
            put!(self, "{{ let x = M[o + {}u]; h = select(h, x, x != 0); }}", at + i);
        }
        put!(self, "if (h == 0) {{ var any = 0; for (var i = {}u; i < {}u; i++) {{ any |= M[o + i]; }}", at + pad, at + l - 4);
        put!(self, "for (var p = 0u; p < {nb}u; p++) {{ any |= {}; }}", self.carry_in(k));
        put!(self, "if (any != 0) {{ st = {UNDECIDED}u; on = false; }} }}");
        put!(self, "{} = h >> 31u; }}", ["mx", "my"][c]);
    }

    /// Fin d'une phase : compte, évasion, erreur, plafond.
    fn judge(&mut self, phase: usize) {
        put!(self, "if (on) {{");
        self.norm();
        put!(self, "if (!(n2 < P.near2) || !(em * su < {ABS_LIMIT})) {{ st = {}u; on = false; }}", JUDGE + phase as u32);
        put!(self, "else if (it >= P.itmax) {{ st = {CAP}u; on = false; }} }}");
    }

    fn phase(&mut self, k: usize, phase: &Phase) {
        put!(self, "{{ var mx = 0; var my = 0;");
        let (mut fresh, mut added) = (true, false);
        // Suite du produit `j` : `Add` aussitôt, ou après de seuls changements de signe.
        let follows = |j: usize| {
            let signs = phase.ops[j + 1..].iter().take_while(|op| matches!(op, Op::AbsX | Op::AbsY | Op::NegX | Op::NegY)).count();
            let add = matches!(phase.ops.get(j + 1 + signs), Some(Op::Add));
            (add && signs == 0, add && signs > 0)
        };
        for (j, op) in phase.ops.iter().enumerate() {
            if !fresh && matches!(op, Op::Sqr | Op::Mul | Op::Rot { .. } | Op::Store) {
                self.norm();
                fresh = true;
            }
            match op {
                Op::Sqr => {
                    let park;
                    (added, park) = follows(j);
                    put!(self, "if (on) {{ em = (em * (2.0 * nn + em * su) + LOCAL * unit) * {UP}; }}");
                    self.total(false);
                    self.tiles(true);
                    self.combine(added, park);
                    self.parked = park;
                    put!(self, "mx = 0; my = 0;");
                    fresh = false;
                }
                Op::Store => {
                    self.total(true);
                    self.copy();
                    put!(self, "mx = 0; my = 0; sn = nn; se = em;");
                }
                Op::Mul => {
                    put!(self, "if (on) {{ em = (em * (sn + se * su) + nn * se + LOCAL * unit) * {UP}; }}");
                    self.total(true);
                    self.tiles(false);
                    let park;
                    (added, park) = follows(j);
                    self.combine(added, park);
                    self.parked = park;
                    put!(self, "mx = 0; my = 0;");
                    fresh = false;
                }
                // (Refusé par `supported`.)
                Op::Rot { .. } => {}
                Op::AbsX => self.abs(0),
                Op::AbsY => self.abs(1),
                Op::NegX => put!(self, "mx = ~mx;"),
                Op::NegY => put!(self, "my = ~my;"),
                Op::Add => {
                    if !std::mem::take(&mut added) {
                        if !std::mem::take(&mut self.parked) {
                            self.park();
                        }
                        self.sum();
                    }
                    put!(self, "if (on) {{ em = (em + LOCAL * unit) * {UP}; }}");
                }
            }
        }
        put!(self, "it += u32(on); }}");
        self.judge(k);
    }

    /// Retenues de x et y mises à part, pour [`Self::sum`].
    fn park(&mut self) {
        put!(self, "if (on) {{");
        self.each_block();
        put!(self, "{} = {}; {} = {}; }} }}", self.carry_in(3), self.carry_in(0), self.carry_in(4), self.carry_in(1));
        self.barrier();
    }

    /// Les trois nombres, gardés comme facteur.
    fn copy(&mut self) {
        put!(self, "if (on) {{");
        self.each_block();
        put!(self, "for (var v = 0u; v < {}u; v += {}u) {{ for (var c = 0u; c < {}u; c++) {{", 3 * self.len, self.len, self.t);
        put!(self, "A[r + p * {}u + v + c] = M[at + v + c]; }} }}", self.t);
        put!(self, "A[r + p * {}u + {}u] += {}; }} }}", self.t, 2 * self.len, self.carry_in(2));
        self.barrier();
    }

    /// Case `c` du nombre `v` (0 : x, 1 : y) de la puissance `k`, pour le bloc `l`.
    fn power(&self, k: &str, v: usize, c: usize) -> String {
        format!("pw[((slot * P.jump + {k} - 1u) * 2u + {v}u) * top + lo + l * {}u + {c}u - {}u]", self.t, self.pad)
    }

    /// Puissances `c¹…c^J` du pixel, une fois pour toutes à pleine largeur (M tient `c`
    /// au départ), puis M ← départ de l'orbite.
    fn powers(&mut self) {
        let (t, len, pad) = (self.t, self.len, self.pad);
        put!(self, "if (P.build != 0u) {{ for (var k = 1u; k <= P.jump; k++) {{");
        // Au tour k : rangée, puis multipliée par `c` (gardé dans A).
        put!(self, "if (on) {{");
        for c in 0..t {
            let guard = if c < pad { format!("if (l * {t}u >= {}u) ", pad - c) } else { String::new() };
            for v in 0..2 {
                let carry = if c == 0 { format!(" + {}", self.carry_in(v).replace("+ p]", "+ l]")) } else { String::new() };
                put!(self, "{guard}{{ {} = M[o + {}u + l * {t}u]{carry}; }}", self.power("k", v, c), v * len + c);
            }
        }
        put!(self, "}} {{ let mx = 0; let my = 0;");
        self.total(false);
        put!(self, "}}");
        self.tiles(false);
        self.combine(false, false);
        put!(self, "}}");
        // Départ : z = c (Julia : le point), sans retenue.
        put!(self, "if (on) {{ for (var i = l; i < {len}u; i += {}u) {{ var x = 0; var y = 0; if (i >= {pad}u) {{ x = cs[sx + i]; y = cs[sy + i]; }}", self.w);
        put!(self, "M[o + i] = x; M[o + {len}u + i] = y; }} {} = 0; {} = 0; }}", self.carry_in(0).replace("+ p]", "+ l]"), self.carry_in(1).replace("+ p]", "+ l]"));
        self.barrier();
        put!(self, "}}");
    }

    /// Barnsley, `m` pas d'un coup (`render::barnsley_jumps`, mêmes signes lus sur une
    /// orbite courte — ici f32 — et même compte) :
    /// `z ← cᵐ·z − Σ sⱼ·cᵐ⁻ʲ`. Le saut s'arrête avant un signe ou une évasion que la f32 ne
    /// tranche pas ; le premier signe se lit sur la valeur longue, indécis : hôte.
    fn jump(&mut self) {
        let (t, l, pad) = (self.t, self.len, self.pad);
        let digit = |k: usize| format!("f32(M[o + {k}u])");
        put!(self, "var m = 0u; var signs = 0u; if (on) {{");
        put!(self, "let xv = {} + W * ({} + W * {});", digit(l - 1), digit(l - 2), digit(l - 3));
        put!(self, "if (!(abs(xv) * 0.999999 > em * su * 1.000001 + 1e-15)) {{ st = {UNDECIDED}u; on = false; }}");
        put!(self, "var x = xv; var y = yf; let most = min(P.jump, P.itmax - it);");
        // (Les parties entières d'un produit tiennent alors dans un i32.)
        // Lecture : arrondis et chiffres laissés. Puis, à chaque pas, celui de `z ∓ 1`, de
        // `c`, des produits et de la somme : moins de 16 unités f32, composantes comprises.
        put!(self, "var err = em * su * 1.000002 + 2.5e-7 * (abs(x) + abs(y) + 1.0);");
        put!(self, "var pow = 1.0; var fresh = 0.0; var sum = 0.0;");
        put!(self, "while (m < most) {{ if (m > 0u) {{");
        put!(self, "if (!(sqrt(x * x + y * y) * 1.000001 + err < near) || err > {SHADOW_MAX} || abs(x) <= err || pow * ca * (nn + 1.0) > 6.7e7) {{ break; }} }}");
        put!(self, "let up = x > 0.0; signs |= u32(up) << m; let u = x + select(1.0, -1.0, up);");
        put!(self, "let px = u * cx - y * cy; let py = u * cy + y * cx;");
        put!(self, "err = (err + 1e-6 * (abs(u) + abs(y) + 1e-3)) * ca * 1.000002; x = px; y = py;");
        // Erreur de cᵐ en unités, et somme de celles des m premières : troncature de `c`,
        // puis un produit par puissance ; 1,5 par chiffres abandonnés au palier.
        put!(self, "fresh = select((fresh * ca + 2.0 * pow + LOCAL) * {UP}, 2.0, m == 0u); pow *= ca * {UP}; sum += fresh + 1.5; m++; }}");
        put!(self, "if (on) {{ em = (em * pow + ((nn + 1.0) * (fresh + 1.5) + sum + LOCAL) * unit) * 1.00001; }}");
        // Multiplicateur.
        put!(self, "if (on && m != loaded) {{");
        for c in 0..t {
            let guard = if c < pad { format!("if (l * {t}u >= {}u) ", pad - c) } else { String::new() };
            put!(self, "{{ var u = 0; var v = 0; {guard}{{ u = {}; v = {}; }}", self.power("m", 0, c), self.power("m", 1, c));
            put!(self, "let at = r + l * {t}u + {c}u; A[at] = u; A[at + {l}u] = v; A[at + {}u] = u + v; }}", 2 * l);
        }
        put!(self, "loaded = m; }} }}");
        put!(self, "{{ let mx = 0; let my = 0;");
        self.total(false);
        put!(self, "}}");
        self.tiles(false);
        // Puissances signées : 15 chiffres tiennent dans un i32.
        put!(self, "if (on) {{ let p = l;");
        for c in 0..t {
            put!(self, "var g{c} = i64(t{c}); var h{c} = i64(w{c});");
        }
        put!(self, "for (var k = 1u; k <= m; ) {{");
        for c in 0..t {
            put!(self, "var a{c} = 0; var b{c} = 0;");
        }
        put!(self, "let end = min(m, k + 14u); for (; k <= end; k++) {{ let s = -i32((signs >> (m - k)) & 1u);");
        for c in 0..t {
            let guard = if c < pad { format!("if (l * {t}u >= {}u) ", pad - c) } else { String::new() };
            put!(self, "{guard}{{ a{c} += ({} ^ s) - s; b{c} += ({} ^ s) - s; }}", self.power("k", 0, c), self.power("k", 1, c));
        }
        put!(self, "}}");
        for c in 0..t {
            put!(self, "g{c} += i64(a{c}); h{c} += i64(b{c});");
        }
        put!(self, "}} var c0 = 0li; var c1 = 0li; let at = o + l * {t}u;");
        for c in 0..t {
            for (v, g) in ["g", "h"].into_iter().enumerate() {
                let to = v * l + c;
                put!(self, "{{ let x = {g}{c} + c{v}; c{v} = (x + {ROUND}li) >> 28u;");
                let digit = "(i32(x) << 4u) >> 4u";
                if c + 1 == t {
                    // Le chiffre de tête garde tout.
                    put!(self, "if (l == {}u) {{ M[at + {to}u] = i32(x); }} else {{ M[at + {to}u] = {digit}; }}", self.blocks - 1);
                    put!(self, "M[o + {}u + l + 1u] = select(i32(c{v}), 0, l == {}u); }}", self.carry + v * (self.blocks + 1), self.blocks - 1);
                } else if c < pad {
                    put!(self, "M[at + {to}u] = select({digit}, 0, l * {t}u < {}u); }}", pad - c);
                } else {
                    put!(self, "M[at + {to}u] = {digit}; }}");
                }
            }
        }
        put!(self, "it += m; }}");
        self.barrier();
        self.judge(0);
    }
}

/// Pas au plus dans un saut de Barnsley (mesuré : 2,57 s à 12, 2,77 à 8, 2,87 à 16).
pub(super) const JUMP: u32 = 12;
/// Erreur f32 au-delà de laquelle un saut s'arrête.
const SHADOW_MAX: f32 = 1.0 / 256.0;

/// Le noyau par tuiles existe-t-il pour cette carte ?
pub(super) fn supported(map: Map) -> bool {
    match map {
        Map::Phases(phases) => phases.iter().all(|p| p.ops.iter().all(|op| !matches!(op, Op::Rot { .. }))),
        Map::Barnsley => true,
        Map::HalfPower(_) => false,
    }
}

/// Texte du noyau de `map` à `n` chiffres.
pub(super) fn shader(map: Map, n: usize) -> String {
    let Layout { blocks, items, carry, stride, factor, pixels: px } = Layout::new(map, n);
    let (t, w, len) = (T, blocks, blocks * T);
    let pad = len - n;
    let phases = if let Map::Phases(p) = map { p } else { &[] };
    let mut g = Gen { s: String::with_capacity(1 << 16), t, w, blocks, len, pad, items, carry, parked: false };
    let stored = phases.iter().flat_map(|p| &p.ops).any(|op| matches!(op, Op::Store));
    let barnsley = matches!(map, Map::Barnsley);
    g.s.push_str(&wgsl::header(n));
    if barnsley {
        put!(g, "@group(0) @binding(7) var<storage, read_write> pw: array<i32>;");
    }
    put!(g, "const LEN = {len}u; var<workgroup> M: array<i32, {}>;", px * stride);
    if factor > 0 {
        put!(g, "var<workgroup> A: array<i32, {}>;", px * factor);
    }
    put!(
        g,
        "@compute @workgroup_size({}) fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) me: u32) {{
let l = me % {w}u; let mine = me / {w}u; let id = group.x * {px}u + mine; let o = mine * {stride}u; let r = mine * {}u;
let there = id < P.count; let slot = list[select(0u, id, there)]; let S = P.slots; let lo = P.lo; let top = lo + {n}u;
let was = state[slot];
// Plusieurs envois se suivent sans l'hôte : seul le premier reprend un arrêté.
let live = there && (P.first != 0u || was.w == {RUNNING}u); var on = live;
var em = bitcast<f32>(was.x); var ex = bitcast<i32>(was.y); var it = was.z; var st = {RUNNING}u;
let pt = at_[slot]; var su = p2(ex - {}); var unit = p2(-ex);",
        px * w,
        3 * len,
        fx::frac_bits(n)
    );
    // Adresses des nombres, décalées des cases vides (en entiers modulo 2³²).
    put!(g, "let px = pt.x * top + lo - {pad}u; let py = P.ys + pt.y * top + lo - {pad}u;");
    put!(g, "let ox = P.others + lo - {pad}u; let oy = P.others + top + lo - {pad}u;");
    put!(g, "let cx_at = select(px, ox, P.julia != 0u); let cy_at = select(py, oy, P.julia != 0u);");
    put!(g, "let sx = select(ox, px, P.from_point != 0u); let sy = select(oy, py, P.from_point != 0u);");
    put!(g, "if (live) {{ for (var i = l; i < {len}u; i += {w}u) {{ var x = 0; var y = 0; if (i >= {pad}u) {{");
    let begin = if barnsley { ["select(sx, cx_at, P.build != 0u)", "select(sy, cy_at, P.build != 0u)"] } else { ["sx", "sy"] };
    put!(g, "if (was.w == {}u) {{ x = cs[{} + i]; y = cs[{} + i]; }}", wgsl::START, begin[0], begin[1]);
    put!(g, "else {{ x = zs[(lo + i - {pad}u) * S + slot]; y = zs[(top + lo + i - {pad}u) * S + slot]; }} }}");
    put!(g, "M[o + i] = x; M[o + {len}u + i] = y; }} }}");
    put!(g, "for (var i = l + {}u; i < {stride}u; i += {w}u) {{ M[o + i] = 0; }}", carry);
    // `c` : le bloc de ce fil, en registres (relu à chaque pas, il faisait tout le temps).
    for c in 0..t {
        put!(g, "var t{c} = 0; var w{c} = 0; var cu{c} = 0; var cv{c} = 0; if (l * {t}u + {c}u >= {pad}u) {{ cu{c} = cs[cx_at + l * {t}u + {c}u]; cv{c} = cs[cy_at + l * {t}u + {c}u]; }}");
    }
    if stored {
        put!(g, "var sn = 0.0; var se = 0.0;");
    }
    put!(g, "var xf = 0.0; var yf = 0.0; var n2 = 0.0; var nn = 0.0;");
    if barnsley {
        // Les trois nombres de `c` : somme non normalisée, chiffres ≤ 2²⁸.
        put!(g, "for (var i = l; i < {len}u; i += {w}u) {{ var u = 0; var v = 0; if (i >= {pad}u) {{ u = cs[cx_at + i]; v = cs[cy_at + i]; }}");
        put!(g, "A[r + i] = u; A[r + {len}u + i] = v; A[r + {}u + i] = u + v; }}", 2 * len);
    }
    g.barrier();
    if barnsley {
        let digit = |k: usize| format!("f32(A[r + {k}u])");
        put!(g, "let cx = {} + {} * W; let cy = {} + {} * W;", digit(len - 1), digit(len - 2), digit(2 * len - 1), digit(2 * len - 2));
        put!(g, "let ca = sqrt(cx * cx + cy * cy) * 1.000002 + 4e-7; var loaded = 1u; let near = sqrt(P.near2) * 0.999999;");
        g.powers();
    }
    g.norm();
    put!(g, "for (var k = 0u; k < P.steps; k++) {{");
    match map {
        Map::Phases(phases) => phases.iter().enumerate().for_each(|(k, p)| g.phase(k, p)),
        _ => g.jump(),
    }
    put!(
        g,
        "if (on && em >= 1.0995116e12) {{
em *= 9.094947e-13; ex += 40; su = p2(ex - {}); unit = p2(-ex);
if (ex >= P.limit) {{ st = {DROP}u; on = false; }}
}} }}
if (st == {DROP}u) {{ ex -= P.drop; em = (em + 2.0 * p2(-ex)) * {UP}; }}
if (live) {{ for (var i = l; i < {n}u; i += {w}u) {{ var x = M[o + {pad}u + i]; var y = M[o + {}u + i];
let p = (i + {pad}u) / {t}u; if (p * {t}u == i + {pad}u) {{ x += {}; y += {}; }}
zs[(lo + i) * S + slot] = x; zs[(top + lo + i) * S + slot] = y; }}
if (l == 0u) {{",
        fx::frac_bits(n),
        len + pad,
        g.carry_in(0),
        g.carry_in(1)
    );
    let digit = |c: usize, back: usize| format!("M[o + {}u]", c * len + len - back);
    let ending = wgsl::ending([0, 1].map(|c| [1, 2, 3].map(|b| digit(c, b)))).replace("id.x", "id");
    g.s.push_str(&ending);
    put!(g, "}} }}");
    // (`at` est ici la place d'un bloc.)
    g.s.replace("> at: array", "> at_: array")
}
