//! Pas `z ← z² + c` de l'orbite de référence en VIRGULE FIXE vectorielle, découpé
//! en étages.
//!
//! Un nombre est une suite de chiffres SIGNÉS de 49 bits rangés dans des f64. Le
//! produit exact de deux chiffres sort en deux FMA (partie haute, partie basse),
//! quatre produits de front : six fois ce qu'un `mpn_mul` tire du même cœur, et
//! les sommes de chiffres signés n'ont ni signe à traiter ni retenue à propager
//! sur toute la longueur.
//!
//! `z` est une somme de blocs `z = z₀ + z₁ + … + z_m` de quelques chiffres. Un bloc
//! porte en tête un à quatre chiffres de garde qui recouvrent les derniers du bloc
//! précédent.
//! L'étage i calcule
//!
//! ```text
//! zᵢ·(2·(z₀+…+zᵢ₋₁) + zᵢ) + rᵢ₋₁      (+ c à l'étage 0)
//! ```
//!
//! garde les chiffres de son bloc et passe le reste `rᵢ` à l'étage suivant. La
//! somme des étages est `z² + c` ; rien ne remonte d'un étage vers le précédent :
//! les retenues s'accumulent dans les chiffres de garde. Chaque étage ne dépend
//! donc que de ses prédécesseurs, et ils avancent à la chaîne sur des cœurs
//! différents (`orbit_pipe`) sans payer un aller-retour entre cœurs à chaque pas.
//!
//! Un bloc grossit avec l'amplification de l'orbite. Quand ses chiffres de garde
//! sont pleins ([`ROOM`]), le tronçon s'arrête et `z` est redécoupé.
//!
//! Erreur d'un pas : seules les colonnes de produits sous le chiffre `n` sont
//! omises. Une colonne a au plus `n + 2m·g` produits (`m` étages, `g` gardes), chacun sous 2¹⁰⁰ unités de
//! colonne, trois fois ; leur somme, suite géométrique de raison 2⁻⁴⁹, reste sous
//! `(n + 2m·g)·2⁵ · 2^-49(n−1)`. [`digits`] prend assez de chiffres pour qu'elle
//! reste sous `2^-(bits+8)`.
//!
//! Positions : le chiffre `p` pèse `2^-49p`, `p = 0` est la partie entière. Rangés
//! poids fort d'abord.

use rug::{integer::Order, Assign, Complex, Float, Integer};

use super::orbit_kernel::{blend, cross, square, PAD};
pub(super) use super::orbit_kernel::MAX_DIGITS;

/// Bits d'un chiffre.
pub(super) const RADIX: usize = 49;
/// Un bloc dont le premier chiffre atteint `2^ROOM` arrête le tronçon.
const ROOM: f64 = (1u64 << 40) as f64;
/// Pas d'avance au plus entre deux étages (puissance de 2).
pub(super) const RING: usize = 16;
/// Étages au plus.
pub(super) const MAX_STAGES: usize = 6;

/// Chiffres de garde au plus en tête d'un bloc.
pub(super) const MAX_GUARD: usize = 4;
/// Chiffres à partir desquels un découpage en étages peut payer.
const SPLIT: usize = 20;

/// Bits d'amplification que `guard` chiffres de garde encaissent.
pub(super) fn room(guard: usize) -> usize {
    RADIX * (guard - 1) + 40
}

/// Bits perdus sous le dernier chiffre : 2⁵ et le nombre de produits d'une colonne.
fn noise(n: usize) -> i64 {
    let guards = if n < SPLIT { 0 } else { 2 * MAX_STAGES * MAX_GUARD };
    5 + 8 + (n + guards).ilog2() as i64 + 1
}

/// Bits que `n` chiffres de fraction garantissent, pour `|c| ≥ 2^-small`.
pub(super) fn bits_of(n: usize, small: i64) -> i64 {
    (n as i64 - 1) * RADIX as i64 - noise(n) - small
}

/// Chiffres de fraction pour une orbite à `bits` bits.
pub(super) fn digits(bits: i64, small: i64) -> usize {
    let mut n = ((bits + small).max(0) as usize / RADIX + 1).max(6);
    while bits_of(n, small) < bits {
        n += 1;
    }
    rounded(n)
}

/// Largeur employée : les colonnes se calculent par quatre, et un découpage neuf à
/// chaque chiffre perdu coûterait plus que quelques chiffres de trop.
pub(super) fn rounded(n: usize) -> usize {
    n | if n < 64 { 3 } else if n < 160 { 7 } else { 15 }
}

/// Le processeur a les instructions du noyau.
pub(super) fn supported() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

// ------------------------------------------------------------------ conversions

/// `v` arrondi vers le bas à `2^-49n`, en `n + 1` chiffres signés.
fn to_digits(v: &Float, n: usize, out: &mut [f64]) {
    let scaled = Float::with_val(v.prec(), v << (RADIX * n) as u32);
    let (i, _) = scaled.to_integer_round(rug::float::Round::Down).expect("finite orbit point");
    let words = i.to_digits::<u64>(Order::Lsf);
    let minus = i < 0;
    let word = |k: usize| words.get(k).copied().unwrap_or(0);
    let mut carry = 0i64;
    for (k, o) in out[..n + 1].iter_mut().rev().enumerate() {
        let (at, s) = (k * RADIX / 64, k * RADIX % 64);
        let d = if s == 0 { word(at) } else { word(at) >> s | word(at + 1) << (64 - s) };
        let d = (d & ((1 << RADIX) - 1)) as i64 + carry;
        carry = (d >= 1 << (RADIX - 1)) as i64;
        let d = (d - (carry << RADIX)) as f64;
        *o = if minus { -d } else { d };
    }
}

/// Valeur exacte de chiffres signés (`chiffres[0]` en position 0), à `prec` bits.
fn to_float(d: &[i64], prec: u32) -> Float {
    let n = d.len() - 1;
    // Chiffres ramenés entre 0 et 2⁴⁹ ; celui de tête garde le signe.
    let pack = |flip: i64| {
        let mut words = vec![0u64; (n + 2) * RADIX / 64 + 2];
        let mut carry = 0i64;
        for (k, &x) in d.iter().rev().enumerate() {
            let v = flip * x + carry;
            carry = v >> RADIX;
            let low = (v & ((1 << RADIX) - 1)) as u64;
            let (at, s) = (k * RADIX / 64, k * RADIX % 64);
            words[at] |= low << s;
            if s > 64 - RADIX {
                words[at + 1] |= low >> (64 - s);
            }
        }
        (words, carry)
    };
    let (words, carry) = pack(1);
    let (words, top, minus) = if carry < 0 {
        let (w, c) = pack(-1);
        (w, c, true)
    } else {
        (words, carry, false)
    };
    let mut i = Integer::from_digits(&words, Order::Lsf);
    if top != 0 {
        i += Integer::from(top) << (RADIX * (n + 1)) as u32;
    }
    Float::with_val(prec, if minus { -i } else { i }) >> (RADIX * n) as u32
}

// ------------------------------------------------------------------ lecture

/// Une composante lue : `m·2^e` (`m` en [½, 1)) arrondi au plus près, et le reste
/// à la même échelle.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Part {
    pub m: f64,
    pub lo: f64,
    pub e: i32,
}

/// Les premiers chiffres d'une composante : `Σ d[i]·2^(e − 49i)`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Digits {
    pub d: [f64; 7],
    pub e: i32,
}

impl Digits {
    pub fn to_float(self) -> Float {
        let d = self.d.map(|x| x as i64);
        let f = to_float(&d, 343);
        if self.e >= 0 { f << self.e as u32 } else { f >> self.e.unsigned_abs() }
    }
}

/// Un point de l'orbite.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Point {
    pub re: Part,
    pub im: Part,
    /// Remplis si le découpage les demande.
    pub digits: [Digits; 2],
    /// Faux si une composante est trop petite pour les blocs lus : le tronçon
    /// s'arrête là et le point se lit sur `z` entier.
    pub known: bool,
}

/// Lit `v`. Ce qui manque sous son dernier chiffre vaut moins de 2⁴¹ fois
/// l'unité de celui-ci : au moins deux chiffres pleins de marge.
#[inline(always)]
fn read(v: &[f64], digits: Option<&mut Digits>) -> Option<Part> {
    let j = v.iter().position(|&x| x != 0.0)?;
    if j + if digits.is_some() { 8 } else { 5 } > v.len() {
        return None;
    }
    const U: f64 = 1.0 / (1u64 << RADIX) as f64;
    let two_sum = |a: f64, b: f64| {
        let s = a + b;
        let t = s - a;
        (s, (a - (s - t)) + (b - t))
    };
    let (c, e1) = two_sum(v[j + 2] * (U * U), v[j + 3] * (U * U * U));
    let (b, e2) = two_sum(v[j + 1] * U, c);
    let (a, e3) = two_sum(v[j], b);
    let (hi, lo) = two_sum(a, e3 + (e2 + e1));
    let x = ((hi.to_bits() >> 52) & 0x7ff) as i32 - 1022;
    let scale = f64::from_bits(((1023 - x) as u64) << 52);
    let at = -((RADIX * j) as i32);
    if let Some(d) = digits {
        *d = Digits { d: std::array::from_fn(|i| v[j + i]), e: at };
    }
    Some(Part { m: hi * scale, lo: lo * scale, e: at + x })
}

// ------------------------------------------------------------------ étages

/// Un étage : géométrie et mémoire. `hist` et `msg` sont lus par d'autres fils,
/// jamais pendant que cet étage écrit la même case (cf. `orbit_pipe`).
struct Stage {
    /// Positions `s..=e` du bloc ; les gardes sont les premières, sauf au premier.
    s: usize,
    e: usize,
    /// Dernière position de la somme des blocs transmise à l'étage suivant.
    t: usize,
    /// Points gardés, moins un (puissance de 2 moins un) ; deux composantes
    /// chacun, bordées de zéros au premier étage, où elles sont les deux facteurs.
    keep: usize,
    pad: usize,
    hist: Vec<f64>,
    /// `RING` messages : reste (x, y), à partir du `s` suivant, puis somme des
    /// blocs (x, y).
    msg: Vec<f64>,
    work: Vec<f64>,
}

fn round4(n: usize) -> usize {
    n.next_multiple_of(4)
}

impl Stage {
    /// Pas d'une composante dans l'historique.
    fn block(&self) -> usize {
        round4(self.e - self.s + 1) + 2 * self.pad
    }

    /// Début de la composante `x` du point `k` dans l'historique.
    #[inline(always)]
    fn at(&self, k: usize, x: usize) -> usize {
        ((k & self.keep) * 2 + x) * self.block() + self.pad
    }

    /// Tailles du reste et de la somme dans un message, pour `n` chiffres.
    fn parts(&self, n: usize) -> (usize, usize) {
        (round4(n - self.e + MAX_GUARD + 3), round4(self.t + 1))
    }

    fn message(&self, n: usize) -> usize {
        let (r, z) = self.parts(n);
        (2 * (r + z)).next_multiple_of(16)
    }
}

/// Découpage de `n` chiffres de fraction, et tout ce que les étages écrivent.
pub(super) struct Plan {
    pub n: usize,
    /// Chiffres de garde de chaque bloc.
    pub guard: usize,
    c: [Vec<f64>; 2],
    stages: Vec<Stage>,
    /// Étage dont la somme des blocs suffit à lire le point.
    pub reader: usize,
    /// Une composante identiquement nulle se lit 0.
    real: bool,
    digits: bool,
}

/// Accès partagé d'un étage à ses voisins (cf. `orbit_pipe`).
pub(super) struct Shared(*const Plan, [Buffers; MAX_STAGES]);

// Les descripteurs des étages restent immuables pendant le tronçon. Seules
// les zones de données pointées sont modifiées, chacune par son étage.
#[derive(Clone, Copy)]
struct Buffers {
    hist: *mut f64,
    msg: *mut f64,
    work: *mut f64,
}

// SAFETY : chaque étage n'écrit que ses propres tampons ; les lectures croisées
// sont ordonnées par les compteurs d'`orbit_pipe`.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Cycles d'un pas de l'étage `s..=e` : cinq par quadruple triplet de produits.
/// Sommés sur une quarantaine de groupes de colonnes : un découpage est refait
/// chaque fois que la précision descend.
fn cost(n: usize, s: usize, e: usize) -> usize {
    let rows = |k: usize| {
        if s == 0 {
            (k / 2).saturating_sub(k.saturating_sub(e)) + 2 * (k / 2 <= e) as usize
        } else {
            (e.min(k + 3) + 1).saturating_sub(k.saturating_sub(e.min(n - s)).max(s))
        }
    };
    let every = ((n - s) / 160 + 1) | 1;
    (s + every / 2 * 4..=n).step_by(4 * every).map(|k| 5 * rows(k) + 20).sum::<usize>() * every + 90
}

/// Coupes `e₀ < e₁ < … = n`, `most` étages au plus : le moins tant qu'un de plus ne gagne pas un
/// dixième. Ne dépend que de `n` et des gardes, donc
/// l'orbite aussi.
pub(super) fn cuts(n: usize, guard: usize, most: usize) -> Vec<usize> {
    let try_with = |count: usize, limit: usize| -> Option<Vec<usize>> {
        let (mut out, mut s) = (Vec::new(), 0);
        loop {
            if out.len() == count {
                return None;
            }
            // Le coût croît avec `e`.
            let (mut low, mut high) = (s + guard + 2, n + 1);
            if low > n || cost(n, s, low) > limit {
                return None;
            }
            while high - low > 1 {
                let mid = (low + high) / 2;
                if cost(n, s, mid) <= limit {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            // Pas de dernier bloc trop court.
            let e = if low < n && n - low < 3 { n - 3 } else { low };
            if e < s + guard + 2 {
                return None;
            }
            out.push(e);
            if e == n {
                return Some(out);
            }
            s = e + 1 - guard;
        }
    };
    let (mut best, mut price) = (vec![n], cost(n, 0, n));
    for count in 2..=if n < SPLIT { 1 } else { most.min(n / 5) } {
        let (mut low, mut high) = (0, price);
        let mut found = None;
        while high - low > 4 {
            let mid = (low + high) / 2;
            match try_with(count, mid) {
                Some(c) => (found, high) = (Some(c), mid),
                None => low = mid,
            }
        }
        // À la chaîne : messages, et cœurs moins rapides quand tous travaillent.
        let real = high * 27 / 20 + 300 + 250 * count;
        if let Some(c) = found.filter(|_| real * 10 < price * 9) {
            (best, price) = (c, real);
        }
    }
    best
}

impl Plan {
    pub fn new(c: &Complex, n: usize, guard: usize, most: usize, real: bool, digits: bool) -> Self {
        let cuts = cuts(n, guard, most);
        let reader = cuts.iter().position(|&e| e + 1 - guard >= 11).unwrap_or(cuts.len() - 1);
        let mut s = 0;
        let stages = cuts
            .iter()
            .enumerate()
            .map(|(i, &e)| {
                // Ce que l'étage qui lit demande, sinon ce que le produit suivant
                // peut employer.
                let t = if i < reader { e } else { e.min(n - e + guard - 1) };
                // Au plus `RING` pas d'avance par étage qui suit, plus le lecteur ;
                // à un seul étage le point est lu aussitôt.
                let keep = if cuts.len() == 1 { 4 } else { (RING * (cuts.len() - i) + 2).next_power_of_two() };
                let pad = if i == 0 { PAD } else { 0 };
                let mut st = Stage { s, e, t, keep: keep - 1, pad, hist: Vec::new(), msg: Vec::new(), work: vec![0.0; 8 * wide(n)] };
                st.hist = vec![0.0; keep * 2 * st.block()];
                st.msg = vec![0.0; RING * st.message(n)];
                s = e + 1 - guard;
                st
            })
            .collect();
        let fixed = |v: &Float| {
            let mut out = vec![0.0; round4(n + 1)];
            to_digits(v, n, &mut out);
            out
        };
        Plan { n, guard, c: [fixed(c.real()), fixed(c.imag())], stages, reader, real, digits }
    }

    pub fn stages(&self) -> usize {
        self.stages.len()
    }

    /// Découpe `z` : point 0 du tronçon.
    pub fn load(&mut self, z: &Complex) {
        let mut v = vec![0.0; self.n + 1];
        for (x, f) in [z.real(), z.imag()].into_iter().enumerate() {
            to_digits(f, self.n, &mut v);
            for st in &mut self.stages {
                let at = st.at(0, x);
                let to = &mut st.hist[at..][..st.e - st.s + 1];
                to.copy_from_slice(&v[st.s..=st.e]);
                if st.s > 0 {
                    to[..self.guard].fill(0.0);
                }
            }
        }
    }

    /// Recompose le point `k`, à `prec` bits.
    pub fn store(&self, k: usize, z: &mut Complex, prec: u32) {
        let part = |x: usize| {
            let mut d = vec![0i64; self.n + 1];
            for st in &self.stages {
                let from = &st.hist[st.at(k, x)..];
                for (o, &v) in d[st.s..=st.e].iter_mut().zip(from) {
                    *o += v as i64;
                }
            }
            to_float(&d, prec)
        };
        let (re, im) = (part(0), part(1));
        z.set_prec(prec);
        z.mut_real().assign(re);
        z.mut_imag().assign(im);
    }

    pub fn shared(&mut self) -> Shared {
        let null = std::ptr::null_mut();
        let mut buffers = [Buffers { hist: null, msg: null, work: null }; MAX_STAGES];
        for (b, st) in buffers.iter_mut().zip(&mut self.stages) {
            *b = Buffers { hist: st.hist.as_mut_ptr(), msg: st.msg.as_mut_ptr(), work: st.work.as_mut_ptr() };
        }
        Shared(self, buffers)
    }

    /// Point porté par la somme des premiers blocs.
    #[inline]
    fn point(&self, x: &[f64], y: &[f64], out: &mut Point) {
        let [dx, dy] = &mut out.digits;
        let (dx, dy) = if self.digits { (Some(dx), Some(dy)) } else { (None, None) };
        let im = if self.real && y.iter().all(|&d| d == 0.0) { Some(Part::default()) } else { read(y, dy) };
        out.known = false;
        if let (Some(re), Some(im)) = (read(x, dx), im) {
            (out.re, out.im, out.known) = (re, im, true);
        }
    }
}

/// Taille d'un tampon de travail.
fn wide(n: usize) -> usize {
    round4(n + 1) + 3 * PAD
}

impl Shared {
    /// Fait venir pendant le pas `k − 1` le message `k` que l'étage `i` va lire
    /// (`read`) et la case `k` qu'il va écrire (`write`) : le prix d'un pas à la
    /// chaîne est d'abord celui de ces lignes de cache, prises à un autre cœur.
    ///
    /// # Safety
    /// Étages du plan en vie ; `i` est l'étage de l'appelant.
    #[inline]
    pub unsafe fn prefetch(&self, i: usize, k: usize, read: bool, write: bool) {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_ET0, _MM_HINT_T0};
        let (n, count) = ((*self.0).n, (*self.0).stages.len());
        let stages = (*self.0).stages.as_ptr();
        let slot = |st: *const Stage| {
            let len = (*st).message(n);
            ((*st).msg.as_ptr().add((k % RING) * len), len)
        };
        if read && i > 0 {
            let (p, len) = slot(stages.add(i - 1));
            for j in (0..len).step_by(8) {
                _mm_prefetch::<_MM_HINT_T0>(p.add(j).cast());
            }
        }
        if write && i + 1 < count {
            let (p, len) = slot(stages.add(i));
            for j in (0..len).step_by(8) {
                _mm_prefetch::<_MM_HINT_ET0>(p.add(j).cast());
            }
        }
    }

    /// Pas `k` de l'étage `i`, qui passe du point `k` au point `k + 1` (sauf si
    /// `last` : le point `k` est seulement transmis et lu). Rend vrai si le bloc
    /// n'a plus de place au point `k + 1`. `out` reçoit le point `k` si l'étage
    /// est celui qui lit.
    ///
    /// # Safety
    /// AVX2 et FMA. Le message `k` de l'étage `i − 1` est écrit et ne change pas
    /// pendant l'appel ; personne d'autre n'exécute l'étage `i` ni ne lit sa case
    /// `k` de message ou sa case `k + 1` d'historique.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn step(&self, i: usize, k: usize, last: bool, out: Option<&mut Point>) -> bool {
        use std::slice::{from_raw_parts, from_raw_parts_mut};
        let plan = self.0;
        let n = (*plan).n;
        let stages = (*plan).stages.as_ptr();
        let st = &*stages.add(i);
        let (s, e, t) = (st.s, st.e, st.t);
        let (len, block) = (e - s + 1, round4(e - s + 1));
        let hist = self.1[i].hist;
        let (x, y) = (from_raw_parts(hist.add(st.at(k, 0)), block), from_raw_parts(hist.add(st.at(k, 1)), block));
        let next = (from_raw_parts_mut(hist.add(st.at(k + 1, 0)), block), from_raw_parts_mut(hist.add(st.at(k + 1, 1)), block));
        let (nx, ny) = next;
        let (rn, zn) = st.parts(n);
        let msg = st.message(n);
        let msg = from_raw_parts_mut(self.1[i].msg.add((k % RING) * msg), msg);
        let (rests, sums) = msg.split_at_mut(2 * rn);
        let (zx, zy) = sums.split_at_mut(zn);
        let work = from_raw_parts_mut(self.1[i].work, st.work.len());
        let mut bufs = work.chunks_exact_mut(wide(n));
        let mut buf = || &mut bufs.next().unwrap()[PAD..];
        let (ax, ay, f2) = (buf(), buf(), buf());
        let (count, guard) = ((*plan).stages.len(), (*plan).guard);
        // Sous sa garde, un bloc suivant pèse moins de 2⁴⁰ unités.
        let seen = if i + 1 < count { e + 2 - guard } else { e + 1 };

        if i == 0 {
            if count > 1 {
                zx[..=t].copy_from_slice(&x[..=t]);
                zy[..=t].copy_from_slice(&y[..=t]);
            }
            if let Some(out) = out {
                (*plan).point(&x[..seen], &y[..seen], out);
            }
            if last {
                return false;
            }
            blend(&mut f2[..block], x, y, 1.0);
            let (c, f2) = (&(*plan).c, f2.as_ptr());
            // Seul étage, `n + 1` multiple de 4 : les colonnes sont le point suivant.
            let direct = count == 1 && block == n + 1;
            let out = if direct { [nx.as_mut_ptr(), ny.as_mut_ptr()] } else { [ax.as_mut_ptr(), ay.as_mut_ptr()] };
            square([x.as_ptr(), y.as_ptr(), f2], e, n, [c[0].as_ptr(), c[1].as_ptr()], out);
            if direct {
                return false;
            }
        } else {
            let (w0, w1, w2) = (buf(), buf(), buf());
            let prev = &*stages.add(i - 1);
            let (rest, sum) = prev.parts(n);
            let from = prev.msg.as_ptr().add((k % RING) * prev.message(n));
            let ux = from_raw_parts(from.add(2 * rest), prev.t + 1);
            let uy = from_raw_parts(from.add(2 * rest + sum), prev.t + 1);
            if i + 1 < count {
                join(&mut zx[..=t], ux, x, s, guard, 1.0);
                join(&mut zy[..=t], uy, y, s, guard, 1.0);
            }
            if let Some(out) = out {
                join(&mut w0[..=e], ux, x, s, guard, 1.0);
                join(&mut w1[..=e], uy, y, s, guard, 1.0);
                (*plan).point(&w0[..seen], &w1[..seen], out);
            }
            if last {
                return false;
            }
            let q = e.min(n - s);
            join(&mut w0[..=q], ux, x, s, guard, 2.0);
            join(&mut w1[..=q], uy, y, s, guard, 2.0);
            for w in [&mut *w0, &mut *w1] {
                w[q + 1..][..PAD].fill(0.0);
            }
            blend(&mut w2[..q + 1 + PAD], &w0[..q + 1 + PAD], &w1[..q + 1 + PAD], 1.0);
            blend(&mut f2[..block], x, y, 1.0);
            cross(
                [x.as_ptr(), y.as_ptr(), f2.as_ptr()],
                [w0.as_ptr(), w1.as_ptr(), w2.as_ptr()],
                s,
                e,
                q,
                n,
                [from, from.add(rest)],
                [ax.as_mut_ptr(), ay.as_mut_ptr()],
            );
        }
        nx[..len].copy_from_slice(&ax[..len]);
        ny[..len].copy_from_slice(&ay[..len]);
        if i + 1 < count {
            // Reste à partir du bloc suivant ; ses gardes, nulles, sont dans celui-ci.
            let (rx, ry) = rests.split_at_mut(rn);
            let tail = n - e;
            rx[guard..][..tail].copy_from_slice(&ax[len..][..tail]);
            ry[guard..][..tail].copy_from_slice(&ay[len..][..tail]);
        }
        i > 0 && (nx[0].abs() >= ROOM || ny[0].abs() >= ROOM)
    }
}

/// `out = k·z + b` : `z` depuis la position 0, `b` depuis la position `s`, les
/// `guard` premiers chiffres de `b` recouvrant les derniers de `z`. Un bloc plus bas
/// que `out` ne compte pas : moins de 2⁻⁸ de son dernier chiffre.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn join(out: &mut [f64], z: &[f64], b: &[f64], s: usize, guard: usize, k: f64) {
    let t = out.len().min(s + guard);
    for (o, &z) in out[..t].iter_mut().zip(z) {
        *o = k * z;
    }
    if out.len() > s {
        for (o, &b) in out[s..t].iter_mut().zip(b) {
            *o += b;
        }
        let low = out.len() - s;
        if low > guard {
            out[s + guard..].copy_from_slice(&b[guard..low]);
        }
    }
}
