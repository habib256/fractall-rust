//! Données IDAT d'un PNG RGB 8 bits, encodées sur tous les cœurs.
//!
//! L'image est découpée en bandes de lignes ; chaque bande est filtrée puis
//! compressée seule (table de Huffman propre, plages de zéros en
//! correspondances de distance 1), et les flux s'enchaînent alignés à l'octet :
//! un unique flux zlib, lisible par tout décodeur. Même famille d'algorithme que
//! `fdeflate`, dont la table est fixe : fichiers un peu plus petits.

use rayon::prelude::*;

const BPP: usize = 3;
/// Longueur maximale d'un code : quatre littéraux tiennent dans 48 bits.
const MAX_BITS: u32 = 12;
/// Octets bruts visés par bande.
const BAND_BYTES: usize = 192 * 1024;

/// Morceaux du flux zlib de l'image, à écrire dans autant de chunks IDAT.
pub(super) fn encode_rgb(rgb: &[u8], width: usize, height: usize) -> Vec<Vec<u8>> {
    let stride = width * BPP;
    assert!(stride > 0 && rgb.len() == stride * height);
    let rows = (BAND_BYTES / (stride + 1)).clamp(1, height);
    let last = height.div_ceil(rows) - 1;
    let mut bands: Vec<(Vec<u8>, u32, usize)> = (0..=last)
        .into_par_iter()
        .map(|b| {
            let (y0, y1) = (b * rows, ((b + 1) * rows).min(height));
            let filtered = filter_rows(rgb, stride, y0, y1);
            let sum = adler32(&filtered);
            let mut bits = Bits::new(filtered.len() / 2);
            if b == 0 {
                bits.out.extend([0x78, 0x01]);
            }
            deflate_block(&filtered, b == last, &mut bits);
            (bits.out, sum, filtered.len())
        })
        .collect();
    let sum = bands.iter().fold(1, |acc, &(_, s, n)| adler32_join(acc, s, n));
    bands[last].0.extend(sum.to_be_bytes());
    bands.into_iter().map(|(data, ..)| data).collect()
}

/// Lignes filtrées, précédées de leur type : pour chacune, le filtre dont la
/// somme des valeurs absolues est la plus faible (heuristique de la norme).
fn filter_rows(rgb: &[u8], stride: usize, y0: usize, y1: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity((y1 - y0) * (stride + 1));
    // `BPP` zéros devant chaque ligne : le voisin de gauche existe toujours.
    let mut prev = vec![0u8; stride + BPP];
    let mut cur = prev.clone();
    if y0 > 0 {
        prev[BPP..].copy_from_slice(&rgb[(y0 - 1) * stride..y0 * stride]);
    }
    let mut best = vec![0u8; stride];
    let mut trial = best.clone();
    for y in y0..y1 {
        let line = &rgb[y * stride..(y + 1) * stride];
        cur[BPP..].copy_from_slice(line);
        let (left, up, corner) = (&cur[..stride], &prev[BPP..], &prev[..stride]);
        let (mut kind, mut cost) = (0u8, u64::MAX);
        for k in [2u8, 1, 4, 3, 0] {
            match k {
                0 => trial.copy_from_slice(line),
                1 => predict(&mut trial, line, left, up, corner, |a, _, _| a),
                2 => predict(&mut trial, line, left, up, corner, |_, b, _| b),
                3 => predict(&mut trial, line, left, up, corner, |a, b, _| (a & b) + ((a ^ b) >> 1)),
                _ => predict(&mut trial, line, left, up, corner, paeth),
            }
            let c = abs_sum(&trial);
            if c < cost {
                (kind, cost) = (k, c);
                std::mem::swap(&mut best, &mut trial);
                if c == 0 {
                    break;
                }
            }
        }
        out.push(kind);
        out.extend_from_slice(&best);
        std::mem::swap(&mut prev, &mut cur);
    }
    out
}

#[inline(always)]
fn predict(
    out: &mut [u8],
    line: &[u8],
    left: &[u8],
    up: &[u8],
    corner: &[u8],
    f: impl Fn(u8, u8, u8) -> u8,
) {
    let n = out.len();
    let (line, left, up, corner) = (&line[..n], &left[..n], &up[..n], &corner[..n]);
    for i in 0..n {
        out[i] = line[i].wrapping_sub(f(left[i], up[i], corner[i]));
    }
}

/// Prédicteur de Paeth sans branchement : le plus proche de a + b − c parmi
/// a, b, c, dans cet ordre en cas d'égalité.
#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (pa, pb) = (i16::from(b) - i16::from(c), i16::from(a) - i16::from(c));
    let pc = (pa + pb).abs();
    let (pa, pb) = (pa.abs(), pb.abs());
    let bc = if pb <= pc { b } else { c };
    if pa <= pb && pa <= pc { a } else { bc }
}

fn abs_sum(v: &[u8]) -> u64 {
    v.chunks(128)
        .map(|c| u64::from(c.iter().map(|&b| u16::from((b as i8).unsigned_abs())).sum::<u16>()))
        .sum()
}

const ADLER: u32 = 65_521;

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for block in data.chunks(5536) {
        let (chunks, rest) = block.as_chunks::<16>();
        for c in chunks {
            let (mut plain, mut weighted) = (0u32, 0u32);
            for (i, &v) in c.iter().enumerate() {
                plain += u32::from(v);
                weighted += u32::from(v) * (16 - i as u32);
            }
            b += 16 * a + weighted;
            a += plain;
        }
        for &v in rest {
            a += u32::from(v);
            b += a;
        }
        a %= ADLER;
        b %= ADLER;
    }
    (b << 16) | a
}

/// Somme de la concaténation de deux morceaux, le second de `len` octets.
fn adler32_join(first: u32, second: u32, len: usize) -> u32 {
    let m = u64::from(ADLER);
    let (a1, b1) = (u64::from(first & 0xffff), u64::from(first >> 16));
    let (a2, b2) = (u64::from(second & 0xffff), u64::from(second >> 16));
    let a = (a1 + a2 + m - 1) % m;
    let b = (b1 + b2 + (len as u64 % m) * (a1 + m - 1)) % m;
    ((b << 16) | a) as u32
}

struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn new(capacity: usize) -> Self {
        Self { out: Vec::with_capacity(capacity), acc: 0, n: 0 }
    }

    /// Ajoute `len` bits (≤ 48), poids faible d'abord.
    #[inline(always)]
    fn put(&mut self, v: u64, len: u32) {
        self.acc |= v << self.n;
        self.n += len;
        if self.n >= 64 {
            self.out.extend_from_slice(&self.acc.to_le_bytes());
            self.n -= 64;
            self.acc = if self.n == 0 { 0 } else { v >> (len - self.n) };
        }
    }

    /// Complète l'octet en cours par des zéros.
    fn align(&mut self) {
        let bytes = self.n.div_ceil(8) as usize;
        self.out.extend_from_slice(&self.acc.to_le_bytes()[..bytes]);
        (self.acc, self.n) = (0, 0);
    }
}

/// (symbole, bits supplémentaires, valeur de base) d'une longueur de 3 à 258.
fn length_symbol(len: usize) -> (usize, u32, usize) {
    if len == 258 {
        return (285, 0, 258);
    }
    let l = len - 3;
    if l < 8 {
        return (257 + l, 0, len);
    }
    let extra = l.ilog2() - 2;
    (257 + 4 * extra as usize + (l >> extra), extra, ((l >> extra) << extra) + 3)
}

/// Parcourt `data` : littéraux et plages de zéros (le premier zéro est un
/// littéral, la suite des correspondances de distance 1).
#[inline(always)]
fn tokens<S>(
    data: &[u8],
    state: &mut S,
    eight: impl Fn(&mut S, &[u8; 8]),
    literal: impl Fn(&mut S, u8),
    repeat: impl Fn(&mut S, usize),
) {
    let mut i = 0;
    while i < data.len() {
        if let Some(c) = data[i..].first_chunk::<8>() {
            // Aucun zéro dans les huit octets : aucune plage ne peut commencer.
            let v = u64::from_le_bytes(*c);
            let zero = v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080;
            if zero == 0 {
                eight(state, c);
                i += 8;
                continue;
            }
        }
        literal(state, data[i]);
        i += 1;
        if data[i - 1] != 0 {
            continue;
        }
        let mut run = 0;
        while let Some(c) = data[i + run..].first_chunk::<8>() {
            let v = u64::from_le_bytes(*c);
            if v != 0 {
                run += v.trailing_zeros() as usize / 8;
                break;
            }
            run += 8;
        }
        while i + run < data.len() && data[i + run] == 0 {
            run += 1;
        }
        i += run;
        while run >= 3 {
            // Ne jamais laisser un reste de 1 ou 2, qui coûterait des littéraux.
            let l = if run > 258 && run < 261 { run - 3 } else { run.min(258) };
            repeat(state, l);
            run -= l;
        }
        for _ in 0..run {
            literal(state, 0);
        }
    }
}

/// Un bloc à table propre. Hors du dernier, un bloc brut vide ramène à l'octet.
fn deflate_block(data: &[u8], last: bool, bits: &mut Bits) {
    let mut freq = [0u32; 286];
    tokens(
        data,
        &mut freq,
        |f, c| c.iter().for_each(|&b| f[b as usize] += 1),
        |f, b| f[b as usize] += 1,
        |f, l| f[length_symbol(l).0] += 1,
    );
    freq[256] = 1;
    let lens = code_lengths(&freq, MAX_BITS);
    let codes = canonical(&lens);
    write_header(&lens, last, bits);

    // Correspondance complète d'une longueur : code, bits en plus, distance 1 (un bit nul).
    let mut matches = [(0u64, 0u32); 259];
    for (l, m) in matches.iter_mut().enumerate().skip(3) {
        let (sym, extra, base) = length_symbol(l);
        let n = u32::from(lens[sym]);
        *m = (u64::from(codes[sym]) | ((l - base) as u64) << n, n + extra + 1);
    }
    let lit: [(u64, u32); 256] = std::array::from_fn(|b| (u64::from(codes[b]), u32::from(lens[b])));
    tokens(
        data,
        bits,
        |o, c| {
            for q in c.as_chunks::<4>().0 {
                let (mut v, mut n) = lit[q[0] as usize];
                for &b in &q[1..] {
                    let (code, len) = lit[b as usize];
                    v |= code << n;
                    n += len;
                }
                o.put(v, n);
            }
        },
        |o, b| {
            let (v, n) = lit[b as usize];
            o.put(v, n);
        },
        |o, l| {
            let (v, n) = matches[l];
            o.put(v, n);
        },
    );
    bits.put(u64::from(codes[256]), u32::from(lens[256]));
    if !last {
        bits.put(0, 3);
    }
    bits.align();
    if !last {
        bits.out.extend([0, 0, 0xff, 0xff]);
    }
}

/// En-tête d'un bloc dynamique ; une seule distance (1), codée sur un bit.
fn write_header(lens: &[u8; 286], last: bool, bits: &mut Bits) {
    let mut all = lens.to_vec();
    all.push(1);
    // Longueurs répétées : 16 = copie ×3..6, 17 et 18 = zéros ×3..10 et ×11..138.
    let mut ops: Vec<(usize, u64, u32)> = Vec::new();
    let mut i = 0;
    while i < all.len() {
        let v = all[i];
        let mut run = all[i..].iter().take_while(|&&x| x == v).count();
        i += run;
        if v != 0 {
            ops.push((v as usize, 0, 0));
            run -= 1;
        }
        while run >= 3 {
            let n = match (v, run) {
                (0, 11..) => {
                    let n = run.min(138);
                    ops.push((18, n as u64 - 11, 7));
                    n
                }
                (0, _) => {
                    ops.push((17, run as u64 - 3, 3));
                    run
                }
                _ => {
                    let n = run.min(6);
                    ops.push((16, n as u64 - 3, 2));
                    n
                }
            };
            run -= n;
        }
        ops.extend((0..run).map(|_| (v as usize, 0, 0)));
    }
    let mut freq = [0u32; 19];
    ops.iter().for_each(|o| freq[o.0] += 1);
    let meta = code_lengths(&freq, 7);
    let codes = canonical(&meta);
    bits.put(u64::from(last) | 2 << 1, 3);
    bits.put(286 - 257, 5);
    bits.put(0, 5);
    bits.put(19 - 4, 4);
    for s in [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15] {
        bits.put(u64::from(meta[s]), 3);
    }
    for (s, extra, n) in ops {
        bits.put(u64::from(codes[s]), u32::from(meta[s]));
        bits.put(extra, n);
    }
}

/// Longueurs de Huffman d'au plus `limit` bits (0 : symbole absent). Un arbre
/// trop profond est refait sur des fréquences tassées.
fn code_lengths<const N: usize>(freq: &[u32; N], limit: u32) -> [u8; N] {
    use std::cmp::Reverse;
    let mut freq = *freq;
    // Un code complet exige deux symboles.
    for s in 0..N {
        if freq.iter().filter(|&&f| f > 0).count() >= 2 {
            break;
        }
        freq[s] = freq[s].max(1);
    }
    loop {
        let mut heap: std::collections::BinaryHeap<_> =
            (0..N).filter(|&s| freq[s] > 0).map(|s| Reverse((u64::from(freq[s]), s))).collect();
        let mut parent = vec![0usize; N];
        while let (Some(Reverse(x)), Some(Reverse(y))) = (heap.pop(), heap.pop()) {
            let node = parent.len();
            parent.push(0);
            (parent[x.1], parent[y.1]) = (node, node);
            if heap.is_empty() {
                break;
            }
            heap.push(Reverse((x.0 + y.0, node)));
        }
        let mut depth = vec![0u32; parent.len()];
        for node in (0..parent.len() - 1).rev() {
            if parent[node] != 0 {
                depth[node] = depth[parent[node]] + 1;
            }
        }
        if depth[..N].iter().all(|&d| d <= limit) {
            return std::array::from_fn(|s| depth[s] as u8);
        }
        freq.iter_mut().filter(|f| **f > 0).for_each(|f| *f = (*f >> 2) + 1);
    }
}

/// Codes canoniques, bits déjà retournés (ordre d'émission de deflate).
fn canonical<const N: usize>(lens: &[u8; N]) -> [u16; N] {
    let mut next = [0u16; 17];
    for l in 1..16 {
        let n = lens.iter().filter(|&&x| x as usize == l).count() as u16;
        next[l + 1] = (next[l] + n) << 1;
    }
    lens.map(|l| {
        if l == 0 {
            return 0;
        }
        let code = next[l as usize];
        next[l as usize] += 1;
        code.reverse_bits() >> (16 - l)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn check(rgb: &[u8], w: usize, h: usize) -> usize {
        let z = encode_rgb(rgb, w, h).concat();
        let mut raw = Vec::new();
        flate2::read::ZlibDecoder::new(&z[..]).read_to_end(&mut raw).expect("valid zlib stream");
        let expected: Vec<u8> = (0..h.div_ceil((BAND_BYTES / (w * 3 + 1)).clamp(1, h)))
            .flat_map(|b| {
                let rows = (BAND_BYTES / (w * 3 + 1)).clamp(1, h);
                filter_rows(rgb, w * 3, b * rows, ((b + 1) * rows).min(h))
            })
            .collect();
        assert!(raw == expected, "{w}x{h}");
        z.len()
    }

    /// Image → PNG complet → décodeur du crate `png` : octets identiques, pour
    /// des contenus et des tailles qui exercent filtres, plages et bandes.
    #[test]
    fn parallel_encoder_is_lossless() {
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };
        for (w, h) in [(1, 1), (1, 70_000), (213, 121), (640, 361), (70_001, 3)] {
            let n = w * h * 3;
            let images: [Vec<u8>; 5] = [
                vec![0; n],
                vec![200; n],
                (0..n).map(|i| ((i / 3 % w) + (i / 3 / w) * 2) as u8).collect(),
                (0..n).map(|_| noise()).collect(),
                // Plages de zéros de toutes longueurs, séparées par du bruit.
                (0..n).map(|i| if i % 977 < (i / 977) % 800 { 0 } else { noise() }).collect(),
            ];
            for rgb in &images {
                check(rgb, w, h);
                let mut file = Vec::new();
                let mut enc = png::Encoder::new(&mut file, w as u32, h as u32);
                enc.set_color(png::ColorType::Rgb);
                let mut out = enc.write_header().unwrap();
                for part in encode_rgb(rgb, w, h) {
                    out.write_chunk(png::chunk::IDAT, &part).unwrap();
                }
                out.finish().unwrap();
                let mut reader = png::Decoder::new(std::io::Cursor::new(file)).read_info().unwrap();
                let mut back = vec![0; n];
                reader.next_frame(&mut back).unwrap();
                assert!(&back == rgb, "{w}x{h}");
            }
        }
    }

    /// Les 256 longueurs, y compris celles que laisse un reste court.
    #[test]
    fn every_zero_run_length_round_trips() {
        let mut rgb = Vec::new();
        for run in 1..=800 {
            rgb.extend(std::iter::repeat_n(0u8, run));
            rgb.push(run as u8 | 1);
        }
        rgb.resize(rgb.len().next_multiple_of(3), 7);
        for (data, last) in [(&rgb[..], true), (&rgb[..1], true), (&rgb[..0], true)] {
            let mut bits = Bits::new(0);
            deflate_block(data, last, &mut bits);
            let mut raw = Vec::new();
            flate2::read::DeflateDecoder::new(&bits.out[..]).read_to_end(&mut raw).unwrap();
            assert!(raw == data);
        }
    }

    /// Fréquences de Fibonacci : arbre le plus profond possible.
    #[test]
    fn skewed_frequencies_respect_the_length_limit() {
        let mut freq = [0u32; 286];
        let (mut a, mut b) = (1u32, 1u32);
        for f in freq.iter_mut().take(40) {
            *f = a;
            (a, b) = (b, a + b);
        }
        let lens = code_lengths(&freq, MAX_BITS);
        let kraft: u32 = lens.iter().filter(|&&l| l > 0).map(|&l| 1 << (MAX_BITS - u32::from(l))).sum();
        assert_eq!(kraft, 1 << MAX_BITS);
    }

    #[test]
    fn joined_adler_matches_the_whole() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 31 >> 3) as u8).collect();
        for cut in [0, 1, 5536, 77_777, 100_000] {
            let (x, y) = data.split_at(cut);
            assert_eq!(adler32_join(adler32(x), adler32(y), y.len()), adler32(&data));
        }
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }
}
