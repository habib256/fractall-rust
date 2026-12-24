//! Precompute one sampling footprint per row and column. The inner loop only
//! reads texels, with no division, floor or coordinate projection per pixel.

use rayon::prelude::*;

#[derive(Clone, Copy)]
struct Span {
    start: usize,
    end: usize,
    first: f64,
    last: f64,
    middle: f64,
}

impl Span {
    /// Linear reconstruction at native size or on magnification. On reduction
    /// integrate the pixel footprint over each source texel, including partial
    /// coverage of its two boundary texels. Extend the edges by clamping.
    fn new(center: f64, size: usize, footprint: f64) -> Self {
        if footprint <= 1.0 {
            let at = (center * size as f64 - 0.5).clamp(0.0, (size - 1) as f64);
            let start = at.floor() as usize;
            let last = at - start as f64;
            return Self {
                start,
                end: (start + 1).min(size - 1),
                first: 1.0 - last,
                last,
                middle: 0.0,
            };
        }
        let left = center * size as f64 - footprint * 0.5;
        let right = left + footprint;
        let start = (left.floor() as usize).min(size - 1);
        let end = (right.ceil() as usize).saturating_sub(1).min(size - 1);
        Self {
            start,
            end,
            first: (start as f64 + 1.0 - left) / footprint,
            last: (right - end as f64) / footprint,
            middle: 1.0 / footprint,
        }
    }

    #[inline]
    fn sample(self, read: impl Fn(usize) -> [f64; 3]) -> [f64; 3] {
        let a = read(self.start);
        if self.start == self.end {
            return a;
        }
        let b = read(self.end);
        let mut result = std::array::from_fn(|i| a[i] * self.first + b[i] * self.last);
        for j in self.start + 1..self.end {
            let mid = read(j);
            for i in 0..3 {
                result[i] += mid[i] * self.middle;
            }
        }
        result
    }
}

struct Axis {
    current: Span,
    next: Option<Span>,
}

fn axis(src: usize, out: usize, z: f64, blend: bool) -> Vec<Axis> {
    let scale = src as f64 / out as f64 / z;
    let next_scale = if src > out { scale * 2.0 } else { 1.0 };
    (0..out)
        .map(|pixel| {
            let t = (pixel as f64 + 0.5) / out as f64;
            let c = 0.5 + (t - 0.5) / z;
            let n = 2.0 * c - 0.5;
            Axis {
                current: Span::new(c, src, scale),
                next: (blend && (0.0..=1.0).contains(&n)).then(|| Span::new(n, src, next_scale)),
            }
        })
        .collect()
}

#[inline]
fn sample(src: &[u8], width: usize, x: Span, y: Span) -> [f64; 3] {
    y.sample(|row| {
        let base = row * width * 3;
        x.sample(|col| {
            let offset = base + col * 3;
            [
                src[offset] as f64,
                src[offset + 1] as f64,
                src[offset + 2] as f64,
            ]
        })
    })
}

/// Exact integer box average at keyframe boundaries. Avoid floating-point
/// rounding at half-integer ties, especially for even supersampling factors.
fn reduce(src: &[u8], w: usize, out: &mut [u8], ow: usize, sx: usize, sy: usize) {
    let count = (sx * sy) as u64;
    out.par_chunks_mut(ow * 3).enumerate().for_each(|(y, row)| {
        for (x, pixel) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let mut sums = [0u64; 3];
            for dy in 0..sy {
                let base = ((y * sy + dy) * w + x * sx) * 3;
                for rgb in src[base..base + sx * 3].as_chunks::<3>().0 {
                    for i in 0..3 {
                        sums[i] += u64::from(rgb[i]);
                    }
                }
            }
            for i in 0..3 {
                pixel[i] = ((sums[i] + count / 2) / count) as u8;
            }
        }
    });
}

pub(super) fn interpolate_into(
    curr: &[u8],
    next: Option<&[u8]>,
    src: (usize, usize),
    dst: (usize, usize),
    z: f64,
    out: &mut Vec<u8>,
) {
    let (w, h) = src;
    let (ow, oh) = dst;
    assert!((1.0..2.0 + 1e-9).contains(&z), "z outside [1,2]: {z}");
    assert_eq!(curr.len(), w * h * 3);
    if let Some(next) = next {
        assert_eq!(next.len(), curr.len());
    }
    out.resize(ow * oh * 3, 0);
    if ow == 0 || oh == 0 {
        return;
    }
    if z == 1.0 && w.is_multiple_of(ow) && h.is_multiple_of(oh) {
        if src == dst {
            out.copy_from_slice(curr);
        } else {
            reduce(curr, w, out, ow, w / ow, h / oh);
        }
        return;
    }
    let blend = z > 1.0 && next.is_some();
    let xs = axis(w, ow, z, blend);
    let ys = axis(h, oh, z, blend);
    let alpha = z - 1.0;
    out.par_chunks_mut(ow * 3).zip(ys).for_each(|(row, y)| {
        for (pixel, x) in row.as_chunks_mut::<3>().0.iter_mut().zip(&xs) {
            let mut rgb = sample(curr, w, x.current, y.current);
            if let (Some(next), Some(x2), Some(y2)) = (next, x.next, y.next) {
                let other = sample(next, w, x2, y2);
                for i in 0..3 {
                    rgb[i] = rgb[i] * (1.0 - alpha) + other[i] * alpha;
                }
            }
            for i in 0..3 {
                pixel[i] = rgb[i].round().clamp(0.0, 255.0) as u8;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use crate::video::assemble::interpolate_frame;

    #[test]
    fn integer_reduction_uses_every_sample_even_at_three_times() {
        for ss in [2, 3, 4, 5] {
            for lit in 0..ss * ss {
                let mut pixels = vec![0; ss * ss * 3];
                pixels[lit * 3..lit * 3 + 3].copy_from_slice(&[255, 190, 31]);
                let frame = interpolate_frame(&pixels, None, ss, ss, 1, 1, 1.0);
                assert_eq!(
                    frame,
                    [255., 190., 31.].map(|v| (v / (ss * ss) as f64).round() as u8)
                );
            }
        }
    }

    #[test]
    fn fractional_reduction_agrees_with_covered_area() {
        let (w, h) = (33, 21);
        let src: Vec<_> = (0..w * h * 3).map(|i| (i * 37) as u8).collect();
        let z = 1.37;
        let rgb = interpolate_frame(&src, None, w, h, 11, 7, z);
        let side = 3.0 / z;
        for y in 0..7 {
            for x in 0..11 {
                let left = w as f64 / 2.0 + (x as f64 - 5.5) * side;
                let top = h as f64 / 2.0 + (y as f64 - 3.5) * side;
                let mut sum = [0.0; 3];
                let overlap = |i: usize, start: f64| {
                    ((i as f64 + 1.0).min(start + side) - (i as f64).max(start)).max(0.0)
                };
                for j in 0..h {
                    for i in 0..w {
                        let area = overlap(i, left) * overlap(j, top);
                        for c in 0..3 {
                            sum[c] += src[(j * w + i) * 3 + c] as f64 * area;
                        }
                    }
                }
                let index = (y * 11 + x) * 3;
                assert_eq!(
                    &rgb[index..index + 3],
                    sum.map(|v| (v / (side * side)).round() as u8)
                );
            }
        }
    }

    #[test]
    fn native_scale_matches_bilinear_reference() {
        let (w, h) = (27, 19);
        let src: Vec<_> = (0..w * h * 3).map(|i| (i * 73) as u8).collect();
        let next: Vec<_> = src.iter().rev().copied().collect();
        let read = |image: &[u8], x: f64, y: f64, c: usize| {
            let at = |i: usize, j: usize| image[(j * w + i) * 3 + c] as f64;
            let x = (x * w as f64 - 0.5).clamp(0.0, (w - 1) as f64);
            let y = (y * h as f64 - 0.5).clamp(0.0, (h - 1) as f64);
            let row = |j| {
                at(x.floor() as usize, j) * (1.0 - x.fract()) + at(x.ceil() as usize, j) * x.fract()
            };
            row(y.floor() as usize) * (1.0 - y.fract()) + row(y.ceil() as usize) * y.fract()
        };
        for z in [1.01, 1.375, 1.99, 2.0] {
            let actual = interpolate_frame(&src, Some(&next), w, h, w, h, z);
            for (i, &byte) in actual.iter().enumerate() {
                let coord = |n: usize, d: usize| 0.5 + ((n as f64 + 0.5) / d as f64 - 0.5) / z;
                let x = coord(i / 3 % w, w);
                let y = coord(i / 3 / w, h);
                let a = read(&src, x, y, i % 3);
                let b = if (0.25..=0.75).contains(&x) && (0.25..=0.75).contains(&y) {
                    let alpha = z - 1.0;
                    a * (1.0 - alpha) + read(&next, x * 2.0 - 0.5, y * 2.0 - 0.5, i % 3) * alpha
                } else {
                    a
                };
                assert_eq!(byte, b.round() as u8);
            }
        }
    }
}
