# Rendering and export checks

## Reproducing the comparison

Use two release builds compiled for the same CPU. The first is a copy of the
CLI from immediately before the AA, orbit and v1 map changes. Keep this copy
outside Cargo's build directory. Run the following on an idle Linux machine
with GNU time and Python's Pillow installed.

```sh
cargo build --release --bin fractall-cli
python3 scripts/compare_render_exports.py /path/to/previous-cli target/release/fractall-cli --threads 8 --runs 5
```

The script alternates the order of the binaries on each trial. It measures
elapsed wall time from process launch through PNG and optional map writing.
Peak resident memory comes from GNU time for the CLI process. Python decodes
the PNG after timing and checks the dimensions and SHA-256 of the RGB bytes
against the first output for the scene. The metadata and compressed byte
streams can differ. A failed render or mismatched image stops the comparison.
The map read case opens each binary's map with the other binary and changes
the palette.

## What changes during rendering

- A four-sample CLI render computes four sample images. A separate centered
  image is still produced for a raw iteration EXR. For up to 257 samples
  the RGB accumulator uses three 16-bit integers per pixel. Sample 258
  promotes the sums to 64 bits before adding any values. The final rounding
  rule is unchanged. The two-color curve renderer keeps its coverage counts.
- Orbit Traps and Wings retain the minimum trap distance and the sum and
  count needed for the Wings average. Interior pixels are black. Only the
  current pixel's full trajectory is needed by each active worker. Library
  callers requesting raw trajectories keep them unless they explicitly use
  `RenderRequest::with_compact_orbits()`.
- Iteration maps stream each v1 channel through a 64 KiB conversion buffer.
  The decoder checks channel sizes and the end of each zlib stream. The
  typed arrays stay available for recoloring. Density maps use v2.
- The GUI keeps preview channels at their native resolution and expands RGB
  for display. A bounded queue holds at most two pending render messages.
  Tile workers can skip a stale preview while the display catches up.
  Full passes and AA averages are delivered in order by the render thread.
  The CPU high-quality worker reports completed tiles directly on tiled paths.

## Fidelity checks

`cargo test --test aa_exports` compares the HQ worker and real CLI against a
separate sum of individually rendered CPU samples. It covers Smooth, Distance
and Wings, explicit AA overrides, a zero-width filter, cancellation and density
budgets. The Magnet Mandelbrot case exercises a pixel at (63, 33) where
parsing the short decimal 0.7 directly at higher precision changed a correction.
CLI exports now preserve the exact binary value as decimal if no original
high-precision string exists. Explicit high-precision inputs are kept verbatim.

The EXR integration test reads back the centered iteration channels for a
single pass and a four-sample PNG export, then compares every sample bit.
It also verifies that writing the EXR leaves the averaged PNG unchanged.

## Measurements from 2026-12-23

Linux x86_64, Intel Core i7-10700F, Rust 1.100.0, native release builds,
eight Rayon threads. Values are medians of five launches per binary per
scene. All ten scenes had identical decoded RGB across the two binaries.
These timings include process startup and file I/O and vary with the machine.

| Scene | Dimensions | Before (s) | After (s) | Before (MiB) | After (MiB) |
|---|---:|---:|---:|---:|---:|
| Mandelbrot AA ×4 | 1280×720 | 0.177 | 0.139 | 67.6 | 34.3 |
| Mandelbrot AA ×4 | 3840×2160 | 1.680 | 1.330 | 542.4 | 241.7 |
| Julia AA ×4 | 1280×720 | 0.192 | 0.146 | 67.2 | 33.9 |
| Distance AA ×4 | 960×540 | 0.221 | 0.175 | 47.4 | 24.8 |
| Orbit Traps | 800×450 | 0.159 | 0.100 | 272.6 | 45.0 |
| Wings | 800×450 | 0.173 | 0.106 | 272.7 | 45.0 |
| Dragon AA ×8 | 1280×720 | 0.045 | 0.044 | 26.8 | 27.0 |
| Deep zoom ×10¹³, AA ×3 | 256×144 | 0.374 | 0.249 | 10.1 | 8.4 |
| Render, PNG and map write | 1280×720 | 0.246 | 0.205 | 85.5 | 34.7 |
| Map read, recolor and PNG | 1280×720 | 0.115 | 0.080 | 63.9 | 33.4 |

The Dragon case already reused its first sample and used coverage counts.
Its 1 ms timing difference and 0.2 MiB increase are too small to draw a
performance conclusion. No GPU measurements are included.

A separate CPU check covered all 33 type IDs at 93×61. The 30 non-density
types used three samples with a 0.65 filter and 80 iterations (Koch 5,
Dragon 11). The density cases used 10,003 proposals and seed 42. Each result
matched the previous CLI's RGB and reproduced those pixels on reopening
with the updated CLI.

## Deep zooms on 2027-01-02

On an Intel Core i7-10700F with 16 hardware threads, the sum of median
render times fell from **8.007 s to 5.118 s** (36.1% less time) across
the ten views below. These are selected Mandelbrot zooms. The result
does not estimate the speedup across all fractal types or on a GPU.

The comparison used the saved pre-optimization CLI and the release build
at `c35d151`, both with native CPU instructions and fat LTO. For each
scene in `toml/`, run the command below in the order old, new, new, old,
old, new. Measure wall time from process launch through exit, including
the synchronized PNG write. Report the median of three trials per binary.

```sh
"$cli" --type 3 --toml "toml/$scene.toml" --no-gpu --width 640 --height 360 --output "$png"
```

| Scene | Previous (s) | Updated (s) | Speedup |
|---|---:|---:|---:|
| layers | 0.961 | 0.389 | 2.47× |
| uranium | 0.189 | 0.140 | 1.36× |
| leaded_glass | 0.196 | 0.147 | 1.33× |
| opus | 0.491 | 0.239 | 2.05× |
| long | 0.347 | 0.135 | 2.58× |
| e1298 | 0.790 | 0.408 | 1.94× |
| e50 | 0.252 | 0.239 | 1.05× |
| dragon | 2.731 | 2.198 | 1.24× |
| wfs_mb | 1.898 | 1.178 | 1.61× |
| e1000 | 0.153 | 0.044 | 3.45× |

The last PNG pair for each scene had identical decoded RGB values.
At 97 × 55, the exact center of some deep views needs more precision
than neighboring pixels. The updated renderer matches direct GMP for
the previously uncertain centers of `wfs2`, `wfs4`, `wfs_extended` and
`infinity`. Both versions still warn about the center of `hard`, `e8000`,
`dinosaur_fossils` and `glitch_test_6`, where the estimated cost exceeds
the default work budget and the approximate counts differ.
