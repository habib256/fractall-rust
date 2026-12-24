# Fractall

**Explore the infinite beauty of fractals with unlimited zoom depth.**

Fractall is a high-performance fractal explorer written in Rust, featuring GPU rendering, arbitrary-precision arithmetic for deep zooms beyond 10^300, and a modern interactive GUI.

![Fractals](https://img.shields.io/badge/Fractals-33%20Types-blue)
![GPU Accelerated](https://img.shields.io/badge/GPU-Vulkan%20%7C%20Metal%20%7C%20DX12-green)
![Rust](https://img.shields.io/badge/Rust-1.95%2B-orange)

<p align="center">
  <img src="png/fractal.png" alt="Deep Mandelbrot zoom - Geometric patterns" width="48%">
  <img src="png/Deepfractal.png" alt="Deep Mandelbrot zoom - Fiery spiral" width="48%">
</p>
<p align="center">
  <em>Mandelbrot set revealing infinite complexity</em>
</p>

## Progressive orbit densities

Buddhabrot, Nebulabrot and Anti-Buddhabrot support pause/resume, refinement,
`.fdensity` checkpoints, raw histogram recoloring, configurable orbit thresholds
and bilinear deposition. Drop a checkpoint onto the GUI to continue a calculation.
For unattended runs, combine `--save-density run.fdensity` with
`--density-checkpoint-seconds 60`. See [density controls, CLI and file formats](docs/density.md).

## Quick start

```bash
cargo run --release --bin fractall-gui     # or run a release package (see Installation)
```

1. **Explore** in the GUI: mouse wheel zooms around the cursor, left-drag selects a
   rectangle to zoom into, middle-drag pans, right-click zooms out.
2. **Save** the view with `S`: the PNG embeds every parameter (exact coordinates included).
   Drag and drop that PNG onto the window later to restore the view. For density
   renders, use **Save calculation** to keep the accumulated samples as well.
   For a larger PNG, open the high-quality export dialog. Pick **Window**,
   **4K**, **8K** or **Custom**, then choose an existing output folder.
   The CPU export follows the AA and filter controls and expands the view
   to fit the target aspect ratio without cropping. You can cancel until
   PNG writing begins. Custom dimensions support up to 32,768 pixels per
   side and 33,177,600 pixels in total.
3. **Re-render it in 4K** from the command line — same view, any size:
   ```bash
   fractall-cli --from-png view.png --width 3840 --height 2160 --output view_4k.png
   ```
4. **Deep zoom from the CLI** (negative coordinates can be passed directly). The
   iteration count is chosen automatically by measuring the view on a small probe
   render; pass `--iterations N` to set it yourself:
   ```bash
   fractall-cli --type 3 --zoom 3.1415e64 --output deep.png \
       --center-x-hp -1.861369427601275917203958599290880106793222303477204934785274017462633431321514 \
       --center-y-hp 8.728845098728640945449739639040797666621419255681987270008753766941151815473273e-5
   ```

## Features

### Unlimited Zoom Depth
- **Standard precision (f64)**: Instant rendering up to ~10^13 zoom
- **Perturbation + FloatExp + unified bytecode engine**: Deep zoom computed via a Fraktaler-3 style hybrid (BLA `mat2`, delta-form interpreter, proactive F3 rebasing). FloatExp (mantissa + i32 exponent) keeps the per-pixel delta accurate well past 10^1000.
- **Arbitrary precision (GMP)**: Reference orbit and Newton refinement run in MPFR/MPC with precision auto-scaled to zoom — corpus covers up to 10^8000.
- **Atom-domain nucleus finder** (opt-in `--find-nucleus` for Mandelbrot): port of Fraktaler-3.1's `hybrid_period` / `hybrid_center`. Snaps the reference center to the exact minibrot nucleus so the reference orbit stays bounded at deep zoom.

### GPU-Accelerated Rendering
- Powered by **wgpu** (Vulkan, Metal, DX12)
- **Automatic CPU/GPU device selection** (G9.5): by default Fractall picks the faster device per view from machine benchmarks, and only ever routes to the GPU where correctness is guaranteed (the deep perturbation range where both devices use f64 perturbation). Force it either way with `--gpu` / `--no-gpu`. On consumer GPUs with slow f64 (typically 1:64), the auto choice stays on the CPU.
- f32 shaders on GPU — automatic CPU fallback past ~10⁷ zoom or for types without a dedicated shader
- Native-f64 perturbation kernel (requires `SHADER_F64`; not available on Metal → CPU fallback) verified against GMP up to ~10³⁰
- Unified bytecode kernel extends GPU coverage to Tricorn / Celtic / Buffalo / Perp. Burning Ship / Multibrot without writing per-type shaders
- Plane rotation applied at pixel→c on the GPU bytecode path (parity with the CPU and Fraktaler-3)
- Progressive rendering: instant previews, full quality follows

### Anti-aliasing
- Multi-sample jittered supersampling: `--aa-samples N` (CLI) or the **AA** dropdown (GUI)
- Low-discrepancy Halton offsets with a tent reconstruction filter (ported from Fraktaler-3), averaged in RGB
- Especially effective on fine filaments and the Distance / Distance-AO / Distance-3D coloring modes
- New multi-sample PNGs record the sample count and filter width, including zero.
  Both drag-and-drop and `--from-png` restore them. Use `--aa-samples 1` for
  a faster single pass. For older files, specify the original count manually.
- Changing a palette gives an immediate single-pass recoloring. The GUI
  recalculates the RGB average after the controls have been idle for 250 ms.
- Density images use their own orbit budget and deposit filter.
- [CPU export measurements and pixel comparisons](docs/rendering-measurements.md)

### 33 Fractal Types
| Mandelbrot-like | Julia variants | Special |
|-----------------|----------------|---------|
| Mandelbrot, Barnsley, Magnet | Julia, Barnsley Julia, Magnet Julia | Buddhabrot, Nebulabrot, Anti-Buddhabrot |
| Burning Ship, Perp. Burning Ship | Burning Ship Julia, Perp. Burning Ship Julia | Lyapunov (6 presets) |
| Tricorn, Celtic, Buffalo, Multibrot, Alpha Mandelbrot | Tricorn Julia, Celtic Julia, Buffalo Julia, Multibrot Julia, Alpha Mandelbrot Julia | Von Koch, Dragon |
| Mandelbulb, Mandelbrot Sin | — | Julia Sin, Newton, Phoenix, Nova, Pickover Stalks |

### Rich Coloring Options
- **27 color palettes** with smooth gradients (including palettes from [rust-fractal-core](https://github.com/rust-fractal/rust-fractal-core))
- **3 color spaces**: RGB, HSB, LCH (perceptually uniform)
- **15 coloring modes**: Smooth (default), Distance, Distance AO, Distance 3D, Orbit Traps, Wings, Binary Decomposition, Biomorphs, and more
- **7 plane transformations**: explore alternative views (1/μ, λ = 4μ(1-μ), …) of familiar fractals

### Smart Session Management
- **Drag & drop** any saved PNG to instantly restore your exact view
- All parameters embedded in PNG metadata as JSON (coordinates including HP strings, zoom, colors, fractal type)
- The `fractall-cli` command that re-renders the image is embedded too (`exiftool image.png` → `Fractall-command`)
- Share your discoveries — recipients can continue exploring from where you left off
- TOML parameter files for batch generation (see the `toml/` directory)

## Video Studio

Run `cargo run --release --bin fractall-video-gui` to preview a zoom, step
through frames and save a full-resolution PNG. To try the [example zoom](examples/zoom-video.toml)
from the command line, run the following from the repository root.

```sh
cargo build --release --bin fractall-video
target/release/fractall-video plan examples/zoom-video.toml -p movie
target/release/fractall-video render movie
target/release/fractall-video check movie
target/release/fractall-video frame movie --last -o last.png
target/release/fractall-video assemble movie -o zoom.mp4
```

MP4 export needs FFmpeg with libx264. To export numbered PNGs without FFmpeg,
replace `-o zoom.mp4` with `--frames-dir frames`. See the [video guide](docs/video.md)
for playback controls, resuming a render and extracting a frame by time.

## Installation

### Download a release (no toolchain needed)

Prebuilt packages are attached to every [release](https://github.com/habib256/fractall-rust/releases):
a **Linux x86_64 AppImage** (single file, GUI + CLI + quality tools), plain
`tar.gz` bundles for Linux x86_64 / ARM64 (Raspberry Pi 400) / macOS arm64, and
a Windows `zip`.

```bash
chmod +x fractall-*-x86_64.AppImage
./fractall-*-x86_64.AppImage                                   # GUI
./fractall-*-x86_64.AppImage fractall-cli --type 3 --output out.png   # CLI
```

Built under Ubuntu 18.04 (glibc 2.27), so it runs on any distribution released
since 2018. The graphics stack (libGL / Vulkan / X11 / Wayland) is loaded from
the host system, as it must be — GPU rendering is optional, the whole engine
runs on CPU otherwise.

### Prerequisites

```bash
# Ubuntu/Debian
sudo apt install libgmp-dev libmpfr-dev libmpc-dev

# macOS
brew install gmp mpfr libmpc

# Arch Linux
sudo pacman -S gmp mpfr libmpc
```

### Build & Run

```bash
# Clone
git clone https://github.com/habib256/fractall-rust.git
cd fractall-rust

# Build (release mode is mandatory for usable performance)
cargo build --release

# Launch the interactive GUI
cargo run --release --bin fractall-gui

# Or generate images from the command line
cargo run --release --bin fractall-cli -- \
    --type 3 \
    --width 3840 --height 2160 \
    --iterations 1000 \
    --output mandelbrot_4k.png
```

### Tests

```bash
# Unit tests (perturbation modules, bytecode, quality, gui — `lib` target)
cargo test --release --lib

# Pixel-exact golden image tests (regression guard for the render pipeline)
cargo test --release --test golden_images

# Self-improvement harness: speed / parity vs Fraktaler-3, quality vs GMP,
# fuzz, goldens, per-phase profile, per-technique throughput (see HARNESS.md)
python3 scripts/harness.py doctor            # what can be measured on this machine
python3 scripts/harness.py score --tier quick
```

## GUI Controls

| Action | Control |
|--------|---------|
| Zoom in | Click / drag rectangle / mouse wheel / `+` |
| Zoom out | Right-click / `-` |
| Pan | Middle-click drag |
| Reset view | `0` |
| Previous / next view | `Backspace` or `Alt+←` / `Alt+→`, or the ◀ ▶ toolbar buttons |
| Change fractal | Type menu — Mandelbrots at root, **Julia all** folder for Julia sets |
| Julia preview | Hover over Mandelbrot-like types; `J` switches to the full Julia view |
| Cycle palette | `C` |
| Cycle color repeat | `R` |
| Save screenshot | `S` |
| Switch fractal type | `F1`–`F12` |
| Load state | Drag & drop a PNG onto the window |

The GUI remembers where you were: on exit it saves the current view and the
navigation history to `~/.config/fractall/gui-session.json` and resumes there
on the next start. Run `fractall-gui --fresh` (or press `0`) to start from the
default view.

## CLI Reference

```bash
fractall-cli [OPTIONS] --type <N> --output <FILE>

Geometry
    --type <N>              Fractal type (1-33)
    --width <W>             Image width  [default: 1920]
    --height <H>            Image height [default: 1080]
    --center-x <X>          Center X
    --center-y <Y>          Center Y
    --center-x-hp <STRING>  High-precision center X (string, deep zooms > 10^15)
    --center-y-hp <STRING>  High-precision center Y
    --zoom <STRING>         Magnification (span = 4/zoom). Scientific notation OK (e.g. 1.41e219)
    --xmin / --xmax         Alternative bounds
    --ymin / --ymax
    --iterations <N|auto>   Max iterations. Omitted: the value from --toml/--from-png
                            if any, else automatic (measured on a small probe render;
                            escape-time types only, others keep their default).
                            `auto` forces the measurement over a --toml/--from-png value.

Coloring
    --palette <0-26>        Color palette [default: 6 = Plasma]
    --color-repeat <N>      Gradient repetitions [default: 40]
    --outcoloring <MODE>    smooth (default) | iter | iter+real | iter+imag |
                            iter+all | binary | biomorphs | potential | color-decomp |
                            orbit-traps | wings | distance | distance-ao | distance-3d

Anti-aliasing
    --aa-samples <N>        Jittered sub-pixel samples averaged in RGB
                            (1 = off). Low-discrepancy Halton offsets (F3-style
                            tent filter). Best for fine edges / Distance modes.
                            CPU and supported GPU paths.
    --jitter-scale <F>      Sub-pixel jitter amplitude in pixels [default: 1.0]

Algorithm
    --algorithm <MODE>      auto | f64 | perturbation | gmp
    --gmp                   Force high-precision (GMP/rug) computation
    --precision-bits <N>    GMP precision floor [default: 256]
    --bailout <F>           Escape radius |z| ≥ bailout [default: 25, F3-aligned;
                            per-type for special semantics]
    --plane <N>             Plane transform 0-6 (mu, 1/mu, lambda, …)
    --rotation <DEG>        F3-style plane rotation in degrees (CCW)
    --find-nucleus          Snap Mandelbrot center to exact minibrot nucleus
                            (Newton + atom-domain period detection)
    --dd-tier               Double-double (~106-bit) perturbation tier for
                            ultra-sensitive deep-zoom Mandelbrot spirals where
                            f64 (53-bit) saturates. Slower (~10×); Mandelbrot
                            escape-time only.
    --no-bytecode           Disable the unified bytecode engine (debug only)

Device (auto-selected by default, see GPU section)
    --gpu                   Force GPU (override wisdom auto-selection)
    --no-gpu                Force CPU (override wisdom auto-selection)

Perturbation tuning
    --bla-threshold <F>
    --bla-validity-scale <F>
    --glitch-tolerance <F>

Advanced features
    --enable-distance-estimation
    --enable-interior-detection
    --interior-threshold <F>  [default: 0.001]

Type-specific
    --multibrot-power <F>     Power for Multibrot [default: 2.5]
    --julia-re <F>            Julia seed, real part of c (Julia-type fractals only)
    --julia-im <F>            Julia seed, imaginary part of c
    --lyapunov-preset <NAME>  standard | zircon-city | jellyfish |
                              asymmetric | spaceship | heavy-blocks

Re-render & batch loaders
    --from-png <FILE.png>     Re-render the exact view saved in a fractall PNG
                              (GUI key S, or any fractall-cli output). --type is
                              not needed; every option given explicitly overrides
                              the PNG's value (size, iterations, palette, AA, …).
                              Resizing keeps the centre and the vertical extent;
                              with only --width or --height the PNG's aspect
                              ratio is kept. Saved AA settings are restored
                              unless overridden with --aa-samples or --jitter-scale
    --from-map <FILE.fmap>    Recolour a raw .fmap map without recomputing
                              (--palette / --color-repeat / --outcoloring)
    --output-map <FILE.fmap>  Also write the raw render buffers as a .fmap map
                              (single pass only, excludes orbit trajectories)
    --toml <FILE>             Load real/imag/zoom/iterations/rotate
                              from a lightweight rust-fractal-core TOML
                              (auto-routes to Mandelbrot if --type omitted)

Output & diagnostics
    --output <FILE>           Output PNG (embeds JSON metadata). Required
                              except with --wisdom-bench
    --export-iterations <F.exr>  Also export raw iterations as a Fraktaler-3
                              style EXR (channels N0 = iter, NF = smooth
                              fraction) for apples-to-apples comparison
    --wisdom-bench            Benchmark the render techniques on this machine
                              and persist per-technique throughput to
                              ~/.config/fractall/wisdom.toml (feeds the auto
                              device/tier selection). No --output needed
```

### Examples

```bash
# Classic Mandelbrot in 4K
fractall-cli --type 3 --width 3840 --height 2160 --output mandelbrot.png

# Deep zoom (auto: perturbation + BLA, GMP reference orbit, automatic
# iteration count) — renders in seconds
fractall-cli --type 3 \
    --center-x-hp=-0.7436438870371587 --center-y-hp=0.13182590420531197 \
    --zoom 1e10 \
    --output spiral.png

# Re-render a view saved from the GUI (key S) in 4K, 4 AA samples
fractall-cli --from-png view.png --width 3840 --height 2160 --aa-samples 4 --output view_4k.png

# Batch deep zoom from a corpus TOML (1e50, perturbation path)
fractall-cli --toml toml/e50.toml --output e50.png

# Burning Ship fractal
fractall-cli --type 13 --palette 2 --output burning_ship.png

# Julia set with a custom seed
fractall-cli --type 4 --center-x=-0.8 --center-y=0.156 --output julia.png

# Lyapunov fractal (Zircon City preset)
fractall-cli --type 17 --lyapunov-preset zircon-city --output lyapunov.png

# Force the GPU (device is auto-selected by default — see the GPU section)
fractall-cli --type 3 --gpu --zoom 5e6 --iterations 2000 --output gpu_deep.png

# Benchmark this machine so the auto device/tier selection is calibrated
fractall-cli --wisdom-bench
```

## Technical Highlights

- **Unified bytecode engine**: a small 8-opcode IR (`Sqr / Mul / Store / AbsX / AbsY / NegX / NegY / Add`) encodes Mandelbrot, Burning Ship, Tricorn, Celtic, Buffalo, Perpendicular Burning Ship, Multibrot and their Julia variants. A single CPU pixel loop + WGSL kernel cover all of them.
- **`mat2` BLA via dual-numbers**: bilinear approximation tables are built by walking the bytecode with dual numbers, so the non-conformal case (Burning Ship, Tricorn) is handled exactly like the conformal one.
- **Fraktaler-3 style rebasing**: proactive `|Z+δ|² < |δ|²` check (plus rebase-at-end when the reference orbit is exhausted) replaces Pauldelbrot glitch detection on the default path — fewer artifacts, and escape-time deep centers stay on the fast perturbation path instead of falling back to per-pixel GMP.
- **Atom-domain nucleus refinement**: the new `--find-nucleus` flag ports F3.1's `hybrid_period` (`|z|² < s²·|dz|²` criterion) plus dual-number Newton on the GMP center — keeps the reference orbit bounded for deep-zoom centers that would otherwise escape.
- **Perturbation theory**: deep zoom delegated to a high-precision GMP reference orbit; pixels carry only the delta (`ComplexExp` = FloatExp pair for zooms > 10¹³).
- **HP-aware coordinate pipeline**: spans and centers carried in arbitrary-precision strings, automatically reconstructed via `FloatExp` so f64 underflow at zoom > 10³⁰⁸ no longer collapses the image.
- **Reference Orbit Caching**: re-pan at the same zoom level reuses the expensive GMP orbit + BLA tables.
- **Progressive Rendering**: multi-pass rendering shows quick previews before full quality.
- **Pixel-exact golden tests**: `cargo test --release --test golden_images` guards the render pipeline against regressions.

### Roadmap toward excellence

The deep-zoom corpus (`toml/*.toml`, 84 configs) is the Fraktaler-3 parity
yardstick. The full roadmap — with measurable "definition of excellence" and
per-goal acceptance criteria — lives in `TODO.md`.

**Deep-zoom performance: solved.** Escape-time deep centers used to fall back to
per-pixel GMP (≈1 µs/iter) because the reference orbit escapes; porting F3's
*rebase-at-end* (`z := Z+δ, m := 0` when the reference is exhausted) keeps them
on the fast perturbation path. Result: **e50 1e50 544 s → 1.6 s, e1000 742 s →
0.5 s, dragon 1e191 ~6 h → 6.5 s** at 256² — all pixel-faithful to GMP.

Open frontier:

1. **Visual F3 parity** across the whole corpus — a full re-sweep now that every
   case renders fast (the 36 ex-"perf-bound" cases are tractable), to confirm
   per-case parity and classify any residual edge-of-chaos divergences.

Already landed: the unified bytecode engine, perturbation + `mat2` BLA + F3
rebasing (incl. rebase-at-end for escape-time references), a single CPU render
path shared by CLI & GUI, the atom-domain nucleus finder with the orientation
matrix K (`hybrid_size`), HP coordinates beyond 1e308 (with zoom-scaled GUI
precision), F3-aligned escape radius and BLA pixel-spacing, GPU plane rotation,
and multi-sample anti-aliasing.

## Contributing

Contributions welcome — new fractal types, performance optimizations, palettes, bug fixes, documentation. Please open an issue first to discuss major changes.

## License

MIT.

## Acknowledgments

- Inspired by [XaoS](https://xaos-project.github.io/), [Kalles Fraktaler](https://mathr.co.uk/kf/kf.html) and [Fraktaler-3](https://fraktaler.mathr.co.uk/) (the latter is the algorithmic reference for the deep-zoom engine — see `docs/fraktaler-3-analysis.md`)
- Color palettes from [rust-fractal-core](https://github.com/rust-fractal/rust-fractal-core) (Blues, Coffee, Classic, Dimensions, Earth, FireIce, Habs, Jays, LightYears, Slice, Stardust, Strobe, SynthRed, SynthBlue)
- Perturbation algorithms based on research by K. I. Martin and Claude Heiland-Allen
- Built with [egui](https://github.com/emilk/egui), [wgpu](https://wgpu.rs/) and [rug](https://docs.rs/rug/)

---

<p align="center">
  <i>Fall into the fractal rabbit hole...</i>
</p>
