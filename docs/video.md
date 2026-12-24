# Zoom movies

## Try a project

Build both tools with `cargo build --release --bin fractall-video --bin fractall-video-gui`.
The commands here assume the binaries in `target/release` are on your PATH.
Use a dedicated project directory, since planning writes its `manifest.toml`.

```sh
fractall-video plan examples/zoom-video.toml -p movie
fractall-video render movie
fractall-video check movie
fractall-video frame movie --time 2.5 -o still.png
fractall-video assemble movie -o zoom.mp4
```

The example renders twelve maps covering ×1 through ×2048. The final image at
×1536 is interpolated between ×1024 and ×2048. At 24 fps and one doubling per
second this produces 256 frames, including frame zero and the endpoint.

## Preview and save

Start `fractall-video-gui` and select the project directory. Click the
timeline to inspect a position or press **Play**. In preview, **Space**
toggles playback, **Left** and **Right** step one frame and **Escape**
returns to the view. Playback waits for each image, so it can slow down
on large maps. The exported frame rate stays fixed.

**Save PNG** writes a timestamped snapshot into the project directory
using the current color and light settings. It renders at the project
resolution even when the preview area is small. This leaves the project
manifest unchanged. Enable **Preview saved settings** to use the project's
timing, palette and lighting for both playback and snapshots. This is
useful for comparing edits or inspecting a command-line project with
custom animation curves. The command line always uses the settings on disk.

Each of the following commands extracts just one frame. Indices start at
zero and timestamps in seconds round to the nearest frame. The default
is the first frame. The PNG contains the assembled image, so keep the
project if you want to recolor it.

```sh
fractall-video frame movie --index 60 -o frame60.png
fractall-video frame movie --time 2.5 -o at-2.5s.png
fractall-video frame movie --last -o last.png
```

## Edit or resume

- Keep the coordinates and zoom in quotes to preserve precision.
  The widest view is ×1. For a constant positive velocity, targets at
  or below ×1 give one frame. Larger targets end exactly at the requested
  zoom, even between two maps. This can shorten older movies that ran
  to the next power of two.
- A constant `video.velocity` gives doublings per second. A curve such as
  `"0/1,2/0,4/-1"` sets the speed at specific times, including reverse
  motion. Its last time determines the duration. Visible positions stay
  between the widest view and the target.
- For escape-time fractals, `dynamics.palette_offset` animates the palette
  in cycles and overrides the fixed offset. The example moves through
  30% of the palette in 10.6 seconds.
- `image.supersample = 3` renders maps three times wider and taller.
  At a map boundary each output pixel averages nine samples. Between
  maps the filter weights partially covered source pixels by area.
  This changes older supersampled exports that sampled only the center.
- After editing the source TOML, repeat **plan** in the same project.
  **check** reads the expected maps without writing, reports missing,
  unreadable and stale files and exits with an error for incomplete
  projects. **render** reuses compatible maps and replaces the others.
  Run it again after interruptions. Changes such as palette edits can
  reuse maps. Distance-based coloring requires
  `fractal.distance_estimation = true` when rendering.

## Export formats

MP4 uses FFmpeg with libx264. Even dimensions use YUV 4:2:0 for broad
compatibility. An odd width or height uses YUV 4:4:4 to preserve the
dimensions, which some players cannot decode. The encoder writes to a
temporary file and replaces the destination after success.

For lossless RGB or a machine without FFmpeg, use a dedicated directory.

```sh
fractall-video assemble movie --frames-dir frames
```

Each `frame_000000.png`, `frame_000001.png` and so on is written atomically.
If interrupted, the directory may contain a mix of old and new frames.
After success the assembler removes surplus numbered frames left from
longer runs in that directory.

## Reproduce the assembly measurements

Run the following on Linux with two release binaries, GNU time and Pillow.
The first binary creates the maps once per scene. The script alternates
the order of the binaries and checks all decoded RGB bytes after each
run. It stops on any difference.

```sh
python3 scripts/compare_video_exports.py /path/to/previous/fractall-video target/release/fractall-video --runs 5
```

Local medians on an Intel Core i7-10700F with Rust 1.100.0,
`target-cpu=native` and eight Rayon threads. Each run assembled 41 PNGs
at 960 × 540 and 20 fps, zoom ×4, with supersampling disabled. Elapsed
time includes map loading and file output. Memory is peak resident set
size. Other work was running on the machine, so timings are indicative.

| Scene | Previous time | Updated time | Previous memory | Updated memory | PNGs, either build |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed palette | 1.257 s | 0.937 s | 43.5 MiB | 26.1 MiB | 14.89 MiB |
| Moving palette with lighting | 5.627 s | 2.373 s | 45.2 MiB | 37.8 MiB | 14.10 MiB |

All decoded RGB frames matched in both scenes. Separate tests in
`tests/video_exports.rs` cover fractional zoom and supersampling, where
the corrected endpoint and filtering intentionally change the result.
