"""Compare two release CLI builds on Linux. Requires GNU time and Pillow."""

import argparse
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from PIL import Image


def render(binary, folder, args, threads):
    png = folder / "result.png"
    rss = folder / "rss.txt"
    png.unlink(missing_ok=True)
    start = time.perf_counter()
    subprocess.run(
        [
            "/usr/bin/time", "-f", "%M", "-o", str(rss), str(binary),
            "--no-gpu", *args, "--output", str(png),
        ],
        env={**os.environ, "RAYON_NUM_THREADS": str(threads)},
        cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        check=True,
    )
    elapsed = time.perf_counter() - start
    with Image.open(png) as image:
        pixels = image.size, hashlib.sha256(image.convert("RGB").tobytes()).digest()
    return pixels, elapsed, int(rss.read_text()) / 1024


def compare(binaries, folder, args):
    scenes = [
        ("Mandelbrot AA4", "3 1280 720 200", "--aa-samples 4"),
        ("Mandelbrot 4K", "3 3840 2160 200", "--aa-samples 4"),
        ("Julia AA4", "4 1280 720 200", "--aa-samples 4"),
        ("Distance AA4", "3 960 540 150", "--outcoloring distance --aa-samples 4"),
        ("Orbit Traps", "3 800 450 250", "--outcoloring orbit-traps"),
        ("Wings", "3 800 450 250", "--outcoloring wings"),
        ("Dragon AA8", "2 1280 720 16", "--aa-samples 8"),
        ("Deep AA3", "3 256 144 1500", "--zoom 1e13 --center-x-hp "
         "-0.743643887037151 --center-y-hp 0.13182590420533 --aa-samples 3"),
        ("Map write", "3 1280 720 200", "--outcoloring distance --output-map"),
        ("Map read", None, "--palette 8 --from-map"),
    ]
    maps = [folder / f"{i}.fmap" for i in range(2)]
    for name, spec, extra in scenes:
        options = []
        if spec:
            kind, w, h, iterations = spec.split()
            options = ["--type", kind, "--width", w, "--height", h, "--iterations", iterations]
        options += extra.split()
        measurements = [[], []]
        expected = None
        for trial in range(args.runs):
            for i in ([0, 1] if trial % 2 == 0 else [1, 0]):
                # Exercise compatibility in both directions.
                command = options.copy()
                if name == "Map write":
                    maps[i].unlink(missing_ok=True)
                    command.append(str(maps[i]))
                elif name == "Map read":
                    command.append(str(maps[1 - i]))
                pixels, seconds, mib = render(binaries[i], folder, command, args.threads)
                if expected is not None and pixels != expected:
                    raise RuntimeError(f"RGB mismatch in {name}, trial {trial + 1}, {binaries[i]}")
                expected = pixels
                measurements[i].append((seconds, mib))
        numbers = [
            [statistics.median(column) for column in zip(*values)]
            for values in measurements
        ]
        (t0, m0), (t1, m1) = numbers
        print(f"{name:16s} {t0:.3f} -> {t1:.3f} s   {m0:.1f} -> {m1:.1f} MiB   RGB OK",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if min(args.runs, args.threads) < 1:
        parser.error("runs and threads must be positive")
    with tempfile.TemporaryDirectory(prefix="fractall-exports-") as folder:
        try:
            compare([args.before.resolve(), args.after.resolve()], Path(folder), args)
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.stderr.decode(errors="replace")) from error
