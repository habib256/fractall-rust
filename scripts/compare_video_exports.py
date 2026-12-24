"""Measure two Linux video builds on the same maps. Needs GNU time and Pillow."""
import argparse
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from PIL import Image


def measure(directory, binaries, animated, runs):
    config = directory / "input.toml"
    config.write_text(
        """[location]
zoom = "4"
real = "-0.743643887037151"
imag = "0.13182590420533"
[image]
width = 960
height = 540
supersample = 1
[fractal]
iterations = 150
[video]
fps = 20
velocity = "1.0"
""" + ('[lighting]\nenable = true\n[dynamics]\npalette_offset = "0/0,2/1"\n'
       if animated else "")
    )
    env = dict(os.environ, RAYON_NUM_THREADS="8")

    def run(*cmd):
        subprocess.run(cmd, check=True, cwd=directory, env=env, stdout=subprocess.DEVNULL)

    run(binaries[0], "plan", config, "-p", directory)
    run(binaries[0], "render", directory)
    results = [[], []]
    expected = None
    for i in range(runs):
        for j in ([1, 0] if i % 2 else [0, 1]):
            with tempfile.TemporaryDirectory(dir=directory) as path:
                stamp = time.perf_counter()
                run("/usr/bin/time", "-f", "%M", "-o", "rss.txt", binaries[j],
                    "assemble", directory, "--frames-dir", path)
                seconds = time.perf_counter() - stamp
                rss = int((directory / "rss.txt").read_text()) / 1024
                frames = sorted(Path(path).glob("frame_*.png"))
                if len(frames) != 41:
                    raise RuntimeError(f"Expected 41 frames, got {len(frames)}")
                digest = hashlib.sha256()
                for frame in frames:
                    with Image.open(frame) as im:
                        if im.size != (960, 540):
                            raise RuntimeError(f"Wrong dimensions {im.size}")
                        digest.update(im.convert("RGB").tobytes())
                if expected is not None and digest.digest() != expected:
                    raise RuntimeError(f"Different RGB in run {i} of {binaries[j]}")
                expected = digest.digest()
                mib = sum(f.stat().st_size for f in frames) / (1024 * 1024)
                results[j].append((seconds, rss, mib))

    print("Moving palette and lighting" if animated else "Static palette")
    for binary, rows in zip(binaries, results):
        seconds, rss, mib = map(statistics.median, zip(*rows))
        print(f"{binary}  {seconds:.3f} s  {rss:.1f} MiB RSS  {mib:.2f} MiB PNG")
    print("RGB identical", expected.hex(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    bins = [args.before.resolve(), args.after.resolve()]
    with tempfile.TemporaryDirectory(prefix="fractall-movie-") as directory:
        for animated in [False, True]:
            measure(Path(directory), bins, animated, args.runs)
