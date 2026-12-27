#!/usr/bin/env python3
"""Chasse aux pixels faux sur des bords tirés au hasard.

Marche de bord en bord jusqu'à une profondeur tirée au sort, ne garde que les
vues structurées (au moins 20 comptes distincts : une vue uniforme ne prouve
rien), puis compare le rendu de production au GMP pur. Un écart n'est retenu que
si deux précisions, l'une double de l'autre, rendent le même compte.

    python3 scripts/hunt_edges.py fam --seconds 120 --seed 3
    python3 scripts/hunt_edges.py deep --seconds 400 --slow 5

Scènes : types, hybrids, planes, fam (familles à perturbation), deep (1e130 à
1e330). Code de sortie 1 si un pixel est faux.
"""
import argparse
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal as D, getcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harnesslib.axes_precision import read_fmap_iterations  # noqa: E402

W, H = 33, 21
JULIA = {4, 5, 9, 11, 25, 26, 27, 28, 29, 30, 31}
DENSITY_FREE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 19, 20, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32]
FAMILY = [3, 3, 4, 13, 14, 8, 18, 19]
PHASES = ["mandelbrot", "burning_ship", "tricorn", "celtic", "buffalo", "perpendicular_burning_ship"]
OPCODES = [
    "sqr add", "absx absy sqr add", "sqr absx add", "negy sqr add", "sqr rot{30} add", "absx sqr add",
    "sqr absy add", "sqr store mul add", "absx absy sqr store mul add", "sqr rot{77} absx add",
]
ZOOMS = {
    "types": [1e3, 1e6, 1e9, 1e13, 1e16, 1e22, 1e40],
    "hybrids": [1e4, 1e9, 1e13, 1e18, 1e30, 1e80],
    "planes": [1e3, 1e8, 1e14, 1e18, 1e25],
    "fam": [1e6, 1e13, 1e18, 1e30, 1e60, 1e120],
    "deep": ["1e130", "1e200", "1e285", "1e300", "1e315", "1e330"],
}


def formula(kind, r):
    if kind == "hybrids" or (kind == "deep" and r.random() < 0.25):
        if r.random() < 0.5:
            return ["--type", "3", "--phases", ",".join(r.choice(PHASES) for _ in range(r.randint(2, 3)))]
        return ["--type", "3", "--opcodes", " ".join(r.choice(OPCODES) for _ in range(r.randint(1, 2)))]
    if kind == "planes":
        return ["--type", str(r.choice([3, 8, 13, 14, 18, 19, 23])), "--plane", str(r.randint(1, 6))]
    t = r.choice(DENSITY_FREE if kind == "types" else FAMILY)
    args = ["--type", str(t)]
    if t in JULIA:
        args += [f"--julia-re={r.uniform(-1.2, 0.5):.6f}", f"--julia-im={r.uniform(-0.9, 0.9):.6f}"]
    if t in (23, 29):
        args += ["--multibrot-power", str(r.choice([2.5, 3, 4, 3.5, 5, 2.2, 3.7]))]
    if t == 6:
        args += ["--multibrot-power", str(r.choice([3, 4, 5, 7]))]
    return args


def view(cx, cy, zoom):
    return [f"--center-x-hp={cx:f}", f"--center-y-hp={cy:f}", "--zoom", f"{zoom:.6E}"]


class Hunt:
    def __init__(self, exe, kind, seed, threads, folder):
        self.exe, self.kind, self.seed, self.folder = exe, kind, seed, folder
        self.env = dict(os.environ, RAYON_NUM_THREADS=str(threads))

    def render(self, args, name, timeout=60):
        out = f"{self.folder}/{name}"
        cmd = [self.exe, *args, "--width", str(W), "--height", str(H), "--output", out + ".png", "--output-map", out + ".fmap"]
        t = time.time()
        try:
            p = subprocess.run(cmd, env=self.env, capture_output=True, text=True, timeout=timeout)
            if p.returncode:
                raise RuntimeError(p.stderr[-300:])
            return read_fmap_iterations(Path(out + ".fmap")), p.stderr, time.time() - t
        finally:
            for ext in (".png", ".fmap"):
                Path(out + ext).unlink(missing_ok=True)

    def walk(self, r, args, name, most):
        """Vue structurée au plus près de la profondeur visée, ou None."""
        start, deep = time.time(), self.kind == "deep"
        look = lambda x, y, z: self.render(args + view(x, y, z) + ["--iterations", str(most)], name)[0]
        for _ in range(12):
            x, y, zoom = D(repr(r.uniform(-1.6, 1.2))), D(repr(r.uniform(-1.3, 1.3))), D(2)
            counts = look(x, y, zoom)
            if len(set(counts)) >= 6:
                break
        else:
            return None
        target, misses = D(r.choice(ZOOMS[self.kind])), 0
        while zoom < target and misses < (30 if deep else 8) and time.time() - start < (110 if deep else 25):
            low = sorted(counts)[W * H * r.choice([1, 5, 8]) // 10]
            edges = [
                i for i in range(W * H)
                if i % W and i // W and low <= counts[i] < most and (counts[i] != counts[i - 1] or counts[i] != counts[i - W])
            ]
            if not edges:
                break
            i, span = r.choice(edges), D(4) / zoom
            u = (D(i % W) + D(repr(r.random())) - D(W) / 2) / H * span
            v = ((D(i // W) + D(repr(r.random()))) / H - D("0.5")) * span
            closer = min(target, zoom * r.choice([20, 100, 1000] if deep else [5, 10, 20]))
            seen = look(x + u, y + v, closer)
            if len(set(seen)) >= 20:
                x, y, zoom, counts, misses = x + u, y + v, closer, seen, 0
            else:
                misses += 1
        return view(x, y, zoom) if len(set(counts)) >= 20 else None

    def scene(self, k):
        """(ligne à afficher, faux ?, secondes de production) ou None."""
        getcontext().prec = 700  # (propre à chaque fil)
        r = random.Random(self.seed * 100_000 + k)
        args, name = formula(self.kind, r), f"{self.kind}-{k}"
        n = r.choice([3000, 5000] if self.kind == "deep" else [200, 500, 1000, 2500])
        try:
            where = self.walk(r, args, name, max(n, 300))
            if where is None:
                return None
            if r.random() < 0.15 and self.kind != "planes":
                args = args + ["--rotation", f"{r.uniform(0, 90):.3f}"]
            args = args + where + ["--iterations", str(n)]
            counts, log, seconds = self.render(args, name)
            bits = int(320 + float(D(where[3]).log10()) * 3.33 + n)
            judge = lambda b, t: self.render(args + ["--algorithm", "gmp", "--precision-bits", str(b)], name, t)[0]
            once = judge(bits, 200)
            wrong = [i for i in range(W * H) if counts[i] != once[i]]
            if wrong:
                twice = judge(2 * bits, 400)
                wrong = [i for i in wrong if once[i] == twice[i]]
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            return f"ERREUR {type(e).__name__} {str(e)[:200]} : {shlex.join(args)}", False, 0.0
        said = " (averti)" if "not guaranteed" in log or "unreliable pixels" in log else ""
        verdict = f"FAUX {len(wrong)} px{said} {[(i, counts[i], once[i]) for i in wrong[:3]]}" if wrong else "juste"
        return f"{verdict}, {seconds:.2f} s, zoom {where[3]} : {shlex.join(args)}", bool(wrong), seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=sorted(ZOOMS))
    ap.add_argument("--exe", default="target/release/fractall-cli")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--size", default="33x21", help="320x180 et --jobs 1 : étages par échantillon, preuves par blocs, GPU")
    ap.add_argument("--slow", type=float, default=float("inf"), help="signale aussi les rendus plus longs")
    o = ap.parse_args()
    global W, H
    W, H = map(int, o.size.split("x"))
    end = time.time() + o.seconds
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(o.jobs) as pool:
        hunt = Hunt(o.exe, o.kind, o.seed, max(1, (os.cpu_count() or 4) // o.jobs), folder)

        def lane(k):
            found = []
            while time.time() < end:
                if (one := hunt.scene(k)) is not None:
                    found.append(one)
                k += o.jobs
            return found

        scenes = [s for lane_found in pool.map(lane, range(o.jobs)) for s in lane_found]
    for line, wrong, seconds in scenes:
        if wrong or line.startswith("ERREUR") or seconds > o.slow:
            print(line)
    bad = sum(s[1] for s in scenes)
    print(f"{o.kind} : {len(scenes)} vues structurées jugées, {bad} avec des pixels faux")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
