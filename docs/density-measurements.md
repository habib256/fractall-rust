# Density delivery measurements — 2026-12-02

Environment: Intel Core i7-10700F, 16 available logical CPUs, Linux x86_64,
Rust 1.100.0. CPU kernels were measured in release with the repository's
`target-cpu=native`, fat LTO and one codegen unit. Raw data:
[density-measurements.json](density-measurements.json),
[GPU probe](density-gpu-measurements.txt), and
[rejected/retained candidate comparison](density-candidate-comparison.json).

## Fidelity and raw data

The historical proximity shortcut rejected a counterexample escaping on iteration
95; f64 and MPC regression tests now retain it. Nebulabrot ceilings are iteration
counts, verified against independent Buddhabrot renders with ceilings 1, 2 and 3.
Changing a live calculation's definition is rejected. Adjacent seeds no longer
shift an overlapping chain population: both seed and chain index are mixed.

The corpus uses 48×36 pixels, a 120-iteration ceiling and Nebulabrot ceilings
20/60/120. Each scene has five independently seeded Metropolis populations with
200,000 measured proposals, plus uniform references of 800,000 proposals. Reference
seeds use a separate namespace, so neither measured estimator shares their sample
prefix. Four independent groups are maintained inside each Metropolis calculation.

Errors below are L2 norms of per-channel normalized raw histograms, before any
compression. Reference variation is the mean distance from reference seed 0 to
seeds 1–4. The last column is uniform coverage at the same requested wall-time
limit as Metropolis; actual elapsed time and batch-boundary overshoot are recorded
in JSON. Coverage counts all channels.

| Family | View | MH/reference error | Reference variation | MH coverage | Equal-time uniform coverage |
|---|---|---:|---:|---:|---:|
| Buddhabrot | ×1 | 0.00282 | 0.00106 | 100.0% | 100.0% |
| Buddhabrot | ×8 | 0.00572 | 0.00574 | 100.0% | 100.0% |
| Buddhabrot | ×40 | 0.02220 | 0.02861 | 100.0% | 92.9% |
| Buddhabrot | ×300 | 0.15220 | 0.21679 | 100.0% | 4.5% |
| Nebulabrot | ×1 | 0.00530 | 0.00189 | 100.0% | 100.0% |
| Nebulabrot | ×8 | 0.01265 | 0.01233 | 100.0% | 100.0% |
| Nebulabrot | ×40 | 0.04664 | 0.06143 | 100.0% | 79.7% |
| Nebulabrot | ×300 | 0.33689 | 0.47142 | 100.0% | 3.1% |
| AntiBuddhabrot | ×1 | 0.00520 | 0.00370 | 38.8% | 49.6% |
| AntiBuddhabrot | ×8 | 0.00915 | 0.01145 | 100.0% | 100.0% |
| AntiBuddhabrot | ×40 | 0.03996 | 0.05602 | 100.0% | 100.0% |
| AntiBuddhabrot | ×300 | 0.22496 | 0.30607 | 100.0% | 18.4% |

Global views use uniform sampling by default. Forced global Metropolis has more
sampling noise at this budget. At deep zooms, uniform references become sparse;
being within their variation is a consistency check, **not** proof of convergence.
At ×10²⁰ the separate five-seed MPC corpus records f64/MPC differences and coverage.
The f64 pixel grid is inadequate there. MPC precision does not establish statistical
convergence, and the GUI never stops from a claimed convergence percentage.

## Progressive rendering and persistence

- Exact integer equality passed for continuous versus split accumulation,
  save/reload and 1-thread versus 3-thread CPU execution, across all three families
  and both regimes. MPC warmup/measurement replay also passes across thread counts.
- Cancellation during an MPC orbit discards the incomplete batch. One debug test
  measured a 16.240 ms response after the cancellation request (not a universal bound).
- The headless GUI harness at 320×240, 500,000 proposals, in **debug** measured first
  snapshots at 211/206/285 ms and colored previews at 236/264/294 ms for Buddhabrot,
  Nebulabrot and Anti-Buddhabrot. Release first-batch timings are separately in JSON.
- GUI tests cover presentation-only recoloring, refinement, stale-worker rejection,
  empty histograms after navigation, candidate-only reuse, and retained checkpoint
  resolution after window resizing.
- Release CLI smoke tests with bilinear Nebulabrot confirmed exact histogram and PNG
  pixel equality between a 3,072-proposal continuous run and 2,048 + save/reopen +
  1,024 proposals. Recoloring its raw `.fmap` produced identical pixels.
- New PNG settings and density `.fmap` round-trip; old parameter defaults and legacy
  map coloring remain supported. Truncated, checksum-corrupt and incompatible
  checkpoints are rejected. A PNG or `.fmap` cannot resume sampling.

## CPU optimization decision

The final comparison alternates execution order over five repetitions of
**2,000,000 proposals**, timing complete uniform batches including allocation,
orbits, projection, deposition and deterministic merging. Every compared histogram
and counter was identical.

Global uniform Anti-Buddhabrot achieved **1.182× throughput**
(18.2% increase). Local integer accumulation is enabled
only for that global, point-filtered, non-MPC regime and only when its 33-plane-set
scratch estimate stays at or below 256 MiB. Other cases use the atomic path.
The worst measured ratio elsewhere in the final corpus was **0.991×**, within the
5% regression limit; those cases execute the same atomic backend in both runs.

The earlier Nebulabrot local prototype regressed once per-batch allocation and
merge costs were counted, despite a promising isolated deposit kernel, so it was
not enabled. Eight interleaved f64 orbits preserved trajectories but were slower
and remain diagnostic-only. Projection, atomic writes, warmup and colorization
measurements are included separately. Whole-process peak RSS for the combined
quality/profiling corpus was **235.9 MiB**; that includes retained reference and
prototype trajectories and is distinct from the scratch-memory cap.

## GPU decision

The available adapter was **llvmpipe**, a software CPU adapter. The isolated uniform
f32 prototype measured a median **0.399×** speedup (range 0.042–0.628×), including
sample generation, upload, dispatch and readback; startup was 0.367 s. It failed
the required 2× threshold, so no GPU density backend or active-session migration
was integrated. These results do not predict performance on a discrete GPU.
The standalone probe and its shader validation test are retained for measurement.

## Verification

The full library run passed **722 tests**, with 24 existing ignored tests. The final
focused suite passed **28 density tests**; its optional latency diagnostic was also
run explicitly. Video tests passed (74), and a further end-to-end density video test
verified raw keyframes, shared colorization, target resolution and cache reuse.
Binary tests and `cargo check --all-targets` passed. No golden images were changed.
An existing unrelated quad-double test's seed arithmetic was corrected to wrap
instead of overflowing in debug builds; renderer arithmetic was unchanged.

## 2026-12-23 — progressive rendering and checkpoint exports

Comparison with the pre-existing local release executable dated 2026-12-02.
The new CLI was built with the repository release profile. Each invocation
rendered a 1920×1080 image and wrote a PNG and a version 1 checkpoint to
local temporary storage. The before/after order alternated. Timings are
median wall times including process launch, rendering, colorization and disk
writes. Memory is the median peak resident set reported by GNU time, in MiB.
Every pair of PNGs and every pair of checkpoints matched byte for byte.

| Family | Metropolis ×40, ms | Peak MiB | Uniform ×1, ms | Peak MiB |
|---|---:|---:|---:|---:|
| Buddhabrot | 86.5 → 46.5 | 37.9 → 37.7 | 325 → 305 | 50.9 → 43.9 |
| Nebulabrot | 242 → 104 | 101.2 → 69.8 | 932 → 890 | 138.0 → 101.2 |
| Anti-Buddhabrot | 138.5 → 96 | 38.1 → 37.7 | 420 → 416 | 37.5 → 37.7 |

Metropolis used four runs per executable with 65,536 measured proposals
after 40,960 warmup proposals. Avoiding full-frame scratch histograms during
warmup matters particularly for these short runs. Uniform used three runs
with 2,000,000 proposals and no warmup. Uniform Anti-Buddhabrot showed
little change in elapsed time and a 0.25 MiB increase in peak RSS.

Exposure selection counts nonzero bins while retaining the largest candidates
in a bounded buffer. For a 7680×4320 plane this needs 518.4 KiB of scratch
space even when all bins are occupied. The full copy previously required at
least 253 MiB in that case. The selected value matched the full selection
on ascending, descending, mixed and sparse synthetic 8K planes. An ascending
plane is a worst case for this approach because each new value enters
the retained set. It was slower than full selection in the isolated check.

Reproduce the Metropolis case with each executable, substituting 16, 24 or
33 for the type. For the uniform case change the regime to Uniform, zoom to
1 and sample count to 2000000.

```sh
RAYON_NUM_THREADS=8 /usr/bin/time -f '%e seconds, %M KiB' \
  target/release/fractall-cli --type 24 --width 1920 --height 1080 \
  --density-samples 65536 --zoom 40 --iterations 120 \
  --density-settings '{"regime":"Metropolis","nebula_thresholds":[8,32,120]}' \
  --save-density run.fdensity --output run.png
```
