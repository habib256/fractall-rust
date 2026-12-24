# Orbit-density calculations

Buddhabrot, Nebulabrot and Anti-Buddhabrot now accumulate raw `u64` fixed-point
histograms. Exposure, gamma, logarithmic compression, palette and RGB exposure
sharing do not calculate any new orbits. The default reference is the 99.9th
percentile of nonzero pixels. The GUI smooths that reference during accumulation
and uses the exact value at completion; locking exposure fixes the reference.

## GUI

The density controls sit below the existing toolbar. **Pause** interrupts the
worker, including MPC orbits; a partially executed batch is discarded. **Resume**
continues toward the previous target and is disabled once that target is reached.
**Refine** adds the budget shown in **Proposals** to the current count. Editing
that field leaves existing samples intact.

**Save calculation** writes the latest complete snapshot in the background,
including the presentation settings at the time of the click. The snapshot can
lag the worker if the interface is busy. Fractall finishes any pending save
before closing. **Open calculation** and dropping a `.fdensity` file onto the
window both validate the file before replacing the current view. An interrupted
calculation with a finite target remembers how many proposals remain.
Opening a calculation enables **Keep calculation resolution** so a different
window size cannot silently discard the restored accumulation. Uncheck it to
start a new calculation sized to the window.

A proposal budget of zero selects the historical resolution-dependent default.
With a positive time limit and a zero proposal budget, time is the only limit.
Time limits stop at batch boundaries. Warmup proposals, measured proposals and
useful contributions are reported separately.

Changing a view or orbit definition starts empty histograms. Old chain points may
seed a new Metropolis warmup, but their trajectories, scores, RNG streams and
histograms are not reused. Presentation changes retain the calculation. The
sampler regime is chosen once per calculation. Four independently warmed
populations supply a coarse spatial disagreement indicator; this is neither a
percentage of convergence nor an automatic stopping rule.

## Family settings

- Buddhabrot retains escaping orbits between `minimum_escape` (default 0) and the
  iteration limit, inclusive. Proximity to zero does not establish boundedness.
- Nebulabrot uses cumulative RGB ceilings (default 50/500/5000). A ceiling is an
  iteration **count**, starting at one. Values must satisfy `0 < R <= G <= B`.
- Anti-Buddhabrot retains orbits that do not escape by the iteration limit.
  `transient` omits initial deposited points without changing that retention test.
- Point deposition is the default. Bilinear deposition conserves integer mass
  across the four taps before clipping at the image boundary. The Metropolis
  score accounts for that same clipped filter support.

Generic RGB-sample AA is disabled for densities. Use the orbit budget and deposit
filter instead. Density video keyframes also render at their target resolution.

## CLI

```sh
fractall-cli --type 16 --width 960 --height 720 --iterations 2000 \
  --density-seed 42 --density-samples 2000000 \
  --save-density first.fdensity --density-checkpoint-seconds 60 --output first.png

fractall-cli --from-density first.fdensity --density-samples 2000000 \
  --density-exposure -1 --density-gamma 1.8 \
  --save-density refined.fdensity --output refined.png

fractall-cli --type 24 --density-seconds 10 --output nebula.png \
  --density-settings '{"seed":42,"nebula_thresholds":[50,500,5000],"filter":"Bilinear"}'
```

`--density-checkpoint-seconds N` refreshes the file specified by `--save-density`
after the first complete batch at least N seconds after the previous save.
The interval must be positive. Warmup can be checkpointed too. A successful
run saves the final state even when the interval has not elapsed. The time
limit includes checkpoint writes. Use separate paths for the PNG, map and
checkpoint. Resuming and saving to the same checkpoint is supported.

To finish an interrupted finite run from its last periodic save, use

```sh
fractall-cli --from-density first.fdensity --save-density first.fdensity \
  --density-checkpoint-seconds 60 --output first.png
```

Without explicit limits, the CLI finishes the saved target if one is pending.
For completed calculations and older checkpoints without a target it adds one
initial budget. A time limit alone on resume runs until the deadline.

`--density-samples` counts **additional measured proposals** on resume. Set it to
zero to recolor a checkpoint without advancing it. `--density-seconds` limits the
whole call, including warmup. If both limits are supplied, the first reached
wins. Only added budget/time and presentation can override a checkpoint; view,
seed, resolution and formula overrides are rejected.

`--density-settings` and `--density-presentation` accept JSON objects with defaults
for omitted fields. The GUI's canonical command emits both. Sampling regimes are
`Auto`, `Uniform` and `Metropolis`; filters are `Point` and `Bilinear`.

## Files and reproducibility

`.fdensity` version 1 stores exact parameters, the selected CPU precision and
regime, all histograms, group diagnostics, RNG states, chain points and mutation
scales, warmup phase and counters. Chain trajectories are deterministically
reconstructed at the saved precision. Files have a length and checksum and are
written through a temporary neighbor followed by atomic replacement. Truncated,
corrupt, incompatible and inconsistent files are rejected.

On the same numerical environment, changing the Rayon thread count or splitting
an accumulation across pause, serialization and process restart leaves integer
histograms exactly unchanged. CPU/GPU migration of an active calculation is not
supported. Numerical-library or hardware changes are outside that bitwise contract.

PNG files contain pixels and parameters, including the accumulated proposal
count, but never checkpoint sampling states. A PNG starts a new calculation.
Legacy `.fmap` files remain recolorable and cannot resume accumulation. New density
`.fmap` files use version 2 with raw histograms; they support shared colorization
in CLI and video but likewise contain no resumable chains.

## Validation and measurements

The counterexample `c = -0.023293804616416836 - 0.7626456622642637i` is near zero at
the old cutoff but escapes at iteration 95. Both f64 and MPC tests retain it.
Other tests cover the three family ceilings, transients, clipped bilinear mass,
overflow rollback, checkpoints during warmup and measurement, cancellation,
save/reload and thread changes, GUI recoloring and navigation isolation, and
PNG/map metadata compatibility.

The fixed corpus and experimental kernel probes can be reproduced with:

```sh
cargo run --release --example density_bench -- 200000 > density-results.json
cargo run --release --example density_gpu_probe > density-gpu.txt
cargo test --lib density
```

The corpus compares normalized raw channels over five seeds for every family at
×1, ×8, ×40 and ×300, plus an MPC scene at ×10²⁰. Uniform-reference variation and
Metropolis variation are reported separately. An empty or sparse uniform reference
at a deep zoom is not evidence that the chain has converged. MPC fixes numerical
resolution, not statistical convergence.

Kernel diagnostics isolate orbit/projection work, projection, atomic deposition,
local deposition plus deterministic integer merging, warmup and colorization.
The local prototype refuses additional allocations beyond 256 MiB. The GPU probe
is an isolated uniform f32 experiment; it cannot read or alter CPU checkpoints.
Measurements and adoption decisions are recorded in `density-measurements.md`.
