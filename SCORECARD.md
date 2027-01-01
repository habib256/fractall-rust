<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2027-01-01T08:44:39+00:00
- **Commit** : `ba8567a`  ⚠️ arbre modifié (dirty)
- **Machine** : Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz · 16 threads · Linux 7.0.0-56-generic
- **Tier** : quick · 256×256 · quality 96×96 · runs=1 · axes=speed,parity,quality,fuzz,precision,truth,wisdom,types,goldens,profile,bench
- **F3** : /home/gistarcade/src/fractall-rust/fraktaler-3-3.1/fraktaler-3-3.1.linux
- **Baseline** : `harness/baseline.json` (cd05f6a · tier standard · 2026-07-12)
- _baseline présente mais tier différent (standard) — pas de delta._

## Vitesse (ratio fractall/F3, <1 = fractall gagne)

_F3 indisponible — timings fractall seuls (voir history JSON)._

| Métrique | Valeur | vs baseline |
|---|---:|---|
| geomean ratio | — |  |
| pire ratio | — | |
| wins (ratio<1) | 0 | |
| timeouts | 0 | |
| cas comparés | 0/10 | |

### Temps fractall par cas (vitesse intrinsèque)

- _pas d'auto-ratio : baseline d'une autre machine._
- temps cumulé : **2.546 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.010 | 0.010 | — | — | — |
| `spiral` | 0.018 | 0.018 | — | — | — |
| `flake` | 0.065 | 0.065 | — | — | — |
| `glitch_test_2` | 0.033 | 0.033 | — | — | — |
| `e50` | 0.116 | 0.116 | — | — | — |
| `e113` | 0.066 | 0.066 | — | — | — |
| `e401` | 0.066 | 0.066 | — | — | — |
| `e1000` | 0.068 | 0.068 | — | — | — |
| `floral_fantasy` | 0.034 | 0.034 | — | — | — |
| `dragon` | 2.071 | 2.071 | — | — | — |

## Parité (compare_f3 — Δsmooth-iter vs F3)

_F3 présent mais deps Python EXR absentes (numpy/OpenEXR/Pillow) — axe non exécuté (`harness.py doctor`)._

## Qualité (fractall-quality suite — perturbation vs GMP)

| Verdict | Nombre | vs baseline |
|---|---:|---|
| PASS | 17 |  |
| WARN | 0 |  |
| FAIL | 0 |  |

## Fuzz (sondes aléatoires pert vs GMP)

- seed `20260714` · 4 sondes → **4 PASS · 0 WARN · 0 FAIL**

## Précision d'orbite (juge ×4)

- 12 cas à 96² → **12 PASS · 0 WARN · 0 FAIL** (itérations brutes vs orbite à précision ×4)

| Cas | prec | juge | pixels ≠ | % | verdict |
|---|---:|---:|---:|---:|---|
| `test5` | 256 | 1024 | 0 | 0.000 | PASS |
| `flake` | 672 | 2688 | 0 | 0.000 | PASS |
| `glitch_test_2` | 523 | 2092 | 0 | 0.000 | PASS |
| `e50` | 315 | 1260 | 0 | 0.000 | PASS |
| `e113` | 526 | 2104 | 0 | 0.000 | PASS |
| `e401` | 1481 | 5924 | 0 | 0.000 | PASS |
| `e1000` | 3471 | 13884 | 0 | 0.000 | PASS |
| `floral_fantasy` | 432 | 1728 | 0 | 0.000 | PASS |
| `dragon` | 785 | 3140 | 0 | 0.000 | PASS |
| `golden_spider` ⚑ | 653 | 2612 | 0 | 0.000 | PASS |
| `e227` ⚑ | 905 | 3620 | 0 | 0.000 | PASS |
| `evolution_trees` ⚑ | 906 | 3624 | 0 | 0.000 | PASS |

_⚑ = sentinelle (précision F3 nue : 2-4 % faux avant la marge +64 b)._

## Vérité (rendu de production vs tier dd)

- 24 cas à 96² → **24 PASS · 0 WARN · 0 FAIL** (itérations brutes du rendu par défaut vs frame `--dd-tier`)

| Cas | path | pixels ≠ | % | verdict |
|---|---|---:|---:|---|
| `test5` | bytecode_f64 | 0 | 0.000 | PASS |
| `flake` | bytecode_f64 | 0 | 0.000 | PASS |
| `glitch_test_2` | bytecode_f64 | 0 | 0.000 | PASS |
| `e50` | bytecode_f64 | 0 | 0.000 | PASS |
| `e113` | bytecode_f64 | 0 | 0.000 | PASS |
| `e401` | bytecode_exp | 0 | 0.000 | PASS |
| `e1000` | bytecode_exp | 0 | 0.000 | PASS |
| `floral_fantasy` | bytecode_f64 | 0 | 0.000 | PASS |
| `dragon` | bytecode_f64 | 0 | 0.000 | PASS |
| `e227` ⚑ | bytecode_f64 | 0 | 0.000 | PASS |
| `golden_spider` ⚑ | bytecode_f64 | 0 | 0.000 | PASS |
| `rug` ⚑ | bytecode_f64 | 0 | 0.000 | PASS |
| `olbaid2` ⚑ | bytecode_exp | 0 | 0.000 | PASS |
| `leaded_glass` ⚑ | bytecode_f64 | 0 | 0.000 | PASS |
| `std:seahorse_1e4_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:seahorse_1e7_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:seahorse_1e10_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:elephants_1e4_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:elephants_1e7_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:elephants_1e10_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:minibrot_1e4_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:minibrot_1e7_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:minibrot_1e10_2500` | std_f64 | 0 | 0.000 | PASS |
| `std:elephants_1e7_60000` | std_f64 | 3 | 0.007 | PASS |

_⚑ = sentinelle (rendu par défaut faux avant les correctifs du 2026-11-06). Un FAIL se juge contre le GMP pur : le dd a son propre plancher._

## Wisdom (décisions automatiques : regret et itérations auto)

- **16 PASS** — 256×160, 3 passes entrelacées (médiane)

**Regret de routage** — `auto` contre chaque plan forcé ; le regret ne compte qu'à sortie équivalente.

| Décision | path auto | auto (s) | meilleure équivalente | regret | plus rapide à sortie ≠ | verdict |
|---|---|---:|---|---:|---|---|
| `harmonic:flake` | bytecode_f64 | 0.041 | `bla` 0.041 s | 1.011 | — | PASS |
| `harmonic:mitosis` | bytecode_f64 | 0.056 | `lla` 0.054 s | 1.038 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64 | 0.077 | `bla` 0.075 s | 1.016 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.112 | `bla` 0.110 s | 1.014 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.035 | `bla` 0.032 s | 1.106 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.023 | `f64` 0.023 s | 1.021 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.045 | `perturbation` 0.035 s | 1.301 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.043 | `perturbation` 0.038 s | 1.132 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.052 | `f64` 0.051 s | 1.005 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.034 | 187 | ×1.058 | 0.03 | 0.03 | PASS |
| `julia_home` | 100 | 0.029 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.032 | 960 | — | 0.0 | 0.01 | PASS |
| `seahorse_1e7` | 90000 | 0.159 | 90000 | — | 0.09 | 0.19 | PASS |
| `elephants_1e7` | 60000 | 0.022 | 60000 | — | 0.14 | 0.63 | PASS |
| `barnsley_m_zoom` | 52466 | 0.308 | 52466 | — | 0.99 | 8.48 | PASS |
| `multibrot_zoom` | 10000 | 0.330 | 10000 | — | 2.3 | 9.75 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **64 PASS** — vitesse à 256×160, juge GMP à 64×40 ; temps cumulé **51.169 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.011 | 11616.887 | 0.4 | determinism | PASS |
| 2 Dragon | home | — | 0.014 | 766.701 | 7.2 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.014 | 8.755 | 634.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.052 | 7.31 | 2789.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.012 | 576.494 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.012 | 40.817 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.015 | 97.261 | 58.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.101 | 25.842 | 1527.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.010 | 0.943 | 4149.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.012 | 1.177 | 3865.6 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.015 | 40.952 | 144.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.104 | 8.696 | 4658.6 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 1.330 | 694.351 | 748.3 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 8 Buffalo | edge | std_f64 | 22.441 | 2850.577 | 3075.2 | 0 px ≠ GMP 8192 b (0.00 %) — juge convergé | PASS |
| 9 BarnsleyJulia | home | std_f64 | 0.013 | 216.97 | 24.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.016 | 83.4 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.077 | 30.654 | 983.6 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 2.046 | 246.903 | 3236.6 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 11 MagnetJulia | home | std_f64 | 0.011 | 1.47 | 2962.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.013 | 2.418 | 2090.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.033 | 3.528 | 3618.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.403 | 43.212 | 3642.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.332 | 244.165 | 530.4 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 13 BurningShip | edge | std_f64 | 4.822 | 549.175 | 3430.1 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 14 Tricorn | home | std_f64 | 0.015 | 18.274 | 311.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.042 | 5.103 | 3235.6 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.013 | 3.869 | 1314.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.089 | 13.361 | 2592.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.051 | 0.0 | 57975193.6 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.093 | 0.002 | 20971443.0 | determinism | PASS |
| 17 Lyapunov | home | — | 0.014 | 7.623 | 713.7 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.014 | 5.636 | 963.8 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.069 | 54.845 | 493.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 2.486 | 295.978 | 3281.1 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | home | std_f64 | 0.387 | 185.449 | 815.1 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | edge | std_f64 | 2.133 | 228.583 | 3645.6 | 0 px ≠ GMP 1024 b (0.00 %) — juge convergé | PASS |
| 20 AlphaMandelbrot | home | std_f64 | 0.015 | 8.051 | 749.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.132 | 17.451 | 2950.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.014 | 178.893 | 30.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.048 | 14.526 | 1284.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.014 | 120.543 | 46.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.152 | 14.274 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.271 | 134.087 | 789.3 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 23 Multibrot | edge | std_f64 | 11.104 | 1485.75 | 2919.5 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 24 Nebulabrot | home | — | 0.054 | 0.0 | 142775372.8 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.093 | 0.001 | 44000921.4 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.011 | 860.096 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.012 | 183.04 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.012 | 794.884 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.011 | 151.067 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.018 | 138.093 | 51.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.643 | 95.845 | 2620.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.011 | 973.447 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.012 | 198.692 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.012 | 4.206 | 1092.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.012 | 1.999 | 2415.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.013 | 419.279 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.014 | 39.744 | 134.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.011 | 2050.641 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.011 | 255.919 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.085 | 27.383 | 1210.6 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.546 | 71.199 | 2994.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.037 | 0.0 | 1323878323.2 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.486 | 0.009 | 20972074.9 | determinism | PASS |

_Le juge GMP double sa précision jusqu'à converger, et juge alors tous les pixels. « px décidés faux » : échelle arrêtée avant, jugement sur les seuls pixels de même compte fini à tous les barreaux. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Goldens (pixel-exact)

- 🟢 VERT

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 32.4 % · bla 6.9 % · pixels 15.5 % · post 33.8 % · save 0.4 % · other 11.1 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×7, post ×2, pixels ×1
- paths : bytecode_exp, bytecode_f64, std_f64 · pic RSS max 487 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.038 | 0.0 | 2.6 | 2.6 | 2.6 | 26.2 | 65.9 | 2.543 | 40.690 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.038 | 0.0 | 0.0 | 26.2 | 0.0 | 0.0 | 73.8 | 0.300 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64 | harmonic_lla | 0.078 | 6.4 | 6.4 | 32.0 | 10.2 | 0.0 | 44.9 | 0.012 | 0.197 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64 | harmonic_lla | 0.049 | 2.0 | 4.1 | 26.6 | 4.1 | 0.0 | 63.1 | 0.025 | 0.408 | 7779 |  | 0.02 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.120 | 22.5 | 8.3 | 18.3 | 26.7 | 0.0 | 24.2 | 0.002 | 0.031 | 172455 |  | 2.21 | 31 |
| `e113` | bytecode_f64 | harmonic_lla | 0.059 | 6.8 | 5.1 | 27.2 | 13.6 | 0.0 | 47.2 | 0.011 | 0.172 | 22729 |  | 0.09 | 12 |
| `e401` | bytecode_exp | bla | 0.074 | 13.6 | 2.7 | 31.2 | 10.9 | 0.0 | 41.7 | 0.013 | 0.204 | 27584 |  | 0.08 | 13 |
| `e1000` | bytecode_exp | bla | 0.073 | 12.4 | 1.4 | 45.3 | 1.4 | 0.0 | 39.6 | 0.030 | 0.484 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64 | harmonic_lla | 0.044 | 2.3 | 2.3 | 29.5 | 2.3 | 0.0 | 63.7 | 0.092 | 1.472 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 2.197 | 38.2 | 7.5 | 12.4 | 39.9 | 0.0 | 2.0 | 0.001 | 0.017 | 3921444 |  | 2.10 | 487 |

## Bench — débit par technique (`--wisdom-bench` isolé)

| Technique | iters/s | ns/iter | taille | vs baseline |
|---|---:|---:|---:|---:|
| cpu_std_f64 | 1.798e+10 | 0.056 | 1024² | — |
| cpu_perturb_f64 | 2.378e+11 | 0.004 | 1024² | — |
| cpu_perturb_exp | 1.566e+11 | 0.006 | 1024² | — |
| cpu_perturb_dd | 4.467e+10 | 0.022 | 1024² | — |
| cpu_perturb_f64_mid | 2.004e+10 | 0.050 | 1024² | — |
| gpu_std_f32 | 4.579e+09 | 0.218 | 2048² | — |
| gpu_perturb_f64 | 6.340e+09 | 0.158 | 1024² | — |
| gpu_perturb_f32 | 6.273e+09 | 0.159 | 2048² | — |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-12-25 22:14 | `9ddefe5` | micro | — | — | — | — | —/— | — | — | — | — | 0 |
| 2026-12-26 04:31 | `62fc171` | micro | — | 0 | 2.402 | — | —/— | — | — | — | 18.4 | 0 |
| 2026-12-26 12:28 | `8a420c2` | micro | — | 0 | 2.967 | — | —/— | — | — | — | 18.0 | 2 |
| 2026-12-26 21:40 | `c3f88b6` | micro | — | 0 | 2.001 | — | —/— | — | — | — | 5.5 | 0 |
| 2026-12-27 15:21 | `8ecf5a0` | micro | — | 0 | 1.940 | — | —/— | — | — | — | 5.9 | 0 |
| 2027-01-01 08:44 | `ba8567a` | quick | — | 0 | 2.546 | — | —/— | 17/0/0 | 4/0/0 | 🟢 | 15.5 | 0 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 22.44 | types | `8:Buffalo:edge` | rendu `std_f64` — 2850.577 ns/pixel·itération·thread (3075.2 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 2 | 11.10 | types | `23:Multibrot:edge` | rendu `std_f64` — 1485.75 ns/pixel·itération·thread (2919.5 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 3 | 4.82 | types | `13:BurningShip:edge` | rendu `std_f64` — 549.175 ns/pixel·itération·thread (3430.1 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 4 | 2.49 | types | `18:PerpendicularBurningShip:edge` | rendu `std_f64` — 295.978 ns/pixel·itération·thread (3281.1 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 2.30 | wisdom | `iter:multibrot_zoom` | sonde d'itérations automatiques (24 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 6 | 2.13 | types | `19:Celtic:edge` | rendu `std_f64` — 228.583 ns/pixel·itération·thread (3645.6 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 7 | 2.05 | types | `10:BarnsleyMandelbrot:edge` | rendu `std_f64` — 246.903 ns/pixel·itération·thread (3236.6 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 8 | 1.33 | types | `8:Buffalo:home` | rendu `std_f64` — 694.351 ns/pixel·itération·thread (748.3 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 29 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

_aucun gap détecté 🎉_

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
