<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-27T15:21:11+00:00
- **Commit** : `8ecf5a0`  ⚠️ arbre modifié (dirty)
- **Machine** : Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz · 16 threads · Linux 7.0.0-48-generic
- **Tier** : micro · 128×128 · quality 48×48 · runs=1 · axes=speed,truth,wisdom,types,profile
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
- temps cumulé : **1.940 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.010 | 0.010 | — | — | — |
| `spiral` | 0.009 | 0.009 | — | — | — |
| `flake` | 0.017 | 0.017 | — | — | — |
| `glitch_test_2` | 0.010 | 0.010 | — | — | — |
| `e50` | 0.115 | 0.115 | — | — | — |
| `e113` | 0.033 | 0.033 | — | — | — |
| `e401` | 0.036 | 0.036 | — | — | — |
| `e1000` | 0.033 | 0.033 | — | — | — |
| `floral_fantasy` | 0.009 | 0.009 | — | — | — |
| `dragon` | 1.669 | 1.669 | — | — | — |

## Vérité (rendu de production vs tier dd)

- 24 cas à 48² → **24 PASS · 0 WARN · 0 FAIL** (itérations brutes du rendu par défaut vs frame `--dd-tier`)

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
| `std:elephants_1e7_60000` | std_f64 | 2 | 0.019 | PASS |

_⚑ = sentinelle (rendu par défaut faux avant les correctifs du 2026-11-06). Un FAIL se juge contre le GMP pur : le dd a son propre plancher._

## Wisdom (décisions automatiques : regret et itérations auto)

- **16 PASS** — 128×80, 2 passes entrelacées (médiane)

**Regret de routage** — `auto` contre chaque plan forcé ; le regret ne compte qu'à sortie équivalente.

| Décision | path auto | auto (s) | meilleure équivalente | regret | plus rapide à sortie ≠ | verdict |
|---|---|---:|---|---:|---|---|
| `harmonic:flake` | bytecode_f64 | 0.025 | `bla` 0.018 s | 1.418 | — | PASS |
| `harmonic:mitosis` | bytecode_f64 | 0.030 | `bla` 0.029 s | 1.046 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64 | 0.060 | `bla` 0.069 s | 0.879 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.080 | `bla` 0.092 s | 0.871 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.029 | `bla` 0.027 s | 1.071 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.012 | `f64` 0.013 s | 0.976 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.015 | `perturbation` 0.012 s | 1.198 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.024 | `perturbation` 0.019 s | 1.291 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.017 | `perturbation` 0.016 s | 1.046 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×0.982 | 0.03 | 0.03 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.09 | 0.13 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.11 | 0.26 | PASS |
| `barnsley_m_zoom` | 80000 | 0.195 | 80000 | — | 1.7 | 5.19 | PASS |
| `multibrot_zoom` | 10000 | 0.430 | 10000 | — | 2.26 | 6.11 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **64 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **16.067 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.007 | 18837.619 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 2160.078 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.136 | 334.578 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.016 | 9.149 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.007 | 1347.972 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.075 | 1001.802 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.009 | 249.021 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.085 | 86.923 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.075 | 28.225 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.007 | 3.02 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.076 | 736.878 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.023 | 7.793 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.520 | 1080.919 | 751.1 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 8 Buffalo | edge | std_f64 | 6.589 | 3317.943 | 3102.7 | 0 px ≠ GMP 8192 b (0.00 %) — juge convergé | PASS |
| 9 BarnsleyJulia | home | std_f64 | 0.074 | 4618.691 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.008 | 161.014 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.026 | 42.152 | 979.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.600 | 291.446 | 3215.0 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 11 MagnetJulia | home | std_f64 | 0.007 | 3.835 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.070 | 52.414 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.012 | 5.055 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.114 | 49.061 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.151 | 442.044 | 532.3 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 13 BurningShip | edge | std_f64 | 1.358 | 617.902 | 3433.0 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 14 Tricorn | home | std_f64 | 0.009 | 43.884 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.019 | 8.991 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.024 | 28.153 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.026 | 15.861 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.013 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.021 | 0.002 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.009 | 18.636 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.009 | 14.763 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.032 | 100.038 | 495.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.725 | 344.312 | 3289.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | home | std_f64 | 0.172 | 328.683 | 815.2 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | edge | std_f64 | 0.819 | 352.418 | 3632.4 | 0 px ≠ GMP 1024 b (0.00 %) — juge convergé | PASS |
| 20 AlphaMandelbrot | home | std_f64 | 0.008 | 15.824 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.034 | 18.048 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.009 | 499.603 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.018 | 21.721 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 277.692 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.042 | 15.807 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.126 | 252.415 | 781.6 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 23 Multibrot | edge | std_f64 | 3.099 | 1645.172 | 2942.9 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 24 Nebulabrot | home | — | 0.017 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.076 | 0.003 | 43963698.9 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.007 | 2145.229 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.008 | 482.073 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.007 | 2001.447 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 382.898 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.008 | 242.955 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.262 | 156.319 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 2639.517 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.007 | 464.562 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.007 | 10.649 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.008 | 5.155 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.007 | 975.811 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.018 | 212.806 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.008 | 5508.442 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 666.177 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.039 | 50.534 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.169 | 88.647 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.014 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.105 | 0.008 | 20972051.3 | determinism | PASS |

_Le juge GMP double sa précision jusqu'à converger, et juge alors tous les pixels. « px décidés faux » : échelle arrêtée avant, jugement sur les seuls pixels de même compte fini à tous les barreaux. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 41.0 % · bla 4.9 % · pixels 5.9 % · post 30.2 % · save 2.8 % · other 15.3 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×8, save ×1, orbit ×1
- paths : bytecode_exp, bytecode_f64, std_f64 · pic RSS max 442 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.035 | 0.0 | 2.9 | 0.0 | 0.0 | 0.0 | 97.1 | 0.000 | 0.000 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.031 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.500 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64 | harmonic_lla | 0.036 | 8.4 | 8.4 | 14.1 | 0.0 | 0.0 | 69.1 | 0.010 | 0.158 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64 | harmonic_lla | 0.028 | 3.6 | 3.6 | 10.7 | 3.6 | 0.0 | 78.7 | 0.024 | 0.376 | 7789 |  | 0.01 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.191 | 13.1 | 3.7 | 13.6 | 16.3 | 31.5 | 21.9 | 0.009 | 0.147 | 172456 |  | 2.08 | 27 |
| `e113` | bytecode_f64 | harmonic_lla | 0.074 | 8.1 | 2.7 | 5.4 | 4.0 | 0.0 | 79.8 | 0.011 | 0.172 | 22729 |  | 0.10 | 12 |
| `e401` | bytecode_exp | bla | 0.049 | 20.5 | 6.2 | 12.3 | 10.3 | 0.0 | 50.8 | 0.013 | 0.212 | 27584 |  | 0.11 | 12 |
| `e1000` | bytecode_exp | bla | 0.037 | 18.9 | 2.7 | 16.2 | 0.0 | 0.0 | 62.3 | 0.022 | 0.352 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64 | harmonic_lla | 0.026 | 3.8 | 3.8 | 7.7 | 0.0 | 0.0 | 84.6 | 0.057 | 0.906 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 1.651 | 50.3 | 5.2 | 4.5 | 37.1 | 0.0 | 2.8 | 0.001 | 0.019 | 3921951 |  | 2.28 | 442 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-12-25 14:42 | `0ac072b` | micro | — | 0 | 2.296 | — | —/— | — | — | — | 20.5 | 7 |
| 2026-12-25 22:14 | `9ddefe5` | micro | — | — | — | — | —/— | — | — | — | — | 0 |
| 2026-12-26 04:31 | `62fc171` | micro | — | 0 | 2.402 | — | —/— | — | — | — | 18.4 | 0 |
| 2026-12-26 12:28 | `8a420c2` | micro | — | 0 | 2.967 | — | —/— | — | — | — | 18.0 | 2 |
| 2026-12-26 21:40 | `c3f88b6` | micro | — | 0 | 2.001 | — | —/— | — | — | — | 5.5 | 0 |
| 2026-12-27 15:21 | `8ecf5a0` | micro | — | 0 | 1.940 | — | —/— | — | — | — | 5.9 | 0 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 6.59 | types | `8:Buffalo:edge` | rendu `std_f64` — 3317.943 ns/pixel·itération·thread (3102.7 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 2 | 3.10 | types | `23:Multibrot:edge` | rendu `std_f64` — 1645.172 ns/pixel·itération·thread (2942.9 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 3 | 2.26 | wisdom | `iter:multibrot_zoom` | sonde d'itérations automatiques (37 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 4 | 1.70 | wisdom | `iter:barnsley_m_zoom` | sonde d'itérations automatiques (33 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 5 | 1.36 | types | `13:BurningShip:edge` | rendu `std_f64` — 617.902 ns/pixel·itération·thread (3433.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 6 | 0.83 | profile | `dragon` | orbite de référence GMP (50 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 7 | 0.82 | types | `19:Celtic:edge` | rendu `std_f64` — 352.418 ns/pixel·itération·thread (3632.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 8 | 0.72 | types | `18:PerpendicularBurningShip:edge` | rendu `std_f64` — 344.312 ns/pixel·itération·thread (3289.8 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 23 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

_aucun gap détecté 🎉_

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
