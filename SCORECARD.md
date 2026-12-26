<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-26T12:28:26+00:00
- **Commit** : `8a420c2`
- **Machine** : Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz · 16 threads · Linux 7.0.0-48-generic
- **Tier** : micro · 128×128 · quality 48×48 · runs=1 · axes=speed,truth,wisdom,types,profile
- **F3** : — (indisponible)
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
- temps cumulé : **2.967 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.009 | 0.009 | — | — | — |
| `flake` | 0.018 | 0.018 | — | — | — |
| `glitch_test_2` | 0.018 | 0.018 | — | — | — |
| `e50` | 0.366 | 0.366 | — | — | — |
| `e113` | 0.065 | 0.065 | — | — | — |
| `e401` | 0.118 | 0.118 | — | — | — |
| `e1000` | 0.168 | 0.168 | — | — | — |
| `floral_fantasy` | 0.070 | 0.070 | — | — | — |
| `dragon` | 2.127 | 2.127 | — | — | — |

## Vérité (rendu de production vs tier dd)

- 24 cas à 48² → **24 PASS · 0 WARN · 0 FAIL** (itérations brutes du rendu par défaut vs frame `--dd-tier`)

| Cas | path | pixels ≠ | % | verdict |
|---|---|---:|---:|---|
| `test5` | bytecode_f64 | 0 | 0.000 | PASS |
| `flake` | bytecode_f64_harmonic_lla | 0 | 0.000 | PASS |
| `glitch_test_2` | bytecode_f64_harmonic_lla | 0 | 0.000 | PASS |
| `e50` | bytecode_f64 | 0 | 0.000 | PASS |
| `e113` | bytecode_f64 | 0 | 0.000 | PASS |
| `e401` | bytecode_exp | 0 | 0.000 | PASS |
| `e1000` | bytecode_exp | 0 | 0.000 | PASS |
| `floral_fantasy` | bytecode_f64_harmonic_lla | 0 | 0.000 | PASS |
| `dragon` | bytecode_f64 | 0 | 0.000 | PASS |
| `e227` ⚑ | bytecode_f64 | 0 | 0.000 | PASS |
| `golden_spider` ⚑ | bytecode_f64 | 0 | 0.000 | PASS |
| `rug` ⚑ | bytecode_f64 | 0 | 0.000 | PASS |
| `olbaid2` ⚑ | bytecode_exp | 0 | 0.000 | PASS |
| `leaded_glass` ⚑ | bytecode_f64_harmonic_lla | 0 | 0.000 | PASS |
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

- **15 PASS** · **1 WARN** — 128×80, 2 passes entrelacées (médiane)

**Regret de routage** — `auto` contre chaque plan forcé ; le regret ne compte qu'à sortie équivalente.

| Décision | path auto | auto (s) | meilleure équivalente | regret | plus rapide à sortie ≠ | verdict |
|---|---|---:|---|---:|---|---|
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.049 | `lla` 0.029 s | 1.729 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.036 | `lla` 0.030 s | 1.172 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.066 | `lla` 0.067 s | 0.993 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.256 | `bla` 0.288 s | 0.889 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.038 | `bla` 0.037 s | 1.024 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.038 | `f64` 0.038 s | 0.989 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.082 | `f64` 0.063 s | 1.305 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.087 | `perturbation` 0.056 s | 1.548 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.028 | `f64` 0.028 s | 1.023 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×1.017 | 0.03 | 0.03 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.11 | 0.18 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.09 | 0.19 | PASS |
| `barnsley_m_zoom` | 9000 | 0.635 | 9000 | — | None | 19.57 | WARN |
| `multibrot_zoom` | 10000 | 0.430 | 10000 | — | 2.23 | 6.03 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **64 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **24.943 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.010 | 24763.856 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.010 | 1974.738 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 17.267 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.018 | 9.952 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.007 | 1371.393 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.008 | 101.474 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.071 | 1904.743 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.035 | 35.536 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.006 | 2.412 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.006 | 2.556 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.008 | 80.007 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.023 | 7.565 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.549 | 1142.568 | 751.1 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 8 Buffalo | edge | std_f64 | 6.350 | 3197.927 | 3102.7 | 0 px ≠ GMP 8192 b (0.00 %) — juge convergé | PASS |
| 9 BarnsleyJulia | home | std_f64 | 0.007 | 459.855 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.073 | 1533.068 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.752 | 1198.994 | 979.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 9.209 | 4475.698 | 3215.0 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 11 MagnetJulia | home | std_f64 | 0.007 | 3.515 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.008 | 5.634 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.011 | 4.779 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.124 | 53.525 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.161 | 472.735 | 532.3 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 13 BurningShip | edge | std_f64 | 1.368 | 622.698 | 3433.0 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 14 Tricorn | home | std_f64 | 0.009 | 42.45 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.018 | 8.414 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.075 | 88.5 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.021 | 12.758 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.012 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.040 | 0.003 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.007 | 15.807 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.007 | 11.425 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.032 | 99.711 | 495.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.727 | 345.336 | 3289.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | home | std_f64 | 0.153 | 293.788 | 815.2 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | edge | std_f64 | 0.630 | 271.022 | 3632.4 | 0 px ≠ GMP 1024 b (0.00 %) — juge convergé | PASS |
| 20 AlphaMandelbrot | home | std_f64 | 0.008 | 16.413 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.037 | 19.415 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.010 | 525.771 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.017 | 20.474 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.011 | 370.916 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.045 | 17.096 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.115 | 230.024 | 781.6 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 23 Multibrot | edge | std_f64 | 3.037 | 1612.229 | 2942.9 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 24 Nebulabrot | home | — | 0.079 | 0.001 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.034 | 0.001 | 43963698.9 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.006 | 2002.489 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.007 | 435.118 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.007 | 1872.128 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 371.89 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.008 | 244.811 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.258 | 154.004 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 2584.291 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.070 | 4709.488 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.011 | 15.429 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.008 | 5.156 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.129 | 16674.816 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.008 | 95.223 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.008 | 5699.417 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 675.613 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.035 | 45.405 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.154 | 80.703 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.084 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.177 | 0.013 | 20972051.3 | determinism | PASS |

_Le juge GMP double sa précision jusqu'à converger, et juge alors tous les pixels. « px décidés faux » : échelle arrêtée avant, jugement sur les seuls pixels de même compte fini à tous les barreaux. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 34.4 % · bla 1.9 % · pixels 18.0 % · post 32.4 % · save 2.0 % · other 11.4 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×5, pixels ×3, save ×1, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 375 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.031 | 0.0 | 0.0 | 3.3 | 0.0 | 0.0 | 96.7 | 10.172 | 162.760 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.030 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.600 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.037 | 10.9 | 2.7 | 27.3 | 0.0 | 0.0 | 59.1 | 0.020 | 0.316 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.032 | 3.1 | 0.0 | 21.9 | 3.1 | 0.0 | 71.9 | 0.055 | 0.878 | 7789 |  | 0.01 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.365 | 7.7 | 1.4 | 65.2 | 18.9 | 0.0 | 6.8 | 0.084 | 1.348 | 172456 |  | 2.12 | 23 |
| `e113` | bytecode_f64 | harmonic_lla | 0.060 | 8.3 | 1.7 | 41.6 | 8.3 | 0.0 | 40.0 | 0.067 | 1.074 | 22729 |  | 0.09 | 12 |
| `e401` | bytecode_exp | bla | 0.096 | 17.6 | 8.3 | 34.3 | 6.2 | 0.0 | 33.6 | 0.073 | 1.168 | 27584 |  | 0.10 | 13 |
| `e1000` | bytecode_exp | bla | 0.066 | 19.7 | 4.6 | 25.8 | 0.0 | 0.0 | 49.9 | 0.062 | 0.998 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.108 | 0.9 | 0.0 | 4.6 | 0.0 | 55.3 | 39.1 | 0.141 | 2.265 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 2.173 | 44.2 | 1.8 | 9.3 | 41.0 | 0.0 | 3.7 | 0.003 | 0.051 | 3921951 |  | 2.28 | 375 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-12-25 10:15 | `14d9e89` | micro | — | 0 | 2.588 | — | —/— | — | — | — | 20.7 | 6 |
| 2026-12-25 11:00 | `d093809` | micro | — | 0 | 2.336 | — | —/— | — | — | — | 21.2 | 6 |
| 2026-12-25 14:42 | `0ac072b` | micro | — | 0 | 2.296 | — | —/— | — | — | — | 20.5 | 7 |
| 2026-12-25 22:14 | `9ddefe5` | micro | — | — | — | — | —/— | — | — | — | — | 0 |
| 2026-12-26 04:31 | `62fc171` | micro | — | 0 | 2.402 | — | —/— | — | — | — | 18.4 | 0 |
| 2026-12-26 12:28 | `8a420c2` | micro | — | 0 | 2.967 | — | —/— | — | — | — | 18.0 | 2 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 9.21 | types | `10:BarnsleyMandelbrot:edge` | rendu `std_f64` — 4475.698 ns/pixel·itération·thread (3215.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 2 | 6.35 | types | `8:Buffalo:edge` | rendu `std_f64` — 3197.927 ns/pixel·itération·thread (3102.7 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 3 | 3.04 | types | `23:Multibrot:edge` | rendu `std_f64` — 1612.229 ns/pixel·itération·thread (2942.9 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 4 | 2.23 | wisdom | `iter:multibrot_zoom` | sonde d'itérations automatiques (37 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 5 | 1.37 | types | `13:BurningShip:edge` | rendu `std_f64` — 622.698 ns/pixel·itération·thread (3433.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 6 | 0.96 | profile | `dragon` | orbite de référence GMP (44 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 7 | 0.89 | profile | `dragon` | correction de fiabilité (2.2766 % de pixels signalés, 41 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 8 | 0.75 | types | `10:BarnsleyMandelbrot:home` | rendu `std_f64` — 1198.994 ns/pixel·itération·thread (979.8 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 23 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

| # | Sévérité | Axe | Cas | Métrique | Valeur | Note |
|---:|---|---|---|---|---:|---|
| 1 | 3 vitesse | profile | `floral_fantasy` | save_s | 0.06 | la SAUVEGARDE (0.06s) domine le rendu (0.01s) — encodeur/colorisation à profiler |
| 2 | 4 qualité | wisdom | `iter:barnsley_m_zoom` | under_frac | 0.006348 | itérations auto N=9000 : 0.63 % de pixels plafonnés s'évadent avant 4N |

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
