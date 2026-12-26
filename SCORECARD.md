<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-26T21:40:32+00:00
- **Commit** : `c3f88b6`  ⚠️ arbre modifié (dirty)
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
- temps cumulé : **2.001 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.009 | 0.009 | — | — | — |
| `flake` | 0.065 | 0.065 | — | — | — |
| `glitch_test_2` | 0.018 | 0.018 | — | — | — |
| `e50` | 0.117 | 0.117 | — | — | — |
| `e113` | 0.033 | 0.033 | — | — | — |
| `e401` | 0.036 | 0.036 | — | — | — |
| `e1000` | 0.034 | 0.034 | — | — | — |
| `floral_fantasy` | 0.010 | 0.010 | — | — | — |
| `dragon` | 1.671 | 1.671 | — | — | — |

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
| `harmonic:flake` | bytecode_f64 | 0.038 | `bla` 0.024 s | 1.566 | — | PASS |
| `harmonic:mitosis` | bytecode_f64 | 0.034 | `bla` 0.031 s | 1.097 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64 | 0.065 | `bla` 0.067 s | 0.967 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.094 | `bla` 0.084 s | 1.115 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.028 | `bla` 0.037 s | 0.763 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.010 | `f64` 0.010 s | 1.052 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.014 | `perturbation` 0.012 s | 1.173 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.017 | `perturbation` 0.018 s | 0.924 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.017 | `perturbation` 0.016 s | 1.099 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×0.952 | 0.03 | 0.03 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.09 | 0.14 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.12 | 0.27 | PASS |
| `barnsley_m_zoom` | 20000 | 0.215 | 20000 | — | 7.72 | 17.45 | PASS |
| `multibrot_zoom` | 10000 | 0.430 | 10000 | — | 2.12 | 5.8 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **64 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **24.026 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.007 | 19422.317 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 2126.395 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 17.446 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.017 | 9.255 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.007 | 1388.387 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.007 | 98.772 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.016 | 433.415 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.035 | 35.552 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.007 | 2.827 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.008 | 3.132 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.008 | 79.512 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.025 | 8.317 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.551 | 1147.224 | 751.1 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 8 Buffalo | edge | std_f64 | 6.085 | 3064.184 | 3102.7 | 0 px ≠ GMP 8192 b (0.00 %) — juge convergé | PASS |
| 9 BarnsleyJulia | home | std_f64 | 0.008 | 495.708 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.009 | 186.771 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.309 | 492.743 | 979.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 9.299 | 4519.41 | 3215.0 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 11 MagnetJulia | home | std_f64 | 0.040 | 20.958 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.008 | 5.919 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.012 | 5.083 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.123 | 53.052 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.178 | 524.056 | 532.3 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 13 BurningShip | edge | std_f64 | 1.354 | 616.434 | 3433.0 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 14 Tricorn | home | std_f64 | 0.009 | 44.064 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.047 | 22.744 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.009 | 10.159 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.027 | 16.172 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.045 | 0.001 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.019 | 0.001 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.008 | 17.91 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.008 | 12.451 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.039 | 121.555 | 495.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.736 | 349.526 | 3289.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | home | std_f64 | 0.153 | 293.232 | 815.2 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | edge | std_f64 | 0.622 | 267.748 | 3632.4 | 0 px ≠ GMP 1024 b (0.00 %) — juge convergé | PASS |
| 20 AlphaMandelbrot | home | std_f64 | 0.008 | 17.037 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.039 | 20.732 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.010 | 519.091 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.018 | 21.708 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 277.892 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.037 | 13.765 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.112 | 224.665 | 781.6 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 23 Multibrot | edge | std_f64 | 2.998 | 1591.516 | 2942.9 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 24 Nebulabrot | home | — | 0.112 | 0.001 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.046 | 0.002 | 43963698.9 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.007 | 2222.1 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.008 | 493.005 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.010 | 2657.915 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 359.788 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.008 | 240.148 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.244 | 145.818 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 2606.162 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.007 | 447.263 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.011 | 15.714 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.008 | 5.199 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.008 | 978.598 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.010 | 116.652 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.007 | 4942.095 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 671.058 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.039 | 50.284 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.178 | 93.4 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.023 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.196 | 0.015 | 20972051.3 | determinism | PASS |

_Le juge GMP double sa précision jusqu'à converger, et juge alors tous les pixels. « px décidés faux » : échelle arrêtée avant, jugement sur les seuls pixels de même compte fini à tous les barreaux. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 44.8 % · bla 4.7 % · pixels 5.5 % · post 32.5 % · save 0.0 % · other 12.6 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×8, orbit ×2
- paths : bytecode_exp, bytecode_f64, std_f64 · pic RSS max 441 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.025 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.000 | 0.000 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.026 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.500 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64 | harmonic_lla | 0.042 | 12.0 | 9.6 | 16.8 | 0.0 | 0.0 | 61.6 | 0.014 | 0.221 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64 | harmonic_lla | 0.039 | 2.6 | 2.6 | 10.4 | 2.6 | 0.0 | 81.9 | 0.031 | 0.501 | 7789 |  | 0.01 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.113 | 34.4 | 7.1 | 15.0 | 15.9 | 0.0 | 27.6 | 0.006 | 0.096 | 172456 |  | 2.08 | 31 |
| `e113` | bytecode_f64 | harmonic_lla | 0.035 | 14.2 | 5.7 | 11.4 | 5.7 | 0.0 | 63.1 | 0.011 | 0.172 | 22729 |  | 0.10 | 12 |
| `e401` | bytecode_exp | bla | 0.047 | 23.4 | 4.3 | 10.6 | 10.6 | 0.0 | 51.0 | 0.011 | 0.177 | 27584 |  | 0.11 | 12 |
| `e1000` | bytecode_exp | bla | 0.044 | 22.5 | 2.2 | 15.7 | 0.0 | 0.0 | 59.6 | 0.026 | 0.411 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64 | harmonic_lla | 0.030 | 3.3 | 3.3 | 10.0 | 0.0 | 0.0 | 83.3 | 0.085 | 1.359 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 1.869 | 50.6 | 4.7 | 4.1 | 38.1 | 0.0 | 2.6 | 0.001 | 0.019 | 3921951 |  | 2.28 | 441 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-12-25 11:00 | `d093809` | micro | — | 0 | 2.336 | — | —/— | — | — | — | 21.2 | 6 |
| 2026-12-25 14:42 | `0ac072b` | micro | — | 0 | 2.296 | — | —/— | — | — | — | 20.5 | 7 |
| 2026-12-25 22:14 | `9ddefe5` | micro | — | — | — | — | —/— | — | — | — | — | 0 |
| 2026-12-26 04:31 | `62fc171` | micro | — | 0 | 2.402 | — | —/— | — | — | — | 18.4 | 0 |
| 2026-12-26 12:28 | `8a420c2` | micro | — | 0 | 2.967 | — | —/— | — | — | — | 18.0 | 2 |
| 2026-12-26 21:40 | `c3f88b6` | micro | — | 0 | 2.001 | — | —/— | — | — | — | 5.5 | 0 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 9.30 | types | `10:BarnsleyMandelbrot:edge` | rendu `std_f64` — 4519.41 ns/pixel·itération·thread (3215.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 2 | 7.72 | wisdom | `iter:barnsley_m_zoom` | sonde d'itérations automatiques (44 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 3 | 6.08 | types | `8:Buffalo:edge` | rendu `std_f64` — 3064.184 ns/pixel·itération·thread (3102.7 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 4 | 3.00 | types | `23:Multibrot:edge` | rendu `std_f64` — 1591.516 ns/pixel·itération·thread (2942.9 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 2.12 | wisdom | `iter:multibrot_zoom` | sonde d'itérations automatiques (37 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 6 | 1.35 | types | `13:BurningShip:edge` | rendu `std_f64` — 616.434 ns/pixel·itération·thread (3433.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 7 | 0.94 | profile | `dragon` | orbite de référence GMP (51 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 8 | 0.74 | types | `18:PerpendicularBurningShip:edge` | rendu `std_f64` — 349.526 ns/pixel·itération·thread (3289.8 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 15 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

_aucun gap détecté 🎉_

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
