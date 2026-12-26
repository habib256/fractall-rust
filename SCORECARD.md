<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-26T04:31:38+00:00
- **Commit** : `62fc171`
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
- temps cumulé : **2.402 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.008 | 0.008 | — | — | — |
| `flake` | 0.034 | 0.034 | — | — | — |
| `glitch_test_2` | 0.019 | 0.019 | — | — | — |
| `e50` | 0.266 | 0.266 | — | — | — |
| `e113` | 0.034 | 0.034 | — | — | — |
| `e401` | 0.066 | 0.066 | — | — | — |
| `e1000` | 0.034 | 0.034 | — | — | — |
| `floral_fantasy` | 0.011 | 0.011 | — | — | — |
| `dragon` | 1.922 | 1.922 | — | — | — |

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

- **16 PASS** — 128×80, 2 passes entrelacées (médiane)

**Regret de routage** — `auto` contre chaque plan forcé ; le regret ne compte qu'à sortie équivalente.

| Décision | path auto | auto (s) | meilleure équivalente | regret | plus rapide à sortie ≠ | verdict |
|---|---|---:|---|---:|---|---|
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.027 | `lla` 0.018 s | 1.492 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.030 | `lla` 0.030 s | 1.001 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.065 | `bla` 0.064 s | 1.014 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.259 | `bla` 0.287 s | 0.902 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.087 | `bla` 0.132 s | 0.664 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.051 | `f64` 0.035 s | 1.429 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.018 | `f64` 0.018 s | 0.995 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.036 | `f64` 0.035 s | 1.03 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.051 | `f64` 0.074 s | 0.696 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×0.076 | 0.15 | 0.15 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.01 | 0.02 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.13 | 0.21 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.1 | 0.21 | PASS |
| `barnsley_m_zoom` | 9000 | 0.312 | 9000 | — | None | 14.98 | PASS |
| `multibrot_zoom` | 10000 | 0.312 | 10000 | — | 1.86 | 4.61 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **64 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **26.133 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.006 | 16649.07 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 2061.888 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 17.115 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.018 | 9.947 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.023 | 4311.529 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.007 | 97.745 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.008 | 203.918 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.033 | 33.638 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.007 | 2.7 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.007 | 2.835 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.008 | 82.111 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.053 | 17.894 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.869 | 1807.187 | 751.1 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 8 Buffalo | edge | std_f64 | 6.078 | 3060.752 | 3102.7 | 0 px ≠ GMP 8192 b (0.00 %) — juge convergé | PASS |
| 9 BarnsleyJulia | home | std_f64 | 0.069 | 4259.528 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.008 | 164.026 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.611 | 974.525 | 979.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 9.334 | 4536.529 | 3215.0 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 11 MagnetJulia | home | std_f64 | 0.006 | 3.447 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.008 | 5.852 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.011 | 4.873 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.119 | 51.292 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.202 | 592.053 | 532.3 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 13 BurningShip | edge | std_f64 | 2.109 | 959.94 | 3433.0 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 14 Tricorn | home | std_f64 | 0.009 | 46.527 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.016 | 7.82 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.008 | 9.287 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.024 | 14.205 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.012 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.020 | 0.002 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.007 | 16.004 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.007 | 12.093 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.047 | 147.925 | 495.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 1.197 | 568.477 | 3289.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | home | std_f64 | 0.253 | 485.115 | 815.2 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | edge | std_f64 | 0.693 | 298.052 | 3632.4 | 0 px ≠ GMP 1024 b (0.00 %) — juge convergé | PASS |
| 20 AlphaMandelbrot | home | std_f64 | 0.007 | 15.255 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.033 | 17.641 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.075 | 3961.038 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.017 | 20.227 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.007 | 243.838 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.045 | 17.113 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.176 | 352.621 | 781.6 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 23 Multibrot | edge | std_f64 | 2.799 | 1485.872 | 2942.9 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 24 Nebulabrot | home | — | 0.147 | 0.002 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.036 | 0.001 | 43963698.9 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.006 | 1915.561 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.006 | 411.55 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.006 | 1765.551 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 350.122 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.011 | 331.625 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.248 | 147.972 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 2508.627 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.008 | 543.42 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.012 | 17.112 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.071 | 46.138 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.007 | 930.076 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.035 | 407.639 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.007 | 5115.439 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.013 | 1190.854 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.074 | 95.978 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.180 | 94.306 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.021 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.163 | 0.012 | 20972051.3 | determinism | PASS |

_Le juge GMP double sa précision jusqu'à converger, et juge alors tous les pixels. « px décidés faux » : échelle arrêtée avant, jugement sur les seuls pixels de même compte fini à tous les barreaux. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 36.2 % · bla 1.9 % · pixels 18.4 % · post 33.8 % · save 0.0 % · other 9.7 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×8, pixels ×1, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 375 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.024 | 0.0 | 0.0 | 4.2 | 0.0 | 0.0 | 95.8 | 10.172 | 162.760 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.023 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.400 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.037 | 10.7 | 2.7 | 26.8 | 0.0 | 0.0 | 59.9 | 0.020 | 0.316 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.039 | 2.6 | 0.0 | 25.8 | 5.2 | 0.0 | 66.5 | 0.078 | 1.254 | 7789 |  | 0.01 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.357 | 8.1 | 1.4 | 64.9 | 18.2 | 0.0 | 7.3 | 0.082 | 1.314 | 172456 |  | 2.12 | 23 |
| `e113` | bytecode_f64 | harmonic_lla | 0.059 | 10.2 | 1.7 | 37.4 | 6.8 | 0.0 | 44.0 | 0.059 | 0.945 | 22729 |  | 0.09 | 12 |
| `e401` | bytecode_exp | bla | 0.082 | 17.2 | 8.6 | 30.7 | 6.1 | 0.0 | 37.5 | 0.055 | 0.885 | 27584 |  | 0.10 | 12 |
| `e1000` | bytecode_exp | bla | 0.050 | 20.1 | 4.0 | 22.1 | 0.0 | 0.0 | 53.9 | 0.040 | 0.646 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.030 | 3.4 | 0.0 | 13.4 | 0.0 | 0.0 | 83.2 | 0.113 | 1.812 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 2.059 | 45.4 | 1.8 | 9.3 | 41.7 | 0.0 | 1.9 | 0.003 | 0.048 | 3921951 |  | 2.28 | 375 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-12-25 04:02 | `163c892` | micro | — | 0 | 2.463 | — | —/— | — | — | — | 11.7 | 14 |
| 2026-12-25 10:15 | `14d9e89` | micro | — | 0 | 2.588 | — | —/— | — | — | — | 20.7 | 6 |
| 2026-12-25 11:00 | `d093809` | micro | — | 0 | 2.336 | — | —/— | — | — | — | 21.2 | 6 |
| 2026-12-25 14:42 | `0ac072b` | micro | — | 0 | 2.296 | — | —/— | — | — | — | 20.5 | 7 |
| 2026-12-25 22:14 | `9ddefe5` | micro | — | — | — | — | —/— | — | — | — | — | 0 |
| 2026-12-26 04:31 | `62fc171` | micro | — | 0 | 2.402 | — | —/— | — | — | — | 18.4 | 0 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 9.33 | types | `10:BarnsleyMandelbrot:edge` | rendu `std_f64` — 4536.529 ns/pixel·itération·thread (3215.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 2 | 6.08 | types | `8:Buffalo:edge` | rendu `std_f64` — 3060.752 ns/pixel·itération·thread (3102.7 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 3 | 2.80 | types | `23:Multibrot:edge` | rendu `std_f64` — 1485.872 ns/pixel·itération·thread (2942.9 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 4 | 2.11 | types | `13:BurningShip:edge` | rendu `std_f64` — 959.94 ns/pixel·itération·thread (3433.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 1.86 | wisdom | `iter:multibrot_zoom` | sonde d'itérations automatiques (40 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 6 | 1.20 | types | `18:PerpendicularBurningShip:edge` | rendu `std_f64` — 568.477 ns/pixel·itération·thread (3289.8 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 7 | 0.93 | profile | `dragon` | orbite de référence GMP (45 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 8 | 0.87 | types | `8:Buffalo:home` | rendu `std_f64` — 1807.187 ns/pixel·itération·thread (751.1 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 23 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

_aucun gap détecté 🎉_

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
