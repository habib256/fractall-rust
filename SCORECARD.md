<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-04T10:39:15+00:00
- **Commit** : `f2a495b`
- **Machine** : Intel(R) Xeon(R) Processor @ 2.10GHz · 4 threads · Linux 6.18.44-fc-v1252
- **Tier** : micro · 128×128 · quality 48×48 · runs=1 · axes=speed,truth,wisdom,types,profile
- **F3** : — (indisponible)
- **Baseline** : `harness/baseline.json` (cd05f6a · tier standard · 2026-07-12) · **autre machine**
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
- temps cumulé : **3.239 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.009 | 0.009 | — | — | — |
| `flake` | 0.066 | 0.066 | — | — | — |
| `glitch_test_2` | 0.033 | 0.033 | — | — | — |
| `e50` | 0.570 | 0.570 | — | — | — |
| `e113` | 0.071 | 0.071 | — | — | — |
| `e401` | 0.069 | 0.069 | — | — | — |
| `e1000` | 0.066 | 0.066 | — | — | — |
| `floral_fantasy` | 0.022 | 0.022 | — | — | — |
| `dragon` | 2.324 | 2.324 | — | — | — |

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
| `std:elephants_1e4_2500` | std_f64 | 2 | 0.019 | PASS |
| `std:elephants_1e7_2500` | std_f64 | 2 | 0.019 | PASS |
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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.031 | `lla` 0.034 s | 0.891 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.038 | `lla` 0.037 s | 1.023 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.075 | `bla` 0.066 s | 1.14 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.372 | `bla` 0.396 s | 0.939 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.045 | `bla` 0.044 s | 1.016 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.017 | `f64` 0.016 s | 1.038 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.020 | `f64` 0.021 s | 0.966 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.052 | `perturbation` 0.053 s | 0.969 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.022 | `f64` 0.021 s | 1.035 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×0.971 | 0.0 | 0.0 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.13 | 0.3 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.19 | 0.53 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.24 | 0.67 | PASS |
| `multibrot_zoom` | 7600 | 0.459 | 7600 | — | 0.22 | 0.5 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **8 FAIL** · **55 PASS** · **1 WARN** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **4.576 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.006 | 3963.837 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.010 | 513.572 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 4.534 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.040 | 5.568 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.009 | 418.583 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.009 | 30.003 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.013 | 86.148 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.152 | 38.949 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.009 | 0.815 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.009 | 0.913 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.013 | 31.621 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.085 | 7.13 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.009 | 4.714 | 747.9 | 28/2163 px décidés faux (1.3 %) · 26 indécis · 0/371 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 8 Buffalo | edge | std_f64 | 0.021 | 2.669 | 3091.4 | 135/157 px décidés faux (86.0 %) · 2283 indécis · 72/120 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 9 BarnsleyJulia | home | std_f64 | 0.010 | 155.682 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.013 | 69.276 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.018 | 7.197 | 977.7 | 0/2048 px décidés faux (0.0 %) · 10 indécis · 0/502 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.071 | 8.692 | 3201.6 | 179/259 px décidés faux (69.1 %) · 2098 indécis · 116/203 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 11 MagnetJulia | home | std_f64 | 0.009 | 1.2 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.011 | 2.101 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.018 | 1.991 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.359 | 38.796 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.015 | 10.906 | 531.3 | 29/2286 px décidés faux (1.3 %) · 6 indécis · 1/268 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 13 BurningShip | edge | std_f64 | 0.025 | 2.845 | 3438.2 | 214/257 px décidés faux (83.3 %) · 1982 indécis · 149/321 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 14 Tricorn | home | std_f64 | 0.010 | 12.42 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.031 | 3.772 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.009 | 2.723 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.114 | 17.033 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.031 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.143 | 0.003 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.012 | 6.439 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.009 | 3.549 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.014 | 10.76 | 496.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.021 | 2.503 | 3316.1 | 370/442 px décidés faux (83.7 %) · 1819 indécis · 178/299 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 19 Celtic | home | std_f64 | 0.009 | 4.064 | 818.4 | 10/2144 px décidés faux (0.5 %) · 18 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 19 Celtic | edge | std_f64 | 0.025 | 2.682 | 3646.4 | 350/424 px décidés faux (82.5 %) · 1492 indécis · 297/644 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 20 AlphaMandelbrot | home | std_f64 | 0.009 | 4.581 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.124 | 16.437 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.009 | 112.942 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.053 | 16.232 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.010 | 84.614 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.189 | 17.776 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.086 | 43.245 | 781.6 | 1 px ≠ GMP 256 b (0.04 %) | PASS |
| 23 Multibrot | edge | std_f64 | 0.505 | 69.54 | 2838.3 | 979/1548 px décidés faux (63.2 %) · 382 indécis · 381/630 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 24 Nebulabrot | home | — | 0.052 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.152 | 0.001 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.008 | 614.616 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.007 | 110.566 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.007 | 444.57 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 95.011 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.007 | 52.902 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.020 | 2.93 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 672.515 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.010 | 161.818 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.011 | 3.872 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.017 | 2.735 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.012 | 388.209 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.011 | 32.45 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.009 | 1630.914 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.010 | 218.962 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.085 | 27.381 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.687 | 90.055 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.115 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.987 | 0.018 | 20972051.3 | determinism | PASS |

_« px décidés faux » : quand le juge GMP ne converge pas sur la scène entière, la production est jugée sur les seuls pixels où 256, 512 et 1024 b rendent le même compte fini. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 34.3 % · bla 2.2 % · pixels 29.2 % · post 24.4 % · save 0.0 % · other 9.8 % (sur 10 cas, 4 threads)
- **phase dominante** : other ×6, pixels ×3, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 312 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.033 | 0.0 | 0.0 | 3.1 | 0.0 | 0.0 | 96.9 | 10.172 | 40.690 | 6 |  | 0.00 | 13 |
| `spiral` | std_f64 | — | 0.032 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.800 | — | 251 |  | — | 13 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.066 | 10.6 | 1.5 | 39.3 | 0.0 | 0.0 | 48.6 | 0.051 | 0.205 | 30921 |  | 0.00 | 13 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.056 | 1.8 | 0.0 | 35.5 | 0.0 | 0.0 | 62.7 | 0.157 | 0.627 | 7789 |  | 0.00 | 13 |
| `e50` | bytecode_f64 | harmonic_lla | 0.648 | 7.6 | 1.2 | 68.2 | 17.1 | 0.0 | 5.9 | 0.156 | 0.626 | 172456 |  | 0.62 | 20 |
| `e113` | bytecode_f64 | harmonic_lla | 0.095 | 5.2 | 1.0 | 53.5 | 0.0 | 0.0 | 40.2 | 0.137 | 0.548 | 22729 |  | 0.00 | 13 |
| `e401` | bytecode_exp | bla | 0.093 | 11.8 | 6.5 | 43.0 | 6.5 | 0.0 | 32.3 | 0.088 | 0.354 | 27584 |  | 0.07 | 13 |
| `e1000` | bytecode_exp | bla | 0.074 | 21.7 | 2.7 | 35.3 | 0.0 | 0.0 | 40.2 | 0.095 | 0.382 | 16634 |  | 0.00 | 13 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.044 | 2.3 | 0.0 | 25.0 | 0.0 | 0.0 | 72.7 | 0.311 | 1.246 | 2156 |  | 0.00 | 13 |
| `dragon` | bytecode_f64 | harmonic_lla | 2.398 | 46.9 | 2.5 | 17.4 | 31.2 | 0.0 | 1.9 | 0.006 | 0.026 | 3921951 |  | 0.70 | 312 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-11-20 05:53 | `c25f508` | micro | — | 0 | 2.761 | — | —/— | — | — | — | 26.8 | 0 |
| 2026-11-20 07:44 | `abf534e` | micro | — | 0 | 3.199 | — | —/— | — | — | — | 29.3 | 0 |
| 2026-11-20 08:33 | `7ecd1b7` | micro | — | 0 | 2.908 | — | —/— | — | — | — | 28.2 | 0 |
| 2026-12-04 07:41 | `d8f1c58` | micro | — | 0 | 2.891 | — | —/— | — | — | — | 29.4 | 0 |
| 2026-12-04 08:35 | `ea7bc41` | micro | — | 0 | 3.398 | — | —/— | — | — | — | 29.8 | 10 |
| 2026-12-04 10:39 | `f2a495b` | micro | — | 0 | 3.239 | — | —/— | — | — | — | 29.2 | 9 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 1.12 | profile | `dragon` | orbite de référence GMP (47 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.99 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 3 | 0.75 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 31 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 4 | 0.69 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 90.055 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 0.51 | types | `23:Multibrot:edge` | rendu `std_f64` — 69.54 ns/pixel·itération·thread (2838.3 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 6 | 0.44 | profile | `e50` | boucle pixel `bytecode_f64` (68 % du cas, 0.6257 ns/iter·thread) | `harness.py hotspots --case e50` |
| 7 | 0.42 | profile | `dragon` | boucle pixel `bytecode_f64` (17 % du cas, 0.026 ns/iter·thread) | `harness.py hotspots --case dragon` |
| 8 | 0.36 | types | `12:MagnetMandelbrot:edge` | rendu `std_f64` — 38.796 ns/pixel·itération·thread (3619.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 23 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

| # | Sévérité | Axe | Cas | Métrique | Valeur | Note |
|---:|---|---|---|---|---:|---|
| 1 | 4 qualité | types | `8:Buffalo:edge` | decided_frac | 0.859873 | 135 px faux sur 157 décidés (85.99 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2283 indécis — défaut CONNU (plafond 90.00 % : bord ×4096 d'une famille à pliage NON suivie par défaut (suivi en opt-in FRACTALL_RELIABILITY_STD=all) — aucun signalement, aucun avertissement) |
| 2 | 4 qualité | types | `18:PerpendicularBurningShip:edge` | decided_frac | 0.837104 | 370 px faux sur 442 décidés (83.71 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1819 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 : 98 % de pixels signalés, au-delà du budget de 2 % du mode Budgeted — f64 gardé, avertissement stderr depuis le 2026-12-04) |
| 3 | 4 qualité | types | `13:BurningShip:edge` | decided_frac | 0.832685 | 214 px faux sur 257 décidés (83.27 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1982 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 d'une famille à pliage NON suivie par défaut — aucun avertissement (opt-in all : 214 → 85 px faux, rendu ×5)) |
| 4 | 4 qualité | types | `19:Celtic:edge` | decided_frac | 0.825472 | 350 px faux sur 424 décidés (82.55 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1492 indécis — défaut CONNU (plafond 87.00 % : bord ×4096 d'une famille à pliage NON suivie par défaut — aucun avertissement (opt-in all : 350 → 116 px faux, rendu ×8)) |
| 5 | 4 qualité | types | `10:BarnsleyMandelbrot:edge` | decided_frac | 0.69112 | 179 px faux sur 259 décidés (69.11 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2098 indécis — défaut CONNU (plafond 74.00 % : type fuyant : 99 % de pixels signalés, 97 % au-delà du dd et du budget GMP — f64 gardé AVEC avertissement stderr) |
| 6 | 4 qualité | types | `23:Multibrot:edge` | decided_frac | 0.632429 | 979 px faux sur 1548 décidés (63.24 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 382 indécis — défaut CONNU (plafond 79.00 % : puissance non entière (hors bytecode) : AUCUN suivi de fiabilité — le juge converge dès 512 b sur 85 % de la scène) |
| 7 | 4 qualité | types | `8:Buffalo:home` | decided_frac | 0.012945 | 28 px faux sur 2163 décidés (1.29 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 26 indécis — défaut CONNU (plafond 1.50 % : famille à pliage Mandelbrot-like : NON suivie par défaut, suivi en opt-in (FRACTALL_RELIABILITY_STD=all : 28 → 2 px faux, rendu ×2)) |
| 8 | 4 qualité | types | `13:BurningShip:home` | decided_frac | 0.012686 | 29 px faux sur 2286 décidés (1.27 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 6 indécis — défaut CONNU (plafond 1.50 % : famille à pliage Mandelbrot-like : NON suivie par défaut, suivi en opt-in (FRACTALL_RELIABILITY_STD=all : 29 → 4 px faux, rendu ×3,5)) |
| 9 | 4 qualité | types | `19:Celtic:home` | decided_frac | 0.004664 | 10 px faux sur 2144 décidés (0.47 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 18 indécis |

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
