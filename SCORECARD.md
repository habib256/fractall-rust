<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-04T08:35:27+00:00
- **Commit** : `ea7bc41`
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
- temps cumulé : **3.398 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.010 | 0.010 | — | — | — |
| `flake` | 0.070 | 0.070 | — | — | — |
| `glitch_test_2` | 0.038 | 0.038 | — | — | — |
| `e50` | 0.570 | 0.570 | — | — | — |
| `e113` | 0.069 | 0.069 | — | — | — |
| `e401` | 0.119 | 0.119 | — | — | — |
| `e1000` | 0.066 | 0.066 | — | — | — |
| `floral_fantasy` | 0.018 | 0.018 | — | — | — |
| `dragon` | 2.429 | 2.429 | — | — | — |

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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.029 | `lla` 0.029 s | 0.998 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.040 | `lla` 0.038 s | 1.061 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.069 | `bla` 0.068 s | 1.025 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.384 | `bla` 0.381 s | 1.009 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.051 | `bla` 0.047 s | 1.097 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.025 | `f64` 0.024 s | 1.019 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.029 | `f64` 0.027 s | 1.079 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.063 | `perturbation` 0.067 s | 0.938 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.043 | `f64` 0.038 s | 1.135 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×1.141 | 0.0 | 0.0 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.23 | 0.52 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.25 | 0.76 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.25 | 0.68 | PASS |
| `multibrot_zoom` | 25000 | 0.185 | 25000 | — | 0.09 | 0.19 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **8 FAIL** · **54 PASS** · **2 WARN** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **4.108 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.006 | 4059.081 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 554.265 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.008 | 5.095 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.046 | 6.427 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.010 | 457.471 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.011 | 37.44 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.016 | 108.283 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.163 | 41.585 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.013 | 1.219 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.010 | 1.036 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.015 | 37.249 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.096 | 8.034 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.010 | 5.183 | 747.9 | 28/2163 px décidés faux (1.3 %) · 26 indécis · 0/371 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 8 Buffalo | edge | std_f64 | 0.029 | 3.612 | 3091.4 | 135/157 px décidés faux (86.0 %) · 2283 indécis · 72/120 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 9 BarnsleyJulia | home | std_f64 | 0.009 | 137.024 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.012 | 61.673 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.017 | 6.584 | 977.7 | 0/2048 px décidés faux (0.0 %) · 10 indécis · 0/502 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.072 | 8.827 | 3201.6 | 179/259 px décidés faux (69.1 %) · 2098 indécis · 116/203 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 11 MagnetJulia | home | std_f64 | 0.008 | 1.04 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.010 | 1.92 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.020 | 2.154 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.361 | 38.941 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.014 | 10.196 | 531.3 | 29/2286 px décidés faux (1.3 %) · 6 indécis · 1/268 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 13 BurningShip | edge | std_f64 | 0.024 | 2.735 | 3438.2 | 214/257 px décidés faux (83.3 %) · 1982 indécis · 149/321 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 14 Tricorn | home | std_f64 | 0.014 | 17.012 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.041 | 4.969 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.009 | 2.748 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.103 | 15.464 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.028 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.158 | 0.003 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.013 | 7.434 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.010 | 4.157 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.013 | 10.07 | 496.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.043 | 5.121 | 3316.1 | 370/442 px décidés faux (83.7 %) · 1819 indécis · 178/299 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 19 Celtic | home | std_f64 | 0.011 | 5.169 | 818.4 | 10/2144 px décidés faux (0.5 %) · 18 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 19 Celtic | edge | std_f64 | 0.022 | 2.333 | 3646.4 | 350/424 px décidés faux (82.5 %) · 1492 indécis · 297/644 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 20 AlphaMandelbrot | home | std_f64 | 0.009 | 4.477 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.116 | 15.315 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.009 | 117.095 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.055 | 16.837 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.010 | 83.853 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.197 | 18.536 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.014 | 7.006 | 781.6 | 4/2160 px décidés faux (0.2 %) · 2 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 23 Multibrot | edge | std_f64 | 0.208 | 27.868 | 2921.9 | 1153/1548 px décidés faux (74.5 %) · 382 indécis · 381/630 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 24 Nebulabrot | home | — | 0.053 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.168 | 0.001 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.007 | 553.978 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.008 | 120.413 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.008 | 526.759 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.008 | 106.352 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.009 | 67.323 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.020 | 2.99 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 634.03 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.007 | 119.956 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.015 | 5.37 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.019 | 3.042 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.008 | 244.494 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.009 | 25.163 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.007 | 1323.987 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.008 | 177.71 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.062 | 20.019 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.659 | 86.334 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.121 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.832 | 0.015 | 20972051.3 | determinism | PASS |

_« px décidés faux » : quand le juge GMP ne converge pas sur la scène entière, la production est jugée sur les seuls pixels où 256, 512 et 1024 b rendent le même compte fini. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 33.7 % · bla 2.8 % · pixels 29.8 % · post 23.7 % · save 0.0 % · other 10.1 % (sur 10 cas, 4 threads)
- **phase dominante** : other ×6, pixels ×3, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 312 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.034 | 0.0 | 0.0 | 3.0 | 0.0 | 0.0 | 97.0 | 10.172 | 40.690 | 6 |  | 0.00 | 13 |
| `spiral` | std_f64 | — | 0.035 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.900 | — | 251 |  | — | 13 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.057 | 5.3 | 1.8 | 40.4 | 0.0 | 0.0 | 52.6 | 0.045 | 0.182 | 30921 |  | 0.00 | 13 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.051 | 1.9 | 0.0 | 34.9 | 0.0 | 0.0 | 63.1 | 0.141 | 0.564 | 7789 |  | 0.00 | 13 |
| `e50` | bytecode_f64 | harmonic_lla | 0.563 | 5.2 | 1.1 | 71.0 | 16.7 | 0.0 | 6.0 | 0.142 | 0.566 | 172456 |  | 0.62 | 20 |
| `e113` | bytecode_f64 | harmonic_lla | 0.100 | 8.0 | 1.0 | 51.9 | 0.0 | 0.0 | 39.1 | 0.140 | 0.559 | 22729 |  | 0.00 | 13 |
| `e401` | bytecode_exp | bla | 0.107 | 10.2 | 5.6 | 46.6 | 6.5 | 0.0 | 31.1 | 0.111 | 0.443 | 27584 |  | 0.07 | 13 |
| `e1000` | bytecode_exp | bla | 0.068 | 20.7 | 3.0 | 31.1 | 0.0 | 0.0 | 45.3 | 0.077 | 0.308 | 16634 |  | 0.00 | 13 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.038 | 2.6 | 0.0 | 21.1 | 0.0 | 0.0 | 76.2 | 0.227 | 0.906 | 2156 |  | 0.00 | 13 |
| `dragon` | bytecode_f64 | harmonic_lla | 2.278 | 46.3 | 3.3 | 18.4 | 30.3 | 0.0 | 1.7 | 0.006 | 0.026 | 3921951 |  | 0.70 | 312 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-11-20 00:19 | `d2f0f54` | micro | — | 0 | 4.929 | — | —/— | — | — | — | 37.8 | 1 |
| 2026-11-20 05:53 | `c25f508` | micro | — | 0 | 2.761 | — | —/— | — | — | — | 26.8 | 0 |
| 2026-11-20 07:44 | `abf534e` | micro | — | 0 | 3.199 | — | —/— | — | — | — | 29.3 | 0 |
| 2026-11-20 08:33 | `7ecd1b7` | micro | — | 0 | 2.908 | — | —/— | — | — | — | 28.2 | 0 |
| 2026-12-04 07:41 | `d8f1c58` | micro | — | 0 | 2.891 | — | —/— | — | — | — | 29.4 | 0 |
| 2026-12-04 08:35 | `ea7bc41` | micro | — | 0 | 3.398 | — | —/— | — | — | — | 29.8 | 10 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 1.05 | profile | `dragon` | orbite de référence GMP (46 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.83 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 3 | 0.69 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 30 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 4 | 0.66 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 86.334 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 0.46 | wisdom | `iter:elephants_1e7` | correction de fiabilité du path `std_f64` à N auto = 60000 (43.535 % de pixels signalés, 61 % du rendu) | prix de la correction par pixel — TODO G14.1 |
| 6 | 0.42 | profile | `dragon` | boucle pixel `bytecode_f64` (18 % du cas, 0.026 ns/iter·thread) | `harness.py hotspots --case dragon` |
| 7 | 0.41 | truth | `std:elephants_1e7_60000` | rendu de production `std_f64` (256×160) | `FRACTALL_PERTURB_STATS=1` : part du traqueur et de la correction |
| 8 | 0.40 | profile | `e50` | boucle pixel `bytecode_f64` (71 % du cas, 0.5663 ns/iter·thread) | `harness.py hotspots --case e50` |

_… 22 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

| # | Sévérité | Axe | Cas | Métrique | Valeur | Note |
|---:|---|---|---|---|---:|---|
| 1 | 4 qualité | types | `8:Buffalo:edge` | decided_frac | 0.859873 | 135 px faux sur 157 décidés (85.99 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2283 indécis — défaut CONNU (plafond 90.00 % : bord ×4096 d'une famille à pliage : 98 % de pixels signalés, au-delà du budget de 2 % — f64 gardé sans avertissement) |
| 2 | 4 qualité | types | `18:PerpendicularBurningShip:edge` | decided_frac | 0.837104 | 370 px faux sur 442 décidés (83.71 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1819 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 d'une famille à pliage : 98 % de pixels signalés, au-delà du budget de 2 % — f64 gardé sans avertissement) |
| 3 | 4 qualité | types | `13:BurningShip:edge` | decided_frac | 0.832685 | 214 px faux sur 257 décidés (83.27 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1982 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 d'une famille à pliage : au-delà du budget de 2 % — f64 gardé sans avertissement (opt-in all : 214 → 85 px faux, rendu ×5)) |
| 4 | 4 qualité | types | `19:Celtic:edge` | decided_frac | 0.825472 | 350 px faux sur 424 décidés (82.55 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1492 indécis — défaut CONNU (plafond 87.00 % : bord ×4096 d'une famille à pliage : au-delà du budget de 2 % — f64 gardé sans avertissement (opt-in all : 350 → 116 px faux, rendu ×8)) |
| 5 | 4 qualité | types | `23:Multibrot:edge` | decided_frac | 0.744832 | 1153 px faux sur 1548 décidés (74.48 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 382 indécis — défaut CONNU (plafond 79.00 % : puissance non entière (hors bytecode) : AUCUN suivi de fiabilité — le juge converge dès 512 b sur 85 % de la scène) |
| 6 | 4 qualité | types | `10:BarnsleyMandelbrot:edge` | decided_frac | 0.69112 | 179 px faux sur 259 décidés (69.11 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2098 indécis — défaut CONNU (plafond 74.00 % : type fuyant : 99 % de pixels signalés, 97 % au-delà du dd et du budget GMP — f64 gardé AVEC avertissement stderr) |
| 7 | 4 qualité | types | `8:Buffalo:home` | decided_frac | 0.012945 | 28 px faux sur 2163 décidés (1.29 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 26 indécis — défaut CONNU (plafond 1.50 % : famille à pliage Mandelbrot-like : suivi de fiabilité en opt-in (FRACTALL_RELIABILITY_STD=all : 28 → 2 px faux, rendu ×2)) |
| 8 | 4 qualité | types | `13:BurningShip:home` | decided_frac | 0.012686 | 29 px faux sur 2286 décidés (1.27 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 6 indécis — défaut CONNU (plafond 1.50 % : famille à pliage Mandelbrot-like : suivi de fiabilité en opt-in (FRACTALL_RELIABILITY_STD=all : 29 → 4 px faux, rendu ×3,5)) |
| 9 | 4 qualité | types | `19:Celtic:home` | decided_frac | 0.004664 | 10 px faux sur 2144 décidés (0.47 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 18 indécis |
| 10 | 4 qualité | types | `23:Multibrot:home` | decided_frac | 0.001852 | 4 px faux sur 2160 décidés (0.19 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2 indécis |

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
