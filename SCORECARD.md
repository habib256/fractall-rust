<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-04T08:31:52+00:00
- **Commit** : `e996bcc`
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
- temps cumulé : **3.298 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.010 | 0.010 | — | — | — |
| `spiral` | 0.010 | 0.010 | — | — | — |
| `flake` | 0.067 | 0.067 | — | — | — |
| `glitch_test_2` | 0.037 | 0.037 | — | — | — |
| `e50` | 0.571 | 0.571 | — | — | — |
| `e113` | 0.069 | 0.069 | — | — | — |
| `e401` | 0.119 | 0.119 | — | — | — |
| `e1000` | 0.067 | 0.067 | — | — | — |
| `floral_fantasy` | 0.021 | 0.021 | — | — | — |
| `dragon` | 2.326 | 2.326 | — | — | — |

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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.036 | `lla` 0.037 s | 0.969 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.034 | `lla` 0.035 s | 0.96 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.100 | `lla` 0.071 s | 1.404 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.384 | `bla` 0.381 s | 1.008 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.043 | `bla` 0.046 s | 0.945 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.024 | `f64` 0.026 s | 0.929 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.030 | `f64` 0.026 s | 1.15 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.058 | `perturbation` 0.056 s | 1.035 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.033 | `f64` 0.036 s | 0.913 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×0.992 | 0.0 | 0.0 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.2 | 0.46 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.24 | 0.63 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.26 | 0.71 | PASS |
| `multibrot_zoom` | 25000 | 0.185 | 25000 | — | 0.1 | 0.2 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **8 FAIL** · **54 PASS** · **2 WARN** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **4.011 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.007 | 4284.16 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 556.373 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.009 | 5.25 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.050 | 7.003 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.009 | 408.338 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.009 | 28.336 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.015 | 96.953 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.186 | 47.54 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.009 | 0.859 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.008 | 0.773 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.011 | 27.292 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.087 | 7.327 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.009 | 4.835 | 747.9 | 28/2163 px décidés faux (1.3 %) · 26 indécis · 0/371 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 8 Buffalo | edge | std_f64 | 0.025 | 3.221 | 3091.4 | 135/157 px décidés faux (86.0 %) · 2283 indécis · 72/120 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 9 BarnsleyJulia | home | std_f64 | 0.009 | 137.739 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.012 | 63.914 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.017 | 6.589 | 977.7 | 0/2048 px décidés faux (0.0 %) · 10 indécis · 0/502 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.069 | 8.355 | 3201.6 | 179/259 px décidés faux (69.1 %) · 2098 indécis · 116/203 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 11 MagnetJulia | home | std_f64 | 0.009 | 1.12 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.010 | 1.899 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.018 | 1.95 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.354 | 38.175 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.010 | 7.083 | 531.3 | 29/2286 px décidés faux (1.3 %) · 6 indécis · 1/268 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 13 BurningShip | edge | std_f64 | 0.028 | 3.18 | 3438.2 | 214/257 px décidés faux (83.3 %) · 1982 indécis · 149/321 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 14 Tricorn | home | std_f64 | 0.011 | 13.854 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.039 | 4.648 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.013 | 3.892 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.118 | 17.738 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.030 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.141 | 0.003 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.012 | 6.362 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.011 | 4.286 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.015 | 12.23 | 496.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.041 | 4.788 | 3316.1 | 370/442 px décidés faux (83.7 %) · 1819 indécis · 178/299 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 19 Celtic | home | std_f64 | 0.011 | 5.263 | 818.4 | 10/2144 px décidés faux (0.5 %) · 18 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 19 Celtic | edge | std_f64 | 0.025 | 2.62 | 3646.4 | 350/424 px décidés faux (82.5 %) · 1492 indécis · 297/644 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 20 AlphaMandelbrot | home | std_f64 | 0.011 | 5.986 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.123 | 16.302 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.009 | 121.485 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.054 | 16.31 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.010 | 89.481 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.200 | 18.761 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.016 | 8.211 | 781.6 | 4/2160 px décidés faux (0.2 %) · 2 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 23 Multibrot | edge | std_f64 | 0.212 | 28.414 | 2921.9 | 1153/1548 px décidés faux (74.5 %) · 382 indécis · 381/630 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 24 Nebulabrot | home | — | 0.051 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.152 | 0.001 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.007 | 547.944 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.007 | 105.93 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.006 | 440.327 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 90.023 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.007 | 51.341 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.018 | 2.685 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 628.284 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.008 | 128.0 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.010 | 3.645 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.018 | 2.924 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.007 | 236.209 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.009 | 26.365 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.009 | 1617.522 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 157.228 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.061 | 19.807 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.637 | 83.481 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.105 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.796 | 0.015 | 20972051.3 | determinism | PASS |

_« px décidés faux » : quand le juge GMP ne converge pas sur la scène entière, la production est jugée sur les seuls pixels où 256, 512 et 1024 b rendent le même compte fini. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 33.4 % · bla 2.6 % · pixels 28.4 % · post 23.8 % · save 2.1 % · other 9.6 % (sur 10 cas, 4 threads)
- **phase dominante** : other ×4, pixels ×4, save ×1, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 312 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.032 | 0.0 | 0.0 | 3.2 | 0.0 | 0.0 | 96.8 | 10.172 | 40.690 | 6 |  | 0.00 | 13 |
| `spiral` | std_f64 | — | 0.032 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.900 | — | 251 |  | — | 13 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.061 | 6.6 | 1.6 | 47.8 | 0.0 | 0.0 | 44.0 | 0.057 | 0.229 | 30921 |  | 0.00 | 13 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.051 | 2.0 | 0.0 | 39.3 | 0.0 | 0.0 | 58.8 | 0.157 | 0.627 | 7789 |  | 0.00 | 13 |
| `e50` | bytecode_f64 | harmonic_lla | 0.586 | 6.0 | 1.0 | 69.2 | 18.3 | 0.0 | 5.6 | 0.143 | 0.573 | 172456 |  | 0.62 | 20 |
| `e113` | bytecode_f64 | harmonic_lla | 0.098 | 8.2 | 1.0 | 52.3 | 0.0 | 0.0 | 38.4 | 0.137 | 0.548 | 22729 |  | 0.00 | 13 |
| `e401` | bytecode_exp | bla | 0.137 | 8.1 | 4.4 | 32.9 | 5.1 | 29.3 | 20.2 | 0.100 | 0.398 | 27584 |  | 0.07 | 13 |
| `e1000` | bytecode_exp | bla | 0.095 | 12.7 | 2.1 | 25.3 | 0.0 | 31.7 | 28.3 | 0.088 | 0.352 | 16634 |  | 0.00 | 13 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.040 | 2.5 | 0.0 | 20.0 | 0.0 | 0.0 | 77.5 | 0.227 | 0.906 | 2156 |  | 0.00 | 13 |
| `dragon` | bytecode_f64 | harmonic_lla | 2.132 | 47.7 | 3.3 | 16.0 | 31.1 | 0.0 | 1.9 | 0.005 | 0.021 | 3921951 |  | 0.70 | 312 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-11-20 00:19 | `d2f0f54` | micro | — | 0 | 4.929 | — | —/— | — | — | — | 37.8 | 1 |
| 2026-11-20 05:53 | `c25f508` | micro | — | 0 | 2.761 | — | —/— | — | — | — | 26.8 | 0 |
| 2026-11-20 07:44 | `abf534e` | micro | — | 0 | 3.199 | — | —/— | — | — | — | 29.3 | 0 |
| 2026-11-20 08:33 | `7ecd1b7` | micro | — | 0 | 2.908 | — | —/— | — | — | — | 28.2 | 0 |
| 2026-12-04 07:41 | `d8f1c58` | micro | — | 0 | 2.891 | — | —/— | — | — | — | 29.4 | 0 |
| 2026-12-04 08:31 | `e996bcc` | micro | — | 0 | 3.298 | — | —/— | — | — | — | 28.4 | 10 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 1.02 | profile | `dragon` | orbite de référence GMP (48 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.80 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 3 | 0.66 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 31 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 4 | 0.64 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 83.481 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 0.41 | truth | `std:elephants_1e7_60000` | rendu de production `std_f64` (256×160) | `FRACTALL_PERTURB_STATS=1` : part du traqueur et de la correction |
| 6 | 0.41 | profile | `e50` | boucle pixel `bytecode_f64` (69 % du cas, 0.5733 ns/iter·thread) | `harness.py hotspots --case e50` |
| 7 | 0.35 | types | `12:MagnetMandelbrot:edge` | rendu `std_f64` — 38.175 ns/pixel·itération·thread (3619.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 8 | 0.35 | wisdom | `iter:elephants_1e7` | correction de fiabilité du path `std_f64` à N auto = 60000 (43.535 % de pixels signalés, 56 % du rendu) | prix de la correction par pixel — TODO G14.1 |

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
