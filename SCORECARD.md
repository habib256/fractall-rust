<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-25T10:15:39+00:00
- **Commit** : `14d9e89`  ⚠️ arbre modifié (dirty)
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
- temps cumulé : **2.588 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.010 | 0.010 | — | — | — |
| `spiral` | 0.009 | 0.009 | — | — | — |
| `flake` | 0.034 | 0.034 | — | — | — |
| `glitch_test_2` | 0.067 | 0.067 | — | — | — |
| `e50` | 0.368 | 0.368 | — | — | — |
| `e113` | 0.069 | 0.069 | — | — | — |
| `e401` | 0.118 | 0.118 | — | — | — |
| `e1000` | 0.034 | 0.034 | — | — | — |
| `floral_fantasy` | 0.011 | 0.011 | — | — | — |
| `dragon` | 1.870 | 1.870 | — | — | — |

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
| `std:elephants_1e4_2500` | std_f64 | 1 | 0.010 | PASS |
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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.019 | `lla` 0.019 s | 1.008 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.025 | `lla` 0.026 s | 0.962 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.059 | `bla` 0.059 s | 1.001 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.277 | `bla` 0.249 s | 1.112 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.070 | `bla` 0.072 s | 0.971 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.018 | `f64` 0.018 s | 1.0 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.018 | `f64` 0.018 s | 0.985 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.033 | `f64` 0.033 s | 0.988 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.015 | `f64` 0.017 s | 0.941 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×3.842 | 0.01 | 0.01 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.07 | 0.16 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.16 | 0.31 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.07 | 0.14 | PASS |
| `multibrot_zoom` | 7600 | 0.459 | 7600 | — | 0.12 | 0.25 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **6 FAIL** · **58 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **2.678 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.007 | 18910.173 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 2070.126 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 18.069 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.018 | 10.14 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.008 | 1482.491 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.008 | 101.733 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.010 | 264.112 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.079 | 81.212 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.009 | 3.325 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.008 | 3.078 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.009 | 90.821 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.102 | 34.277 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.022 | 45.328 | 746.9 | 0/2163 px décidés faux (0.0 %) · 26 indécis · 0/371 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 8 Buffalo | edge | std_f64 | 0.076 | 38.619 | 3091.4 | 135/157 px décidés faux (86.0 %) · 2283 indécis · 72/120 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 9 BarnsleyJulia | home | std_f64 | 0.007 | 448.797 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.009 | 181.438 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.040 | 63.77 | 977.7 | 0/2048 px décidés faux (0.0 %) · 10 indécis · 0/502 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.019 | 9.501 | 3202.6 | 179/259 px décidés faux (69.1 %) · 2098 indécis · 116/203 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 11 MagnetJulia | home | std_f64 | 0.007 | 3.627 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.008 | 5.86 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.011 | 4.869 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.109 | 46.876 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.023 | 68.332 | 531.2 | 0/2286 px décidés faux (0.0 %) · 6 indécis · 1/268 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 13 BurningShip | edge | std_f64 | 0.079 | 36.06 | 3438.2 | 214/257 px décidés faux (83.3 %) · 1982 indécis · 149/321 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 14 Tricorn | home | std_f64 | 0.009 | 43.952 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.018 | 8.876 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.008 | 9.285 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.027 | 16.093 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.084 | 0.002 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.070 | 0.005 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.008 | 17.587 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.007 | 12.056 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.020 | 62.347 | 496.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.028 | 13.14 | 3316.1 | 370/442 px décidés faux (83.7 %) · 1819 indécis · 178/299 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 19 Celtic | home | std_f64 | 0.019 | 37.213 | 817.6 | 1/2144 px décidés faux (0.0 %) · 18 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 19 Celtic | edge | std_f64 | 0.013 | 5.344 | 3646.4 | 350/424 px décidés faux (82.5 %) · 1492 indécis · 297/644 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 20 AlphaMandelbrot | home | std_f64 | 0.008 | 17.28 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.045 | 23.722 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.072 | 3795.89 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.013 | 15.152 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 281.879 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.115 | 43.148 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.038 | 76.192 | 781.6 | 1 px ≠ GMP 256 b (0.04 %) | PASS |
| 23 Multibrot | edge | std_f64 | 0.088 | 48.205 | 2838.3 | 979/1548 px décidés faux (63.2 %) · 382 indécis · 381/630 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 24 Nebulabrot | home | — | 0.025 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.142 | 0.005 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.006 | 1982.379 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.007 | 425.221 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.008 | 2184.095 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 390.903 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.007 | 225.39 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.012 | 6.997 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.008 | 3096.001 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.008 | 540.259 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.007 | 10.61 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.008 | 5.019 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.007 | 949.332 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.071 | 833.062 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.008 | 5559.438 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 663.242 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.041 | 52.299 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.321 | 168.279 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.052 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.540 | 0.04 | 20972051.3 | determinism | PASS |

_« px décidés faux » : quand le juge GMP ne converge pas sur la scène entière, la production est jugée sur les seuls pixels où 256, 512 et 1024 b rendent le même compte fini. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 44.2 % · bla 2.2 % · pixels 20.7 % · post 19.5 % · save 2.7 % · other 10.8 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×7, pixels ×2, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 375 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.027 | 0.0 | 0.0 | 3.7 | 0.0 | 0.0 | 96.3 | 10.172 | 162.760 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.024 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.400 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.041 | 9.9 | 2.5 | 29.6 | 0.0 | 0.0 | 58.0 | 0.024 | 0.379 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.046 | 2.2 | 0.0 | 28.4 | 0.0 | 0.0 | 69.4 | 0.102 | 1.630 | 7789 |  | 0.00 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.353 | 11.6 | 1.4 | 66.9 | 10.5 | 0.0 | 9.6 | 0.084 | 1.336 | 172456 |  | 0.62 | 23 |
| `e113` | bytecode_f64 | harmonic_lla | 0.058 | 8.6 | 1.7 | 44.8 | 0.0 | 0.0 | 44.8 | 0.070 | 1.117 | 22729 |  | 0.00 | 12 |
| `e401` | bytecode_exp | bla | 0.076 | 17.1 | 7.9 | 34.2 | 6.6 | 0.0 | 34.2 | 0.058 | 0.920 | 27584 |  | 0.07 | 12 |
| `e1000` | bytecode_exp | bla | 0.053 | 18.9 | 3.8 | 26.5 | 0.0 | 0.0 | 50.8 | 0.051 | 0.822 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.029 | 3.4 | 0.0 | 10.2 | 0.0 | 0.0 | 86.4 | 0.085 | 1.359 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 1.885 | 56.8 | 2.2 | 10.9 | 24.6 | 3.7 | 1.9 | 0.003 | 0.051 | 3921951 |  | 0.70 | 375 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-12-24 12:08 | `dd11b97` | micro | — | 0 | 2.356 | — | —/— | — | — | — | 21.2 | 8 |
| 2026-12-24 13:20 | `19d5084` | micro | — | 0 | 2.479 | — | —/— | — | — | — | 22.2 | 8 |
| 2026-12-24 18:08 | `66b3de3` | micro | — | 0 | 2.265 | — | —/— | — | — | — | 23.0 | 8 |
| 2026-12-25 02:42 | `e0e5aea` | micro | — | 0 | 2.121 | — | —/— | — | — | — | 20.0 | 6 |
| 2026-12-25 04:02 | `163c892` | micro | — | 0 | 2.463 | — | —/— | — | — | — | 11.7 | 14 |
| 2026-12-25 10:15 | `14d9e89` | micro | — | 0 | 2.588 | — | —/— | — | — | — | 20.7 | 6 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 1.07 | profile | `dragon` | orbite de référence GMP (57 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.54 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 3 | 0.46 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 25 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 4 | 0.32 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 168.279 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 0.24 | profile | `e50` | boucle pixel `bytecode_f64` (67 % du cas, 1.3364 ns/iter·thread) | `harness.py hotspots --case e50` |
| 6 | 0.20 | profile | `dragon` | boucle pixel `bytecode_f64` (11 % du cas, 0.051 ns/iter·thread) | `harness.py hotspots --case dragon` |
| 7 | 0.16 | wisdom | `iter:elephants_1e7` | sonde d'itérations automatiques (52 % du rendu) | `fractal/wisdom_iter.rs` (tours, taille de sonde) |
| 8 | 0.14 | types | `24:Nebulabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |

_… 18 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

| # | Sévérité | Axe | Cas | Métrique | Valeur | Note |
|---:|---|---|---|---|---:|---|
| 1 | 4 qualité | types | `8:Buffalo:edge` | decided_frac | 0.859873 | 135 px faux sur 157 décidés (85.99 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2283 indécis — défaut CONNU (plafond 90.00 % : bord ×4096 : ~98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — la sonde renonce avant la frame, f64 gardé avec avertissement stderr (suivi complet en opt-in FRACTALL_RELIABILITY_STD=all, ×5 à ×8)) |
| 2 | 4 qualité | types | `18:PerpendicularBurningShip:edge` | decided_frac | 0.837104 | 370 px faux sur 442 décidés (83.71 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1819 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 : 98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — f64 gardé, avertissement stderr depuis le 2026-12-04) |
| 3 | 4 qualité | types | `13:BurningShip:edge` | decided_frac | 0.832685 | 214 px faux sur 257 décidés (83.27 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1982 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 : ~98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — la sonde renonce avant la frame, f64 gardé avec avertissement stderr (suivi complet en opt-in FRACTALL_RELIABILITY_STD=all, ×5 à ×8)) |
| 4 | 4 qualité | types | `19:Celtic:edge` | decided_frac | 0.825472 | 350 px faux sur 424 décidés (82.55 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1492 indécis — défaut CONNU (plafond 87.00 % : bord ×4096 : ~98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — la sonde renonce avant la frame, f64 gardé avec avertissement stderr (suivi complet en opt-in FRACTALL_RELIABILITY_STD=all, ×5 à ×8)) |
| 5 | 4 qualité | types | `10:BarnsleyMandelbrot:edge` | decided_frac | 0.69112 | 179 px faux sur 259 décidés (69.11 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2098 indécis — défaut CONNU (plafond 74.00 % : type fuyant : 99 % de pixels signalés, 97 % au-delà du dd et du budget GMP — f64 gardé AVEC avertissement stderr) |
| 6 | 4 qualité | types | `23:Multibrot:edge` | decided_frac | 0.632429 | 979 px faux sur 1548 décidés (63.24 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 382 indécis — défaut CONNU (plafond 68.00 % : puissance demi-entière SUIVIE depuis le 2026-12-04 (f64 tracé → dd → qd → GMP sous budget) : la coupure de √z replie le plan, ~30 % d'orbites bornées chaotiques et des évadés qui exigent le qd/GMP hors budget — pixels laissés en f64 avec avertissement) |

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
