<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-24T12:08:50+00:00
- **Commit** : `dd11b97`  ⚠️ arbre modifié (dirty)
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
- temps cumulé : **2.356 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.115 | 0.115 | — | — | — |
| `flake` | 0.071 | 0.071 | — | — | — |
| `glitch_test_2` | 0.019 | 0.019 | — | — | — |
| `e50` | 0.266 | 0.266 | — | — | — |
| `e113` | 0.035 | 0.035 | — | — | — |
| `e401` | 0.066 | 0.066 | — | — | — |
| `e1000` | 0.036 | 0.036 | — | — | — |
| `floral_fantasy` | 0.017 | 0.017 | — | — | — |
| `dragon` | 1.721 | 1.721 | — | — | — |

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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.072 | `lla` 0.019 s | 3.75 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.044 | `lla` 0.078 s | 0.563 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.058 | `lla` 0.076 s | 0.768 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.242 | `bla` 0.295 s | 0.822 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.083 | `bla` 0.097 s | 0.852 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.028 | `f64` 0.064 s | 0.439 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.077 | `perturbation` 0.075 s | 1.03 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.106 | `f64` 0.082 s | 1.286 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.054 | `f64` 0.103 s | 0.526 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×0.244 | 0.02 | 0.02 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.01 | 0.01 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.13 | 0.21 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.15 | 0.34 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.14 | 0.3 | PASS |
| `multibrot_zoom` | 7600 | 0.459 | 7600 | — | 0.14 | 0.28 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **6 FAIL** · **56 PASS** · **2 WARN** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **3.926 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.008 | 20252.93 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 2210.712 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 17.511 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.020 | 11.226 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.008 | 1461.891 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.008 | 101.629 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.014 | 377.664 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.070 | 71.07 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.006 | 2.406 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.006 | 2.559 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.076 | 737.46 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.043 | 14.439 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.074 | 153.865 | 747.4 | 2/2163 px décidés faux (0.1 %) · 26 indécis · 0/371 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 8 Buffalo | edge | std_f64 | 0.012 | 6.231 | 3091.4 | 135/157 px décidés faux (86.0 %) · 2283 indécis · 72/120 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 9 BarnsleyJulia | home | std_f64 | 0.008 | 493.909 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.160 | 3365.98 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.015 | 24.389 | 977.7 | 0/2048 px décidés faux (0.0 %) · 10 indécis · 0/502 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.101 | 49.073 | 3201.6 | 179/259 px décidés faux (69.1 %) · 2098 indécis · 116/203 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 11 MagnetJulia | home | std_f64 | 0.007 | 3.948 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.009 | 6.514 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.029 | 12.681 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.217 | 93.566 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.010 | 28.644 | 530.4 | 0/2286 px décidés faux (0.0 %) · 6 indécis · 0/268 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 13 BurningShip | edge | std_f64 | 0.086 | 39.265 | 3438.2 | 214/257 px décidés faux (83.3 %) · 1982 indécis · 149/321 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 14 Tricorn | home | std_f64 | 0.073 | 364.823 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.148 | 71.315 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.073 | 86.423 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.042 | 25.415 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.087 | 0.002 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.053 | 0.004 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.030 | 66.626 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.029 | 47.268 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.056 | 177.053 | 496.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.013 | 5.878 | 3316.1 | 370/442 px décidés faux (83.7 %) · 1819 indécis · 178/299 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 19 Celtic | home | std_f64 | 0.019 | 35.948 | 816.6 | 5/2144 px décidés faux (0.2 %) · 18 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 19 Celtic | edge | std_f64 | 0.126 | 54.073 | 3646.4 | 350/424 px décidés faux (82.5 %) · 1492 indécis · 297/644 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 20 AlphaMandelbrot | home | std_f64 | 0.083 | 173.204 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.057 | 30.33 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.072 | 3781.708 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.141 | 171.418 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 276.817 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.071 | 26.779 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.121 | 241.012 | 781.6 | 1 px ≠ GMP 256 b (0.04 %) | PASS |
| 23 Multibrot | edge | std_f64 | 0.247 | 136.033 | 2838.3 | 979/1548 px décidés faux (63.2 %) · 382 indécis · 381/630 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 24 Nebulabrot | home | — | 0.038 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.086 | 0.003 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.007 | 2331.719 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.007 | 446.177 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.007 | 1983.193 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 387.825 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.007 | 218.17 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.011 | 6.879 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 2738.384 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.007 | 495.845 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.009 | 12.378 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.011 | 6.85 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.008 | 989.292 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.008 | 93.769 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.016 | 11522.804 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 648.361 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.075 | 96.543 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.492 | 257.836 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.054 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.507 | 0.038 | 20972051.3 | determinism | PASS |

_« px décidés faux » : quand le juge GMP ne converge pas sur la scène entière, la production est jugée sur les seuls pixels où 256, 512 et 1024 b rendent le même compte fini. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 42.0 % · bla 1.9 % · pixels 21.2 % · post 23.8 % · save 0.0 % · other 11.1 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×8, pixels ×1, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 312 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.031 | 0.0 | 0.0 | 3.2 | 0.0 | 0.0 | 96.8 | 10.172 | 162.760 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.024 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.400 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.041 | 7.4 | 0.0 | 29.6 | 0.0 | 0.0 | 63.1 | 0.024 | 0.379 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.044 | 2.3 | 0.0 | 27.2 | 0.0 | 0.0 | 70.6 | 0.094 | 1.504 | 7789 |  | 0.00 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.395 | 9.6 | 1.3 | 62.3 | 18.5 | 0.0 | 8.3 | 0.087 | 1.393 | 172456 |  | 0.62 | 20 |
| `e113` | bytecode_f64 | harmonic_lla | 0.066 | 9.1 | 1.5 | 41.1 | 0.0 | 0.0 | 48.3 | 0.072 | 1.160 | 22729 |  | 0.00 | 12 |
| `e401` | bytecode_exp | bla | 0.084 | 17.9 | 8.3 | 32.2 | 6.0 | 0.0 | 35.6 | 0.060 | 0.956 | 27584 |  | 0.07 | 12 |
| `e1000` | bytecode_exp | bla | 0.061 | 19.8 | 4.9 | 26.4 | 0.0 | 0.0 | 48.9 | 0.059 | 0.939 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.032 | 3.2 | 0.0 | 12.7 | 0.0 | 0.0 | 84.1 | 0.113 | 1.812 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 1.902 | 55.1 | 1.9 | 11.7 | 29.4 | 0.0 | 1.9 | 0.004 | 0.056 | 3921951 |  | 0.70 | 312 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-07-17 21:03 | `2467891` | quick | 0.193 | 10 | — | — | 10/5 | 16/0/0 | 3/0/0 | 🟢 | — | 0 |
| 2026-07-17 21:57 | `5f53b08` | quick | 0.196 | 10 | — | — | 10/5 | 16/0/0 | 3/0/0 | 🟢 | — | 0 |
| 2026-07-18 15:16 | `cf11b59` | quick | 0.191 | 10 | — | — | 10/5 | 16/0/0 | 3/0/0 | 🟢 | — | 0 |
| 2026-07-18 17:18 | `4b7a065` | quick | 0.195 | 10 | — | — | 10/5 | 16/0/0 | 3/0/0 | 🟢 | — | 0 |
| 2026-11-18 02:49 | `372236f` | quick | — | 0 | 3.850 | — | —/— | 17/0/0 | 4/0/0 | 🟢 | 41.5 | 0 |
| 2026-12-24 12:08 | `dd11b97` | micro | — | 0 | 2.356 | — | —/— | — | — | — | 21.2 | 8 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 1.05 | profile | `dragon` | orbite de référence GMP (55 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.56 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 29 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 3 | 0.51 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 4 | 0.49 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 257.836 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 0.33 | truth | `std:elephants_1e7_60000` | rendu de production `std_f64` (256×160) | `FRACTALL_PERTURB_STATS=1` : part du traqueur et de la correction |
| 6 | 0.25 | types | `23:Multibrot:edge` | rendu `std_f64` — 136.033 ns/pixel·itération·thread (2838.3 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 7 | 0.25 | profile | `e50` | boucle pixel `bytecode_f64` (62 % du cas, 1.393 ns/iter·thread) | `harness.py hotspots --case e50` |
| 8 | 0.22 | profile | `dragon` | boucle pixel `bytecode_f64` (12 % du cas, 0.0555 ns/iter·thread) | `harness.py hotspots --case dragon` |

_… 30 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

| # | Sévérité | Axe | Cas | Métrique | Valeur | Note |
|---:|---|---|---|---|---:|---|
| 1 | 4 qualité | types | `8:Buffalo:edge` | decided_frac | 0.859873 | 135 px faux sur 157 décidés (85.99 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2283 indécis — défaut CONNU (plafond 90.00 % : bord ×4096 : ~98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — la sonde renonce avant la frame, f64 gardé avec avertissement stderr (suivi complet en opt-in FRACTALL_RELIABILITY_STD=all, ×5 à ×8)) |
| 2 | 4 qualité | types | `18:PerpendicularBurningShip:edge` | decided_frac | 0.837104 | 370 px faux sur 442 décidés (83.71 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1819 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 : 98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — f64 gardé, avertissement stderr depuis le 2026-12-04) |
| 3 | 4 qualité | types | `13:BurningShip:edge` | decided_frac | 0.832685 | 214 px faux sur 257 décidés (83.27 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1982 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 : ~98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — la sonde renonce avant la frame, f64 gardé avec avertissement stderr (suivi complet en opt-in FRACTALL_RELIABILITY_STD=all, ×5 à ×8)) |
| 4 | 4 qualité | types | `19:Celtic:edge` | decided_frac | 0.825472 | 350 px faux sur 424 décidés (82.55 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1492 indécis — défaut CONNU (plafond 87.00 % : bord ×4096 : ~98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — la sonde renonce avant la frame, f64 gardé avec avertissement stderr (suivi complet en opt-in FRACTALL_RELIABILITY_STD=all, ×5 à ×8)) |
| 5 | 4 qualité | types | `10:BarnsleyMandelbrot:edge` | decided_frac | 0.69112 | 179 px faux sur 259 décidés (69.11 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2098 indécis — défaut CONNU (plafond 74.00 % : type fuyant : 99 % de pixels signalés, 97 % au-delà du dd et du budget GMP — f64 gardé AVEC avertissement stderr) |
| 6 | 4 qualité | types | `23:Multibrot:edge` | decided_frac | 0.632429 | 979 px faux sur 1548 décidés (63.24 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 382 indécis — défaut CONNU (plafond 68.00 % : puissance demi-entière SUIVIE depuis le 2026-12-04 (f64 tracé → dd → qd → GMP sous budget) : la coupure de √z replie le plan, ~30 % d'orbites bornées chaotiques et des évadés qui exigent le qd/GMP hors budget — pixels laissés en f64 avec avertissement) |
| 7 | 4 qualité | types | `19:Celtic:home` | decided_frac | 0.002332 | 5 px faux sur 2144 décidés (0.23 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 18 indécis |
| 8 | 4 qualité | types | `8:Buffalo:home` | decided_frac | 0.000925 | 2 px faux sur 2163 décidés (0.09 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 26 indécis |

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
