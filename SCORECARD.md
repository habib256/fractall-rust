<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-24T18:08:43+00:00
- **Commit** : `66b3de3`  ⚠️ arbre modifié (dirty)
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
- temps cumulé : **2.265 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.065 | 0.065 | — | — | — |
| `flake` | 0.035 | 0.035 | — | — | — |
| `glitch_test_2` | 0.019 | 0.019 | — | — | — |
| `e50` | 0.268 | 0.268 | — | — | — |
| `e113` | 0.036 | 0.036 | — | — | — |
| `e401` | 0.067 | 0.067 | — | — | — |
| `e1000` | 0.034 | 0.034 | — | — | — |
| `floral_fantasy` | 0.011 | 0.011 | — | — | — |
| `dragon` | 1.720 | 1.720 | — | — | — |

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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.020 | `lla` 0.022 s | 0.907 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.026 | `lla` 0.028 s | 0.955 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.060 | `bla` 0.060 s | 1.008 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.261 | `bla` 0.258 s | 1.012 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.029 | `bla` 0.032 s | 0.903 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.024 | `f64` 0.012 s | 2.006 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.016 | `f64` 0.016 s | 1.004 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.054 | `perturbation` 0.042 s | 1.293 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.037 | `f64` 0.016 s | 2.331 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×1.052 | 0.0 | 0.0 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.1 | 0.21 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.18 | 0.45 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.17 | 0.37 | PASS |
| `multibrot_zoom` | 7600 | 0.459 | 7600 | — | 0.17 | 0.33 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **6 FAIL** · **56 PASS** · **2 WARN** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **2.683 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.044 | 112955.479 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 2069.518 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.008 | 19.963 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.023 | 12.884 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.027 | 4953.579 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.008 | 106.07 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.010 | 269.398 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.084 | 85.773 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.026 | 9.652 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.007 | 2.666 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.012 | 118.405 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.058 | 19.443 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.011 | 22.26 | 747.4 | 2/2163 px décidés faux (0.1 %) · 26 indécis · 0/371 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 8 Buffalo | edge | std_f64 | 0.012 | 6.026 | 3091.4 | 135/157 px décidés faux (86.0 %) · 2283 indécis · 72/120 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 9 BarnsleyJulia | home | std_f64 | 0.051 | 3185.017 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.010 | 215.961 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.028 | 44.386 | 977.7 | 0/2048 px décidés faux (0.0 %) · 10 indécis · 0/502 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.041 | 19.871 | 3201.6 | 179/259 px décidés faux (69.1 %) · 2098 indécis · 116/203 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 11 MagnetJulia | home | std_f64 | 0.007 | 3.786 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.025 | 18.361 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.013 | 5.856 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.175 | 75.404 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.022 | 63.976 | 530.4 | 0/2286 px décidés faux (0.0 %) · 6 indécis · 0/268 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 13 BurningShip | edge | std_f64 | 0.013 | 6.007 | 3438.2 | 214/257 px décidés faux (83.3 %) · 1982 indécis · 149/321 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 14 Tricorn | home | std_f64 | 0.009 | 45.835 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.021 | 10.049 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.009 | 10.924 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.045 | 27.036 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.022 | 0.001 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.083 | 0.006 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.009 | 19.093 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.008 | 13.223 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.013 | 40.161 | 496.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.013 | 6.009 | 3316.1 | 370/442 px décidés faux (83.7 %) · 1819 indécis · 178/299 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 19 Celtic | home | std_f64 | 0.010 | 19.127 | 816.6 | 5/2144 px décidés faux (0.2 %) · 18 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | WARN |
| 19 Celtic | edge | std_f64 | 0.013 | 5.642 | 3646.4 | 350/424 px décidés faux (82.5 %) · 1492 indécis · 297/644 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 20 AlphaMandelbrot | home | std_f64 | 0.013 | 27.916 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.067 | 35.342 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.013 | 697.038 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.023 | 28.195 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 289.784 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.080 | 30.09 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.057 | 113.936 | 781.6 | 1 px ≠ GMP 256 b (0.04 %) | PASS |
| 23 Multibrot | edge | std_f64 | 0.225 | 123.749 | 2838.3 | 979/1548 px décidés faux (63.2 %) · 382 indécis · 381/630 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 24 Nebulabrot | home | — | 0.026 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.086 | 0.003 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.007 | 2348.935 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.026 | 1638.485 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.007 | 2010.506 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.008 | 401.352 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.008 | 255.506 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.012 | 7.153 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 2642.586 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.025 | 1685.031 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.009 | 12.361 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.013 | 8.249 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.007 | 944.986 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.008 | 91.128 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.008 | 5672.456 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 672.17 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.046 | 59.405 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.305 | 159.99 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.073 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.529 | 0.039 | 20972051.3 | determinism | PASS |

_« px décidés faux » : quand le juge GMP ne converge pas sur la scène entière, la production est jugée sur les seuls pixels où 256, 512 et 1024 b rendent le même compte fini. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 41.2 % · bla 2.2 % · pixels 23.0 % · post 23.1 % · save 0.0 % · other 10.5 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×6, pixels ×3, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 312 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.029 | 0.0 | 0.0 | 3.4 | 0.0 | 0.0 | 96.6 | 10.172 | 162.760 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.025 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.400 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.043 | 9.4 | 2.3 | 28.1 | 0.0 | 0.0 | 60.2 | 0.024 | 0.379 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.038 | 2.7 | 0.0 | 24.0 | 0.0 | 0.0 | 73.4 | 0.070 | 1.128 | 7789 |  | 0.00 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.409 | 7.6 | 1.2 | 66.0 | 18.1 | 0.0 | 7.1 | 0.096 | 1.529 | 172456 |  | 0.62 | 20 |
| `e113` | bytecode_f64 | harmonic_lla | 0.062 | 8.0 | 1.6 | 48.1 | 0.0 | 0.0 | 42.3 | 0.081 | 1.289 | 22729 |  | 0.00 | 12 |
| `e401` | bytecode_exp | bla | 0.083 | 14.5 | 7.2 | 37.4 | 7.2 | 0.0 | 33.6 | 0.069 | 1.097 | 27584 |  | 0.07 | 12 |
| `e1000` | bytecode_exp | bla | 0.059 | 15.3 | 3.4 | 27.1 | 0.0 | 0.0 | 54.2 | 0.059 | 0.939 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.032 | 3.1 | 0.0 | 12.3 | 0.0 | 0.0 | 84.6 | 0.113 | 1.812 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 1.960 | 54.4 | 2.3 | 13.1 | 28.3 | 0.0 | 2.0 | 0.004 | 0.064 | 3921951 |  | 0.70 | 312 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-07-18 15:16 | `cf11b59` | quick | 0.191 | 10 | — | — | 10/5 | 16/0/0 | 3/0/0 | 🟢 | — | 0 |
| 2026-07-18 17:18 | `4b7a065` | quick | 0.195 | 10 | — | — | 10/5 | 16/0/0 | 3/0/0 | 🟢 | — | 0 |
| 2026-11-18 02:49 | `372236f` | quick | — | 0 | 3.850 | — | —/— | 17/0/0 | 4/0/0 | 🟢 | 41.5 | 0 |
| 2026-12-24 12:08 | `dd11b97` | micro | — | 0 | 2.356 | — | —/— | — | — | — | 21.2 | 8 |
| 2026-12-24 13:20 | `19d5084` | micro | — | 0 | 2.479 | — | —/— | — | — | — | 22.2 | 8 |
| 2026-12-24 18:08 | `66b3de3` | micro | — | 0 | 2.265 | — | —/— | — | — | — | 23.0 | 8 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 1.07 | profile | `dragon` | orbite de référence GMP (54 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.55 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 28 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 3 | 0.53 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 4 | 0.30 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 159.99 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 0.27 | profile | `e50` | boucle pixel `bytecode_f64` (66 % du cas, 1.5289 ns/iter·thread) | `harness.py hotspots --case e50` |
| 6 | 0.27 | truth | `std:elephants_1e7_60000` | rendu de production `std_f64` (256×160) | `FRACTALL_PERTURB_STATS=1` : part du traqueur et de la correction |
| 7 | 0.26 | wisdom | `iter:elephants_1e7` | correction de fiabilité du path `std_f64` à N auto = 60000 (43.535 % de pixels signalés, 58 % du rendu) | prix de la correction par pixel — TODO G14.1 |
| 8 | 0.26 | profile | `dragon` | boucle pixel `bytecode_f64` (13 % du cas, 0.0637 ns/iter·thread) | `harness.py hotspots --case dragon` |

_… 17 autre(s) dans le history JSON (`harness.py levers`)._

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
