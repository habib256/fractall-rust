<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-25T04:02:14+00:00
- **Commit** : `163c892`  ⚠️ arbre modifié (dirty)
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
- temps cumulé : **2.463 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.010 | 0.010 | — | — | — |
| `spiral` | 0.009 | 0.009 | — | — | — |
| `flake` | 0.033 | 0.033 | — | — | — |
| `glitch_test_2` | 0.018 | 0.018 | — | — | — |
| `e50` | 0.317 | 0.317 | — | — | — |
| `e113` | 0.034 | 0.034 | — | — | — |
| `e401` | 0.066 | 0.066 | — | — | — |
| `e1000` | 0.033 | 0.033 | — | — | — |
| `floral_fantasy` | 0.119 | 0.119 | — | — | — |
| `dragon` | 1.825 | 1.825 | — | — | — |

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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.020 | `lla` 0.053 s | 0.379 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.033 | `lla` 0.048 s | 0.678 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.059 | `lla` 0.074 s | 0.801 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.235 | `bla` 0.248 s | 0.947 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.078 | `bla` 0.068 s | 1.151 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.018 | `f64` 0.019 s | 0.899 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.030 | `f64` 0.028 s | 1.049 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.105 | `f64` 0.078 s | 1.353 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.046 | `f64` 0.080 s | 0.577 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×0.95 | 0.03 | 0.03 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.01 | 0.01 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.1 | 0.18 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.12 | 0.28 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.13 | 0.23 | PASS |
| `multibrot_zoom` | 7600 | 0.459 | 7600 | — | 0.1 | 0.2 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **6 FAIL** · **58 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **3.683 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.006 | 16177.07 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.062 | 12123.204 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 17.518 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.020 | 11.298 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.074 | 13730.857 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.016 | 216.189 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.010 | 275.34 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.133 | 136.414 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.007 | 2.541 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.073 | 29.474 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.068 | 661.784 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.024 | 8.124 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.079 | 164.163 | 746.9 | 0/2163 px décidés faux (0.0 %) · 26 indécis · 0/371 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 8 Buffalo | edge | std_f64 | 0.012 | 6.214 | 3091.4 | 135/157 px décidés faux (86.0 %) · 2283 indécis · 72/120 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 9 BarnsleyJulia | home | std_f64 | 0.076 | 4683.228 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.008 | 174.133 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.010 | 15.647 | 977.7 | 0/2048 px décidés faux (0.0 %) · 10 indécis · 0/502 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.022 | 10.653 | 3202.6 | 179/259 px décidés faux (69.1 %) · 2098 indécis · 116/203 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 11 MagnetJulia | home | std_f64 | 0.008 | 4.327 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.024 | 17.854 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.012 | 5.295 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.120 | 51.874 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.086 | 252.333 | 531.2 | 0/2286 px décidés faux (0.0 %) · 6 indécis · 1/268 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 13 BurningShip | edge | std_f64 | 0.013 | 5.822 | 3438.2 | 214/257 px décidés faux (83.3 %) · 1982 indécis · 149/321 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 14 Tricorn | home | std_f64 | 0.071 | 355.204 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.019 | 9.067 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.009 | 10.618 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.049 | 29.691 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.020 | 0.001 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.130 | 0.01 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.014 | 29.844 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.008 | 12.249 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.018 | 57.421 | 496.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.020 | 9.372 | 3316.1 | 370/442 px décidés faux (83.7 %) · 1819 indécis · 178/299 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 19 Celtic | home | std_f64 | 0.020 | 38.236 | 817.6 | 1/2144 px décidés faux (0.0 %) · 18 indécis · 0/398 fuites au plafond — juge 256…1024 b par pixel | PASS |
| 19 Celtic | edge | std_f64 | 0.013 | 5.569 | 3646.4 | 350/424 px décidés faux (82.5 %) · 1492 indécis · 297/644 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 20 AlphaMandelbrot | home | std_f64 | 0.073 | 151.484 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.034 | 17.982 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.008 | 430.507 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.080 | 96.869 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 285.658 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.021 | 7.952 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.062 | 123.291 | 781.6 | 1 px ≠ GMP 256 b (0.04 %) | PASS |
| 23 Multibrot | edge | std_f64 | 0.067 | 36.811 | 2838.3 | 979/1548 px décidés faux (63.2 %) · 382 indécis · 381/630 fuites au plafond — juge 256…1024 b par pixel | FAIL |
| 24 Nebulabrot | home | — | 0.094 | 0.001 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.066 | 0.002 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.006 | 2077.865 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.006 | 409.754 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.007 | 1911.878 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 382.47 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.007 | 221.243 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.012 | 7.053 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.008 | 2999.499 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.080 | 5383.63 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.012 | 17.234 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.008 | 5.188 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.130 | 16858.823 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.080 | 937.112 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.068 | 49322.807 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.140 | 12556.572 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.130 | 168.336 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.299 | 156.803 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.225 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.582 | 0.043 | 20972051.3 | determinism | PASS |

_« px décidés faux » : quand le juge GMP ne converge pas sur la scène entière, la production est jugée sur les seuls pixels où 256, 512 et 1024 b rendent le même compte fini. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 29.3 % · bla 1.5 % · pixels 11.7 % · post 16.8 % · save 23.3 % · other 17.5 % (sur 10 cas, 16 threads)
- **phase dominante** : save ×8, pixels ×1, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 375 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.177 | 0.0 | 0.0 | 1.1 | 0.0 | 50.8 | 48.1 | 20.345 | 325.521 | 6 |  | 0.00 | 12 |
| `spiral` | std_f64 | — | 0.139 | 0.0 | 0.0 | 0.0 | 0.0 | 57.7 | 42.3 | 0.600 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.152 | 2.6 | 0.7 | 7.2 | 0.0 | 65.9 | 23.6 | 0.022 | 0.347 | 30921 |  | 0.00 | 12 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.161 | 0.6 | 0.0 | 6.2 | 0.0 | 49.8 | 43.4 | 0.078 | 1.254 | 7789 |  | 0.00 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.381 | 9.7 | 1.3 | 44.6 | 8.4 | 21.0 | 15.0 | 0.060 | 0.963 | 172456 |  | 0.62 | 24 |
| `e113` | bytecode_f64 | harmonic_lla | 0.190 | 3.7 | 0.5 | 15.3 | 0.0 | 47.4 | 33.2 | 0.078 | 1.246 | 22729 |  | 0.00 | 12 |
| `e401` | bytecode_exp | bla | 0.181 | 7.7 | 3.3 | 12.7 | 2.2 | 44.2 | 29.9 | 0.051 | 0.814 | 27584 |  | 0.07 | 12 |
| `e1000` | bytecode_exp | bla | 0.190 | 7.9 | 1.6 | 10.0 | 0.0 | 42.0 | 38.5 | 0.070 | 1.115 | 16634 |  | 0.00 | 12 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.172 | 0.6 | 0.0 | 2.9 | 0.0 | 58.0 | 38.5 | 0.141 | 2.265 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 2.081 | 50.0 | 2.0 | 8.5 | 29.1 | 5.3 | 5.0 | 0.003 | 0.044 | 3921951 |  | 0.70 | 375 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-11-18 02:49 | `372236f` | quick | — | 0 | 3.850 | — | —/— | 17/0/0 | 4/0/0 | 🟢 | 41.5 | 0 |
| 2026-12-24 12:08 | `dd11b97` | micro | — | 0 | 2.356 | — | —/— | — | — | — | 21.2 | 8 |
| 2026-12-24 13:20 | `19d5084` | micro | — | 0 | 2.479 | — | —/— | — | — | — | 22.2 | 8 |
| 2026-12-24 18:08 | `66b3de3` | micro | — | 0 | 2.265 | — | —/— | — | — | — | 23.0 | 8 |
| 2026-12-25 02:42 | `e0e5aea` | micro | — | 0 | 2.121 | — | —/— | — | — | — | 20.0 | 6 |
| 2026-12-25 04:02 | `163c892` | micro | — | 0 | 2.463 | — | —/— | — | — | — | 11.7 | 14 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 1.04 | profile | `dragon` | orbite de référence GMP (50 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.61 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 29 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 3 | 0.58 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 4 | 0.30 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 156.803 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 5 | 0.25 | truth | `std:elephants_1e7_60000` | rendu de production `std_f64` (256×160) | `FRACTALL_PERTURB_STATS=1` : part du traqueur et de la correction |
| 6 | 0.23 | types | `33:AntiBuddhabrot:home` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 7 | 0.17 | profile | `e50` | boucle pixel `bytecode_f64` (45 % du cas, 0.9627 ns/iter·thread) | `harness.py hotspots --case e50` |
| 8 | 0.15 | wisdom | `iter:elephants_1e7` | correction de fiabilité du path `std_f64` à N auto = 60000 (43.867 % de pixels signalés, 54 % du rendu) | prix de la correction par pixel — TODO G14.1 |

_… 45 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

| # | Sévérité | Axe | Cas | Métrique | Valeur | Note |
|---:|---|---|---|---|---:|---|
| 1 | 3 vitesse | profile | `flake` | save_s | 0.1 | la SAUVEGARDE (0.10s) domine le rendu (0.02s) — encodeur/colorisation à profiler |
| 2 | 3 vitesse | profile | `floral_fantasy` | save_s | 0.1 | la SAUVEGARDE (0.10s) domine le rendu (0.01s) — encodeur/colorisation à profiler |
| 3 | 3 vitesse | profile | `test5` | save_s | 0.09 | la SAUVEGARDE (0.09s) domine le rendu (0.00s) — encodeur/colorisation à profiler |
| 4 | 3 vitesse | profile | `e113` | save_s | 0.09 | la SAUVEGARDE (0.09s) domine le rendu (0.04s) — encodeur/colorisation à profiler |
| 5 | 3 vitesse | profile | `spiral` | save_s | 0.08 | la SAUVEGARDE (0.08s) domine le rendu (0.00s) — encodeur/colorisation à profiler |
| 6 | 3 vitesse | profile | `glitch_test_2` | save_s | 0.08 | la SAUVEGARDE (0.08s) domine le rendu (0.01s) — encodeur/colorisation à profiler |
| 7 | 3 vitesse | profile | `e401` | save_s | 0.08 | la SAUVEGARDE (0.08s) domine le rendu (0.05s) — encodeur/colorisation à profiler |
| 8 | 3 vitesse | profile | `e1000` | save_s | 0.08 | la SAUVEGARDE (0.08s) domine le rendu (0.04s) — encodeur/colorisation à profiler |
| 9 | 4 qualité | types | `8:Buffalo:edge` | decided_frac | 0.859873 | 135 px faux sur 157 décidés (85.99 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 2283 indécis — défaut CONNU (plafond 90.00 % : bord ×4096 : ~98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — la sonde renonce avant la frame, f64 gardé avec avertissement stderr (suivi complet en opt-in FRACTALL_RELIABILITY_STD=all, ×5 à ×8)) |
| 10 | 4 qualité | types | `18:PerpendicularBurningShip:edge` | decided_frac | 0.837104 | 370 px faux sur 442 décidés (83.71 %, path std_f64) — juge 256…1024 b d'accord pixel par pixel ; 1819 indécis — défaut CONNU (plafond 88.00 % : bord ×4096 : 98 % de pixels signalés, au-delà du budget de 12 % du mode Budgeted — f64 gardé, avertissement stderr depuis le 2026-12-04) |

_… 4 gap(s) supplémentaire(s) dans le history JSON._

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
