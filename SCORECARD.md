<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall

- **Date** : 2027-01-02T06:11:42+00:00
- **Commit** : `c35d151`
- **Machine** : Intel(R) Core(TM) i7-10700F CPU @ 2.90GHz · 16 threads · Linux 7.0.0-56-generic
- **Tier** : micro · 128×128 · quality 48×48 · runs=1 · axes=speed,quality,fuzz,precision,truth,types,profile
- **Baseline** : `harness/baseline.json` (cd05f6a · tier standard · 2026-07-12)
- _baseline présente mais tier différent (standard) — pas de delta._

## Vitesse — temps fractall par cas

- _pas d'auto-ratio : baseline d'un autre tier._
- temps cumulé : **1.529 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline |
|---|---:|---:|---:|---:|
| `test5` | 0.018 | 0.018 | — | — |
| `spiral` | 0.009 | 0.009 | — | — |
| `flake` | 0.018 | 0.018 | — | — |
| `glitch_test_2` | 0.019 | 0.019 | — | — |
| `e50` | 0.115 | 0.115 | — | — |
| `e113` | 0.066 | 0.066 | — | — |
| `e401` | 0.069 | 0.069 | — | — |
| `e1000` | 0.034 | 0.034 | — | — |
| `floral_fantasy` | 0.012 | 0.012 | — | — |
| `dragon` | 1.169 | 1.169 | — | — |

## Qualité (fractall-quality suite — perturbation vs GMP)

| Verdict | Nombre | vs baseline |
|---|---:|---|
| PASS | 17 |  |
| WARN | 0 |  |
| FAIL | 0 |  |

## Fuzz (sondes aléatoires pert vs GMP)

- seed `20260714` · 2 sondes → **2 PASS · 0 WARN · 0 FAIL**

## Précision d'orbite (juge ×4)

- 12 cas à 48² → **12 PASS · 0 WARN · 0 FAIL** (itérations brutes vs orbite à précision ×4)

| Cas | prec | juge | pixels ≠ | % | verdict |
|---|---:|---:|---:|---:|---|
| `test5` | 256 | 1024 | 0 | 0.000 | PASS |
| `flake` | 670 | 2680 | 0 | 0.000 | PASS |
| `glitch_test_2` | 521 | 2084 | 0 | 0.000 | PASS |
| `e50` | 313 | 1252 | 0 | 0.000 | PASS |
| `e113` | 524 | 2096 | 0 | 0.000 | PASS |
| `e401` | 1479 | 5916 | 0 | 0.000 | PASS |
| `e1000` | 3469 | 13876 | 0 | 0.000 | PASS |
| `floral_fantasy` | 430 | 1720 | 0 | 0.000 | PASS |
| `dragon` | 783 | 3132 | 0 | 0.000 | PASS |
| `golden_spider` ⚑ | 651 | 2604 | 0 | 0.000 | PASS |
| `e227` ⚑ | 903 | 3612 | 0 | 0.000 | PASS |
| `evolution_trees` ⚑ | 904 | 3616 | 0 | 0.000 | PASS |

_⚑ = sentinelle (formule de précision sans marge : 2-4 % faux avant la marge +64 b)._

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

## Types (tous les types — vitesse et juge GMP)

- **64 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **14.662 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.006 | 14797.152 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.011 | 2132.776 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 17.382 | 632.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.038 | 21.174 | 2799.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.007 | 1342.009 | 8.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.007 | 98.178 | 117.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.033 | 876.56 | 58.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.028 | 28.562 | 1526.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.007 | 2.629 | 4145.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.007 | 3.003 | 3876.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.009 | 82.482 | 160.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.025 | 8.26 | 4660.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.520 | 1082.178 | 751.1 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 8 Buffalo | edge | std_f64 | 5.885 | 2963.682 | 3102.7 | 0 px ≠ GMP 8192 b (0.00 %) — juge convergé | PASS |
| 9 BarnsleyJulia | home | std_f64 | 0.007 | 463.88 | 25.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.008 | 164.087 | 74.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.031 | 49.133 | 979.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.563 | 273.448 | 3215.0 | 0 px ≠ GMP 4096 b (0.00 %) — juge convergé | PASS |
| 11 MagnetJulia | home | std_f64 | 0.007 | 3.618 | 2961.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.007 | 5.606 | 2099.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.011 | 4.696 | 3612.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.089 | 38.433 | 3619.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.159 | 467.363 | 532.3 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 13 BurningShip | edge | std_f64 | 1.359 | 618.61 | 3433.0 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 14 Tricorn | home | std_f64 | 0.009 | 44.575 | 312.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.016 | 7.793 | 3248.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.026 | 31.225 | 1316.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.024 | 14.441 | 2602.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.012 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.042 | 0.003 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.008 | 16.926 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.008 | 12.263 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.040 | 126.078 | 495.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.742 | 352.407 | 3289.8 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | home | std_f64 | 0.168 | 321.68 | 815.2 | 0 px ≠ GMP 2048 b (0.00 %) — juge convergé | PASS |
| 19 Celtic | edge | std_f64 | 0.630 | 271.224 | 3632.4 | 0 px ≠ GMP 1024 b (0.00 %) — juge convergé | PASS |
| 20 AlphaMandelbrot | home | std_f64 | 0.008 | 16.242 | 749.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.032 | 17.101 | 2950.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.011 | 593.136 | 29.7 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.017 | 20.69 | 1284.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 281.806 | 45.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.043 | 16.333 | 4155.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.170 | 340.207 | 781.6 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 23 Multibrot | edge | std_f64 | 2.995 | 1590.188 | 2942.9 | 0 px ≠ GMP 512 b (0.00 %) — juge convergé | PASS |
| 24 Nebulabrot | home | — | 0.037 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.045 | 0.002 | 43963698.9 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.007 | 2120.693 | 4.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.006 | 402.855 | 24.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.007 | 1898.927 | 5.8 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.007 | 374.39 | 29.5 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.008 | 245.555 | 51.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.259 | 154.246 | 2620.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.007 | 2540.322 | 4.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.007 | 451.26 | 23.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.007 | 9.745 | 1089.3 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.025 | 16.202 | 2419.0 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.007 | 901.241 | 12.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.008 | 96.424 | 134.1 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.027 | 19193.71 | 2.2 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 592.356 | 17.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.044 | 56.457 | 1209.9 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.191 | 100.029 | 2981.4 | 0 px ≠ GMP 256 b (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.013 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.104 | 0.008 | 20972051.3 | determinism | PASS |

_Le juge GMP double sa précision jusqu'à converger, et juge alors tous les pixels. « px décidés faux » : échelle arrêtée avant, jugement sur les seuls pixels de même compte fini à tous les barreaux. `CHAOS` = la scène en décide moins de 5 %. Les FAIL connus et leur plafond : `harness/types-known.json`._

## Profil — où va le temps (1 run par cas)

- **répartition cumulée** : orbit 20.6 % · bla 10.9 % · pixels 7.4 % · post 44.0 % · save 1.1 % · other 16.1 % (sur 10 cas, 16 threads)
- **phase dominante** : other ×9, post ×1
- paths : bytecode_exp, bytecode_f64, std_f64 · pic RSS max 488 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.044 | 2.3 | 0.0 | 22.6 | 0.0 | 0.0 | 75.2 | 101.725 | 1627.604 | 6 |  | 0.00 | 13 |
| `spiral` | std_f64 | — | 0.037 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.700 | — | 251 |  | — | 12 |
| `flake` | bytecode_f64 | harmonic_lla | 0.064 | 3.1 | 6.3 | 12.6 | 0.0 | 31.5 | 46.5 | 0.016 | 0.253 | 30921 |  | 0.00 | 13 |
| `glitch_test_2` | bytecode_f64 | harmonic_lla | 0.035 | 2.9 | 2.9 | 17.3 | 5.8 | 0.0 | 71.2 | 0.047 | 0.752 | 7789 |  | 0.02 | 12 |
| `e50` | bytecode_f64 | harmonic_lla | 0.087 | 14.9 | 11.5 | 12.6 | 28.7 | 0.0 | 32.2 | 0.004 | 0.062 | 172456 |  | 2.38 | 33 |
| `e113` | bytecode_f64 | harmonic_lla | 0.040 | 7.5 | 5.0 | 15.0 | 12.5 | 0.0 | 60.0 | 0.016 | 0.258 | 22729 |  | 0.12 | 14 |
| `e401` | bytecode_exp | bla | 0.045 | 11.2 | 4.5 | 15.7 | 11.2 | 0.0 | 57.4 | 0.015 | 0.248 | 27584 |  | 0.11 | 17 |
| `e1000` | bytecode_exp | bla | 0.038 | 13.1 | 2.6 | 18.3 | 0.0 | 0.0 | 66.0 | 0.026 | 0.411 | 16634 |  | 0.00 | 15 |
| `floral_fantasy` | bytecode_f64 | harmonic_lla | 0.031 | 3.2 | 3.2 | 12.8 | 0.0 | 0.0 | 80.8 | 0.113 | 1.812 | 2156 |  | 0.00 | 12 |
| `dragon` | bytecode_f64 | harmonic_lla | 1.454 | 24.5 | 12.6 | 5.4 | 54.1 | 0.0 | 3.4 | 0.001 | 0.020 | 3921951 |  | 2.78 | 488 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | fractall Σs | auto-ratio | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---|---|---|---:|---:|
| 2026-12-26 04:31 | `62fc171` | micro | 2.402 | — | — | — | — | 18.4 | 0 |
| 2026-12-26 12:28 | `8a420c2` | micro | 2.967 | — | — | — | — | 18.0 | 2 |
| 2026-12-26 21:40 | `c3f88b6` | micro | 2.001 | — | — | — | — | 5.5 | 0 |
| 2026-12-27 15:21 | `8ecf5a0` | micro | 1.940 | — | — | — | — | 5.9 | 0 |
| 2027-01-01 08:44 | `ba8567a` | quick | 2.546 | — | 17/0/0 | 4/0/0 | 🟢 | 15.5 | 0 |
| 2027-01-02 06:11 | `c35d151` | micro | 1.529 | — | 17/0/0 | 2/0/0 | — | 7.4 | 0 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 5.88 | types | `8:Buffalo:edge` | rendu `std_f64` — 2963.682 ns/pixel·itération·thread (3102.7 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 2 | 3.00 | types | `23:Multibrot:edge` | rendu `std_f64` — 1590.188 ns/pixel·itération·thread (2942.9 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 3 | 1.36 | types | `13:BurningShip:edge` | rendu `std_f64` — 618.61 ns/pixel·itération·thread (3433.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 4 | 0.79 | profile | `dragon` | correction de fiabilité (2.7832 % de pixels signalés, 54 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 5 | 0.74 | types | `18:PerpendicularBurningShip:edge` | rendu `std_f64` — 352.407 ns/pixel·itération·thread (3289.8 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 6 | 0.63 | types | `19:Celtic:edge` | rendu `std_f64` — 271.224 ns/pixel·itération·thread (3632.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 7 | 0.56 | types | `10:BarnsleyMandelbrot:edge` | rendu `std_f64` — 273.448 ns/pixel·itération·thread (3215.0 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 8 | 0.52 | types | `8:Buffalo:home` | rendu `std_f64` — 1082.178 ns/pixel·itération·thread (751.1 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 9 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

_aucun gap détecté 🎉_

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
