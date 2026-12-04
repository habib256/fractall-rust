<!-- généré par scripts/harness.py — ne pas éditer à la main -->

# SCORECARD — fractall vs Fraktaler-3

- **Date** : 2026-12-04T07:41:39+00:00
- **Commit** : `d8f1c58`  ⚠️ arbre modifié (dirty)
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
- temps cumulé : **2.891 s** sur 10 cas mesurés

| Cas | fractall (s) | min (s) | bruit | vs baseline | ratio F3 |
|---|---:|---:|---:|---:|---:|
| `test5` | 0.009 | 0.009 | — | — | — |
| `spiral` | 0.010 | 0.010 | — | — | — |
| `flake` | 0.065 | 0.065 | — | — | — |
| `glitch_test_2` | 0.038 | 0.038 | — | — | — |
| `e50` | 0.518 | 0.518 | — | — | — |
| `e113` | 0.069 | 0.069 | — | — | — |
| `e401` | 0.069 | 0.069 | — | — | — |
| `e1000` | 0.065 | 0.065 | — | — | — |
| `floral_fantasy` | 0.017 | 0.017 | — | — | — |
| `dragon` | 2.030 | 2.030 | — | — | — |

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
| `harmonic:flake` | bytecode_f64_harmonic_lla | 0.027 | `lla` 0.029 s | 0.915 | — | PASS |
| `harmonic:mitosis` | bytecode_f64_harmonic_lla | 0.032 | `lla` 0.029 s | 1.092 | — | PASS |
| `harmonic:dinosaur_fossils` | bytecode_f64_harmonic_lla | 0.068 | `lla` 0.075 s | 0.895 | — | PASS |
| `harmonic:e50` | bytecode_f64 | 0.359 | `bla` 0.352 s | 1.019 | — | PASS |
| `harmonic:e113` | bytecode_f64 | 0.044 | `bla` 0.047 s | 0.937 | — | PASS |
| `algorithm:seahorse_1e7` | std_f64 | 0.021 | `f64` 0.021 s | 0.995 | — | PASS |
| `algorithm:seahorse_1e10` | std_f64 | 0.024 | `f64` 0.025 s | 0.965 | — | PASS |
| `algorithm:seahorse_1e12` | bytecode_f64 | 0.057 | `perturbation` 0.055 s | 1.037 | — | PASS |
| `algorithm:elephants_1e10` | std_f64 | 0.029 | `f64` 0.029 s | 0.995 | — | PASS |

**Itérations automatiques** — juge : le même rendu à 4N.

| Scène | N auto | sous-itération % | suffisant | surcoût temps | sonde (s) | rendu (s) | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `mandelbrot_home` | 750 | 0.000 | 187 | ×1.053 | 0.0 | 0.0 | PASS |
| `julia_home` | 100 | 0.078 | 100 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e4` | 960 | 0.010 | 960 | — | 0.0 | 0.0 | PASS |
| `seahorse_1e7` | 90000 | 0.215 | 90000 | — | 0.18 | 0.45 | PASS |
| `elephants_1e7` | 60000 | 0.019 | 60000 | — | 0.22 | 0.6 | PASS |
| `barnsley_m_zoom` | 60000 | 0.361 | 60000 | — | 0.25 | 0.66 | PASS |
| `multibrot_zoom` | 25000 | 0.185 | 25000 | — | 0.09 | 0.18 | PASS |

## Types (tous les types — vitesse et juge GMP)

- **11 CHAOS** · **53 PASS** — vitesse à 128×80, juge GMP à 64×40 ; temps cumulé **3.781 s**

| Type | Scène | path | s | ns/px·it | it. moy. | juge | verdict |
|---|---|---|---:|---:|---:|---|---|
| 1 VonKoch | home | — | 0.005 | 3307.834 | 0.6 | determinism | PASS |
| 2 Dragon | home | — | 0.010 | 513.782 | 7.9 | determinism | PASS |
| 3 Mandelbrot | home | std_f64 | 0.007 | 4.158 | 632.9 | 0 px (0.00 %) | PASS |
| 3 Mandelbrot | edge | std_f64 | 0.043 | 6.062 | 2799.4 | 0 px (0.00 %) | PASS |
| 4 Julia | home | std_f64 | 0.007 | 318.742 | 8.4 | 0 px (0.00 %) | PASS |
| 4 Julia | edge | std_f64 | 0.010 | 31.927 | 117.5 | 0 px (0.00 %) | PASS |
| 5 JuliaSin | home | std_f64 | 0.013 | 86.133 | 58.5 | 0 px (0.00 %) | PASS |
| 5 JuliaSin | edge | std_f64 | 0.162 | 41.475 | 1526.9 | 0 px (0.00 %) | PASS |
| 6 Newton | home | std_f64 | 0.007 | 0.623 | 4145.5 | 0 px (0.00 %) | PASS |
| 6 Newton | edge | std_f64 | 0.008 | 0.802 | 3876.2 | 0 px (0.00 %) | PASS |
| 7 Phoenix | home | std_f64 | 0.010 | 25.343 | 160.4 | 0 px (0.00 %) | PASS |
| 7 Phoenix | edge | std_f64 | 0.085 | 7.091 | 4660.7 | 0 px (0.00 %) | PASS |
| 8 Buffalo | home | std_f64 | 0.009 | 4.616 | 747.9 | 53 px (2.07 %) — juge NON convergé (1 % entre 256 et 512 b) | CHAOS |
| 8 Buffalo | edge | std_f64 | 0.021 | 2.622 | 3091.4 | 2194 px (85.70 %) — juge NON convergé (81 % entre 256 et 512 b) | CHAOS |
| 9 BarnsleyJulia | home | std_f64 | 0.008 | 126.542 | 25.2 | 0 px (0.00 %) | PASS |
| 9 BarnsleyJulia | edge | std_f64 | 0.011 | 57.645 | 74.2 | 0 px (0.00 %) | PASS |
| 10 BarnsleyMandelbrot | home | std_f64 | 0.016 | 6.548 | 977.7 | 8 px (0.31 %) — juge NON convergé (0 % entre 256 et 512 b) | CHAOS |
| 10 BarnsleyMandelbrot | edge | std_f64 | 0.067 | 8.11 | 3201.6 | 2099 px (81.99 %) — juge NON convergé (73 % entre 256 et 512 b) | CHAOS |
| 11 MagnetJulia | home | std_f64 | 0.008 | 1.001 | 2961.0 | 0 px (0.00 %) | PASS |
| 11 MagnetJulia | edge | std_f64 | 0.009 | 1.715 | 2099.4 | 0 px (0.00 %) | PASS |
| 12 MagnetMandelbrot | home | std_f64 | 0.018 | 1.965 | 3612.4 | 0 px (0.00 %) | PASS |
| 12 MagnetMandelbrot | edge | std_f64 | 0.346 | 37.358 | 3619.4 | 0 px (0.00 %) | PASS |
| 13 BurningShip | home | std_f64 | 0.009 | 6.408 | 531.3 | 36 px (1.41 %) — juge NON convergé (0 % entre 256 et 512 b) | CHAOS |
| 13 BurningShip | edge | std_f64 | 0.022 | 2.537 | 3438.2 | 1947 px (76.05 %) — juge NON convergé (67 % entre 256 et 512 b) | CHAOS |
| 14 Tricorn | home | std_f64 | 0.010 | 12.828 | 312.2 | 0 px (0.00 %) | PASS |
| 14 Tricorn | edge | std_f64 | 0.040 | 4.82 | 3248.5 | 0 px (0.00 %) | PASS |
| 15 Mandelbulb | home | std_f64 | 0.008 | 2.349 | 1316.8 | 0 px (0.00 %) | PASS |
| 15 Mandelbulb | edge | std_f64 | 0.099 | 14.873 | 2602.0 | 0 px (0.00 %) | PASS |
| 16 Buddhabrot | home | — | 0.026 | 0.0 | 57662054.4 | determinism | PASS |
| 16 Buddhabrot | edge | — | 0.135 | 0.003 | 20971519.8 | determinism | PASS |
| 17 Lyapunov | home | — | 0.010 | 5.471 | 709.4 | determinism | PASS |
| 17 Lyapunov | edge | — | 0.009 | 3.415 | 969.0 | determinism | PASS |
| 18 PerpendicularBurningShip | home | std_f64 | 0.011 | 8.791 | 496.4 | 0 px (0.00 %) | PASS |
| 18 PerpendicularBurningShip | edge | std_f64 | 0.036 | 4.274 | 3316.1 | 2072 px (80.94 %) — juge NON convergé (63 % entre 256 et 512 b) | CHAOS |
| 19 Celtic | home | std_f64 | 0.007 | 3.599 | 818.4 | 28 px (1.09 %) — juge NON convergé (1 % entre 256 et 512 b) | CHAOS |
| 19 Celtic | edge | std_f64 | 0.020 | 2.188 | 3646.4 | 1751 px (68.40 %) — juge NON convergé (51 % entre 256 et 512 b) | CHAOS |
| 20 AlphaMandelbrot | home | std_f64 | 0.008 | 4.191 | 749.7 | 0 px (0.00 %) | PASS |
| 20 AlphaMandelbrot | edge | std_f64 | 0.114 | 15.1 | 2950.4 | 0 px (0.00 %) | PASS |
| 21 PickoverStalks | home | std_f64 | 0.007 | 94.491 | 29.7 | 0 px (0.00 %) | PASS |
| 21 PickoverStalks | edge | std_f64 | 0.053 | 16.03 | 1284.5 | 0 px (0.00 %) | PASS |
| 22 Nova | home | std_f64 | 0.008 | 69.752 | 45.2 | 0 px (0.00 %) | PASS |
| 22 Nova | edge | std_f64 | 0.184 | 17.27 | 4155.4 | 0 px (0.00 %) | PASS |
| 23 Multibrot | home | std_f64 | 0.015 | 7.393 | 781.6 | 6 px (0.23 %) — juge NON convergé (0 % entre 256 et 512 b) | CHAOS |
| 23 Multibrot | edge | std_f64 | 0.205 | 27.454 | 2921.9 | 1848 px (72.19 %) — juge NON convergé (15 % entre 256 et 512 b) | CHAOS |
| 24 Nebulabrot | home | — | 0.042 | 0.0 | 140831539.2 | determinism | PASS |
| 24 Nebulabrot | edge | — | 0.143 | 0.001 | 44813926.1 | determinism | PASS |
| 25 BurningShipJulia | home | std_f64 | 0.005 | 416.169 | 4.9 | 0 px (0.00 %) | PASS |
| 25 BurningShipJulia | edge | std_f64 | 0.006 | 96.437 | 24.8 | 0 px (0.00 %) | PASS |
| 26 TricornJulia | home | std_f64 | 0.005 | 347.262 | 5.8 | 0 px (0.00 %) | PASS |
| 26 TricornJulia | edge | std_f64 | 0.006 | 82.324 | 29.5 | 0 px (0.00 %) | PASS |
| 27 CelticJulia | home | std_f64 | 0.006 | 43.408 | 51.1 | 0 px (0.00 %) | PASS |
| 27 CelticJulia | edge | std_f64 | 0.015 | 2.217 | 2620.4 | 0 px (0.00 %) | PASS |
| 28 BuffaloJulia | home | std_f64 | 0.006 | 578.431 | 4.2 | 0 px (0.00 %) | PASS |
| 28 BuffaloJulia | edge | std_f64 | 0.007 | 116.878 | 23.1 | 0 px (0.00 %) | PASS |
| 29 MultibrotJulia | home | std_f64 | 0.009 | 3.255 | 1089.3 | 0 px (0.00 %) | PASS |
| 29 MultibrotJulia | edge | std_f64 | 0.015 | 2.368 | 2419.0 | 0 px (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | home | std_f64 | 0.006 | 207.53 | 12.1 | 0 px (0.00 %) | PASS |
| 30 PerpendicularBurningShipJulia | edge | std_f64 | 0.007 | 21.776 | 134.1 | 0 px (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | home | std_f64 | 0.006 | 1031.056 | 2.2 | 0 px (0.00 %) | PASS |
| 31 AlphaMandelbrotJulia | edge | std_f64 | 0.007 | 148.915 | 17.4 | 0 px (0.00 %) | PASS |
| 32 MandelbrotSin | home | std_f64 | 0.055 | 17.864 | 1209.9 | 0 px (0.00 %) | PASS |
| 32 MandelbrotSin | edge | std_f64 | 0.638 | 83.536 | 2981.4 | 0 px (0.00 %) | PASS |
| 33 AntiBuddhabrot | home | — | 0.093 | 0.0 | 1323315097.6 | determinism | PASS |
| 33 AntiBuddhabrot | edge | — | 0.787 | 0.015 | 20972051.3 | determinism | PASS |

## Profil — où va le temps (sans F3, 1 run par cas)

- **répartition cumulée** : orbit 33.3 % · bla 2.3 % · pixels 29.4 % · post 25.1 % · save 0.0 % · other 9.9 % (sur 10 cas, 4 threads)
- **phase dominante** : other ×6, pixels ×3, orbit ×1
- paths : bytecode_exp, bytecode_f64, bytecode_f64_harmonic_lla, std_f64 · pic RSS max 313 MB

| Cas | path | variantes | wall (s) | orbite % | BLA % | pixels % | post % | save % | autre % | ns/iter | ns/iter·thread | iter/px | esc.dd | fiab. % | RSS (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `test5` | bytecode_f64 | harmonic_lla | 0.028 | 0.0 | 0.0 | 3.6 | 0.0 | 0.0 | 96.4 | 10.172 | 40.690 | 6 |  | 0.00 | 13 |
| `spiral` | std_f64 | — | 0.029 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.700 | — | 251 |  | — | 13 |
| `flake` | bytecode_f64_harmonic_lla | harmonic_lla | 0.049 | 6.1 | 0.0 | 42.6 | 0.0 | 0.0 | 51.3 | 0.042 | 0.166 | 30921 |  | 0.00 | 13 |
| `glitch_test_2` | bytecode_f64_harmonic_lla | harmonic_lla | 0.044 | 2.2 | 0.0 | 38.2 | 0.0 | 0.0 | 59.5 | 0.133 | 0.533 | 7789 |  | 0.00 | 13 |
| `e50` | bytecode_f64 | harmonic_lla | 0.520 | 4.8 | 1.2 | 71.5 | 17.5 | 0.0 | 5.1 | 0.132 | 0.527 | 172456 |  | 0.62 | 21 |
| `e113` | bytecode_f64 | harmonic_lla | 0.080 | 5.0 | 1.3 | 57.5 | 0.0 | 0.0 | 36.2 | 0.123 | 0.494 | 22729 |  | 0.00 | 13 |
| `e401` | bytecode_exp | bla | 0.088 | 12.5 | 6.8 | 40.9 | 6.8 | 0.0 | 33.0 | 0.080 | 0.319 | 27584 |  | 0.07 | 13 |
| `e1000` | bytecode_exp | bla | 0.062 | 17.8 | 3.2 | 32.4 | 0.0 | 0.0 | 46.6 | 0.073 | 0.293 | 16634 |  | 0.00 | 13 |
| `floral_fantasy` | bytecode_f64_harmonic_lla | harmonic_lla | 0.036 | 2.8 | 0.0 | 22.2 | 0.0 | 0.0 | 75.0 | 0.227 | 0.906 | 2156 |  | 0.00 | 13 |
| `dragon` | bytecode_f64 | harmonic_lla | 1.976 | 46.3 | 2.6 | 17.0 | 32.1 | 0.0 | 2.0 | 0.005 | 0.021 | 3921951 |  | 0.70 | 313 |

## Tendance (même machine, 6 derniers scores)

| Date (UTC) | Commit | Tier | geomean/F3 | wins | fractall Σs | auto-ratio | parité ok/équiv | Q P/W/F | fuzz P/W/F | goldens | px % | gaps |
|---|---|---|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 2026-11-19 12:52 | `f932132` | micro | — | 0 | 3.822 | — | —/— | — | — | — | 28.7 | 6 |
| 2026-11-20 00:19 | `d2f0f54` | micro | — | 0 | 4.929 | — | —/— | — | — | — | 37.8 | 1 |
| 2026-11-20 05:53 | `c25f508` | micro | — | 0 | 2.761 | — | —/— | — | — | — | 26.8 | 0 |
| 2026-11-20 07:44 | `abf534e` | micro | — | 0 | 3.199 | — | —/— | — | — | — | 29.3 | 0 |
| 2026-11-20 08:33 | `7ecd1b7` | micro | — | 0 | 2.908 | — | —/— | — | — | — | 28.2 | 0 |
| 2026-12-04 07:41 | `d8f1c58` | micro | — | 0 | 2.891 | — | —/— | — | — | — | 29.4 | 0 |

_`python3 scripts/harness.py trend` pour l'historique complet (`--case <stem>` pour un cas)._

## Leviers (où gagner — temps mesuré, trié)

_Classement de pistes, pas un budget : les scènes n'ont pas toutes la même taille. Un levier n'est pas un défaut — c'est là que le temps va._

| # | s | Source | Cas | Ce qui coûte | Pour l'ouvrir |
|---:|---:|---|---|---|---|
| 1 | 0.92 | profile | `dragon` | orbite de référence GMP (46 % du cas) | séquentielle — TODO G14.3 (`bench_orbit_join`) |
| 2 | 0.79 | types | `33:AntiBuddhabrot:edge` | rendu d'un type sans compte d'itérations (vectoriel, densité, Lyapunov) | `harness.py hotspots` sur la scène : pas de ns/px·it comparable aux types escape-time |
| 3 | 0.64 | types | `32:MandelbrotSin:edge` | rendu `std_f64` — 83.536 ns/pixel·itération·thread (2981.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |
| 4 | 0.64 | profile | `dragon` | correction de fiabilité (0.7019 % de pixels signalés, 32 % du cas) | `harness.py ab --cases dragon --env FRACTALL_RELIABILITY=off,escalate` — TODO G14.1 |
| 5 | 0.40 | truth | `std:elephants_1e7_60000` | rendu de production `std_f64` (256×160) | `FRACTALL_PERTURB_STATS=1` : part du traqueur et de la correction |
| 6 | 0.37 | profile | `e50` | boucle pixel `bytecode_f64` (71 % du cas, 0.5266 ns/iter·thread) | `harness.py hotspots --case e50` |
| 7 | 0.35 | wisdom | `iter:elephants_1e7` | correction de fiabilité du path `std_f64` à N auto = 60000 (43.535 % de pixels signalés, 58 % du rendu) | prix de la correction par pixel — TODO G14.1 |
| 8 | 0.35 | types | `12:MagnetMandelbrot:edge` | rendu `std_f64` — 37.358 ns/pixel·itération·thread (3619.4 it. moy.) | comparer aux autres types du tableau Types : un ns/px·it hors norme = boucle scalaire à porter (lots, raccourci de cycle) |

_… 19 autre(s) dans le history JSON (`harness.py levers`)._

## Gaps (top 10 — sévérité asc, magnitude desc)

_aucun gap détecté 🎉_

---
_Scorecards versionnés : `harness/history/` · baseline : `harness/baseline.json`. Généré par `scripts/harness.py`._
