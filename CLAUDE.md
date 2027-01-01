# CLAUDE.md

> Carte rapide du repo pour reprendre une session sans relire tout le code.
> Référence algorithmique : **Fraktaler-3.1** (`fraktaler-3-3.1/src/`,
> `fraktaler-3-3.1/fraktaler-3-analysis.md`).
> **Boucle d'auto-amélioration** : protocole dans `HARNESS.md`, outil
> `scripts/harness.py`, itération via le skill `/improve`, dernier état dans
> `SCORECARD.md` + `harness/history/`.

## Build & Run

```bash
cargo build --release
cargo run --release --bin fractall-cli -- --type 3 --output out.png
cargo run --release --bin fractall-gui
cargo run --release --bin fractall-quality -- suite
cargo run --release --bin fractall-video -- plan cfg.toml -p proj/   # G12 vidéo
cargo run --release --bin fractall-video-gui   # studio vidéo graphique (G12 j6)
```

Prérequis natifs : GMP / MPFR / MPC (pour `rug`).

## Tests

- **Unit tests** : `cargo test --release --lib`. ⚠️ Cible **lib**
  (`src/lib.rs`) : les binaires ne sont que des enveloppes, les tests des
  modules ne tournent plus en triple sous `--bin`.
  Couvre `perturbation/{bla,delta,series,nonconformal,distance,interior,
  orbit,types,nucleus,mod}`, `jitter` (AA), `lyapunov`, `progressive`,
  `wisdom` (select_algorithm/device, plan), et tout le `bytecode/` (`compile`
  + `compile_hybrid_formula`, `interp{,_gmp}`, `bla_dual`, `delta_form`,
  `pixel_loop{,_exp}`).
- **Golden image tests** (`tests/golden_images.rs`) : 30 cas pixel-exact
  (goldens forcent `--no-gpu` pour déterminisme cross-machine) — paths f64
  standard, perturbation, deep zoom GMP, types non-bytecode, zooms
  intermédiaires (1e10/1e15/1e20, path perturbation par défaut), atom-domain,
  et `mandelbrot_interior_ref_640` (SEUL cas >512², exerce l'escalade dd).
  - Lancer : `cargo test --release --test golden_images`
  - Régénérer : `FRACTALL_UPDATE_GOLDENS=1 cargo test --release --test
    golden_images`. **Toujours** vérifier visuellement les nouveaux PNG.
  - Note : les goldens ER=25 (2026-05-20) ; `mandelbrot_e10/e15/e20` (G6,
    2026-07-12) comblent le trou 1e8→1e50 (revus visuellement, e10 PASS
    pixel-exact vs GMP, e15/e20 bruit de bord dispersé p99=0).
- **Chasse aux pixels faux** (`scripts/hunt_edges.py types|hybrids|planes|fam|deep`) :
  bords tirés au hasard contre le GMP, à lancer après tout changement d'un étage de
  correction ; `--size 320x180 --jobs 1` pour les étages qui n'existent qu'en grand.
- **Deep navigation tests** (`tests/deep_navigation.rs`) : e2e des types
  SPÉCIAUX (Buddhabrot, Nebulabrot, Anti-Buddhabrot, Lyapunov) — navigation
  réelle via `ViewHp` (molette ancrée / pan / sélection / resize) puis rendu par
  `render_request`. Verrouille : canaux complets et finis à toute profondeur,
  déterminisme, **consommation HP** (deux vues aux miroirs f64 identiques mais
  aux chaînes HP différentes doivent rendre différemment — sonde en zone
  Lyapunov CHAOTIQUE, les zones périodiques étant numériquement plates), pan de
  k pixels exact sur le path MPC, et découplage domaine d'échantillonnage ↔ vue
  pour la densité. `cargo test --release --test deep_navigation` (~9 s).
- **QA perturbation vs GMP** (`fractall-quality`) : compare le chemin
  perturbation au rendu GMP pur pixel-par-pixel. Voir §Quality plus bas.

CI : `.github/workflows/ci.yml` (push/PR, ubuntu, gmp/mpfr/mpc), deux jobs, chacun
scindé en deux par `matrix.suite` (une compilation LTO dure 10 à 23 min sur le
runner ; enchaînées, elles dépassaient la limite de 45 min) :
- `test` (natif) — unit + golden + navigation profonde + verrous du harness,
  puis **`harness.py score --tier micro --no-rebuild --gate 1`** (~2 min) :
  les axes intrinsèques truth / wisdom / types rejoués à chaque push,
  scorecard en résumé du job et en artefact. `--gate N` = code de sortie 1 sur
  un gap de sévérité ≤ N **ou** sur un axe de correction demandé qui n'a jugé
  aucun cas (`gaps.gate_failures`, fonction pure verrouillée). ⚠️ Gate 1
  seulement : la vitesse d'un runner partagé n'est pas un gate.
- `test-baseline` (`RUSTFLAGS=-C target-cpu=x86-64`, la cible des releases) —
  unit + goldens, puis goldens avec `FRACTALL_SIMD_DISPATCH=0` (chemin des
  CPU sans FMA). Ce que les utilisateurs exécutent n'était testé nulle part.

⚠️ **Le scorecard versionné ne prouve rien sur `HEAD`** : le 2026-12-04 l'axe
`types` plantait depuis deux jours (lecteur `.fmap` du harness ignorant la
version 2 des densités) derrière un `SCORECARD.md` « aucun gap » vieux de 19
commits. Tout changement de format lu par `scripts/harnesslib` (`.fmap`,
lignes `[FRACTALL]` / `[WISDOM]`) se vérifie par un `score --tier micro`.
Extension du corpus golden à venir (cf. TODO G6).

**Release** : `.github/workflows/release.yml` (tag `v*` ou lancement manuel) →
`dist/` via `.github/scripts/package.sh`. 4 cibles : linux-x86_64-glibc2.27
(conteneur Ubuntu 18.04 — ⚠️ PAS en `container:`, Node 20 des actions exige
glibc ≥ 2.28 ; on checkout sur l'hôte et on `docker run` le build seul),
linux-arm64-pi400 (runner ARM64 natif + conteneur bullseye = glibc 2.31 pour
couvrir Pi OS bullseye ET bookworm, `-C target-cpu=cortex-a72`),
windows-x86_64 (toolchain **GNU + MSYS2** — `gmp-mpfr-sys` compile GMP depuis
les sources et **ne supporte pas MSVC** ; les DLL MinGW sont copiées à côté
des .exe), macos-arm64.

**⚠️ RUSTFLAGS obligatoire par job** : `.cargo/config.toml` est versionné avec
`target-cpu=native` (confort local). Sans surcharge, un job de release compile
pour le CPU du RUNNER — la release v0.8.2 linux-x86_64 embarquait de l'AVX-512
(`vptestmb`) et mourait en **SIGILL** au démarrage sur tout CPU sans AVX-512.
Chaque job pose donc `RUSTFLAGS` (`x86-64` sur x86_64 — la baseline, comme
`ci.yml` —, `apple-m1` sur macOS,
`cortex-a72` sur Pi 400) — la variable d'env écrase `build.rustflags`.

**AppImage x86_64** (`packaging/linux/`, calqué sur POM1) : produite par le
MÊME job bionic que le tar.gz (`build_appimage.sh`, appelé avec
`FRACTALL_APPIMAGE_SKIP_BUILD=1`), car la glibc de la machine de build est le
plancher de compatibilité et linuxdeploy doit résoudre contre le rootfs 18.04.
`AppRun` dispatche GUI/CLI/quality (nom d'invocation `ARGV0`, puis 1er
argument, défaut GUI) ; l'icône est un **rendu frais de `fractall-cli`** (pas
d'asset versionné ; override `FRACTALL_APPIMAGE_ICON` quand l'hôte ne peut pas
exécuter le binaire produit). `usr/lib` reste VIDE et c'est normal : les
binaires ne listent que la glibc en `NEEDED`, winit/wgpu chargent
X11/xkbcommon/Wayland/GL par `dlopen` depuis le système.

## Harness d'auto-amélioration (HARNESS.md)

Axes **contre Fraktaler-3** (exigent F3 + numpy/OpenEXR) : **vitesse-ratio**
(wall-clock head-to-head, geomean des ratios), **parité** (`compare_f3.py`,
EXR N0/NF). Axes **intrinsèques** (tournent partout, dont CI/conteneur) :
**vitesse auto-relative** (temps fractall par cas vs baseline même machine),
**qualité** (`fractall-quality` vs ground truth GMP + goldens), **fuzz**
(sondes pert-vs-GMP), **truth** (rendu de PRODUCTION vs tier dd sur les cas
du corpus — le seul axe qui juge la sortie par défaut là où elle est
réellement utilisée ; a manqué jusqu'au 2026-11-06), **precision** (juge orbite à précision ×4 — seul axe
qui voit une précision d'orbite insuffisante : le juge GMP de quality partage
la formule du moteur), **profil** (où va le temps : path exécuté + ventilation
orbite/pixels/post/sauvegarde + ns/iter + % fiabilité), **bench** (iters/s par
technique via `--wisdom-bench` isolé).
**wisdom** (2026-11-19 — juge les DÉCISIONS automatiques : regret du plan
`auto` contre chaque plan forcé à sortie équivalente, adjudication GMP
automatique quand l'alternative rapide rend autre chose, et justesse du
plafond choisi par la sonde d'itérations contre le rendu à 4N), **types**
(les 33 types : vue d'accueil + vue de bord ×4096 figées dans
`harness/type-scenes.json`, vitesse en ns/pixel·itération et juge GMP **par
pixel** : quand 256 b ≠ 512 b sur la scène, sa précision DOUBLE jusqu'à
l'accord ; à défaut, seuls sont jugés les pixels où les juges s'accordent sur un
compte FINI ; `CHAOS` = moins de 5 % de pixels décidés).
⚠️ Jusqu'au 2026-12-04 un juge non convergé sur la scène ENTIÈRE valait
`CHAOS` et ne produisait aucun gap : 11 scènes cachaient ainsi des défauts
décidables — Multibrot bord (juge convergé dès 512 b sur 85 % de la scène,
production fausse sur 74 % des pixels décidés), Buffalo et Burning Ship à
l'ACCUEIL (1,3 % de pixels décidés faux à 5000 it.). Les FAIL assumés
(suivi en opt-in, budget dépassé, type sans suivi) vivent dans
`harness/types-known.json` avec un plafond : listés en sévérité 4 dessous,
gap de correction au-delà — le gate CI attrape la régression sans que le
défaut soit masqué. ⚠️ Un accord des juges AU PLAFOND ne décide rien (orbite
chaotique bornée qui fuit) : ces pixels sont comptés à part (« fuites »). Cycle d'A/B léger : `score --tier micro` (128², axes
speed/truth/wisdom/types/profile). Sans gap, la
liste de travail est la section **Leviers** du scorecard (`harness.py
levers` : temps mesuré trié par ce qui le consomme).

```bash
python3 scripts/harness.py doctor                # prérequis + axes mesurables ICI
python3 scripts/harness.py score --tier micro    # cycle d'A/B léger (128², axes essentiels, tous types)
python3 scripts/harness.py score --tier quick    # référence avant commit (~10 cas, 256²)
python3 scripts/harness.py score --tier standard # 3 runs médiane, avant commit perf
python3 scripts/harness.py trend --case e50      # évolution d'un cas (temps, ns/iter, path)
python3 scripts/harness.py ab --cases e50 --env FRACTALL_RELIABILITY=off,escalate  # A/B isolé (G14)
python3 scripts/harness.py hotspots --case e1000 --size 1200  # profil ÉCHANTILLONNÉ : quelles fonctions (binaire symbolisé)
python3 scripts/harness.py levers                # où gagner : temps mesuré, trié (même sans gap)
python3 scripts/harness.py wisdom-optimality --only algorithm  # axe wisdom seul (harmonic|algorithm|iter)
python3 scripts/harness.py baseline              # fige la référence de CETTE machine (harness/baselines/)
python3 scripts/test_harness_guard.py            # verrous du harness (CI)
```

Sorties : `harness/history/<date>-<sha>.json` (mémoire longue, versionnée),
`SCORECARD.md` (dernier score + profil + gaps triés), artefacts lourds dans
`bench/` (gitignoré). Baseline **par machine** (`harness/baselines/<slug>.json`,
repli `baseline.json`). Binaire F3 : auto-détection
(`fraktaler-3-3.1/fraktaler-3-3.1.linux` Linux, `.macos` sinon, filtrée par
format ELF/Mach-O, override `F3_BIN`) — sans F3 le reste tourne. Code :
`scripts/harnesslib/` (fichiers < 800 lignes ; `harness.py` = enveloppe).
Priorités de gap : correction > robustesse > vitesse > qualité. Détail,
invariants et checklist machine neuve : `HARNESS.md` ; plan des optimisations
à venir : `TODO.md` G14.

## Architecture

```
src/
├── main.rs              # CLI fractall-cli (clap)
├── main_gui.rs          # GUI fractall-gui (egui/eframe)
├── main_quality.rs      # QA fractall-quality (clap subcommands)
├── main_video.rs        # fractall-video (G12) : plan / render / assemble
├── main_video_gui.rs    # fractall-video-gui : studio vidéo graphique (G12 j6)
├── video_gui/           # Studio vidéo eframe SÉPARÉ du générateur (gui/ intact)
│   ├── mod.rs              # VideoStudioApp : preview navigable + panneau + jobs
│   ├── nav.rs              # zoom ancré / pan HP purs (règle -log2(span)+96)
│   └── job.rs              # worker plan→render→assemble, manifest en mémoire
├── video/               # Pipeline vidéo zoom (G12, archi DeepDrill)
│   ├── mod.rs              # Manifest TOML, keyframes ×2 (spans GMP exacts), render résumable
│   ├── assemble.rs         # interpolation trilinear 2-keyframes + ffmpeg stdin / frames PNG
│   ├── spline.rs           # valeurs dynamiques (cubique monotone Fritsch-Carlson)
│   └── lighting.rs         # éclairage Lambert normal-map écran (« spatial images »)
├── fractal/
│   ├── mod.rs           # exports + default_params_for_type()
│   ├── types.rs         # FractalType, FractalParams, AlgorithmMode, …
│   ├── definitions.rs   # constantes par type + LyapunovPreset
│   ├── iterations.rs    # escape-time f64 + dispatch bytecode unifié
│   ├── cycle.rs         # raccourci des cycles EXACTS (points intérieurs, boucles scalaires)
│   ├── vsin.rs          # sin/cos/sinh/cosh f64 sans branchement, 1 ou 8 voies (types Sin)
│   ├── jitter.rs        # AA : radical_inverse + triangle + burtle_hash décorr. par pixel (port F3)
│   ├── work.rs          # budget de travail des corrections à précision croissante
│   ├── xaos.rs          # G10.4 réutilisation pixels inter-frame (XaoS)
│   ├── gmp.rs           # précision arbitraire (rug / mpc)
│   ├── lyapunov.rs      # Lyapunov exponent
│   ├── buddhabrot.rs    # Buddhabrot / Nebulabrot / Anti-Buddhabrot (specs
│   │                    #   d'orbite + colorisation ; échantillonnage → density.rs)
│   ├── density.rs       # Échantillonneur densité : uniforme + Metropolis-Hastings
│   │                    #   (⚠️ `c` tirés sur le domaine CANONIQUE, jamais la vue)
│   ├── vectorial.rs     # Von Koch, Dragon
│   ├── orbit_traps.rs   # Point, Line, Cross, Circle
│   ├── bytecode/        # Moteur unifié Fraktaler-3 (P3.1, défaut)
│   │   ├── mod.rs          # Op, Phase, Formula
│   │   ├── compile.rs      # compile_formula + compile_hybrid_formula + formula_for_params (G4)
│   │   ├── interp.rs       # iterate_bytecode_f64 (scalaire, référence)
│   │   ├── interp_batch.rs # idem PAR LOTS, 8 voies entrelacées (path std, défaut)
│   │   ├── interp_gmp.rs   # interpréteur GMP pour orbite référence
│   │   ├── delta_form.rs   # DeltaState f64 + DeltaStateExp ComplexExp
│   │   ├── direct_dd.rs    # itération directe double-double tracée (étage f64 → GMP, Julia/Tricorn)
│   │   ├── direct_fixed.rs # étages directs en VIRGULE FIXE (224 / 476 / 980 b, 8 voies entières)
│   │   ├── trapping.rs     # preuve qu'une orbite chaotique est BORNÉE (pliages) : le compte est le plafond
│   │   ├── direct_simd.rs  # étages directs dd/qd VECTORISÉS (8 pixels de front, sans branchement)
│   │   ├── bla_dual.rs     # BLA mat2 unifié via dual-numbers
│   │   ├── pixel_loop.rs   # BLA + delta-form + rebasing F3 (f64)
│   │   ├── pixel_loop_exp.rs # idem ComplexExp (tier exp, boucle FloatExp de référence)
│   │   ├── pixel_loop_exp_family.rs # tier exp hors Mandelbrot (Julia, BS, Tricorn, hybrides)
│   │   ├── pixel_loop_scaled.rs # tier exp en « double mis à l'échelle » (défaut)
│   │   ├── pixel_loop_dd.rs # tier double-double ~106b (float128-like), opt-in
│   │   ├── pixel_loop_dd_lanes.rs # tier dd en voies : 8 pixels de front (correction ET frame dd)
│   │   ├── pixel_loop_qd.rs # tier quad-double ~212b : pixels au-delà du dd, avant le GMP
│   │   ├── bla_dd.rs       # table BLA à coefficients dd (skip sans perte 106b)
│   │   ├── bla_quad.rs     # sauts du SECOND ORDRE (f64, dd, td, qd), défaut
│   │   ├── bla_series.rs   # composition de deux sauts à l'ordre 5, termes abandonnés majorés
│   │   ├── bla_quad_exp.rs # idem, coefficients à exposant étendu (> 1e280)
│   │   ├── interior.rs     # preuve par blocs qu'un pavé de pixels est intérieur
│   │   ├── pixel_loop_lanes{,_exp}.rs # perturbation Mandelbrot f64 : 8 pixels de front
│   │   ├── pixel_loop_dd_lanes_deep.rs # tier dd en voies au-delà de 1e280
│   │   ├── pixel_loop_dd_rounds.rs # tours AVX2 du tier dd, à toute profondeur
│   │   └── pixel_loop_qd_deep.rs # tier qd au-delà de 1e250
│   └── perturbation/    # Path GMP + ponts vers bytecode
│       ├── mod.rs          # render_perturbation_cancellable_with_reuse
│       ├── types.rs        # ComplexExp, FloatExp (mantisse + exposant)
│       ├── orbit.rs        # ReferenceOrbit{,Cache}, HybridBlaReferences
│       ├── orbit_par.rs    # itération GMP de l'orbite sur trois cœurs (bit-identique)
│       ├── orbit_descent.rs # précision descendante de l'orbite de référence
│       ├── lone_pixel.rs   # 1 à 3 pixels au-delà du qd : orbite directe tracée sur trois cœurs
│       ├── qd.rs           # arithmétique quad-double (QD « sloppy », ~210 b mesurés)
│       ├── orbit_qd.rs     # orbite qd rejouée depuis les points de contrôle GMP
│       ├── bounded.rs      # premier étage de la correction directe : pixels prouvés bornés (`trapping`)
│       ├── interior_blocks.rs # preuves d'intérieur en vue profonde
│       ├── long_stages.rs  # étages directs longs (476 → 6 972 b, puis GMP tracé)
│       ├── circle.rs       # vue profonde traversée par le cercle d'évasion, tranchée par l'orbite du centre
│       ├── correct_qd.rs   # étage qd de l'escalade (dc en GMP exact, plafond)
│       ├── nucleus.rs      # Atom-domain period + Newton (port F3)
│       ├── bla.rs          # BlaTable conformal (path GMP deep zoom)
│       ├── nonconformal.rs # BLA matriciel (path GMP)
│       ├── delta.rs        # iterate_pixel{,_gmp}
│       ├── series.rs       # Taylor series approximation
├── render/
│   ├── escape_time.rs    # dispatcher unique CLI↔GUI (sélection algo)
│   ├── std_reliability.rs # suivi + correction des pixels non fiables du path f64 standard
│   ├── scalar_reliability.rs # idem pour les boucles SCALAIRES hors bytecode (Barnsley, Alpha, Mandelbulb, Magnet, Sin : f64 tracé → dd → GMP)
│   ├── scalar_batch*.rs  # phase f64 de ces boucles PAR LOTS (8 pixels de front, bit-identique, tracée)
│   ├── scalar_phoenix*.rs # Phoenix : borne ellipsoïdale, étage dd scalaire puis en voies
│   ├── scalar_lanes*.rs  # étages dd/td/qd en voies vectorielles (nombres, pas, pilote)
│   ├── scalar_newton.rs  # Newton et Nova f64 tracés (borne, sorties pôle / convergence)
│   ├── barnsley_jumps.rs # Barnsley par sauts exacts (carte affine par morceaux)
│   ├── gmp_converge.rs   # dernier recours : GMP à précision croissante
│   ├── scalar_pickover.rs # Pickover suivi
│   ├── scalar_qd.rs      # étage quad-double scalaire et arrondi du point en GMP
│   ├── dd_trig.rs        # sin/cos/exp en double-double (étage dd du sinus)
│   ├── channels.rs / channel_replay.rs # canaux distance et pièges d'orbite, par rejeu après le rendu
│   └── tiles.rs          # G10.5 file de tuiles priorité-centre + sink streaming
├── gpu/                  # wgpu Vulkan/Metal/DX12
│   ├── mod.rs              # GpuRenderer + pipeline bytecode
│   ├── *_f32.wgsl          # paths legacy par type
│   ├── perturbation.wgsl   # kernel perturbation F3-strict f64 (SHADER_F64)
│   └── bytecode_kernel.wgsl # runtime bytecode unifié (P3.1)
├── gui/                  # FractallApp (egui)
├── color/                # 27 palettes + RGB/HSB/LCH + 15 modes
├── io/png.rs             # save/load avec métadonnées JSON
├── io/fmap.rs            # format map .fmap (G12) : canaux bruts compressés zlib
└── quality/              # fractall-quality QA suite
```

## Densité : Buddhabrot / Nebulabrot / Anti-Buddhabrot (`fractal/density.rs`)

Ces trois types n'évaluent pas un pixel : ils tirent des paramètres `c` sur le
**domaine canonique** du plan des paramètres (centre `(-0.5, 0)`, span `4×3` —
la vue par défaut), itèrent l'orbite, et projettent les points visités dans la
fenêtre. ⚠️ **La fenêtre ne définit JAMAIS où l'on échantillonne** : tirer les
`c` dans la vue (bug fermé le 2026-08-25) rendait tout zoom noir et remplissait
n'importe quelle fenêtre lointaine d'une nappe uniforme.

Deux régimes, choisis par `density::uses_metropolis` (seuil : vue < ¼ du
domaine) :

- **uniforme** — historique, non biaisé, trivialement parallèle. La fraction des
  orbites qui atteignent la fenêtre décroît comme sa SURFACE : vide dès ~×1000.
- **Metropolis-Hastings** (Boswell) — chaînes de Markov ciblant la
  CONTRIBUTION à la fenêtre. Nourrit la fenêtre à toute profondeur (vérifié
  jusqu'à ×1e8 et sur le path MPC au-delà de 1e16).

Invariants du régime MH, tous payés par un bug mesuré :
- **poids `1/f`** à la projection (`f` = points de l'orbite dans la fenêtre) :
  la chaîne échantillonne `∝ f`, sans ce poids l'image vaudrait `f·D` ;
- **noyau de mutation figé pendant la mesure** : une adaptation au taux
  d'acceptation égalise le pas DANS la fenêtre, donc annule le jacobien
  `dz/dc` — c'est-à-dire la densité elle-même (corrélation tombée à 0,06) ;
- **fenêtres d'amorçage concentriques** sur la vue et emboîtées : une
  interpolation qui déplace aussi le centre translate la fenêtre de dizaines de
  largeurs à la fin, la population s'éteint ;
- **ré-échantillonnage** des chaînes mortes à chaque barrière d'étape (~25 %
  d'attrition par octave, sinon zéro survivant en dix étapes) ;
- **cible = nombre de touches** + terme de proximité minuscule (un noyau de
  proximité de plein poids attire les orbites qui FRÔLENT la fenêtre) ;
- accumulation en **virgule fixe** (`AtomicU64`) : déterminisme indépendant des
  threads.

**Cycles exacts comptés, pas itérés (2026-12-25)** — l'Anti-Buddhabrot dépose
des orbites prisonnières, presque toutes attirées par un cycle exact : le tirage
uniforme n'itère que jusqu'à la première répétition et dépose chaque point du
cycle avec son nombre de tours (`Trace::missing`, `splat_trace`). Avec un lot
dont la taille suit la durée (`pace`, 50 à 200 ms : chaque lot fusionne une
image entière) et les 192 cases de diagnostic cumulées par orbite : accueil
720p 5,9 → 0,6 s, Buddhabrot 0,38 → 0,23, Nebulabrot 0,85 → 0,47. Metropolis :
mêmes cycles comptés, orbite d'un état déposée UNE fois avec le nombre de pas
passés dessus (`deposit`), score par voies — Anti-Buddhabrot ×6 10,3 → 2,1 s,
Nebulabrot ×8 4,7 → 1,7. ⚠️ Le score est une somme d'ENTIERS (portés par des
f64) : une somme flottante dépendrait de l'ordre, et compter un cycle ne
vaudrait plus l'itérer (verrou `repeated_cycles_deposit_like_full_orbits`).

Verrous : `metropolis_estimates_the_same_field_as_uniform_sampling`
(corrélation > 0,85 contre un tirage uniforme à gros budget),
`metropolis_feeds_a_window_that_starves_uniform_sampling`, et
`zooming_density_types_keeps_structure` (e2e, ×10 → ×1e8).
Diagnostics : `FRACTALL_MH_DEBUG=1` (survie des chaînes par étape),
`FRACTALL_DENSITY_SAMPLING=uniform|metropolis` (forçage du régime),
`regimes_diagnostic` et `density_fill_by_zoom_diagnostic` (tests `--ignored`).

⚠️ La compression logarithmique d'affichage est **invariante d'échelle**
(rapport à un quantile haut, pas à la valeur brute) : sans quoi le contraste
dépendrait du budget d'échantillons — donc de la résolution — et du régime.

## Vidéo & maps (G12, 2026-08-11)

**Format `.fmap`** (`io/fmap.rs`) : sidecar calcul/rendu — canaux bruts du
dispatcher (iterations u32, zs 2×f64, distances f64 opt.) compressés zlib +
JSON `FractalParams` (HP incluses). Round-trip **bit-identique** (verrou ;
a nécessité serde_json `float_roundtrip` — sans la feature le parsing f64
perd le dernier ulp). CLI : `--output-map out.fmap` (avec le PNG) et
`--from-map out.fmap` (recolorisation SANS recalcul ; `--palette`/
`--color-repeat`/`--outcoloring` sont devenus des overrides optionnels pour
distinguer « explicite » du défaut).

**`fractall-video`** (binaire-enveloppe, logique `src/video/`) :
- `plan cfg.toml -p proj/` → `manifest.toml` (keyframes = ceil(log2(zoom)),
  centre fixe, spans 4/2^k **exacts** — sérialisés en expansion décimale
  COMPLÈTE, `Display` rug tronque à ~prec·log10(2) chiffres) ;
- `render proj/` → keyframes `.fmap` séquentielles via le dispatcher unique
  (`cache/xaos/tiles=None` ; pas de réutilisation d'orbite inter-échelle,
  cf. régime atom-domain). Reprise = skip par empreinte **couleur-blind**
  (changer la palette du manifest n'invalide pas les maps). ⚠️ Le canal
  `orbits` n'est PAS persisté : `assemble::video_outcoloring` REFUSE
  OrbitTraps/Wings au plan et à l'assemblage (sinon Smooth silencieux) ;
- `assemble proj/ -o out.mp4 | --frames-dir d/` → blend trilinear DeepDrill
  (curr à 1/z, next fenêtre `2·coord−0.5`, poids `z−1`), bilinéaire CPU+rayon
  (clamp-to-edge AVANT floor), ffmpeg stdin rawvideo. AA vidéo = keyframes
  supersamplées (`image.supersample`). Verrous : frame à z=1 == keyframe
  colorisée pixel-exacte, continuité au raccord, déterminisme.

**Studio graphique `fractall-video-gui`** (G12 jalon 6, 2026-08-11) :
application eframe DÉDIÉE (le générateur `gui/` n'est pas touché). Preview
navigable (molette = zoom ancré, glisser = pan, helpers HP purs
`video_gui/nav.rs`) via le dispatcher unique (2 passes ¼→pleine, cancel par
Arc neuf, cache d'orbite inter-passes) ; drag-and-drop d'un PNG fractall ou
d'un `.fmap` = adoption de la cible ; le manifest est construit EN MÉMOIRE
(`job::build_manifest` → `video::plan_from_manifest`), zéro fichier édité.
Boutons « Générer » (reprise auto) et « Ré-assembler » (recolorer/re-timer
sans recalcul ; cible = `location` du manifest SUR DISQUE, pas la vue —
inspecter une keyframe par clic ne re-planifie pas ; `job::check_assemble_only`
refuse AVANT toute écriture un nombre de keyframes ≠ ou une empreinte
keyframe 0 ≠ → renvoi vers Générer).
Hooks lib : `render_project_with_progress` / `assemble_project_with_progress`
(`&mut dyn FnMut(événement)`, cancel `Arc<AtomicBool>`, annulation = outcome
`Cancelled` PAS une erreur ; ffmpeg tué + .mp4 partiel supprimé) — les
anciennes signatures restent des enveloppes à sortie console identique.
⚠️ dimensions vidéo forcées PAIRES (`even_dims`, x264 yuv420p échoue sinon —
plancher 16 : demander 16×12 donne 16×16, piège des tests).

**Timeline studio (G13, 2026-08-13)** — panneau bas de `fractall-video-gui`,
logique pure dans `video_gui/timeline.rs`, workers dans `job.rs` :
- **Miniatures des keyframes** : cellule par keyframe 0..=n, remplies au fil
  du rendu (msg `VideoJobMsg::Thumb` = canaux BRUTS sous-échantillonnés
  nearest-centre, `thumb_channels` — l'UI colorise, donc changement de
  palette = recolorisation in-memory SANS relire les `.fmap`). Provisoires au
  lancement : keyframe 0 = mini-rendu vue pleine (itérations plafonnées
  5000, caché par type), keyframe n = copie réduite de la preview (gatée
  `view_is_project_target`). Reprise/adoption : `spawn_thumb_scan` repeuple
  depuis les maps existantes. Clic sur une miniature = la preview saute à
  cette profondeur (`span_at_keyframe`, centre du projet).
- **Ordre de rendu DICHOTOMIQUE** (`video::RenderOrder::Bisection`,
  `bisection_order` : 0, n, milieux récursifs) : la timeline se peuple à
  toutes les profondeurs tôt — sûr car keyframes indépendantes + reprise par
  empreinte (verrou `bisection_render_produces_same_maps_as_sequential`).
  CLI inchangé (`render_project_with_progress` = enveloppe Sequential).
- **Courbe de vitesse par zone** (`SpeedCurve`) : points (position keyframe,
  multiplicateur ×1/8..×8 log) édités sur la bande au-dessus des miniatures
  (double-clic = ajouter, glisser = déplacer, clic droit = supprimer),
  interpolation linéaire, compilés par `compile()` en spline temporelle
  `video.velocity` (intégration trapèze `t(p)=∫dp/v(p)` + nœud de garde
  +0.5 s pour que l'intégrateur point-milieu atteigne p=n). ⚠️ Courbe
  plate → constante Display EXACTE (verrou bit-identique). La vitesse
  n'étant consommée qu'à l'ASSEMBLAGE, éditer la courbe = « Ré-assembler »
  seulement (verrou : fingerprints de maps insensibles à la vitesse).
- **Scrubbing** : glisser sur la règle = frame vidéo interpolée dans la zone
  centrale par `spawn_scrub_worker` (MÊME code que l'assembleur :
  `colorize_keyframe` + `interpolate_frame`, cache LRU 4 keyframes
  colorisées, debounce par drain du canal ; verrou : p entier == keyframe
  colorisée pixel-exacte). Respawn du worker par empreinte
  (dossier/couleurs/génération). Toute interaction de navigation sort du
  mode scrub.
- **ETA pondérée** : régression linéaire `secondes = a + b·k` sur les durées
  mesurées (`eta_seconds`) — les keyframes profondes coûtent plus cher
  qu'une moyenne naïve ne le prédit.
- **Bandeau de divergence** : centre de la vue ≠ projet sur disque → warning
  (le zoom n'est PAS comparé : inspecter une keyframe via clic est légitime).

**Dynamiques** (`video/spline.rs`) : `video.velocity` et `[dynamics]
palette_offset` acceptent `"t/v,t/v,…"` (temps `M:S` ou s), cubique monotone ;
spline plate == constante **bit-identique** (`as_constant`). Le champ
`FractalParams::color_offset` (défaut 0.0 = `+0.0` bit-exact, goldens verts)
décale la palette en unités de cycle. **Lighting** (`video/lighting.rs`,
`[lighting] enable/alpha/beta`) : Lambert sur normale ÉCRAN (différences
finies du champ smooth-iteration) — PAS de canal dz (aurait touché toutes les
boucles pixel ; si un jour dz est exporté, brancher ici).

## Dépendances principales

| Crate | Version | Rôle |
|-------|---------|------|
| clap | 4.6 | CLI parsing (derive) |
| image | 0.25 | PNG support |
| num-complex | 0.4 | Arithmétique complexe |
| rayon | 1.12 | Parallélisme multi-thread |
| eframe / egui | 0.37 | GUI (wrapper egui, backend wgpu) |
| wgpu | 30.0 | GPU (Vulkan/Metal/DX12) |
| pollster | 1.0 | Runtime async GPU |
| bytemuck | 1.15 | Sérialisation buffers GPU |
| rug | 1.30 | Précision arbitraire (GMP/MPFR/MPC) |
| serde / serde_json | 1.0 | Métadonnées PNG |
| png | 0.18 | Accès chunks PNG bas niveau |
| toml | 1.2 | Loader paramètres (`toml/`) |
| naga (dev) | 30.0 | Validation WGSL en tests |

## Système de coordonnées

`center + span` (pas `xmin/xmax/ymin/ymax`) :

⚠️ Les réglages de `FractalParams` sont regroupés en sous-structures
(`params.perturbation.*` BLA/série/bornes, `params.color.*` palette et mode
extérieur, `params.sampling.*` jitter et état AA transitoire, `params.formula.*`
Multibrot/hybrides/opcodes/Lyapunov, `params.channels.*`
distance/intérieur/orbit traps, `params.engine.*` mode d'algorithme, bytecode,
tier dd, nucleus, GMP + précision — ce que lit `wisdom::plan`). Elles sont
**sérialisées à plat** (`#[serde(flatten)]`, noms de champs conservés) : les
PNG, `.fmap` et TOML antérieurs se relisent à l'identique — ne jamais renommer
un champ ni retirer le `flatten` sans casser cette compatibilité (verrous
`grouped_params_serialize_flat`, `legacy_png_populates_grouped_params`,
`params_serialization_surface_is_exhaustive` = liste EXACTE des 49 clés,
`params_round_trip_preserves_every_field` = toutes valeurs non-défaut, détecte
une collision de clés entre deux groupes `flatten`).

⚠️ **Raisonner par GROUPE, jamais par liste de champs** : tout site qui
énumère à la main les champs d'un groupe finit par en oublier un.
`params_for_type_keeping_preferences` (changement de type GUI : le type définit
formule/géométrie, l'utilisateur garde couleur/échantillonnage/moteur/
perturbation/canaux) et `video::map_fingerprint` (neutralise `params.color`
ENTIER, sinon un futur réglage de couleur invaliderait des heures de
keyframes) sont écrits ainsi et verrouillés par comparaison sérialisée du
groupe.

```rust
pub struct FractalParams {
    pub center_x: f64,           // f64 GPU/CPU standard
    pub center_y: f64,
    pub span_x: f64,
    pub span_y: f64,
    pub center_x_hp: Option<String>,  // HP GMP pour zooms > 10^15
    pub center_y_hp: Option<String>,
    pub span_x_hp: Option<String>,
    pub span_y_hp: Option<String>,
    pub rotation: f64,            // degrés, R = mat2(cos,-sin,sin,cos)
    pub find_nucleus: bool,       // opt-in Mandelbrot only
    pub transform_k: Option<[f64; 4]>, // mat2 row-major (F3 param.transform)
    // …
}
```

`transform_matrix()` est le point d'entrée pour le mapping pixel→c : K si
`transform_k` est `Some` (et fini), sinon retombe sur `rotation_matrix()`.
Drop-in compatible — quasi-tous les callsites consomment un tuple
`(m00, m01, m10, m11)` ou `None`.

Helpers HP-aware (`perturbation/mod.rs`) :
- `effective_spans_fexp(params)` → `(FloatExp, FloatExp)` survie f64
  underflow (zoom > 1e308).
- `effective_pixel_size(params)` → utilisé par les dispatchers de path.

## Métadonnées PNG

Chunk `tEXt` clé `fractall-params` = JSON sérialisé de `FractalParams`
(coordonnées HP incluses). API : `save_png_with_metadata()` /
`load_png_metadata()`. **Drag-and-drop** GUI restaure l'état exact.

**Chunk `iTXt` `fractall-command`** (2026-11-19, `io::png::COMMAND_KEY`,
lecture `load_png_command`) : commande `fractall-cli` CANONIQUE qui re-rend
l'image, lisible par `exiftool`. Reconstruite depuis les paramètres par
`gui::cli_command::build_cli_command` (générateur du bouton « 📋 CLI »),
⚠️ JAMAIS depuis `std::env::args()` (proposition d'origine d'un
utilisateur) : faux pour une sauvegarde GUI, non reproductible avec
`--iterations auto`/`--toml`/`--from-png`, guillemets perdus, chemins de la
machine dans chaque image partagée. Purement informatif : la source de vérité
reste `fractall-params`. Deux règles payées par des pixels faux :
(1) `CliExtras::exact_center = true` côté PNG — le centre arrondi à la
résolution pixel du bouton GUI déplace la référence de perturbation (9 pixels
sur 230 400 à 5e13, 0 avec le centre exact) ; (2) `--zoom` impose des pixels
carrés, donc il est OMIS pour le cadrage par défaut d'un type rendu à un autre
rapport d'aspect (Julia 320×200 : 62 550 pixels différents sinon), et une vue
non carrée autre que le défaut est listée dans `unexpressed`. `aa_samples`
(non persisté) passe par `save_png_rgb_with_metadata_aa`. Verrous
`saved_png_embeds_canonical_command`, `non_square_default_view_omits_zoom`.

## Dispatch rendu (`render/escape_time.rs`)

### ⚠️ Chemin de rendu UNIQUE CLI ↔ GUI (invariant)

**Le CLI et la GUI DOIVENT suivre exactement le même chemin de rendu CPU.**
Il existe **un seul dispatcher** : `render_escape_time_cancellable_with_reuse(
params, cancel, reuse, orbit_cache, xaos, tiles)`. Toute la sélection
type→algorithme (perturbation / GMP / f64 / spéciaux) et l'appel des renderers
vivent là. `xaos` (G10.4) et `tiles` (G10.5) sont les options GUI de
réutilisation inter-frame et de scheduling par tuiles — `None` partout ailleurs.

- **CLI** (`main.rs`) → `render_escape_time(params)` = thin wrapper sur le
  dispatcher (no cancel, no reuse, `&mut None` cache).
- **GUI** (`gui/app.rs`, chaque passe progressive + HQ + AA) → appelle le MÊME
  dispatcher. `orbit_cache: &mut Option<Arc<ReferenceOrbitCache>>` est threadé
  in/out pour réutiliser l'orbite référence entre passes (perturbation only).
- **`fractall-quality`** → idem (`&mut None`).

Le path perturbation passe par `render_perturbation_with_cache` (cœur commun) ;
le cache est géré DANS le dispatcher, pas par un appel parallèle côté GUI.

**Sortie TYPÉE `RenderOutput`** (G5, 2026-08-24, `render/output.rs`) : le
dispatcher renvoie une struct à champs nommés `{iterations, zs, orbits,
distances}` — plus de tuple dont on jette un canal sans s'en rendre compte.
Sémantique : canal non produit = Vec **VIDE** ; canal produit = width×height
entrées (verrou `channels_absent_unless_produced`). `orbits` : path f64 si
`enable_orbit_traps` ; `distances` : paths f64/perturbation si
`enable_distance_estimation` ; GMP/GPU/spéciaux : aucun.

**Ne JAMAIS** réintroduire une logique de dispatch dans `gui/app.rs` ou
dupliquer `render_escape_time*` : une divergence GUI/CLI = bug.

**Dispatch GPU UNIFIÉ** (2026-05-21) : `GpuRenderer::render_dispatch(params,
cancel, reuse, orbit_cache) -> Option<GpuDispatchResult>` (`gpu/mod.rs`) est le
point d'entrée unique partagé par le CLI (`main.rs`) et le thread GUI. Il calcule
`use_perturbation` (algorithm_mode + plane_transform), dispatche par type
(perturbation Mandelbrot/Julia/BurningShip, sinon shader f32), thread l'orbite
référence, et renvoie `None` quand le GPU ne peut pas → le caller fait le
fallback CPU via le dispatcher unique. **Ne plus dupliquer ce choix dans
`main.rs`/`gui/app.rs`.**

**Auto-device (G9.5)** : `wisdom::select_device(params, gpu_available) ->
Device` (`fractal/wisdom.rs`) arbitre CPU/GPU par débit benché machine
(`fractall-cli --wisdom-bench` → `~/.config/fractall/wisdom.toml`, clés dont
`gpu_perturb_f64`) SOUS garde-fou correction : GPU routé UNIQUEMENT dans la
plage deep both-perturbation (les deux devices font de la perturbation, ~1e12
à 4e37) ; JAMAIS sur les shaders std f32 (24 b = faux). Arbitrage final
`arbitrate_device` : GPU si `gpu_thr > cpu_thr · GPU_SPEED_MARGIN` (les deux
benchés). **`wisdom::gpu_lacks_features(params)`** (2026-08-23) gate
`select_device` ET `render_dispatch` : `GpuDispatchResult` n'a ni
`distances` ni `orbits` et le kernel est f64 pur → modes Distance*/
OrbitTraps/Wings, `enable_distance_estimation/orbit_traps`, `use_dd_tier`
⇒ jamais GPU (sinon Smooth silencieux / dd ignoré). Sur GPU grand public (f64 1:64) l'auto reste CPU. Consommé par
`main.rs` (`use_gpu`), `gui/app.rs` (menu « Tech: 🔄 Auto »), CLI overrides
`--gpu`/`--no-gpu`. Goldens forcent `--no-gpu`.

```
AlgorithmMode::Auto :
  - Spéciaux : VonKoch/Dragon → vectoriel ; Buddha* → densité ;
               Lyapunov → exposant ; Mandelbulb → 3D
  - Escape-time (bytecode) :
      famille perturbation (`wisdom::perturbation_family` : Mandelbrot, Julia,
        BS, Tricorn) :
        should_use_perturbation() (zoom > ~1e13) → perturbation + BLA
        should_use_gmp_reference() (zoom > 1e16) → GMP reference, sauf si le
          path f64 suivi certifie la vue (plans ≠ Mu : std_certifies_deep_view)
        sinon                                  → CPU f64 standard suivi
      autres (Celtic, Buffalo, PerpBS, Multibrot, variantes Julia) → CPU f64
        suivi, corrigé par les étages directs, à toute profondeur
  - Perturbation incompatible avec plane_transform != Mu → fallback f64/GMP

Modes forcés : StandardF64 | Perturbation | ReferenceGmp
```

### Moteur bytecode (défaut depuis P3.1 Session E)

Si `params.use_bytecode_engine` ET `compile_formula(type, power)` réussit :

- **CPU f64 standard** : par défaut **par lots** —
  `bytecode/interp_batch.rs::iterate_bytecode_f64_batch` (2026-11-06) : les
  points à calculer d'une TUILE avancent à 8 en lockstep (chaque opcode
  appliqué à toutes les voies, voie rechargée dès qu'elle sort). Chaque voie
  fait la suite d'opérations exacte du scalaire → **bit-identique** (verrou
  `batch_matches_scalar_interpreter_bit_for_bit`), ×4,5 à ×7 sur la phase
  pixel (la boucle scalaire était bornée par la LATENCE de la chaîne z→z²+c,
  pas par le débit). Condition : pas de canal annexe (hybrides compris
  depuis le 2026-12-25).
  Sinon scalaire `iterations.rs::iterate_via_bytecode` (distance,
  intérieur, orbit traps via suivi de `dz`), formule compilée UNE fois par
  rendu (`standard_formula` + `iterate_point_with_formula` — `iterate_point`
  la recompilait deux fois par pixel). `FRACTALL_STD_BATCH=0` = scalaire.
  ⚠️ Toute nouvelle sémantique d'opcode doit être portée dans les DEUX
  interpréteurs (le verrou compare les deux sur toutes les familles).
  **Points intérieurs : raccourci des cycles EXACTS** (2026-11-06) — un
  point qui ne s'évade pas coûtait `iteration_max` passes. Une orbite
  attirée par un cycle devient exactement périodique en flottant : dès que
  l'état `(z, registre)` d'une voie reprend BIT POUR BIT un point de contrôle
  (Brent, test tous les 16 passes hors du corps chaud), la voie saute un
  nombre entier de cycles et finit normalement les passes restantes — même
  compte et même z final, par construction (verrou
  `cycle_shortcut_matches_full_iteration_bit_for_bit`). Vue Mandelbrot par
  défaut 1440p : phase pixels 0,140 → 0,058 s ; à 20 000 itérations ×11, à
  200 000 ×78 ; 0 % d'instructions en plus sur une vue sans intérieur.
  Même mécanisme pour les boucles scalaires des types sans bytecode
  (`fractal/cycle.rs::CycleCut` : Newton, Magnet, Multibrot non entier,
  Mandelbulb, Sin, Phoenix, Barnsley, Alpha, Pickover — Magnet Julia 720p
  6,15 → 0,06 s) et pour le path scalaire bytecode des hybrides
  (`interp::iterate_bytecode_f64_cut`, état relevé en début de cycle de
  phases ; [M,BS] 720p 0,64 → 0,10 s). `iterate_bytecode_f64` reste
  l'interpréteur de RÉFÉRENCE sans raccourci, contre lequel les verrous
  comparent. ⚠️ Ce n'est PAS un test de convergence : aucune tolérance
  (une quasi-période n'est pas un cycle). Conditions pour équiper une
  boucle : l'état comparé contient TOUT ce que lit le pas suivant (Phoenix :
  z ET y) et la boucle ne cumule rien qui dépende du nombre de passages (un
  min/max d'orbite est permis, une somme non — d'où l'absence de raccourci
  sur les canaux distance / pièges d'orbite). `FRACTALL_STD_CYCLE=0`.
  Sans objet en perturbation : les pixels intérieurs y sont déjà sautés par
  la BLA (dragon : 2,5 M itérations × 16 k pixels en 0,02 s).
- **CPU perturbation** : `perturbation/delta.rs::try_bytecode_unified_path`
  → `bytecode/pixel_loop.rs` (f64), ou au tier exp (pixel < 1e-280)
  `pixel_loop_scaled.rs` — δ = d·2^e en f64, pas FloatExp exact en repli,
  PNG identiques à `pixel_loop_exp.rs` sur les 37 cas exp du corpus, ×2-7 ;
  `FRACTALL_EXP_SCALED=0` = boucle FloatExp. La boucle rapide f64 prend son
  pas direct d'un noyau monomorphisé (`DirectKernel`) : Mandelbrot (tracé),
  Julia, Burning Ship, Tricorn — bit-identiques à la boucle générique, qui
  ne sert plus qu'aux canaux annexes et aux autres phases. ⚠️ Un noyau
  statique gagne ×1,4-1,9 ; la même boucle avec le pas bytecode non
  spécialisé ne gagne RIEN (mesuré) : le coût est le dispatch d'opcode. **Rebasing F3 strict** (`|Z[m] + δ|² < |δ|²` **OU bout de
  référence**) remplace la glitch detection Pauldelbrot legacy. Le **rebase-at-end**
  (F3 `hybrid.cc:301` : `z := Z+δ, m := 0` quand la réf est épuisée) garde les
  centres escape-time profonds sur le path perturbation au lieu de tomber en GMP
  par-pixel — c'est ce qui a débloqué la perf deep-zoom (e50 544→1.6 s, e1000
  742→0.5 s, dragon ~6 h→6.5 s à 256², cf. TODO G2). ⚠️ Lire `z_ref[m]` avec `m`
  clampé à `ref_len-1` (après un pas, `m` peut valoir `ref_len`). ⚠️ Un pixel
  qui atteint `iteration_max` PILE sur le dernier point de la réf a fini : ne
  JAMAIS le marquer `ref_exhausted` (garde `keep_iterating`, boucles f64 comme
  GMP) — sinon une vue entièrement intérieure flaggait 100 % des pixels →
  frame dd entière pour rien (vue GUI 264×156 : 5,0 → 0,41 s, 2026-11-18 ;
  verrou `pixel_finishing_on_last_reference_point_is_not_exhausted`).
  **Fallback correction** (Mandelbrot bytecode, `perturbation/mod.rs`) : quand
  `glitch_ratio > GLITCH_FALLBACK_THRESHOLD` (0.30), on **escalade au tier dd**
  (`[DD-ESCALATION]`, re-render pixel-exact GMP ~4-8× plus rapide) au lieu du
  backstop full-GMP per-pixel. ⚠️ **Plus AUCUNE résolution de glitch
  Pauldelbrot** (2026-08-25) : passe voisinage, clustering spatial, références
  secondaires et résolution récursive par itération sont SUPPRIMÉES — Fraktaler-3
  n'en a aucune trace (`grep -ri glitch` sur ses sources : zéro occurrence), le
  rebasing les rend structurellement inutiles, et elles coûtaient un tiers du
  temps de rendu du chemin legacy pour une image identique au pixel près.
  Restent : le critère par pixel `|δ|² > tol²·|Z|²` du chemin legacy (qui ne fait
  que router vers GMP) et l'escalade dd.
- **GPU** : `gpu/mod.rs::try_render_bytecode` → `bytecode_kernel.wgsl`.

Fallback legacy si : type non compilable, `--no-bytecode`, ou GMP deep zoom
+ features non encore portées sur pixel_loop.

### Nucleus finder (P1.6.a + P1.6.b, 2026-05-19)

`perturbation/nucleus.rs` : port de Fraktaler-3.1 `hybrid_period` +
`hybrid_center` + `hybrid_size` (`hybrid.cc:417,493,544`). Mandelbrot
uniquement, opt-in via CLI `--find-nucleus` ou `params.find_nucleus = true`.

Pipeline :
1. `find_period_atom_domain(cx, cy, max_iter, s, prec)` — critère atom-domain
   `|z|² < s²·|dz|²` avec `s` = échelle de vue. Plus fiable que min-|z|.
2. `newton_refine_center(…)` — Newton complexe via dual-numbers GMP,
   tracking best-seen pour retourner amélioration locale même si convergence
   stricte échoue.
3. `hybrid_size_mat2(…)` — itère `period-1` fois via dual-numbers 2D et
   accumule `b += L⁻¹`. Renvoie `size = 1/(λ²·β)` (taille canonique) et la
   matrice `K = inv(transp(b))/β` (orientation + scale). La rotation extraite
   via `atan2(K[2], K[0])` aligne le frame de rendu sur celui du minibrot —
   indispensable pour les minibrots non-axis-aligned (seahorse valley,
   flake, olbaid*). F3 `out.transform = K; out.p.transform.rotate = 0`
   (`engine.cc:208`) : on écrase de même `params.rotation` par la valeur
   dérivée de K. ⚠️ K est calculée AVEC l'orbite et transportée par
   `ReferenceOrbitCache::nucleus_transform` ; `render_perturbation_with_cache`
   l'applique au `params` effectif (transform_k + rotation ⇒ `transform_matrix`
   ET `transform_sigma1`). Avant 2026-08-23 elle mourait dans un clone local
   (golden `hybrid_mbs_nucleus_5e28` régénéré). `render_dispatch` GPU renvoie
   `None` sur `find_nucleus` (offset `center−cref` f64 + K non appliquée).

**Why** : à deep zoom, l'orbite référence escape avant `iteration_max` →
perturbation tronque. Le nucleus refine vers un centre périodique exact
dont l'orbite ne s'évade pas. Sans K, un minibrot rotated apparaît noir
ou en bandes diagonales car les pixels échantillonnent à travers les
branches voisines.

Reste pour la parité/perf F3 (cf. TODO G2/G4) : **auto-firing dd par
sensibilité** (l'échelle wisdom est livrée, cf. §Wisdom ci-dessous) et
**nucleus phase-aware** pour les hybrides. La rotation de vue est gérée au
pixel→c (CPU + GPU bytecode) ; `Op::Rot` reste un opcode CPU dormant, utile
seulement pour une rotation *par phase* (TODO G4).

### Hybrides multi-phase (G4 jalon 1-2, `bytecode/compile.rs`)

Chaîner des formules par phase, itérées cycliquement (`phases[n % len]`). CLI
**`--phases mandelbrot,burning_ship`** → `params.hybrid_phases:
Option<Vec<FractalType>>`. `formula_for_params(params)` = source UNIQUE de la
formule (hybride via `compile_hybrid_formula` si `hybrid_phases`, sinon
`compile_formula`). **Rendu par le path f64 standard** (noyau par lots, qui
cycle les phases) ; GMP par pixel seulement s'il est demandé, par
`iterate_formula_mpc` (`iterate_point_mpc` est z²+c hardcodé, ne cycle pas). `render_dispatch` renvoie `None` (GPU ne cycle pas → fallback CPU).
**Deep (jalons 3-4)** : dès que la perturbation est viable (`should_use_
perturbation`) `select_algorithm` route l'hybride vers **Perturbation** ;
`delta.rs::try_bytecode_unified_path` route le multi-phase (pas directs SANS BLA
+ rebasing F3, cyclant `phases[n % len]`) vers `iterate_pixel_unified_multi_
phase` en **f64** (jalon 3, zoom ~1e13–1e280) ou `iterate_pixel_unified_exp_
multi_phase` en **ComplexExp** (jalon 4, deep > 1e280, `wants_exp`) ; le tier
f64/exp est choisi par pixel (`wants_exp`), le dd reste gaté single-phase.
**Jalon 5a — références PAR PHASE (correction, port F3 `hybrid_references`)** :
un hybride genuine ([M,BS]) exige N orbites référence (la réf `p` itère
`phases[(p+i) % N]`, `orbit.rs::compute_reference_orbit_phase` →
`ReferenceOrbit.hybrid_phase_refs`) + tracking de phase dans les boucles
(invariant F3 `(phase + m) ≡ n (mod N)`, rebase ⇒ `phase := (phase+m) % N ;
m := 0`, `hybrid.cc:266-341`). Sans ça, tout rebase avec `n % N ≠ 0`
désynchronise pas pixel/référence → image garbage (prouvé : [M,BS] @3e10
uniforme). ⚠️ Un hybride porte `fractal_type == Mandelbrot` : TOUT chemin z²+c
hardcodé est gaté `!is_hybrid` (atom-domain
`dZdC=2·Z·dz+1`, compresseur fantôme, Brent, `harmonic_candidate`) ; le cache
d'orbite discrimine `hybrid_phases` (`is_valid_for`). Le GROUND TRUTH hybride =
GMP par-pixel CYCLANT (`GmpInterpState`), PAS le f64-std (chaos : 4→85 % de
désaccord entre 300 et 2000 iters) ni `iterate_point_mpc` (z²+c). Verrous :
`[M,M] == Mandelbrot` pixel-exact — unit (f64-std) + render-level ~3e10 + exp
1e1000 — + grille GMP-cyclant (`multi_phase_perturbation_matches_gmp_per_pixel` :
[M,M] 160/160 exact, [M,BS] majorité exacte, résidu = plancher bruit f64 sur
plis abs, 69/88 dépendant de la réf — diagnostics `--ignored` truth-stability
et ref-sensitivity) + golden `mandelbrot_hybrid_burningship`. **Jalon 5b — BLA PAR PHASE (perf,
port F3 `hybrid_blas`)** : `BlaTableUnified::build_cycled(refs[p], formula, p,
…)` (pas i = `phases[(p+i) % N]`, merges phase-agnostiques) ; boucles
multi-phase : saut `tables[phase].lookup{,_fexp}` (BLA active ssi une table
par phase, sinon pas directs), n/m avancent ensemble → invariant préservé,
pas de rebase-check post-saut. Série Taylor gatée `!is_hybrid` (z²+c + son
auto-adjust misfirait). ⚠️ `prewarm_bla_entry` DOIT couvrir le multi-phase
(sinon build N-tables sous le lock global = tout le temps pixel). Mesuré
[M,M] e50 96² : 3.34 → 0.50 s (6.7×) ; e1000 exp ≈ parité single. **Jalon 5d —
atom-domain GÉNÉRIQUE hybrides (mat2, port F3 `hybrid_reference`)** :
troncature des réfs hybrides via `J' = A_i·J + I` (Jacobiens dual-numbers,
B = I car Add terminal), J en FloatExp, critère `|adj(J)·Z|² < r²·det(J)²`
(≡ critère complexe pour J conforme — [M,M] tronque au MÊME index que [M] ⟹
**[M,M] e50 == [M] à 0 px**, verrou `hybrid_mm_equals_mandelbrot_deep_f64_
e50`). Perf e50 : 0.50 → 0.38 s. **Jalon 5e — parité vs F3 NATIF** : light-toml
`phases = "…"` (loader CLI + `compare_f3.py` → blocs `[[formula]]` F3) ; cas
corpus `hybrid_mbs_smooth_e8` (f64-std, Δmean 0.0026) et `hybrid_mbs_smooth_
e13` (**perturbation multi-phase : Δ = 0.0000 PIXEL-IDENTIQUE à F3**) — juge
externe du stack G4. ⚠️ Les zones speckle hybrides BS-famille sont
non-comparables cross-engine (chaos, structure macro identique — classe G3).
**Jalon 5f — nucleus PHASE-AWARE** : `nucleus.rs::GmpDualMat2` (Jacobien mat2
GMP par opcode) + `find_{period_atom_domain,nucleus}_formula`,
`newton_refine_center_formula`, `hybrid_size_mat2_formula` — routés par
`orbit.rs` pour les hybrides, z²+c historique sinon (bit-identique). ⚠️ size :
récurrence d/dC avec +I à l'Add (sémantique z²+c validée, PAS la lettre F3
dC=0). Vérifié : [M,M]==z²+c exact ; [M,BS] genuine → satellite p=123, K
non-conforme ; `--find-nucleus` [M,M]@1e18 pixel-identique à [M]. **BLA
radius scaling σ₁(K)** (2026-07-17, débloqué par le K non-conforme du 5f) :
`transform_sigma1()` (types.rs, snap exact 1.0 si K conforme) × le rayon
`c_norm` BLA (`delta.rs::bla_c_norm`, + `c_norm_fexp` exp) — un K skewé
étire la grille δc, sans σ₁ `max|δc|` est sous-estimé → rayon de merge
sur-permissif (over-skip). No-op bit-identique hors K skewé. **Jalon 5g —
fast-path inline multi-phase** (2026-07-18) : boucles multi-phase f64/exp —
phases [Sqr, Add] steppées inline `δ' = 2·Z·δ + δ² + dc` (bitmask, bit-
identique à DeltaState{,Exp}), cache réf de phase (rechargé au rebase
seulement), tête-de-boucle chaînée + `z_land` dans la garde (mirror
single-phase). e50 [M,M] 256² : boucle pixel 2.3× (2.26→0.98 s),
pixel-identique partout ([M,M] e50/e1000, [M,BS] e13). **Op::Rot per-phase**
(2026-07-18) : `parse_opcodes_formula` (compile.rs) parse le format opcodes
F3 (`add sqr mul store absx absy negx negy rot{DEG}`, `add` termine une
phase, need_store mirroré, cos/sin **f32** parité F3) → champ
`params.hybrid_opcodes` (prioritaire sur `hybrid_phases`, PNG-roundtrip).
Entrées : CLI `--opcodes "sqr rot{30} add"`, blocs `[[formula]]` F3 natifs
dans les TOML (structurés abs/neg/power + `opcodes`), clé légère `opcodes`
(compare_f3.py). ⚠️ Prédicat UNIQUE `params.is_hybrid_formula()` (types.rs)
= hybride OU opcodes — TOUT gate z²+c hardcodé doit l'utiliser (une formule
opcodes MÊME mono-phase n'est pas z²+c). Verrous : grille GMP-cyclant rot30
160/160 exact (+ garde anti-vacuité spread) + juge F3 natif
`hybrid_rot_smooth_e10/e13` (résidu Δmean 0.03-0.05 = bruit F3 tier float,
adjugé GMP).
`fractal_type` sert la convention d'appel (Mandelbrot-like : δ₀=0, dc=pixel).

### Wisdom auto-dispatch (`fractal/wisdom.rs`, 2026-07-12 · G9.1 2026-07-15)

Source UNIQUE de la sélection **algorithme + tier + variantes** :
- `wisdom::select_algorithm(params, Device::Cpu|Gpu)` → `StandardF64 |
  Perturbation | ReferenceGmp`. Consommée par le dispatcher CPU
  (`render/escape_time.rs`, famille `perturbation_family` = M/J/BS/Tricorn),
  par `GpuRenderer::render_dispatch` (device Gpu : seuil perturbation f32 ~1e5
  vs ~1e12 CPU) et par les labels/passes GUI (`effective_cpu_mode`,
  `will_use_perturbation`). Couvre modes forcés, fallback plane≠Mu, Auto.
- `wisdom::number_tier(params)` → `F64 | Exp | Dd` (ordre dd demandé > exp
  `pixel_size<1e-280` > f64), consommée par `bytecode_path_label` ET le dispatch
  d'exécution (`try_bytecode_unified_path`).
- `wisdom::variants(params)` → `{compression, harmonic}` : partie STATIQUE des
  prédicats de routage. Compression : opt-in `FRACTALL_COMPRESS_REF`
  (`compression_active`, per-pixel-safe : gate d'abord). **Harmonic : routé
  AUTO par défaut (G9.3)** — `FRACTALL_HARMONIC_LA` tri-état (unset/`auto` →
  Auto ; `1|lla|mla` → forcé ; `0|off|bla` → kill switch) ; candidat
  `harmonic_candidate` (per-render), décision finale au build de l'entrée
  cache BLA : probe `detect_period0` + `route_harmonic_auto` (route si
  `1 ≤ period0 ≤ 100`, calibré corpus — gagne 1.2-5.9× jusqu'à p78, perd dès
  p112 ; la longueur d'orbite est hors de cause : super_dense p9/695 k gagne
  1.74×). Per-pixel : routage sur la PRÉSENCE de la table dans l'entrée.
  Depuis le 2026-12-26 un candidat est de plus ESSAYÉ : `harmonic_beats_bla`
  compte les pas des deux techniques sur quelques pixels et garde la moins chère.

`wisdom::plan(params)` / `plan_for(params, device)` renvoie un `WisdomPlan`
inspectable (device + algorithme + tier + variantes + **débit benché machine**
+ exposant/mantisse requis F3-style + précision GMP orbite) ; `FRACTALL_WISDOM=1`
logue la ligne `[WISDOM]` (`bench=` = iters/s mesurés, `-` si pas de fichier
wisdom). **Benchmarks machine (G9.2)** : `fractal/wisdom_bench.rs` +
`fractall-cli --wisdom-bench` → `~/.config/fractall/wisdom.toml` (override
`FRACTALL_WISDOM_FILE`) ; débit effectif par technique (cpu_std_f64,
cpu_perturb_{f64,exp,dd}, gpu_std_f32) sur rendus réels, modèle F3
`wisdom.cc:393`. Consommateur d'arbitrage device = jalon G9.5. Modèle F3 (`wisdom.cc:240` /
`render.cc:219`) : un type de mantisse `M` / exposant `E` est viable si
`req_exp+16 < 2^E/2` ET `req_prec < M` ; pour une frame **centrée**
`req_prec ≈ log2(hypot(w,h))` (~8-13 b), donc **f64 (53 b) suffit toujours sur la
mantisse** — l'escalade f64→exp se fait sur l'**exposant** (profondeur), jamais
la mantisse (vérifié : à 1e300, `req_exp=1003` mais `req_prec=8`). Le tier **dd
(~106 b)** n'est opt-in que plein cadre (`--dd-tier`) : par pixel, le traqueur de
fiabilité l'appelle tout seul (proxy `cbits` réfuté, cf. TODO G3).
Seuils calibrés **préservés** (tests unitaires, goldens pixel-exact et sweep-lock).

#### Décision « expérience utilisateur » du sage (`wisdom_iter`)

Module ré-exporté par `fractal::wisdom` (point d'entrée unique des choix
automatiques). Aucun champ `FractalParams` : « auto » est un état CLI/GUI,
seule la valeur résolue est stockée. ⚠️ Un sélecteur de mode de navigation
piloté par le sage (`wisdom_nav`, « Nav: Auto/Continuous/Step », coût mesuré
des rendus) a existé du 2026-11-17 au 2026-11-18 : RETIRÉ sur décision de
l'utilisateur (choix jugé inadapté, menu aussi) — retour à la case « XaoS »
(off par défaut). Ne pas le réintroduire sans qu'il le demande.

- **`wisdom_iter`** — nombre d'itérations automatique. Critère : un plafond
  `C` suffit si la fraction de pixels dont la classe évadé/plafonné change
  entre `C` et `4C` reste sous **`TARGET_CHANGE` = 0,2 %** — extrapolée de la
  queue de la distribution des évasions (loi de puissance sur le surplus
  `it − m`, `m` = quantile 1 %), sans rendu supplémentaire. Couche par image
  (`IterationStats::from_iterations` + `assess_iterations`, GUI) : croissance
  seulement au-delà de **`GROW_THRESHOLD` = 0,5 %** (vise alors 0,2 %),
  réduction seulement si `C/4` suffit déjà ; jamais sous 1,25 × le quantile
  99,9 % observé. Sonde ponctuelle (`auto_iterations_with(&params, &cancel,
  AutoIterOptions::default(), &mut orbit_cache)`, CLI + démarrage GUI) :
  **4096 pixels** au rapport d'aspect, CPU par le dispatcher unique, ≤ 7
  tours, plafond max 10 M. Départ (`starting_iterations`) : défaut du type,
  relevé à `250·log10(zoom)` au-delà de 1e10 (zoom = 4/span),
  borné à 250 000. Rien ne s'évade : ×4 au moins 2 fois puis tant que le tour
  suivant tient dans **8 s** de budget, sinon on rend le départ avec
  `no_escape`. Précision de l'orbite de la sonde alignée sur la vue PLEINE
  taille ⇒ le cache d'orbite sert au rendu final (verrou
  `probe_orbit_cache_is_reusable_by_final_render`). Types applicables
  (`auto_iterations_applicable`) : familles Mandelbrot/Julia bytecode (M, J,
  BS, Tricorn, Celtic, Buffalo, PerpBS, Multibrot + variantes Julia),
  hybrides/opcodes, Alpha Mandelbrot (+Julia), Mandelbrot Sin / Julia Sin,
  Phoenix, Barnsley (M + J) ; NON : vectoriels, densités, Lyapunov, Newton,
  Nova, Magnet, Mandelbulb, Pickover. Limites connues : vue dont rien ne
  s'évade dans le budget ⇒ départ + `no_escape` (intérieur indiscernable d'un
  plafond trop bas) ; sur vue très profonde la sonde coûte ≈ une orbite de
  référence ; `cancel` n'est pas relevé pendant la correction de fiabilité
  dd. **Queue lourde (2026-11-19)** — types « fuyants » dont l'intérieur
  apparent finit par s'évader (Barnsley, Multibrot non entier) : la masse
  par octave décroît de moins de 30 % (`HEAVY_TAIL_RATIO`) alors que le
  plafond est déjà loin de la médiane des évasions (`IN_TAIL_FACTOR` — sans
  cette condition seahorse 1e7 serait « lourd » à son plafond de départ).
  L'extrapolation géométrique n'y vaut rien : la sonde avance par ×4
  (`HEAVY_TAIL_GROWTH`) en remesurant et s'arrête dès que la prédiction
  passe sous `GROW_THRESHOLD` ; la marge de queue observée ne relève plus le
  plafond suffisant que de ×2 (`TAIL_MARGIN_MAX_LIFT`). Barnsley Mandelbrot
  ×5 : 2,9 M itérations → 52 000 (37 s → 0,66 s à 128×80). Juge : volet
  `iter` de l'axe `wisdom` du harness. Calibration rejouable : `cargo run
  --release --example calibrate_auto_iter`. `AutoIterResult::summary_line()` = ligne anglaise.
  **Sonde INCRÉMENTALE (2026-11-19)** — un pixel évadé sous le plafond C a
  le même compte et le même z sous 4C : à partir du 2e tour seuls les pixels
  PLAFONNÉS sont recalculés (éléphants 1e7 : 4131/4131/4131/4131 pixels par
  tour → 4131/2152/845/13, sonde 7,65 → 3,94 s ; N identique sur 83/83 vues
  du corpus). Mécanisme : la carte de raffinement XaoS (`build_refine_map`)
  sur une frame source dont l'erreur vaut 0 pour un pixel évadé et 1e6 pour
  un plafonné, passée au dispatcher unique — ⚠️ ne JAMAIS écrire un second
  mécanisme de rendu partiel dans `wisdom_iter`. Vue non éligible à la copie
  (rotation, K, nucleus, AA) ⇒ tour complet. ⚠️ La sonde a besoin de comptes
  CORRIGÉS par la fiabilité : sur des comptes f64 bruts le N choisi est
  gonflé jusqu'à ×1,56 (seahorse 1e7 : 90 000 → 140 000). ⚠️ Un tour
  incrémental ne calcule que les pixels difficiles : le ratio de pixels non
  fiables (calculé sur les pixels calculés) peut y déclencher l'escalade dd
  plein cadre plus souvent — correct, seulement plus cher. Verrous
  `incremental_probe_round_matches_full_round_bit_for_bit`,
  `incremental_probe_matches_full_probe`. `FRACTALL_AUTO_ITER_INCREMENTAL=0`
  (A/B), `FRACTALL_AUTO_ITER_DEBUG=1` (une ligne `[AUTO-ITER]` par tour) ;
  outils `examples/probe_bench.rs`, `calibrate_auto_iter -- --probe-ab`.
  **Câblage CLI** (`main.rs`) : `iterations_choice` (ordre de résolution, cf.
  §CLI) puis `apply_auto_iterations` AVANT le choix du device et l'export F3 ;
  le cache d'orbite de la sonde est passé à `render_planned` ; un TOML qui
  alignait `max_perturb_iterations`/`max_bla_steps` voit ses caps suivre la
  valeur auto. `[WISDOM]` gagne en FIN de ligne `iter=N iter_src=user|source|
  default|auto` (`wisdom::set_iteration_source`, global de processus déclaré
  par le CLI ; `-` ailleurs) — `_RE_WISDOM` ne lit que le préfixe.
  ⚠️ Toute invocation CLI à résultat déterministe (golden, baseline, icône)
  doit porter `--iterations` ou une source qui le fournit.
- **Câblage GUI** (`gui/app.rs`, décisions pures testées dans `gui/sage.rs`) :
  case « XaoS » (`xaos_nav_mode`, zoom continu au bouton maintenu, off par
  défaut) et case « Iter: Auto »
  (coupée par une valeur tapée, un PNG ou un TOML déposé). ⚠️ La GUI ne doit
  PAS lancer l'évaluation par image (`assess_iterations`) sur les frames
  d'écho XaoS (pixels copiés : la distribution ne décrit pas la vue) —
  `sage::iterations_assessable` : passe finale CPU pleine résolution, sans
  copie approximative, rendue à la limite courante. Garde-fous : au plus 3
  `Grow` de suite par vue (`AutoGrowGuard`), jamais pendant un geste ; un
  `Shrink` attend le rendu SUIVANT (`pending_iter_shrink` — l'appliquer tout
  de suite affichait une limite que l'image à l'écran n'avait pas).

### Détecteur de fiabilité par pixel (G9.6, `bytecode/reliability.rs`)

**Règle unique depuis le 2026-12-26 : aucun compte faux sans avertissement.**
Tout type, toute profondeur : une boucle suivie, puis des étages de précision
croissante sur les seuls pixels signalés, jusqu'à un compte PROUVÉ. Une orbite
chaotique qui s'évade au pas `n` exige `λ·n` bits (λ de 0,2 à 1) : le 256 b en
dur, les plafonds en pixels et le mode `Budgeted` d'avant laissaient 73 à 88 %
de pixels faux sur les bords à 5 000 itérations.
- `perturbation/long_stages.rs` : virgule fixe de 476 à 6 972 bits puis GMP
  tracé ; un échantillon de 256 pixels mesure les besoins de la vue et choisit la
  suite de largeurs la moins chère (familles bytecode, Barnsley, `k + ½`).
- `render/gmp_converge.rs` : dernier recours de tous les autres — précision
  ×1,5 jusqu'à ce que deux précisions rendent le même compte ET le même z. ⚠️ Le
  compte seul ne suffit pas : 512 et 1024 b s'accordent parfois sur un compte
  faux.
- `fractal/work.rs` : aucune limite de bits ni de pixels, un budget de TRAVAIL
  (modèle fixe en ns·fil, ~4 min sur 16 fils), jamais de secondes écoulées :
  l'image ne dépend pas de la machine. Au-delà, avertissement. Le choix
  AUTOMATIQUE des itérations s'en tient à ~20 s (`AUTO_BUDGET`).
- ⚠️ Un pixel posé SUR le cercle d'évasion ne converge à aucune précision : tout
  doublement doit être borné (il a rempli la mémoire de la machine).
- Pixels particuliers d'une image de dimensions IMPAIRES (invisibles en 640×360 ;
  juger aussi en 41×25) : (1) le pixel central est la référence, son écart est nul
  et sa borne restait à 0 — `delta::central_bound` suit pour lui l'arrondi de
  l'orbite de référence (⚠️ la borne d'un pixel voisin ne dit rien : il quitte
  l'orbite bien avant) ; (2) un pixel exactement SUR l'axe des branches (Barnsley,
  `k + ½`) a une branche décidée par un zéro EXACT (`direct_fixed::on_axis`, zéro
  vérifié en GMP). Verrous `central_pixel_on_the_reference_matches_gmp`,
  `pixels_exactly_on_a_branch_axis_match_gmp`.
- `--no-bytecode` n'est pas suivi : le CLI en avertit.
- `delta::exit_undetermined` : à l'évasion, le pas de sortie ET le précédent
  doivent être du bon côté de R à leur borne près (f64, exp, multi-phase).
- `pixel_loop_dd::overshoots` : un saut BLA qui atterrit hors du cercle est
  refusé. Une correction n'est jamais plus précise que sa RÉFÉRENCE : orbite
  toujours en GMP (le raccourci dd des zooms 1e13 à 1e19 est retiré), marge 112 b.
- Tier exp hors Mandelbrot : `pixel_loop_exp_family.rs`, tout en exposant étendu
  (référence, BLA, tests de pli). ⚠️ Le rebase Julia n'y forme `Z[m] − Z[0]`
  que si `|δ| ≥ |Z[0]|` : la différence a une erreur ABSOLUE de 1e-16.
- Types scalaires : suivis aussi sous transformation de plan (`plane_error`
  entre dans la borne du point) ; Multibrot à TOUTE puissance > 0
  (`tracked_any_power`, `scalar_lanes_steps::any_power` : `exp(d·Log z)`, Log par
  un pas de Newton, erreur vérifiée contre MPFR) ; Pickover
  (`scalar_pickover.rs` : encadrement de la distance minimale aux axes).
- **Orbites chaotiques BORNÉES : prouvées, pas itérées** (`bytecode/trapping.rs`,
  `perturbation/bounded.rs`, 2026-12-26). Les familles à pliage ont des régions
  pleines de paramètres à orbite chaotique bornée : menées au plafond à pleine
  précision, elles faisaient l'essentiel du temps. Un ensemble de cases du plan
  envoyé dans lui-même (intervalles arrondis vers l'extérieur) prouve que le
  compte est le plafond ; un pavé de pixels voisins se prouve d'un coup. Rien
  n'est conclu d'un échec. 720p : Buffalo accueil 4,0 → 1,0 s, 5 000 it. 47 → 12 ;
  Burning Ship 1,1 → 0,5 et 8,5 → 2,8 ; mêmes comptes au pixel. ⚠️ (1) le `z`
  final d'un pixel prouvé est celui du f64, non garanti (aucune couleur ne le
  lit au plafond) ; (2) sans effet sur un bord zoomé où tout s'évade : un
  échantillon le voit et l'effort s'annule ; (3) découper l'image d'une case plus
  finement ne prouve rien de plus. Verrous `image_encloses_every_point`,
  `proved_orbits_never_escape`.
- **Noyau long** (même jour) : largeurs plus serrées (le bord Burning Ship ×4096
  demande 610 bits, il payait 980), un carré DÉROULÉ par largeur, en fonction
  (recopié dans le pas : dix minutes de compilation), retenue à deux opérations
  de latence. ⚠️ Tous fils pris, la puissance du processeur borne : ×2 à un fil n'y
  vaut que ×1,3 — juger une optimisation de noyau en régime SOUTENU, sur le
  binaire `lto = "fat"`.
  ⚠️ Barnsley et Multibrot n'ont PAS d'étage GMP derrière la virgule fixe : la
  suite de largeurs doit couvrir tous les besoins de l'échantillon
  (`cheapest_plan`), sinon des pixels restent non garantis bien avant le budget
  (bord Barnsley ×5 : 4,9 % → 0, pour ~25 % de temps en plus ; la sonde
  d'itérations s'y arrête plus tôt, `work_limited`).
- Le prix est au bord : accueil 720p Buffalo 0,18 → 1,0 s, Burning Ship 0,14 →
  0,5 ; bord Burning Ship 0,04 → 1,2 ; lethal_weapon 48×27 5 → 40 s (20 % de
  pixels faux → 0).
- Verrous `hunted_edge_views_match_gmp`, `very_deep_family_views_match_gmp`,
  `any_power_and_plane_views_match_gmp`. ⚠️ Un juge GMP à précision fixe ne juge
  pas un bord chaotique : le doubler jusqu'à l'accord, confirmer à 4096 b.

Le détail (mesures, pièges, verrous, impasses déjà réfutées) est dans
`docs/fiabilite.md` : le lire avant de toucher un traqueur d'erreur, un étage de
correction, une table de sauts ou un noyau en virgule fixe. Ce qui vaut partout :
- troncature d'un saut de `l` pas = `l·ε`, jamais `ε` ; une borne emballée est
  collante ; un pixel qui s'évade quand `E ≥ ||z|−R|` n'est pas déterminé ;
- l'ε 2⁻⁸⁰ de la BLA dd est apparié au traqueur dd : ne pas changer l'un sans l'autre ;
- référence à `Z[0] ≠ 0` (Julia) : rebase relatif à `Z[0]`, formé `(Z[m] − Z[0]) + δ` ;
- tout recalcul d'un pixel ajoute `centre_vue − cref` au `dc` ;
- variables d'environnement lues par `OnceLock`, jamais par pixel.

### Interrupteurs d'environnement (A/B et diagnostic)

Tous lus UNE fois (`OnceLock`). Défaut = comportement de production.

| Variable | Effet |
|---|---|
| `FRACTALL_SIMD_DISPATCH=0` | binaire baseline x86-64 : pas de copies AVX2+FMA aiguillées à l'exécution |
| `FRACTALL_SCALAR_QD=0` | boucles scalaires suivies : pas d'étage quad-double avant le GMP |
| `FRACTALL_SCALAR_TD=0` | boucles Sin / Magnet / Alpha / Mandelbulb : pas d'étage triple-double, les pixels que le dd refuse vont droit au qd (coupé aussi par `FRACTALL_SCALAR_QD=0` et `FRACTALL_SIN_LANES=0`) |
| `FRACTALL_SIN_LANES=0` | étages dd/qd de Sin, Magnet, Alpha, Mandelbulb, Barnsley, Multibrot 2,5 et Phoenix (dd) en boucle scalaire au lieu des voies vectorielles |
| `FRACTALL_STD_BATCH=0` | path f64 standard : interpréteur scalaire au lieu du noyau par lots (bytecode ET boucles hors bytecode) |
| `FRACTALL_RELIABILITY_STD=0` | path f64 standard et boucles scalaires : coupe le traqueur et la correction |
| `FRACTALL_TRAPPING=0` | familles à pliage : chaque orbite chaotique bornée est itérée jusqu'au plafond au lieu d'être prouvée bornée (mêmes comptes) |
| `FRACTALL_DIRECT_WORK_BUDGET=x` | corrections à précision croissante : `x` fois le budget de travail d'une image (`inf` : aucun, `0` : pas de correction longue) |
| `FRACTALL_STD_MARGIN=0` | path f64 standard : pas de test de détermination à l'évasion (emballement seul — moitié moins de pixels signalés, ~15× plus de pixels faux résiduels sur le volet `std:*`) |
| `FRACTALL_STD_CYCLE=0` | path f64 standard (lots ET boucles scalaires) : pas de raccourci des cycles exacts — chaque point intérieur itère jusqu'au plafond |
| `FRACTALL_ORBIT_PAR=0` | orbite de référence : itération GMP sur un seul cœur |
| `FRACTALL_ORBIT_PAR_MIN_BITS=n` | précision à partir de laquelle l'orbite utilise le fil assistant (défaut 2560) |
| `FRACTALL_ORBIT_DESCENT=0` | orbite de référence à pleine précision d'un bout à l'autre |
| `FRACTALL_GMP_KERNELS=0` | noyaux de multiplication choisis par GMP lui-même (mêmes bits, plus lents sur Intel récent) |
| `FRACTALL_BARNSLEY_JUMPS=0` | Barnsley : étages en virgule fixe, un produit par pas (mêmes comptes) |
| `FRACTALL_ORBIT_RESUME=0` | orbite de référence recalculée de zéro quand le plafond monte (pas de prolongation) |
| `FRACTALL_CONFORMAL_BLA_EAGER=1` | table BLA conformale legacy construite avec l'orbite (au lieu de la première lecture) |
| `FRACTALL_AUTO_ITER_INCREMENTAL=0` | sonde d'itérations : chaque tour recalcule tous les pixels |
| `FRACTALL_AUTO_ITER_DEBUG=1` | une ligne `[AUTO-ITER]` par tour de sonde (plafond, durée, pixels calculés) |
| `FRACTALL_EXP_SCALED=0` | tier exp : boucle FloatExp au lieu du « double mis à l'échelle » |
| `FRACTALL_EXP_SCALED_STATS=1` | ventilation des tours de la boucle scaled (rapide / lent / causes de repli) |
| `FRACTALL_JULIA_FAST=0` | Julia en perturbation : pas générique au lieu du fast-path inline (⚠️ sans effet tant que le suivi de fiabilité Julia est actif : couper aussi `FRACTALL_RELIABILITY_FAMILY=0`) |
| `FRACTALL_PHASE_FAST=0` | Burning Ship / Tricorn : boucle générique au lieu des noyaux statiques |
| `FRACTALL_RELIABILITY=off\|observe\|escalate` | détecteur de fiabilité (défaut `escalate`) |
| `FRACTALL_RELIABILITY_EXP=0` | coupe le traqueur du tier exp |
| `FRACTALL_RELIABILITY_DD=0` | coupe le traqueur du tier dd (⚠️ rend l'ε 2⁻⁸⁰ de la BLA dd non gardé) |
| `FRACTALL_RELIABILITY_FAMILY=0` | coupe le suivi et la correction hors Mandelbrot en perturbation (Julia, Tricorn, Burning Ship, hybrides, opcodes : actifs par défaut) |
| `FRACTALL_QD=0` | pas de tier quad-double : les pixels au-delà du dd vont droit au GMP |
| `FRACTALL_QD_MAX_FRACTION=f` | part de pixels admise d'office au td / qd (défaut 0,01 ; plancher 16 pixels) ; au-delà, budget de travail |
| `FRACTALL_BLA_ORDER=1` | sauts du premier ordre partout, et boucle mono-pixel au-delà de 1e280 |
| `FRACTALL_BLA_ORDER=2` | sauts du second ordre au plus |
| `FRACTALL_F64_LANES=0` | perturbation Mandelbrot f64 et exp : boucle mono-pixel |
| `FRACTALL_INTERIOR_PROOF=0` | chaque pixel intérieur est itéré au lieu d'être prouvé par blocs |
| `FRACTALL_GPU_FIXED=0\|all` | virgule fixe sur la carte graphique : coupée, ou forcée |
| `FRACTALL_DD_RETRY_NOBLA=0` | pas de second essai dd (table fine ε = 2⁻¹¹² en voies, sans BLA en mono-pixel) |
| `FRACTALL_RELIABILITY_GMP_MAX_FRACTION=f` | part de pixels admise d'office au GMP final (défaut 0,001) ; ≥ 1 lève aussi le budget de travail |
| `FRACTALL_QD_LANES=0` | étages triple / quad-double de la perturbation : boucle mono-pixel |
| `FRACTALL_DD_PROBE=1` | sonde dd avant l'escalade frame (opt-in) : scène dont la majorité des pixels non fiables échappe aussi au dd ⇒ f64 gardé avec avertissement, frame dd non rendue |
| `FRACTALL_F64_MARGIN=0` | perturbation f64 : pas de test de détermination à l'évasion |
| `FRACTALL_SHALLOW_DIRECT=0` | vues peu profondes : correction par perturbation dd/qd au lieu des étages directs dd puis qd (93 px faux sur éléphants 1e7 en perturbation forcée) |
| `FRACTALL_SHALLOW_SKIP_F64=0` | vue peu profonde à référence courte : garde l'étage de perturbation f64 tracée avant le dd direct |
| `FRACTALL_DIRECT_TD=0` | coupe l'étage triple-double direct (les pixels que le dd direct refuse vont droit au qd direct ; mêmes comptes, étages au-delà du dd plus lents) |
| `FRACTALL_DIRECT_FIXED=0` | coupe les étages directs en virgule fixe (224 / 476 / 980 b) : retour au qd puis au GMP 256 b non vérifié |
| `FRACTALL_FIXED_DESCENT=0` | étages en virgule fixe : toute l'orbite à pleine largeur (mêmes pixels garantis, étage 980 b +33 %) |
| `FRACTALL_DIRECT_QD=0` | coupe l'étage direct qui suit le td : 224 b en virgule fixe, qd en repli (les pixels que le dd puis le td directs refusent partent au GMP) |
| `FRACTALL_DIRECT_DD=0` | correction des familles sans tier dd (Julia, Tricorn) et correction `GmpCapped` du path standard : pas d'étage double-double direct, les pixels signalés partent droit au GMP pur (sortie identique, ×5-8 plus lent sur un bord) |
| `FRACTALL_DD_ESCAPE_REL=x` | tiers dd / qd : pixel non fiable si sa borne ≥ `x`·\|z\| à l'évasion (défaut 0,01 ; `inf` coupe) |
| `FRACTALL_DD_LANES=0` | tier dd de la perturbation : boucle mono-pixel au lieu des voies vectorielles |
| `FRACTALL_DD_FAST=0` | boucle `DoubleDoubleExp` au lieu du chemin rapide dd |
| `FRACTALL_LAZY_LO=0` | capture eager de la partie basse de l'orbite |
| `FRACTALL_HARMONIC_LA=auto\|1\|0` | routage Harmonic LA |
| `FRACTALL_GPU_PERTURB_F32=1`, `FRACTALL_GPU_F32_RAW=1`, `FRACTALL_GPU_F32_FALLBACK_RATIO` | kernel GPU f32 : forçage, sortie brute sans correction, seuil de repli |
| `FRACTALL_PERTURB_STATS=1`, `FRACTALL_WISDOM=1` | lignes `[PERTURB PERF]` / `[RELIABILITY*]` / `[FRACTALL]`, `[WISDOM]` |

### Précision GMP perturbation

Formule C++ Fraktaler-3 : `bits = max(24, 24 + floor(log2(zoom * height)))`,
**+ 112 bits de marge** (`ORBIT_PRECISION_MARGIN_BITS`, 64 jusqu'au 2026-12-26) ; clamp
`[128, …]`. Cf. `compute_perturbation_precision_bits()` ; le champ
utilisateur `precision_bits` sert de plancher. ⚠️ La formule F3 NUE laisse
2-4 % de pixels FAUX sur des scènes du corpus (golden_spider, e227,
evolution_trees — mesuré contre une orbite à précision ×4, juge convergé
×2 == ×4) ; +64 b les ramène à la vérité au pixel près.

**Boucles GMP PURES par pixel** (`gmp.rs::iterate_point_mpc` — juge de
`fractall-quality`, correction par pixel, repli GMP plein cadre) : sans
allocation ni norme pleine précision par itération depuis le 2026-11-06
(`mpc_below_bailout` : norme f64 d'abord ; `sqr_in_place` : carré arrondi
EXACTEMENT comme `mpc_sqr`, par deux carrés exacts à précision double et une
seule soustraction arrondie). ×1,8 à ×2,3, `.fmap` identiques. Ces boucles
ont aussi le raccourci des cycles exacts (`MpcCycle` : ×7 sur une vue à
intérieur à 20 000 itérations, 256 b). ⚠️ MPC alloue
ses temporaires à chaque appel (60 % du temps dans `malloc` au profil) : dans
une boucle GMP chaude, passer par MPFR sur tampons réutilisés — mais ne
JAMAIS former `fl(x²) − fl(y²)` (double arrondi) si l'on veut les bits de
`mpc_sqr`.

**Types à racine / sinus / division (2026-11-19)** — f64 : Multibrot
DEMI-entier (défaut 2,5) par `z^k·√z` algébrique (même branche que `powf`,
signe de ±0 sur l'axe réel négatif compris) : ×2,1-2,6 ; sinus complexe
`csin` : cf. `vsin.rs` ; Nova a le raccourci des cycles exacts. Juges GMP de ces
types (`gmp.rs::MpfrOps`, tampons MPFR réutilisés + `MpcCycle` + puissances
entières par multiplications) : Magnet M accueil 32 → 1,2 s, Multibrot
Julia bord 135 → 2,2 s, Mandelbrot Sin accueil > 150 → 8 s — des scènes de
l'axe `types` jusque-là `gmp:timeout` deviennent jugeables. `MpfrOps::mul`
rend les bits de `mpc_mul` (verrou) ; division, racine et sinus sont à
quelques ulp, non correctement arrondis. ⚠️ MPFR ne sous-déborde pas :
l'intérieur de Mandelbrot Sin tend vers 0 sans l'atteindre, le raccourci de
cycle ne mord jamais et `mpfr_sinh_cosh` travaille à p + log2(1/|t|) bits
(~600 µs/itération) — d'où le raccourci du sinus d'argument minuscule.
⚠️ Le `ns/px·it` de Pickover n'a pas de sens (sa sortie « itération » est
une valeur de piège). Ces boucles étaient bornées par la LATENCE : elles
passent toutes par lots (`render/scalar_batch.rs`).

**Itération GMP de l'orbite** (`orbit.rs::fast_sqr_scratch`, Mandelbrot
mono-phase) : `re' = (re+im)(re−im) + cr`, `im' = 2·re·im + ci` en 2
multiplications MPFR à tampons réutilisés, au lieu de `mpc_sqr` (arrondi
correct de z² exact, ~700 ns à 676 b contre ~410). Les deux sont des
pseudo-orbites de même précision, aucune n'est « plus vraie » (écarts au juge
×4 équivalents) ; 31/38 cas du corpus pixel-identiques, 25 goldens
inchangés. Dragon : orbite −35 %, total −12 %. `FRACTALL_ORBIT_FAST_SQR=0`
revient à `mpc_sqr` (A/B).

**Orbite sur plusieurs cœurs** (`perturbation/orbit_par.rs`, 2026-11-06 ; trois
carrés sur trois cœurs depuis le 2026-12-27, mesures ci-dessous à deux) :
l'orbite de référence est le seul travail strictement séquentiel du rendu et
c'est ELLE qui fait le temps des zooms très profonds (corpus à 64² :
triangle 14 s sur 17, wfs_extended 16 s sur 19). Les deux multiplications du
pas sont indépendantes : `im' = 2·re·im + ci` part sur un fil assistant
(attente active, `Float` transférés par une case — aucun `unsafe`) pendant
que le fil appelant calcule `(re+im)(re−im)`. Mêmes opérations MPFR ⇒ orbite
**identique au bit près** (verrou `par_sqr_matches_serial_step_bit_for_bit`).
Garde-fous : reprise de la tâche si l'assistant ne l'a pas prise ; fenêtre
série à doublement exponentiel, assistant endormi, quand la machine est
saturée ; seuil de précision (sous ~2000 bits la synchronisation coûte plus
que la multiplication épargnée). ⚠️ `rayon::join` ne convient PAS ici
(mesuré ×0,14-0,67) : une itération dure ~1 µs, un réveil de fil 10-50 µs.
⚠️ **Une tâche se RÉCLAME par `compare_exchange`** (`POSTED → TAKEN` côté
assistant, `POSTED → IDLE` pour la reprise) et seul le gagnant vide la
case : la première version agissait sur un état LU plus tôt et pouvait
laisser l'appelant attendre `DONE` pour toujours (blocage trouvé à la
relecture le jour même, verrou
`claimed_handoff_survives_preemption_at_every_step`). Mesuré au calme :
×1,1 à 2 800 bits, ×1,4 à 5 000, ×1,8-1,9 au-delà de 10 000 (e8000 total
1,28 → 0,69 s) ; neutre au seuil.
Banc : `cargo run --release --example bench_orbit_join -- <bits> <iters>`.

**Cache de table BLA** (`delta.rs`, `GLOBAL_BLA` + thread-local) : clé =
identité de l'orbite (**adresse + longueur + empreinte de contenu**, cf.
`OrbitIdentity`) + `c_norm` + empreinte de la formule hybride/opcodes
(`[M,M]` et `[M]` ont la même orbite primaire) + type/puissance/seuil/tier dd. ⚠️ Ni l'adresse
seule (une orbite libérée puis une autre réallouée au même endroit
retrouverait la table de l'ancienne) ni l'oubli de `c_norm` (orbite
réutilisée pour une vue plus large → rayons de merge sur-permissifs) ne sont
acceptables : verrou `bla_cache_key_follows_orbit_content_and_view_radius`.
⚠️ **Ne JAMAIS construire la table sous `GLOBAL_BLA`** (blocage fermé le
2026-12-25) : le build est parallèle dès 65 536 points, le worker qui le tenait
volait un pixel redemandant le verrou et tout le pool s'endormait — la
correction du path standard (`recompute_pixels_cpu`, seule boucle sans
préconstruction) figeait la CLI une fois sur 12 à 23 sur seahorse 1e7 à fort
plafond, y compris avant la nuit du 24. Build hors verrou, `prewarm_bla_entry` avant
TOUTE boucle pixel, tables des rendus en cours retrouvées par `Weak`. Verrou
`parallel_bla_requests_never_deadlock`. Un score du harness qui n'avance plus
sans consommer de CPU = chercher un blocage, pas relancer.
Le chemin par pixel ne clone PAS l'`Arc` de l'entrée (poignée `Rc` par
thread) et ne compile pas de `Formula` : sur les vues peu chères c'était
jusqu'à 85 % du temps pixel. Règle générale tirée de cette nuit : **rien de
ce qui est constant sur le rendu ne doit être recalculé dans
`try_bytecode_unified_path`** — `effective_pixel_size` y relisait les spans
HP en GMP à chaque pixel au-delà de 1e308 (mémo depuis, verrou
`hp_pixel_size_memo_follows_its_key`) ; l'outil pour le voir est
`harness.py hotspots`.

**Table BLA conformale PARESSEUSE** (`bla.rs::LazyBlaTable`, 2026-11-19) :
la table legacy n'est lue qu'en repli hors bytecode ; elle n'est plus
construite qu'à la première lecture (sonde seahorse 1e7 à 160 000 it. :
0,37 s → 0 ; e8000 −0,1 s). ⚠️ Ne jamais construire une table DANS
`OnceLock::get_or_init` ni sous un Mutex quand la lecture peut venir d'un
worker rayon : le build est parallèle, le thread constructeur peut voler une
tâche pixel qui relit la cellule → ré-entrée, blocage. Construire hors
verrou puis `set` (le premier gagne) ; les chemins qui la liront à coup sûr
la pré-construisent hors boucle ; la construire AVANT
`strip_orbit_arrays_for_compress` (qui vide `z_ref_f64`).
`FRACTALL_CONFORMAL_BLA_EAGER=1` (A/B).

**Orbite PROLONGÉE** (`orbit.rs::OrbitTail`, `compute_reference_orbit_
resuming`, 2026-11-19) : quand seul le plafond monte (sonde d'itérations,
auto-ajustement, GUI), la boucle GMP reprend à la fin de l'orbite du cache
au lieu de repartir de 0 — vue intérieure 1e300, sonde 76k → 304k → 1,2 M :
10,2 → 7,6 s. Identique au bit près à une orbite fraîche (verrou
`resumed_orbit_matches_fresh_orbit_bit_for_bit`). Périmètre : Mandelbrot non
hybride, sans orbite dense / compression / Brent.
⚠️ La boucle GMP ne porte d'un tour à l'autre que z et dZ/dC : tout nouvel
état porté par la boucle doit entrer dans `OrbitTail` (ou exclure la
reprise). `FRACTALL_ORBIT_RESUME=0` (A/B).

**Cache d'orbite** (`ReferenceOrbitCache`) : orbite + BLA réutilisées si même
centre / type / précision. ⚠️ Le cache retient le plafond DEMANDÉ à sa
construction (`requested_iteration_max`) : le relèvement du plafond du rendu
à `cache.iteration_max` ne vaut que pour l'auto-ajustement de la série, donc
seulement si la vue demande au moins autant — un cache bâti à 5000 puis
réutilisé à 2000 (GUI) rendait TOUS les pixels au plafond du cache (défaut
ancien fermé le 2026-11-20, verrou
`lowering_the_cap_with_a_reused_orbit_matches_fresh_render`). **Séquences à
état verrouillées** (`render/stateful_tests.rs`, 2026-11-20 : une séquence
par le dispatcher avec le MÊME `orbit_cache`, dernière frame comparée à un
rendu frais, juge GMP quand les références diffèrent) — trois défauts de
`is_valid_for` fermés : `find_nucleus` basculé cache gardé (2532/2560 px
faux : champ `find_nucleus` du cache), `use_dd_tier` basculé (frame rendue
en f64 sans le dire : exige `has_dd()`), graine Julia décalée de quelques
ulp (tolérance 1e-15 → comparaison EXACTE, aussi dans `can_subset_reuse`).
⚠️ Un test de séquence sur une vue sans structure ne prouve rien :
`assert_structured` (≥ 20 comptes distincts). ⚠️ Tout réglage qui change
l'orbite ou ce qu'elle porte doit entrer dans `is_valid_for`. **Cache à
nucleus reconnu par les ENTRÉES de la recherche** (`NucleusSearchKey` :
centre de vue en décimal complet, échelle exacte, précision, plafond,
période trouvée) — son centre étant le nucleus, il était rejeté à chaque
passe (2e rendu e30 : 0,60 → 0,14 s). Plafond : période p trouvée ⇒ tout
plafond ≥ p ; rien trouvé ⇒ seulement ≤ celui de la recherche. PAS de
tolérance sur le span (la période dépend de l'échelle). ⚠️ **Auto-ajustement
de la série et plafond** (fermé le 2026-11-20) : un cache bâti à 200 sans
ajustement puis servi à 40 différait du frais (qui relève 40 → 160) — 733 /
20 480 px sur c = i, span 4e-10, 640×32. Le rendu sur cache REJOUE la
décision du rendu frais (`orbit.rs::auto_adjusted_cap` sur le préfixe de
l'orbite ; heuristique en un seul exemplaire : `SeriesPolicy`,
`build_validated_series`, `auto_adjust_next`) et refuse le cache s'il ne
couvre pas le plafond effectif ; `cache_lift` = ce plafond. Verrou
`auto_adjusted_cache_serves_only_its_requested_cap`. Restent : la série est
revalidée à chaque rendu sur cache dont plafond/géométrie ≠ build (coût GUI
non mesuré) ; GPU et `std_reliability` gardent l'ancienne enveloppe. ⚠️ **Régime atom-domain** (`is_valid_for` +
`can_subset_reuse` → `atom_regime_scale_mismatch`) : la troncature atom-domain
de la référence dépend de l'ÉCHELLE de vue (`atom_radius_sqr = span_vue²`), donc
une référence est baked à son span de construction. En zoom profond
(`pixel_size < 1e-13`) une référence bâtie à une échelle différente (±1/16) est
INVALIDÉE (rebuild) — sinon sa troncature ne correspond pas à un build frais →
bruit sel-et-poivre (~1.7 % px) sur le rendu inter-frame (bug corrigé 2026-07-16 ;
le pan à profondeur fixe garde span constant → réutilisation préservée). N'affecte
que la réutilisation GUI multi-frame ; les rendus single-shot (CLI/quality/harness,
`cache=None`) ne consultent jamais ces prédicats.

## Paramètres perturbation

| Champ | Description | Défaut |
|-------|-------------|--------|
| `bla_threshold` | seuil delta BLA | 1/2²⁴ ≈ 5.96e-8 |
| `bla_validity_scale` | multiplicateur rayon BLA | 1.0 |
| `glitch_tolerance` | seuil `\|δ\|²>tol²·\|Z\|²` → GMP (chemin legacy) | 1e-4 |
| `series_order` | ordre série (0 = off) | 2 |
| `max_perturb_iterations` | cap pas DIRECTS par pixel (⚠️ voir note) | 1024 |
| `max_bla_steps` | cap pas BLA par pixel | 1024 |
| `use_reference_precision_formula` | formule C++ F3 | true |
| `use_bytecode_engine` | path unifié BLA mat2 + rebasing F3 | true |
| `use_dd_tier` | tier double-double ~106b Mandelbrot deep (float128-like, table BLA dd `bla_dd.rs`) | false |
| `find_nucleus` | nucleus Mandelbrot avant orbit | false |
| `jitter_scale` | amplitude AA sous-pixel (px) | 0.0 |
| `aa_subpixel_offset` | offset AA uniforme transitoire legacy (`#[serde(skip)]`) | `[0,0]` |
| `aa_jitter` | sample AA par pixel `Some((k,scale))` (`#[serde(skip)]`, décorr. Cranley-Patterson F3, prioritaire) | `None` |
| `rotation` | degrés CCW, mat2(cos,-sin,sin,cos) | 0.0 |

⚠️ **`max_perturb_iterations` / `max_bla_steps` : clampés à `≥ iteration_max`**
dans `render_perturbation_with_cache` (chemin commun). Comme `iters_ptb ≤ n <
iteration_max`, un cap < iteration_max ne fait que tronquer les pas directs tôt →
compte d'itération ~radial ⇒ **anneaux concentriques** (cf. cusp -0.75 : défaut
1024 < ~1700 requis). Le défaut 1024 reste le champ utilisateur, mais le clamp
garantit l'absence de troncature parasite. F3 met `maximum_perturb_iterations =
iterations`. Le loader TOML faisait déjà `= iters` ; le clamp couvre GUI + CLI
non-TOML.

**Escape radius** : champ `bailout`. Défaut **25** (`bailout_sqr=625`,
`const ESCAPE_TIME_BAILOUT`, `definitions.rs`) pour la famille escape-time
bytecode+perturbation — aligné F3 (`escape_radius=625`). Les types à sémantique
d'évasion particulière (Newton, Magnet, Sin, Nova, Pickover, densité, vectoriel,
AlphaMandelbrot) gardent leur propre bailout (souvent 4). Configurable par
pixel via `--bailout`/PNG.

**Anti-aliasing multi-sample** (`fractal/jitter.rs`) : chaque sample jitère le
mapping pixel→c d'un offset sous-pixel low-discrepancy (Halton `radical_inverse`
+ tente `triangle`, port F3 `hybrid.h`), moyenne des rendus colorisés en RGB.
**Décorrélation Cranley-Patterson PAR PIXEL** (`jitter::pixel_offset`, port fidèle
F3 `jitter` `hybrid.h:62`) : chaque pixel reçoit une rotation
`h = burtle_hash(j·w+i)/2³²` ajoutée à la valeur de Halton avant la tente → les
pixels voisins tirent des sous-positions **décorrélées** (dithering), supprimant
l'aliasing corrélé du schéma per-frame uniforme à **bas N**. Porté par le champ
transitoire `aa_jitter: Option<(k, scale)>` (prioritaire sur `aa_subpixel_offset`
uniforme legacy), appliqué au mapping des paths CPU (f64/GMP/perturbation
f64/exp/dd). ⚠️ Gaté `aa_jit.is_some()` → **hors AA bit-identique** (goldens
pixel-exact). Le sample `k=0` est aussi jitteré (fidèle F3), et le point
dégénéré `v=0.5` de `triangle` n'est plus jamais atteint. CLI
`--aa-samples N`/`--jitter-scale` (boucle dans `main.rs` via
`io::png::colorize_to_rgb` + `save_png_rgb_with_metadata`) ; GUI : dropdown **AA**
(accumulation après les passes, `RenderMessage::AaProgress`). CPU uniquement.

## Couleur

**27 palettes** (index 0-26) — Fire, Ocean, Forest, Violet, Rainbow, Sunset,
**Plasma** (défaut), Ice, Cosmic, Neon, Twilight, Emboss, Waves, SynthRed,
LightYears, Blues, Coffee, Classic, Dimensions, Earth, FireIce, Habs, Jays,
Slice, Stardust, Strobe, SynthBlue.

**3 espaces couleur** (`color_models.rs`) : RGB, HSB (circulaire),
LCH (CIE Lab, perceptuellement uniforme).

**15 modes coloring** (`OutColoringMode`) : Iter, IterPlus{Real,Imag,
RealImag,All}, BinaryDecomposition, Biomorphs, Potential,
ColorDecomposition, **Smooth** (défaut), OrbitTraps, Wings, Distance,
DistanceAO, Distance3D.

**4 orbit traps** (`orbit_traps.rs`) : Point, Line, Cross, Circle.

### ⚠️ Colorisation UNIQUE CLI ↔ GUI (invariant, 2026-08-13)

**Une seule** boucle de colorisation : `io::png::colorize_buffers(params,
iterations, zs, distances, orbits, width, height)`. `gui::colorize_buffer`
n'en est qu'une enveloppe (dimensions explicites : la GUI colorise aussi des
TUILES). Enveloppes de haut niveau : `colorize_to_rgb` (sans canaux annexes,
réservée à l'AA multi-sample qui n'en produit pas) et
`colorize_to_rgb_with_extras` (**à utiliser dès que le path dispose des
canaux**).

Le dispatcher renvoie 4 buffers : `(iterations, zs, orbits, distances)`. Les
deux derniers sont CONSOMMÉS par la colorisation — `distances` par
Distance/DistanceAO/Distance3D, `orbits` par OrbitTraps/Wings. Les jeter fait
retomber ces 5 modes **silencieusement sur Smooth** (aucune erreur, image
plausible mais fausse) : c'était le bug de la copie CLI, qui passait
`None, None, false` en dur. Même cause pour Anti-Buddhabrot, absent du test
`is_buddhabrot` côté CLI → colorisé comme un escape-time (densité maximale
⇒ `iter == iteration_max` ⇒ noir).

**Colorisation VÉRIFIÉE** (G5, 2026-08-24) : `io::png::colorize_output(
params, &RenderOutput) -> Result<Vec<u8>, String>` est le point d'entrée à
privilégier pour une sortie plein cadre — il vérifie via
`render::output::required_channels` que les canaux requis par
`out_coloring_mode` (Distance* → `distances`, OrbitTraps/Wings → `orbits`)
sont PRÉSENTS, et renvoie **Err** sinon (au lieu de l'image
plausible-mais-fausse). Câblé : CLI (PNG final + samples AA + `--from-map`),
HQ GUI, `colorize_keyframe` vidéo (+ refus au PLAN d'un manifest
`outcoloring distance` sans `distance_estimation`). Le CLI couple
mode→flags (`--outcoloring distance` ⇒ `enable_distance_estimation`, parité
GUI). Les paths d'affichage GUI (tuiles, recolor, previews) restent sur
`colorize_buffers` non-vérifié (tolérance interactive).

**Invariant mode → canaux UNIQUE** : `render::ensure_required_channels(
&mut params)` (`render/output.rs`) pose `channels ⊇ required_channels(params)`
— à appeler à CHAQUE frontière de rendu (CLI, GUI fenêtre, export HQ via la
fonction pure `gui::hq_render_state::hq_render_params`, preview Julia). Ne pas
le refaire à la main : la règle a existé en trois copies, et l'export HQ ne
l'appliquait pas (4K en mode Distance → colorisation vérifiée en erreur). Le
plan vidéo garde son REFUS explicite (canal `orbits` non persisté).

**Ne JAMAIS** réécrire une boucle de colorisation ailleurs ni appeler
`color_for_pixel_with_lut` directement depuis un path de sortie : une
divergence colorisation = un PNG qui ne ressemble pas à l'écran. Verrous :
`io::png::tests::{antibuddhabrot_colorizes_as_density_like_buddhabrot,
distance_channel_changes_distance_mode_output,
colorize_output_refuses_dropped_required_channel}`.

## Transformations de plan (XaoS-style)

| ID | Nom | Formule |
|----|-----|---------|
| 0 | Mu | c |
| 1 | Inversion | 1/c |
| 2 | InversionShifted | 1/(c + 0.25) |
| 3 | Lambda | 4·c·(1-c) |
| 4 | InversionLambda | 1/(4·c·(1-c)) |
| 5 | InversionLambdaMinus1 | 1/(4·c·(1-c)) - 1 |
| 6 | InversionSpecial | 1/(c - 1.40115) |

## Types de fractales (`--type N`)

| ID | Type | Algo |
|----|------|------|
| 1  | Von Koch | vectoriel |
| 2  | Dragon | vectoriel |
| 3  | Mandelbrot | **bytecode + perturbation** |
| 4  | Julia | **bytecode + perturbation** |
| 5  | Julia Sin | f64 / GMP |
| 6  | Newton | f64 / GMP |
| 7  | Phoenix | f64 / GMP |
| 8  | Buffalo | bytecode |
| 9–12 | Barnsley/Magnet (Julia + Mandelbrot) | f64 / GMP |
| 13 | Burning Ship | **bytecode + perturbation** |
| 14 | Tricorn | **bytecode + perturbation** |
| 15 | Mandelbulb | f64 / GMP (3D) |
| 16 | Buddhabrot | densité |
| 17 | Lyapunov | spécial (6 presets) |
| 18 | Perpendicular Burning Ship | bytecode |
| 19 | Celtic | bytecode |
| 20 | Alpha Mandelbrot | f64 / GMP |
| 21 | Pickover Stalks | f64 / GMP |
| 22 | Nova | f64 / GMP |
| 23 | Multibrot | bytecode (puiss. entières) sinon f64/GMP |
| 24 | Nebulabrot | densité |
| 25–30 | Julia variants (BS/Tricorn/Celtic/Buffalo/Multibrot/PerpBS) | bytecode |
| 31 | Alpha Mandelbrot Julia | f64 / GMP |
| 32 | Mandelbrot Sin | f64 / GMP |
| 33 | Anti-Buddhabrot | densité |

**Paires Mandelbrot ↔ Julia** (preview + touche `J`) : Mandelbrot↔Julia,
Barnsley↔Barnsley Julia, Magnet↔Magnet Julia, Burning Ship↔Burning Ship
Julia, Tricorn↔Tricorn Julia, Celtic↔Celtic Julia, Buffalo↔Buffalo Julia,
Multibrot↔Multibrot Julia, PerpBS↔PerpBS Julia, Alpha Mandelbrot↔Alpha
Mandelbrot Julia, Mandelbrot Sin↔Julia Sin.

## CLI (résumé — voir README pour la liste complète)

```
fractall-cli --type N --output FILE [OPTIONS]

  --type / --width / --height
  --center-x / --center-y (f64) ou --center-x-hp / --center-y-hp (string HP)
  --zoom EXPR (notation scientifique OK, ex: 1.41e219)
  --iterations N|auto     # ordre : N explicite → N ; `auto` explicite → sonde
                          #   (même sur une valeur --toml/--from-png) ; absent
                          #   + valeur de --toml/--from-png → cette valeur ;
                          #   absent sinon → sonde wisdom_iter si
                          #   `auto_iterations_applicable`, défaut du type
                          #   sinon. Sonde : ligne stderr « Iterations: auto →
                          #   N (…) », orbite réutilisée par le rendu, PNG =
                          #   valeur numérique finale (--from-png ne resonde pas)
  --algorithm auto|f64|perturbation|gmp
  --precision-bits N
  --palette 0-26 / --color-repeat N / --outcoloring MODE
  --aa-samples N          # AA multi-sample jitteré (1 = off), CPU only
  --jitter-scale F        # amplitude jitter sous-pixel (px, défaut 1.0)
  --plane N (0-6)
  --rotation DEG          # F3-style mat2 rotation, degrés CCW (CPU + GPU bytecode)
  --find-nucleus          # Mandelbrot nucleus refine (atom-domain)
  --dd-tier               # tier double-double ~106b (spirales deep sensibles)
  --no-bytecode           # désactive bytecode (debug)
  --gpu / --no-gpu        # override device ; sinon AUTO (wisdom::select_device,
                          #   G9.5 : benchmark machine + garde-fou correction —
                          #   GPU seulement plage deep both-perturbation)
  --enable-distance-estimation / --enable-interior-detection
  --multibrot-power F / --lyapunov-preset NAME
  --julia-re F / --julia-im F   # graine c des types Julia (ex. --julia-re=-0.8
                          #   --julia-im=0.156) ; ignorée ailleurs
  --toml FILE             # charge real/imag/zoom/iterations/rotate/phases/
                          # opcodes + blocs [[formula]] F3 natifs
                          # format léger rust-fractal-core
  --from-png FILE.png     # re-rend la vue EXACTE d'un PNG fractall (touche S
                          # GUI ou sortie CLI) ; --type non requis. Toute
                          # option EXPLICITE écrase la valeur du PNG (les
                          # options à défaut sont des Option<…>, les drapeaux
                          # bool n'agissent que posés). Resize : centre et
                          # span_y (chaînes HP) intacts, span_x(_hp) dérivé
                          # du nouveau ratio en HP ; une seule dimension ⇒
                          # l'autre suit le ratio du PNG. Logique pure :
                          # `io::png::params_for_rerender` +
                          # `ViewHp::resize_keep_vertical_span` ; overrides :
                          # `main.rs::resolve_params` (testé). AA non persisté.
  --opcodes "SQR ADD…"    # formule opcodes F3 (rot{DEG} incl.), prioritaire
                          # sur --phases ; ex. "sqr rot{30} add"
  --wisdom-bench          # bench machine (G9.2) : débits par technique →
                          # ~/.config/fractall/wisdom.toml (--output non requis)
```

## GPU (wgpu)

- `mandelbrot_f32.wgsl`, `julia_f32.wgsl`, `burning_ship_f32.wgsl` — paths
  legacy f32 par type
- `perturbation.wgsl` — **kernel perturbation F3-strict en f64 natif**
  (2026-07-15, G9.4) : port de `pixel_loop.rs::iterate_pixel_unified_
  mandelbrot` (n/m séparés, rebasing strict, anti-over-skip BLA, PAS de
  glitch detection), buffers zref/BLA f64, span/offset en paires hi/lo f32.
  Exige `Features::SHADER_F64` (NVIDIA/AMD/Intel/llvmpipe OK ; **Metal NON**
  → pipeline absente → fallback CPU). ⚠️ Le double-float 2×f32 est
  IMPOSSIBLE en WGSL : naga/drivers réassocient les EFT (two_sum → 0, fma
  non-fusionné) — diagnostic : `cargo run --release --bin df64_gpu_probe`.
  Gate host : `ref_len-1 ≥ iter_max` sinon fallback CPU (réfs tronquées).
- `bytecode_kernel.wgsl` — runtime bytecode unifié (P3.1 Task 7). Applique la
  matrice K (rotation/transform) au mapping pixel→c, parité CPU/F3.

- `perturbation_f32.wgsl` — **kernel perturbation à mantisse f32 + traqueur
  de fiabilité** (G9.6) pour les GPU SANS `SHADER_F64` (Metal/Apple Silicon)
  — forçable `FRACTALL_GPU_PERTURB_F32=1`. Mandelbrot/Julia, span ≥ 1e-28.
  Pixels `flags=2` (non fiables) recalculés sur le CPU
  (`perturbation::recompute_pixels_cpu`, mêmes plafonds que le plein cadre —
  sans `with_uncapped_perturb_limits` ils sortaient à 1024) ; frame entière
  CPU au-delà d'un seuil qui dépend du chemin CPU concurrent (0,45 s'il
  ferait de la perturbation, 0,25 s'il ferait du std f64). **Mesuré sur
  Metal (Apple M4, 2026-11-06)** : PASS vs GMP de 1e4 à 1e20 ; 4-13× le CPU
  sur les scènes à < 1 % de pixels renvoyés (e13, e17, minibrot e18),
  1,3-2,3× sur les spirales à 27-42 % ; perd sous 1e12 (CPU en std) ; le
  coût est dominé par la correction CPU, pas par le kernel. Sonde BLA
  ASCENDANTE dans le kernel (le rayon ne croît pas avec le niveau ; ×4 sur
  le temps kernel, sorties identiques au bit — non portée dans
  `perturbation.wgsl` f64, non testable sur Metal). `cabs_small` : modules
  mis à l'échelle 2⁵⁶ (|δ|² sous-débordait en f32 au-delà de ~1e19). Routage
  Auto : clés wisdom `gpu_perturb_f32` vs `cpu_perturb_f64_mid` (MÊME vue des
  deux côtés), donc seulement après `fractall-cli --wisdom-bench` sur la
  machine. Outil : `fractall-quality gpu-bench`. lavapipe vs GMP : **PASS** max_diff 1 à 1e4/3e5/1e6/
  e13 (kernel f64 : WARN max_diff 442 à 1e6), mais 11-16 % de pixels
  renvoyés au CPU sur le bord chaotique seahorse (0,2 % à e13 ; 1e8 → CPU
  entier).

**Rotation/transform** : seul le path bytecode applique K sur GPU. Les autres
paths GPU (perturbation, shaders f32 dédiés) retombent sur le CPU quand
`transform_matrix().is_some()` (garde-fou anti-sortie-non-tournée).

Le path perturbation GPU (f64) est vérifié par `gpu-suite` jusqu'à **1e30**
(G9.4b, 2026-07-15) : le kernel gère les réfs tronquées comme le CPU (wrap
périodique + rebase-at-end atom-domain + guard BLA `lands_on_ref_end`) ; seule
la réf tronquée par ESCAPE retombe en CPU (per-pixel GMP requis). Range borné
à zoom ≲ 4e37 par le transport span f32 hi/lo (gate `GPU_SPAN_F32_MIN`). Perf
e30 1024² : GPU ~2× plus lent que CPU f64 16t (GeForce f64 1:64) — l'intérêt
du kernel deep est la CORRECTION (div 3e-4 là où le CPU f64 fait 0.034 sur
scène ultra-sensible, cf. TODO 9.4/9.6), pas la vitesse. **Backend** : macOS
Metal (sans SHADER_F64 → perturbation sur CPU) ; Linux Vulkan (prioritaire),
puis OpenGL ; Windows DX12 / Vulkan.

## GUI (`FractallApp`)

### Menu Type
- Racine : Mandelbrot, Barnsley Mandelbrot, Magnet Mandelbrot, Burning
  Ship, Perp. Burning Ship, Tricorn, Celtic, Buffalo, Multibrot, Alpha
  Mandelbrot, Mandelbrot Sin.
- **Hybride (séquence)** (G4 jalon 5c) : éditeur de séquence multi-phase —
  ➕ par type (M/BS/Tricorn/Celtic/Buffalo/PerpBS/Multibrot), ⌫/🗑,
  « Appliquer » (≥ 2 phases) → `apply_hybrid_sequence()` (reset params
  convention Mandelbrot + `hybrid_phases` + `start_render`, GPU off). Le label
  du menu affiche « Hybride: M⊕BS » quand actif ; choisir un type normal
  désactive (default_params → `hybrid_phases: None`). Drag-and-drop d'un PNG
  hybride restaure la séquence via les métadonnées.
- **Julia all** (dossier) : toutes les variantes Julia.
- Mandelbulb, Julia Sin, Newton, Phoenix, Pickover Stalks, Nova après séparateur.
- **Densité** : Buddhabrot, Nebulabrot, Anti-Buddhabrot.
- **Lyapunov** : 6 presets.
- Von Koch / Dragon : CLI uniquement (`--type 1/2`).

### Fonctionnalités
- Rendu progressif multi-passes (preview → full).
- Recolorisation asynchrone (versioning pour ignorer les résultats obsolètes).
- Cache orbite + BLA entre re-rendus.
- **Réutilisation pixels inter-frame XaoS** (G10.4, `fractal/xaos.rs`) : en
  pan/zoom sans rotation, les colonnes/lignes de la frame précédente
  matchées à ≤ 0.5 px (positions vraies trackées `col_err`/`row_err`, aucune
  dérive cumulée) sont copiées au lieu d'être recalculées (~×40 en pan) ;
  param `xaos: Option<&XaosMap>` du dispatcher unique (CLI/quality/HQ/AA =
  `None`). **Zoom (2026-07-16)** : matching INJECTIF par axe (une colonne
  source → au plus une cible) — garantit ≥ (1−a)·n colonnes fraîches par axe
  en zoom-in (fin de l'« écho pur » du zoom ×2 aligné qui ne calculait RIEN
  et retardait l'image exacte), no-op en pan/zoom-out/previews. Raffinement
  exact silencieux à l'idle (400 ms, sans indicateur visible, déclenché seulement si
  erreur réelle > ε) via `build_refine_map` : map identité à tolérance
  exacte sur l'**erreur PAR PIXEL** — conserve tout pixel dont l'erreur ≤ ε,
  recalcule les approximations → cycle zoom ×2 écho+refine ≈ 99 % d'un
  rendu frais (image visible à ~0.8×, vs 148 % en refine total).
  ⚠️ **Erreur PAR PIXEL** (`XaosSourceFrame::err`, 2026-08-23) : un modèle
  par axe (`col_err` = « toute la colonne est décalée ») est FAUX sur une
  frame mixte — ce qu'est TOUTE frame d'écho zoom-in (colonnes fraîches par
  injectivité) : l'erreur cachée croissait géométriquement en molette
  continue (0,48 → 1,5 px en 6 crans). `col_err/row_err` ne sont plus que
  des hints de sélection ; `XaosMap` porte jusqu'à deux candidats par axe
  (hinté = pixels copiés, nominal = pixels frais), injectivité par variante,
  décision de copie PAR PIXEL dans `source_index` (verrou
  `continuous_anchored_zoom_keeps_true_error_bounded`). La transformée
  frame→frame est en précision DYNAMIQUE
  (−log2(span)+96 : à 256 b fixes, Δcentre d'un zoom ancré disparaissait
  au-delà de ~1e74, verrou `deep_anchored_zoom_transform_sees_off_center_
  delta`). **Plus de réutilisation grossière inter-passes côté GUI**
  (progressif ET HQ) : le pixel (i/r, j/r) copié a son centre décalé de
  (r−1)/2 px → treillis 1/16 de pixels faux (559/65536 mesurés) que XaoS
  marquait exacts. Une passe intermédiaire (1/16) ne remplace jamais une
  frame source plus résolue ; `glitch_ratio` est calculé sur les pixels
  CALCULÉS (les copies diluaient le ratio → escalade dd sautée).
  Frame source stockée par passe CPU uniquement (jamais GPU f32, jamais une
  passe écho-pur — aucune information nouvelle, dégraderait la source en
  copies de copies). Compatibilité = fingerprint JSON des params
  non-géométriques. Boucles pixel : point d'entrée unique
  `XaosMap::source_index(i, j)` (sémantique produit vs union).
  ⚠️ **Invariant : écho XaoS et reuse basse-résolution inter-passes sont
  mutuellement EXCLUSIFS** (dispatcher + `render_perturbation_with_cache`) :
  le `reuse` copie des centres décalés de (ratio−1)/2 px, ce qui
  contaminerait les pixels que le map déclare FRAIS/exacts (verrou
  `echo_pass_ignores_coarse_pass_reuse`) — et la GUI ne passe plus JAMAIS
  de `reuse` (cf. ci-dessus). Les passes
  intermédiaires écho-pur sont SAUTÉES (le warp G10.1 affiche déjà le même
  contenu, en plus net — supprime le pompage flou preview→full en
  navigation) ; la passe finale tourne toujours. Diagnostics :
  `xaos_pan_speedup_diagnostic`, `xaos_zoom_cycle_diagnostic` (`--ignored`).
- **File de tuiles priorité-centre** (G10.5, `render/tiles.rs`) : les 4
  boucles pixel CPU (f64/GMP/perturbation/perturbation-GMP) tournent sur une
  work-queue de tuiles (16/32/64 px, ≥ 8/thread) ordonnée par distance au
  curseur (`hover_norm`, centre sinon) — file atomique `fetch_add` (l'ordre
  rayon natif disperse les fronts). Param `tiles: Option<&TileOpts>` du
  dispatcher unique (CLI/quality/HQ/AA/refine = `None` ; l'ordre ne change
  AUCUN pixel, verrou `tiled_render_identical_across_priorities`). Streaming
  intra-passe GUI : le sink colorise chaque tuile, la blitte sur la passe
  précédente colorisée et envoie `TileProgress` throttlé 100 ms → la zone
  sous le curseur devient nette en premier. Sans `unsafe` : segments de
  lignes disjoints par tuile (`TileGrid::split`). Gates sink : refine
  silencieux, OrbitTraps/Wings, 1re passe (pas de base). Cancel : poll par
  tuile + par ligne (GMP/perturbation) + re-check final anti-buffer-troué.
- Coordonnées HP synchronisées vers `FractalParams`. ⚠️ L'arithmétique HP des
  zooms (`zoom_hp`/`zoom_anchored_hp`/`zoom_rect_hp`/`zoom_out_hp`) utilise `hp_arith_precision()`
  (≈ `-log2(span)+96` bits, **dynamique**), PAS le `HP_PRECISION` fixe (256 b) :
  sinon le centre est arrondi au zoom (à 1e235 il faut ~783 b) → vue fausse →
  **image uniforme** après zoom. Les sync HP↔f64 gardent 256 b (f64 = 53 b).
- Sélection rectangle pour zoom (méthode préférée), switch CPU/GPU, stats.
  Clic gauche = zoom in re-centré sur le point ; clic droit = zoom out re-centré
  sur le curseur (symétrique).
- Preview Julia au survol (touche `J` pour basculer).
- **Barres (haut, état, progression)** : `horizontal_wrapped` + groupes
  insécables `wrap_group` (largeur mémorisée de la frame précédente — un
  `ui.horizontal` ne connaît sa largeur qu'après dessin et déborde sinon).
  ⚠️ Une barre ne doit JAMAIS changer de hauteur avec l'état du rendu : la
  zone image change de taille ⇒ redimensionnement ⇒ nouveau rendu ⇒ boucle
  infinie (vécu 2026-11-18). D'où la barre de progression séparée tout en
  bas (une ligne fixe) et la hauteur « collante » `sticky_bar_min/record`
  (max par largeur de fenêtre). ⚠️ eframe est en `default-features = false` :
  `clipboard` (copie sous Wayland), `system_fonts` et winit par défaut
  (décorations adwaita : titre + croix sous Wayland) sont à garder.
- Rendu haute résolution asynchrone (Window / 4K / 8K).
- Drag-and-drop PNG pour restaurer l'état. Save (S) embed metadata JSON.
- **Historique de navigation + reprise de session** (`gui/view_history.rs`,
  logique pure testée ; `app.rs` = câblage). Entrée = snapshot
  `FractalParams` complet ; « même vue » = `view_key` : params sérialisés
  MOINS les clés des groupes de préférences (color/sampling/engine/
  perturbation/channels, frontière de `params_for_type_keeping_preferences`)
  et MOINS width/height/span_x(_hp)/iteration_max (fenêtre, sage des
  itérations) → ces changements mettent l'entrée courante à jour EN PLACE.
  Empilement : `observe` à chaque frame, vue empilée une fois stable
  `SETTLE` = 600 ms hors geste (bouton maintenu, sélection, inertie,
  `xaos_nav_dragging`) → une rafale de molette / un pan = UNE entrée ; rien
  en mode preview Julia ; changement de scène (type, preset Lyapunov,
  hybride, J, plan, PNG/TOML déposé, reset 0) → `on_new_scene` →
  `commit` immédiat (fige d'abord la vue en attente). Naviguer après un
  retour tronque l'avant ; borne 200. Restauration (`restore_params`) : même
  scène (type + formule) ⇒ géométrie/itérations de l'entrée, préférences
  COURANTES ; autre scène ⇒ entrée entière. Chaînes HP du centre intactes
  octet pour octet (taille de fenêtre différente : `ViewHp::resize`). Le
  rendu repart par `start_render` ; cache d'orbite gardé dans la même scène
  (le moteur juge), vidé sinon ; XaoS non contourné ; `on_new_view` remet
  à zéro `AutoGrowGuard` / shrink en attente. Redimensionner la fenêtre
  n'empile rien (`refresh_current`). **Session** : `on_exit` écrit
  historique + curseur + case Iter Auto + taille de fenêtre dans
  `~/.config/fractall/gui-session.json` (override
  `FRACTALL_GUI_SESSION_FILE`, écriture tmp + rename) ; relue au démarrage
  (`main_gui.rs`), fichier corrompu/illisible ⇒ vue par défaut sans panique ;
  `fractall-gui --fresh` l'ignore (et l'écrase à la sortie).

### Raccourcis clavier

| Touche | Action |
|--------|--------|
| F1–F12 | Type fractale (F1=Mandelbrot, F2=Julia, F3=JuliaSin, …, F12=Tricorn) |
| C | Cycler palette |
| R | Cycler color_repeat |
| J | Bascule Julia / preview |
| S | Screenshot PNG (avec metadata) |
| +/= | Zoom avant (×1.5) |
| - | Zoom arrière (×1.5) |
| 0 | Reset vue (ignoré si focus sur champ itérations) |
| Backspace / Alt+← | Vue précédente (historique ; bouton ◀) — inactif si un champ texte a le focus |
| Alt+→ | Vue suivante (bouton ▶) |
| Enter | Valider champ itérations |
| Molette | Zoom in/out continu ANCRÉ au curseur (`zoom_anchored_hp`, ≈×1.2/cran) |
| Clic gauche + drag | Sélection rectangle zoom |
| Clic droit | Zoom arrière |
| Clic milieu + drag | Pan (jamais de zoom molette tant qu'il est maintenu) |

+/=/-/0 désactivés en mode preview Julia.

## Threading

- **Rendu progressif** : thread dédié par passe, mpsc channels.
- **Recolorisation** : thread séparé + versioning pour annuler les résultats
  obsolètes au glissement rapide du slider.
- **Rendu HQ** : thread dédié, messages `Progress/Done/Error`.
- **Parallélisme pixel** : `rayon::par_chunks_mut`. `AtomicBool` pour
  l'annulation propre.

## Quality (`fractall-quality`)

Compare le chemin perturbation à un rendu GMP pur pixel-par-pixel. Garde-fou
de régression à chaque modification de `perturbation/`.

```bash
cargo run --release --bin fractall-quality -- list
cargo run --release --bin fractall-quality -- preset seahorse-valley
cargo run --release --bin fractall-quality -- suite --width 256 --height 256
cargo run --release --bin fractall-quality -- compare --type 3 \
    --center-x-hp "-0.7436..." --center-y-hp "0.1318..." --zoom 1e10
cargo run --release --bin fractall-quality -- gpu-suite   # parité GPU↔CPU (G9.5)
```

**Parité GPU↔CPU** (`gpu-suite` / `gpu-compare`, 2026-07-15) : rend la même
vue via `GpuRenderer::render_dispatch` et la juge contre le **GMP pur**
(⚠️ PAS le CPU Auto : le f64-std diverge lui-même de ~6 % de la vérité à
5000 iters sur bord chaotique), mêmes métriques/verdicts, rapports sous
`quality-reports/gpu/` (`pert.*` = GPU, `gmp.*` = juge). Presets
`GPU_PRESETS` (échelle seahorse 1e2→1e8). **État (kernel perturbation
F3-strict f64 natif, 2026-07-15) : WARN p99=0 div ≈ 0.001 sur tout le range
perturbation 1e4→1e8 (= niveau CPU-perturbation) ; FAIL 1e2/1e3 (shaders std
f32, gap restant G9.5)**. C'est le harnais d'acceptance du kernel deep G9.4.
Les tests unitaires du bin quality tournent en CI.

**Sorties** dans `quality-reports/<preset>/` :
- `pert.png` / `gmp.png` (metadata pour drag-and-drop fractall-gui).
- `diff.png` heatmap (noir=match, rouge-jaune=divergence).
- `report.md` métriques + top 10 pixels divergents.
- `suite-summary.md` global PASS/WARN/FAIL.

**Métriques** : `|iter_pert - iter_gmp|` (max, mean, rms, p50/p95/p99),
ratio divergence (>1), `|z_pert - z_gmp|`, erreur relative, désaccord
d'échappement, temps pert vs GMP.

**Seuils défaut (recalibrés G6, 2026-07-10 — robustes au bruit de bord)** :
- **PASS** : `max_iter_diff ≤ 1` ET `div_ratio ≤ 0.001` (quasi-exact, strict).
- **FAIL** : `p99_iter_diff > 1` (divergence LARGE : > 1 % des pixels divergent
  de > 1 → vrai bug) **OU** `div_ratio > 0.01` (SYSTÉMATIQUE : offset uniforme,
  signature over-skip BLA…).
- **WARN** : sinon (divergence éparse — quelques pixels de bord au plancher f64,
  cf. e13/e17/seahorse-valley : `max` grand mais `p99=0`, `div_ratio` minuscule).

⚠️ Le gate ne FAIL PLUS sur le `max` outlier seul (ancien comportement) : un `max`
élevé sur quelques pixels DISPERSÉS = bruit inhérent, pas une régression. `max`
reste rapporté dans `report.md`. Override : `--pass-max-iter-diff`,
`--fail-p99-iter-diff`, `--warn-divergence-ratio`.

**17 presets** (`src/quality/presets.rs`) : Mandelbrot (seahorse 1e8,
activation 1e13, GMP perturbation 1e17, Misiurewicz 1e12, minibrot 1e18,
spirales profondes e30/e50/e100), Julia (seed -0.8+0.156i à 1e10, et
`julia-edge-e20` : bord HORS CENTRE à 1e20, sentinelle du rebase relatif à
`Z[0]` et du traqueur Julia), Burning
Ship antenna 1e9 (non-conformal BLA), Tricorn spiral 1e8, et frontières
lisses hors axes de pliage Celtic/Buffalo/PerpBS 1e9 (G3 2026-07-13 — les
frontières hirsutes de ces familles sont à sensibilité de précision extrême,
GMP-256 non convergé, donc non comparables).

**Perf** : GMP pur O(1e3-1e4) plus lent que perturbation, d'où la résolution
défaut 256×256. La suite peut prendre plusieurs minutes au-delà de 1e15.

**Boucle d'auto-amélioration** :
1. Après toute modif `perturbation/` : `fractall-quality suite`.
2. Lire `suite-summary.md`, identifier FAIL.
3. Pour chaque FAIL, lire `report.md` + top 10 divergents.
4. Localiser via coordonnées pixel ↔ modules `bla/delta/nonconformal/orbit`.
5. Patcher, relancer, vérifier l'amélioration.

## Référence Fraktaler-3.1

Source de vérité algorithmique. Sources versionnées dans
`fraktaler-3-3.1/src/`. Analyse complète dans `fraktaler-3-3.1/fraktaler-3-analysis.md` ;
roadmap parité + perf dans `TODO.md` (goals G1/G2).

Fichiers F3 clés à consulter :
- `hybrid.h` / `hybrid.cc` — hybrid_period (atom-domain), hybrid_center
  (Newton), hybrid_size (matrice K), hybrid_render, opcodes
- `bla.h` / `bla.cc` — blaR2 multi-niveaux, merge F3, dual-number BLA
- `engine.cc` — pipeline complet newton_thread + render_thread
- `floatexp.h` / `softfloat.h` / `float128.h` — hiérarchie de types
- `wisdom.cc` / `wisdom.h` — sélection auto de précision (TOML persistant)
- `dual.h` — propagation Jacobienne par dual-numbers
