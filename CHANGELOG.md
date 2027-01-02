# Changelog

Tous les changements notables de **fractall-rust** (renderer de fractales
deep-zoom).

Format inspiré de [Keep a Changelog](https://keepachangelog.com/fr/) et adapté :
regroupement par type (Ajouté / Corrigé / Performance / Modifié), et sections par
jalon (`Gx`) pour l'historique. Ce fichier est un résumé actionnable — le détail
technique vit dans `TODO.md`, `CLAUDE.md`, `SCORECARD.md` et l'historique git.

## [Non publié]

### Performance
- Zooms profonds de Mandelbrot sur les processeurs x86-64 avec AVX2 et FMA.
  Plusieurs cœurs calculent ensemble l’orbite de référence en virgule fixe.
  Le moteur revient à MPFR quand la précision ou la largeur l’exige.
- Les pixels voisins partagent le début de leur trajectoire, y compris au-delà
  du zoom 1e280. Sur les images de dimensions impaires, le calcul du pixel
  central peut commencer pendant celui de la référence.
- Le GPU traite les calculs en virgule fixe par tuiles et regroupe plusieurs
  itérations de Barnsley. Le processeur reprend les cas incertains.
- Coloration vectorisée et compression PNG sans perte en parallèle.
  L’écriture atomique conserve la synchronisation sur disque pour tous les rendus.

### Corrigé
- Le moteur peut désormais garantir le compte du pixel central de `wfs2`,
  `wfs4`, `wfs_extended` et `infinity`. Les limites de travail restent en place
  et le moteur signale les pixels qui les dépassent.

### Retiré
- Sources de Fraktaler-3 et mesures qui s'y comparaient : axe `parity` et ratio
  de vitesse du harness, `harness.py adjudicate`, `compare_f3.py`,
  `three_way_gmp.py`, `build_f3_linux.sh`, `build_viewer.py`, images de
  comparaison de `bench/`. L'axe `speed` mesure le temps de fractall contre la
  baseline de la machine. Les fichiers TOML de Fraktaler-3 se chargent toujours.

## [0.8.4] — 2026-11-18 — GUI pour débutants, path f64 standard juste

Regroupe aussi les sections non publiées du 2026-11-06 ci-dessous.

### Ajouté
- **GUI : historique de navigation** (◀ ▶, Backspace, Alt+←/→) et **reprise
  de session** (vue, historique, taille de fenêtre ;
  `fractall-gui --fresh` pour repartir de la vue par défaut).
- **Itérations automatiques** (le « sage », `wisdom_iter`) : par défaut en
  CLI, case « Iter: Auto » dans la GUI.
- **GUI : coordonnées compactes cliquables** (copie pleine précision) et
  bouton **📋 CLI** qui copie une commande `fractall-cli` rendant la vue.
- **`--from-png`** : re-rend la vue exacte d'un PNG fractall ;
  **`--julia-re` / `--julia-im`**.
- **GUI : déplacement au bouton du milieu maintenu** (sans zoom).
- Interface des deux GUI et messages du CLI en anglais.

### Corrigé
- **Path f64 standard faux sans rien signaler** sur les bords chaotiques à
  fort plafond (seahorse 1e10 : 7,8 % de pixels faux) : traqueur de borne
  d'erreur dans le noyau par lots, pixels signalés recalculés
  (perturbation → dd → qd → GMP). Volet `std:*` de l'axe truth :
  5 FAIL + 4 WARN → 18 PASS.
- **Vue entièrement intérieure en perturbation** : chaque pixel était
  déclaré « référence épuisée » → frame dd entière pour rien (5,0 → 0,41 s,
  image identique au GMP pur).
- **GUI sous Wayland** : copier-coller (fonction `clipboard` d'eframe),
  barre de titre et bouton de fermeture (décorations adwaita de winit),
  taille de fenêtre enregistrée dans la session.
- **GUI : barres du haut et du bas** qui passent à la ligne au lieu d'être
  coupées dans une fenêtre étroite ; progression sur sa propre barre tout en
  bas (une barre qui changeait de hauteur relançait le rendu sans fin).
- `--center-{x,y}-hp` accepte les valeurs négatives ; le zoom de la barre
  d'état suit la convention `--zoom`.

### Modifié
- Titre de fenêtre « fractall-rust v0.8.4 » ; polices système en secours
  (fonction `system_fonts`).
- Le sélecteur expérimental « Nav: Auto » est retiré au profit de la case
  « XaoS ».

## [0.8.4] (suite) — matinée du 2026-11-06 : Julia, points intérieurs, orbite sur deux cœurs

Branche `matin-20261106`. Mesures : Apple M4 10 threads, machine calme, images
comparées à l'octet ou aux itérations brutes. Détail : `TODO.md` G14.17 à
G14.21.

### Corrigé (justesse des images)
- **Julia en perturbation, vue non centrée en 0** — la référence Julia part
  du centre de la vue (`Z[0] ≠ 0`) et toutes les boucles rebasaient comme si
  `Z[0] = 0` : 92 à 99 % de pixels faux vs GMP pur dès 1e4, sur CPU et sur
  GPU. Rebase relatif à `Z[0]` sur tous les chemins (f64, tier exp, GMP,
  kernels GPU f32 et f64), formé `(Z[m] − Z[0]) + δ` — l'autre ordre rendait
  100 % de pixels faux sur une vue centrée sur un point périodique.
- **Traqueur de fiabilité Julia** actif par défaut : il restait 0,7 % de
  pixels faux non signalés sur les bords à fort nombre d'itérations ;
  correction en GMP pur sous budget.
- **Famille Mandelbrot-like à graine non nulle** (métadonnées éditées) :
  même classe de défaut (19 % de pixels faux) — jamais routée en
  perturbation, GMP par pixel au-delà de ~1e13.
- **Chemin GMP hérité** : la sortie finale rendait l'index de référence au
  lieu de l'itération absolue.

### Performance (toutes sorties identiques au bit)
- **Points intérieurs : raccourci des cycles exacts** — un point qui ne
  s'évade pas ne coûte plus `iteration_max` : dès que son état reprend bit
  pour bit une valeur déjà visitée, le compteur saute un nombre entier de
  cycles. Vue Mandelbrot par défaut 1440p ×2 ; à 20 000 itérations ×10 ;
  Magnet Julia ×51, Magnet ×15, Mandelbulb ×11, Multibrot Julia ×9,
  Newton ×5, Multibrot 2,5 ×5, Nebulabrot ×5, hybrides ×3.
- **Orbite de référence sur deux cœurs** au-delà de 2048 bits : ×1,1 à
  2 800 bits, ×1,4 à 5 000, ×1,8-1,9 au-delà de 10 000 (e8000 : 1,28 →
  0,69 s).
- **Tier quad-double** entre le double-double et le GMP par pixel : e227
  256² 3,5 → 2,35 s, golden_spider 1,0 → 0,62 s.
- **Boucles GMP pures** sans allocation ni norme pleine précision par
  itération : ×1,8 à ×2,3 (juge de la QA, corrections par pixel, rendus
  GMP) ; le score standard du harness passe de 18 à 8 minutes. Raccourci
  des cycles exacts aussi en GMP pur (vue à intérieur, 20 000 itérations,
  256 bits : ×7).
- **Traqueur de fiabilité du tier exp** : +42 % → +24 % d'instructions.

### Ajouté
- CLI : `--julia-re` / `--julia-im` (graine des types Julia).
- Harness : sondes Julia hors centre dans l'axe fuzz ; outil
  `scripts/reliability_confusion.py` ; `examples/probe_truth`.
- Preset quality `julia-edge-e20` ; quatre goldens (Julia hors centre ×2,
  intérieur à 20 000 itérations, Magnet).

### Mesuré puis écarté
- Traqueur f64 « moins pessimiste » (le terme l·ε est ce qui attrape les
  pixels faux) ; boucle f64 à deux voies (−7 % sur e50) ; entrelacement du
  pas double-double (×1,3, borné par le débit flottant) ; troncature
  atom-domain pour Tricorn / Burning Ship ; `rayon::join` pour l'orbite.

## [0.8.4] (suite) — nuit d'optimisation et de correction (2026-11-06, Apple M4)

Mesures : Apple M4 10 threads, A/B entrelacés, images comparées à l'octet ou
aux itérations brutes. Détail et chiffres par item : `TODO.md` G14.

### Corrigé (justesse des images)
- **Détecteur de fiabilité** — la troncature d'un saut BLA de `l` pas vaut
  l·ε (elle était comptée ε, sous-estimée ~40×) : le rendu par défaut avait
  des pixels faux non signalés (e227 384 à 256², golden_spider 169, dragon
  36 à 128², 12 cas du tier exp). Borne exp emballée qui retombait à
  « fiable » par débordement d'exposant ; test de détermination à l'évasion.
  Traqueur du tier exp actif par défaut.
- **Tier dd gardé** — le double-double n'est pas la vérité (seahorse 1e6 :
  un pixel à 1838 itérations pour 1598 en GMP convergé) : traqueur au niveau
  dd, second essai sans BLA, puis GMP par pixel sous un plafond déterministe
  (0,1 % des pixels, sinon avertissement explicite). Au tier exp, borne à
  exposant étendu (`reliability_dd_exp.rs`) : le traqueur f64 y restait à 0.
- **Harmonic LA** — rayon de validité 2⁻²⁴ → 2⁻⁵³ et traqueur de fiabilité
  (leaded_glass 227 pixels faux → 0 ; golden
  `mandelbrot_glitch_test_2_harmonic` régénéré deux fois : 11 pixels ≠ GMP
  pur → 1 → 0).
- **`--dd-tier` sur une formule hybride ou à opcodes** rendait un Mandelbrot
  nu (93 % de pixels faux) : prédicat unique `dd_tier_applicable`.
- **Correction dd sur orbite réutilisée** (GUI, zoom avant ancré) : le
  décalage centre − référence manquait — tous les pixels corrigés étaient
  recalculés au mauvais point (39 sur 39 sur la scène du verrou).
- **Cache de table BLA** : clé par contenu d'orbite + rayon de vue +
  formule hybride.
- **GPU f32** : sous-dépassement de |δ|² au-delà de ~1e19 ;
  `spectral_norm` qui débordait pour |A| > 1e154.
- Diagnostics : zoom affiché au-delà de 1e308.

### Performance
- **Path f64 standard par lots** (`bytecode/interp_batch.rs`, 8 voies
  entrelacées, bit-identique) : ×4,5 à ×7 sur la phase pixel — toute la
  navigation sous ~1e13 (Mandelbrot 1440p 0,31 → 0,057 s).
- **Tier exp (> 1e280)** : parse GMP du span sorti de la boucle pixel, boucle
  HP allégée, puis boucle « double mis à l'échelle »
  (`bytecode/pixel_loop_scaled.rs`, traqueur compris) — e401 256² 0,46 →
  0,08 s, e1000 0,40 → 0,05 s, images identiques à l'octet sur les 37 cas du
  tier exp du corpus.
- **Coût fixe par pixel de la perturbation** : plus d'`Arc` cloné, de
  `Formula` compilée ni de variable d'environnement lue par pixel.
- **Julia ×1,9, Burning Ship ×1,4, Tricorn ×1,7** en perturbation (noyaux de
  pas monomorphisés dans la boucle rapide, bit-identiques).
- **Correction dd** : chemin rapide double-double (×2-5), tables inutiles
  supprimées, capture paresseuse de la partie basse — pic RSS dragon 1 063 →
  329 Mo.
- **GPU Metal** : sonde BLA ascendante (kernel ×4) ; Auto route le GPU dans
  la plage perturbation f32 après `--wisdom-bench` (4-13× sur les scènes
  faciles).
- Coût assumé des correctifs de justesse sur les scènes f64 dont des pixels
  dépassent la précision du double-double : e227 256² 1,0 → 3,5 s (7 pixels
  au GMP pur), golden_spider 0,36 → 1,0 s (16 pixels). e50 et dragon restent
  à leur temps du début de nuit (0,61 et 1,3 s) avec moins de pixels faux.
- ⚠️ **Coût NON résolu sur les scènes au-delà du double-double** (balayage
  du corpus entier) : super_dense 48² 3,0 → 132 s et timeout 600 s à 256²,
  pour une image qui reste fausse (signalée) ; lethal_weapon 395 s à 256²
  (39,7 → 23,9 s à 48² sur la nuit). `FRACTALL_RELIABILITY=off` rend le
  comportement rapide d'avant. Remède en opt-in : `FRACTALL_DD_PROBE=1`
  (sonde dd de ≤ 256 pixels avant l'escalade frame — super_dense 48²
  132 → 10,4 s, lethal_weapon inchangé au pixel près) ; cf. `TODO.md`
  G14.1 (k) pour ce qu'il reste à calibrer avant de l'activer par défaut.

### Ajouté
- **Harness : axe `truth`** — rendu de production contre le tier dd sur les
  cas du corpus (le juge qui a trouvé les défauts ci-dessus).
- **Harness : `hotspots`** — profil échantillonné d'un cas avec un binaire
  symbolisé ; phase `bla`, `ns/iter·thread`, lancement à blanc des binaires.
- `fractall-quality gpu-bench` ; clés wisdom `gpu_perturb_f32` /
  `cpu_perturb_f64_mid`.
- Harness utilisable sous macOS (nom de machine, RAM, F3 non lançable
  détecté) ; baseline de l'Apple M4.

## [0.8.4] (suite) — harnais d'optimisation

### Ajouté
- **Harness : axe `profile`** (où va le temps) — chaque cas du tier est rendu
  une fois avec les diagnostics du moteur capturés : path exécuté, ventilation
  du wall-clock orbite/pixels/post/sauvegarde/autre, ns/iter effectif, % de
  pixels flaggés par le détecteur de fiabilité, escalade dd. Versionné dans
  `harness/history`, affiché dans `SCORECARD.md`. Un gap est levé quand la
  sauvegarde domine le rendu ou quand `ns/iter` régresse de 15 % à path égal.
- **Harness : axe `bench`** — `fractall-cli --wisdom-bench` lancé isolé
  (`FRACTALL_WISDOM_FILE` dans `bench/`) → iters/s et ns/iter par technique
  (`cpu_std_f64`, `cpu_perturb_{f64,exp,dd}`, `gpu_*`), régression > 15 % =
  gap.
- **Harness : vitesse intrinsèque sans F3** — temps fractall par cas comparés
  à la baseline de la même machine (`speed_self`, geomean + pire cas) ; gap
  par cas au-delà de 15 % ET du bruit mesuré (`spread`, runs ≥ 2) ET de 50 ms.
- **Harness : `doctor`** (prérequis, axes mesurables sur la machine, baseline
  d'une autre machine, crash en suspens), **`trend`** (évolution des métriques
  dans l'historique, `--case`, `--bench`), **`render`** (re-génère le
  SCORECARD depuis un history sans re-mesurer) ; section « Tendance » dans le
  SCORECARD.
- **Harness : `ab`** — A/B isolé par variable d'environnement ou flag CLI
  (médiane + bruit sur N runs, ventilation par phase, path routé, identité
  des octets PNG entre bras) : l'outil de la méthode G14. Profil : **pic RSS**
  par cas (wrapper `getrusage`, sans `/usr/bin/time`) ; `score
  --parity-iterations N` plafonne les itérations des deux moteurs (parité
  `full` praticable). Le moteur émet la ligne `[FRACTALL] path=std_f64|std_gmp`
  sur les paths standard (un cas shallow sortait `path=?` dans le profil).
- **Harness : baselines par machine** (`harness/baselines/<cpu-threads>.json`,
  repli `baseline.json`) — une machine secondaire fige sa référence sans
  écraser celle de la machine de dev.
- `TODO.md` G14 : plan de campagne des optimisations, chaque item avec sa
  métrique harness ; CI exécute `scripts/test_harness_guard.py`.

### Corrigé
- **Le harness démarrait seulement avec numpy + OpenEXR** (`import compare_f3`
  en tête de fichier faisait `sys.exit`) : import paresseux, statut
  `f3_deps_missing` distinct de `f3_unavailable` ; la détection de F3 filtre
  par format binaire (le `.macos` versionné était « trouvé » sous Linux →
  10 `fail` silencieux de l'axe vitesse).
- `scripts/test_harness_guard.py` échouait depuis l'ajout de la règle « un
  crash côté F3 ne quarantaine pas » (fixture sur la phase `speed_f3`) ;
  fixture corrigée, règle verrouillée, parseur du profil et seuils de vitesse
  intrinsèque couverts.

### Modifié
- `scripts/harness.py` scindé en package `scripts/harnesslib/` (10 modules
  < 800 lignes, pilier 5) ; `harness.py` reste le point d'entrée. Schéma du
  history 2 (sections `profile`, `bench`, `speed_self` ; `trend` lit les deux).
- Docs : `HARNESS.md` (axes intrinsèques vs F3, checklist machine neuve),
  skill `/improve` (étape doctor, lecture du profil, `cargo test --lib`),
  `harness/README.md` (rôle de chaque registre), `CLAUDE.md`, README.

## [0.8.3] — 2026-08-30 — densité navigable, hybrides deep, distribution portable

### Ajouté
- **AppImage Linux x86_64** (`packaging/linux/`) : un fichier unique qui embarque
  les trois binaires de la distribution. `AppRun` choisit lequel lancer selon le
  nom d'invocation (`ln -s fractall-*.AppImage fractall-cli`) puis selon le
  premier argument, avec la GUI par défaut pour que le double-clic ouvre
  l'explorateur. Bâtie dans le MÊME conteneur bionic que le `tar.gz` — la glibc
  de la machine de build est le plancher de compatibilité — et son icône est un
  rendu frais du `fractall-cli` qu'elle emballe.
- **Format TOML natif Fraktaler-3** : import (`--toml` accepte les fichiers F3
  complets, blocs `[[formula]]` inclus) et export (`src/io/f3_toml.rs`), en plus
  du format léger déjà supporté.
- **Maps EXR lisibles par Kalles Fraktaler 2** (`src/io/exr.rs`) : les canaux
  bruts exportés suivent désormais la convention de nommage KF2.
- **Anti-aliasing sur GPU** : l'AA multi-passes n'est plus réservé au CPU
  (`src/gpu/`), avec la décorrélation Cranley-Patterson du jitter PAR PIXEL
  portée dans les kernels, et l'échelle du jitter exposée dans la GUI.
- **Buddhabrot navigable en profondeur** : nouvel échantillonnage par
  importance (**Metropolis-Hastings**, `fractal/density.rs`) pour Buddhabrot,
  Nebulabrot et Anti-Buddhabrot. Des chaînes de Markov ciblent la contribution
  à la fenêtre affichée au lieu de tirer les `c` au hasard sur tout le plan, ce
  qui garde l'image vivante à n'importe quel zoom — le tirage uniforme, lui,
  laissait la fenêtre vide dès ~×1000. Amorçage recuit (la fenêtre part du
  domaine entier et se resserre par octaves), projection pondérée pour rester
  non biaisée, accumulation déterministe. La vue par défaut, où le tirage
  uniforme ne souffre d'aucune famine, continue de l'utiliser.
- `FRACTALL_DENSITY_SAMPLING=uniform|metropolis` force le régime,
  `FRACTALL_MH_DEBUG=1` trace la survie des chaînes.
- **Tests e2e de navigation profonde** (`tests/deep_navigation.rs`, cible CI) :
  navigation réelle via `ViewHp` (molette ancrée, pan, sélection, resize) puis
  rendu par le dispatcher, pour les quatre types spéciaux. Verrouille la
  consommation effective des coordonnées HP au-delà du gel des miroirs `f64`,
  l'exactitude au pixel du pan sur le path MPC, le déterminisme en zoom profond
  et le découplage échantillonnage ↔ vue.
- **G9.5 auto-device** : `wisdom::select_device(params, gpu_available) -> Device`
  (`src/fractal/wisdom.rs`) arbitre CPU/GPU par débit benché machine, sous
  garde-fou correction — GPU routé UNIQUEMENT dans la plage deep both-perturbation
  (~1e12–4e37, les deux devices font de la perturbation), JAMAIS sur les shaders
  std f32 (24 b = faux). CLI : `--gpu`/`--no-gpu` deviennent des OVERRIDES, sinon
  AUTO par défaut. GUI : menu « Tech: 🔄 Auto » = device auto. Sur GPU grand public
  (f64 1:64) l'auto reste CPU (gpu_perturb ~7.6× plus lent).
- **G9.5 bench GPU** : `--wisdom-bench` mesure aussi la clé `gpu_perturb_f64`
  (`src/fractal/wisdom_bench.rs`) → `~/.config/fractall/wisdom.toml`, consommée par
  l'arbitrage device.
- **G4 jalon 5f — nucleus phase-aware** : port F3 `hybrid_period`/`center`/
  `size` pour formules hybrides via un interpréteur GMP dual-mat2 (Jacobien
  ∂z/∂c matriciel par opcode — les abs cassent la conformité). `--find-nucleus`
  marche sur les hybrides : [M,M]@minibrot 1e18 pixel-identique à [M] (période
  445, K/size identiques) ; [M,BS] genuine → satellite période 123, Newton
  convergé, K non-conforme.
- **G4 jalon 5e — parité hybride vs F3 natif** : light-toml `phases = "…"`
  (loader CLI `--toml` + `compare_f3.py` → blocs `[[formula]]` F3). Cas corpus
  `hybrid_mbs_smooth_e8` (f64-std, Δmean 0.0026) et `hybrid_mbs_smooth_e13`
  (**perturbation multi-phase : Δ = 0.0000, pixel-identique à F3**) — le juge
  EXTERNE du stack G4 hybride complet.
- **G4 jalon 5c — éditeur GUI de séquence hybride** : menu Type → « Hybride
  (séquence) » (composer ➕/⌫/🗑, Appliquer ≥ 2 phases, Désactiver) ; label
  « Hybride: M⊕BS » quand actif ; drag-and-drop PNG restaure la séquence.
- **G4 hybrides multi-phase (jalons 1-4)** : les fractales HYBRIDES rendent —
  CLI **`--phases mandelbrot,burning_ship`** (types escape-time itérés
  cycliquement). `params.hybrid_phases` + `formula_for_params` +
  `compile_hybrid_formula` (`src/fractal/bytecode/`). Rendu par le path f64
  standard, **et en perturbation deep** sur TOUT le range : f64
  (`iterate_pixel_unified_multi_phase`, ~zoom 1e13–1e280, jalon 3) puis
  **ComplexExp** (`iterate_pixel_unified_exp_multi_phase`, deep > 1e280,
  jalon 4) — sans BLA, cyclant `phases[n % len]` + rebasing F3. `[M,M]`
  pixel-exact == Mandelbrot (invariants testés : f64-std + deep-perturbation
  3e10 + deep-exp **1e1000**), `[M,BS]` = hybride genuine. `render_dispatch`
  renvoie `None` (GPU ne cycle pas). Verrous : 3 unit/render-level tests +
  golden `mandelbrot_hybrid_burningship`. Reste (jalon 5) : BLA par phase +
  nucleus phase-aware + éditeur GUI.

### Corrigé
- **Binaires de release inexécutables** (SIGILL au démarrage) : `.cargo/config.toml`
  est versionné avec `target-cpu=native` pour le confort du dev local, et aucun
  job de release ne le surchargeait sauf celui du Pi 400. Les artefacts étaient
  donc compilés pour le CPU du *runner* GitHub : la v0.8.2 linux-x86_64
  embarquait de l'AVX-512 (`vptestmb`) et mourait instantanément sur tout CPU
  qui n'en a pas — vérifié sur Core i7-8700, `fractall-gui` comme
  `fractall-cli`. Chaque job pose maintenant `RUSTFLAGS` explicitement
  (`x86-64` sur Linux/Windows x86_64 — la même baseline que `ci.yml`, qui
  posait déjà ce garde-fou pour les tests —, `apple-m1` sur macOS).
- **Export haute résolution en mode Distance / OrbitTraps** : le rendu 4K/8K
  partait sans le canal que le mode consomme et **échouait** à la colorisation
  vérifiée (« Erreur de colorisation »). La règle « ce mode exige ce canal »
  n'était posée que sur le clone du rendu fenêtre ; elle est désormais unique
  (`render::ensure_required_channels`) et appliquée à chaque frontière de
  rendu — CLI, fenêtre, export HQ, preview Julia.
- **Changement de type de fractale** : tout réglage absent d'une liste blanche
  de six champs était silencieusement réinitialisé — espace colorimétrique,
  décalage de palette, jitter d'anti-aliasing, tier dd, moteur bytecode, et
  huit des dix réglages de perturbation. Le transfert se fait maintenant
  **groupe par groupe** (`params_for_type_keeping_preferences`) : le type
  définit la formule et la géométrie, l'utilisateur garde couleur,
  échantillonnage, moteur, perturbation et canaux.
- **Densité : bord gauche et bord haut** — le path f64 tronquait les
  coordonnées au lieu de les arrondir vers le bas, repliant sur la première
  colonne et la première ligne des points situés JUSTE en dehors de la fenêtre.
  Le path MPC arrondissait déjà correctement.
- **Types de densité navigables** : Buddhabrot, Nebulabrot et Anti-Buddhabrot
  tiraient leurs paramètres `c` DANS la fenêtre affichée. Zoomer donnait donc
  une image **entièrement noire dès ×100** (les orbites quittent la fenêtre et
  n'y reviennent pas), et n'importe quelle fenêtre éloignée se remplissait
  d'une **nappe uniforme** (le premier itéré `z₁ = c` y retombait toujours).
  Les `c` sont désormais tirés sur le domaine canonique du plan des paramètres
  (centre `(-0.5, 0)`, span `4×3`), indépendamment de la vue : la fenêtre ne
  sert plus qu'à projeter les trajectoires. Les rendus de la vue par défaut
  restent bit-identiques.
- **G4 jalon 5a — hybrides GENUINE deep : références par phase** (port F3
  `hybrid_references`). Trois bugs latents corrigés, invisibles au verrou
  `[M,M]` (phases identiques ⇒ désync sans effet) : (1) **désync
  phase/référence au rebase** — le pas pixel `phases[n % N]` vs la réf itérée
  `phases[m % N]` divergeaient après tout rebase `m := 0` avec `n % N ≠ 0` ;
  fix = N orbites référence (la réf p itère `phases[(p+i) % N]`,
  `hybrid_phase_refs`) + tracking F3 `(phase + m) ≡ n (mod N)` dans les boucles
  f64/exp ; (2) **fast-path dd de l'orbite z²+c** pris par les hybrides
  (`fractal_type == Mandelbrot`) → référence fausse ; gates `!is_hybrid` sur
  dd/atom-domain/Brent/compresseur/harmonic ; (3) **cache d'orbite** sans
  discriminant `hybrid_phases` (réutilisation [M,BS]→[M] au même centre).
  Avant fix : [M,BS] @3e10 = image UNIFORME (100 % faux) ; après : structure
  exacte, [M,M] 160/160 pixel-exact vs GMP cyclant, résidu [M,BS] = plancher
  bruit f64 des plis abs (78 % dépendant de la réf, vérité GMP 256=512 stable).
  Verrou : grille GMP-cyclant `multi_phase_perturbation_matches_gmp_per_pixel`.
- **Perturbation réf-intérieure >512²** : un 2e bloc de résolution glitch récursive
  (`perturbation/mod.rs`) n'était pas gaté `!bytecode_path` → il supprimait le
  fallback GMP → ~3.4 % de structure spurious. Gate ajouté.
- **GUI warp G10.1** : signe Y inversé de l'aperçu zoom molette hors-centre
  (`compute_warp_norm` : `0.5 + dy`, `src/gui/app.rs`).

### Performance
- **G4 jalon 5d — atom-domain générique hybrides (mat2)** : troncature des
  réfs hybrides (port F3 `hybrid_reference` : dZdC mat2, critère
  `|inv(r·J)·Z| < 1` calculé sans inversion) via `J' = A_i·J + I` (Jacobiens
  dual-numbers par phase, FloatExp). [M,M] e50 tronque au même index que [M]
  ⟹ **pixel-exact == [M] (0 px, verrou e50)** et 0.50 → 0.38 s.
- **G4 jalon 5b — BLA par phase pour les hybrides deep** (port F3
  `hybrid_blas`) : `BlaTableUnified::build_cycled` (le pas i de la table de
  phase p utilise `phases[(p+i) % N]`, bâtie sur `refs[p]`) + saut
  `tables[phase].lookup{,_fexp}` dans les boucles multi-phase f64/exp.
  `prewarm_bla_entry` couvre désormais le multi-phase (sinon le build N-tables
  se faisait sous le lock global = tout le temps pixel) ; série Taylor gatée
  `!is_hybrid` (z²+c — son heuristique auto-adjust misfirait : iteration_max
  ×4 parasites). **[M,M] e50 96²/263k iters : 3.34 → 0.50 s (6.7×), pixels
  3.15 → 0.30 s** ; e1000 (exp) ≈ parité single-phase. [M,M]==[M] e1000
  pixel-exact avec BLA ; déterminisme 0 px.
- **Fallback dd réf-intérieure** : quand `glitch_ratio > 0.30` (Mandelbrot
  bytecode), escalade au tier dd (~106 b) au lieu du full-GMP per-pixel — ~4-8×
  plus rapide, pixel-exact GMP (`GLITCH_FALLBACK_THRESHOLD`, `perturbation/mod.rs`).

### Supprimé
- **Résolution de glitch Pauldelbrot** : passe voisinage, clustering spatial,
  références secondaires et résolution récursive par itération sont retirées du
  CPU comme du GPU, avec le module `glitch.rs` et trois réglages
  (`max_secondary_refs`, `min_glitch_cluster_size`, `glitch_neighbor_pass`).
  Fraktaler-3 n'en a aucune trace : le rebasing rend la détection inutile. Ces
  blocs étaient déjà inertes sur le chemin par défaut, et là où ils tournaient
  encore ils coûtaient un tiers du temps de rendu pour une image identique au
  pixel près. Rendus par défaut inchangés.

### Modifié
- **Empreinte de reprise vidéo aveugle au GROUPE couleur** : `map_fingerprint`
  neutralise `params.color` en entier au lieu d'énumérer cinq champs. Un
  réglage de colorisation ajouté plus tard reste automatiquement hors
  empreinte — l'oublier aurait invalidé toutes les keyframes d'un projet
  (des heures de calcul) pour un changement de palette.
- **Surface de sérialisation verrouillée** : la liste EXACTE des 49 clés à
  plat, un round-trip à valeurs **toutes** non-défaut (détecte un champ perdu
  et une collision de nom entre deux groupes `flatten`) et l'absence des deux
  champs d'état AA transitoire. Ce contrat porte les PNG, les `.fmap`, les
  TOML *et* les empreintes de cache : il ne doit plus bouger par effet de
  bord. Les trois verrous sont mutation-testés.
- **`FractalParams` regroupé** : les réglages de perturbation, de couleur,
  d'échantillonnage sous-pixel, de formule (Multibrot, hybrides, opcodes,
  séquence Lyapunov), de canaux annexes (distance, intérieur, orbit traps) et
  de moteur (mode d'algorithme, bytecode, tier dd, nucleus, précision GMP)
  vivent désormais dans six sous-structures (`params.perturbation.*`,
  `params.color.*`, `params.sampling.*`, `params.formula.*`,
  `params.channels.*`, `params.engine.*`) au lieu de flotter dans une struct
  plate d'une cinquantaine de champs. La **sérialisation ne change pas** : les
  clés restent à plat, donc les PNG, `.fmap` et TOML déjà écrits se relisent à
  l'identique.
- **Affichage des densités invariant d'échelle** : la compression
  logarithmique se rapporte désormais à un quantile haut de la densité, et non
  à sa valeur brute. Le contraste ne dépend plus du budget d'échantillons —
  donc de la résolution demandée — ni du régime d'échantillonnage, et quelques
  pixels chauds n'écrasent plus l'image.
- **Couverture >512² durcie** : nouveau golden `mandelbrot_interior_ref_640`
  (seul cas >512², exerce l'escalade dd) ; audit des gates `small_image` (tous
  sains).

**État moteur** : 0 gap mesuré (harness quick + standard-speed + wisdom-optimality),
bat F3 partout (geomean ~0.18, 25/25 wins speed). 271 tests unit CLI + 24 golden
pixel-exact + quality 15/15 PASS.

## [0.8.2] — 2026-08-23 — chasse aux bugs

### Corrigé
- **Zoom XaoS** : erreur de position par pixel (le modèle par axe dérivait en
  molette continue, 0,5 → 1,5 px), transformée HP à précision dynamique
  (faux au-delà de ~1e74), fin de la réutilisation grossière inter-passes
  (treillis 1/16 de pixels à 1,5 px, progressif et HQ), frame source non
  dégradée en zoom-out, `glitch_ratio` sur pixels calculés.
- **Perturbation** : K du nucleus finder enfin appliquée au pixel→c (golden
  `hybrid_mbs_nucleus_5e28` régénéré) ; `iterate_pixel_gmp` bouclait à
  l'infini sur un pixel intérieur qui rebase ; offset off-center et jitter
  AA propagés aux paths GMP legacy ; discriminants de formule du cache subset.
- **Couleur** : `--enable-interior-detection` noircissait ~50 % de
  l'extérieur ; couture sur `color_offset` négatif.
- **GUI** : resize en HP (centre préservé en deep zoom), clic-zoom par ratio
  pixel (zoomait au centre > 1e15), touche `C`, AA vs recolorisation,
  `TileProgress` upscalé, raccourcis inhibés en saisie.
- **Studio vidéo** : « Ré-assembler » re-planifiait sur le zoom de la vue
  (vidéo tronquée, manifest écrasé) ; miniatures provisoires périmées ;
  mini-rendus non annulables ; drag des points de vitesse.
- **CLI/vidéo/GPU** : AA multi-sample et vidéo perdaient distances/orbites
  (Smooth silencieux — vidéo : refus explicite), `color_repeat` forcé à 40,
  HP périmées après `--toml`, NaN dans les métadonnées PNG, dimensions 0 ;
  jamais de GPU quand distances/orbites/dd sont demandés ni avec
  `--find-nucleus`.

## [G10] — Plan XaoS : réutilisation inter-frame & tuiles

### Ajouté
- **G10.5 file de tuiles priorité-centre** (`src/render/tiles.rs`) : les 4 boucles
  pixel CPU tournent sur une work-queue de tuiles ordonnée par distance au curseur ;
  streaming intra-passe GUI (la zone sous le curseur devient nette en premier).
  L'ordre ne change AUCUN pixel (verrou `tiled_render_identical_across_priorities`).
- **G10.4 réutilisation pixels inter-frame XaoS** (`src/fractal/xaos.rs`) : en
  pan/zoom sans rotation, colonnes/lignes matchées ≤ 0.5 px copiées de la frame
  précédente (~×40 en pan). Zoom (2026-07-16) : matching injectif par axe + refine
  union silencieux à l'idle.
- **G10.2** : réutilisation orbite référence inter-frame off-center (perturbation).
- **G10.1** : warp GPU de la dernière frame — aperçu fluide pendant le rendu.

### Corrigé
- **G10.4b** : bruit deep-zoom en réutilisation cache orbite (régime atom-domain :
  la troncature atom-domain dépend de l'échelle de vue → réf invalidée si span
  différent). Zoom injectif + molette ancrée. Écho XaoS et reuse basse-résolution
  rendus mutuellement exclusifs (verrou `echo_pass_ignores_coarse_pass_reuse`).

### Performance
- **G10.3** : recolorisation sans clone 74 Mo — `Arc` partagé.

## [G9] — Moteur multi-techniques orchestré par le wisdom

### Ajouté
- **G9.1** : `wisdom` = planificateur unique. `select_algorithm(params, device)`
  + `variants` consommés par les dispatchers CPU/GPU/GUI (`src/fractal/wisdom.rs`).
- **G9.2** : benchmarks machine persistés — `--wisdom-bench` mesure le débit
  effectif par technique (`src/fractal/wisdom_bench.rs`).
- **G9.3** : routage Harmonic LA par le wisdom — AUTO par défaut sur la classe
  « période courte » (probe `period0 ≤ 100`, gagne 1.2-5.9×).
- **G9.4a/b** : kernel GPU perturbation F3-strict en f64 natif
  (`src/gpu/perturbation.wgsl`) — parité CPU-grade 1e4→1e8, réfs tronquées
  (rebase-at-end F3) + range 1e8→~4e37. Juge `gpu-suite` = GMP pur.
- **Verrous** : `fractall-quality gpu-suite`/`gpu-compare` (parité GPU↔CPU),
  tests quality en CI, axe harness `wisdom-optimality` (le plan auto jamais battu
  >10 % par un forcé).

### Corrigé
- **G9 fix epsilon BLA** : epsilon de validité BLA f64 = 2⁻⁵³ (mantisse f64) au
  lieu de 2⁻²⁴ (f32) — corrige les scènes f64 deep silencieusement fausses.

## [G8.2] — Techniques post-F3 (compression, Harmonic LA)

### Ajouté
- **Compression d'orbite** (`PTWithCompression`) : orbite O(waypoints) env-gated,
  path f64 Mandelbrot, opt-in `FRACTALL_COMPRESS_REF`.
- **Harmonic MLA/LLA** : prototype segmenté aux dips + ré-ascension gardée
  (3× sur période courte).

### Performance
- **dd-BLA** : epsilon 2⁻¹⁰⁶ → 2⁻⁸⁰ calibré par bissection QA — e50 quality ~2.3×.
- **Pixel-loop** : cache tête-de-boucle (réutilise `Z[m']+δ'` déjà calculé, −4.5 %).
- **PNG save** : 5.6× plus rapide (fdeflate).

## [G2/G3] — Correction & vitesse deep-zoom

### Corrigé / Performance
- **Rebase-at-end F3 strict** (`perturbation/delta.rs` → `bytecode/pixel_loop*.rs`) :
  garde les centres escape-time profonds sur le path perturbation au lieu de tomber
  en GMP per-pixel — débloque la perf deep-zoom (e50 544→1.6 s, e1000 742→0.5 s,
  dragon ~6 h→6.5 s à 256²).
- **G3** : verrous pert-vs-GMP Celtic/Buffalo/PerpBS (frontières lisses).
- Escalade full-GMP des pixels encore glitchés (sous-cas glitch réf-unique).

## [G1] — Base moteur unifié

- **Moteur bytecode P3.1** (`src/fractal/bytecode/`) : formule compilée unifiée,
  path CPU f64 / CPU perturbation (f64/exp/dd) / GPU. Défaut du dispatcher.
- **Perturbation + BLA** (`src/fractal/perturbation/`) : orbite référence GMP,
  BLA mat2 dual-number, atom-domain nucleus finder (`nucleus.rs`).
- **Dispatch unique CLI↔GUI** (`src/render/escape_time.rs`) : un seul dispatcher
  `render_escape_time_cancellable_with_reuse`.
