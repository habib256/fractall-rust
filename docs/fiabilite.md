# Fiabilité par pixel : historique, mesures et pièges

> Déplacé de CLAUDE.md. En cas de contradiction, la « règle unique » de CLAUDE.md prime.

Le fast-path f64 Mandelbrot rendait des comptes FAUX sans rien signaler
(plancher de précision du δ : seahorse 1e8 max_diff 437, e50 23 px).
**Traqueur de borne d'erreur** injecté par monomorphisation (`StepObserver` ;
production = `NoObserve` ZST, verrou bit-identique
`tracked_mandelbrot_loop_is_bit_identical_and_quiet`) : borne absolue `E` sur
z propagée (pas direct `E·(2|z|+E)+γ·local`, saut BLA de `l` pas
`σ₁(A)·E+(l·ε+γ)·…`, rebase `+u·(|Z|+|z|)`) ; pixel non fiable si la borne **s'EMBALLE**
(`error_bound ≥ 1e30` ou NaN, `DeltaResult::error_bound`).
⚠️ Calibration (étude vs GMP, `quality::reliability_study`) : TOUS les pixels
faux ont une borne emballée ; un seuil z-space MODÉRÉ flagge 1-8 % (rejeté) ;
la normalisation par dz/dc (shadowing d'origine) ne départageait aucun pixel
faux → supprimée (gain de vitesse) ; **ne PAS linéariser** la propagation
(0/33 détecté : c'est le terme E² qui révèle la perte de détermination).
**Escalade par défaut** (`FRACTALL_RELIABILITY=escalate|observe|off`) :
pixels flaggés recalculés au **tier dd** sur ces seuls pixels
(`correct_pixels_dd`, orbite dd reconstruite depuis la partie basse
`z_ref_lo` capturée avec l'orbite primaire — jamais re-calculée ; repli
GMP), frame entière dd au-delà de 50 % seulement (le pixel par pixel est
toujours moins cher en dessous). Tier **exp** : traqueur
`ShadowTrackerExp` **actif par défaut** depuis 2026-11-06
(`FRACTALL_RELIABILITY_EXP=0` le coupe) — à 256² sans lui e401 6, olbaid2 48,
e1298 18 pixels faux, 0 avec ; porté dans la boucle scaled
(`direct_scaled` / `bla_scaled`, même borne au bit près). ⚠️ La boucle
scaled est bornée par le DÉBIT d'instructions (IPC ~7, ~250 instr./tour),
pas par la latence : chaque instruction du traqueur se paie. Son coût
(+42 % → +24 % d'instructions, 2026-11-06) était le chemin général du pas
direct (3-4 puissances de 2 et les gardes à chaque pas), PAS la racine (la
retirer : 0 %) ni σ₁ : puissances de 2 en cache par (cadre de δ, cadre de la
borne) — la borne vit le plus souvent AU-DESSUS du cadre de δ —, |d|² du
tour réutilisé, σ₁(A) précalculé par nœud (`BlaMultiStepExp::sigma_m/
sigma_e`). Verrou `light_tracker_matches_reference_bit_for_bit` (ancien
traqueur conservé verbatim dans `pixel_loop_scaled_track_ref.rs`). (Les erreurs exp
d'entrée — ε BLA 2⁻²⁴ → 2⁻⁵³, span f64 **sous-normal** 1e308-1e324,
`effective_spans_fexp` exige `is_normal` — avaient été corrigées avant.)
⚠️ **Trois règles payées par des pixels faux (2026-11-06)**, valables pour
tout traqueur : (1) la troncature d'un saut BLA de `l` pas vaut **l·ε**, pas
ε (chaque pas fusionné abandonne jusqu'à ε : avec ε seul la borne
sous-estimait l'erreur réelle ~40× — e227 384 pixels faux non flaggés à
256², golden_spider 169, dragon 36 à 128²) ; (2) une borne emballée doit
être **collante** (au tier exp l'exposant i32 débordait et la borne
retombait à « fiable ») ; (3) un pixel qui s'évade quand `E ≥ ||z|−R|`
n'est pas déterminé (`delta::exit_undetermined`, f64 compris ;
`FRACTALL_F64_MARGIN=0` le coupe).
**Tier dd : même garde-fou un niveau au-dessus** (`ShadowTrackerDd`, unité
2⁻¹⁰⁴) — le dd n'est PAS la vérité : seahorse 1e6, pixel (117,17), GMP
convergé 1598, dd 1838. Pixel dd dont la borne s'emballe → second essai
SANS BLA (borne réduite à l'arrondi dd ; évite d'envoyer au GMP des pixels
que le dd rend juste) → GMP par pixel. Vaut en correction, en frame dd
(`--dd-tier`, `[DD-ESCALATION]`) et pour les pixels flaggés du kernel GPU
f32. `FRACTALL_RELIABILITY_DD=0`. ε de la BLA dd = **2⁻⁸⁰, APPARIÉ au
traqueur dd** : nu, il laissait des pixels dd faux (troncature l·ε) ; à
2⁻¹⁰⁶ la table ne saute plus rien (+24-35 %) ; sous le traqueur un saut
dont la troncature compte emballe la borne et le pixel est refait sans BLA
— mêmes itérations que 2⁻¹⁰⁶ sur 75 cas du corpus. Ne jamais changer l'un
sans l'autre. Ce que le qd refuse va à `gmp_converge`. **Tier quad-double (~212 b) entre le dd et
le GMP** (2026-11-06, `pixel_loop_qd.rs` + `perturbation/{qd,orbit_qd,
correct_qd}.rs`) : chaîne complète **f64 signalé → dd tracé → dd sans BLA →
qd → GMP sous plafond**. Boucle en pas directs sans BLA, orbite qd rejouée
EN PARALLÈLE depuis les points de contrôle GMP de la capture paresseuse, dc
construit en GMP exact (K, jitter AA et `centre_vue − cref` compris), son
propre plafond (`FRACTALL_QD_MAX_FRACTION`), en voies triple-double puis
quad-double depuis le 2026-12-26 (`pixel_loop_qd_lanes.rs`), domaine |dc| ≥ 2⁻⁸⁴⁰ (au-delà de 1e250 : `pixel_loop_qd_deep.rs`). Itérations
identiques au GMP pur sur e227 (7/7), golden_spider (16/16), rug,
seahorse 1e6 ; e227 256² −25 % de cycles, golden_spider −20 %.
`FRACTALL_QD=0`. ⚠️ **Piège payé par des pixels faux** : le traqueur qd doit
compter l'arrondi de la RÉFÉRENCE (`2^-(prec−2)·|Z[m+1]|` par pas) — le
pixel hérite de l'arrondi de la pseudo-orbite ; sans ce terme, sur
lethal_weapon (orbite 290 b), 376 pixels étaient déclarés fiables dont 245
faux vs GMP 580 b (avec : 91 fiables, 91 justes). ⚠️ À la précision de
formule le GMP pur donne des ITÉRATIONS justes mais un z final non convergé
sur les pixels au-delà du dd (golden_spider : 605 b ≠ 1210 b == 2420 b) :
ne jamais juger ces pixels sur `zs`. ⚠️ Ne PAS ajouter au traqueur qd un
plancher « arrondi de la conversion en qd » : la référence arrondie
Ẑ = Z + ρ n'injecte que le terme croisé `2·δ·ρ` (∝ δ, déjà couvert par
γ·|2Z|·|δ|) — c'est pourquoi une référence f64 suffit en perturbation f64 ;
essayé, la borne de tous les pixels qd justes s'emballait. **Entrée dans le tier dd = `wisdom::
dd_tier_applicable`** (Mandelbrot ET non hybride/opcodes) partout —
`--dd-tier` sur `--opcodes` rendait un z²+c nu.
⚠️ `z_ref_lo` est à l'échelle de la MANTISSE de `z_ref` (ComplexExp), pas du
f64 : |Z| ~ 1e-1200 près de la période atom-domain. Correction dd : K (rotation)
appliquée au dc dd. Coût
(seahorse 1e8 512²) : boucle 2,0 → 2,5 ns/iter (traqueur gardé en LOCAL —
derrière `&mut` il coûtait ×3), total 0,72 → 1,10 s. Mesuré vs GMP :
seahorse WARN max_diff 437 → PASS ; e30 5/5, e50 17/18 pixels faux
détectés, 0 faux positif sur e13/e17/e18/e100. Suivis : fast-path f64
Mandelbrot, Harmonic LA, tier exp Mandelbrot (boucle scaled), tier dd.
**Julia : suivie par défaut** (fast-path f64, 2026-11-06 — 0,7 % de pixels
faux non signalés sans elle, jusqu'à 812 itérations d'écart) ; pas de tier
dd pour cette famille : pixels signalés recalculés par les étages DIRECTS (dd →
td → virgule fixe). Tricorn est suivi
par défaut, Burning Ship aussi depuis le 2026-12-25 (bords 1e13 à 1e20 faux à
55-60 % avant ; 720p 0,5 → 2,2 à 2,5 s ; `FRACTALL_RELIABILITY_FAMILY=0` coupe tout).
**Perturbation multi-phase suivie et corrigée (2026-12-25)** — hybrides et
opcodes, mono-phase compris (`multi_phase_loop<O: StepObserver>`, production
bit-identique, crochet `StepObserver::phase` : multiplicateur et arrondi tirés
de `interp_batch::phase_shape`), corrigés par les étages directs qui cyclent les
phases. [M,BS] 1e12 à 1e18 : 21 à 38 % de pixels faux → 0, [M,M,Buffalo] 50 % →
0, sept autres formules → 0 (juges 640 = 1280 b) ; 720p [M,BS] 1e14 0,9 → 1,8 s.
Interrupteur : `FRACTALL_RELIABILITY_FAMILY=0`. ⚠️ Un hybride ne passe jamais par
`iterate_point_mpc` (z²+c) : son GMP est `iterate_formula_mpc`. Verrou
`deep_hybrid_perturbation_matches_gmp`.
⚠️ **Le test d'évasion d'un étage dd/qd se fait sur une norme f64**
(parties hautes, arrondie à ~2⁻⁵²·R) : sa marge doit couvrir cet arrondi
(`direct_dd::NORM_REL` = 8·2⁻⁵³ relatif), pas seulement la borne ~2⁻¹⁰³·R —
sinon un point à 1e-16 du cercle d'évasion est déclaré fiable avec une
itération d'écart (relecture 2026-11-20 ; étages directs, `scalar_qd`,
voies, Phoenix). Même classe : une boucle tracée qui part du pixel (Julia)
doit juger la sortie AU PAS 0 (`start_undetermined`). Verrous
`direct_stages_escape_test_covers_f64_norm_rounding`,
`julia_start_on_the_bailout_circle_is_not_declared_reliable`.
⚠️ **Path f64 STANDARD : suivi depuis le 2026-11-18** (chantier de
correction n° 1). Il était faux sans rien signaler sur les bords chaotiques à
fort plafond, bien avant d'être à court de mantisse (seahorse 1e10, 2500 it.,
256×160 : 7,8 % de pixels faux vs GMP pur) — l'arrondi de l'itération
directe est amplifié par le produit des `2|z|`. Le noyau par lots porte un
traqueur (`interp_batch::iterate_bytecode_f64_batch_tracked`, `const TRACK`,
bit-identique) : `E' = E·(2√n + E) + 4u·(n + |c|₁)`, signalé si `E ≥ 1e30`
OU, à l'évasion, `E ≥ |z| − R` ; les SEULS pixels signalés sont recalculés
par `render/std_reliability.rs` — Mandelbrot / Julia par
`perturbation::recompute_pixels_cpu` (perturbation tracée autour du centre
HP → dd → qd → GMP), les autres par les étages directs. Mesuré (axe `truth`, volet `std:*`, 18 scènes 256×160) :
5 FAIL + 4 WARN → 18 PASS, pixels faux seahorse 1e10 3179 → 3, éléphants
1e10 1390 → 2 ; coût du traqueur seul +15-23 % (vues sans grand bord) à
+31-35 % (spirales) sur la phase pixels, total avec correction ×1,4 (défaut
720p) à ×2,5 (éléphants 1e7 720p), contre ×6 à ×90 pour un re-routage en
perturbation. ⚠️ Un pixel corrigé est mal conditionné : son z final (pas son
compte) dépend de la référence — deux vues dont les centres diffèrent au
17e chiffre (chaîne HP vs f64) ne sont plus égales au bit près sur `zs`.
Non suivis : détection d'intérieur (chemin scalaire), graine non nulle,
`--no-bytecode`.
**Canaux distance / pièges d'orbite : passe de REJEU (`render/channels.rs`,
2026-12-25)** — demander un canal coupait le noyau par lots, le suivi ET la
correction : jusqu'à 11 % de comptes faux, et un refus en vue profonde ou en
`--algorithm gmp`. Le rendu est désormais celui de production, sans canal ;
puis `channels::fill` rejoue les pixels ÉVADÉS, dont le compte est connu, avec
la dérivée et le piège (`channel_replay.rs`, 8 voies). Échelle : f64 →
perturbation (BLA pour la distance conforme, pas à pas sinon) → dd → qd → GMP.
Preuve qu'un rejeu a suivi la bonne orbite : le z final du rendu (`SameZ`), ou
l'évasion au pas exact (`SameCount`, étages plus précis que le rendu : le z
d'un pixel corrigé n'est garanti qu'à ~1 %). 0 compte changé sur 12 types ;
bord Mandelbrot 720p distance 3,3 → 1,8 s, pièges 9,7 → 2,3 s. Reste sur
l'ancien chemin scalaire : intérieur, orbites brutes, `--no-bytecode`.
⚠️ (1) z₀ = 0 n'est PAS un point de piège (il l'était : distance 0 partout) ;
(2) formules à pliage : la distance lit les DEUX colonnes du jacobien ;
(3) les couleurs Distance* lisent la distance en fraction de la HAUTEUR de
vue, conservée au redimensionnement (`view_scale`), sinon elles saturent dès ×10⁴ ; Distance3D = teintes de
Distance × éclairage du relief (`relief_light`, voisins du pixel). Verrous
`channels_never_change_the_render`, `replayed_channels_match_the_scalar_loop`,
`distance_matches_the_gradient_of_the_smooth_count`,
`deep_channels_match_direct_iteration`, `distance_modes_look_the_same_at_every_zoom`.
**Sinus maison vectorisé (`fractal/vsin.rs`, 2026-12-25)** — sin / cos / sinh /
cosh sans branchement (réductions et polynômes de fdlibm, ≤ 1,1 ulp contre
MPFR), une voie ou huit, mêmes bits partout : `csin` ne dépend plus de la libm
du système, et Sin passe par les lots f64 de `scalar_batch`. Bord 640×360 :
Julia Sin 1,63 → 0,47 s, Mandelbrot Sin 5,4 → 2,8 s, comptes inchangés.
⚠️ Jamais de `mul_add` dans ce fichier (bits différents selon le CPU) ;
domaine |x| ≤ 1e5, |y| ≤ 700, libm au-delà. Verrous `parts_match_mpfr`,
`lanes_match_one_point_bit_for_bit`.
**Plans ≠ Mu et Multibrot entier suivis (2026-12-25)** — 3 à 14 % de pixels
faux sans avertissement sur leurs bords ×1e5, 0 après (juge GMP 1024 b).
Plans : `std_reliability::plane_error` (arrondi du pixel porté par la dérivée,
plus celui de la transformation) entre dans la borne, le point des étages
directs et du GMP passe par `transform_gmp` (`direct_point`). Multibrot : la
borne d'une phase de degré d (`interp_batch::phase_shape`) est
`E·d·(|z| + E)^(d−1)` ; `Store`/`Mul` dans les étages dd / td / qd / virgule
fixe (d ≤ 5 pour cette dernière). Coût 720p : accueils +5 à +60 ms, bords ×3 à
×7 (0,8 à 1,4 s). Verrou `plane_multibrot_and_hybrid_edges_match_gmp`.
**Hybrides et opcodes suivis (2026-12-25)** — le noyau par lots et tous les
étages directs prennent une LISTE de phases (`&[Phase]`, `Rot` compris) ; les
voies avancent ensemble, une voie finie au milieu d'un cycle de phases n'est
rechargée qu'au début du suivant. Forme d'une phase :
`interp_batch::phase_shape` (degré, facteur κ, nombre de produits). Bords ×1e5
faux avant : [M,BS] 82 %, [Celtic,PerpBS] 60 %, `sqr rot{30} add` 10 %. Sans
pliage : corrigés, et 720p souvent PLUS rapide (noyau par lots : [M,Tricorn]
bord 1,78 → 0,89 s). `--algorithm gmp` rend désormais un hybride en GMP pur qui
cycle les phases (`gmp::iterate_formula_mpc`) : c'est son juge — avant, il
retombait en silence sur le f64.
**Vues PROFONDES des types sans perturbation (2026-12-25)** — le dispatcher ne
consulte le plan du sage que pour la famille perturbation : Celtic, Buffalo et
Perp. BS rendaient à toute profondeur l'image f64 brute (85 à 100 % de pixels
faux dès 1e14), la correction y renonçant au budget. Sous un pixel de 1e-13
(`deep_view`) elles passent en `GmpCapped` ; les étages directs dépendent de la
profondeur (`direct_stage_fits` : `bits ≥ −log2(pixel) + 32`). Plans ≠ Mu au-delà de 1e16 : ce même path au lieu du GMP de chaque
pixel (`std_certifies_deep_view`, lu par `wisdom::select_algorithm`). 720p,
1 000 it., 1e20 : plan 4 18 → 1,1 s ; Celtic 1,2 s, Perp. BS 0,7 s, Buffalo
7,7 s (orbites chaotiques menées au 980 b) — justes sur les vues structurées
jugées (Celtic et Buffalo jusqu'à 1e60, Perp. BS et plan 4 jusqu'à 1e20). Les étages en virgule fixe
relèvent l'annulation (`Queue::pop`). Verrou
`deep_views_without_perturbation_match_gmp`.
**Tricorn suivi par défaut + étage double-double DIRECT (2026-11-19)** —
l'axe `types` du harness a montré 2,5 % de pixels faux sur un bord Tricorn
×4096 (juge convergé). Tricorn est désormais traité comme Mandelbrot/Julia :
traqueur du path standard, pixels signalés recalculés par la perturbation
tracée (`family_tracking_enabled`), puis — nouveau, et valable aussi pour
Julia — par `bytecode/direct_dd.rs` : l'itération directe en double-double
(~106 b, 10-15 ns/itération) avec sa propre borne (`E_MAX`, marge
d'évasion), avant le GMP pur (150 ns/itération). Conditions
(`direct_dd_phase`) : formule mono-phase à opcodes simples, plan Mu, pixel
à portée du 980 b, PAS le Mandelbrot non hybride (son tier dd de perturbation passe
avant). Sortie identique au chemin tout-GMP ; Tricorn bord 128×80 :
correction 0,17-0,27 s → 0,033 s.
**Étage dd direct dans la correction `GmpCapped` du path standard
(2026-11-19)** — `perturbation::direct_dd_pixels` (partagé avec
`recompute_pixels_cpu`) passe AVANT le GMP pur pour Mandelbrot/Julia tournés
et les familles à pliage ; le plafond GMP ne s'applique plus qu'au reste
(seahorse 1e7 tourné 30° : 310 px faux sans suivi → 0, correction 0,77 →
0,065 s). Les opcodes abs n'exigent aucun test au pli : abs est
1-lipschitzien, la borne absolue lui survit (verrou
`direct_dd_stage_agrees_with_gmp_on_fold_families`). ⚠️ Le z final d'un pixel
corrigé par le dd n'est garanti qu'à `max(E_MAX, 0,01·|z|)` : un verrou ne
compare à l'octet que les ITÉRATIONS.
**Boucles scalaires suivies (`render/scalar_reliability.rs`, 2026-11-19)** —
les types hors bytecode n'avaient aucun suivi. Barnsley (Julia et
Mandelbrot) est le premier : la carte `z' = (z ∓ 1)·c` dilate de |c| par pas
(f64 épuisé vers 130 itérations) et sa branche `Re z ≥ 0` bascule sur un
bit — 5 % de pixels faux sur un bord Barnsley Julia, 1 % sur la vue
d'accueil. Boucle f64 tracée BIT-IDENTIQUE à `iterations::barnsley_*`
(verrou `tracked_barnsley_is_bit_identical_to_production_loop`), pixels
signalés refaits en double-double, reste en GMP sous le budget `GmpCapped`.
⚠️ Dans une boucle tracée : pas de racine carrée par itération (majorants
L1, tests sur `norm_sqr`) et suivi INERTE une fois le pixel signalé — la
première version coûtait ×2,8 sur les vues chaotiques, celle-ci +30 %.
Interrupteur : `FRACTALL_RELIABILITY_STD=0`. Étendre à un type = sa boucle
tracée f64 + dd et une entrée dans `scalar_reliability::plan`.
**Alpha Mandelbrot, Mandelbulb, Magnet Julia suivis (2026-11-19)** — bords
×4096 : 116 / 101 / 8 px faux → 0 (juge convergé). Coût : traqueur seul
+22 à +42 % (Alpha au-dessus de la cible), rendu de bord ×1,9-2,3 (17-22 %
de pixels signalés, dont un sur cinq réellement faux), accueil dans le
bruit. Étage dd à voies entrelacées monomorphisées (41-44 ns/it.) avec
raccourci des cycles exacts (Magnet : 40 → 1,3 ns/it.). ⚠️ Règles payées
cette nuit : (1) le multiplicateur d'un pas est le module de la dérivée
EXACTE (Alpha `|1+2m|`, pas `1+2|m|` qui signale 100 % des pixels ; Magnet
`|z−r|/|q|`) — l'inégalité triangulaire détruit les annulations ; (2) ne
jamais élever à une puissance un majorant sans racine de |z| (×1,083 devient
×1,74 sur |z|⁷) : suivre `g = E²`, multiplicateurs au carré exacts par
`norm_sqr`, sommes par `(x+y)² ≤ (1+δ)x² + (1+1/δ)y²` ; (3) une borne NON
linéarisée reste rigoureuse à grande erreur : seuil 0,25 au lieu de 1e-3,
c'est le test d'évasion qui décide ; (4) la chaîne de dépendance de `g` ne
doit pas être plus longue que celle de `z` (Alpha +114 % → +40 %) ; (5) le
raccourci de cycle de l'étage dd compare AUSSI la borne ; (6) l'addition dd
« rapide » a une erreur relative aux OPÉRANDES, pas au résultat. **Phoenix
suivi depuis le 2026-11-20** (`render/scalar_phoenix.rs`) : toute borne en
modules du couple (z, y) a un rayon spectral > 1 dès |z| > ¼ et s'emballe
sur 100 % du bord ; la borne est donc ELLIPSOÏDALE — matrice hermitienne
2×2 P avec e·eᴴ ⪯ P, transportée par le jacobien exact
`P' = (1+δ)·J·P·Jᴴ + (1+1/δ)·|w|²·e₁e₁ᴴ`, phases comprises —, même borne
en double-double (4 voies, raccourci de cycle sur z, y ET l'ellipsoïde),
puis GMP. ~100 vues de bord : 283 px faux → 0 ; signalés 7,6 % au bord
×4096. Coût : traqueur +55 % (au-dessus de la cible, boucle bornée par le
débit), 720p accueil +24 %, bord +47 %. ⚠️ Ne pas linéariser le terme `a²`
(100 % du bord signalé) ; majorer |y| par une constante : 7,6 → 9,3 %.
⚠️ **Dans un test, `ReferenceGmp` sans `use_gmp` n'est PAS un juge GMP**
pour un type hors famille perturbation (le rendu repasse par le path f64
suivi) : `tracked_scalar_edges_match_gmp` comparait la production à
elle-même jusqu'au 2026-11-20 (corrigé, ~50 s, tous types à 0 px faux).
Verrous
`tracked_scalar_loops_are_bit_identical_to_production_loops`,
`dd_lanes_match_single_pixel_loop`, `tracked_scalar_edges_match_gmp`.
**Magnet Mandelbrot, Mandelbrot Sin, Julia Sin suivis (2026-11-20)** — les
juges GMP accélérés ont montré 11 % de pixels faux sur les bords Magnet
Mandelbrot (273 px) et Mandelbrot Sin (294 px) : 0 après suivi. Magnet M =
la carte de Magnet Julia avec `s` = le pixel (`magnet_f64` commune). Sinus :
multiplicateur = dérivée EXACTE `|cos ẑ|² = cos²x + sinh²y`, reste
`½E²·cosh(|y|+E)` ; composantes par `iterations::csin_parts` (verrou
`csin_parts_rebuild_csin_bit_for_bit`) ; étage dd par `render/dd_trig.rs`
(sin/cos/exp double-double, constantes GMP en `OnceLock`, ~340 ns/it. contre
~15 µs en GMP ; verrou `dd_trig_matches_mpfr_within_bounds`). Traqueur seul
+1 à +26 %. ⚠️ **Le prix est au bord** : Mandelbrot Sin 256×160 1,8 → 13,9 s
(29 % de pixels signalés, 1,8 % au-delà du dd → GMP), Magnet M 0,65 → 3,2 s
— les pixels envoyés au GMP sont nécessaires (15-30 % divergent en dd mené à
son terme). ⚠️ Règles : (1) une borne qui décroît vers un point fixe nul
passe en SOUS-NORMAUX (assistance micro-code, +165 % sur l'intérieur de
Mandelbrot Sin) → plancher sur le facteur additif (`SIN_FLOOR`) ; (2) un
majorant `cosh y` du multiplicateur ne s'annule pas près de Re z = ±π/2 et
emballe l'intérieur ; (3) une sortie sur SEUIL (pôle de Magnet,
`|q|² < 1e-24`) se juge sur |q̂| + erreur, pas sur l'erreur seule (verrou
`magnet_pole_exit_is_judged_on_q_plus_error`) ; (4) « dd signalé ≠ GMP » ne
prouve rien : un pixel signalé s'arrête au pas du signalement — pour juger
le dd, le mener à son terme sans borne (`dd_untracked`) ; (5) l'étage GMP qui
arbitre le dd/qd ne descend JAMAIS sous 256 b (`GMP_FLOOR_BITS` ; avec
`precision_bits` abaissé il tombait à 128 b : Mandelbulb 1667 « corrigé » au
lieu de 1492 — même plancher dans `std_reliability`).
**Étage quad-double des boucles scalaires + voies vectorielles du sinus
(2026-11-20)** — `render/scalar_qd.rs` : étage qd tracé (unité 2⁻²⁰⁰) entre
le dd et le GMP pour Alpha, Mandelbulb, Magnet, Sin, Barnsley ; point du
pixel en GMP exact puis converti. `render/scalar_lanes.rs` : étages Sin
dd/qd et Magnet qd sur `DdV`/`QdV` de `direct_simd` ; `dd_trig` réécrit
(e^a et e^−a d'un seul polynôme, ln 2 façon Cody-Waite, Estrin). Bord
256×160 : Mandelbrot Sin 11-16 → 5,6 s (GMP 6,5-9,6 s → 0), Magnet M
≈ ×1,5, comptes d'itérations inchangés. ⚠️ Règles : (1) un étage plus
précis avant le GMP ne tourne QUE si le GMP aurait tourné (`gmp_would_run`
— sinon scène CHAOS : étage cher payé pour des pixels qui restent en f64) ;
(2) en arithmétique « sloppy » l'arrondi d'une somme se compte sur ses
OPÉRANDES ; (3) réduction `m·ln 2` sans Cody-Waite : erreur ∝ m·2⁻¹⁰⁶,
borne fausse dès |y| ≳ 50 ; (4) les voies vectorielles ne paient que si le
pas est long (Sin oui, Magnet dd non : 26 → 46-52 ns/it.) ; (5) un pas
vectoriel n'a pas les bits du scalaire : ses constantes d'erreur se
vérifient contre MPFR pour cette arithmétique-là. **Bornes f64 LINÉAIRES pour Magnet et Sin (2026-11-20)** — `magnet_f64` et
`sin_f64` suivent `E` (racines hors de la chaîne de `E`), plus `E²` : la
minoration au carré du dénominateur `(1−δ)|q̂|² − (1/δ)(2E+ρ_q)²` exigeait
`|q̂| > 45·(2E+ρ_q)` et gonflait `E²` de `(1+δ)⁵/(1−δ)` par pas (×2·10⁶ en
5000 pas d'un cycle presque neutre) — 91 % des signalements Magnet en
venaient. Signalés au bord : Magnet M 39 → 29 %, Magnet J 3,8 → 2,1 %,
Mandelbrot Sin 29 → 24 % ; comptes identiques, 0 px ≠ GMP. Le coût restant
du bord Magnet M est l'étage qd (~la moitié du temps) sur des orbites
bornées CHAOTIQUES menées au plafond : une sonde « disque invariant »
démontrée n'y gagne rien (0-5 %, retirée). Outils `--ignored` :
`diag_magnet_confusion`, `bench_magnet_scenes`.
`FRACTALL_SCALAR_QD=0`, `FRACTALL_SIN_LANES=0`. Verrous
`qd_stage_agrees_with_gmp_beyond_dd`, `qd_trig_matches_mpfr_within_bounds`,
`sin_lanes_trig_matches_mpfr_within_bounds` ; banc `--ignored
bench_correction_stages`.
**Étage triple-double Sin / Magnet et voies AVX2 (2026-12-24)** —
`scalar_lanes::td_stage` (`TdV<8>`) entre le dd et le qd : il règle 98,9 %
des pixels que le dd refuse au bord Mandelbrot Sin (4 501 / 4 552 en
640×400), 96 % au bord Magnet M. Points tirés d'une file COMMUNE à tous les
fils (`lanes_par`) au lieu de paquets fixes ; queues de Taylor en f64
(`load_coef`, `SIN_FULL` / `EXP_FULL`), puissances de 2 exactes sans `powi`.
Bord Mandelbrot Sin 640×400 : 9,4 → 6,0 s ; Magnet M 256×160 0,81 → 0,54 s ;
comptes identiques. ⚠️ Dans une copie `#[target_feature]`, ne JAMAIS passer
le noyau en valeur (`impl Fn`) ni le cacher dans une closure un peu grosse :
l'enveloppe `Fn::call` est compilée à part SANS AVX2/FMA — sortie juste,
étages 3× plus lents, invisible en natif (binaire x86-64 baseline : 1,70 →
0,90 s une fois l'appel direct, = natif). Contrôle : compter les `ymm` par
symbole (`objdump -dC`, `CARGO_PROFILE_RELEASE_STRIP=false`). La
phase f64 tracée passe par lots depuis le 2026-12-25 (`vsin.rs`). **Alpha
Mandelbrot et Mandelbulb** passent par les mêmes voies
(`scalar_lanes_steps.rs`, dd / td / qd) : bord 640×400 en release x86-64
2,08 → 1,23 s et 1,71 → 0,86 s, natif −2 à −6 % (⚠️ un banc à un fil y
annonçait ×3 : juger un étage dans le CLI, tous fils). Sommes dd des voies
en `add_fast` (erreur relative aux opérandes, vérifiée contre MPFR). Verrous
`td_stage_agrees_with_dd_qd_and_gmp`,
`lanes_par_is_independent_of_threads_and_neighbours`,
`avx2_scalar_lanes_match_baseline_lanes` (job baseline seulement).
**Phase f64 PAR LOTS et étages en voies pour Barnsley, Multibrot 2,5 et
Phoenix (2026-12-25)** — les boucles scalaires hors bytecode étaient bornées
par la LATENCE (√ → ÷) : `render/scalar_batch.rs` en avance 8 de front
(Magnet, Alpha, Mandelbulb, Barnsley, Multibrot demi-entier, Phoenix, Nova,
Pickover), bits de `z`, compte ET drapeau « non fiable » identiques à la
boucle scalaire (verrou `batch_matches_scalar_loops_bit_for_bit`). Barnsley,
Multibrot 2,5 et Magnet dd passent par `scalar_lanes`, Phoenix dd par
`scalar_phoenix_lanes.rs` (état (z, y) + ellipsoïde par voie). Bords 640×400,
natif / release x86-64 : Multibrot 4,6 → 1,9 / 5,8 → 1,9 s, Magnet M 3,3 →
2,3 / 7,0 → 2,3, Phoenix 0,94 → 0,54 / 1,64 → 0,63, Nova 1,45 → 0,45, Alpha
1,28 → 0,78, Mandelbulb 0,84 → 0,47, Pickover 0,46 → 0,19. ⚠️ (1) **Un reste
de Newton se lit par `SinNum::approx()` (somme des composantes), jamais par
`hi()`** : après annulation, la renormalisation qd SANS branchement peut
rendre `hi = 0` et la valeur dans la composante suivante dès qu'un opérande a
des composantes nulles (pixel exact en f64) — la correction perdue laissait
2⁻¹⁵⁶ au lieu de 2⁻²⁰⁶, 11 pixels Multibrot « fiables » faux, et la division
de Magnet qd avait la même faille ; un test MPFR à opérandes pleins ne le
voit pas, les verrous mêlent désormais 1 à 4 composantes. (2) UNE fonction
par pas dans les copies AVX2 (`drive_avx2`) : tout inliner dans une seule
triplait la compilation baseline. (3) Barnsley Mandelbrot : la borne en voies
compte l'arrondi de `z ∓ 1` que l'étage scalaire oubliait (5 pixels
« fiables » faux d'une itération sur 23 désormais refusés).
**Vue profonde traversée par le cercle d'évasion (2026-12-25)** — `||z| − R|` y
est sous l'arrondi et le compte faux d'une itération sur jusqu'à la moitié des
pixels, sans emballement. Familles : `delta::circle_undetermined` (pas de sortie
ET précédent, à 1e-9 de R). Mandelbrot : `settle_circle_pixels` en fin de rendu,
une seule orbite GMP, celle du centre (`perturbation/circle.rs` : écart linéaire
en `dc`, reste majoré), puis les étages directs pour les indécis — PAS dans le
traqueur : la correction dd a la même faiblesse au-delà de ~1e30. ⚠️ Au-delà de
1e280 rien ne corrigeait ces pixels jusqu'au 2026-12-27 (moitié de la vue fausse
d'une itération), et y mettre la virgule fixe coûtait des minutes en 720p. Verrou `deep_views_crossed_by_the_escape_circle_match_gmp`
(1e18 à 1e300).
**Newton, Nova et Alpha Mandelbrot Julia suivis (2026-12-25,
`render/scalar_newton.rs`)** — aucun suivi avant : Alpha Julia 100 % de pixels
faux à 1e18, Nova 50 % (une itération d'écart), Newton 3 % à 1e14 puis GMP de
chaque pixel (720p > 25 s). Newton / Nova : même carte, la dérivée exacte se lit
sur le pas déjà calculé (`F' = (d−1)·s/z`), et les trois sorties (évasion, pôle,
convergence `|z'−z| < 1e-7`) sont jugées À CHAQUE pas contre leur erreur. Étages
dd / td / qd en voies (`scalar_lanes_steps::newton_step`, degré dans `k`), GMP
ensuite. Newton : degrés 2 à 64, pixel > 1e-45 (GMP au-delà) ; tout rayon d'évasion
(Nova jusqu'à 1e30). ⚠️ Le test de
convergence de Nova se forme en pleine précision dans les voies : sur les normes
f64 une vue profonde traversée par le seuil partait ENTIÈRE au GMP. Coût 720p :
accueils +20 à +30 ms, Newton 1e14 > 25 → 0,7 s, Nova 1e2 0,15 → 0,32 s, 1e9
0,24 → 1,7 s, 1e14 0,2 → 4,2 s.
Verrous `tracked_newton_and_nova_are_bit_identical_to_production_loops`,
`deep_newton_nova_and_alpha_julia_match_gmp`, `newton_basins_match_gmp` (racine
atteinte : un pixel convergé vaut toujours le plafond, son compte ne juge rien).
**Vues profondes des boucles scalaires (même jour)** — sous un pixel de 1e-13 les
étages td / qd tournent TOUJOURS (le GMP qui suit y est sans budget : les sauter
coûtait ×2 à ×6 — Multibrot 2,5 1e20 > 25 → 3,7 s, Mandelbrot Sin > 25 → 6 s) ;
un Multibrot plafonné en f64 y est essayé aussi, seul le GMP l'épargne. Celtic
Julia y est suivie (50 % de pixels faux dès 1e18 avant). Virgule fixe : quand la
norme f64 ne tranche pas l'évasion, `direct_fixed::side` la forme en entiers
(vue Buffalo 1e24 traversée par le cercle : 50 % de pixels faux → 0).
**Barnsley : précision du GMP final relevée (même jour)** — la carte est affine
par morceaux, l'erreur croît d'exactement |c| par pas : un pixel sorti au pas n
exige `n·log2|c| + 80` bits. Le GMP 256 b, non vérifié, rendait 5 à 7 % de pixels
faux à 3000 it. (1e14, 1e20) : `long_stages` y pourvoit. Verrou
`deep_barnsley_escalates_gmp_precision`.
**Multibrot DEMI-entier suivi (2026-12-04)** — types 23 et 29, `d = k + ½`
avec k ≥ 2 (défaut 2,5, `tracked_half_power` ; autres puissances :
`tracked_any_power`). Boucle f64 tracée bit-identique à
`iterations::multibrot{,_julia}` (`cpow_half_int`) : multiplicateur =
dérivée EXACTE `d·(|z| + E)^(d−1)`, majorée par convexité de `t^(d−1)`
(`a^(d−1) + E·(d−1)·(a + 0,25)^(d−2)`, racines hors de la chaîne de `E`) ;
**coupure** de √z (axe réel négatif) : si `B(ẑ, E)` la touche, saut borné
par `2(|ẑ| + E)^d` (emballe la borne, sauf près de 0). Étages dd/qd
(`csqrt_dd`/`csqrt_qd` : Newton depuis la racine f64/dd, erreur de
`z^k·√z` vérifiée contre MPFR à 1/80 de la borne), puis GMP sous budget.
Accueil 64×40 : 4 px faux (juge convergé) → 0 ; bord ×4096 : 1548 → 1365
seulement — les bornes sont SERRÉES (sensibilité réelle mesurée le long de
l'orbite GMP 512 b : le dd règle jusqu'à ~2⁹⁰, le qd ~2¹⁹⁰), mais la
coupure replie le plan comme une famille à pliage : ~30 % des pixels sont
des orbites bornées CHAOTIQUES (2²⁰⁰-2³⁵⁰) et le reste des évadés exige le
qd ou le GMP hors budget (qd forcé sur ce bord : 12 → 114 s pour 17 % des
pixels — rejeté). Coût
640×400 : traqueur +2 % ; accueil 0,16 → 0,40 s, bord 4,9 → 12,0 s (étage
dd : 32 k pixels réglés sur 154 k tentés). Diagnostics `--ignored`
`diag_multibrot_edge` (sensibilité par pixel), `diag_multibrot_wrong` ;
verrous `multibrot_tracking_matches_gmp`, `multibrot_power_dd_qd_match_mpfr`,
`multibrot_branch_cut_is_flagged`.
⚠️ **L'emballement ne voit pas un bord PARABOLIQUE** (2026-11-19) : près
d'un point parabolique l'erreur ne s'amplifie pas exponentiellement, elle
déplace le temps de transit du goulot, et l'orbite s'évade quelques pas plus
tard — la borne dd vaut alors une fraction de |z|, très loin de 1e30. Vallée
des éléphants 1e7 au plafond de la sonde auto (60 000) : 1,17 % de pixels
faux, tous des valeurs dd « fiables ». D'où le test d'évasion relatif
(`E ≥ 0,01·|z|` ⇒ second essai sans BLA, puis qd / GMP) dans
`correct_pixels_dd`, à toute profondeur depuis le 2026-12-26. Le plafond FIXE (2500) de l'axe truth
ne pouvait pas le voir : c'est la scène à plafond auto qui l'a montré.
**Vue peu profonde : corriger par itération DIRECTE dd puis qd, jamais par
perturbation dd (2026-11-19)** — pixel ≥ 1e-13, Mandelbrot, dans
`recompute_pixels_cpu` et la correction plein cadre. La référence au centre
s'y évade tôt (1 767 points aux éléphants 1e7) : chaque pixel rebase sans
cesse, la BLA ne saute rien, et la perturbation dd coûte ~7× l'itération
directe dd. Chaîne : perturbation f64 tracée → **dd direct** → **qd direct**
(`direct_dd.rs` générique sur `DirectNum`, `iterate_direct_qd`) → GMP.
Éléphants 1e7, 60 000 it., 256×160 : GMP 1 848 px → 63, correction ÷2,5-3,
pixels faux 12 → 6 ; perturbation FORCÉE sur la même vue 4,2 % de pixels
faux → 6 px. Le qd direct règle ~98 % de ce que le dd refuse pour ~2,5×
moins cher que le GMP 256 b. ⚠️ Au bord parabolique à fort plafond le traqueur NE
surestime PAS : 73 % des pixels signalés (12 944 / 17 747) sont réellement
faux en f64 brut — le levier est le prix par pixel, pas le détecteur.
**Référence de correction du path standard dans le cache d'orbite**
(`correct_std_pixels_cached`) : relue au rendu final après sonde et entre
passes GUI (pas entre tours de sonde : `is_valid_for` exige un plafond ≥).
Verrous `direct_qd_stage_agrees_with_gmp_beyond_dd`,
`std_correction_reference_goes_through_the_orbit_cache`,
`parabolic_edge_at_auto_cap_matches_gmp` (étendu à la perturbation forcée).
**Où va le temps de la correction d'un bord parabolique (2026-12-04)** —
éléphants 1e7, 60 000 it., 720p : 32 s dont 29 s de correction (44,7 % de
pixels signalés) — dd direct 8,7 s, qd direct 15 s, GMP 5,4 s (1 724 px au
plafond), phase f64 3 s seulement. `FRACTALL_PERTURB_STATS=1` imprime
désormais `[DIRECT-STAGE] kept_iters=… refused_iters=…` par étage : le dd
abandonne en moyenne à **84-87 % de l'orbite** des pixels qu'il refuse (38 %
de ses itérations sont perdues, 13 % de la correction).
⚠️ **Ne PAS tenter une « descente de précision » le long de l'orbite**
(finir en dd un pixel qd, en f64 un pixel dd, en transportant la borne — une
erreur injectée tard n'est amplifiée que par le reste de l'orbite, l'idée est
rigoureuse) : mesuré sur cette scène, la fin en dd d'un pixel qd est refusée
dans 832 cas sur 916 même en ne lui confiant que la moitié de l'horizon du
dd (+15 à +21 % sur l'étage qd), et dd → f64 ne rend que −18 % de l'étage dd
(−3,5 % de la correction). Cause : l'amplification n'est pas stationnaire,
elle est concentrée dans la bouffée chaotique qui précède l'évasion — toute
l'orbite avant elle exige la pleine précision. Diagnostic rejouable :
`cargo test --release --lib precision_descent -- --ignored --nocapture`.
Leviers restants, tous lourds : prédicteur de refus du dd, voies
vectorielles pour le traqueur Phoenix (l'étage triple-double est livré,
ci-dessous).
**Étage triple-double DIRECT entre le dd et le qd (2026-12-04)** —
`direct_simd::TdV` (~159 b, trois composantes, 8 voies, sans branchement,
`two_prod` par `eft` comme dd/qd) + `perturbation::direct_td_pixels` ;
chaîne `direct_stages` = dd → **td** → qd → GMP, et la correction
plein cadre peu profonde (`direct_beyond_dd_pixels` : td puis qd). Le dd
refuse à 84-87 % de l'orbite : la plupart de ses refus n'ont besoin que de
quelques dizaines de bits de plus. Unité `U_TD` = 2⁻¹⁵² ; erreur mesurée
contre rug 512 b ≤ 2⁻¹⁵⁷·¹ relative aux opérandes (annulation, composantes
nulles, opérandes issus d'une somme annulée — `tdv_ops_match_rug_within_
td_unit`, assertion ≤ U_TD/16). Banc mono-fil (`bench_direct_simd`) : td
10,9 ns/it. contre qd 27,8 et dd 7,1. Éléphants 1e7, 60 000 it., 640×360,
4 cœurs chargés (médiane de 3, `FRACTALL_DIRECT_TD=0` contre défaut) :
td garantit 19 862 des 23 007 pixels du qd (86 %, 360 M des 455 M
itérations) ; qd 5,52 s → td 1,98 s + qd 1,19 s ; dd+td+qd 8,65 → 6,20 s
(−28 %) ; total 11,46 → 9,11 s. Canal d'itérations du `.fmap` IDENTIQUE
(230 400 px, 0 écart), même GMP (434 px). Bords Julia / Tricorn ×4096 de
l'axe `types` : inchangés (Julia : le dd suffit ; Tricorn : les 157 px qd
passent au td, 0,011 → 0,004 s). ⚠️ Dans `TdV::add`, la recombinaison de
tête est en `two_sum` (pas `quick_two_sum`) : après annulation |s1| peut
dépasser |s0|. Verrou `direct_td_stage_agrees_with_qd_and_gmp_beyond_dd`
(td == qd == GMP, chaîne td→qd == qd seul). `FRACTALL_DIRECT_TD=0`.
**Étages directs en VIRGULE FIXE (`bytecode/direct_fixed.rs`, 2026-12-25)** —
une orbite chaotique qui s'évade au pas n exige ~n bits : sur les accueils à
pliage les pixels que le qd refusait partaient au GMP 256 b, NON VÉRIFIÉ et
souvent faux. Nombre = N chiffres signés de 28 bits (un seul entier), 8 voies
`i64`, trois carrés x², y², (x+y)² et une retenue par composante, borne
d'erreur ABSOLUE (`step_ulps`, verrou contre GMP). Chaîne : dd → td → **224 b
(à la place du qd, resté en repli hors domaine : un seul `Sqr`, bailout ≤
1000)** → **476 b** → **980 b** → plus large (`long_stages`) .
ns/it. à un fil : 224 b 14, 476 b 42, 980 b 154 (qd 33, GMP 256 b ~150).
Accueils 64×40 contre 512 = 1024 = 2048 b : Buffalo 11 → 2 px faux, Celtic
11 → 3, Burning Ship 2 → 0 ; éléphants 1e7 640×360 contre GMP 1024 b : 21 → 0
(14 étaient des valeurs du GMP 256 b). ⚠️ (1) Dérouler le carré au-delà de 18 chiffres ou en portable : build de 2 à > 10 min ; l'autovectorisation d'un carré
déroulé s'effondre au-delà de ~10 chiffres (`vpgatherqq`, `imul`) : les voies
passent par `trait Lanes`, intrinsèques AVX2 et version portable identiques au
bit (verrou `avx2_fixed_lanes_match_portable_lanes`) ; (2) `[__m256i; 2]::map`
n'est PAS fondu : un appel par registre, ×3 ; (3) file commune aux fils : une
voie libre ne retape pas le compteur partagé une fois la file vide.
**Descente de précision (même jour)** — l'erreur d'une orbite chaotique croît
d'environ 1 bit par itération : dès que la borne vaut 2²⁴ unités du palier plus
court (`LADDER`), l'orbite y finit avec moins de chiffres (mêmes entiers que le
noyau court, verrou `short_steps_equal_the_shorter_kernel`). Étage 980 b −25 %,
mêmes pixels garantis. Des paliers plus serrés n'apportent rien. (Contraire du
dd → f64 mesuré perdant le 2026-12-04 : là, l'amplification est concentrée à la
fin.) `FRACTALL_FIXED_DESCENT=0`.
**Étages directs : file commune, points séparables, saut par échantillon** —
dd / td / qd tirent leurs points d'une file commune aux fils ; `direct_points`
convertit un x par colonne et un y par ligne ; `sampled_stage` passe d'abord 1
pixel sur 64 et saute l'étage s'il garantirait trop peu d'itérations (≥ 8 192
pixels). 720p : Buffalo 1e14 7,2 → 4,8 s, 1e20 7,6 → 5,2, Burning Ship 1e20
(`all`) 2,9 → 2,2, Celtic 1,1 → 0,9, Perp. BS 0,7 → 0,56.
**Même nuit, noyau par lots f64** : le test d'évasion ne jugeait que le pas de
SORTIE ; un point resté juste sous le cercle au pas d'avant (vérité = compte
− 1) passait pour fiable — verrou `near_miss_before_the_escape_step_is_flagged`.
**Étages directs VECTORISÉS (`bytecode/direct_simd.rs`, 2026-11-19)** —
8 pixels de front, chaque composante dd/qd est un vecteur de 8 flottants,
voie rechargée dès qu'elle sort. dd : 27,7 → 8,0 ns/it. (natif), 33,5 →
15,4 (baseline x86-64 des releases) ; qd : 121,6 → 32,6 / 150,8 → 74,9.
Éléphants 1e7 60 000 it. 256×160 : correction 7,65 → 2,73 s. dd identique
au bit à `iterate_direct_dd` ; le qd a une renormalisation SANS branchement
(bits de z ≠ ancien `Qd` quand une composante est nulle, borne U_QD = 2⁻²⁰⁶
vérifiée contre rug) ; l'ancienne boucle reste en témoin
(`iterate_direct_qd_branchy`). ⚠️ Des voies entrelacées sur un dd/qd
scalaire à branches ne donnent que ×1,5 : le gain vient de la
VECTORISATION, donc d'une arithmétique sans branchement. ⚠️ Sans `fma` à la
compilation (releases x86-64 baseline), `f64::mul_add` est un APPEL libm, ni
inliné ni vectorisé : `two_prod` passe par `cfg!(target_feature = "fma")`
sinon découpage de Dekker (mêmes bits, verrou `dekker_matches_fma`).
**Étage f64 sauté quand la référence est courte** (`short_reference_skips_
f64` : vue peu profonde ET référence évadée avant le quart du plafond) :
une perturbation autour d'une référence évadée tôt n'est qu'une itération
directe avec frais généraux, et son traqueur ratait un décalage d'une
itération au bord parabolique (éléphants : 6 → 2 px faux). Référence
intérieure (seahorse) : l'étage f64 avec BLA reste 3-20× moins cher, gardé.
`FRACTALL_SHALLOW_SKIP_F64=0`. Banc : test `--ignored bench_direct_simd`.
**FMA / AVX2 choisis À L'EXÉCUTION dans les binaires baseline x86-64
(`fractal/eft.rs`, 2026-11-20)** — `eft::two_prod` (partagée par `dd.rs`,
`qd.rs`, `direct_simd`) : `mul_add` en ligne si FMA à la compilation,
fonction `#[target_feature(enable="fma")]` si le CPU l'a (détection
`OnceLock`), Dekker sinon. `eft::avx2_fma_dispatch()` aiguille vers des
copies `#[target_feature(enable="avx2,fma")]` des noyaux chauds : étages
directs dd/qd, noyau par lots f64 (`interp_batch`), boucles rapides de
perturbation f64 (`pixel_loop`) — identiques au bit près (Rust ne contracte
jamais `a*b+c`), seul `unsafe` = l'appel. Baseline ramené au natif :
éléphants 4,40 → 2,20 s, seahorse lots 2,27 → 1,62 s, phase pixels e50
×1,30. ⚠️ (1) En baseline `mul_add` appelle la glibc, qui passe par
l'instruction matérielle (~4 ns) : Dekker scalaire est PLUS LENT sur un CPU
à FMA, et Dekker vectorisé SSE2 pire encore (9,7 vs 5,6 s) — il ne sert
qu'aux CPU sans FMA ; (2) `inline(always)` sur le corps du noyau par lots
rend le natif ×2 plus lent : le poser par `cfg_attr(not(avx2+fma), …)` ;
(3) sans SSE4.1 `floor/round/trunc/ceil` sont logiciels — hors des boucles
chaudes. Reste : Lyapunov baseline ×1,2-1,4 ; MinGW et CPU sans AVX2 non
mesurés. `FRACTALL_SIMD_DISPATCH=0` (A/B).
⚠️ **Ne pas chercher à resserrer le terme `l·ε` du saut BLA f64** : à
ε = 2⁻⁵³ la troncature réelle est négligeable (borne du second ordre
implémentée et testée : la substituer revient à retirer le terme) et c'est
CE terme qui attrape les pixels faux — sans lui e227 1 → 390 faux non
signalés. Il sert de proxy de la masse d'erreur des `l` pas sautés. Environ
un pixel signalé sur deux est réellement faux ; le levier coût est le prix
de la correction, pas le détecteur (`scripts/reliability_confusion.py`).
⚠️ **Référence dont `Z[0] ≠ 0` (Julia : elle part du centre de la vue) :
le rebase est RELATIF à `Z[0]`** — critère `|z − Z[0]| < |δ|`,
`δ := z − Z[0]`, sur TOUS les chemins (fast-path, générique, HP exp, GMP,
kernels GPU f32 et f64). Deux défauts fermés le 2026-11-06 : (1) rebaser
comme si `Z[0] = 0` rendait 92-99 % de pixels faux sur toute vue Julia non
centrée en 0 (le preset `julia-siegel-disk`, centré en 0, ne pouvait pas le
voir) ; (2) `z − Z[0]` doit être formé `(Z[m] − Z[0]) + δ`, JAMAIS
`(Z[m] + δ) − Z[0]` : δ y est absorbé, et sur un centre PÉRIODIQUE (cible
d'un zoom auto-similaire) le pixel rebasait sur δ = 0 — 100 % de pixels
faux. Verrous `julia_rebase_is_relative_to_reference_origin`,
`julia_view_centred_on_a_fixed_point_matches_gmp`, preset `julia-edge-e20`.
Même classe : une famille Mandelbrot-like à **graine non nulle** (z₀ = seed,
métadonnées éditées) a aussi `Z[0] ≠ 0` — `wisdom::select_algorithm` ne la
route JAMAIS en perturbation (19 % de pixels faux mesurés ; verrou
`seeded_mandelbrot_is_never_rendered_by_perturbation`). L'axe fuzz du
harness sonde désormais Julia HORS CENTRE (`fuzz_scenes.generate_julia`).
⚠️ **Aucune lecture d'environnement hors `OnceLock` dans les fichiers du
chemin par pixel** (verrou de source
`hot_path_sources_only_read_env_through_once_lock`) : `std::env::var` par
pixel = ~250 ns + verrou global — réintroduit puis retiré la même nuit.
⚠️ **Tout chemin qui recalcule un pixel doit ajouter `centre_vue − cref`
au dc** (`resolved_sampling.ref_offset`, non nul quand l'orbite du cache est
réutilisée hors centre — `can_subset_reuse`, GUI seulement) : le plein cadre
et la correction GMP le faisaient, `correct_pixels_dd` non (39 pixels
corrigés sur 39 faux, verrou
`panned_view_with_reused_orbit_matches_fresh_render`). Les rendus sans cache
d'orbite (CLI, quality, harness) ne peuvent PAS voir cette classe de défaut.
Au tier exp (|dc| < 2⁻⁹⁰⁰, garde d'entrée du chemin rapide dd) le traqueur dd
est `reliability_dd_exp::ShadowTrackerDdExp` (borne et magnitudes en
`FloatExp`) : le traqueur f64 y sous-débordait et restait à 0.
⚠️ **Scène au-delà du dd = frame dd payée pour rien** (super_dense : 3 s →
132 s à 48² pour une image aussi fausse, avec avertissement) — TODO
G14.1 (k). Remède en OPT-IN : `FRACTALL_DD_PROBE=1` (sonde de ≤ 256 pixels
avant l'escalade frame ; majorité au-delà du dd ⇒ f64 gardé + avertissement ;
super_dense 132 → 10,4 s, lethal_weapon inchangé au pixel près).
⚠️ Le juge de ces
défauts n'était AUCUN axe de routine : c'est le rendu de production comparé
au tier dd (lui-même vérifié contre GMP) sur le corpus `toml/` qui les a
trouvés — quality juge 17 presets, precision juge l'orbite.

**Correction dd (2026-11-06)** : boucle dd en double-double « nu » mis à
l'échelle 2^s (`pixel_loop_dd.rs`, bit-identique à la boucle
`DoubleDoubleExp`, ×2-5 ; `FRACTALL_DD_FAST=0`) ; la correction ne bâtit que
la table BLA dd, niveaux ≥ `BLA_SKIP_LEVELS` (pic RSS dragon 1 063 → 329
Mo) ; partie basse capturée PARESSEUSEMENT (un Z GMP toutes les 1024
itérations dans `high_precision_data`, relecture parallèle seulement si un
pixel est flaggé ; `FRACTALL_LAZY_LO=0`).

**Tier dd de la perturbation en voies vectorielles (2026-12-25)** —
`pixel_loop_dd_lanes.rs` : 8 pixels de front, chacun à son propre indice de
référence ; pas direct et saut BLA sont le MÊME calcul `δ' = P·δ + Q·dc`
(`(2Z+δ, 1)` ou `(A, B)`), donc des voies qui divergent avancent ensemble.
Mêmes décisions et même traqueur que la boucle mono-pixel, pas les mêmes bits
(sommes à erreur relative aux opérandes) : comptes identiques sur e227,
dragon, e50, PNG à l'octet. Sert la correction (`correct_pixels_dd`) et la
frame dd (`--dd-tier`, `[DD-ESCALATION]`, par tuile : `delta::DdLanesFrame`).
Étage dd e227 320×200 3,86 → 0,75 s (total 6,35 → 3,30) ; `--dd-tier` e50
29,3 → 6,1 s, e227 25,6 → 8,7. Repli mono-pixel : sans FMA, dc < 2⁻⁹⁰⁰,
suivi coupé ou en `observe`, orbite à période de Brent.
Verrous `dd_lanes_agree_with_single_pixel_loop` (bord parabolique, spirale,
dragon ; indépendant du nombre de fils), `avx2_dd_lanes_match_baseline_lanes`.

**Sauts du second ordre (`bla_quad.rs`, 2026-12-26)** — un pas direct est
EXACTEMENT quadratique ; la BLA jetait δ² à chaque pas (rayon ∝ ε). On garde
`δ' = Aδ + Bc + Cδ² + Dδc + Ec²` : seule la composition tronque (degré 3), le
rayon croît en √ε à erreur `l·ε` égale. C, D, E en f64 suffisent à toute
précision tant que leur part reste petite (θ). Sert la boucle f64 Mandelbrot, la
correction et la frame dd, le td et le qd. 960×540, comptes inchangés : e227
17,9 → 9,6 s, dragon 7,5 → 5,2, e50 4,8 → 1,2, seahorse 1e20 2,2 → 0,7.
⚠️ (1) `|c|²` sous-déborde sous 1e-154 : n'en former que la racine ; (2) la table
part de l'indice 1 (`Z₀ = 0` rend le pas 0 purement quadratique) ; (3) un saut
coûte ~10 pas directs : 32 pas au moins en f64, 8 en dd et au-delà ; (4) un saut
est refusé si `2E > r` ; (5) l'essai Harmonic LA (`harmonic_beats_bla`) se compte
contre CES sauts, sinon il gagne à tort.
**Boucle f64 en voies** (`pixel_loop_lanes.rs`) : 8 pixels de front, bits de la
boucle mono-pixel à table égale. **Au-delà de 1e280** (`…_exp.rs`,
`…_dd_lanes_deep.rs`) : sauts et pas à |δ| < 2⁻³⁸⁰ pixel par pixel à exposant
étendu, les autres (de loin les plus nombreux) dans les mêmes voies, `dc` y étant
sous l'arrondi compté. Phase pixels ÷3 sur 33 vues du corpus, 107 → 62 s au total.
**Pixels au-delà du dd (`correct_qd.rs`)** : td, qd puis virgule fixe
(`long_stages`), le tout dans le budget de travail mesuré sur un échantillon ; un
étage qui coûte plus qu'il n'épargne au suivant est sauté. Le plafond de 1 % de
pixels laissait lethal_weapon (24 %) et super_dense (68 %) à leur valeur dd fausse.
⚠️ **Pixel central** (`central_bound`) : son erreur se suit en `FloatExp`. En f64
l'arrondi restait à 2⁻⁹⁹⁸, donc au-delà de ~1e280 TOUTE image de dimensions
impaires refaisait ce pixel au GMP (e1298 en 41×25 : 14,3 → 0,8 s).
**Intérieur prouvé par blocs** (`interior.rs`, `interior_blocks.rs`) : un cycle
attractif suivi au premier ordre dans un pavé garantit le plafond (Mandelbrot,
Tricorn, Multibrot entier). Le `z` au plafond d'un pixel prouvé n'est pas garanti.
**Étages f64 inutiles sautés sur échantillon** : bords où presque tout est signalé
(`Coarse`, 60 % en perturbation, 90 % sur le path standard).
**Virgule fixe sur la carte graphique** (`gpu/fixed/`) : mêmes entiers que le
processeur, échantillon recalculé par lui à chaque appel. ⚠️ Lots ≤ 64 Mio (moitié
moins à 144 chiffres) : la carte tombe au dixième de sa vitesse au-delà. ⚠️ Près du budget, elle peut changer
QUELS pixels restent non garantis.
Verrous `jumps_match_direct_steps_within_the_tracked_error`,
`extended_jumps_match_direct_steps_within_the_tracked_error`,
`second_order_jumps_keep_the_counts`, `exp_lanes_keep_the_counts`,
`deep_lanes_agree_with_single_pixel_loop`.

**Session du 2026-12-27**
- **Noyaux GMP** (`fractal/gmp_kernels.rs`) : GMP 6.3.0 donne ses noyaux génériques à
  tout Intel plus récent que Kaby Lake ; ceux de Broadwell, dans la même
  bibliothèque, sont installés au démarrage (−30 % par produit, −40 % par carré,
  mêmes bits). Linux x86-64 seulement.
- **Orbite de référence** : trois carrés sur trois cœurs (`orbit_par.rs`) et
  précision DESCENDANTE (`orbit_descent.rs` : les chiffres sous l'erreur déjà
  acquise ne servent à rien). triangle 11,5 → 4,0 s, e8000 1,4 → 0,45.
- **Étage dd en AVX2 à toute profondeur** (`pixel_loop_dd_rounds.rs`), quad-double
  au-delà de 1e250 (`pixel_loop_qd_deep.rs`).
- **Pixel central** (image impaire, `dc = 0`) : au plafond sur une référence
  tronquée, prouvé piégé (`delta::central_trapped`) ; sinon une orbite directe
  tracée sur trois cœurs (`lone_pixel.rs`), bornée à ~5 s. ⚠️ Toute mesure de vue
  profonde se fait AUSSI en dimensions impaires (213×121) : neuf scènes y
  dépassaient 45 s sans que rien ne le montre en 640×360.
- **`--find-nucleus`** : dérivées à exposant étendu, la passe de période sert de
  premier pas de Newton (e50 213×121 > 25 → 0,3 s). Ces vues passent désormais par la
  correction ordinaire : elles gardaient des pixels faux (e50 9 / 576).
- **Barnsley par SAUTS exacts** (`render/barnsley_jumps.rs`) : carte affine par
  morceaux, une seule multiplication longue pour `m` pas une fois leurs signes lus en
  f64. La carte graphique reprend au-delà d'un coût (`JUMPS_LOSE`). ⚠️ L'erreur
  `e`, suivie en f64, débordait entre deux descentes au-delà de 16 000 bits : pixels
  refusés à tort, avertis comme « budget » (verrou `very_long_orbits_match_plain_gmp`).
  ⚠️ Un modèle de coût faux d'un facteur 9 faisait dépenser 16 s de preuves pour
  épargner 3 s d'orbites : le recaler dès qu'un étage accélère.
- **Noyaux WGSL** : naga relit les expressions d'une fonction depuis le début à
  chaque ajout, sa traduction est QUADRATIQUE en expressions — une grande
  expression par colonne plutôt que des variables ; largeurs du plan compilées
  ensemble (`gpu::fixed::prepare`).
- **Carte graphique au bon prix** : jugée à pleine charge (258 pixels ne la
  remplissent pas : elle était écartée à tort), noyaux jusqu'à 144 chiffres (172
  déborde des registres, pas plus vite que le processeur), et le plan de largeurs se
  refait dès que sa vitesse est mesurée (`gpu::price`, 1/6 du prix du processeur).
  lethal_weapon 320×180 222 → 42 s ; Burning Ship ×4096 à 8 000 it. 640×360 96,6 →
  8,8 s, comptes identiques. ⚠️ Avant d'accuser un noyau, varier la taille des lots :
  118 chiffres prenaient 20,6 s par lots de 128 Mio, 2,5 s par lots de 64.
- **Pixel isolé** abandonné dès que son orbite demande plus que ce que décrit le
  centre ; orbite quad-double prise PENDANT l'orbite GMP au-delà de 16 384 bits.
- **Densité** (`density/trajectory.rs`) : abscisses et ordonnées en deux tableaux,
  note et dépôt par paquets de 8, plans par fil seulement si un lot dépose assez
  (`Density::expect`, sinon les vues d'accueil perdent). ⚠️ Les étapes d'amorçage ne
  règlent plus la taille des lots : le premier lot mesuré durait tout le budget.
- **Chasse aux pixels faux** : `scripts/hunt_edges.py` (bords tirés au hasard, vues
  structurées seulement, GMP à deux précisions). ⚠️ Une chasse sur des vues
  uniformes ne prouve rien : la première version en jugeait 9 sur 10.

**Sauts d'ordre 5 (`bla_series.rs`, 2027-01-01)** — sous 1e280, les tables f64 et
double-double gardent les puissances de `δ` jusqu'au degré 5 (`c`, des dizaines
d'ordres de grandeur plus petit, reste au second) : le rayon croît en `ε^(1/5)` au lieu
de `ε^(1/2)`, à erreur comptée égale. Tout est relatif au rayon du nœud (pas de
débordement) et CHAQUE terme abandonné est majoré. e50 : 2 801 → 659 pas directs et
139 → 46 sauts par pixel, temps ÷2 ; comptes identiques sur le corpus. ⚠️ (1) la pente
du traqueur se calcule au point (`bend_high`) : la majorer par `θ` la gonflerait sur
des centaines de sauts ; (2) en double-double, `h₃…h₅`, `D` et `E` sont en f64 : leur
part est bornée À PART (`Limits::tilt`), rien ne lie `h₃` à `h₂²` ; (3) au-delà de
1e280, second ordre : un saut à exposant étendu coûte plus que le rayon n'épargne
(+10 à +38 % mesuré, `HIGH_LEAST`) ; (4) l'ordre 6 n'apporte rien ; (5) triple et
quad-double restent au second ordre. Les rayons se lisent dans un tableau rangé par
indice (`Pyramid::reach`), et la longueur du saut sans attendre le nœud (`longest`).
Verrous `higher_orders_widen_the_radii`, `jumps_match_direct_steps_within_the_tracked_error`.

