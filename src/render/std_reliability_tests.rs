//! Verrous de [`super`] : suivi et correction du path f64 standard.

use super::*;
use crate::fractal::bytecode::compile_formula;
use crate::fractal::perturbation::direct_dd_pixels;
use crate::fractal::default_params_for_type;

fn phase(ty: FractalType) -> Vec<Phase> {
    compile_formula(ty, 2.0).unwrap().phases
}

/// E2E par le dispatcher unique : seahorse 1e10, 2500 it., rendu Auto
/// (path f64 standard à cette taille de pixel) contre le GMP pur. Sans
/// suivi le path standard rend ~8 % de pixels faux ; avec, au plus un
/// résidu de quelques pixels.
#[test]
fn std_path_matches_gmp_on_a_chaotic_edge() {
    use crate::fractal::AlgorithmMode;
    let (w, h) = (96u32, 60u32);
    let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
    p.center_x_hp = Some("-0.743643887037158704752191506114774".into());
    p.center_y_hp = Some("0.131825904205311970493132056385139".into());
    p.center_x = -0.743_643_887_037_158_7;
    p.center_y = 0.131_825_904_205_311_97;
    p.span_x = 4e-10;
    p.span_y = 4e-10 * h as f64 / w as f64;
    p.span_x_hp = None;
    p.span_y_hp = None;
    p.iteration_max = 2500;
    assert_eq!(
        crate::fractal::wisdom::select_algorithm(&p, crate::fractal::wisdom::Device::Cpu),
        crate::fractal::wisdom::Algorithm::StandardF64,
        "la scène doit passer par le path f64 standard"
    );
    let prod = crate::render::render_escape_time(&p);
    let mut g = p.clone();
    g.engine.algorithm_mode = AlgorithmMode::ReferenceGmp;
    let gmp = crate::render::render_escape_time(&g);
    // Référence sans correction : le noyau par lots nu.
    let phase = crate::fractal::bytecode::formula_for_params(&p).unwrap().phases;
    let pts: Vec<Complex64> = (0..(w * h) as usize)
        .map(|k| {
            let (i, j) = (k % w as usize, k / w as usize);
            Complex64::new(
                p.center_x + ((i as f64 + 0.5) / w as f64 - 0.5) * p.span_x,
                p.center_y + ((j as f64 + 0.5) / h as f64 - 0.5) * p.span_y,
            )
        })
        .collect();
    let mut raw = vec![0u32; pts.len()];
    let mut zs = vec![Complex64::new(0.0, 0.0); pts.len()];
    crate::fractal::bytecode::interp_batch::iterate_bytecode_f64_batch(
        &phase, &pts, p.seed, false, 2500, p.bailout, &mut raw, &mut zs,
    );
    let wrong = |a: &[u32]| a.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
    let before = wrong(&raw);
    let after = wrong(&prod.iterations);
    assert!(before * 100 > pts.len() * 3, "sans suivi : {before} pixels faux attendus en masse");
    assert!(after <= 3, "path standard corrigé : {after} pixels ≠ GMP (avant : {before})");
}

/// Bord PARABOLIQUE au plafond que choisit la sonde d'itérations
/// (vallée des éléphants 1e7, 60 000 it.) : la borne dd des pixels
/// corrigés ne s'emballe pas — l'orbite s'évade juste après le goulot —
/// mais elle est comparable à |z|. Avant le test d'évasion relatif des
/// vues peu profondes (`shallow_dd_escape_rel`) : 1,2 % de pixels faux
/// contre GMP pur à 128×80, invisibles au plafond 2500.
#[test]
fn parabolic_edge_at_auto_cap_matches_gmp() {
    let (w, h) = (64u32, 40u32);
    let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
    p.center_x_hp = Some("0.27631692275258796".into());
    p.center_y_hp = Some("0.0085".into());
    p.center_x = 0.276_316_922_752_587_96;
    p.center_y = 0.0085;
    p.span_x = 4e-7;
    p.span_y = 4e-7 * h as f64 / w as f64;
    p.span_x_hp = None;
    p.span_y_hp = None;
    p.iteration_max = 60_000;
    assert_eq!(
        crate::fractal::wisdom::select_algorithm(&p, crate::fractal::wisdom::Device::Cpu),
        crate::fractal::wisdom::Algorithm::StandardF64,
    );
    let prod = crate::render::render_escape_time(&p);
    let mut g = p.clone();
    g.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
    let gmp = crate::render::render_escape_time(&g);
    let wrong = prod.iterations.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
    // Anti-vacuité : la vue a bien un bord (ni tout évadé tôt, ni intérieur).
    let late = gmp.iterations.iter().filter(|&&n| n > 5_000).count();
    assert!(late * 20 > (w * h) as usize, "scène sans bord tardif ({late})");
    assert!(wrong * 500 <= (w * h) as usize, "{wrong} pixels ≠ GMP pur sur {}", w * h);
    // Même vue en perturbation FORCÉE (plein cadre) : ses pixels au-delà
    // du dd dépassaient les plafonds qd (1 %) et GMP (0,1 %) en fraction
    // de pixels et restaient faux (4,2 % à 256×160). Le qd direct sous
    // budget en itérations (`SHALLOW_QD_ITER_BUDGET`) les corrige.
    let mut f = p.clone();
    f.engine.algorithm_mode = crate::fractal::AlgorithmMode::Perturbation;
    let forced = crate::render::render_escape_time(&f);
    let wrong = forced.iterations.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
    assert!(wrong * 500 <= (w * h) as usize, "perturbation forcée : {wrong} pixels ≠ GMP pur");
}

/// Vue de l'axe `types` (zoom = 4/span_x, plafond figé).
fn scene(ty: FractalType, cx: f64, cy: f64, zoom: f64, w: u32, h: u32, n: u32) -> FractalParams {
    let mut p = default_params_for_type(ty, w, h);
    p.center_x = cx;
    p.center_y = cy;
    p.center_x_hp = Some(format!("{cx:?}"));
    p.center_y_hp = Some(format!("{cy:?}"));
    p.span_x = 4.0 / zoom;
    p.span_y = p.span_x * h as f64 / w as f64;
    p.span_x_hp = None;
    p.span_y_hp = None;
    p.iteration_max = n;
    p
}

/// L'étage double-double DIRECT de la correction `GmpCapped` ne rend que
/// des valeurs que le GMP pur confirme : sur des vues de bord de familles
/// à PLIAGE (abs), Mandelbrot-like comme Julia, chaque pixel que le dd
/// déclare fiable a le MÊME compte que le chemin tout-GMP. Au pli, la
/// borne absolue reste valable (|abs(x+e) − abs(x)| ≤ |e|) : aucun test
/// « |Re z| ≤ E » n'est nécessaire, et l'anti-vacuité vérifie que le dd
/// garantit bien des pixels ET en refuse.
#[test]
fn direct_dd_stage_agrees_with_gmp_on_fold_families() {
    let cancel = AtomicBool::new(false);
    let cases = [
        (FractalType::PerpendicularBurningShipJulia, 0.321075439453125, -0.36871948242187497),
        (FractalType::BurningShipJulia, -0.476837158203125, -1.077777099609375),
        (FractalType::BurningShip, -0.857635498046875, -0.591802978515625),
        (FractalType::Celtic, -1.2645797729492188, -0.14105072021484374),
        (FractalType::Buffalo, -1.524261474609375, -0.731927490234375),
    ];
    let (mut total_ok, mut total_refused) = (0usize, 0usize);
    for (ty, cx, cy) in cases {
        let p = scene(ty, cx, cy, 4096.0, 24, 16, 1500);
        let phase = direct_dd_phases(&p, true).expect("phase dd");
        let ctx = GmpPointContext::new(&p);
        let all: Vec<usize> = (0..(24 * 16)).collect();
        let (dd, refused, _) = direct_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &all);
        let gmp = gmp_pixels(&p, &ctx, &cancel, &all).unwrap();
        for &(idx, it, z) in &dd {
            let (_, git, gz) = gmp[idx];
            assert_eq!(it, git, "{ty:?} pixel {idx} : dd {it} ≠ GMP {git}");
            // z final : garanti à la borne d'évasion du dd seulement
            // (E < max(E_MAX, 0,01·|z|)) — mesuré jusqu'à 1e-8 relatif
            // d'écart au GMP sur Celtic, invisible en couleur lissée.
            if it < p.iteration_max {
                assert!((z - gz).norm() <= 0.01 * gz.norm(), "{ty:?} pixel {idx} : z {z} ≠ {gz}");
            }
        }
        total_ok += dd.len();
        total_refused += refused.len();
    }
    assert!(total_ok > 500 && total_refused > 50, "dd fiable {total_ok}, refusé {total_refused}");
}

/// Étage quad-double DIRECT : sur le bord parabolique des éléphants
/// (1e7, 60 000 it.), les pixels que le double-double direct refuse sont
/// en majorité garantis par le qd, et chaque pixel qd « fiable » a le
/// MÊME compte que le GMP pur. Anti-vacuité : le dd refuse bien des
/// pixels et le qd en garantit.
#[test]
fn direct_qd_stage_agrees_with_gmp_beyond_dd() {
    use crate::fractal::perturbation::direct_qd_pixels;
    let cancel = AtomicBool::new(false);
    let (w, h) = (40u32, 25u32);
    let p = scene(FractalType::Mandelbrot, 0.27631692275258796, 0.0085, 1e7, w, h, 60_000);
    let phase = direct_dd_phases(&p, true).expect("phase dd");
    let ctx = GmpPointContext::new(&p);
    let all: Vec<usize> = (0..(w * h) as usize).collect();
    let (_, refused, _) = direct_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &all);
    let (qd, rest, _) = direct_qd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused);
    let gmp = gmp_pixels(&p, &ctx, &cancel, &qd.iter().map(|f| f.0).collect::<Vec<_>>()).unwrap();
    for (&(idx, it, _), &(gidx, git, _)) in qd.iter().zip(&gmp) {
        assert_eq!(idx, gidx);
        assert_eq!(it, git, "pixel {idx} : qd {it} ≠ GMP {git}");
    }
    assert!(refused.len() >= 20, "dd refusés : {}", refused.len());
    assert!(qd.len() * 2 > refused.len(), "qd garantis {} sur {} (reste {})", qd.len(), refused.len(), rest.len());
}

/// Étage triple-double DIRECT, même scène : chaque pixel que le td
/// garantit a le MÊME compte que le quad-double et que le GMP pur, et la
/// chaîne td → qd rend les mêmes comptes que le qd seul. Anti-vacuité :
/// le td garantit la majorité des pixels que le qd garantit.
#[test]
fn direct_td_stage_agrees_with_qd_and_gmp_beyond_dd() {
    use crate::fractal::perturbation::{direct_beyond_dd_pixels, direct_qd_pixels, direct_td_pixels};
    let cancel = AtomicBool::new(false);
    let (w, h) = (40u32, 25u32);
    let p = scene(FractalType::Mandelbrot, 0.27631692275258796, 0.0085, 1e7, w, h, 60_000);
    let phase = direct_dd_phases(&p, true).expect("phase dd");
    let ctx = GmpPointContext::new(&p);
    let all: Vec<usize> = (0..(w * h) as usize).collect();
    let (_, refused, _) = direct_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &all);
    let (td, _, _) = direct_td_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused);
    let (qd, _, _) = direct_qd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused);
    let qd_of: std::collections::HashMap<usize, u32> = qd.iter().map(|f| (f.0, f.1)).collect();
    let gmp = gmp_pixels(&p, &ctx, &cancel, &td.iter().map(|f| f.0).collect::<Vec<_>>()).unwrap();
    let mut both = 0;
    for (&(idx, it, _), &(gidx, git, _)) in td.iter().zip(&gmp) {
        assert_eq!(idx, gidx);
        assert_eq!(it, git, "pixel {idx} : td {it} ≠ GMP {git}");
        if let Some(&q) = qd_of.get(&idx) {
            assert_eq!(it, q, "pixel {idx} : td {it} ≠ qd {q}");
            both += 1;
        }
    }
    // Chaîne td → qd == qd seul, pixel pour pixel.
    let (chain, chain_rest, _, _) = direct_beyond_dd_pixels(&p, &phase, &ctx.cx, &ctx.cy, &ctx.dc_ctx, &refused, &AtomicBool::new(false));
    let chain_of: std::collections::HashMap<usize, u32> = chain.iter().map(|f| (f.0, f.1)).collect();
    for (idx, q) in &qd_of {
        assert_eq!(chain_of.get(idx), Some(q), "pixel {idx} : chaîne td→qd ≠ qd seul");
    }
    assert!(chain_rest.iter().all(|i| !qd_of.contains_key(i)));
    assert!(refused.len() >= 20, "dd refusés : {}", refused.len());
    assert!(both * 2 > qd.len(), "td garantit {both} des {} pixels du qd", qd.len());
}

/// La référence de la correction du path standard passe par le cache
/// d'orbite du dispatcher : rangée au premier rendu, RELUE (même `Arc`)
/// par un second rendu de la même vue à plafond ≤, sortie identique au
/// bit près à celle d'un rendu sans cache.
#[test]
fn std_correction_reference_goes_through_the_orbit_cache() {
    use crate::render::{render_request, RenderRequest};
    let (w, h) = (48u32, 30u32);
    let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
    p.center_x_hp = Some("-0.743643887037158704752191506114774".into());
    p.center_y_hp = Some("0.131825904205311970493132056385139".into());
    p.center_x = -0.743_643_887_037_158_7;
    p.center_y = 0.131_825_904_205_311_97;
    p.span_x = 4e-10;
    p.span_y = 4e-10 * h as f64 / w as f64;
    p.span_x_hp = None;
    p.span_y_hp = None;
    p.iteration_max = 2500;
    let cancel = Arc::new(AtomicBool::new(false));
    let mut cache = None;
    let first = render_request(RenderRequest::new(&p, &cancel), &mut cache).unwrap();
    let stored = cache.clone().expect("référence de correction rangée dans le cache");
    let mut q = p.clone();
    q.iteration_max = 2000;
    let second = render_request(RenderRequest::new(&q, &cancel), &mut cache).unwrap();
    assert!(Arc::ptr_eq(&stored, cache.as_ref().unwrap()), "référence relue");
    let fresh = crate::render::render_escape_time(&q);
    assert_eq!(second.iterations, fresh.iterations);
    assert_eq!(first.iterations, crate::render::render_escape_time(&p).iterations);
}

/// Perp. Burning Ship Julia, bord ×4096 de l'axe `types` : 9 pixels ≠ GMP
/// pur (0,35 %, juge convergé) avant le suivi par défaut des variantes
/// Julia à pliage ; 0 après — corrigés par le double-double direct.
#[test]
fn perp_burning_ship_julia_edge_matches_gmp() {
    let p = scene(
        FractalType::PerpendicularBurningShipJulia,
        0.321075439453125,
        -0.36871948242187497,
        4096.0,
        64,
        40,
        5000,
    );
    let prod = crate::render::render_escape_time(&p);
    let mut g = p.clone();
    g.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
    let gmp = crate::render::render_escape_time(&g);
    let wrong = prod.iterations.iter().zip(&gmp.iterations).filter(|(x, y)| x != y).count();
    assert_eq!(wrong, 0, "{wrong} pixels ≠ GMP pur");
}

#[test]
fn scope_parsing() {
    assert!(!parse_off(None) && !parse_off(Some("1")) && !parse_off(Some("all")));
    assert!(parse_off(Some("0")) && parse_off(Some(" OFF ")));
}

/// Bords ×1e5 des Multibrot entiers, des plans ≠ Mu et des formules à
/// rotation ou à plusieurs phases sans pliage : aucun pixel faux
/// contre le GMP 1024 b. Sans suivi (jusqu'au 2026-12-25), 3 à 14 % des
/// pixels étaient faux, sans avertissement.
#[test]
fn plane_multibrot_and_hybrid_edges_match_gmp() {
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (64u32, 40u32);
    let p3 = |power: f64, x: f64, y: f64| {
        let mut p = default_params_for_type(FractalType::Multibrot, w, h);
        p.formula.multibrot_power = power;
        (p.center_x, p.center_y) = (x, y);
        p
    };
    let pl = |plane: PlaneTransform, x: f64, y: f64| {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.plane_transform = plane;
        (p.center_x, p.center_y) = (x, y);
        p
    };
    let op = |text: &str, x: f64, y: f64| {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.formula.hybrid_opcodes = Some(text.to_string());
        (p.center_x, p.center_y) = (x, y);
        p
    };
    for mut p in [
        op("sqr rot{30} add", 0.104557, 0.676905),
        op("sqr add sqr rot{20} add store sqr mul add", 0.402095, -0.223216),
        p3(3.0, 0.540981, -0.346966),
        p3(4.0, -1.119216, -0.009057),
        p3(5.0, 0.283814, 0.697299),
        pl(PlaneTransform::Inversion, -1.251792, 0.482201),
        pl(PlaneTransform::Lambda, 0.910610, -0.016860),
        pl(PlaneTransform::InversionLambda, -0.173557, 0.248458),
        pl(PlaneTransform::InversionLambdaMinus1, -0.601898, -0.131057),
        pl(PlaneTransform::InversionSpecial, 0.190913, 0.595610),
    ] {
        p.iteration_max = 2000;
        p.span_x = 4e-5;
        p.span_y = p.span_x * h as f64 / w as f64;
        (p.center_x_hp, p.center_y_hp, p.span_x_hp, p.span_y_hp) = (None, None, None, None);
        let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut None)
            .unwrap();
        let mut q = p.clone();
        q.engine.precision_bits = 1024;
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        let gmp = gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap();
        let wrong = gmp.iter().filter(|g| out.iterations[g.0] != g.1).count();
        let label = format!("{:?} d={} {:?}", p.fractal_type, p.formula.multibrot_power, p.plane_transform);
        let distinct = gmp.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
        println!("{label}: {wrong} wrong, {distinct} distinct");
        assert!(distinct > 100, "{label} : vue sans structure");
        assert_eq!(wrong, 0, "{label}");
    }
}

/// Vues profondes des types sans perturbation (1e20 : la grille f64 ne
/// sépare plus les pixels). Jusqu'au 2026-12-25, Celtic, Buffalo et
/// Perp. BS y rendaient l'image f64 brute, fausse sur 85 à 100 % des pixels.
#[test]
fn deep_views_without_perturbation_match_gmp() {
    use FractalType::*;
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (96u32, 60u32);
    for (ty, plane, x, y, zoom) in [
        (Celtic, PlaneTransform::Mu, "-1.411822551461201868580208332", "-0.001409857768102767851874999998", "1e20"),
        (Buffalo, PlaneTransform::Mu, "-1.328821474242731148404791666", "-0.9180134680134680134681249997", "1e20"),
        (Buffalo, PlaneTransform::Mu, "-0.1328276387926764257046900968", "0.4063452029172981749797999907", "1e24"),
        (CelticJulia, PlaneTransform::Mu, "0.2806674750678577210909277032", "-0.4487608581177095813425031343", "1e18"),
        (PerpendicularBurningShip, PlaneTransform::Mu, "-0.6695062114130551154456250001", "-0.7160136915637293055131249999", "1e20"),
        (Mandelbrot, PlaneTransform::InversionLambda, "1.172875843535932835201458332", "-0.2311318505260947392602083332", "1e20"),
    ] {
        let mut p = default_params_for_type(ty, w, h);
        let view = crate::fractal::ViewHp::from_center_and_zoom(x, y, zoom, w, h, 256).unwrap();
        view.write_to_params(&mut p);
        p.plane_transform = plane;
        p.iteration_max = 1000;
        assert!(std_certifies_deep_view(&p), "{ty:?}");
        assert_eq!(
            crate::fractal::wisdom::plan(&p).algorithm,
            crate::fractal::wisdom::Algorithm::StandardF64,
            "{ty:?} : plan annoncé"
        );
        let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut None)
            .unwrap();
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        let judge = |bits: u32| {
            let mut q = p.clone();
            q.engine.precision_bits = bits;
            gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap()
        };
        let (a, b) = (judge(512), judge(1024));
        let decided = a.iter().zip(&b).filter(|(a, b)| a.1 == b.1);
        let (mut n, mut wrong) = (0, 0);
        for (g, _) in decided {
            n += 1;
            wrong += (out.iterations[g.0] != g.1) as usize;
        }
        let distinct = a.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
        println!("{ty:?} {plane:?} : {wrong} faux / {n}, {distinct} comptes");
        // (Vue traversée par le cercle d'évasion : deux comptes seulement.)
        let floor = match (ty, plane) {
            (CelticJulia, _) => 10,
            (Buffalo, _) if zoom == "1e24" => 1,
            _ => 100,
        };
        assert!(distinct > floor && n > 4500 && wrong == 0, "{ty:?} {plane:?} : {wrong} faux");
    }
}

/// Julia en perturbation : les pixels signalés dépassent ici le budget GMP ;
/// les étages directs doivent passer avant lui (17 pixels faux sinon). Le
/// pixel toléré n'est pas signalé par le traqueur f64 (marge à l'évasion).
#[test]
fn family_correction_runs_direct_stages_before_the_gmp_budget() {
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (96u32, 60u32);
    let mut p = default_params_for_type(FractalType::Julia, w, h);
    p.seed = Complex64::new(-1.25, 0.02);
    let (x, y) = ("-1.71118697468764434729377554471073", "0.00512381707668770670608693402381");
    crate::fractal::ViewHp::from_center_and_zoom(x, y, "1e14", w, h, 256)
        .unwrap()
        .write_to_params(&mut p);
    p.iteration_max = 2000;
    assert_eq!(
        crate::fractal::wisdom::plan(&p).algorithm,
        crate::fractal::wisdom::Algorithm::Perturbation
    );
    let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut None)
        .unwrap();
    let all: Vec<usize> = (0..(w * h) as usize).collect();
    let mut q = p.clone();
    q.engine.precision_bits = 1024;
    let judge = gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap();
    let wrong = judge.iter().filter(|g| out.iterations[g.0] != g.1).count();
    let distinct = judge.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
    assert!(distinct > 500 && wrong <= 1, "{wrong} pixels faux, {distinct} comptes");
}

/// Hybride à pliage : suivi par défaut, vue d'accueil juste.
#[test]
fn folding_hybrid_home_view_matches_gmp() {
    let (w, h) = (96u32, 60u32);
    let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
    p.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
    p.iteration_max = 2000;
    let phases = crate::fractal::bytecode::hybrid_formula(&p).unwrap().phases;
    let plan = |scope| plan_for(&p, &phases, ReliabilityMode::Escalate, scope);
    assert_eq!(plan(false), Some((StdCorrection::GmpCapped, true)));
    let cancel = Arc::new(AtomicBool::new(false));
    let render = |p: &FractalParams| {
        crate::render::render_request(crate::render::RenderRequest::new(p, &cancel), &mut None).unwrap()
    };
    let out = render(&p);
    // Juge : le GMP demandé par l'utilisateur cycle bien les phases.
    let mut q = p.clone();
    q.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
    q.engine.precision_bits = 1024;
    let judge = render(&q);
    let wrong = (0..(w * h) as usize).filter(|&i| out.iterations[i] != judge.iterations[i]).count();
    assert_eq!(wrong, 0);
}

/// Vues d'accueil des familles à pliage par le dispatcher de production :
/// parmi les évadés tardifs que le GMP décide (256 b == 512 b), la
/// correction par défaut élimine au moins les deux tiers des comptes faux.
#[test]
fn fold_home_views_match_gmp_by_default() {
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (96u32, 60u32);
    for ty in [FractalType::BurningShip, FractalType::Buffalo, FractalType::Celtic] {
        let mut p = default_params_for_type(ty, w, h);
        p.iteration_max = 2500;
        let out = crate::render::render_request(
            crate::render::RenderRequest::new(&p, &cancel),
            &mut None,
        )
        .unwrap();
        // Référence : même noyau sans traqueur.
        let n = (w * h) as usize;
        let points: Vec<Complex64> = (0..n)
            .map(|k| {
                let (i, j) = (k % w as usize, k / w as usize);
                Complex64::new(
                    p.center_x + ((i as f64 + 0.5) / w as f64 - 0.5) * p.span_x,
                    p.center_y + ((j as f64 + 0.5) / h as f64 - 0.5) * p.span_y,
                )
            })
            .collect();
        let mut raw = vec![0u32; n];
        let mut z = vec![Complex64::new(0.0, 0.0); n];
        crate::fractal::bytecode::interp_batch::iterate_bytecode_f64_batch(
            &phase(ty), &points, p.seed, false, p.iteration_max, p.bailout, &mut raw, &mut z,
        );
        // Seuls les pixels touchés par la correction peuvent différer du
        // f64 : le GMP les juge, avec les évadés tardifs (là où sont les faux).
        let judged: Vec<usize> =
            (0..n).filter(|&k| raw[k] < p.iteration_max && raw[k] > 60).collect();
        let gmp = |bits: u32| {
            let mut q = p.clone();
            q.engine.precision_bits = bits;
            gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &judged).unwrap()
        };
        let (a, b) = (gmp(256), gmp(512));
        let (mut decided, mut wrong, mut wrong_raw) = (0, 0, 0);
        for (x, y) in a.iter().zip(&b) {
            if x.1 == y.1 && x.1 < p.iteration_max {
                decided += 1;
                wrong += usize::from(out.iterations[x.0] != x.1);
                wrong_raw += usize::from(raw[x.0] != x.1);
            }
        }
        println!("{ty:?}: {wrong_raw} -> {wrong} wrong of {decided} decided");
        assert!(wrong_raw >= 10, "{ty:?} : la vue n'exerce plus la correction");
        assert!(wrong * 3 <= wrong_raw, "{ty:?} : {wrong_raw} → {wrong} pixels faux");
    }
}

/// Bords ×4096 des familles à pliage, d'une orbite sur deux au plus bornée :
/// un compte `n` y demande jusqu'à ~0,9·n bits. Chaque pixel est celui du GMP
/// 1536 bits. Jusqu'au 2026-12-26 la correction y renonçait : 18 à
/// 32 % de pixels faux à 1 000 itérations, 73 à 88 % à 5 000.
#[test]
fn chaotic_fold_edges_match_gmp() {
    let cancel = Arc::new(AtomicBool::new(false));
    for (ty, cx, cy) in [
        (FractalType::BurningShip, -0.857635498046875, -0.591802978515625),
        (FractalType::Buffalo, -1.524261474609375, -0.731927490234375),
        (FractalType::Celtic, -1.2645797729492188, -0.14105072021484374),
        (FractalType::PerpendicularBurningShip, -0.756500244140625, -0.556121826171875),
    ] {
        let p = scene(ty, cx, cy, 4096.0, 48, 30, 1200);
        let render = |p: &FractalParams| {
            crate::render::render_request(crate::render::RenderRequest::new(p, &cancel), &mut None).unwrap().iterations
        };
        let out = render(&p);
        let gmp = |bits: u32| {
            let mut q = p.clone();
            q.engine.precision_bits = bits;
            let all: Vec<usize> = (0..out.len()).collect();
            let r = gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap();
            r.into_iter().map(|g| g.1).collect::<Vec<_>>()
        };
        // Un seul juge : la production, calcul indépendant, le confirme.
        let b = gmp(1536);
        let wrong = (0..out.len()).filter(|&i| out[i] != b[i]).count();
        let late = b.iter().filter(|&&n| n > 200 && n < 1200).count();
        println!("{ty:?} : {wrong} faux, {late} évadés tardifs");
        assert!(late > 100, "{ty:?} : vue sans intérêt");
        assert_eq!(wrong, 0, "{ty:?}");
    }
}

#[test]
fn tracking_plan_routes_families() {
    let esc = ReliabilityMode::Escalate;
    let m = default_params_for_type(FractalType::Mandelbrot, 64, 64);
    let mp = phase(FractalType::Mandelbrot);
    assert_eq!(
        plan_for(&m, &mp, esc, false),
        Some((StdCorrection::Perturbation, true))
    );
    assert_eq!(plan_for(&m, &mp, esc, true), None);
    assert_eq!(plan_for(&m, &mp, ReliabilityMode::Off, false), None);
    assert_eq!(
        plan_for(&m, &mp, ReliabilityMode::Observe, false),
        Some((StdCorrection::Perturbation, false))
    );
    // Rotation : la perturbation par pixel ne porte pas K → GMP.
    let mut r = m.clone();
    r.rotation = 30.0;
    assert_eq!(
        plan_for(&r, &mp, esc, false),
        Some((StdCorrection::GmpCapped, true))
    );
    // Graine non nulle : non suivie. Autre plan que Mu : étages directs.
    let mut s = m.clone();
    s.seed = Complex64::new(0.1, 0.0);
    assert_eq!(plan_for(&s, &mp, esc, false), None);
    let mut pl = m.clone();
    pl.plane_transform = PlaneTransform::Inversion;
    assert_eq!(
        plan_for(&pl, &mp, esc, false),
        Some((StdCorrection::GmpCapped, true))
    );
    // Familles à pliage et leurs variantes Julia.
    for ty in [
        FractalType::BurningShip,
        FractalType::PerpendicularBurningShip,
        FractalType::Celtic,
        FractalType::Buffalo,
        FractalType::BurningShipJulia,
        FractalType::TricornJulia,
        FractalType::BuffaloJulia,
        FractalType::PerpendicularBurningShipJulia,
        FractalType::CelticJulia,
    ] {
        let q = default_params_for_type(ty, 64, 64);
        assert_eq!(plan_for(&q, &phase(ty), esc, false), Some((StdCorrection::GmpCapped, true)), "{ty:?}");
    }
    // Julia : perturbation.
    let j = default_params_for_type(FractalType::Julia, 64, 64);
    assert_eq!(
        plan_for(&j, &mp, esc, false),
        Some((StdCorrection::Perturbation, true))
    );
}

/// Hybrides et opcodes PROFONDS (perturbation multi-phase) : suivis et
/// corrigés par les étages directs. Avant le 2026-12-25 : 8 et 1 900 pixels
/// faux sur ces deux vues, sans avertissement.
#[test]
fn deep_hybrid_perturbation_matches_gmp() {
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (96u32, 60u32);
    let scenes = [
        ("sqr add sqr rot{20} add store sqr mul add", "-0.6132312106752497235774702083", "0.5059265704922328495817464585"),
        ("sqr add absx absy sqr add", "-1.418499147152949728771986459", "-0.01250968891932293346731854168"),
    ];
    for (text, x, y) in scenes {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.formula.hybrid_opcodes = Some(text.into());
        crate::fractal::ViewHp::from_center_and_zoom(x, y, "1e14", w, h, 256).unwrap().write_to_params(&mut p);
        p.iteration_max = 2000;
        assert_eq!(crate::fractal::wisdom::plan(&p).algorithm, crate::fractal::wisdom::Algorithm::Perturbation);
        let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut None).unwrap();
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        let judge = |bits: u32| {
            let mut q = p.clone();
            q.engine.precision_bits = bits;
            gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap()
        };
        let (a, b) = (judge(640), judge(1280));
        let wrong = a.iter().zip(&b).filter(|(a, b)| a.1 == b.1 && out.iterations[a.0] != a.1).count();
        let distinct = a.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
        assert!(distinct > 300 && wrong == 0, "{text} : {wrong} pixels faux, {distinct} comptes");
    }
}

/// Hybride au noyau : l'image garde le centre de la VUE, la grille prend le
/// repère K du noyau. Sur la vue de la golden `hybrid_mbs_nucleus_5e28`
/// (561 pixels sur 16 000 y dépassaient 980 bits et restaient faux), puis
/// décalée d'un tiers de vue : l'écart au noyau passait par K, ce qui
/// déplaçait l'image, sauf les pixels corrigés.
#[test]
fn hybrid_nucleus_view_matches_gmp() {
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (48u32, 30u32);
    let y = "-0.63273825005467603656355404952516412508248012347974";
    for x in [
        "-0.47440497922134294393257782108631901088365424440068",
        "-0.474404979221342943932577821113",
    ] {
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        p.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, FractalType::BurningShip]);
        p.engine.find_nucleus = true;
        crate::fractal::ViewHp::from_center_and_zoom(x, y, "5e28", w, h, 256).unwrap().write_to_params(&mut p);
        p.iteration_max = 12_000;
        let mut cache = None;
        let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut cache).unwrap();
        let (k, rotation) = cache.and_then(|c| c.nucleus_transform).expect("noyau trouvé");
        p.engine.find_nucleus = false;
        (p.transform_k, p.rotation) = (Some(k), rotation);
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        let judge = |bits: u32| {
            let mut q = p.clone();
            q.engine.precision_bits = bits;
            gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap()
        };
        // Un seul juge : la production, calcul indépendant, le confirme.
        let b = judge(2000);
        let wrong = b.iter().filter(|g| out.iterations[g.0] != g.1).count();
        let distinct = b.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
        println!("{wrong} faux, {distinct} comptes");
        assert!(distinct > 250 && wrong == 0, "{x} : {wrong} pixels faux, {distinct} comptes");
    }
}

/// Mandelbrot au noyau, dimensions impaires : le noyau est trouvé en quelques
/// passes de Newton (64 avant le 2026-12-27) et les pixels au-delà du f64
/// passent par les étages dd et plus — coupés jusque-là, ils partaient au GMP
/// un à un (golden_spider 213×121 : plus de 25 s, contre 0,6).
#[test]
fn mandelbrot_nucleus_view_matches_gmp() {
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (33u32, 21u32);
    for file in ["golden_spider", "e113"] {
        let path = format!("{}/toml/{file}.toml", env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(path).unwrap();
        let value: toml::Table = text.parse().unwrap();
        let get = |k: &str| match &value[k] {
            toml::Value::String(s) => s.clone(),
            v => v.to_string(),
        };
        let mut p = default_params_for_type(FractalType::Mandelbrot, w, h);
        crate::fractal::ViewHp::from_center_and_zoom(&get("real"), &get("imag"), &get("zoom"), w, h, 900)
            .unwrap()
            .write_to_params(&mut p);
        p.iteration_max = get("iterations").parse().unwrap();
        p.engine.find_nucleus = true;
        let mut cache = None;
        let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut cache).unwrap();
        let (k, rotation) = cache.and_then(|c| c.nucleus_transform).expect("noyau trouvé");
        p.engine.find_nucleus = false;
        (p.transform_k, p.rotation) = (Some(k), rotation);
        let all: Vec<usize> = (0..(w * h) as usize).collect();
        p.engine.precision_bits = 2048;
        let b = gmp_pixels(&p, &GmpPointContext::new(&p), &cancel, &all).unwrap();
        let wrong = b.iter().filter(|g| out.iterations[g.0] != g.1).count();
        let distinct = b.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
        println!("{file} : {wrong} faux, {distinct} comptes");
        assert!(distinct > 100 && wrong == 0, "{file} : {wrong} pixels faux, {distinct} comptes");
    }
}

/// Vues de bord trouvées par une chasse au hasard (2026-12-26), toutes rendues
/// avec des pixels faux et le plus souvent sans avertissement : évasion au
/// moment où la borne décolle (Burning Ship, Mandelbrot au dd), types non
/// suivis (Pickover, Celtic Julia), pixels abandonnés au budget (Nova,
/// Mandelbulb).
#[test]
fn hunted_edge_views_match_gmp() {
    use FractalType::*;
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (40u32, 24u32);
    let all: Vec<usize> = (0..(w * h) as usize).collect();
    for (ft, x, y, zoom, iters) in [
        (BurningShip, "-0.7192778612017032020126139358", "-0.7921352316863572694723612719", "4.61168601842738790e18", 1000),
        (BurningShip, "-0.10854059398388927", "-1.0684722379313218", "137438953472", 1000),
        (Mandelbrot, "-0.4304655961839501", "-0.5748986439285488", "8796093022208", 2500),
        (Nova, "-0.20985746383666992", "0.33553441365559894", "174762.66666666666", 2500),
        (Mandelbulb, "-0.687623729914776", "-0.26589543401496485", "5726623061.333333", 2500),
        (PickoverStalks, "-1.22802734375", "0.099609375", "170.66666666666666", 2500),
        (CelticJulia, "0.3235802836657058", "0.6552937199066946", "366503875925.3333", 300),
    ] {
        let mut p = default_params_for_type(ft, w, h);
        crate::fractal::ViewHp::from_center_and_zoom(x, y, zoom, w, h, 256).unwrap().write_to_params(&mut p);
        p.iteration_max = iters;
        for jitter in [None, Some((3, 1.0))] {
            // Anticrénelage : la correction doit garder le point décalé du pixel.
            p.sampling.aa_jitter = jitter;
            let mut cache = None;
            let out = crate::render::render_request(crate::render::RenderRequest::new(&p, &cancel), &mut cache).unwrap();
            let judge = |bits: u32| {
                let mut q = p.clone();
                q.engine.precision_bits = bits;
                gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &all).unwrap()
            };
            // Un seul juge : la production, calcul indépendant, le confirme.
            let b = judge(2048);
            let wrong = b.iter().filter(|g| out.iterations[g.0] != g.1).count();
            let distinct = b.iter().map(|g| g.1).collect::<std::collections::HashSet<_>>().len();
            println!("{ft:?} {zoom} : {wrong} faux, {distinct} comptes");
            assert!(distinct > 12 && wrong == 0, "{ft:?} {zoom} : {wrong} pixels faux, {distinct} comptes");
        }
    }
}

/// Dimensions impaires : le pixel central EST la référence. Son écart est nul,
/// sa borne d'erreur restait à 0 et il recopiait la pseudo-orbite de référence,
/// fausse sur ces vues (672 au lieu de 662 pour la première).
#[test]
fn central_pixel_on_the_reference_matches_gmp() {
    let cancel = Arc::new(AtomicBool::new(false));
    let (w, h) = (41u32, 25u32);
    for (x, y, zoom) in [
        ("-0.9048154639027902001911548149", "-0.6237401566088907825660170464", "1.29807421463370691e+33"),
        ("0.004845828160340276063559058339", "-1.021697089560516852675527180", "2.02824096036516704e+31"),
    ] {
        let mut p = default_params_for_type(FractalType::BurningShip, w, h);
        crate::fractal::ViewHp::from_center_and_zoom(x, y, zoom, w, h, 256).unwrap().write_to_params(&mut p);
        p.iteration_max = 1000;
        let out = crate::render::render_escape_time(&p);
        let centre = (h / 2 * w + w / 2) as usize;
        let mut q = p.clone();
        q.engine.precision_bits = 2048;
        let gmp = gmp_pixels(&q, &GmpPointContext::new(&q), &cancel, &[centre]).unwrap();
        assert!(gmp[0].1 < p.iteration_max);
        assert_eq!(out.iterations[centre], gmp[0].1, "{zoom}");
    }
}

/// Vue profonde traversée par le cercle d'évasion : `||z| − R|` y est sous
/// l'arrondi f64, la perturbation non corrigée décale d'une itération jusqu'à
/// la moitié des pixels. Axe réel, `z_12 = R` résolu en GMP : la même vue vaut
/// pour Mandelbrot, Burning Ship et Tricorn ; Julia part de `z₀`.
#[test]
fn deep_views_crossed_by_the_escape_circle_match_gmp() {
    use FractalType::*;
    let (w, h) = (48u32, 30u32);
    let f = |v: f64| rug::Float::with_val(1400, v);
    for ty in [Mandelbrot, BurningShip, Tricorn, Julia] {
        let (mut lo, mut hi) = if ty == Julia { (f(0.5), f(2.0)) } else { (f(0.26), f(2.0)) };
        for _ in 0..1100 {
            let mid = f(0.0) + rug::Float::with_val(1400, &lo + &hi) / 2u32;
            let (mut z, c) = if ty == Julia { (mid.clone(), f(0.3)) } else { (f(0.0), mid.clone()) };
            for _ in 0..if ty == Julia { 6 } else { 12 } {
                z = z.square() + &c;
                if z > 1e6 {
                    break;
                }
            }
            if z < 25 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        for zoom in ["1e18", "1e24", "1e40", "1e100", "1e300"] {
            let mut p = default_params_for_type(ty, w, h);
            p.seed = if ty == Julia { Complex64::new(0.3, 0.0) } else { p.seed };
            crate::fractal::ViewHp::from_center_and_zoom(&lo.to_string(), "0", zoom, w, h, 1400)
                .unwrap()
                .write_to_params(&mut p);
            p.iteration_max = 200;
            let got = crate::render::render_escape_time(&p).iterations;
            let judge = |bits: u32| {
                let mut q = p.clone();
                q.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
                q.engine.use_gmp = true;
                q.engine.precision_bits = bits;
                crate::render::render_escape_time(&q).iterations
            };
            // Un seul juge : la production, calcul indépendant, le confirme.
            let a = judge(if zoom == "1e300" { 1400 } else { 512 });
            let counts: std::collections::BTreeSet<_> = a.iter().collect();
            assert!(counts.len() > 1, "{ty:?} {zoom} : le cercle ne traverse pas la vue");
            let wrong = got.iter().zip(&a).filter(|(x, y)| x != y).count();
            eprintln!("{ty:?} {zoom} : {wrong} faux");
            assert_eq!(wrong, 0, "{ty:?} {zoom}");
        }
    }
}
