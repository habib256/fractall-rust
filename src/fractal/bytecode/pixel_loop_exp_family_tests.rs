use crate::fractal::{default_params_for_type, FractalParams, FractalType};
use crate::render::escape_time::render_escape_time;
use rug::Float;

/// Vue 40×24 de `10^−zoom` à côté d'un point répulsif : assez décentrée pour
/// que les comptes varient d'un pixel à l'autre à toute profondeur.
fn view(t: FractalType, cx: f64, cy: f64, zoom: u32) -> FractalParams {
    let prec = 2 * (zoom * 10 / 3) + 512;
    let mut p = default_params_for_type(t, 40, 24);
    let unit = Float::with_val(prec, Float::parse(format!("1e-{zoom}")).unwrap());
    let at = |c: f64, off: f64| (Float::with_val(prec, &unit * off) + c).to_string();
    p.center_x_hp = Some(at(cx, 0.7));
    p.center_y_hp = Some(at(cy, -0.4));
    p.span_x_hp = Some(Float::with_val(prec, &unit * 4.0f64).to_string());
    p.span_y_hp = Some(Float::with_val(prec, &unit * 2.4f64).to_string());
    p.center_x = cx;
    p.center_y = cy;
    p.span_x = unit.to_f64() * 4.0;
    p.span_y = unit.to_f64() * 2.4;
    p.iteration_max = zoom * 8 + 400;
    p
}

/// Au-delà de 1e280, Julia / Burning Ship / Tricorn / hybrides rendaient
/// jusqu'à 90 % de pixels faux sans avertissement (référence et table BLA en
/// f64 ; rebase Julia sur une différence perdue sous l'arrondi).
#[test]
fn very_deep_family_views_match_gmp() {
    let mut julia = |zoom| {
        let mut p = view(FractalType::Julia, 0.0, -1.0, zoom);
        p.seed = num_complex::Complex64::new(0.0, 1.0);
        p
    };
    let hybrid = |zoom, second| {
        let mut p = view(FractalType::Mandelbrot, -2.0, 0.0, zoom);
        p.formula.hybrid_phases = Some(vec![FractalType::Mandelbrot, second]);
        p
    };
    let views = [
        julia(290),
        julia(400),
        view(FractalType::BurningShip, -2.0, 0.0, 330),
        view(FractalType::BurningShip, -2.0, 0.0, 400),
        view(FractalType::Tricorn, -2.0, 0.0, 400),
        hybrid(330, FractalType::BurningShip),
        hybrid(400, FractalType::BurningShip),
        hybrid(400, FractalType::Tricorn),
    ];
    for (k, p) in views.iter().enumerate() {
        let got = render_escape_time(p);
        let mut j = p.clone();
        j.engine.algorithm_mode = crate::fractal::AlgorithmMode::ReferenceGmp;
        j.engine.use_gmp = true;
        j.engine.precision_bits = 4096;
        let truth = render_escape_time(&j);
        let distinct: std::collections::BTreeSet<_> = truth.iterations.iter().collect();
        assert!(distinct.len() >= 5, "vue {k} sans structure ({})", distinct.len());
        let wrong = got.iterations.iter().zip(&truth.iterations).filter(|(a, b)| a != b).count();
        assert_eq!(wrong, 0, "vue {k} : {wrong} pixels faux");
    }
}
