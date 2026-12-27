use super::*;
use crate::fractal::bytecode::compile::{compile_formula, compile_hybrid_formula, parse_opcodes_formula};
use crate::fractal::FractalType::*;

/// Le noyau de chaque carte est un WGSL valide, à toutes les largeurs.
#[test]
fn kernels_are_valid_wgsl() {
    let one = |ty, d| compile_formula(ty, d).unwrap().phases;
    let phases = [
        one(Mandelbrot, 2.0),
        one(Buffalo, 2.0),
        one(PerpendicularBurningShip, 2.0),
        one(Tricorn, 2.0),
        one(Multibrot, 3.0),
        compile_hybrid_formula(&[Mandelbrot, BurningShip], 2.0).unwrap().phases,
        parse_opcodes_formula("absx store sqr mul rot{30} add").unwrap().phases,
    ];
    let maps = phases.iter().map(|p| Map::Phases(p)).chain([Map::Barnsley, Map::HalfPower(2), Map::HalfPower(4)]);
    for map in maps {
        assert!(wgsl::supported(map));
        for n in [5, 9, 13, 36] {
            let source = wgsl::shader(map, n).unwrap();
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{n} : {}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{n} : {e:?}"));
        }
    }
}

/// Paliers décroissants, qui finissent au plus court.
#[test]
fn levels_go_down_to_the_shortest() {
    for w in 9..=LEVELS[0] {
        let l = levels(w);
        assert!(l[0] == w && l.is_sorted_by(|a, b| a > b) && *l.last().unwrap() == 5);
    }
}

/// Mêmes comptes que le processeur sur un bord de chaque carte. Sans carte
/// utilisable (CI) : rien à comparer.
#[test]
fn counts_match_the_processor() {
    if ENGINE.get_or_init(|| start().map(Mutex::new)).is_none() {
        eprintln!("pas de carte graphique : test sans objet");
        return;
    }
    let one = |ty, d| compile_formula(ty, d).unwrap().phases;
    let phases: Vec<(&str, Vec<_>, (f64, f64))> = vec![
        ("Buffalo", one(Buffalo, 2.0), (-1.5243, -0.7319)),
        ("Burning Ship", one(BurningShip, 2.0), (-0.8576, -0.5918)),
        ("Celtic", one(Celtic, 2.0), (-1.2, 0.3)),
        ("Tricorn", one(Tricorn, 2.0), (-0.4, 0.9)),
        ("Multibrot 3", one(Multibrot, 3.0), (0.4, 0.6)),
        ("[M, BS]", compile_hybrid_formula(&[Mandelbrot, BurningShip], 2.0).unwrap().phases, (-1.1, -0.4)),
        ("opcodes", parse_opcodes_formula("absx sqr rot{30} add").unwrap().phases, (-0.6, 0.6)),
        ("cube", parse_opcodes_formula("absx store sqr mul add").unwrap().phases, (0.5, 0.6)),
    ];
    let maps = phases.iter().map(|(n, p, c)| (*n, Map::Phases(p), *c)).chain([
        ("Barnsley", Map::Barnsley, (-0.49, -1.225)),
        ("Multibrot 2,5", Map::HalfPower(2), (-0.8, -0.17)),
        ("Multibrot 3,5", Map::HalfPower(3), (-0.7, 0.55)),
    ]);
    let cancel = AtomicBool::new(false);
    for (name, map, (cx, cy)) in maps {
        let root = matches!(map, Map::HalfPower(_));
        for (width, julia) in [(9, false), (22, false), (if root { 13 } else { 36 }, true)] {
            let bailout = if root { 4.0 } else { 25.0 };
            let of = |v: f64| fx::digits_of(&rug::Float::with_val(64, v), width).unwrap();
            let len = 1500;
            let pts: Vec<_> = (0..len).map(|k| (of(cx + (k % 50) as f64 * 0.0031), of(cy + (k / 50) as f64 * 0.0037))).collect();
            let other = if julia { (of(cx), of(cy)) } else { (of(0.0), of(0.0)) };
            let point = |k: usize| (&pts[k].0[..], &pts[k].1[..]);
            let (xs, ys): (Vec<_>, Vec<_>) = pts.iter().cloned().map(|(x, y)| (Some(x), Some(y))).unzip();
            let at: Vec<_> = (0..len as u32).map(|k| (k, k)).collect();
            let points = Points { xs: &xs, ys: &ys, at: &at };
            let o = (&other.0[..], &other.1[..]);
            let cpu = fx::iterate_wide(map, width, len, &point, o, julia, 700, bailout, &cancel);
            let gpu = iterate_wide(map, width, points, o, julia, 700, bailout, 1e9, &cancel).expect("carte");
            let (mut both, mut lost) = (0, 0);
            for (c, g) in cpu.iter().zip(&gpu) {
                if c.reliable && g.reliable {
                    both += 1;
                    assert_eq!(c.iteration, g.iteration, "{name} {width}");
                    assert!((c.z - g.z).norm() <= 2e-3f64.max(0.03 * c.z.norm()), "{name} {width} : {:?} {:?}", c, g);
                }
                lost += (c.reliable && !g.reliable) as u32;
            }
            println!("{name} {width} julia={julia} : {both} communs, {lost} garantis par le seul processeur");
            assert!(both > 60 && lost <= 30, "{name} {width} : {both} {lost}");
        }
    }
}

#[test]
#[ignore]
fn bench_compile() {
    let phases = compile_formula(Buffalo, 2.0).unwrap().phases;
    let engine = start().expect("carte");
    for n in [22, 98, 118, 144, 172] {
        let t = Instant::now();
        let source = wgsl::shader(Map::Phases(&phases), n).unwrap();
        let (text, len) = (t.elapsed(), source.len());
        let t = Instant::now();
        let m = naga::front::wgsl::parse_str(&source).unwrap();
        let parse = t.elapsed();
        let t = Instant::now();
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&m).unwrap();
        let valid = t.elapsed();
        let t = Instant::now();
        let module = engine.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(source.into()) });
        let made = t.elapsed();
        let t = Instant::now();
        let _p = engine.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        println!("{n} : {len} o, texte {text:?} parse {parse:?} valid {valid:?} module {made:?} pipeline {:?}", t.elapsed());
    }
}
