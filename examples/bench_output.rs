//! Coût de la sortie d'un rendu, étape par étape : `cargo run --release
//! --example bench_output -- image.png [...]` (PNG fractall quelconques).
use fractall_cli::{fractal::{default_params_for_type, FractalType}, io::png, render};
use std::time::Instant;

fn best(name: &str, mut f: impl FnMut()) {
    let t = (0..15).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() * 1e3 }).collect::<Vec<_>>();
    println!("  {name:<10} first {:6.2} ms  best {:6.2} ms", t[0], t.iter().copied().fold(f64::MAX, f64::min));
}

fn main() {
    let out = std::env::temp_dir().join("bench_output.png");
    for path in std::env::args().skip(1) {
        let img = image::open(&path).expect("png").to_rgb8();
        let p = png::load_png_metadata(path.as_ref()).expect("params");
        println!("{path} {}x{}", p.width, p.height);
        best("save", || png::save_png_rgb_with_metadata(&p, &img, &out, "0", "0", "4", "3").unwrap());
        println!("  size {}", std::fs::metadata(&out).unwrap().len());
    }
    let p = default_params_for_type(FractalType::Mandelbrot, 1920, 1080);
    let r = render::render_escape_time(&p);
    best("colour", || { std::hint::black_box(png::colorize_output(&p, &r).unwrap()); });
}
