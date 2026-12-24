//! Exercise the real HQ worker, decoder and command line together.
use fractall_cli::fractal::{default_params_for_type, FractalParams, FractalType, OutColoringMode};
use fractall_cli::gui::hq_render_state::{export_png, hq_render_params};
use fractall_cli::io::png::{colorize_output, load_png_metadata};
use fractall_cli::render::{render_request, RenderRequest};
use std::path::Path;
use std::process::Command;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

fn reference(params: &FractalParams, count: u32) -> Vec<u8> {
    let cancel = Arc::new(AtomicBool::new(false));
    let mut sums = vec![0u64; (params.width * params.height * 3) as usize];
    for index in 0..count {
        let mut p = params.clone();
        if count > 1 {
            p.sampling.aa_jitter = Some((index.into(), p.sampling.jitter_scale));
        }
        let raw = render_request(RenderRequest::new(&p, &cancel), &mut None).unwrap();
        for (sum, byte) in sums.iter_mut().zip(colorize_output(&p, &raw).unwrap()) {
            *sum += u64::from(byte);
        }
    }
    let inv = 1.0 / f64::from(count);
    sums.into_iter()
        .map(|sum| (sum as f64 * inv).round() as u8)
        .collect()
}

fn rgb(path: &Path) -> Vec<u8> {
    image::open(path).unwrap().to_rgb8().into_raw()
}

#[test]
fn hq_and_cli_restore_samples_including_zero_jitter_and_allow_override() {
    let dir = std::env::temp_dir().join(format!("fractall-aa-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let hq = dir.join("hq.png");
    let cli = dir.join("cli.png");
    let cancel = Arc::new(AtomicBool::new(false));
    for (mode, jitter) in [
        (OutColoringMode::Smooth, 0.0),
        (OutColoringMode::Distance, 0.75),
        (OutColoringMode::Wings, 1.0),
    ] {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 80, 60);
        params.iteration_max = 70;
        params.color.out_coloring_mode = mode;
        params.sampling.jitter_scale = jitter;
        let params = hq_render_params(&params, 93, 51);
        export_png(params.clone(), 3, &hq, &cancel, |_| {}).unwrap();
        let pixels = rgb(&hq);
        assert!(pixels.iter().any(|&v| v != 0));
        assert!(pixels == reference(&params, 3), "HQ {mode:?}");
        for samples in [3, 1] {
            let mut command = Command::new(env!("CARGO_BIN_EXE_fractall-cli"));
            command.current_dir(&dir).args([
                "--from-png",
                "hq.png",
                "--no-gpu",
                "--output",
                "cli.png",
            ]);
            if samples == 1 {
                command.args(["--aa-samples", "1"]);
            }
            let out = command.output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let saved = load_png_metadata(&cli).unwrap();
            assert_eq!(saved.sampling.aa_samples, (samples > 1).then_some(samples));
            assert_eq!(saved.sampling.jitter_scale, jitter);
            assert!(
                rgb(&cli) == reference(&params, samples),
                "CLI {mode:?} ×{samples}"
            );
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cancel_during_first_pass_leaves_previous_export_untouched() {
    let path = std::env::temp_dir().join(format!("fractall-cancel-{}.png", std::process::id()));
    std::fs::write(&path, b"previous").unwrap();
    let params = default_params_for_type(FractalType::Mandelbrot, 301, 209);
    let cancel = Arc::new(AtomicBool::new(false));
    let result = export_png(params, 4, &path, &cancel, |progress| {
        if progress > 0.0 && progress < 0.92 / 4.0 {
            cancel.store(true, Ordering::Relaxed);
        }
    });
    assert!(cancel.load(Ordering::Relaxed));
    assert!(result.unwrap_err().contains("cancelled"));
    assert_eq!(std::fs::read(&path).unwrap(), b"previous");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn density_export_keeps_its_own_budget() {
    let path = std::env::temp_dir().join(format!("fractall-budget-{}.png", std::process::id()));
    let mut p = default_params_for_type(FractalType::Buddhabrot, 40, 30);
    p.density.budget = 1027;
    p.sampling.aa_samples = Some(8);
    export_png(p, 8, &path, &Arc::new(AtomicBool::new(false)), |_| {}).unwrap();
    let saved = load_png_metadata(&path).unwrap();
    assert_eq!(saved.density.budget, 1027);
    assert_eq!(saved.sampling.aa_samples, None);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn magnet_aa_reopen_preserves_the_binary_center_for_reliability_corrections() {
    // At (63, 33) the difference between f64 0.7 and decimal 0.7 affects RGB.
    let dir = std::env::temp_dir().join(format!("fractall-magnet-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_fractall-cli"))
            .current_dir(&dir)
            .arg("--no-gpu")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    run(&[
        "--type",
        "12",
        "--width",
        "93",
        "--height",
        "61",
        "--iterations",
        "80",
        "--aa-samples",
        "3",
        "--jitter-scale",
        "0.65",
        "--output",
        "original.png",
    ]);
    run(&["--from-png", "original.png", "--output", "restored.png"]);
    assert!(rgb(&dir.join("original.png")) == rgb(&dir.join("restored.png")));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn raw_exr_stays_centered_while_png_uses_aa() {
    use exr::prelude::{read_first_flat_layer_from_file, FlatSamples};

    let dir = std::env::temp_dir().join(format!("fractall-aa-exr-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let run = |samples: &str, exr: Option<&str>| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_fractall-cli"));
        cmd.current_dir(&dir).args([
            "--no-gpu",
            "--type",
            "3",
            "--width",
            "93",
            "--height",
            "61",
            "--iterations",
            "70",
            "--aa-samples",
            samples,
            "--output",
            "result.png",
        ]);
        if let Some(path) = exr {
            cmd.args(["--export-iterations", path]);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        rgb(&dir.join("result.png"))
    };
    let centered = run("1", Some("single.exr"));
    let aa = run("4", Some("aa.exr"));
    assert!(centered != aa);
    assert!(aa == run("4", None));

    // EXR chunks may be written out of order. Compare decoded sample bits.
    let channels = |file: &str| {
        let image = read_first_flat_layer_from_file(dir.join(file)).unwrap();
        image
            .layer_data
            .channel_data
            .list
            .into_iter()
            .map(|channel| {
                let bits = match channel.sample_data {
                    FlatSamples::U32(values) => values,
                    FlatSamples::F32(values) => values.into_iter().map(f32::to_bits).collect(),
                    _ => panic!("unexpected EXR channel type"),
                };
                (channel.name.to_string(), bits)
            })
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let raw = channels("single.exr");
    assert!(raw.contains_key("NF") && raw.len() >= 2);
    assert!(raw == channels("aa.exr"));
    std::fs::remove_dir_all(dir).unwrap();
}
