//! Exercise the real CLI parser, including the checkpoint override allowlist.
use fractall_cli::fractal::{
    default_params_for_type, density::DensitySession, density_params::DensityRegime, FractalType,
};
use fractall_cli::io::{fdensity, fmap, png};
use std::process::Command;
use std::sync::{atomic::AtomicBool, Arc};

#[test]
fn cli_finishes_partial_target_and_can_recolor_in_place() {
    let dir = std::env::temp_dir().join(format!("fractall-resume-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("work.fdensity");
    let mut params = default_params_for_type(FractalType::Nebulabrot, 32, 24);
    params.density.regime = DensityRegime::Metropolis;
    params.density.nebula_thresholds = [8, 32, 80];
    let mut session = DensitySession::new(&params, false).unwrap();
    let mut uninterrupted = session.clone();
    let cancel = Arc::new(AtomicBool::new(false));
    uninterrupted.accumulate(3107, None, &cancel).unwrap();
    let result = session.accumulate_with_progress(3107, None, &cancel, |s| {
        assert!(s.output.counters.warmup > 0);
        fdensity::save(&path, s).unwrap();
        Err("interrupted".to_owned())
    });
    assert_eq!(result.unwrap_err(), "interrupted");

    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_fractall-cli"))
            .current_dir(&dir)
            .env("RAYON_NUM_THREADS", "2")
            .args([
                "--from-density",
                "work.fdensity",
                "--save-density",
                "work.fdensity",
            ])
            .args([
                "--output",
                "frame.png",
                "--density-checkpoint-seconds",
                "0.000001",
            ])
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    run(&["--output-map", "frame.fmap"]);
    let finished = fdensity::load(&path).unwrap();
    assert_eq!(finished.output, uninterrupted.output);
    assert_eq!(finished.resume_target, None);
    assert_eq!(
        fmap::load_fmap(&dir.join("frame.fmap"))
            .unwrap()
            .density
            .as_ref(),
        Some(&finished.output)
    );
    run(&["--density-samples", "0", "--density-gamma", "1.8"]);
    let recolored = fdensity::load(&path).unwrap();
    assert_eq!(recolored.output, finished.output);
    let metadata = png::load_png_metadata(&dir.join("frame.png")).unwrap();
    assert_eq!(metadata.density.budget, 3107);
    assert_eq!(metadata.density_presentation.gamma, 1.8);
    std::fs::remove_dir_all(dir).unwrap();
}
