//! Real video CLI, frame selection and studio preview must agree.
use fractall_cli::video::{keyframe_path, Manifest};
use fractall_cli::video_gui::job::{spawn_scrub_worker, ScrubReply, ScrubRequest};
use std::path::Path;
use std::process::Command;
use std::time::Duration;

fn cli(dir: &Path, args: &[&str], expected: bool) {
    let output = Command::new(env!("CARGO_BIN_EXE_fractall-video"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        output.status.success(),
        expected,
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn read(path: &Path) -> Vec<u8> {
    image::open(path).unwrap().to_rgb8().into_raw()
}

#[test]
fn fractional_movie_matches_time_index_last_and_studio() {
    let dir = std::env::temp_dir().join(format!("fractall-film-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut m = Manifest::default();
    m.location.zoom = "3".into();
    m.video.fps = 10;
    m.image.width = 37;
    m.image.height = 35;
    m.image.supersample = 3;
    m.fractal.iterations = 70;
    m.lighting.enable = true;
    m.dynamics.palette_offset = Some("0/0,1.6/0.8".into());
    m.save(&dir.join("settings.toml")).unwrap();
    cli(&dir, &["plan", "settings.toml", "-p", "work"], true);
    cli(&dir, &["render", "work"], true);
    cli(&dir, &["assemble", "work", "--frames-dir", "png"], true);
    assert_eq!(std::fs::read_dir(dir.join("png")).unwrap().count(), 17);
    let work = dir.join("work");
    let manifest = Manifest::load(&work.join("manifest.toml")).unwrap();
    assert_eq!(manifest.video.keyframes, 2);
    let (tx, rx) = spawn_scrub_worker(work.clone(), manifest.clone());
    let selected = dir.join("frame.png");
    for (index, args) in [
        (0, vec![]),
        (7, vec!["--time", "0.69"]),
        (10, vec!["--index", "10"]),
        (16, vec!["--last"]),
    ] {
        let mut cmd = vec!["frame", "work", "-o", "frame.png"];
        cmd.extend(args);
        cli(&dir, &cmd, true);
        let expected = read(&dir.join(format!("png/frame_{index:06}.png")));
        assert!(expected == read(&selected));
        let t = index as f64 / 10.0;
        tx.send(ScrubRequest {
            p: t.min(3.0_f64.log2()),
            palette_offset: t * 0.5,
            out_w: 37,
            out_h: 35,
            version: index,
        })
        .unwrap();
        let ScrubReply::Frame {
            rgb,
            version,
            missing_next,
            ..
        } = rx.recv_timeout(Duration::from_secs(10)).unwrap()
        else {
            panic!("missing frame")
        };
        assert_eq!(version, index);
        assert!(!missing_next);
        assert!(expected == rgb, "studio differs at {index}");
    }
    drop(tx);
    let before = std::fs::read(&selected).unwrap();
    cli(
        &dir,
        &["frame", "work", "--index", "17", "-o", "frame.png"],
        false,
    );
    cli(
        &dir,
        &["frame", "work", "--last", "--time", "1", "-o", "frame.png"],
        false,
    );
    assert_eq!(std::fs::read(&selected).unwrap(), before);
    // A same-size map from another position cannot stand in for the target.
    std::fs::copy(keyframe_path(&work, 0), keyframe_path(&work, 1)).unwrap();
    let (tx, rx) = spawn_scrub_worker(work, manifest);
    tx.send(ScrubRequest {
        p: 1.0,
        palette_offset: 0.0,
        out_w: 37,
        out_h: 35,
        version: 99,
    })
    .unwrap();
    assert!(matches!(
        rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        ScrubReply::Missing { k: 1, .. }
    ));
    cli(
        &dir,
        &["frame", "work", "--index", "10", "-o", "frame.png"],
        false,
    );
    assert_eq!(std::fs::read(&selected).unwrap(), before);
    cli(&dir, &["render", "work"], true);
    cli(&dir, &["frame", "work", "--last", "-o", "frame.png"], true);
    assert_eq!(std::fs::read(&selected).unwrap(), before);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn check_reports_all_damage_without_replacing_files_then_render_repairs_it() {
    let dir = std::env::temp_dir().join(format!("fractall-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut m = Manifest::default();
    m.location.zoom = "8".into();
    m.image.width = 32;
    m.image.height = 24;
    m.fractal.iterations = 70;
    m.fractal.distance_estimation = true;
    m.save(&dir.join("input.toml")).unwrap();
    cli(&dir, &["plan", "input.toml", "-p", "."], true);
    cli(&dir, &["check", "."], false);
    cli(&dir, &["render", "."], true);
    cli(&dir, &["check", "."], true);
    let valid = std::fs::read(keyframe_path(&dir, 0)).unwrap();
    std::fs::remove_file(keyframe_path(&dir, 1)).unwrap();
    std::fs::write(keyframe_path(&dir, 2), b"broken").unwrap();
    let mut map = fractall_cli::io::fmap::load_fmap(&keyframe_path(&dir, 3)).unwrap();
    map.distances = None;
    fractall_cli::io::fmap::save_fmap(&map, &keyframe_path(&dir, 3)).unwrap();
    cli(&dir, &["check", "."], false);
    let report = fractall_cli::video::check_project(&dir, |_, _| {}).unwrap();
    assert_eq!(
        (
            report.valid,
            report.missing,
            report.unreadable,
            report.stale
        ),
        (1, 1, 1, 1)
    );
    assert!(!keyframe_path(&dir, 1).exists());
    assert_eq!(std::fs::read(keyframe_path(&dir, 2)).unwrap(), b"broken");
    cli(&dir, &["render", "."], true);
    cli(&dir, &["check", "."], true);
    assert_eq!(std::fs::read(keyframe_path(&dir, 0)).unwrap(), valid);
    std::fs::remove_dir_all(dir).unwrap();
}
