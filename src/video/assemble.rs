//! Assembleur vidéo (G12 jalon 3) — interpolation des frames entre keyframes.
//!
//! Zoom continu `z(t) = 2^(v·t)` : la frame à la position `p = k + log2(z)`
//! échantillonne la keyframe `k` (fenêtre centrale 1/z) et blende la keyframe
//! `k+1` (fenêtre 2/z, là où elle couvre) avec un poids `z − 1` — le schéma
//! trilinear de DeepDrill (`shaders/scalers/trilinear.glsl`). Filtrage par
//! surface des pixels en réduction et bilinéaire en agrandissement.
//!
//! Sorties : pipe stdin vers ffmpeg (`-f rawvideo -pix_fmt rgb24`) ou dossier
//! de frames PNG (`--frames-dir`, fallback sans ffmpeg).
//!
//! Verrous jalon 3 : à `z = 1` (positions entières, supersample 1) la frame
//! émise est la keyframe colorisée **pixel-exacte** ; continuité au raccord
//! (`z → 2⁻` converge vers la keyframe suivante) ; assemblage déterministe.

use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::filter::interpolate_into;

use super::spline::Dynamic;
use super::{
    keyframe_params, keyframe_path, lighting, render_dimensions, validate_project_keyframes,
    Manifest,
};
use crate::fractal::OutColoringMode;
use crate::io::fmap::{load_fmap, FractalMap};
use crate::io::png::colorize_to_rgb_with_extras;

pub struct AssembleOptions {
    /// Fichier vidéo de sortie (encodé par ffmpeg). Exclusif avec frames_dir.
    pub output: Option<PathBuf>,
    /// Dossier de frames PNG numérotées (fallback sans ffmpeg).
    pub frames_dir: Option<PathBuf>,
    /// Binaire ffmpeg (défaut "ffmpeg").
    pub ffmpeg: String,
}

#[derive(Clone, Copy, Debug)]
pub struct AssembleStats {
    pub frames: usize,
    pub duration_s: f64,
}

// ---------------------------------------------------------------------------
// Timeline
// ---------------------------------------------------------------------------

/// Garde-fou mémoire/temps pour un manifest accidentel ou hostile. Dix
/// millions de frames représentent déjà plus de 23 h à 120 fps.
const MAX_TIMELINE_SAMPLES: usize = 10_000_000;

/// Valide la timeline et retourne son nombre de frames sans allouer le
/// vecteur des positions. Utilisé dès `plan` pour échouer avant le rendu des
/// keyframes.
pub(crate) fn timeline_sample_count(n: f64, fps: u32, velocity: &Dynamic) -> Result<usize, String> {
    if fps == 0 {
        return Err("fps must be > 0".into());
    }
    let samples = if let Some(v) = velocity.as_constant() {
        if !v.is_finite() || v <= 0.0 {
            return Err(format!(
                "constant velocity {v} <= 0: the video would never move forward (use a spline for backward segments)"
            ));
        }
        let intervals = n * fps as f64 / v;
        if !intervals.is_finite() {
            return Err("timeline duration is not finite".into());
        }
        let total = intervals.floor();
        let reaches_end = total / fps as f64 * v >= n;
        total + if reaches_end { 1.0 } else { 2.0 }
    } else {
        let t_end = velocity.end_time().ok_or("spline has no end time")?;
        let frames = t_end * fps as f64;
        if !frames.is_finite() || frames < 0.0 {
            return Err("timeline duration is not finite or is negative".into());
        }
        frames.round() + 1.0
    };
    if samples > MAX_TIMELINE_SAMPLES as f64 {
        return Err(format!(
            "timeline too long: {samples:.0} frames (maximum {MAX_TIMELINE_SAMPLES})"
        ));
    }
    Ok(samples as usize)
}

/// Positions `p ∈ [0, n]` (keyframe fractionnaire) de chaque frame de sortie.
///
/// * vélocité CONSTANTE `v` (> 0) : forme fermée `p = v·t`, durée `n/v`
///   (chemin exact — verrou spline plate == constante) ;
/// * vélocité SPLINE : durée = dernier nœud, intégration point-milieu
///   `p += v(t+dt/2)·dt`, clamp [0, n] (une vélocité négative recule, façon
///   wobble DeepDrill).
pub fn timeline(n: u32, fps: u32, velocity: &Dynamic) -> Result<Vec<f64>, String> {
    timeline_to(f64::from(n), fps, velocity)
}

pub(crate) fn timeline_to(n_f: f64, fps: u32, velocity: &Dynamic) -> Result<Vec<f64>, String> {
    let sample_count = timeline_sample_count(n_f, fps, velocity)?;
    if let Some(v) = velocity.as_constant() {
        let mut positions = Vec::with_capacity(sample_count);
        positions.extend((0..sample_count - 1).map(|f| (f as f64 / fps as f64) * v));
        positions.push(n_f);
        return Ok(positions);
    }
    let t_end = velocity.end_time().expect("spline ⇒ end_time");
    let dt = 1.0 / fps as f64;
    let frames = (t_end * fps as f64).round() as usize;
    let mut positions = Vec::with_capacity(sample_count);
    let mut p = 0.0f64;
    for f in 0..=frames {
        positions.push(p.clamp(0.0, n_f));
        let t = f as f64 * dt;
        p += velocity.eval(t + dt * 0.5) * dt;
    }
    Ok(positions)
}

// ---------------------------------------------------------------------------
// Interpolation
// ---------------------------------------------------------------------------

/// Frame interpolée entre `curr` (keyframe k, échantillonnée à l'échelle `z ∈
/// [1, 2)`) et `next` (keyframe k+1, là où sa fenêtre couvre), poids `z − 1`.
/// `curr`/`next` sont des buffers RGB `src_w × src_h` (résolution supersample) ;
/// la sortie fait `out_w × out_h`.
pub fn interpolate_frame(
    curr: &[u8],
    next: Option<&[u8]>,
    src_w: usize,
    src_h: usize,
    out_w: usize,
    out_h: usize,
    z: f64,
) -> Vec<u8> {
    let mut out = Vec::new();
    interpolate_into(curr, next, (src_w, src_h), (out_w, out_h), z, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Colorisation des keyframes
// ---------------------------------------------------------------------------

/// Mode de colorisation du manifest, validé pour la vidéo. Les modes
/// OrbitTraps/Wings consomment le canal `orbits` du dispatcher, que les
/// `.fmap` ne persistent pas : ils retomberaient SILENCIEUSEMENT sur Smooth
/// (classe « colorisation unique », CLAUDE.md) — refusés explicitement.
pub fn video_outcoloring(name: &str) -> Result<OutColoringMode, String> {
    let mode = OutColoringMode::from_cli_name(name)
        .ok_or_else(|| format!("invalid outcoloring: '{name}'"))?;
    if matches!(mode, OutColoringMode::OrbitTraps | OutColoringMode::Wings) {
        return Err(format!(
            "outcoloring '{name}' is not supported for video (the orbits channel is not \
             stored in .fmap files; the render would fall back to Smooth)"
        ));
    }
    Ok(mode)
}

/// Colorise une map de keyframe avec les couleurs du MANIFEST (pas celles
/// baked dans la map — changer la palette du manifest recolore sans re-rendre)
/// + décalage de palette dynamique + éclairage optionnel (jalon 5).
pub fn colorize_keyframe(
    map: &FractalMap,
    manifest: &Manifest,
    palette_offset: f64,
) -> Result<Vec<u8>, String> {
    colorize_with_light(map, manifest, palette_offset, &mut None)
}

fn colorize_with_light(
    map: &FractalMap,
    manifest: &Manifest,
    palette_offset: f64,
    factors: &mut Option<Vec<f64>>,
) -> Result<Vec<u8>, String> {
    let mut p = map.params.clone();
    p.color.color_mode = manifest.color.palette;
    p.color.color_repeat = manifest.color.color_repeat.max(1);
    p.color.color_space = manifest.color.color_space;
    p.color.out_coloring_mode = video_outcoloring(&manifest.color.outcoloring)?;
    p.color.color_offset = palette_offset;
    if let Some(density) = &map.density {
        p.density_presentation = manifest.fractal.density_presentation.clone();
        return density.colorize(&p);
    }
    // Le canal `distances` de la map (rendu avec `[fractal] distance_estimation`)
    // alimente les modes Distance*/DistanceAO/Distance3D. Vérification G5 :
    // un mode Distance sur des maps SANS canal (manifest sans
    // `distance_estimation = true`) est une ERREUR — pas une vidéo
    // silencieusement retombée sur Smooth.
    let distances = map.distances.as_deref().unwrap_or(&[]);
    crate::render::required_channels(&p)
        .validate(map.iterations.len(), distances, &[])
        .map_err(|e| {
            format!(
                "cannot colour keyframe ({e}) — re-render with [fractal] distance_estimation = true"
            )
        })?;
    let mut rgb = colorize_to_rgb_with_extras(&p, &map.iterations, &map.zs, distances, &[]);
    if manifest.lighting.enable {
        let weights = factors.get_or_insert_with(|| {
            lighting::shade_factors(
                &map.iterations,
                &map.zs,
                p.width as usize,
                p.height as usize,
                p.iteration_max,
                manifest.lighting.alpha,
                manifest.lighting.beta,
            )
        });
        lighting::apply_shading(&mut rgb, weights);
    }
    Ok(rgb)
}

/// Cache des keyframes : maps brutes + RGB colorisé (invalide si le décalage
/// de palette dynamique a changé depuis la colorisation).
pub(crate) struct KeyframeCache<'a> {
    project: &'a Path,
    manifest: &'a Manifest,
    animated: bool,
    maps: HashMap<u32, (FractalMap, Option<Vec<f64>>)>,
    rgb: HashMap<u32, (u64, std::sync::Arc<Vec<u8>>)>,
}

impl<'a> KeyframeCache<'a> {
    pub(crate) fn new(project: &'a Path, manifest: &'a Manifest, animated: bool) -> Self {
        // Density tone mapping uses the raw histogram and ignores gradient offsets.
        let animated = animated && !matches!(manifest.fractal.r#type, 16 | 24 | 33);
        Self {
            project,
            manifest,
            animated,
            maps: HashMap::new(),
            rgb: HashMap::new(),
        }
    }

    /// Evict before loading the next pair, including on reverse seeks.
    pub(crate) fn select(&mut self, k: u32) {
        let keep = k..=k.saturating_add(1);
        self.maps.retain(|kk, _| keep.contains(kk));
        self.rgb.retain(|kk, _| keep.contains(kk));
    }

    pub(crate) fn colorized(
        &mut self,
        k: u32,
        palette_offset: f64,
    ) -> Result<std::sync::Arc<Vec<u8>>, String> {
        let off_bits = if matches!(self.manifest.fractal.r#type, 16 | 24 | 33) {
            0
        } else {
            palette_offset.to_bits()
        };
        if let Some((bits, rgb)) = self.rgb.get(&k) {
            if *bits == off_bits {
                return Ok(rgb.clone());
            }
        }
        if !self.maps.contains_key(&k) {
            let path = keyframe_path(self.project, k);
            let map = load_fmap(&path).map_err(|e| {
                format!(
                    "cannot read keyframe {k} ({}): {e} — run `fractall-video render`",
                    path.display()
                )
            })?;
            // Reject stale maps before using their geometry for interpolation.
            let (exp_w, exp_h) = render_dimensions(self.manifest)?;
            if map.params.width != exp_w || map.params.height != exp_h {
                return Err(format!(
                    "keyframe {k} was rendered at {}×{} but the manifest expects {exp_w}×{exp_h} \
                     (image.width/height/supersample changed since the render) — \
                     re-run `fractall-video render`",
                    map.params.width, map.params.height
                ));
            }
            let expected = keyframe_params(self.manifest, k)?;
            if !super::map_matches(&map, &expected) {
                return Err(format!(
                    "keyframe {k} no longer matches the manifest (target, type, iterations or computed channels changed) — re-run `fractall-video render`"
                ));
            }
            self.maps.insert(k, (map, None));
        }
        self.rgb.remove(&k);
        let (map, factors) = self.maps.get_mut(&k).expect("map loaded above");
        let rgb = Arc::new(colorize_with_light(
            map,
            self.manifest,
            palette_offset,
            factors,
        )?);
        if !self.animated {
            self.maps.remove(&k);
        }
        self.rgb.insert(k, (off_bits, Arc::clone(&rgb)));
        Ok(rgb)
    }
}

// ---------------------------------------------------------------------------
// Sinks
// ---------------------------------------------------------------------------

fn write_frame_png(path: &Path, rgb: &[u8], w: u32, h: u32) -> Result<(), String> {
    crate::io::atomic::write_atomic(path, |file| {
        let mut writer = std::io::BufWriter::new(file);
        let mut encoder = png::Encoder::new(&mut writer, w, h);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut png = encoder.write_header()?;
        png.write_image_data(rgb)?;
        png.finish()?;
        writer.flush()?;
        Ok(())
    })
    .map_err(|e| format!("writing {}: {e}", path.display()))
}

enum FrameSink {
    /// Sous-processus ffmpeg + chemin du fichier de sortie (mémorisé pour
    /// pouvoir supprimer le .mp4 partiel en cas d'annulation — un x264 tué
    /// en cours d'écriture est illisible).
    Ffmpeg(Child, PathBuf, PathBuf),
    Frames(PathBuf),
}

impl FrameSink {
    fn write(&mut self, index: usize, frame: &[u8], w: u32, h: u32) -> Result<(), String> {
        match self {
            FrameSink::Ffmpeg(child, _, _) => child
                .stdin
                .as_mut()
                .expect("stdin ffmpeg piped")
                .write_all(frame)
                .map_err(|e| format!("writing to ffmpeg: {e}")),
            FrameSink::Frames(dir) => {
                let path = dir.join(format!("frame_{index:06}.png"));
                write_frame_png(&path, frame, w, h)
            }
        }
    }

    fn finish(self) -> Result<(), String> {
        match self {
            FrameSink::Ffmpeg(mut child, tmp, out) => {
                drop(child.stdin.take()); // EOF → ffmpeg finalise
                match child.wait() {
                    Ok(status)
                        if status.success() && !tmp.metadata().is_ok_and(|m| m.len() > 0) =>
                    {
                        let _ = std::fs::remove_file(&tmp);
                        Err("ffmpeg produced an empty output".into())
                    }
                    Ok(status) if status.success() => std::fs::rename(&tmp, &out).map_err(|e| {
                        let _ = std::fs::remove_file(&tmp);
                        format!("publishing {}: {e}", out.display())
                    }),
                    Ok(status) => {
                        let _ = std::fs::remove_file(&tmp);
                        Err(format!("ffmpeg failed ({status})"))
                    }
                    Err(e) => {
                        let _ = std::fs::remove_file(&tmp);
                        Err(format!("waiting for ffmpeg: {e}"))
                    }
                }
            }
            FrameSink::Frames(_) => Ok(()),
        }
    }

    /// Arrêt sur annulation : tue ffmpeg et supprime le .mp4 partiel
    /// (illisible) ; les frames PNG déjà écrites restent (inoffensives).
    fn abort(self) {
        match self {
            FrameSink::Ffmpeg(mut child, tmp, _) => {
                drop(child.stdin.take());
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&tmp);
            }
            FrameSink::Frames(_) => {}
        }
    }
}

/// Après une réussite, le dossier doit représenter exactement cette vidéo.
/// On ne touche qu'aux fichiers produits par nous (`frame_<index>.png`) et
/// seulement à l'ancien suffixe situé après la dernière frame courante.
fn remove_stale_frame_suffix(dir: &Path, frame_count: usize) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("reading the frames directory {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("reading a frames directory entry: {e}"))?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(index) = name
            .strip_prefix("frame_")
            .and_then(|s| s.strip_suffix(".png"))
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<usize>().ok())
        else {
            continue;
        };
        if index >= frame_count
            && name == format!("frame_{index:06}.png")
            && entry.file_type().map_err(|e| e.to_string())?.is_file()
        {
            std::fs::remove_file(entry.path())
                .map_err(|e| format!("removing stale frame {name}: {e}"))?;
        }
    }
    Ok(())
}

fn spawn_ffmpeg(
    opts: &AssembleOptions,
    out: &Path,
    w: u32,
    h: u32,
    fps: u32,
) -> Result<Child, String> {
    Command::new(&opts.ffmpeg)
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{w}x{h}"),
            "-r",
            &fps.to_string(),
            "-i",
            "-",
            "-c:v",
            "libx264",
            // 4:2:0 requires even dimensions. Keep odd-sized projects
            // pixel aligned instead of cropping or stretching their frames.
            "-pix_fmt",
            if w.is_multiple_of(2) && h.is_multiple_of(2) {
                "yuv420p"
            } else {
                "yuv444p"
            },
            "-crf",
            "18",
        ])
        .arg(out)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| {
            format!(
                "cannot launch '{}' ({e}) — install ffmpeg or use --frames-dir",
                opts.ffmpeg
            )
        })
}

// ---------------------------------------------------------------------------
// Assemblage
// ---------------------------------------------------------------------------

/// Progression d'assemblage : une frame écrite (`frame` 0-based sur `total`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssembleFrameEvent {
    pub frame: usize,
    pub total: usize,
    pub keyframe: u32,
    pub z: f64,
}

/// Issue d'un assemblage annulable. Sur `Cancelled`, le .mp4 partiel a été
/// supprimé (illisible) ; les frames PNG déjà écrites restent.
#[derive(Debug)]
pub enum AssembleOutcome {
    Complete(AssembleStats),
    Cancelled { frames_written: usize },
}

struct Sequence<'a> {
    positions: Vec<f64>,
    offset: Dynamic,
    src: (usize, usize),
    cache: KeyframeCache<'a>,
}

impl<'a> Sequence<'a> {
    fn new(project: &'a Path, manifest: &'a Manifest) -> Result<Self, Box<dyn std::error::Error>> {
        validate_project_keyframes(manifest)?;
        super::validate_settings(manifest)?;
        let fps = manifest.video.fps;
        let (src_w, src_h) = render_dimensions(manifest).map(|(w, h)| (w as usize, h as usize))?;
        let velocity =
            Dynamic::parse(&manifest.video.velocity).map_err(|e| format!("video.velocity: {e}"))?;
        let palette_offset: Dynamic = match &manifest.dynamics.palette_offset {
            Some(s) => Dynamic::parse(s).map_err(|e| format!("dynamics.palette_offset: {e}"))?,
            None => Dynamic::Constant(manifest.color.palette_offset),
        };
        let positions = timeline_to(
            super::target_depth(&manifest.location.zoom)?,
            fps,
            &velocity,
        )?;

        let cache = KeyframeCache::new(project, manifest, palette_offset.as_constant().is_none());
        Ok(Self {
            positions,
            offset: palette_offset,
            src: (src_w, src_h),
            cache,
        })
    }

    fn render(&mut self, frame: usize, out: &mut Vec<u8>) -> Result<AssembleFrameEvent, String> {
        let total = self.positions.len();
        let &p = self
            .positions
            .get(frame)
            .ok_or_else(|| format!("frame {frame} out of range (0..={})", total - 1))?;
        let m = self.cache.manifest;
        let k = (p.floor() as u32).min(m.video.keyframes);
        let z = 2f64.powf(p - f64::from(k));
        let offset = self.offset.eval(frame as f64 / f64::from(m.video.fps));
        self.cache.select(k);
        let curr = self.cache.colorized(k, offset)?;
        let next = if z > 1.0 && k < m.video.keyframes {
            Some(self.cache.colorized(k + 1, offset)?)
        } else {
            None
        };
        interpolate_into(
            &curr,
            next.as_deref().map(Vec::as_slice),
            self.src,
            (m.image.width as usize, m.image.height as usize),
            z,
            out,
        );
        Ok(AssembleFrameEvent {
            frame,
            total,
            keyframe: k,
            z,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub enum FrameSelection {
    Index(usize),
    Seconds(f64),
    Last,
}

/// Export one lossless frame without an encoder or any unrelated maps.
pub fn export_frame(
    project: &Path,
    selection: FrameSelection,
    path: &Path,
) -> Result<AssembleFrameEvent, Box<dyn std::error::Error>> {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
    {
        return Err("frame output must have a .png extension".into());
    }
    let manifest = Manifest::load(&project.join("manifest.toml"))?;
    export_manifest_frame(project, &manifest, selection, path)
}

pub(crate) fn export_manifest_frame(
    project: &Path,
    manifest: &Manifest,
    selection: FrameSelection,
    path: &Path,
) -> Result<AssembleFrameEvent, Box<dyn std::error::Error>> {
    let mut sequence = Sequence::new(project, manifest)?;
    let index = match selection {
        FrameSelection::Index(index) => index,
        FrameSelection::Last => sequence.positions.len() - 1,
        FrameSelection::Seconds(t) => {
            if !t.is_finite() || t < 0.0 {
                return Err("time must be finite and nonnegative".into());
            }
            (t * f64::from(manifest.video.fps)).round() as usize
        }
    };
    let mut pixels = Vec::new();
    let event = sequence.render(index, &mut pixels)?;
    write_frame_png(path, &pixels, manifest.image.width, manifest.image.height)?;
    Ok(event)
}

/// Assemble la vidéo d'un projet dont les keyframes sont rendues.
///
/// Enveloppe no-cancel de `assemble_project_with_progress` reproduisant la
/// sortie console historique (CLI `fractall-video assemble`).
pub fn assemble_project(
    project: &Path,
    opts: &AssembleOptions,
) -> Result<AssembleStats, Box<dyn std::error::Error>> {
    let outcome = assemble_project_with_progress(
        project,
        opts,
        &Arc::new(AtomicBool::new(false)),
        &mut |ev: AssembleFrameEvent| {
            if ev.frame.is_multiple_of(100) || ev.frame + 1 == ev.total {
                println!(
                    "[assemble] frame {}/{} (keyframe {}, z={:.3})",
                    ev.frame + 1,
                    ev.total,
                    ev.keyframe,
                    ev.z
                );
            }
        },
    )?;
    match outcome {
        AssembleOutcome::Complete(stats) => Ok(stats),
        // Inatteignable sans cancel externe — sémantique historique conservée.
        AssembleOutcome::Cancelled { .. } => Err("assembly cancelled".into()),
    }
}

/// Version annulable + progression (studio GUI, G12 jalon 6). `cancel` est
/// vérifié à chaque frame ; `progress` est appelé après CHAQUE frame écrite
/// (le consommateur throttle s'il veut). Sur annulation ou erreur, le sink
/// est proprement abandonné (ffmpeg tué + .mp4 partiel supprimé).
pub fn assemble_project_with_progress(
    project: &Path,
    opts: &AssembleOptions,
    cancel: &Arc<AtomicBool>,
    progress: &mut dyn FnMut(AssembleFrameEvent),
) -> Result<AssembleOutcome, Box<dyn std::error::Error>> {
    let manifest = Manifest::load(&project.join("manifest.toml"))?;
    let mut sequence = Sequence::new(project, &manifest)?;
    let fps = manifest.video.fps;
    let (out_w, out_h) = (manifest.image.width, manifest.image.height);
    if cancel.load(Ordering::Relaxed) {
        return Ok(AssembleOutcome::Cancelled { frames_written: 0 });
    }
    let mut sink = match (&opts.output, &opts.frames_dir) {
        (Some(out), None) => {
            let (file, tmp) = crate::io::atomic::reserve_temp(out, true)?;
            drop(file);
            let child = spawn_ffmpeg(opts, &tmp, out_w, out_h, fps).inspect_err(|_| {
                let _ = std::fs::remove_file(&tmp);
            })?;
            FrameSink::Ffmpeg(child, tmp, out.clone())
        }
        (None, Some(dir)) => {
            std::fs::create_dir_all(dir)?;
            FrameSink::Frames(dir.clone())
        }
        _ => return Err("exactly one output required: -o video.mp4 OR --frames-dir DIR".into()),
    };

    let total = sequence.positions.len();
    let mut frame = Vec::new();
    for f in 0..total {
        if cancel.load(Ordering::Relaxed) {
            sink.abort();
            return Ok(AssembleOutcome::Cancelled { frames_written: f });
        }
        let event = match sequence.render(f, &mut frame) {
            Ok(event) => event,
            Err(e) => {
                sink.abort();
                return Err(e.into());
            }
        };
        if cancel.load(Ordering::Relaxed) {
            sink.abort();
            return Ok(AssembleOutcome::Cancelled { frames_written: f });
        }
        if let Err(e) = sink.write(f, &frame, out_w, out_h) {
            sink.abort();
            return Err(e.into());
        }
        progress(event);
    }
    if cancel.load(Ordering::Relaxed) {
        sink.abort();
        return Ok(AssembleOutcome::Cancelled {
            frames_written: total,
        });
    }
    sink.finish()?;
    if let Some(dir) = &opts.frames_dir {
        remove_stale_frame_suffix(dir, total)?;
    }
    Ok(AssembleOutcome::Complete(AssembleStats {
        frames: total,
        duration_s: total.saturating_sub(1) as f64 / fps as f64,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fractal::{default_params_for_type, ColorSpace, FractalType};

    #[test]
    fn fractional_zoom_stops_at_target_without_extending_the_map_grid() {
        let v = Dynamic::Constant(1.0);
        let depth = crate::video::target_depth("3").unwrap();
        let positions = timeline_to(depth, 10, &v).unwrap();
        assert_eq!(positions.len(), 17);
        assert!(positions.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(positions.last().copied(), Some(3.0_f64.log2()));
        assert_eq!(timeline_to(0.0, 10, &v).unwrap(), [0.0]);
        let deep = crate::video::target_depth("1e1000").unwrap();
        assert!((deep - 1000.0 * 10.0_f64.log2()).abs() < 1e-10);
        let spline = Dynamic::parse("0/2,1/2,2/1,3/-1").unwrap();
        let motion = timeline_to(depth, 10, &spline).unwrap();
        assert_eq!(motion.len(), 31);
        assert_eq!(motion.iter().copied().fold(0.0, f64::max), depth);
    }

    #[test]
    fn cache_drops_static_raw_maps_and_limits_animated_maps_on_reverse_seek() {
        let project = tiny_rendered_project("cache");
        let m = Manifest::load(&project.join("manifest.toml")).unwrap();
        for animated in [false, true] {
            let mut cache = KeyframeCache::new(&project, &m, animated);
            for k in [0, 1, 0] {
                cache.select(k);
                let a = cache.colorized(k, 0.0).unwrap();
                let b = cache.colorized(k, 0.0).unwrap();
                assert!(Arc::ptr_eq(&a, &b));
                cache.colorized(k + 1, 0.0).unwrap();
                assert_eq!(cache.rgb.len(), 2);
                assert_eq!(cache.maps.len(), if animated { 2 } else { 0 });
            }
        }
        std::fs::remove_dir_all(project).unwrap();
    }

    #[test]
    fn single_frame_only_requires_its_sources_and_protects_prior_file() {
        let project = tiny_rendered_project("single");
        let file = project.join("selected.png");
        std::fs::remove_file(keyframe_path(&project, 0)).unwrap();
        let last = export_frame(&project, FrameSelection::Last, &file).unwrap();
        assert_eq!((last.frame, last.total, last.keyframe), (10, 11, 2));
        let before = std::fs::read(&file).unwrap();
        for bad in [
            FrameSelection::Index(0),
            FrameSelection::Index(11),
            FrameSelection::Seconds(-0.2),
            FrameSelection::Seconds(f64::NAN),
        ] {
            assert!(export_frame(&project, bad, &file).is_err());
            assert_eq!(std::fs::read(&file).unwrap(), before);
        }
        assert!(write_frame_png(&file, &[0; 4], 20, 20).is_err());
        assert_eq!(std::fs::read(&file).unwrap(), before);
        std::fs::remove_dir_all(project).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn video_replacement_preserves_previous_export_until_success() {
        use std::os::unix::fs::PermissionsExt;
        let dir =
            std::env::temp_dir().join(format!("fractall_video_publish_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut m = Manifest::default();
        m.image.width = 16;
        m.image.height = 16;
        m.location.zoom = "2".into();
        m.video.keyframes = 1;
        m.video.fps = 2;
        m.save(&dir.join("manifest.toml")).unwrap();
        crate::video::render_project(&dir).unwrap();

        let out = dir.join("export.mp4");
        let encoder = dir.join("encoder");
        let opts = AssembleOptions {
            output: Some(out.clone()),
            frames_dir: None,
            ffmpeg: encoder.to_string_lossy().into(),
        };
        std::fs::write(&out, b"previous").unwrap();
        for (cancel_after_frame, exit_code) in [(true, 0), (false, 1), (false, 0)] {
            let script = format!("#!/bin/sh\nfor out do :; done\ncase \"$out\" in *.mp4) ;; *) exit 2;; esac\ncat >/dev/null\nprintf encoded >\"$out\"\nexit {exit_code}\n");
            std::fs::write(&encoder, script).unwrap();
            std::fs::set_permissions(&encoder, std::fs::Permissions::from_mode(0o700)).unwrap();
            let cancel = Arc::new(AtomicBool::new(false));
            let result = assemble_project_with_progress(&dir, &opts, &cancel, &mut |_| {
                assert_eq!(std::fs::read(&out).unwrap(), b"previous");
                cancel.store(cancel_after_frame, Ordering::Relaxed);
            });
            if cancel_after_frame {
                assert!(matches!(result.unwrap(), AssembleOutcome::Cancelled { .. }));
            } else {
                assert_eq!(result.is_ok(), exit_code == 0);
            }
            let expected: &[u8] = if !cancel_after_frame && exit_code == 0 {
                b"encoded"
            } else {
                b"previous"
            };
            assert_eq!(std::fs::read(&out).unwrap(), expected);
            assert!(!std::fs::read_dir(&dir)
                .unwrap()
                .flatten()
                .any(|e| e.file_name().to_string_lossy().contains(".tmp-")));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn checker(w: usize, h: usize, seed: u8) -> Vec<u8> {
        (0..w * h * 3)
            .map(|i| ((i as u32).wrapping_mul(97).wrapping_add(seed as u32) % 256) as u8)
            .collect()
    }

    /// Verrou jalon 3 : à z = 1 (même résolution), frame == keyframe
    /// colorisée, pixel-exact.
    #[test]
    fn identity_at_z1() {
        let (w, h) = (32usize, 24usize);
        let curr = checker(w, h, 7);
        let frame = interpolate_frame(&curr, None, w, h, w, h, 1.0);
        assert_eq!(frame, curr);
    }

    /// La map ne fige que les canaux de calcul : l'espace du gradient vient
    /// du manifest courant, afin qu'un ré-assemblage puisse le modifier sans
    /// recalculer les keyframes.
    #[test]
    fn colorize_keyframe_uses_manifest_color_space() {
        let mut params = default_params_for_type(FractalType::Mandelbrot, 3, 1);
        params.iteration_max = 100;
        params.color.color_space = ColorSpace::Rgb;
        let map = FractalMap {
            density: None,
            params: params.clone(),
            iterations: vec![1, 15, 80],
            zs: vec![num_complex::Complex64::new(2.0, 1.0); 3],
            distances: None,
        };
        let mut manifest = Manifest::default();
        manifest.color.color_space = ColorSpace::Lch;

        let actual = colorize_keyframe(&map, &manifest, 0.0).unwrap();
        params.color.color_mode = manifest.color.palette;
        params.color.color_repeat = manifest.color.color_repeat;
        params.color.color_space = ColorSpace::Lch;
        params.color.out_coloring_mode = OutColoringMode::Smooth;
        let expected = colorize_to_rgb_with_extras(&params, &map.iterations, &map.zs, &[], &[]);
        assert_eq!(actual, expected);
    }

    /// Verrou jalon 3 : continuité au raccord — à z → 2⁻ la frame converge
    /// vers la keyframe suivante (celle qu'on prendra à z = 1 juste après).
    #[test]
    fn continuity_at_keyframe_boundary() {
        let (w, h) = (32usize, 24usize);
        let curr = checker(w, h, 3);
        let next = checker(w, h, 111);
        let frame = interpolate_frame(&curr, Some(&next), w, h, w, h, 2.0 - 1e-9);
        let max_diff = frame
            .iter()
            .zip(next.iter())
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(max_diff <= 2, "raccord discontinu : max diff {max_diff}");
    }

    /// Verrou jalon 3 : déterminisme — deux exécutions bit-identiques
    /// (rayon ne change pas les valeurs, juste l'ordre).
    #[test]
    fn interpolation_is_deterministic() {
        let (w, h) = (48usize, 32usize);
        let curr = checker(w, h, 42);
        let next = checker(w, h, 130);
        let a = interpolate_frame(&curr, Some(&next), w, h, w, h, 1.37);
        let b = interpolate_frame(&curr, Some(&next), w, h, w, h, 1.37);
        assert_eq!(a, b);
    }

    /// Timeline constante : n/v secondes, dernière position == n, monotone.
    #[test]
    fn timeline_constant_velocity() {
        let v = Dynamic::parse("1.0").unwrap();
        let pos = timeline(3, 30, &v).unwrap();
        assert_eq!(pos.len(), 91); // 3 s à 30 fps + frame initiale
        assert_eq!(*pos.last().unwrap(), 3.0);
        assert!(pos.windows(2).all(|w| w[0] <= w[1]), "positions monotones");
        assert_eq!(pos[0], 0.0);

        // Vélocité 0.5 : deux fois plus long.
        let v2 = Dynamic::parse("0.5").unwrap();
        assert_eq!(timeline(3, 30, &v2).unwrap().len(), 181);
        // Vélocité nulle/négative constante : refus.
        assert!(timeline(3, 30, &Dynamic::parse("0").unwrap()).is_err());
        assert!(timeline(3, 30, &Dynamic::parse("-1").unwrap()).is_err());
        assert!(
            timeline(3, 120, &Dynamic::parse("0.000000001").unwrap()).is_err(),
            "une timeline démesurée doit être refusée avant allocation"
        );
    }

    /// Bout en bout (jalons 2+3) : plan→render→assemble sur un projet réel
    /// minuscule. Verrous : la frame 0 (z = 1, supersample 1) == la keyframe 0
    /// colorisée PIXEL-EXACTE ; nombre de frames de la timeline ; assemblage
    /// DÉTERMINISTE (deux runs bit-identiques).
    #[test]
    fn assemble_end_to_end_frames_dir() {
        let dir =
            std::env::temp_dir().join(format!("fractall_assemble_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut m = crate::video::Manifest::default();
        m.image.width = 24;
        m.image.height = 18;
        m.fractal.iterations = 150;
        m.location.zoom = "4".into(); // 2 segments → 3 keyframes
        m.video.keyframes = crate::video::keyframe_count(&m.location.zoom).unwrap();
        m.video.fps = 5;
        m.video.velocity = "1.0".into(); // 2 s → 11 frames
        m.save(&dir.join("manifest.toml")).unwrap();
        crate::video::render_project(&dir).unwrap();

        let frames_a = dir.join("frames_a");
        let opts = AssembleOptions {
            output: None,
            frames_dir: Some(frames_a.clone()),
            ffmpeg: "ffmpeg".into(),
        };
        let stats = assemble_project(&dir, &opts).unwrap();
        assert_eq!(stats.frames, 11, "2 s à 5 fps + frame initiale");
        assert_eq!(stats.duration_s, 2.0, "durée = intervalles/fps");

        // Frame 0 == keyframe 0 colorisée (couleurs du manifest), pixel-exact.
        let map0 = load_fmap(&keyframe_path(&dir, 0)).unwrap();
        let expected = colorize_keyframe(&map0, &m, 0.0).unwrap();
        let frame0 = image::open(frames_a.join("frame_000000.png"))
            .unwrap()
            .to_rgb8();
        assert_eq!(
            frame0.as_raw(),
            &expected,
            "frame 0 doit être la keyframe 0 exacte"
        );
        // Dernière frame == keyframe finale exacte (p termine à n entier).
        let map_last = load_fmap(&keyframe_path(&dir, m.video.keyframes)).unwrap();
        let expected_last = colorize_keyframe(&map_last, &m, 0.0).unwrap();
        let last = image::open(frames_a.join("frame_000010.png"))
            .unwrap()
            .to_rgb8();
        assert_eq!(
            last.as_raw(),
            &expected_last,
            "dernière frame == keyframe finale"
        );

        // Déterminisme : second assemblage bit-identique.
        let frames_b = dir.join("frames_b");
        let opts_b = AssembleOptions {
            output: None,
            frames_dir: Some(frames_b.clone()),
            ffmpeg: "ffmpeg".into(),
        };
        std::fs::create_dir_all(&frames_b).unwrap();
        std::fs::write(frames_b.join("frame_999999.png"), b"ancienne frame").unwrap();
        std::fs::write(frames_b.join("notes.txt"), b"keep").unwrap();
        std::fs::write(frames_b.join("frame_42.png"), b"keep").unwrap();
        std::fs::create_dir(frames_b.join("frame_888888.png")).unwrap();
        assemble_project(&dir, &opts_b).unwrap();
        assert!(
            !frames_b.join("frame_999999.png").exists(),
            "suffixe obsolète supprimé"
        );
        assert!(
            frames_b.join("notes.txt").exists(),
            "fichier étranger conservé"
        );
        assert!(frames_b.join("frame_42.png").exists());
        assert!(frames_b.join("frame_888888.png").is_dir());
        for f in [0usize, 4, 10] {
            let a = std::fs::read(frames_a.join(format!("frame_{f:06}.png"))).unwrap();
            let b = std::fs::read(frames_b.join(format!("frame_{f:06}.png"))).unwrap();
            assert_eq!(a, b, "frame {f} non déterministe");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn failed_encoder_removes_partial_output() {
        let out = std::env::temp_dir().join(format!(
            "fractall_failed_encoder_{}.mp4",
            std::process::id()
        ));
        std::fs::write(&out, b"partial").unwrap();
        let child = Command::new("false").stdin(Stdio::piped()).spawn().unwrap();
        let err = FrameSink::Ffmpeg(child, out.clone(), out.with_extension("final.mp4"))
            .finish()
            .unwrap_err();
        assert!(err.contains("failed"));
        assert!(!out.exists(), "sortie partielle supprimée");
    }

    /// Régression : un manifest dont les dimensions ont changé APRÈS le rendu
    /// des keyframes faisait paniquer `interpolate_frame` (assert sur la
    /// taille du buffer). Le CLI `assemble` ne vérifie aucune empreinte
    /// (contrairement au studio GUI) — l'erreur doit être propre et renvoyer
    /// vers `render`.
    #[test]
    fn assemble_rejects_keyframes_of_wrong_size() {
        let dir = tiny_rendered_project("wrongsize");
        // Maps rendues en 16×12 ; on double la géométrie dans le manifest.
        let mut m = crate::video::Manifest::load(&dir.join("manifest.toml")).unwrap();
        m.image.width = 32;
        m.image.height = 24;
        m.save(&dir.join("manifest.toml")).unwrap();

        let opts = AssembleOptions {
            output: None,
            frames_dir: Some(dir.join("frames")),
            ffmpeg: "ffmpeg".into(),
        };
        let err = match assemble_project(&dir, &opts) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("assemblage avec des keyframes de mauvaise taille doit échouer"),
        };
        assert!(
            err.contains("render"),
            "erreur explicite attendue, eu : {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn assemble_rejects_stale_keyframe_parameters() {
        let dir = tiny_rendered_project("staleparams");
        let mut m = crate::video::Manifest::load(&dir.join("manifest.toml")).unwrap();
        m.fractal.iterations += 100;
        m.save(&dir.join("manifest.toml")).unwrap();

        let opts = AssembleOptions {
            output: None,
            frames_dir: Some(dir.join("frames")),
            ffmpeg: "ffmpeg".into(),
        };
        let err = assemble_project(&dir, &opts).unwrap_err().to_string();
        assert!(err.contains("no longer matches"), "erreur explicite: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn assemble_rejects_desynchronized_keyframe_count() {
        let dir = tiny_rendered_project("badcount");
        let mut m = crate::video::Manifest::load(&dir.join("manifest.toml")).unwrap();
        m.video.keyframes = 99;
        m.save(&dir.join("manifest.toml")).unwrap();
        let opts = AssembleOptions {
            output: None,
            frames_dir: Some(dir.join("frames")),
            ffmpeg: "ffmpeg".into(),
        };
        let err = assemble_project(&dir, &opts).unwrap_err().to_string();
        assert!(err.contains("expected 2"), "erreur explicite: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn assemble_rejects_invalid_presentation_values() {
        for (tag, mutate) in [("fps", 0u8), ("offset", 1u8), ("light", 2u8)] {
            let dir = tiny_rendered_project(tag);
            let mut m = crate::video::Manifest::load(&dir.join("manifest.toml")).unwrap();
            match mutate {
                0 => m.video.fps = 0,
                1 => m.color.palette_offset = f64::NAN,
                2 => m.lighting.alpha = f64::INFINITY,
                _ => unreachable!(),
            }
            m.save(&dir.join("manifest.toml")).unwrap();
            let frames = dir.join("frames");
            let opts = AssembleOptions {
                output: None,
                frames_dir: Some(frames.clone()),
                ffmpeg: "ffmpeg".into(),
            };
            assert!(
                assemble_project(&dir, &opts).is_err(),
                "devait refuser {tag}"
            );
            assert!(!frames.exists(), "aucun sink créé pour {tag}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Timeline spline : durée = dernier nœud ; une spline PLATE donne la
    /// même durée que la constante équivalente (chemin exact partagé).
    #[test]
    fn timeline_spline_duration_and_flat_equivalence() {
        let sp = Dynamic::parse("0/1,3/1").unwrap(); // plate → constante 1.0
        let flat = timeline(3, 30, &sp).unwrap();
        let cst = timeline(3, 30, &Dynamic::parse("1.0").unwrap()).unwrap();
        assert_eq!(flat, cst, "spline plate == constante, bit-identique");

        // Spline non plate : durée du dernier nœud, clamp [0, n].
        let wob = Dynamic::parse("0/2,1/2,2/0.5,4/0.5").unwrap();
        let pos = timeline(3, 10, &wob).unwrap();
        assert_eq!(pos.len(), 41); // 4 s à 10 fps + initiale
        assert!(pos.iter().all(|&p| (0.0..=3.0).contains(&p)));
        assert!(
            pos.windows(2).all(|w| w[1] >= w[0]),
            "vélocité > 0 ⇒ monotone"
        );
    }

    /// Petit projet réel rendu (2 segments, 16×12, 5 fps → 11 frames).
    fn tiny_rendered_project(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fractall_asm_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut m = crate::video::Manifest::default();
        m.image.width = 16;
        m.image.height = 12;
        m.fractal.iterations = 80;
        m.location.zoom = "4".into();
        m.video.keyframes = crate::video::keyframe_count("4").unwrap();
        m.video.fps = 5;
        m.save(&dir.join("manifest.toml")).unwrap();
        crate::video::render_project(&dir).unwrap();
        dir
    }

    /// Verrou hooks (G12 jalon 6) : `progress` est appelé pour CHAQUE frame,
    /// indices 0-based contigus, total cohérent avec les stats.
    #[test]
    fn assemble_with_progress_reports_every_frame() {
        let dir = tiny_rendered_project("progress");
        let frames = dir.join("frames");
        let opts = AssembleOptions {
            output: None,
            frames_dir: Some(frames),
            ffmpeg: "ffmpeg".into(),
        };
        let mut events: Vec<AssembleFrameEvent> = Vec::new();
        let outcome = assemble_project_with_progress(
            &dir,
            &opts,
            &Arc::new(AtomicBool::new(false)),
            &mut |ev| events.push(ev),
        )
        .unwrap();
        let AssembleOutcome::Complete(stats) = outcome else {
            panic!("Complete attendu");
        };
        assert_eq!(events.len(), stats.frames);
        assert!(events
            .iter()
            .enumerate()
            .all(|(i, e)| e.frame == i && e.total == stats.frames));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Verrou annulation : cancel après la 3e frame → Cancelled{3}, les 3 PNG
    /// écrits restent, la suite n'existe pas, pas de panic.
    #[test]
    fn assemble_with_progress_cancel_stops_cleanly() {
        let dir = tiny_rendered_project("cancel");
        let frames = dir.join("frames");
        let opts = AssembleOptions {
            output: None,
            frames_dir: Some(frames.clone()),
            ffmpeg: "ffmpeg".into(),
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let trigger = cancel.clone();
        let mut count = 0usize;
        let outcome = assemble_project_with_progress(&dir, &opts, &cancel, &mut |_| {
            count += 1;
            if count == 3 {
                trigger.store(true, Ordering::Relaxed);
            }
        })
        .unwrap();
        let AssembleOutcome::Cancelled { frames_written } = outcome else {
            panic!("Cancelled attendu");
        };
        assert_eq!(frames_written, 3);
        for f in 0..3 {
            assert!(
                frames.join(format!("frame_{f:06}.png")).exists(),
                "frame {f}"
            );
        }
        assert!(!frames.join("frame_000003.png").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
