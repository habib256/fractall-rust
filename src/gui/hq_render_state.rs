use crate::fractal::FractalParams;

/// Params du rendu haute résolution : dimensions cibles, span ajusté au ratio
/// d'aspect demandé, et **invariant mode → canaux** posé ici comme sur toute
/// autre frontière de rendu (`render::ensure_required_channels`).
///
/// Fonction PURE, donc verrouillable : avant extraction, l'export HQ clonait
/// les params de la fenêtre sans la règle des canaux, si bien qu'un export 4K
/// en mode Distance/OrbitTraps partait sans son canal et mourait sur la
/// colorisation vérifiée — la règle n'existait que sur le clone du rendu
/// fenêtre.
pub fn hq_render_params(
    params: &FractalParams,
    render_width: u32,
    render_height: u32,
) -> FractalParams {
    let mut out = params.clone();
    crate::render::ensure_required_channels(&mut out);
    // Keep the decimal spans consumed by the deep renderer and PNG metadata
    // in sync even when both spans underflow to zero in f64.
    let mut view = crate::fractal::ViewHp::from_params(params);
    view.resize(render_width, render_height);
    view.write_to_params(&mut out);
    // Resizing changes only spans. Keep source decimal centers verbatim,
    // including digits beyond the precision needed by the wider view.
    if params.center_x_hp.is_some() {
        out.center_x_hp.clone_from(&params.center_x_hp);
    }
    if params.center_y_hp.is_some() {
        out.center_y_hp.clone_from(&params.center_y_hp);
    }
    out
}

/// Render only full-resolution samples. Export has no preview consumer.
/// A progress callback avoids allocating a copy of every tile.
pub fn export_png(
    mut params: FractalParams,
    samples: u32,
    path: &std::path::Path,
    cancel: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    progress: impl Fn(f32) + Sync,
) -> Result<(), String> {
    use crate::fractal::density::{is_density, DensitySession};
    use crate::io::png::{colorize_output, save_png_rgb_with_metadata_aa, AaAccumulator};
    use crate::render::{density_needs_mpc, render_request, tiles::TileOpts, RenderRequest};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let check = || {
        if cancel.load(Ordering::Relaxed) {
            Err("Render cancelled".to_owned())
        } else {
            Ok(())
        }
    };
    check()?;
    let density = is_density(params.fractal_type);
    let samples = if density { 1 } else { samples.max(1) };
    let rgb = if density {
        let mut session = DensitySession::new(&params, density_needs_mpc(&params))?;
        let budget = session.initial_budget();
        session.accumulate_with_progress(budget, None, cancel, |s| {
            progress(0.9 * s.output.counters.proposals as f32 / budget as f32);
            Ok(())
        })?;
        check()?;
        params = session.image_params();
        session.output.colorize(&params)?
    } else {
        let pixels = params.width as usize * params.height as usize;
        let mut cache = None;
        let mut pass = params.clone();
        let mut average = (samples > 1).then(|| AaAccumulator::new(&params, true));
        let mut single = None;
        for index in 0..samples {
            check()?;
            if samples > 1 {
                pass.sampling.aa_jitter = Some((u64::from(index), params.sampling.jitter_scale));
            }
            let completed = AtomicUsize::new(0);
            let report = |count| {
                let before = completed.fetch_add(count, Ordering::Relaxed);
                let after = before + count;
                // Throttle notifications to at most 100 per full-frame pass.
                if before * 100 / pixels != after * 100 / pixels {
                    let fraction = after as f32 / pixels as f32;
                    progress(0.92 * (index as f32 + 0.95 * fraction) / samples as f32);
                }
            };
            let tiles = TileOpts {
                priority: (0.5, 0.5),
                progress: Some(&report),
                sink: None,
            };
            let request = RenderRequest::new(&pass, cancel)
                .with_compact_orbits()
                .with_tiles(&tiles);
            let out = render_request(request, &mut cache).ok_or_else(|| {
                if cancel.load(Ordering::Relaxed) {
                    "Render cancelled"
                } else {
                    "Could not render this view"
                }
            })?;
            check()?;
            if let Some(accum) = &mut average {
                accum.add(&pass, &out)?;
            } else {
                single = Some(colorize_output(&pass, &out)?);
            }
            progress(0.92 * (index + 1) as f32 / samples as f32);
        }
        check()?;
        match average {
            Some(accum) => accum.average(),
            None => single.ok_or("Missing rendered image")?,
        }
    };
    check()?;
    progress(0.95);
    check()?;
    let (cx, cy, sx, sy) = crate::fractal::ViewHp::from_params(&params).decimal_parts();
    save_png_rgb_with_metadata_aa(
        &params,
        &rgb,
        path,
        params.center_x_hp.as_deref().unwrap_or(&cx),
        params.center_y_hp.as_deref().unwrap_or(&cy),
        params.span_x_hp.as_deref().unwrap_or(&sx),
        params.span_y_hp.as_deref().unwrap_or(&sy),
        samples,
    )
    .map_err(|e| format!("Error saving PNG: {e}"))
}

/// Événement produit par le worker de rendu haute qualité.
pub enum HqRenderEvent {
    Progress(f32),
    Done(String),
    Error(String),
}

#[derive(Debug, PartialEq, Eq)]
pub enum HqRenderResult {
    Saved(String),
    Error(String),
}

/// Cycle de vie du rendu haute qualité, indépendant d'egui et du canal worker.
#[derive(Debug, Default)]
pub struct HqRenderState {
    running: bool,
    progress: f32,
    result: Option<HqRenderResult>,
}

impl HqRenderState {
    pub fn begin(&mut self) {
        self.running = true;
        self.progress = 0.0;
        self.result = None;
    }

    pub fn apply(&mut self, event: HqRenderEvent) {
        if !self.running {
            return;
        }
        match event {
            HqRenderEvent::Progress(progress) => {
                self.progress = self.progress.max(progress.clamp(0.0, 1.0));
            }
            HqRenderEvent::Done(filename) => {
                self.running = false;
                self.progress = 1.0;
                self.result = Some(HqRenderResult::Saved(filename));
            }
            HqRenderEvent::Error(error) => {
                self.running = false;
                self.result = Some(HqRenderResult::Error(error));
            }
        }
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn is_running(&self) -> bool {
        self.running
    }

    pub fn progress(&self) -> f32 {
        self.progress
    }

    pub fn result(&self) -> Option<&HqRenderResult> {
        self.result.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn begin_resets_previous_terminal_state() {
        let mut state = HqRenderState::default();
        state.begin();
        state.apply(HqRenderEvent::Error("disk full".into()));
        state.begin();

        assert!(state.is_running());
        assert_eq!(state.progress(), 0.0);
        assert_eq!(state.result(), None);
    }

    #[test]
    fn progress_is_clamped_and_monotone() {
        let mut state = HqRenderState::default();
        state.begin();
        state.apply(HqRenderEvent::Progress(0.8));
        state.apply(HqRenderEvent::Progress(0.2));
        assert_eq!(state.progress(), 0.8);

        state.apply(HqRenderEvent::Progress(2.0));
        assert_eq!(state.progress(), 1.0);
    }

    #[test]
    fn terminal_result_rejects_late_worker_events() {
        let mut state = HqRenderState::default();
        state.begin();
        state.apply(HqRenderEvent::Done("image.png".into()));
        state.apply(HqRenderEvent::Error("late error".into()));
        state.apply(HqRenderEvent::Progress(0.1));

        assert!(!state.is_running());
        assert_eq!(state.progress(), 1.0);
        assert_eq!(
            state.result(),
            Some(&HqRenderResult::Saved("image.png".into()))
        );
    }
}

#[cfg(test)]
mod hq_params_tests {
    use super::hq_render_params;
    use crate::fractal::{default_params_for_type, FractalType, OutColoringMode};
    use crate::render::required_channels;

    /// Tout mode de coloriage qui consomme un canal repart de l'export HQ avec
    /// ce canal PRODUIT : sinon la colorisation vérifiée refuse l'image et le
    /// rendu 4K échoue.
    #[test]
    fn hq_params_satisfy_required_channels_for_every_mode() {
        for mode in OutColoringMode::all() {
            let mut p = default_params_for_type(FractalType::Mandelbrot, 800, 600);
            p.color.out_coloring_mode = *mode;
            p.channels.enable_distance_estimation = false;
            p.channels.enable_orbit_traps = false;

            let hq = hq_render_params(&p, 3840, 2160);
            let req = required_channels(&hq);
            assert!(
                !req.distances || hq.channels.enable_distance_estimation,
                "{mode:?} : canal distances manquant"
            );
            assert!(
                !req.orbits || hq.channels.enable_orbit_traps,
                "{mode:?} : canal orbits manquant"
            );
        }
    }

    #[test]
    fn hq_preserves_deep_center_and_widens_decimal_spans() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 800, 600);
        p.span_x = 0.0;
        p.span_y = 0.0;
        p.span_x_hp = Some("4e-500".into());
        p.span_y_hp = Some("3e-500".into());
        p.center_x_hp = Some("-0.74364388703715870475219150611477".into());
        let original = crate::fractal::ViewHp::from_params(&p);
        for (w, h) in [(3840, 2160), (1080, 1920)] {
            let out = hq_render_params(&p, w, h);
            let restored = crate::fractal::ViewHp::from_params(&out);
            let ratio = rug::Float::with_val(100, restored.span_x() / restored.span_y());
            assert!((ratio.to_f64() - w as f64 / h as f64).abs() < 1e-14);
            assert!(restored.span_x() >= original.span_x());
            assert!(restored.span_y() >= original.span_y());
            assert_eq!(out.center_x_hp, p.center_x_hp);
        }
    }

    /// Le ratio d'aspect cible est atteint et l'axe conservé n'est jamais
    /// rétréci (pas de recadrage vs la fenêtre).
    #[test]
    fn hq_params_match_target_aspect_without_cropping() {
        let mut p = default_params_for_type(FractalType::Mandelbrot, 800, 600);
        p.span_x = 4.0;
        p.span_y = 3.0;

        let wide = hq_render_params(&p, 3840, 2160);
        assert_eq!((wide.width, wide.height), (3840, 2160));
        let aspect = wide.span_x / wide.span_y;
        assert!(
            (aspect - 3840.0 / 2160.0).abs() < 1e-12,
            "aspect = {aspect}"
        );
        assert!(wide.span_x >= p.span_x - 1e-12 && wide.span_y >= p.span_y - 1e-12);

        let tall = hq_render_params(&p, 1080, 1920);
        let aspect = tall.span_x / tall.span_y;
        assert!(
            (aspect - 1080.0 / 1920.0).abs() < 1e-12,
            "aspect = {aspect}"
        );
        assert!(tall.span_x >= p.span_x - 1e-12 && tall.span_y >= p.span_y - 1e-12);
    }
}
