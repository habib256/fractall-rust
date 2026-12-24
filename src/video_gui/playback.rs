//! Frame-indexed transport. A slow preview never queues the rest of the film.
use super::VideoStudioApp;
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Playback {
    pub frame: usize,
    pub waiting: bool,
    pub complete: bool,
    pub palette: (bool, u64),
    pub next: Option<Instant>,
}

impl Playback {
    fn tick(&mut self, now: Instant, last: usize, interval: Duration) -> Option<usize> {
        let due = self.next?;
        if self.waiting || now < due {
            return None;
        }
        if self.frame >= last {
            self.next = None;
            return None;
        }
        self.next = Some(now + interval);
        Some(self.frame + 1)
    }
}

/// Fit the video in the panel. Scrubbing must preserve the project aspect
/// even if the live fractal view has different proportions.
pub(super) fn fit(panel: (u32, u32), source: (u32, u32)) -> (u32, u32) {
    let (w, h) = (source.0.max(1) as f64, source.1.max(1) as f64);
    let scale = (panel.0.max(1) as f64 / w).min(panel.1.max(1) as f64 / h);
    (
        (w * scale).round().max(1.0) as u32,
        (h * scale).round().max(1.0) as u32,
    )
}

impl VideoStudioApp {
    pub(super) fn close_scrub(&mut self) {
        self.scrub.close();
        self.playback = Playback::default();
        self.scrub_texture = None;
        self.scrub_tx = None;
        self.scrub_rx = None;
    }

    pub(super) fn playback_fps(&self) -> u32 {
        if self.preview_saved {
            if let Some(m) = &self.project_manifest {
                return m.video.fps;
            }
        }
        self.settings.fps.clamp(1, 120)
    }

    pub(super) fn playback_offset(&self, last: usize, fps: f64) -> Option<String> {
        (last > 0 && self.settings.palette_scroll && self.settings.palette_cycles != 0.0).then(
            || super::job::palette_scroll_spline(last as f64 / fps, self.settings.palette_cycles),
        )
    }

    pub(super) fn playback_manifest(&self) -> Option<crate::video::Manifest> {
        let mut m = self.project_manifest.clone()?;
        if self.preview_saved {
            return Some(m);
        }
        let (_, positions) = self.scrub_positions.as_ref()?;
        m.video.fps = self.settings.fps.clamp(1, 120);
        m.video.velocity = super::job::compiled_velocity(&self.settings, m.video.keyframes);
        m.color.palette = self.palette;
        m.color.color_repeat = self.color_repeat.max(1);
        m.color.color_space = self.color_space;
        m.color.outcoloring = self.current_outcoloring().to_string();
        m.color.palette_offset = 0.0;
        m.dynamics.palette_offset = self.playback_offset(positions.len() - 1, m.video.fps as f64);
        m.lighting.enable = self.settings.lighting;
        m.lighting.beta = self.settings.lighting_beta;
        Some(m)
    }

    fn save_current_frame(&mut self) {
        use crate::video::assemble::{export_manifest_frame, FrameSelection};
        let Some(m) = self.playback_manifest() else {
            return;
        };
        let Some(dir) = self.probed_dir.as_ref().map(std::path::PathBuf::from) else {
            return;
        };
        let frame = self.playback.frame;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = dir.join(format!("snapshot_{frame:06}_{stamp}.png"));
        self.status = format!(
            "Saving frame {frame} at {} × {}…",
            m.image.width, m.image.height
        );
        self.frame_export = Some(std::thread::spawn(move || {
            export_manifest_frame(&dir, &m, FrameSelection::Index(frame), &path)
                .map(|_| path)
                .map_err(|e| e.to_string())
        }));
    }

    pub(super) fn poll_frame_export(&mut self, ctx: &egui::Context) {
        let Some(job) = &self.frame_export else {
            return;
        };
        if !job.is_finished() {
            ctx.request_repaint_after(Duration::from_millis(80));
            return;
        }
        self.status = match self.frame_export.take().unwrap().join() {
            Ok(Ok(path)) => format!("Frame saved to {}", path.display()),
            Ok(Err(message)) => format!("Could not save frame. {message}"),
            Err(_) => "Frame export failed".into(),
        };
    }

    pub(super) fn playback_controls(&mut self, ui: &mut egui::Ui) {
        let Some((_, positions)) = &self.scrub_positions else {
            return;
        };
        let last = positions.len().saturating_sub(1);
        let mut frame = self.playback.frame.min(last);
        let now = Instant::now();
        let interval = Duration::from_secs_f64(1.0 / self.playback_fps().max(1) as f64);
        let playing = self.playback.next.is_some();
        let mut toggle = false;
        let mut seek = false;
        let mut close = false;
        let mut save = false;
        let mut saved = self.preview_saved;
        if self.scrub.active() && !ui.ctx().egui_wants_keyboard_input() {
            ui.input(|input| {
                toggle = input.key_pressed(egui::Key::Space);
                close = input.key_pressed(egui::Key::Escape);
                if input.key_pressed(egui::Key::ArrowLeft) {
                    frame = frame.saturating_sub(1);
                    seek = true;
                }
                if input.key_pressed(egui::Key::ArrowRight) {
                    frame = (frame + 1).min(last);
                    seek = true;
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            toggle |= ui
                .button(if playing { "Pause" } else { "Play" })
                .on_hover_text("Space during preview")
                .clicked();
            if ui
                .add_enabled(frame > 0, egui::Button::new("◀"))
                .on_hover_text("Previous frame (Left)")
                .clicked()
            {
                frame -= 1;
                seek = true;
            }
            if ui
                .add_enabled(frame < last, egui::Button::new("▶"))
                .on_hover_text("Next frame (Right)")
                .clicked()
            {
                frame += 1;
                seek = true;
            }
            seek |= ui
                .add(egui::Slider::new(&mut frame, 0..=last).text(format!("/ {last}")))
                .changed();
            if self.scrub.active() {
                save = ui
                    .add_enabled(
                        self.playback.complete && self.frame_export.is_none() && !self.job_running,
                        egui::Button::new("Save PNG"),
                    )
                    .on_hover_text("Save this frame at project resolution in the project folder")
                    .clicked();
                close |= ui.button("Back to view").on_hover_text("Escape").clicked();
            }
            ui.checkbox(&mut saved, "Preview saved settings")
                .on_hover_text("Use the project's timing, colors and lighting for preview and Save PNG. Leave the editor unchanged.");
            if self.playback.waiting {
                ui.spinner();
            }
        });
        if saved != self.preview_saved {
            self.preview_saved = saved;
            self.playback.next = None;
            self.refresh_scrub_positions();
            if self.scrub_positions.is_none() {
                self.preview_saved = false;
                self.status =
                    "Cannot preview the saved timeline. Check the project settings.".into();
            }
            ui.ctx().request_repaint();
            return;
        }
        if save {
            self.playback.next = None;
            self.save_current_frame();
            ui.ctx().request_repaint();
            return;
        }
        if close {
            self.close_scrub();
            return;
        }
        if seek {
            self.playback.next = None;
            self.request_frame(frame);
        } else if toggle {
            if playing {
                self.playback.next = None;
            } else {
                if frame == last {
                    frame = 0;
                }
                self.playback.next = Some(now + interval);
                self.request_frame(frame);
            }
        } else if let Some(frame) = self.playback.tick(now, last, interval) {
            self.request_frame(frame);
        }
        if self.playback.waiting {
            ui.ctx().request_repaint_after(Duration::from_millis(12));
        } else if let Some(next) = self.playback.next {
            ui.ctx()
                .request_repaint_after(next.saturating_duration_since(now));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slow_playback_waits_for_each_frame_and_stops_at_end() {
        let t = Instant::now();
        let dt = Duration::from_millis(40);
        let mut player = Playback {
            frame: 2,
            next: Some(t + dt),
            waiting: false,
            ..Default::default()
        };
        assert_eq!(player.tick(t, 3, dt), None);
        player.waiting = true;
        assert_eq!(player.tick(t + dt * 4, 3, dt), None);
        player.waiting = false;
        assert_eq!(player.tick(t + dt * 4, 3, dt), Some(3));
        player.frame = 3;
        assert_eq!(player.tick(t + dt * 5, 3, dt), None);
        assert!(player.next.is_none());
    }
    #[test]
    fn fit_preserves_wide_and_portrait_video() {
        assert_eq!(fit((800, 800), (1920, 1080)), (800, 450));
        assert_eq!(fit((800, 800), (1080, 1920)), (450, 800));
        assert_eq!(fit((10, 5), (1000, 1)), (10, 1));
    }

    #[test]
    fn studio_saves_selected_frame_at_project_resolution_with_live_palette() {
        use crate::video::{self, assemble, Manifest};
        let ctx = egui::Context::default();
        let mut app = VideoStudioApp::new(&eframe::CreationContext::_new_kittest(ctx.clone()));
        let path = std::env::temp_dir().join(format!("fractall-player-{}", std::process::id()));
        let mut m = Manifest::default();
        m.location.zoom = "3".into();
        m.image.width = 64;
        m.image.height = 32;
        m.fractal.iterations = 70;
        m.video.fps = 12;
        m.video.velocity = "0.5".into();
        m.dynamics.palette_offset = Some("0/0,3/0.8".into());
        let m = video::plan_from_manifest(&m, &path).unwrap();
        video::render_project(&path).unwrap();
        app.panel_size = (32, 32);
        app.probed_dir = Some(path.to_string_lossy().into_owned());
        app.project_manifest = Some(m);
        app.settings.fps = 10;
        app.settings.palette_scroll = true;
        app.settings.palette_cycles = 1.25;
        app.settings.lighting = true;
        app.palette = 10;
        app.refresh_scrub_positions();
        app.start_scrub(2.0);
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.playback.waiting {
            assert!(Instant::now() < deadline);
            app.drain_scrub_replies(&ctx);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(app.playback.complete);
        assert_eq!(app.playback.frame, 16);
        assert_eq!(app.scrub_texture.as_ref().unwrap().size(), [32, 16]);
        let edited = app.playback_manifest().unwrap();
        let original = std::fs::read(path.join("manifest.toml")).unwrap();
        app.save_current_frame();
        let output = app.frame_export.take().unwrap().join().unwrap().unwrap();
        assert_eq!(image::image_dimensions(&output).unwrap(), (64, 32));
        assert_eq!(std::fs::read(path.join("manifest.toml")).unwrap(), original);
        app.preview_saved = true;
        app.refresh_scrub_positions();
        app.start_scrub(2.0);
        assert_eq!(app.playback.frame, 39);
        assert_eq!(app.playback_fps(), 12);
        assert_eq!(app.settings.fps, 10);
        app.save_current_frame();
        let saved = app.frame_export.take().unwrap().join().unwrap().unwrap();
        let expected = path.join("saved.png");
        assemble::export_frame(&path, assemble::FrameSelection::Last, &expected).unwrap();
        assert_eq!(
            std::fs::read(saved).unwrap(),
            std::fs::read(expected).unwrap()
        );
        edited.save(&path.join("manifest.toml")).unwrap();
        let reference = path.join("reference.png");
        assemble::export_frame(&path, assemble::FrameSelection::Last, &reference).unwrap();
        assert_eq!(
            std::fs::read(output).unwrap(),
            std::fs::read(reference).unwrap()
        );
        app.close_scrub();
        assert!(!app.scrub.active());
        assert!(app.scrub_texture.is_none() && app.scrub_tx.is_none());
        std::fs::remove_dir_all(&path).unwrap();
    }
}
