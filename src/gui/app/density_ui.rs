use super::*;
use crate::fractal::density::{is_density, DensitySession};

impl FractallApp {
    pub(super) fn start_density(&mut self, resume: bool) {
        self.aa_recolor_due = None;
        self.xaos.begin_render();
        self.is_preview = false;
        self.render_cancel.store(true, Ordering::Relaxed);
        self.render_receiver = None;
        self.texture_ready_receiver = None;
        self.texture_ready_sender = None;
        self.render_thread.take();
        self.recolor_version.issue();
        self.rendering = false;
        self.density_color_pending = false;
        self.density_error.clear();
        let session = if resume {
            match &self.density_session {
                Some(s) => {
                    let mut resumed = (**s).clone();
                    resumed.params.density.budget = self.params.density.budget;
                    resumed
                }
                None => return,
            }
        } else {
            self.density_references = Default::default();
            let channels = if self.params.fractal_type == FractalType::Nebulabrot {
                3
            } else {
                1
            };
            if self
                .params
                .density_presentation
                .locked_reference
                .as_ref()
                .is_some_and(|r| r.len() != channels)
            {
                self.params.density_presentation.locked_reference = None;
            }
            let previous = self.density_session.take();
            match DensitySession::new(&self.params, crate::render::density_needs_mpc(&self.params))
            {
                Ok(mut s) => {
                    if let Some(old) = previous {
                        s.seed_from(&old);
                    }
                    self.density_target =
                        if self.density_seconds > 0.0 && self.params.density.budget == 0 {
                            u64::MAX
                        } else {
                            s.initial_budget()
                        };
                    s
                }
                Err(e) => {
                    self.density_error = e;
                    return;
                }
            }
        };
        self.render_cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.render_cancel.clone();
        self.rendering_params = self.params.clone();
        self.rendering_view = Some(self.current_view_snapshot());
        self.render_start_time = Some(Instant::now());
        self.rendering = true;
        self.render_progress.begin(1, 1);
        self.rendering_divisor = 1;
        self.last_render_device_label=Some(if session.use_mpc {
            format!("CPU MPC {}b",crate::fractal::perturbation::compute_perturbation_precision_bits(&session.params).max(session.params.engine.precision_bits).max(64))
        } else {"CPU f64".into()});
        self.last_render_method_label=Some(if session.metropolis {"Metropolis"} else {"Uniform"}.into());
        self.pending_final_pass=None;self.last_final_pass=None;
        let (sender, receiver) = mpsc::channel();
        self.render_receiver = Some(receiver);
        // At most one preview waits in the UI queue. Completion never blocks.
        self.density_preview_pending = Default::default();
        let pending = self.density_preview_pending.clone();
        let target = self.density_target;
        let seconds = self.density_seconds;
        self.render_thread = Some(thread::spawn(move || {
            let mut session = session;
            let started = Instant::now();
            let mut preview = Instant::now();
            let mut error = None;
            while session.output.counters.proposals < target {
                if seconds > 0.0 && started.elapsed().as_secs_f64() >= seconds {
                    break;
                }
                match session.advance(target - session.output.counters.proposals, &cancel) {
                    Ok(true) => {}
                    Ok(false) => break,
                    Err(e) => {
                        error = Some(e);
                        break;
                    }
                }
                if session.output.counters.proposals < target
                    && preview.elapsed() >= Duration::from_millis(200)
                    && !pending.swap(true, Ordering::Relaxed)
                {
                    if sender
                        .send(RenderMessage::Density {
                            session: Arc::new(session.clone()),
                            done: false,
                            error: None,
                        })
                        .is_err()
                    {
                        return;
                    }
                    preview = Instant::now();
                }
            }
            let _ = sender.send(RenderMessage::Density {
                session: Arc::new(session),
                done: true,
                error,
            });
        }));
    }
    pub(super) fn recolor_density(&mut self, ctx: &Context) {
        let Some(session) = self.density_session.clone() else {
            return;
        };
        // While a frame is being colored, retain only the latest requested
        // settings and snapshot on the UI thread.
        if self.density_color_worker.upgrade().is_some() {
            self.density_color_pending = true;
            return;
        }
        self.density_color_pending = false;
        let worker = Arc::new(());
        self.density_color_worker = Arc::downgrade(&worker);
        let mut params = session.image_params();
        params.color = self.params.color.clone();
        params.density_presentation = self.params.density_presentation.clone();
        let references = self.density_references.clone();
        let final_frame = !self.rendering;
        let version = self.recolor_version.issue();
        let tx = self.recolor_sender.clone();
        let ctx = ctx.clone();
        thread::spawn(move || {
            let mut color_params = params.clone();
            if color_params.density_presentation.locked_reference.is_none() {
                let exact = session.output.references();
                let mut refs = references.lock().unwrap();
                if final_frame || refs.len() != exact.len() {
                    *refs = exact;
                } else {
                    for (old, new) in refs.iter_mut().zip(exact) {
                        *old = 0.8 * *old + 0.2 * new;
                    }
                }
                color_params.density_presentation.locked_reference = Some(refs.clone());
            }
            if let Ok(display_buffer) = session.output.colorize(&color_params) {
                let _ = tx.send(RecolorReadyMessage {
                    params,
                    display_buffer,
                    version,
                    preview: false,
                });
            }
            drop(worker);
            ctx.request_repaint();
        });
    }

    fn save_density_snapshot(&mut self) {
        let Some(snapshot) = self.density_session.clone() else {
            return;
        };
        if self.density_save.is_some() {
            return;
        }
        let path = std::path::PathBuf::from(&self.density_path);
        let target = (self.density_target != u64::MAX
            && self.density_target > snapshot.output.counters.proposals)
            .then_some(self.density_target);
        let mut params = snapshot.params.clone();
        params.density.budget = self.params.density.budget;
        params.color = self.params.color.clone();
        params.density_presentation = self.params.density_presentation.clone();
        self.density_error.clear();
        self.density_save = Some(thread::spawn(move || {
            crate::io::fdensity::save_snapshot(&path, &snapshot, &params, target)
                .map_err(|e| format!("Cannot save {}: {e}", path.display()))
        }));
    }

    pub(super) fn finish_density_save(&mut self) {
        let Some(job) = self.density_save.take() else {
            return;
        };
        match job
            .join()
            .unwrap_or_else(|_| Err("Checkpoint worker stopped".into()))
        {
            Ok(()) => self.clipboard_feedback = Some(("Calculation saved", Instant::now())),
            Err(error) => {
                eprintln!("{error}");
                self.density_error = error;
            }
        }
    }

    pub(super) fn open_density(&mut self, path: &std::path::Path, ctx: &Context) {
        self.aa_recolor_due = None;
        let session = match crate::io::fdensity::load(path) {
            Ok(session) => session,
            Err(e) => {
                self.density_error = format!("Cannot open {}: {e}", path.display());
                return;
            }
        };
        self.xaos.begin_render();
        self.is_preview = false;
        self.render_cancel.store(true, Ordering::Relaxed);
        self.render_receiver = None;
        self.render_thread.take();
        self.rendering = false;
        self.texture_ready_receiver = None;
        self.texture_ready_sender = None;
        self.recolor_version.issue();
        self.density_keep_resolution = true;
        self.density_seconds = 0.0;
        self.last_render_time = None;
        self.last_render_device_label = None;
        self.last_render_method_label = None;
        self.density_path = path.to_string_lossy().into_owned();
        self.params = session.params.clone();
        self.view = crate::fractal::ViewHp::from_params(&self.params);
        self.rendering_params = self.params.clone();
        self.sync_ui_from_params();
        self.iter_auto = false;
        self.on_new_scene();
        self.orbit_cache = None;
        self.iterations = Default::default();
        self.zs = Default::default();
        self.distances = Default::default();
        self.orbits = Default::default();
        self.density_target = session
            .resume_target
            .unwrap_or_else(|| session.initial_budget())
            .max(session.output.counters.proposals);
        self.density_references = Default::default();
        self.density_session = Some(Arc::new(session));
        self.render_progress.begin(1, 1);
        self.render_progress.pass_ready(0);
        self.rendering_view = Some(self.current_view_snapshot());
        self.recolor_density(ctx);
        self.density_error.clear();
    }

    pub(super) fn density_controls(&mut self, ui: &mut egui::Ui, ctx: &Context) {
        if !is_density(self.params.fractal_type) {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(self.rendering, egui::Button::new("Pause"))
                .clicked()
            {
                self.render_cancel.store(true, Ordering::Relaxed);
            }
            if ui
                .add_enabled(
                    !self.rendering
                        && self
                            .density_session
                            .as_ref()
                            .is_some_and(|s| s.output.counters.proposals < self.density_target),
                    egui::Button::new("Resume"),
                )
                .clicked()
            {
                self.start_density(true);
            }
            if ui
                .add_enabled(
                    !self.rendering && self.density_session.is_some(),
                    egui::Button::new("Refine"),
                )
                .clicked()
            {
                if let Some(s) = &self.density_session {
                    self.density_target = s.output.counters.proposals.saturating_add(
                        if self.params.density.budget == 0 {
                            s.default_budget()
                        } else {
                            self.params.density.budget
                        },
                    );
                }
                self.start_density(true);
            }
            ui.checkbox(
                &mut self.density_keep_resolution,
                "Keep calculation resolution",
            );
            ui.label("Proposals (0 = auto)");
            ui.add(egui::DragValue::new(&mut self.params.density.budget).range(0..=u64::MAX));
            ui.label("Seconds (0 = unlimited)");
            ui.add(egui::DragValue::new(&mut self.density_seconds).range(0.0..=86400.0));
            ui.text_edit_singleline(&mut self.density_path);
            if ui
                .add_enabled(
                    self.density_session.is_some() && self.density_save.is_none(),
                    egui::Button::new(if self.density_save.is_some() {
                        "Saving…"
                    } else {
                        "Save calculation"
                    }),
                )
                .clicked()
            {
                self.save_density_snapshot();
            }
            if ui
                .add_enabled(
                    self.density_save.is_none(),
                    egui::Button::new("Open calculation"),
                )
                .clicked()
            {
                let path = std::path::PathBuf::from(&self.density_path);
                self.open_density(&path, ctx);
            }
        });
        ui.horizontal_wrapped(|ui| {
            let old = self.params.density_presentation.clone();
            ui.add(
                egui::Slider::new(&mut self.params.density_presentation.exposure, -10.0..=10.0)
                    .text("Exposure"),
            );
            ui.add(
                egui::Slider::new(&mut self.params.density_presentation.gamma, 0.1..=4.0)
                    .text("Gamma"),
            );
            ui.checkbox(
                &mut self.params.density_presentation.logarithmic,
                "Log compression",
            );
            ui.checkbox(
                &mut self.params.density_presentation.common_exposure,
                "Common RGB exposure",
            );
            let mut locked = self.params.density_presentation.locked_reference.is_some();
            if ui.checkbox(&mut locked, "Lock exposure").changed() {
                self.params.density_presentation.locked_reference = if locked {
                    {
                        let references = self.density_references.lock().unwrap().clone();
                        (!references.is_empty()).then_some(references)
                    }
                } else {
                    None
                };
            }
            if old != self.params.density_presentation {
                self.recolor_density(ctx);
            }
        });
        ui.horizontal_wrapped(|ui| {
            let before = self.params.density.clone();
            ui.label("Seed");
            ui.add(egui::DragValue::new(&mut self.params.density.seed));
            match self.params.fractal_type {
                FractalType::Buddhabrot => {
                    ui.label("Minimum escape");
                    ui.add(egui::DragValue::new(
                        &mut self.params.density.minimum_escape,
                    ));
                }
                FractalType::Nebulabrot => {
                    for (label, value) in ["R", "G", "B"]
                        .into_iter()
                        .zip(&mut self.params.density.nebula_thresholds)
                    {
                        ui.label(label);
                        ui.add(egui::DragValue::new(value).range(1..=u32::MAX));
                    }
                }
                _ => {
                    ui.label("Ignored initial points");
                    ui.add(egui::DragValue::new(&mut self.params.density.transient));
                }
            }
            use crate::fractal::density_params::{DensityRegime, DepositFilter};
            egui::ComboBox::from_id_salt("density_filter")
                .selected_text(format!("{:?}", self.params.density.filter))
                .show_ui(ui, |ui| {
                    ui.selectable_value(
                        &mut self.params.density.filter,
                        DepositFilter::Point,
                        "Point deposit",
                    );
                    ui.selectable_value(
                        &mut self.params.density.filter,
                        DepositFilter::Bilinear,
                        "Bilinear deposit",
                    );
                });
            egui::ComboBox::from_id_salt("density_regime")
                .selected_text(format!("{:?}", self.params.density.regime))
                .show_ui(ui, |ui| {
                    for (value, label) in [
                        (DensityRegime::Auto, "Auto"),
                        (DensityRegime::Uniform, "Uniform"),
                        (DensityRegime::Metropolis, "Metropolis"),
                    ] {
                        ui.selectable_value(&mut self.params.density.regime, value, label);
                    }
                });
            if before != self.params.density {
                self.start_density(false);
            }
        });
        if let Some(s) = &self.density_session {
            let c = &s.output.counters;
            ui.label(format!(
                "Warmup: {} · Proposals: {} · Useful: {} · Acceptance: {:.1}% · Chains: {}",
                c.warmup,
                c.proposals,
                c.useful,
                100.0 * c.accepted as f64 / c.proposals.max(1) as f64,
                s.contributing_chains()
            ));
            ui.label(format!(
                "Independent-group spread: {} (indicator only)",
                s.group_stability()
                    .map_or_else(|| "insufficient samples".into(), |v| format!("{v:.3}"))
            ));
        }
        if !self.density_error.is_empty() {
            ui.colored_label(egui::Color32::RED, &self.density_error);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn app(ctx: &Context) -> FractallApp {
        let mut app = FractallApp::new(&eframe::CreationContext::_new_kittest(ctx.clone()));
        app.params = crate::fractal::default_params_for_type(FractalType::Buddhabrot, 16, 12);
        app.params.iteration_max = 80;
        app.params.density.budget = 2048;
        app.view = crate::fractal::ViewHp::from_params(&app.params);
        app
    }
    fn finish(app: &mut FractallApp, ctx: &Context) {
        app.render_thread.take().unwrap().join().unwrap();
        for _ in 0..100 {
            app.check_render_complete(ctx);
            if !app.rendering {
                return;
            }
        }
        panic!("density worker did not finish");
    }
    #[test]
    fn density_recolors_without_orbits_and_refines_the_same_calculation() {
        let ctx = Context::default();
        let mut app = app(&ctx);
        app.start_density(false);
        finish(&mut app, &ctx);
        let first = app.density_session.as_ref().unwrap().clone();
        app.params.density_presentation.exposure = -1.0;
        app.update_texture(&ctx);
        assert_eq!(app.density_session.as_ref().unwrap().output, first.output);
        app.density_target += 2048;
        app.start_density(true);
        finish(&mut app, &ctx);
        let refined = &app.density_session.as_ref().unwrap().output;
        assert_eq!(refined.counters.proposals, 4096);
        assert_eq!(app.export_params().density.budget, 4096);
        assert_eq!(refined.identity, first.output.identity);
        for (old, new) in first.output.channels[0].iter().zip(&refined.channels[0]) {
            assert!(new >= old);
        }
    }
    #[test]
    fn background_save_uses_the_snapshot_and_settings_at_click_time() {
        let ctx = Context::default();
        let mut app = app(&ctx);
        app.start_density(false);
        finish(&mut app, &ctx);
        let path = std::env::temp_dir().join(format!("gui-save-{}.fdensity", std::process::id()));
        app.density_path = path.to_string_lossy().into_owned();
        app.params.density_presentation.gamma = 2.0;
        app.density_target = 4096;
        app.save_density_snapshot();
        app.params.density_presentation.gamma = 1.5;
        app.density_session = None;
        app.finish_density_save();
        assert!(app.density_error.is_empty());
        let saved = crate::io::fdensity::load(&path).unwrap();
        assert_eq!(saved.params.density_presentation.gamma, 2.0);
        assert_eq!(saved.resume_target, Some(4096));
        assert_eq!(saved.output.counters.proposals, 2048);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn opening_a_partial_checkpoint_restores_target_and_preserves_state_on_error() {
        let ctx = Context::default();
        let mut app = app(&ctx);
        let path = std::env::temp_dir().join(format!("gui-open-{}.fdensity", std::process::id()));
        let mut session = DensitySession::new(&app.params, false).unwrap();
        session
            .accumulate(777, None, &Arc::new(AtomicBool::new(false)))
            .unwrap();
        session.resume_target = Some(3177);
        crate::io::fdensity::save(&path, &session).unwrap();
        app.open_density(&path, &ctx);
        assert!(app.density_keep_resolution);
        assert_eq!(app.density_target, 3177);
        assert_eq!(app.density_session.as_ref().unwrap().output, session.output);
        std::fs::write(&path, b"incomplete").unwrap();
        app.open_density(&path, &ctx);
        assert!(!app.density_error.is_empty());
        assert_eq!(app.density_session.as_ref().unwrap().output, session.output);
        app.start_density(true);
        finish(&mut app, &ctx);
        assert_eq!(
            app.density_session
                .as_ref()
                .unwrap()
                .output
                .counters
                .proposals,
            3177
        );
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn checkpoint_resolution_lock_prevents_implicit_restart() {
        let ctx=Context::default();let mut app=app(&ctx);
        app.start_density(false);finish(&mut app,&ctx);
        let before=app.density_session.as_ref().unwrap().output.clone();
        app.density_keep_resolution=true;app.apply_resize(640,480);
        assert_eq!((app.params.width,app.params.height),(16,12));
        assert!(!app.rendering);assert_eq!(app.density_session.as_ref().unwrap().output,before);
    }

    #[test]
    #[ignore="GUI snapshot latency measurement; run explicitly without competing jobs"]
    fn density_preview_latency() {
        let ctx=Context::default();
        for family in [FractalType::Buddhabrot,FractalType::Nebulabrot,FractalType::AntiBuddhabrot] {
            let mut app=app(&ctx);app.params=crate::fractal::default_params_for_type(family,320,240);
            app.params.iteration_max=120;app.params.density.nebula_thresholds=[20,60,120];app.params.density.budget=500000;
            let started=Instant::now();app.start_density(false);
            let receiver=app.render_receiver.take().unwrap();
            let RenderMessage::Density {session,..}=receiver.recv_timeout(Duration::from_secs(10)).unwrap() else {panic!("density snapshot expected")};
            let snapshot=started.elapsed();let rgb=session.output.colorize(&session.params).unwrap();
            println!("{family:?}: first snapshot {:.3} ms, colored preview {:.3} ms, {} proposals",snapshot.as_secs_f64()*1000.0,started.elapsed().as_secs_f64()*1000.0,session.output.counters.proposals);
            assert_eq!(rgb.len(),320*240*3);app.render_cancel.store(true,Ordering::Relaxed);app.render_thread.take().unwrap().join().unwrap();
        }
    }

    #[test]
    fn navigation_discards_histograms_and_old_worker_messages() {
        let ctx = Context::default();
        let mut app = app(&ctx);
        app.start_density(false);
        finish(&mut app, &ctx);
        let old = app.density_session.as_ref().unwrap().clone();
        let (stale, receiver) = mpsc::channel();
        app.render_receiver = Some(receiver);
        app.params.center_x = 0.25;
        app.params.center_x_hp = None;
        app.view = crate::fractal::ViewHp::from_params(&app.params);
        app.start_density(false);
        assert!(stale
            .send(RenderMessage::Density {
                session: old.clone(),
                done: true,
                error: None
            })
            .is_err());
        finish(&mut app, &ctx);
        let new = &app.density_session.as_ref().unwrap().output;
        assert_ne!(new.identity, old.output.identity);
        assert_eq!(new.counters.proposals, 2048);
        let mut fresh = DensitySession::new(&app.params, false).unwrap();
        fresh
            .accumulate(2048, None, &Arc::new(AtomicBool::new(false)))
            .unwrap();
        assert_eq!(new.channels, fresh.output.channels);
    }
}
