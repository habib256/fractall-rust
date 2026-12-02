use super::*;
use crate::fractal::density::{is_density, DensitySession};

impl FractallApp {
    pub(super) fn start_density(&mut self, resume: bool) {
        self.render_cancel.store(true, Ordering::Relaxed);
        self.render_receiver = None;
        self.texture_ready_receiver = None;
        self.texture_ready_sender = None;
        self.render_thread.take();
        self.recolor_version.issue();
        self.rendering = false;
        self.density_error.clear();
        let session = if resume {
            match &self.density_session {
                Some(s) => (**s).clone(),
                None => return,
            }
        } else {
            self.density_references = Default::default();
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
                if preview.elapsed() >= Duration::from_millis(200) {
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
        let mut params = session.params.clone();
        params.density.budget = session.output.counters.proposals;
        params.density.regime = if session.metropolis {
            crate::fractal::density_params::DensityRegime::Metropolis
        } else {
            crate::fractal::density_params::DensityRegime::Uniform
        };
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
                ctx.request_repaint();
            }
        });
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
                    !self.rendering && self.density_session.is_some(),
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
                    self.density_target = s
                        .output
                        .counters
                        .proposals
                        .saturating_add(s.initial_budget());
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
                    self.density_session.is_some(),
                    egui::Button::new("Save calculation"),
                )
                .clicked()
            {
                if let Some(s) = &self.density_session {
                    let mut saved = (**s).clone();
                    saved.params.color = self.params.color.clone();
                    saved.params.density_presentation = self.params.density_presentation.clone();
                    if let Err(e) =
                        crate::io::fdensity::save(std::path::Path::new(&self.density_path), &saved)
                    {
                        self.density_error = e.to_string();
                    }
                }
            }
            if ui.button("Open calculation").clicked() {
                match crate::io::fdensity::load(std::path::Path::new(&self.density_path)) {
                    Ok(s) => {
                        self.render_cancel.store(true, Ordering::Relaxed);
                        self.render_receiver = None;
                        self.rendering = false;
                        self.texture_ready_receiver = None;
                        self.texture_ready_sender = None;
                        self.density_keep_resolution = true;
                        self.params = s.params.clone();
                        self.view = crate::fractal::ViewHp::from_params(&self.params);
                        self.rendering_params = s.params.clone();
                        self.selected_type = s.params.fractal_type;
                        self.palette_index = s.params.color.color_mode;
                        self.color_repeat = s.params.color.color_repeat;
                        self.iteration_input = s.params.iteration_max.to_string();
                        self.density_target = s
                            .output
                            .counters
                            .proposals
                            .saturating_add(s.initial_budget());
                        self.density_references = Default::default();
                        self.density_session = Some(Arc::new(s));
                        self.render_progress.begin(1, 1);
                        self.render_progress.pass_ready(0);
                        self.rendering_view = Some(self.current_view_snapshot());
                        self.recolor_density(ctx);
                        self.density_error.clear();
                    }
                    Err(e) => self.density_error = e.to_string(),
                }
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
        assert_eq!(refined.identity, first.output.identity);
        for (old, new) in first.output.channels[0].iter().zip(&refined.channels[0]) {
            assert!(new >= old);
        }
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
