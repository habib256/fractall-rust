//! Binaire `fractall-video-gui` (G12 jalon 6) — MINCE enveloppe eframe du
//! studio vidéo (`src/video_gui/`). Toute la logique vit dans la lib.

use fractall_cli::video_gui::VideoStudioApp;

fn main() {
    fractall_cli::fractal::gmp_kernels::tune();
    fractall_cli::gpu::fixed::allow(true);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Fractall Video Studio")
            .with_inner_size([1200.0, 800.0])
            .with_drag_and_drop(true),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    if let Err(e) = eframe::run_native(
        "Fractall Video Studio",
        options,
        Box::new(|cc| Ok(Box::new(VideoStudioApp::new(cc)))),
    ) {
        eprintln!("Failed to launch the video studio: {e}");
        std::process::exit(1);
    }
}
