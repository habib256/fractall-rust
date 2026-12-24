//! Machine d'état pure de progression rendu progressif + anti-aliasing.

/// Normalise l'amplitude du filtre AA exprimée en pixels.
///
/// La borne correspond au contrat CLI : zéro désactive le déplacement et un
/// filtre tente complet vaut `1.0`. Garder cette règle hors d'egui permet de
/// tester le paramètre réellement transmis au moteur.
pub fn normalized_jitter_scale(scale: f64) -> f64 {
    if scale.is_finite() {
        scale.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderProgress {
    completed_passes: u8,
    total_passes: u8,
    aa: Option<(u32, u32)>,
}

impl RenderProgress {
    pub fn begin(&mut self, total_passes: usize, aa_samples: u32) {
        self.completed_passes = 0;
        self.total_passes = total_passes.min(u8::MAX as usize) as u8;
        self.aa = (aa_samples > 1).then_some((0, aa_samples));
    }

    pub fn accepts_pass(self, pass_index: u8) -> bool {
        pass_index >= self.completed_passes
    }

    pub fn pass_ready(&mut self, pass_index: u8) {
        self.completed_passes = self
            .completed_passes
            .max(pass_index.saturating_add(1).min(self.total_passes));
    }

    pub fn aa_ready(&mut self, sample: u32, total: u32) {
        if total > 1 {
            self.aa = Some((sample.min(total), total));
        }
    }

    pub fn passes(self) -> (u8, u8) {
        (self.completed_passes, self.total_passes)
    }

    pub fn aa(self) -> Option<(u32, u32)> {
        self.aa
    }

    pub fn fraction(self) -> f32 {
        let passes = f64::from(self.total_passes);
        let (sample, total) = self.aa.unwrap_or_default();
        // Une texture brute peut encore être en transit quand la moyenne arrive.
        let ready = if sample > 0 {
            passes
        } else {
            f64::from(self.completed_passes)
        };
        ((ready + f64::from(sample)) / (passes + f64::from(total)).max(1.0)) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_scale_is_finite_and_bounded() {
        assert_eq!(normalized_jitter_scale(-0.5), 0.0);
        assert_eq!(normalized_jitter_scale(0.35), 0.35);
        assert_eq!(normalized_jitter_scale(2.0), 1.0);
        assert_eq!(normalized_jitter_scale(f64::NAN), 1.0);
        assert_eq!(normalized_jitter_scale(f64::INFINITY), 1.0);
    }

    #[test]
    fn progress_is_monotone_and_bounded_by_plan() {
        let mut p = RenderProgress::default();
        p.begin(3, 1);
        p.pass_ready(0);
        assert_eq!(p.passes(), (1, 3));
        assert!(!p.accepts_pass(0));
        assert!(p.accepts_pass(2));
        p.pass_ready(u8::MAX);
        assert_eq!(p.passes(), (3, 3));
        p.pass_ready(0); // texture asynchrone ancienne arrivée en retard
        assert_eq!(p.passes(), (3, 3));
        assert_eq!(p.fraction(), 1.0);
        assert_eq!(p.aa(), None);
    }

    #[test]
    fn aa_progress_is_clamped_and_reset_on_new_render() {
        let mut p = RenderProgress::default();
        p.begin(2, 4);
        assert_eq!(p.aa(), Some((0, 4)));
        p.pass_ready(1);
        assert_eq!(p.fraction(), 2.0 / 6.0);
        p.aa_ready(1, 4);
        assert_eq!(p.fraction(), 0.5);
        p.aa_ready(9, 4);
        assert_eq!(p.fraction(), 1.0);
        assert_eq!(p.aa(), Some((4, 4)));
        p.begin(1, 1);
        assert_eq!(p.aa(), None);
        assert_eq!(p.passes(), (0, 1));
    }
}
