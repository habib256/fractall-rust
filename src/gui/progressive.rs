//! Infrastructure pour le rendu progressif multi-résolution.
//!
//! Ce module fournit les types et fonctions pour afficher la fractale
//! progressivement: d'abord une vue basse résolution, puis des passes
//! de plus en plus détaillées.

use num_complex::Complex64;
use std::sync::Arc;

use crate::fractal::orbit_traps::OrbitData;
use crate::fractal::perturbation::ReferenceOrbitCache;
use crate::fractal::xaos::XaosSourceFrame;

/// Message envoyé du thread de rendu vers le GUI.
pub enum RenderMessage {
    Density {
        session: Arc<crate::fractal::density::DensitySession>,
        done: bool,
        error: Option<String>,
    },
    /// Une passe de rendu est terminée.
    PassComplete {
        pass_index: u8,
        scale_divisor: u8,
        effective_mode: crate::fractal::AlgorithmMode,
        precision_label: String,
        /// Buffers bruts en Arc (G10.3/G10.4) : partagés sans memcpy entre la
        /// frame source XaoS, la passe suivante et la colorisation.
        iterations: Arc<Vec<u32>>,
        zs: Arc<Vec<Complex64>>,
        distances: Vec<f64>,
        /// Données d'orbite pour Orbit Traps / Wings (vide si non calculé)
        orbits: Vec<Option<OrbitData>>,
        width: u32,
        height: u32,
        /// Buffer RGB pré-colorisé à la résolution de cette passe
        colored_buffer: Vec<u8>,
        /// G10.4 : frame source XaoS prête à stocker (None pour les passes GPU
        /// — leur précision f32 ne doit pas contaminer un rendu CPU futur —
        /// et pour les passes écho-pur, qui n'apportent aucune information
        /// nouvelle : la source existante est conservée).
        xaos_frame: Option<XaosSourceFrame>,
        /// G10.4 : la passe a copié des pixels dont la position dévie
        /// réellement de la grille (> ε). true sur la passe finale →
        /// programmer le raffinement idle ; false pour les copies exactes
        /// (pan entier, refine) et les passes GPU (map non consommé).
        xaos_approx: bool,
        /// Passe FINALE du rendu : sa description pour le sage (coût de
        /// navigation, éligibilité à l'évaluation des itérations). `None`
        /// pour les passes intermédiaires.
        final_pass: Option<crate::gui::sage::FinalPassInfo>,
    },
    /// G10.5 : progression intra-passe de la file de tuiles priorité-centre.
    /// `display_buffer` = passe précédente colorisée (base) recouverte des
    /// tuiles déjà calculées (le point d'intérêt arrive en premier). Envoyé
    /// throttlé (~100 ms) par le sink depuis les workers ; affiché tel quel.
    TileProgress {
        display_buffer: Vec<u8>,
        width: u32,
        height: u32,
    },
    /// Mise à jour incrémentale de l'anti-aliasing multi-sample : moyenne RGB
    /// courante après `sample`/`total` échantillons jitterés. Le buffer est
    /// déjà colorisé (la moyenne se fait en espace RGB) et affiché tel quel —
    /// un changement de palette après coup déclenche un nouveau rendu.
    AaProgress {
        display_buffer: Vec<u8>,
        width: u32,
        height: u32,
        sample: u32,
        total: u32,
    },
    /// Frame PARTIELLE de navigation (port de la « dynamic resolution » XaoS,
    /// `zoom.cpp::calculatenewinterruptible`) : buffer **RGBA** où seuls les
    /// pixels déjà calculés sont opaques (alpha 255), le reste transparent.
    ///
    /// Why : à grande profondeur une image complète coûte ~1 s ; l'afficher d'un
    /// bloc produit un « pop » périodique. XaoS livre au contraire une image à
    /// chaque frame en remplissant les lignes manquantes par duplication. Ici
    /// l'équivalent est l'alpha : la GUI compose l'overlay sur la texture
    /// précédente WARPÉE (G10.1), qui joue le rôle de remplissage — et comme la
    /// file de tuiles est ordonnée par priorité, la zone sous le curseur devient
    /// nette en premier, puis l'image se complète vers l'extérieur.
    NavProgress {
        rgba: Vec<u8>,
        width: u32,
        height: u32,
    },
    /// Toutes les passes sont terminées.
    AllComplete {
        /// Updated orbit cache for reuse in subsequent renders.
        orbit_cache: Option<Arc<ReferenceOrbitCache>>,
    },
    /// Le rendu a été annulé.
    Cancelled,
}

/// Configuration du rendu progressif.
#[derive(Clone, Debug)]
pub struct ProgressiveConfig {
    /// Diviseurs de résolution pour chaque passe (ex: [8, 2, 1]).
    pub passes: Vec<u8>,
}

impl ProgressiveConfig {
    /// Configuration standard: 5 passes (1/16 → 1/8 → 1/4 → 1/2 → pleine résolution).
    /// Progression très progressive pour un feedback visuel fluide.
    pub fn standard() -> Self {
        Self {
            passes: vec![16, 8, 4, 2, 1],
        }
    }

    /// Configuration standard avec moins de passes (1/16, 1/4, pleine résolution).
    pub fn standard_basic() -> Self {
        Self {
            passes: vec![16, 4, 1],
        }
    }

    /// Configuration pour GMP (3 passes: 1/16, 1/8, pleine — déjà lent).
    pub fn gmp_mode() -> Self {
        Self {
            passes: vec![16, 8, 1],
        }
    }

    /// Configuration pour perturbation (3 passes: 1/16, 1/4, pleine).
    /// La perturbation a un overhead par passe (détection glitchs, références secondaires),
    /// donc moins de passes réduit le coût total tout en offrant un aperçu progressif.
    pub fn perturbation_mode() -> Self {
        Self {
            passes: vec![16, 4, 1],
        }
    }

    /// Configuration pour petites images (<256px): 4 passes progressives.
    pub fn fast() -> Self {
        Self {
            passes: vec![8, 4, 2, 1],
        }
    }

    /// Configuration rapide sans passe intermédiaire.
    pub fn fast_basic() -> Self {
        Self { passes: vec![8, 1] }
    }

    /// Configuration avec une seule passe (pas de progressif).
    pub fn single_pass() -> Self {
        Self { passes: vec![1] }
    }

    /// Choisit la configuration appropriée selon les paramètres.
    #[allow(dead_code)]
    pub fn for_params(width: u32, height: u32, use_gmp: bool) -> Self {
        Self::for_params_with_intermediate(width, height, use_gmp, true, false)
    }

    /// Choisit la configuration en optionnant la passe intermédiaire.
    pub fn for_params_with_intermediate(
        width: u32,
        height: u32,
        use_gmp: bool,
        allow_intermediate: bool,
        use_perturbation: bool,
    ) -> Self {
        if width < 64 || height < 64 {
            // Image trop petite pour le progressif
            Self::single_pass()
        } else if use_gmp {
            // GMP est déjà lent, moins de passes
            Self::gmp_mode()
        } else if use_perturbation && allow_intermediate {
            // Perturbation: overhead par passe (glitchs, refs secondaires), moins de passes
            Self::perturbation_mode()
        } else if width < 256 || height < 256 {
            // Petite image
            if allow_intermediate {
                Self::fast()
            } else {
                Self::fast_basic()
            }
        } else {
            // Configuration standard
            if allow_intermediate {
                Self::standard()
            } else {
                Self::standard_basic()
            }
        }
    }
}

/// Upscale les données d'itération et z en utilisant l'interpolation nearest-neighbor.
///
/// Cette méthode est rapide et donne un effet "pixelisé" qui indique
/// clairement que c'est une preview.
pub fn upscale_nearest(
    src_iterations: &[u32],
    src_zs: &[Complex64],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> (Vec<u32>, Vec<Complex64>) {
    let dst_size = (dst_width * dst_height) as usize;
    let mut dst_iterations = vec![0u32; dst_size];
    let mut dst_zs = vec![Complex64::new(0.0, 0.0); dst_size];

    // Ratios de scaling
    let x_ratio = src_width as f64 / dst_width as f64;
    let y_ratio = src_height as f64 / dst_height as f64;

    for dst_y in 0..dst_height {
        let src_y = ((dst_y as f64 * y_ratio) as u32).min(src_height.saturating_sub(1));
        for dst_x in 0..dst_width {
            let src_x = ((dst_x as f64 * x_ratio) as u32).min(src_width.saturating_sub(1));
            let src_idx = (src_y * src_width + src_x) as usize;
            let dst_idx = (dst_y * dst_width + dst_x) as usize;

            if src_idx < src_iterations.len() {
                dst_iterations[dst_idx] = src_iterations[src_idx];
                dst_zs[dst_idx] = src_zs[src_idx];
            }
        }
    }

    (dst_iterations, dst_zs)
}

/// Upscale un buffer RGB en utilisant l'interpolation nearest-neighbor.
#[allow(dead_code)]
pub fn upscale_rgb_nearest(
    src_buffer: &[u8],
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
) -> Vec<u8> {
    let stride = dst_width as usize * 3;
    let mut dst_buffer = vec![0u8; stride * dst_height as usize];
    if stride == 0 || dst_height == 0 || src_width == 0 || src_height == 0 {
        return dst_buffer;
    }
    let x_ratio = src_width as f64 / dst_width as f64;
    let y_ratio = src_height as f64 / dst_height as f64;
    let offsets: Vec<_> = (0..dst_width)
        .map(|x| ((x as f64 * x_ratio) as u32).min(src_width - 1) as usize * 3)
        .collect();
    let mut previous = None;
    for y in 0..dst_height {
        let row = ((y as f64 * y_ratio) as u32).min(src_height - 1);
        let start = y as usize * stride;
        if previous == Some(row) {
            dst_buffer.copy_within(start - stride..start, start);
            continue;
        }
        previous = Some(row);
        let base = row as usize * src_width as usize * 3;
        let dest = &mut dst_buffer[start..start + stride];
        for (pixel, &offset) in dest.as_chunks_mut::<3>().0.iter_mut().zip(&offsets) {
            if let Some(rgb) = src_buffer.get(base + offset..base + offset + 3) {
                pixel.copy_from_slice(rgb);
            }
        }
    }
    dst_buffer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_upscale_nearest_2x() {
        // Source 2x2
        let src_iter = vec![1, 2, 3, 4];
        let src_zs = vec![
            Complex64::new(1.0, 0.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(3.0, 0.0),
            Complex64::new(4.0, 0.0),
        ];

        // Upscale to 4x4
        let (dst_iter, _dst_zs) = upscale_nearest(&src_iter, &src_zs, 2, 2, 4, 4);

        // Each source pixel should map to 2x2 destination pixels
        assert_eq!(dst_iter.len(), 16);
        // Top-left 2x2 should be 1
        assert_eq!(dst_iter[0], 1);
        assert_eq!(dst_iter[1], 1);
        assert_eq!(dst_iter[4], 1);
        assert_eq!(dst_iter[5], 1);
        // Top-right 2x2 should be 2
        assert_eq!(dst_iter[2], 2);
        assert_eq!(dst_iter[3], 2);
    }

    #[test]
    fn test_progressive_config_selection() {
        // Large image, no GMP -> standard (5 passes progressives)
        let config = ProgressiveConfig::for_params(1024, 768, false);
        assert_eq!(config.passes, vec![16, 8, 4, 2, 1]);

        // Large image, GMP -> gmp_mode (3 passes)
        let config = ProgressiveConfig::for_params(1024, 768, true);
        assert_eq!(config.passes, vec![16, 8, 1]);

        // Small image -> fast (4 passes)
        let config = ProgressiveConfig::for_params(200, 200, false);
        assert_eq!(config.passes, vec![8, 4, 2, 1]);

        // Very small image -> single pass
        let config = ProgressiveConfig::for_params(32, 32, false);
        assert_eq!(config.passes, vec![1]);
    }

    #[test]
    fn test_progressive_config_perturbation() {
        // Large image, perturbation -> perturbation_mode (3 passes)
        let config = ProgressiveConfig::for_params_with_intermediate(1024, 768, false, true, true);
        assert_eq!(config.passes, vec![16, 4, 1]);

        // Perturbation + GMP -> GMP prend priorité
        let config = ProgressiveConfig::for_params_with_intermediate(1024, 768, true, true, true);
        assert_eq!(config.passes, vec![16, 8, 1]);

        // Perturbation sans allow_intermediate -> standard_basic (pas de perturbation_mode)
        let config = ProgressiveConfig::for_params_with_intermediate(1024, 768, false, false, true);
        assert_eq!(config.passes, vec![16, 4, 1]);
    }
}

#[test]
fn rgb_scaling_preserves_nearest_pixels_and_incomplete_rows() {
    for (w, h, dw, dh) in [(7, 3, 43, 20), (4, 9, 3, 6), (1, 1, 9, 9)] {
        for missing in 0..=3 {
            let src: Vec<_> = (0..w * h * 3 - missing).map(|i| i as u8).collect();
            let rgb = upscale_rgb_nearest(&src, w, h, dw, dh);
            let mut expected = Vec::new();
            for y in 0..dh {
                for x in 0..dw {
                    let i = ((y * h / dh * w + x * w / dw) * 3) as usize;
                    expected.extend_from_slice(src.get(i..i + 3).unwrap_or(&[0; 3]));
                }
            }
            assert_eq!(rgb, expected);
        }
    }
}
