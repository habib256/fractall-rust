pub mod types;
pub mod definitions;
pub mod iterations;
pub mod cycle;
pub mod jitter;
pub mod bytecode;
pub mod gmp;
pub mod gmp_kernels;
pub mod lyapunov;
pub mod vectorial;
pub(crate) mod vsin;
pub mod buddhabrot;
pub mod density;
pub mod density_params;
pub mod eft;
pub mod perturbation;
pub mod wisdom;
// Le sage décide aussi de l'expérience utilisateur : mode de navigation GUI
// (continu / pas à pas) et nombre d'itérations automatique. Ré-exportés par
// `wisdom`.
pub mod wisdom_iter;
pub mod work;
pub mod view;
// G10.4 : réutilisation pixels inter-frame XaoS. Consommé par la GUI (build du
// mapping) et les boucles pixel CPU ; dead-code partiel dans les autres bins.
#[allow(dead_code)]
pub mod xaos;
// Consommé par le bin fractall-cli (--wisdom-bench) + wisdom::plan_for ;
// dead-code dans les bins qui ne benchent pas (gui/quality).
#[allow(dead_code)]
pub mod wisdom_bench;
pub mod orbit_traps;

pub use types::{
    AlgorithmMode, ChannelParams, ColorParams, ColorSpace, EngineParams, FormulaParams,
    FractalParams, FractalResult, FractalType, OutColoringMode, PerturbationParams,
    PlaneTransform, SamplingParams,
};
pub use view::{ViewHp, ViewTransform};
// `apply_lyapunov_preset` et `LyapunovPreset` ne sont pas consommés par
// `fractall-quality` (qui ne touche pas Lyapunov) ; les autres binaires les
// utilisent. Silenciation locale du warning unused_imports pour ce binaire.
#[allow(unused_imports)]
pub use definitions::{
    apply_lyapunov_preset, default_params_for_type, params_for_type_keeping_preferences,
};
#[allow(unused_imports)]
pub use lyapunov::LyapunovPreset;
pub use vectorial::{render_von_koch, render_dragon};
