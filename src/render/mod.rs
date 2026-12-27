pub(crate) mod dd_trig;
pub(crate) mod scalar_batch;
pub(crate) mod scalar_qd;
pub(crate) mod scalar_lanes;
pub(crate) mod barnsley_jumps;
mod channel_perturb;
mod channel_replay;
pub(crate) mod channels;
pub mod escape_time;
pub(crate) mod gmp_converge;
pub mod output;
pub mod planned;
pub mod request;
mod scalar_newton;
pub mod scalar_phoenix;
pub(crate) mod scalar_pickover;
pub mod scalar_reliability;
pub mod std_reliability;
#[cfg(test)]
mod stateful_tests;
pub mod tiles;

#[allow(unused_imports)]
pub use output::{ensure_required_channels, required_channels, ChannelRequirements, RenderOutput};
pub use planned::{render_planned, PlannedRenderOutput, PlannedRenderRequest};
pub use request::{CpuRenderPlan, GpuRenderPlan, ProgressiveReuse, RenderPlan, RenderRequest};

#[allow(unused_imports)]
pub use escape_time::render_escape_time;
pub use escape_time::render_request;

pub use escape_time::special_view_needs_mpc as density_needs_mpc;
