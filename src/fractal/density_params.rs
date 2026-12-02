//! Calculation and presentation settings for orbit-density renders.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DepositFilter {
    #[default]
    Point,
    Bilinear,
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum DensityRegime {
    #[default]
    Auto,
    Uniform,
    Metropolis,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DensityParams {
    pub seed: u64,
    /// Zero selects the historical resolution-dependent initial budget.
    pub budget: u64,
    pub minimum_escape: u32,
    pub nebula_thresholds: [u32; 3],
    pub transient: u32,
    pub filter: DepositFilter,
    pub regime: DensityRegime,
}
impl Default for DensityParams {
    fn default() -> Self {
        Self {
            seed: 42,
            budget: 0,
            minimum_escape: 0,
            nebula_thresholds: [50, 500, 5000],
            transient: 0,
            filter: DepositFilter::Point,
            regime: DensityRegime::Auto,
        }
    }
}
impl DensityParams {
    pub fn validate(&self) -> Result<(), String> {
        let [r, g, b] = self.nebula_thresholds;
        if r == 0 || r > g || g > b {
            return Err("density RGB thresholds must satisfy 0 < R <= G <= B".into());
        }
        Ok(())
    }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DensityPresentation {
    pub exposure: f64,
    pub gamma: f64,
    pub logarithmic: bool,
    pub common_exposure: bool,
    /// Fixed reference masses (fixed-point units); None uses the 99.9% quantile.
    pub locked_reference: Option<Vec<f64>>,
}
impl Default for DensityPresentation {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            gamma: 1.0,
            logarithmic: true,
            common_exposure: false,
            locked_reference: None,
        }
    }
}

impl DensityPresentation {
    pub fn validate(&self, channels: usize) -> Result<(), String> {
        if !self.exposure.is_finite() || !self.gamma.is_finite() || self.gamma <= 0.0 {
            return Err("density exposure must be finite and gamma positive".into());
        }
        if self
            .locked_reference
            .as_ref()
            .is_some_and(|r| r.len() != channels || r.iter().any(|v| !v.is_finite() || *v <= 0.0))
        {
            return Err("invalid density exposure reference".into());
        }
        Ok(())
    }
}
