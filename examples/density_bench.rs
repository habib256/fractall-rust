//! Fixed raw-histogram corpus, five seeds, independent uniform references.
//! cargo run --release --example density_bench -- 20000 > density-results.json
use fractall_cli::fractal::density::{DensityOutput, DensitySession};
use fractall_cli::fractal::density_params::DensityRegime;
use fractall_cli::fractal::{default_params_for_type, FractalType};
use std::{
    sync::{atomic::AtomicBool, Arc},
    time::Instant,
};
fn normalized(d: &DensityOutput) -> Vec<f64> {
    d.channels
        .iter()
        .flat_map(|c| {
            let sum = c.iter().map(|x| *x as f64).sum::<f64>();
            c.iter()
                .map(move |x| if sum > 0.0 { *x as f64 / sum } else { 0.0 })
        })
        .collect()
}
fn difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}
fn run(
    p: &fractall_cli::fractal::FractalParams,
    mpc: bool,
    budget: u64,
) -> (DensityOutput, f64, f64) {
    let t = Instant::now();
    let mut s = DensitySession::new(p, mpc).unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    s.advance(budget.min(1024), &cancel).unwrap();
    let first = t.elapsed().as_secs_f64();
    s.accumulate(budget - s.output.counters.proposals, None, &cancel)
        .unwrap();
    (s.output, t.elapsed().as_secs_f64(), first)
}
fn main() {
    let budget = std::env::args()
        .nth(1)
        .and_then(|v| v.parse().ok())
        .unwrap_or(20000);
    let mut rows = Vec::new();
    for t in [
        FractalType::Buddhabrot,
        FractalType::Nebulabrot,
        FractalType::AntiBuddhabrot,
    ] {
        for zoom in [1.0, 8.0, 40.0, 300.0] {
            let mut p = default_params_for_type(t, 48, 36);
            p.iteration_max = 120;
            p.density.nebula_thresholds = [20, 60, 120];
            if zoom > 1.0 {
                p.center_x = -0.745;
                p.center_y = 0.1;
                p.span_x = 4.0 / zoom;
                p.span_y = 3.0 / zoom;
            }
            let mut measured = Vec::new();
            let mut references = Vec::new();
            let mut secs = Vec::new();
            let mut first = Vec::new();
            let mut coverage = Vec::new();
            let mut equal_time = Vec::new();
            for seed in 0..5 {
                // Reference streams must not share a prefix with either measured estimator.
                p.density.seed = seed ^ 0xA076_1D64_78BD_642F;
                p.density.regime = DensityRegime::Uniform;
                let (u, _, _) = run(&p, false, budget * 4);
                references.push(normalized(&u));
                p.density.seed=seed;
                p.density.regime = DensityRegime::Metropolis;
                let (mh, seconds, preview) = run(&p, false, budget);
                measured.push(normalized(&mh));
                p.density.regime = DensityRegime::Uniform;
                let mut timed = DensitySession::new(&p, false).unwrap();
                let clock = Instant::now();
                timed
                    .accumulate(
                        u64::MAX,
                        Some(std::time::Duration::from_secs_f64(seconds)),
                        &Arc::new(AtomicBool::new(false)),
                    )
                    .unwrap();
                equal_time.push(serde_json::json!({"uniform_seconds":clock.elapsed().as_secs_f64(),"uniform_proposals":timed.output.counters.proposals,
                    "uniform_coverage":timed.output.channels.iter().flatten().filter(|v|**v>0).count() as f64/(48*36*timed.output.channels.len()) as f64,
                    "uniform_l2_vs_reference":difference(&normalized(&timed.output),references.last().unwrap()),
                    "metropolis_l2_vs_reference":difference(measured.last().unwrap(),references.last().unwrap())}));
                secs.push(seconds);
                first.push(preview);
                coverage.push(
                    mh.channels.iter().flatten().filter(|v| **v > 0).count() as f64
                        / (48 * 36 * mh.channels.len()) as f64,
                );
            }
            rows.push(serde_json::json!({"equal_time_comparison":equal_time,"backend_comparison":fractall_cli::fractal::density::compare_uniform_backends(&p,budget.max(2_000_000)),"kernel_profile":fractall_cli::fractal::density::diagnostics::profile_kernels(&p,budget as usize),"family":format!("{t:?}"),"zoom":zoom,"budget":budget,"seconds":secs,"first_batch_seconds":first,"coverage":coverage,
                "normalized_l2_vs_uniform":(0..5).map(|i|difference(&measured[i],&references[i])).collect::<Vec<_>>(),
                "uniform_seed_variation":(1..5).map(|i|difference(&references[0],&references[i])).collect::<Vec<_>>(),
                "metropolis_seed_variation":(1..5).map(|i|difference(&measured[0],&measured[i])).collect::<Vec<_>>(),
                "uniform_nonempty":references.iter().map(|r|r.iter().any(|v|*v>0.0)).collect::<Vec<_>>() }));
        }
    }
    let mut p = default_params_for_type(FractalType::Buddhabrot, 24, 18);
    p.iteration_max = 120;
    p.center_x = -0.745;
    p.center_y = 0.1;
    p.span_x = 4e-20;
    p.span_y = 3e-20;
    p.span_x_hp = Some("4e-20".into());
    p.span_y_hp = Some("3e-20".into());
    p.density.regime = DensityRegime::Metropolis;
    for seed in 0..5 {
        p.density.seed = seed;
        let (mpc, seconds, first) = run(&p, true, 1024);
        let (f64_path, _, _) = run(&p, false, 1024);
        rows.push(serde_json::json!({"family":"Buddhabrot","zoom":1e20,"seed":seed,"mpc":true,"f64_mpc_normalized_l2":difference(&normalized(&f64_path),&normalized(&mpc)),"f64_coverage":f64_path.channels[0].iter().filter(|v|**v>0).count(),"seconds":seconds,"first_batch_seconds":first,"coverage":mpc.channels[0].iter().filter(|v|**v>0).count(),"note":"MPC precision is not evidence of statistical convergence"}));
    }
    let memory = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .map(str::to_owned)
        });
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({"scenes":rows,"peak_memory":memory}))
            .unwrap()
    );
}
