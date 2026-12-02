//! Standalone parity probe. The production C ABI and trajectory loop remain
//! separate work; this executable never invokes Python or changes tolerances.
use clarabel::algebra::CscMatrix;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver, SupportedConeT};
use serde::Deserialize;
use serde_json::json;
use std::{env, fs};

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct Problem {
    P: CscMatrix<f64>,
    q: Vec<f64>,
    A: CscMatrix<f64>,
    b: Vec<f64>,
    cones: Vec<SupportedConeT<f64>>,
    settings: DefaultSettings<f64>,
}
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 {
        return Err("usage: umr-clarabel-runtime input.json output.json".into());
    }
    let problems: Vec<Problem> = serde_json::from_slice(&fs::read(&args[1])?)?;
    let mut results = Vec::with_capacity(problems.len());
    for mut p in problems {
        if p.settings.time_limit == f64::MAX {
            p.settings.time_limit = f64::INFINITY;
        }
        let mut solver = DefaultSolver::new(&p.P, &p.q, &p.A, &p.b, &p.cones, p.settings)?;
        solver.solve();
        let s = &solver.solution;
        results.push(json!({
            "status": format!("{:?}", s.status), "iterations": s.iterations,
            "x_bits": bits(&s.x), "s_bits": bits(&s.s), "z_bits": bits(&s.z),
            "obj_val_bits": s.obj_val.to_bits(), "obj_val_dual_bits": s.obj_val_dual.to_bits(),
            "r_prim_bits": s.r_prim.to_bits(), "r_dual_bits": s.r_dual.to_bits()
        }));
    }
    fs::write(&args[2], serde_json::to_vec(&results)?)?;
    Ok(())
}
