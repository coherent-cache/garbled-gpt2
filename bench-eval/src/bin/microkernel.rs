use anyhow::Result;
use bench_eval::{measure_depth_rows, Timer};
use csv::Writer;
use fancy_garbling::circuit::{ArithmeticCircuit, CircuitBuilder, EvaluableCircuit};
use fancy_garbling::dummy::Dummy;
use peak_alloc::PeakAlloc;
use std::fs::File;

#[global_allocator]
static PEAK_ALLOC: PeakAlloc = PeakAlloc;

const MOD: u16 = 97;

// Matrix dimensions (m, k, n) for single-token inference (mat-vec product)
// This has been corrected based on the insight from Step 7.8. `m` is always 1.
const MATRIX_SIZES: &[(usize, usize, usize)] = &[
    // Intermediate scaling points (Step 7.3)
    (1, 256, 256),
    (1, 512, 512),
    // Attention projection (Step 7.4)
    (1, 768, 768),
    // Feed-forward layer 1 (Step 7.5)
    (1, 768, 3072),
    // Feed-forward layer 2 (Step 7.6)
    (1, 3072, 768),
];

fn build_naive_matmul<F>(f: &mut F, m: usize, k: usize, n: usize, q: u16)
where
    F: fancy_garbling::FancyArithmetic + fancy_garbling::Fancy,
{
    // Build matrix A (m×k) and matrix B (k×n) filled with small constants to keep values in modulus.
    let mut a = Vec::with_capacity(m * k);
    let mut b = Vec::with_capacity(k * n);

    for _ in 0..(m * k) {
        a.push(f.constant(3u16.into(), q).unwrap());
    }
    for _ in 0..(k * n) {
        b.push(f.constant(5u16.into(), q).unwrap());
    }

    // Compute matrix product C = A × B (school-book O(mkn)).
    // C[i][j] = sum over t of A[i][t] * B[t][j]
    for i in 0..m {
        for j in 0..n {
            let mut acc = None;
            for t in 0..k {
                let prod = f.mul(&a[i * k + t], &b[t * n + j]).unwrap();
                acc = Some(match acc {
                    Some(prev) => f.add(&prev, &prod).unwrap(),
                    None => prod,
                });
            }
            f.output(&acc.unwrap()).unwrap();
        }
    }
}

fn main() -> Result<()> {
    let mut wtr = Writer::from_writer(File::create("microkernel_results.csv")?);
    wtr.write_record([
        "m",
        "k", 
        "n",
        "ops",
        "depth",
        "rows",
        "garbling_ms",
        "evaluation_ms",
        "circuit_build_peak_mb",
        "evaluation_peak_mb",
        "total_peak_mb",
    ])?;

    for &(m, k, n) in MATRIX_SIZES {
        let ops = m * k * n; // Total multiplication operations

        // Reset memory tracking
        PEAK_ALLOC.reset_peak_usage();
        
        // Measure depth & rows.
        let (depth, rows) = measure_depth_rows(|f| {
            build_naive_matmul(f, m, k, n, MOD);
            Ok(())
        })?;

        // Reset and track circuit building memory
        PEAK_ALLOC.reset_peak_usage();
        let mut build_timer = Timer::start();
        let mut builder: CircuitBuilder<ArithmeticCircuit> = CircuitBuilder::new();
        build_naive_matmul(&mut builder, m, k, n, MOD);
        let circuit = builder.finish();
        let garbling_ms = build_timer.elapsed_ms() as u64;
        let circuit_build_peak_mb = PEAK_ALLOC.peak_usage_as_mb();
        
        // Reset and track evaluation memory  
        PEAK_ALLOC.reset_peak_usage();
        let mut eval_timer = Timer::start();
        let mut dummy = Dummy::new();
        let _ = circuit.eval(&mut dummy, &[], &[]).unwrap();
        let evaluation_ms = eval_timer.elapsed_ms() as u64;
        let evaluation_peak_mb = PEAK_ALLOC.peak_usage_as_mb();
        
        // Calculate total peak (circuit + evaluation data structures)
        let total_peak_mb = circuit_build_peak_mb.max(evaluation_peak_mb);

        wtr.write_record(&[
            m.to_string(),
            k.to_string(),
            n.to_string(),
            ops.to_string(),
            depth.to_string(),
            rows.to_string(),
            garbling_ms.to_string(),
            evaluation_ms.to_string(),
            circuit_build_peak_mb.to_string(),
            evaluation_peak_mb.to_string(),
            total_peak_mb.to_string(),
        ])?;
        
        println!(
            "matrix={}×{}×{} ops={} depth={} rows={} garbling_ms={} eval_ms={} circuit_mb={} eval_mb={} total_peak_mb={}",
            m, k, n, ops, depth, rows, garbling_ms, evaluation_ms, 
            circuit_build_peak_mb, evaluation_peak_mb, total_peak_mb
        );
    }

    wtr.flush()?;
    Ok(())
}
