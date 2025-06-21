use anyhow::Result;
use bench_eval::{measure_depth_rows, Timer};
use csv::Writer;
use fancy_garbling::circuit::{ArithmeticCircuit, CircuitBuilder, EvaluableCircuit};
use fancy_garbling::dummy::Dummy;
use fancy_garbling::{Fancy, FancyArithmetic, FancyBinary};
use std::fs::File;

const SIZES: &[usize] = &[32, 64, 128, 256];

fn build_naive_matmul_bool<F>(f: &mut F, n: usize)
where
    F: FancyBinary + Fancy + FancyArithmetic,
{
    // For Boolean circuits, use modulus 2 (binary arithmetic)
    // Build two NxN constant matrices - using 1 as the constant for simplicity
    let mut a = Vec::with_capacity(n * n);
    let mut b = Vec::with_capacity(n * n);

    for _ in 0..(n * n) {
        // Create constant value 1 in mod 2 (binary)
        a.push(f.constant(1u16.into(), 2).unwrap());
        b.push(f.constant(1u16.into(), 2).unwrap());
    }

    // Compute matrix product C = A × B using Boolean operations
    // In mod 2: multiplication = AND, addition = XOR
    for i in 0..n {
        for j in 0..n {
            let mut acc = None;
            for k in 0..n {
                // Boolean multiplication (AND operation in mod 2)
                let prod = f.mul(&a[i * n + k], &b[k * n + j]).unwrap();

                acc = Some(match acc {
                    Some(prev) => {
                        // Boolean addition (XOR operation in mod 2)
                        f.add(&prev, &prod).unwrap()
                    }
                    None => prod,
                });
            }

            // Output the result
            if let Some(result) = acc {
                f.output(&result).unwrap();
            }
        }
    }
}

fn main() -> Result<()> {
    let mut wtr = Writer::from_writer(File::create("microkernel_bool_results.csv")?);
    wtr.write_record(["size", "depth", "rows", "garbling_ms", "evaluation_ms"])?;

    for &n in SIZES {
        // Measure depth & rows using a Boolean circuit
        let (depth, rows) = measure_depth_rows(|f| {
            build_naive_matmul_bool(f, n);
            Ok(())
        })?;

        // Build circuit with CircuitBuilder for Boolean operations
        let mut build_timer = Timer::start();
        let mut builder: CircuitBuilder<ArithmeticCircuit> = CircuitBuilder::new();
        build_naive_matmul_bool(&mut builder, n);
        let circuit = builder.finish();
        let garbling_ms = build_timer.elapsed_ms() as u64;

        // Evaluate with Dummy backend
        let mut eval_timer = Timer::start();
        let mut dummy = Dummy::new();
        let _ = circuit.eval(&mut dummy, &[], &[]).unwrap();
        let evaluation_ms = eval_timer.elapsed_ms() as u64;

        wtr.write_record(&[
            n.to_string(),
            depth.to_string(),
            rows.to_string(),
            garbling_ms.to_string(),
            evaluation_ms.to_string(),
        ])?;
        println!(
            "Boolean: size={} depth={} rows={} garbling_ms={} eval_ms={}",
            n, depth, rows, garbling_ms, evaluation_ms
        );
    }

    wtr.flush()?;
    Ok(())
}
