use anyhow::Result;
use bench_eval::{measure_depth_rows, Timer};
use csv::Writer;
use fancy_garbling::circuit::{ArithmeticCircuit, CircuitBuilder, EvaluableCircuit};
use fancy_garbling::dummy::Dummy;
use fancy_garbling::{Fancy, FancyArithmetic};
use std::fs::File;

const MOD: u16 = 97; // Same modulus as other microkernels
const VECTOR_LENGTH: usize = 128; // Step 5.2: vector length 128
const GELU_A: u16 = 3; // Coefficient for linear term (3 mod 97)
const GELU_B: u16 = 2; // Coefficient for cubic term (2 mod 97)

/// Implement toy GELU polynomial approximation: f(x) = ax + bx³
/// This captures the essential non-linearity of GELU activation
/// while being simple enough for circuit analysis.
fn build_gelu_polynomial<F>(
    f: &mut F,
    input_length: usize,
    q: u16,
) -> Result<(), <F as Fancy>::Error>
where
    F: FancyArithmetic + Fancy,
{
    println!(
        "Building GELU polynomial f(x) = {}x + {}x³ for {} inputs",
        GELU_A, GELU_B, input_length
    );

    // Create input vector with varying values to test polynomial behavior
    let mut inputs = Vec::with_capacity(input_length);
    for i in 0..input_length {
        // Use different input values to exercise the polynomial
        let input_val = ((i % 10) + 1) as u16; // Values 1-10, repeated
        inputs.push(f.constant(input_val.into(), q)?);
    }

    // Apply GELU polynomial to each input: f(x) = ax + bx³
    for (i, input) in inputs.iter().enumerate() {
        // Linear term: ax
        let linear_term = f.cmul(input, GELU_A.into())?;

        // Cubic term: bx³
        // First compute x²
        let x_squared = f.mul(input, input)?;
        // Then x³ = x² * x
        let x_cubed = f.mul(&x_squared, input)?;
        // Finally bx³
        let cubic_term = f.cmul(&x_cubed, GELU_B.into())?;

        // Combine: f(x) = ax + bx³
        let result = f.add(&linear_term, &cubic_term)?;

        // Output the result
        f.output(&result)?;

        // Print progress for every 16 inputs
        if i % 16 == 0 {
            println!("  Processed input {}/{}", i + 1, input_length);
        }
    }

    Ok(())
}

fn main() -> Result<()> {
    println!("🧮 Non-Linearity Approximation Cost Analysis (Steps 5.1-5.2)");
    println!("Implementing toy GELU polynomial: f(x) = ax + bx³");
    println!("Vector length: {}", VECTOR_LENGTH);
    println!("Modulus: {}", MOD);
    println!();

    let mut wtr = Writer::from_writer(File::create("nonlinear_gelu_results.csv")?);
    wtr.write_record([
        "function",
        "vector_length",
        "depth",
        "rows",
        "garbling_ms",
        "evaluation_ms",
    ])?;

    // Step 5.1: Implement toy GELU poly using arithmetic gadgets
    println!("📏 Step 5.1: Measuring circuit depth and complexity...");

    // Measure depth & rows using DepthInformer
    let (depth, rows) = measure_depth_rows(|f| {
        build_gelu_polynomial(f, VECTOR_LENGTH, MOD)
            .map_err(|e| anyhow::anyhow!("GELU polynomial build failed: {:?}", e))
    })?;

    println!("Circuit analysis results:");
    println!("  • Multiplicative depth: {}", depth);
    println!("  • Total rows (gates): {}", rows);
    println!("  • Circuit complexity: O(n) where n = vector length");

    // Step 5.2: Measure garbling and evaluation time
    println!("\n⏱️  Step 5.2: Measuring garbling and evaluation time...");

    // Build circuit with CircuitBuilder to simulate garbling
    let mut build_timer = Timer::start();
    let mut builder: CircuitBuilder<ArithmeticCircuit> = CircuitBuilder::new();
    build_gelu_polynomial(&mut builder, VECTOR_LENGTH, MOD)
        .map_err(|e| anyhow::anyhow!("Circuit build failed: {:?}", e))?;
    let circuit = builder.finish();
    let garbling_ms = build_timer.elapsed_ms() as u64;

    // Evaluate with Dummy backend
    let mut eval_timer = Timer::start();
    let mut dummy = Dummy::new();
    let _ = circuit
        .eval(&mut dummy, &[], &[])
        .map_err(|e| anyhow::anyhow!("Circuit evaluation failed: {:?}", e))?;
    let evaluation_ms = eval_timer.elapsed_ms() as u64;

    // Record results
    wtr.write_record(&[
        "gelu_polynomial".to_string(),
        VECTOR_LENGTH.to_string(),
        depth.to_string(),
        rows.to_string(),
        garbling_ms.to_string(),
        evaluation_ms.to_string(),
    ])?;

    println!("Performance results:");
    println!("  • Garbling time: {} ms", garbling_ms);
    println!("  • Evaluation time: {} ms", evaluation_ms);
    println!(
        "  • Per-element cost: {:.2} ms garbling, {:.2} ms evaluation",
        garbling_ms as f64 / VECTOR_LENGTH as f64,
        evaluation_ms as f64 / VECTOR_LENGTH as f64
    );

    wtr.flush()?;

    // Analysis and insights
    println!("\n📊 Analysis:");
    println!(
        "  • Each GELU evaluation requires {} multiplications (1 for x², 1 for x³)",
        2
    );
    println!(
        "  • Total multiplications: {} (2 per element)",
        VECTOR_LENGTH * 2
    );
    println!(
        "  • Multiplicative depth: {} (due to sequential x → x² → x³)",
        depth
    );
    println!("  • This represents the cost of non-linear activations in neural networks");

    // Compare with linear operations
    let linear_ops_per_element = 2; // One cmul for linear term, one add for combination
    let total_linear_ops = VECTOR_LENGTH * linear_ops_per_element;
    println!(
        "  • Linear operations: {} (cmul + add per element)",
        total_linear_ops
    );

    // Extrapolation insights for GPT-2
    println!("\n🔮 GPT-2 Extrapolation Insights:");
    println!(
        "  • GPT-2 small has ~100M parameters, but non-linearities are applied per hidden state"
    );
    println!("  • Each transformer block applies GELU to ~3072 elements (4 * d_model)");
    println!("  • 12 blocks × 3072 elements = ~37K GELU evaluations per forward pass");
    println!(
        "  • Estimated GELU cost: ~{:.1}M rows, depth {}",
        (37_000 * rows) as f64 / 1_000_000.0,
        depth
    );

    println!("\n✅ Steps 5.1-5.2 completed: Non-linearity cost analysis finished!");
    println!("Results saved to: nonlinear_gelu_results.csv");

    Ok(())
}
