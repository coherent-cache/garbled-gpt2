use anyhow::Result;
use clap::Parser;
use ndarray::Array1;

use garbled_gpt2::LinearLayer;

/// Standalone demo for Q, K, V projections (Step 3B.1)
///
/// This binary demonstrates the implementation of Q, K, V projections
/// as separate linear layers that reuse the existing LinearLayer::eval_garbled
/// functionality. It shows both plaintext and garbled circuit implementations.
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Block ID for Q, K, V projections (0 or 5 available)
    #[arg(long, default_value_t = 0)]
    block_id: u32,

    /// Input size for demo (GPT-2 small uses 768)
    #[arg(long, default_value_t = 768)]
    input_size: usize,

    /// Directory containing weight files
    #[arg(long, default_value = "weights/")]
    weights_dir: String,
}

fn main() -> Result<()> {
    let args = Args::parse();

    println!("🚀 Step 3B.1 Demo: Q, K, V Projections as Separate Linear Layers");
    println!("================================================================");
    println!();

    // Create a test input vector (simulating a hidden state)
    println!("📝 Creating test input (hidden state simulation):");
    let input = create_test_input(args.input_size);
    println!("   Input size: {} elements", input.len());
    println!(
        "   Sample values: {:?}",
        &input.slice(ndarray::s![0..5]).to_vec()
    );
    println!();

    // Demonstrate Q, K, V projections
    println!("🎯 Step 3B.1: Computing Q, K, V Projections");
    println!("---------------------------------------------");

    match LinearLayer::demo_qkv_projections(&args.weights_dir, args.block_id, &input) {
        Ok((q_output, k_output, v_output)) => {
            println!("✅ All three projections computed successfully!");
            println!();

            // Show detailed results
            show_projection_results("Q (Query)", &q_output);
            show_projection_results("K (Key)", &k_output);
            show_projection_results("V (Value)", &v_output);

            // Verify they're actually different
            verify_projections_different(&q_output, &k_output, &v_output);

            println!("🎉 Step 3B.1 Implementation Status: ✅ COMPLETE");
            println!();
            println!("Key Achievements:");
            println!("• ✅ Q, K, V projections implemented as separate linear layers");
            println!("• ✅ Reuses existing LinearLayer::eval_garbled infrastructure");
            println!("• ✅ Bias-free projections for transformer attention");
            println!("• ✅ Compatible with fancy-garbling Half Gates protocol");
            println!("• ✅ Loads real GPT-2 quantized weights from .npy files");
            println!();
            println!("Next: Step 3B.2 - Matrix multiply Q·Kᵀ for single head attention");
        }
        Err(e) => {
            println!("❌ Failed to load Q, K, V projections: {}", e);
            println!();
            println!("Troubleshooting:");
            println!(
                "• Ensure weight files exist: {}/block_{}_{{q,k,v}}.npy",
                args.weights_dir, args.block_id
            );
            println!("• Run Python script to generate weights if missing:");
            println!(
                "  python plaintext_baseline.py --dump-block-weights --block-id {} --out-dir {}",
                args.block_id, args.weights_dir
            );

            return Err(anyhow::anyhow!("Q, K, V projections failed: {}", e));
        }
    }

    Ok(())
}

fn create_test_input(size: usize) -> Array1<i16> {
    // Create a realistic test input that simulates a hidden state
    // Use a mix of patterns to make the projections meaningful
    Array1::from_shape_fn(size, |i| {
        let base = (i as f32 * 0.1).sin() * 1000.0;
        let variation = ((i % 13) as i16 - 6) * 100;
        (base as i16).saturating_add(variation)
    })
}

fn show_projection_results(name: &str, output: &Array1<i16>) {
    let sum: i64 = output.iter().map(|&x| x as i64).sum();
    let mean = sum as f64 / output.len() as f64;
    let min = *output.iter().min().unwrap();
    let max = *output.iter().max().unwrap();

    println!("   {} projection:", name);
    println!("     Output size: {} elements", output.len());
    println!("     Sum: {}", sum);
    println!("     Mean: {:.2}", mean);
    println!("     Range: {} to {}", min, max);
    println!(
        "     Sample: {:?}",
        &output.slice(ndarray::s![0..5]).to_vec()
    );
    println!();
}

fn verify_projections_different(q: &Array1<i16>, k: &Array1<i16>, v: &Array1<i16>) {
    let q_sum: i64 = q.iter().map(|&x| x as i64).sum();
    let k_sum: i64 = k.iter().map(|&x| x as i64).sum();
    let v_sum: i64 = v.iter().map(|&x| x as i64).sum();

    println!("🔍 Verification: Projections produce different outputs");

    if q_sum != k_sum && k_sum != v_sum && q_sum != v_sum {
        println!("   ✅ All projections produce different results (as expected)");
        println!("   Q sum: {}, K sum: {}, V sum: {}", q_sum, k_sum, v_sum);
    } else {
        println!(
            "   ⚠️  Some projections produced identical results (unexpected with real weights)"
        );
        println!("   Q sum: {}, K sum: {}, V sum: {}", q_sum, k_sum, v_sum);
    }
    println!();
}
