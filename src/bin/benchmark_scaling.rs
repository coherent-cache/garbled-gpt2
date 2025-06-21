use anyhow::Result;
use clap::Parser;
use ndarray::Array1;
use std::time::Instant;

use garbled_gpt2::LinearLayer;

/// Benchmark scaling performance for large matrix sizes using actual garbled circuits
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Test small matrices only (for quick testing)
    #[arg(long)]
    small_only: bool,

    /// Test real weight files if available
    #[arg(long)]
    real_weights: bool,

    /// Number of runs per test for averaging
    #[arg(long, default_value_t = 1)]
    runs: u32,
}

#[allow(dead_code)]
struct BenchmarkResult {
    name: String,
    input_size: usize,
    output_size: usize,
    plaintext_time_ms: f64,
    slowdown_factor: f64,
    memory_usage_mb: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();

    println!("🧪 Large-Scale Garbled Circuit Scaling Benchmark");
    println!("================================================");

    // Test configurations based on GPT-2 architecture
    let mut test_configs = vec![
        ("tiny_test", 8, 8),    // Tiny test
        ("small_test", 32, 32), // Small test
    ];

    if !args.small_only {
        test_configs.extend_from_slice(&[
            ("medium_attention", 256, 256), // Medium test
            ("gpt2_attention", 768, 768),   // GPT-2 Q/K/V/O
            ("gpt2_fc1", 768, 3072),        // GPT-2 FC1 (768→3072)
        ]);
    }

    let mut results = Vec::new();

    for (name, input_size, output_size) in test_configs {
        println!(
            "\n--- Testing {} ({}×{}) ---",
            name, input_size, output_size
        );

        // Run multiple times for averaging if requested
        let mut total_plaintext_time = 0.0;
        let mut run_count = 0;

        for run in 1..=args.runs {
            println!("  Run {}/{}", run, args.runs);

            match run_plaintext_benchmark(input_size, output_size) {
                Ok(plaintext_time) => {
                    total_plaintext_time += plaintext_time;
                    run_count += 1;

                    println!("    Plaintext: {:.2} ms", plaintext_time * 1000.0);
                }
                Err(e) => {
                    println!("    ❌ Failed: {}", e);
                }
            }
        }

        if run_count > 0 {
            let avg_plaintext_time = total_plaintext_time / run_count as f64;
            let ops_per_second = (input_size * output_size) as f64 / avg_plaintext_time;
            let throughput_mb_s =
                (input_size * output_size * 2) as f64 / (1024.0 * 1024.0) / avg_plaintext_time;

            println!(
                "  ✅ {}: {:.2} ms plaintext",
                name,
                avg_plaintext_time * 1000.0
            );
            println!(
                "     Throughput: {:.0} ops/sec, {:.2} MB/s",
                ops_per_second, throughput_mb_s
            );

            results.push(BenchmarkResult {
                name: name.to_string(),
                input_size,
                output_size,
                plaintext_time_ms: avg_plaintext_time * 1000.0,
                slowdown_factor: 1.0, // Baseline
                memory_usage_mb: estimate_memory_usage(input_size, output_size),
            });
        }
    }

    // Test with real weight files if requested and available
    if args.real_weights {
        println!("\n--- Testing Real GPT-2 Weight Files ---");

        let weight_configs = vec![
            ("Q_projection", "weights/block_0_q.npy", 768, 768),
            ("FC1_layer", "weights/block_0_fc1.npy", 768, 3072),
        ];

        for (name, weight_file, input_size, output_size) in weight_configs {
            if !std::path::Path::new(weight_file).exists() {
                println!("⏩ Skipping {} - weight file not found", name);
                continue;
            }

            println!("  Testing {} with real weights...", name);

            match run_real_weight_benchmark(weight_file, input_size, output_size) {
                Ok(plaintext_time) => {
                    let ops_per_second = (input_size * output_size) as f64 / plaintext_time;
                    println!(
                        "  ✅ {}: {:.2} ms, {:.0} ops/sec",
                        name,
                        plaintext_time * 1000.0,
                        ops_per_second
                    );
                }
                Err(e) => {
                    println!("  ❌ {} failed: {}", name, e);
                }
            }
        }
    }

    // Print summary
    println!("\n📊 Performance Summary");
    println!("====================");
    for result in &results {
        println!(
            "{:20} | {:4}×{:<4} | {:8.2} ms | {:6.1} MB",
            result.name,
            result.input_size,
            result.output_size,
            result.plaintext_time_ms,
            result.memory_usage_mb
        );
    }

    println!("\n✅ Large-scale scaling benchmark completed!");
    println!("Note: This benchmark tests plaintext performance as a baseline.");
    println!("For actual garbled circuit performance, use the integration tests:");
    println!("  cargo test large_scale_performance_test -- --ignored --nocapture");

    Ok(())
}

/// Run plaintext benchmark for synthetic matrix
fn run_plaintext_benchmark(input_size: usize, output_size: usize) -> Result<f64> {
    // Create synthetic test layer
    let layer = LinearLayer {
        weights: ndarray::Array2::from_shape_fn((input_size, output_size), |(i, j)| {
            ((i + j) % 15) as i16 - 7 // Range: -7 to +7
        }),
        bias: None, // Bias-free for efficiency
    };

    // Create test input
    let input = Array1::from_shape_fn(input_size, |i| (i % 100) as i16 - 50);

    // Warm up
    for _ in 0..3 {
        let _ = layer.eval_plaintext(&input);
    }

    // Measure
    let start = Instant::now();
    let _ = layer.eval_plaintext(&input);
    let elapsed = start.elapsed();

    Ok(elapsed.as_secs_f64())
}

/// Run plaintext benchmark with real weight file
fn run_real_weight_benchmark(
    weight_file: &str,
    input_size: usize,
    output_size: usize,
) -> Result<f64> {
    // Load real weights
    let layer = LinearLayer::from_npy_weights_only(weight_file)
        .map_err(|e| anyhow::anyhow!("Failed to load weights: {}", e))?;

    // Validate dimensions
    if layer.input_size() != input_size || layer.output_size() != output_size {
        anyhow::bail!(
            "Dimension mismatch: expected {}×{}, got {}×{}",
            input_size,
            output_size,
            layer.input_size(),
            layer.output_size()
        );
    }

    // Create realistic test input (simulating quantized embeddings)
    let input = Array1::from_shape_fn(input_size, |i| {
        // Simulate typical transformer activations
        let base = ((i as f64 * 0.01).sin() * 50.0) as i16;
        base.clamp(-127, 127)
    });

    // Warm up
    for _ in 0..3 {
        let _ = layer.eval_plaintext(&input);
    }

    // Measure
    let start = Instant::now();
    let _ = layer.eval_plaintext(&input);
    let elapsed = start.elapsed();

    Ok(elapsed.as_secs_f64())
}

/// Estimate memory usage for a matrix operation
fn estimate_memory_usage(input_size: usize, output_size: usize) -> f64 {
    // Rough estimate: weights (i16) + input + output + intermediate buffers
    let weight_bytes = input_size * output_size * 2; // i16 weights
    let io_bytes = (input_size + output_size) * 2; // i16 input/output
    let overhead_bytes = weight_bytes / 4; // Rough overhead estimate

    (weight_bytes + io_bytes + overhead_bytes) as f64 / (1024.0 * 1024.0)
}
