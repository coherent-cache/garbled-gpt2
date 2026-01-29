use anyhow::{Context, Result};
use clap::Parser;
use ndarray::Array2;
use std::os::unix::net::UnixStream;
use std::thread;
use std::time::{Duration, Instant};

use fancy_garbling::twopac::semihonest::{Evaluator, Garbler};
use fancy_garbling::util as numbers;
use fancy_garbling::{AllWire, FancyInput, FancyReveal};
use ocelot::ot::{AlszReceiver, AlszSender};
use scuttlebutt::{AesRng, Channel, TrackChannel};

use garbled_gpt2::csv_writer::{BenchmarkResult, CsvWriter};
use garbled_gpt2::garbled_session::{crt_encode_values, crt_reveal_values};
use garbled_gpt2::gc_block::block_plaintext_mod;
use garbled_gpt2::memory::{self, MemoryTracker};
use garbled_gpt2::private_linear::{encode_weight_matrix, receive_weight_matrix};
use garbled_gpt2::private_lm_head::lm_head_private;
use garbled_gpt2::to_mod_q;
use garbled_gpt2::{from_mod_q, gc_block::block_gc};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, default_value_t = 12)]
    num_blocks: usize,
    #[arg(long, default_value_t = 8)]
    hidden_dim: usize,
    #[arg(long, default_value_t = 16)]
    mlp_dim: usize,
    #[arg(long, default_value_t = 32)]
    vocab_dim: usize,
    #[arg(long, default_value_t = 1)]
    runs: u32,
    #[arg(long)]
    csv: Option<String>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let mut garbler_writer = None;
    let mut evaluator_writer = None;
    if let Some(csv_path) = &args.csv {
        let garbler_path = if csv_path.ends_with(".csv") {
            csv_path.replace(".csv", "_garbler.csv")
        } else {
            format!("{}_garbler.csv", csv_path)
        };
        let evaluator_path = if csv_path.ends_with(".csv") {
            csv_path.replace(".csv", "_evaluator.csv")
        } else {
            format!("{}_evaluator.csv", csv_path)
        };

        let writer_g = CsvWriter::new(garbler_path);
        let writer_e = CsvWriter::new(evaluator_path);
        writer_g.write_header()?;
        writer_e.write_header()?;
        garbler_writer = Some(writer_g);
        evaluator_writer = Some(writer_e);
    }

    for run_id in 1..=args.runs {
        let modulus = numbers::modulus_with_width(16);
        let hidden = args.hidden_dim;
        let mlp_dim = args.mlp_dim;
        let vocab_dim = args.vocab_dim;

        let input_vals: Vec<i64> = (0..hidden as i64).map(|v| v - 2).collect();
        let input_u128: Vec<u128> = input_vals.iter().map(|&v| to_mod_q(v, modulus)).collect();

        let mut qkv_weights = Vec::with_capacity(args.num_blocks);
        let mut o_weights = Vec::with_capacity(args.num_blocks);
        let mut fc1_weights = Vec::with_capacity(args.num_blocks);
        let mut fc2_weights = Vec::with_capacity(args.num_blocks);
        for block_idx in 0..args.num_blocks {
            let qkv = Array2::from_shape_fn((hidden, 3 * hidden), |(i, j)| {
                ((i + j + block_idx) % 7) as i16 - 3
            });
            let o = Array2::from_shape_fn((hidden, hidden), |(i, j)| {
                ((i + j * 2 + block_idx) % 5) as i16 - 2
            });
            let fc1 = Array2::from_shape_fn((hidden, mlp_dim), |(i, j)| {
                ((i + j + block_idx) % 9) as i16 - 4
            });
            let fc2 = Array2::from_shape_fn((mlp_dim, hidden), |(i, j)| {
                ((i * 2 + j + block_idx) % 11) as i16 - 5
            });
            qkv_weights.push(qkv);
            o_weights.push(o);
            fc1_weights.push(fc1);
            fc2_weights.push(fc2);
        }

        let lm_head_weights =
            Array2::from_shape_fn((hidden, vocab_dim), |(i, j)| ((i + j * 3) % 13) as i16 - 6);

        let mut expected = input_u128.clone();
        for block_idx in 0..args.num_blocks {
            let qkv_plain = to_plain_weights(&qkv_weights[block_idx], modulus);
            let o_plain = to_plain_weights(&o_weights[block_idx], modulus);
            let fc1_plain = to_plain_weights(&fc1_weights[block_idx], modulus);
            let fc2_plain = to_plain_weights(&fc2_weights[block_idx], modulus);
            expected = block_plaintext_mod(
                &expected, &qkv_plain, &o_plain, &fc1_plain, &fc2_plain, modulus,
            );
        }
        let lm_head_plain = to_plain_weights(&lm_head_weights, modulus);
        let expected_logits = matmul_plaintext_mod(&expected, &lm_head_plain, modulus)
            .into_iter()
            .map(|v| from_mod_q(v, modulus))
            .collect::<Vec<_>>();

        let (stream_a, stream_b) = UnixStream::pair().context("failed to create unix stream")?;

        let garbler_handle = thread::spawn({
            let input_vals = input_vals.clone();
            let qkv_weights = qkv_weights.clone();
            let o_weights = o_weights.clone();
            let fc1_weights = fc1_weights.clone();
            let fc2_weights = fc2_weights.clone();
            let lm_head_weights = lm_head_weights.clone();
            let modulus = modulus;
            let seed = args.seed;
            move || {
                let memory_tracker = MemoryTracker::new().map_err(anyhow::Error::msg)?;
                let initial_mem_mb = memory_tracker
                    .current_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let wall_start = Instant::now();
                let channel = Channel::new(stream_a.try_clone()?, stream_a);
                let track_channel = TrackChannel::new(channel);
                let mut garbler = Garbler::<_, AesRng, AlszSender, AllWire>::new(
                    track_channel.clone(),
                    AesRng::new(),
                )?;

                let garble_start = Instant::now();
                let mut setup_time = Duration::ZERO;
                let mut gc_eval_time = Duration::ZERO;
                let mut activations = {
                    let setup_start = Instant::now();
                    let bundles = crt_encode_values(&mut garbler, &input_vals, modulus)?;
                    setup_time += setup_start.elapsed();
                    bundles
                };
                for block_idx in 0..qkv_weights.len() {
                    let qkv_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            encode_weight_matrix(&mut garbler, &qkv_weights[block_idx], modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    let o_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            encode_weight_matrix(&mut garbler, &o_weights[block_idx], modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    let fc1_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            encode_weight_matrix(&mut garbler, &fc1_weights[block_idx], modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    let fc2_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            encode_weight_matrix(&mut garbler, &fc2_weights[block_idx], modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };

                    let eval_start = Instant::now();
                    activations = block_gc(
                        &mut garbler,
                        &activations,
                        &qkv_bundles,
                        &o_bundles,
                        &fc1_bundles,
                        &fc2_bundles,
                        modulus,
                    )?;
                    let eval_time = eval_start.elapsed();
                    gc_eval_time += eval_time;
                }

                let lm_head_bundles =
                    encode_weight_matrix(&mut garbler, &lm_head_weights, modulus)?;
                let eval_start = Instant::now();
                let logits =
                    lm_head_private(&mut garbler, &activations, &lm_head_bundles, modulus)?;
                let eval_time = eval_start.elapsed();
                gc_eval_time += eval_time;

                let reveal_start = Instant::now();
                for bundle in &logits {
                    garbler.reveal_bundle(bundle)?;
                }
                let reveal_time = reveal_start.elapsed();
                let garble_time = garble_start.elapsed();
                let wall_time = wall_start.elapsed();
                let end_to_end = setup_time + gc_eval_time + reveal_time;

                let peak_mem_mb = memory_tracker
                    .peak_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let final_mem_mb = memory_tracker
                    .current_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let peak_rss_mb = memory::max_rss_mb().map_err(anyhow::Error::msg)?;

                let result = BenchmarkResult::new_garbler(
                    wall_time,
                    garble_time,
                    setup_time,
                    gc_eval_time,
                    reveal_time,
                    end_to_end,
                    track_channel.kilobytes_written() * 1024.0,
                    track_channel.kilobytes_read() * 1024.0,
                    initial_mem_mb,
                    peak_mem_mb,
                    final_mem_mb,
                    peak_rss_mb,
                    input_vals.len(),
                    run_id,
                    seed,
                );

                Ok::<_, anyhow::Error>(result)
            }
        });

        let evaluator_handle = thread::spawn({
            let hidden = hidden;
            let mlp_dim = mlp_dim;
            let vocab_dim = vocab_dim;
            let num_blocks = args.num_blocks;
            let modulus = modulus;
            let seed = args.seed;
            move || {
                let memory_tracker = MemoryTracker::new().map_err(anyhow::Error::msg)?;
                let initial_mem_mb = memory_tracker
                    .current_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let wall_start = Instant::now();
                let channel = Channel::new(stream_b.try_clone()?, stream_b);
                let track_channel = TrackChannel::new(channel);
                let mut evaluator = Evaluator::<_, AesRng, AlszReceiver, AllWire>::new(
                    track_channel.clone(),
                    AesRng::new(),
                )?;

                let mut setup_time = Duration::ZERO;
                let mut gc_eval_time = Duration::ZERO;
                let mut activations = {
                    let setup_start = Instant::now();
                    let bundles = evaluator.crt_receive_many(hidden, modulus)?;
                    setup_time += setup_start.elapsed();
                    bundles
                };
                for _ in 0..num_blocks {
                    let qkv_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            receive_weight_matrix(&mut evaluator, hidden, 3 * hidden, modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    let o_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            receive_weight_matrix(&mut evaluator, hidden, hidden, modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    let fc1_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            receive_weight_matrix(&mut evaluator, hidden, mlp_dim, modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    let fc2_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            receive_weight_matrix(&mut evaluator, mlp_dim, hidden, modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    let eval_start = Instant::now();
                    activations = block_gc(
                        &mut evaluator,
                        &activations,
                        &qkv_bundles,
                        &o_bundles,
                        &fc1_bundles,
                        &fc2_bundles,
                        modulus,
                    )?;
                    let eval_time = eval_start.elapsed();
                    gc_eval_time += eval_time;
                }
                let lm_head_bundles = {
                    let setup_start = Instant::now();
                    let bundles =
                        receive_weight_matrix(&mut evaluator, hidden, vocab_dim, modulus)?;
                    setup_time += setup_start.elapsed();
                    bundles
                };
                let eval_start = Instant::now();
                let logits =
                    lm_head_private(&mut evaluator, &activations, &lm_head_bundles, modulus)?;
                let eval_time = eval_start.elapsed();
                gc_eval_time += eval_time;

                let reveal_start = Instant::now();
                let revealed = crt_reveal_values(&mut evaluator, &logits, modulus)?;
                let reveal_time = reveal_start.elapsed();
                let wall_time = wall_start.elapsed();
                let end_to_end = setup_time + gc_eval_time + reveal_time;

                let peak_mem_mb = memory_tracker
                    .peak_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let final_mem_mb = memory_tracker
                    .current_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let peak_rss_mb = memory::max_rss_mb().map_err(anyhow::Error::msg)?;

                let result = BenchmarkResult::new_evaluator(
                    wall_time,
                    gc_eval_time,
                    setup_time,
                    gc_eval_time,
                    reveal_time,
                    end_to_end,
                    track_channel.kilobytes_written() * 1024.0,
                    track_channel.kilobytes_read() * 1024.0,
                    initial_mem_mb,
                    peak_mem_mb,
                    final_mem_mb,
                    peak_rss_mb,
                    hidden,
                    run_id,
                    seed,
                );

                Ok::<_, anyhow::Error>((result, revealed))
            }
        });

        let garbler_result = garbler_handle.join().unwrap()?;
        let (evaluator_result, revealed) = evaluator_handle.join().unwrap()?;

        if revealed != expected_logits {
            println!(
                "[bench] mismatch on run {}: expected {:?}, got {:?}",
                run_id, expected_logits, revealed
            );
        } else {
            println!("[bench] run {} logits match plaintext", run_id);
        }

        if let (Some(ref writer_g), Some(ref writer_e)) = (&garbler_writer, &evaluator_writer) {
            writer_g.write_result(&garbler_result)?;
            writer_e.write_result(&evaluator_result)?;
        }
    }

    Ok(())
}

fn to_plain_weights(matrix: &Array2<i16>, modulus: u128) -> Vec<Vec<u128>> {
    matrix
        .outer_iter()
        .map(|row| row.iter().map(|&v| to_mod_q(v as i64, modulus)).collect())
        .collect()
}

fn matmul_plaintext_mod(input: &[u128], weights: &[Vec<u128>], modulus: u128) -> Vec<u128> {
    if input.is_empty() || weights.is_empty() {
        return Vec::new();
    }
    let output_dim = weights[0].len();
    let mut out = vec![0_u128; output_dim];
    for i in 0..input.len() {
        for j in 0..output_dim {
            out[j] = (out[j] + (input[i] * weights[i][j]) % modulus) % modulus;
        }
    }
    out
}
