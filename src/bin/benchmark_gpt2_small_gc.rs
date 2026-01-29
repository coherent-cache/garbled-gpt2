use anyhow::{Context, Result};
use clap::Parser;
use ndarray::{Array1, Array2};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use fancy_garbling::twopac::semihonest::{Evaluator, Garbler};
use fancy_garbling::util as numbers;
use fancy_garbling::{AllWire, FancyInput, FancyReveal};
use ocelot::ot::{AlszReceiver, AlszSender};
use scuttlebutt::{AesRng, Channel, TrackChannel};

use garbled_gpt2::csv_writer::{BenchmarkResult, CsvWriter};
use garbled_gpt2::garbled_session::{crt_encode_values, crt_reveal_values};
use garbled_gpt2::gc_block::{block_gc, block_plaintext_mod};
use garbled_gpt2::memory::{self, MemoryTracker};
use garbled_gpt2::private_linear::{encode_weight_matrix, receive_weight_matrix};
use garbled_gpt2::private_lm_head::lm_head_private;
use garbled_gpt2::{from_mod_q, to_mod_q};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, default_value = "weights")]
    weights_dir: PathBuf,
    #[arg(long, default_value = "embedding.npy")]
    embedding: PathBuf,
    #[arg(long, default_value_t = 768)]
    hidden_dim: usize,
    #[arg(long, default_value_t = 3072)]
    mlp_dim: usize,
    #[arg(long, default_value_t = 50257)]
    vocab_dim: usize,
    #[arg(long, default_value_t = 12)]
    num_blocks: usize,
    #[arg(long, default_value_t = false)]
    skip_lm_head: bool,
    #[arg(long, default_value_t = 1)]
    runs: u32,
    #[arg(long)]
    csv: Option<String>,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn load_matrix(path: PathBuf) -> Result<Array2<i16>> {
    ndarray_npy::read_npy(path).map_err(|e| anyhow::anyhow!(e))
}

fn load_vector(path: PathBuf) -> Result<Array1<i16>> {
    ndarray_npy::read_npy(path).map_err(|e| anyhow::anyhow!(e))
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

    let embedding_full = load_vector(args.embedding.clone())?;
    if args.hidden_dim > embedding_full.len() {
        anyhow::bail!(
            "hidden_dim {} exceeds embedding size {}",
            args.hidden_dim,
            embedding_full.len()
        );
    }
    let embedding = embedding_full
        .slice(ndarray::s![0..args.hidden_dim])
        .to_owned();
    let hidden = embedding.len();
    let modulus = numbers::modulus_with_width(16);

    for run_id in 1..=args.runs {
        let mut qkv_weights = Vec::with_capacity(args.num_blocks);
        let mut o_weights = Vec::with_capacity(args.num_blocks);
        let mut fc1_weights = Vec::with_capacity(args.num_blocks);
        let mut fc2_weights = Vec::with_capacity(args.num_blocks);
        for block_idx in 0..args.num_blocks {
            let q_full = load_matrix(args.weights_dir.join(format!("block_{}_q.npy", block_idx)))?;
            let k_full = load_matrix(args.weights_dir.join(format!("block_{}_k.npy", block_idx)))?;
            let v_full = load_matrix(args.weights_dir.join(format!("block_{}_v.npy", block_idx)))?;
            let o_full = load_matrix(args.weights_dir.join(format!("block_{}_o.npy", block_idx)))?;
            let fc1 = load_matrix(
                args.weights_dir
                    .join(format!("block_{}_fc1.npy", block_idx)),
            )?;
            let fc2 = load_matrix(
                args.weights_dir
                    .join(format!("block_{}_fc2.npy", block_idx)),
            )?;

            let q = q_full.slice(ndarray::s![0..hidden, 0..hidden]).to_owned();
            let k = k_full.slice(ndarray::s![0..hidden, 0..hidden]).to_owned();
            let v = v_full.slice(ndarray::s![0..hidden, 0..hidden]).to_owned();
            let o = o_full.slice(ndarray::s![0..hidden, 0..hidden]).to_owned();

            if args.mlp_dim > fc1.ncols() {
                anyhow::bail!("mlp_dim {} exceeds fc1 width {}", args.mlp_dim, fc1.ncols());
            }
            if args.mlp_dim > fc2.nrows() {
                anyhow::bail!(
                    "mlp_dim {} exceeds fc2 height {}",
                    args.mlp_dim,
                    fc2.nrows()
                );
            }
            let fc1 = fc1
                .slice(ndarray::s![0..hidden, 0..args.mlp_dim])
                .to_owned();
            let fc2 = fc2
                .slice(ndarray::s![0..args.mlp_dim, 0..hidden])
                .to_owned();

            let qkv = concatenate_qkv(&q, &k, &v);
            qkv_weights.push(qkv);
            o_weights.push(o);
            fc1_weights.push(fc1);
            fc2_weights.push(fc2);
        }

        let lm_head = if args.skip_lm_head {
            None
        } else {
            let lm_head_full = load_matrix(args.weights_dir.join("lm_head.npy"))?;
            if args.vocab_dim > lm_head_full.nrows() {
                anyhow::bail!(
                    "vocab_dim {} exceeds lm_head rows {}",
                    args.vocab_dim,
                    lm_head_full.nrows()
                );
            }
            let lm_head_t = lm_head_full.t().to_owned();
            Some(
                lm_head_t
                    .slice(ndarray::s![0..hidden, 0..args.vocab_dim])
                    .to_owned(),
            )
        };

        let input_vals: Vec<i64> = embedding.iter().map(|&v| v as i64).collect();
        let input_u128: Vec<u128> = input_vals.iter().map(|&v| to_mod_q(v, modulus)).collect();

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
        let expected_logits = if let Some(ref head) = lm_head {
            let lm_head_plain = to_plain_weights(head, modulus);
            matmul_plaintext_mod(&expected, &lm_head_plain, modulus)
                .into_iter()
                .map(|v| from_mod_q(v, modulus))
                .collect::<Vec<_>>()
        } else {
            expected.iter().map(|&v| from_mod_q(v, modulus)).collect()
        };

        let (stream_a, stream_b) = UnixStream::pair().context("failed to create unix stream")?;

        let garbler_handle = thread::spawn({
            let input_vals = input_vals.clone();
            let qkv_weights = qkv_weights.clone();
            let o_weights = o_weights.clone();
            let fc1_weights = fc1_weights.clone();
            let fc2_weights = fc2_weights.clone();
            let lm_head = lm_head.clone();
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
                    gc_eval_time += eval_start.elapsed();
                }

                let eval_start = Instant::now();
                let outputs = if let Some(ref head) = lm_head {
                    let lm_head_bundles = {
                        let setup_start = Instant::now();
                        let bundles = encode_weight_matrix(&mut garbler, head, modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    lm_head_private(&mut garbler, &activations, &lm_head_bundles, modulus)?
                } else {
                    activations
                };
                gc_eval_time += eval_start.elapsed();

                let reveal_start = Instant::now();
                for bundle in &outputs {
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
            let mlp_dim = args.mlp_dim;
            let vocab_dim = args.vocab_dim;
            let use_lm_head = lm_head.is_some();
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
                    gc_eval_time += eval_start.elapsed();
                }
                let eval_start = Instant::now();
                let outputs = if use_lm_head {
                    let lm_head_bundles = {
                        let setup_start = Instant::now();
                        let bundles =
                            receive_weight_matrix(&mut evaluator, hidden, vocab_dim, modulus)?;
                        setup_time += setup_start.elapsed();
                        bundles
                    };
                    lm_head_private(&mut evaluator, &activations, &lm_head_bundles, modulus)?
                } else {
                    activations
                };
                gc_eval_time += eval_start.elapsed();

                let reveal_start = Instant::now();
                let revealed = crt_reveal_values(&mut evaluator, &outputs, modulus)?;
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

fn concatenate_qkv(q: &Array2<i16>, k: &Array2<i16>, v: &Array2<i16>) -> Array2<i16> {
    let (rows, cols) = q.dim();
    let mut out = Array2::zeros((rows, cols * 3));
    out.slice_mut(ndarray::s![.., 0..cols]).assign(q);
    out.slice_mut(ndarray::s![.., cols..2 * cols]).assign(k);
    out.slice_mut(ndarray::s![.., 2 * cols..3 * cols]).assign(v);
    out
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
