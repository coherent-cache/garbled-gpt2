use anyhow::{Context, Result};
use clap::Parser;
use ndarray::Array2;
use std::os::unix::net::UnixStream;
use std::thread;
use std::time::Instant;

use fancy_garbling::twopac::semihonest::{Evaluator, Garbler};
use fancy_garbling::util as numbers;
use fancy_garbling::{AllWire, FancyInput, FancyReveal};
use ocelot::ot::{AlszReceiver, AlszSender};
use scuttlebutt::{AesRng, Channel, TrackChannel};

use garbled_gpt2::csv_writer::{BenchmarkResult, CsvWriter};
use garbled_gpt2::garbled_session::{crt_encode_values, crt_reveal_values};
use garbled_gpt2::gc_gelu;
use garbled_gpt2::memory::{self, MemoryTracker};
use garbled_gpt2::private_linear::{encode_weight_matrix, receive_weight_matrix};
use garbled_gpt2::private_mlp::{fc1_private, fc2_private};
use garbled_gpt2::to_mod_q;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, default_value_t = 4)]
    input_dim: usize,
    #[arg(long, default_value_t = 8)]
    hidden_dim: usize,
    #[arg(long, default_value_t = 4)]
    output_dim: usize,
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
        let fc1_weights = Array2::from_shape_fn((args.input_dim, args.hidden_dim), |(i, j)| {
            ((i + j) % 7) as i16 - 3
        });
        let fc2_weights = Array2::from_shape_fn((args.hidden_dim, args.output_dim), |(i, j)| {
            ((i * 2 + j) % 9) as i16 - 4
        });
        let input_vals: Vec<i64> = (0..args.input_dim as i64).map(|v| v - 2).collect();
        let modulus = numbers::modulus_with_width(16);

        let fc1_plain: Vec<u128> = (0..args.hidden_dim)
            .map(|j| {
                (0..args.input_dim)
                    .map(|i| {
                        let a = to_mod_q(input_vals[i], modulus);
                        let b = to_mod_q(fc1_weights[(i, j)] as i64, modulus);
                        (a * b) % modulus
                    })
                    .fold(0_u128, |acc, v| (acc + v) % modulus)
            })
            .collect();
        let fc1_plain_u16: Vec<u16> = fc1_plain.iter().map(|v| *v as u16).collect();
        let gelu_plain = gc_gelu::gelu_poly_plaintext_mod(&fc1_plain_u16, modulus);
        let expected: Vec<i64> = (0..args.output_dim)
            .map(|j| {
                let acc = (0..args.hidden_dim)
                    .map(|i| {
                        let a = gelu_plain[i];
                        let b = to_mod_q(fc2_weights[(i, j)] as i64, modulus);
                        (a * b) % modulus
                    })
                    .fold(0_u128, |acc, v| (acc + v) % modulus);
                garbled_gpt2::from_mod_q(acc, modulus)
            })
            .collect();

        let (stream_a, stream_b) = UnixStream::pair().context("failed to create unix stream")?;

        let garbler_handle = thread::spawn({
            let fc1_weights = fc1_weights.clone();
            let fc2_weights = fc2_weights.clone();
            let input_vals = input_vals.clone();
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
                let setup_start = Instant::now();
                let input_bundles = crt_encode_values(&mut garbler, &input_vals, modulus)?;
                let fc1_bundles = encode_weight_matrix(&mut garbler, &fc1_weights, modulus)?;
                let fc2_bundles = encode_weight_matrix(&mut garbler, &fc2_weights, modulus)?;
                let setup_time = setup_start.elapsed();

                let eval_start = Instant::now();
                let hidden = fc1_private(&mut garbler, &input_bundles, &fc1_bundles, modulus)?;
                let hidden = gc_gelu::gelu_poly_gc(&mut garbler, &hidden, modulus)?;
                let outputs = fc2_private(&mut garbler, &hidden, &fc2_bundles, modulus)?;
                let eval_time = eval_start.elapsed();

                let reveal_start = Instant::now();
                for bundle in &outputs {
                    garbler.reveal_bundle(bundle)?;
                }
                let reveal_time = reveal_start.elapsed();
                let garble_time = garble_start.elapsed();
                let wall_time = wall_start.elapsed();
                let end_to_end = setup_time + eval_time + reveal_time;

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
                    eval_time,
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
            let input_len = args.input_dim;
            let hidden_dim = args.hidden_dim;
            let output_dim = args.output_dim;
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

                let setup_start = Instant::now();
                let input_bundles = evaluator.crt_receive_many(input_len, modulus)?;
                let fc1_bundles =
                    receive_weight_matrix(&mut evaluator, input_len, hidden_dim, modulus)?;
                let fc2_bundles =
                    receive_weight_matrix(&mut evaluator, hidden_dim, output_dim, modulus)?;
                let setup_time = setup_start.elapsed();

                let eval_start = Instant::now();
                let hidden = fc1_private(&mut evaluator, &input_bundles, &fc1_bundles, modulus)?;
                let hidden = gc_gelu::gelu_poly_gc(&mut evaluator, &hidden, modulus)?;
                let outputs = fc2_private(&mut evaluator, &hidden, &fc2_bundles, modulus)?;
                let eval_time = eval_start.elapsed();

                let reveal_start = Instant::now();
                let revealed = crt_reveal_values(&mut evaluator, &outputs, modulus)?;
                let reveal_time = reveal_start.elapsed();
                let wall_time = wall_start.elapsed();
                let end_to_end = setup_time + eval_time + reveal_time;

                let peak_mem_mb = memory_tracker
                    .peak_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let final_mem_mb = memory_tracker
                    .current_allocated_mb()
                    .map_err(anyhow::Error::msg)?;
                let peak_rss_mb = memory::max_rss_mb().map_err(anyhow::Error::msg)?;

                let result = BenchmarkResult::new_evaluator(
                    wall_time,
                    eval_time,
                    setup_time,
                    eval_time,
                    reveal_time,
                    end_to_end,
                    track_channel.kilobytes_written() * 1024.0,
                    track_channel.kilobytes_read() * 1024.0,
                    initial_mem_mb,
                    peak_mem_mb,
                    final_mem_mb,
                    peak_rss_mb,
                    input_len,
                    run_id,
                    seed,
                );

                Ok::<_, anyhow::Error>((result, revealed))
            }
        });

        let garbler_result = garbler_handle.join().unwrap()?;
        let (evaluator_result, revealed) = evaluator_handle.join().unwrap()?;

        if revealed != expected {
            println!(
                "[bench] mismatch on run {}: expected {:?}, got {:?}",
                run_id, expected, revealed
            );
        } else {
            println!("[bench] run {} outputs match plaintext", run_id);
        }

        if let (Some(ref writer_g), Some(ref writer_e)) = (&garbler_writer, &evaluator_writer) {
            writer_g.write_result(&garbler_result)?;
            writer_e.write_result(&evaluator_result)?;
        }
    }

    Ok(())
}
