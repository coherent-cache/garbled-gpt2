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
use garbled_gpt2::memory::{self, MemoryTracker};
use garbled_gpt2::private_linear::{
    encode_weight_matrix, matmul_private_weights, receive_weight_matrix,
};

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(long, default_value_t = 4)]
    input_dim: usize,
    #[arg(long, default_value_t = 8)]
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
        let weights = Array2::from_shape_fn((args.input_dim, args.output_dim), |(i, j)| {
            ((i + j) % 7) as i16 - 3
        });
        let input_vals: Vec<i64> = (0..args.input_dim as i64).map(|v| v - 2).collect();
        let plaintext: Vec<i64> = (0..args.output_dim)
            .map(|j| {
                (0..args.input_dim)
                    .map(|i| input_vals[i] * weights[(i, j)] as i64)
                    .sum()
            })
            .collect();

        let (stream_a, stream_b) = UnixStream::pair().context("failed to create unix stream")?;
        let modulus = numbers::modulus_with_width(16);

        let garbler_handle = thread::spawn({
            let weights = weights.clone();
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
                let weight_bundles = encode_weight_matrix(&mut garbler, &weights, modulus)?;
                let setup_time = setup_start.elapsed();

                let eval_start = Instant::now();
                let outputs =
                    matmul_private_weights(&mut garbler, &input_bundles, &weight_bundles, modulus)?;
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
                let weight_bundles =
                    receive_weight_matrix(&mut evaluator, input_len, output_dim, modulus)?;
                let setup_time = setup_start.elapsed();

                let eval_start = Instant::now();
                let outputs = matmul_private_weights(
                    &mut evaluator,
                    &input_bundles,
                    &weight_bundles,
                    modulus,
                )?;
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

        if revealed != plaintext {
            println!(
                "[bench] mismatch on run {}: expected {:?}, got {:?}",
                run_id, plaintext, revealed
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
