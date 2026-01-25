use anyhow::Result;
use clap::Parser;
use ndarray::Array2;
use std::fs::OpenOptions;
use std::io::Write;
use std::time::Instant;

use garbled_gpt2::gc_block::block_plaintext_mod;
use garbled_gpt2::{from_mod_q, to_mod_q};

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
    #[arg(long, default_value_t = true)]
    include_lm_head: bool,
    #[arg(long, default_value_t = 1)]
    runs: u32,
    #[arg(long)]
    csv: Option<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let modulus = fancy_garbling::util::modulus_with_width(16);

    if let Some(path) = &args.csv {
        if !std::path::Path::new(path).exists() {
            let mut file = OpenOptions::new().create(true).write(true).open(path)?;
            writeln!(
                file,
                "run_id,wall_time_ms,num_blocks,hidden_dim,mlp_dim,vocab_dim,include_lm_head"
            )?;
        }
    }

    for run_id in 1..=args.runs {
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

        let start = Instant::now();
        let mut activations = input_u128.clone();
        for block_idx in 0..args.num_blocks {
            let qkv_plain = to_plain_weights(&qkv_weights[block_idx], modulus);
            let o_plain = to_plain_weights(&o_weights[block_idx], modulus);
            let fc1_plain = to_plain_weights(&fc1_weights[block_idx], modulus);
            let fc2_plain = to_plain_weights(&fc2_weights[block_idx], modulus);
            activations = block_plaintext_mod(
                &activations,
                &qkv_plain,
                &o_plain,
                &fc1_plain,
                &fc2_plain,
                modulus,
            );
        }

        if args.include_lm_head {
            let lm_head_plain = to_plain_weights(&lm_head_weights, modulus);
            let logits = matmul_plaintext_mod(&activations, &lm_head_plain, modulus)
                .into_iter()
                .map(|v| from_mod_q(v, modulus))
                .collect::<Vec<_>>();
            std::hint::black_box(logits);
        } else {
            std::hint::black_box(activations);
        }

        let elapsed = start.elapsed();
        let wall_ms = elapsed.as_secs_f64() * 1000.0;
        println!(
            "[plaintext] run {}: {:.3} ms (blocks={}, hidden={}, mlp={}, vocab={}, lm_head={})",
            run_id, wall_ms, args.num_blocks, hidden, mlp_dim, vocab_dim, args.include_lm_head
        );

        if let Some(path) = &args.csv {
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(
                file,
                "{},{:.3},{},{},{},{},{}",
                run_id, wall_ms, args.num_blocks, hidden, mlp_dim, vocab_dim, args.include_lm_head
            )?;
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
