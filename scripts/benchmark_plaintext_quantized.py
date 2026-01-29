"""Plaintext quantized benchmarks with exact non-linearities."""

from __future__ import annotations

import argparse
import time
import resource
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from quantization import (
    gelu_exact,
    layernorm_exact,
    qkv_from_concat,
    quantized_linear,
    softmax_exact,
)


def synthetic_qkv(hidden: int, block_idx: int) -> np.ndarray:
    weights = np.zeros((hidden, 3 * hidden), dtype=np.int16)
    for i in range(hidden):
        for j in range(3 * hidden):
            weights[i, j] = ((i + j + block_idx) % 7) - 3
    return weights.astype(np.float32)


def synthetic_o(hidden: int, block_idx: int) -> np.ndarray:
    weights = np.zeros((hidden, hidden), dtype=np.int16)
    for i in range(hidden):
        for j in range(hidden):
            weights[i, j] = ((i + j * 2 + block_idx) % 5) - 2
    return weights.astype(np.float32)


def synthetic_fc1(hidden: int, mlp_dim: int, block_idx: int) -> np.ndarray:
    weights = np.zeros((hidden, mlp_dim), dtype=np.int16)
    for i in range(hidden):
        for j in range(mlp_dim):
            weights[i, j] = ((i + j + block_idx) % 9) - 4
    return weights.astype(np.float32)


def synthetic_fc2(mlp_dim: int, hidden: int, block_idx: int) -> np.ndarray:
    weights = np.zeros((mlp_dim, hidden), dtype=np.int16)
    for i in range(mlp_dim):
        for j in range(hidden):
            weights[i, j] = ((i * 2 + j + block_idx) % 11) - 5
    return weights.astype(np.float32)


def synthetic_lm_head(hidden: int, vocab_dim: int) -> np.ndarray:
    weights = np.zeros((hidden, vocab_dim), dtype=np.int16)
    for i in range(hidden):
        for j in range(vocab_dim):
            weights[i, j] = ((i + j * 3) % 13) - 6
    return weights.astype(np.float32)


def block_quantized_exact(
    emb: np.ndarray,
    qkv_weight: np.ndarray,
    o_weight: np.ndarray,
    fc1_weight: np.ndarray,
    fc2_weight: np.ndarray,
    bits: int,
) -> np.ndarray:
    hidden = qkv_weight.shape[0]
    q, k, v = qkv_from_concat(emb, qkv_weight, bits)
    score = q @ k / np.sqrt(hidden)
    weights = softmax_exact(np.array([score], dtype=np.float32))
    attn_out = v * weights[0]
    attn_proj = quantized_linear(attn_out, o_weight, bits)
    attn_resid = emb + attn_proj
    attn_norm = layernorm_exact(attn_resid)
    mlp_hidden = quantized_linear(attn_norm, fc1_weight, bits)
    mlp_act = gelu_exact(mlp_hidden)
    mlp_out = quantized_linear(mlp_act, fc2_weight, bits)
    mlp_resid = attn_norm + mlp_out
    return layernorm_exact(mlp_resid)


def run_block(hidden: int, mlp_dim: int, bits: int, num_blocks: int) -> np.ndarray:
    emb = np.array([i - 2 for i in range(hidden)], dtype=np.float32)
    out = emb
    for block_idx in range(num_blocks):
        qkv_weight = synthetic_qkv(hidden, block_idx)
        o_weight = synthetic_o(hidden, block_idx)
        fc1_weight = synthetic_fc1(hidden, mlp_dim, block_idx)
        fc2_weight = synthetic_fc2(mlp_dim, hidden, block_idx)
        out = block_quantized_exact(
            out, qkv_weight, o_weight, fc1_weight, fc2_weight, bits
        )
    return out


def run_full_model(
    num_blocks: int, hidden: int, mlp_dim: int, vocab_dim: int, bits: int
) -> np.ndarray:
    out = run_block(hidden, mlp_dim, bits, num_blocks)
    lm_head = synthetic_lm_head(hidden, vocab_dim)
    return quantized_linear(out, lm_head, bits)


def max_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    max_rss = usage.ru_maxrss
    if max_rss > 1024 * 1024:
        return max_rss / (1024.0 * 1024.0)
    return max_rss / 1024.0


def write_csv(path: Path, header: str, row: str) -> None:
    if not path.exists():
        path.write_text(header + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["block", "full"], default="block")
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--mlp-dim", type=int, default=16)
    parser.add_argument("--vocab-dim", type=int, default=32)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()

    header = "run_id,wall_time_ms,peak_mem_mb,mode,num_blocks,hidden_dim,mlp_dim,vocab_dim,bits"

    for run_id in range(1, args.runs + 1):
        start = time.time()
        if args.mode == "block":
            _ = run_block(args.hidden_dim, args.mlp_dim, args.bits, args.num_blocks)
        else:
            _ = run_full_model(
                args.num_blocks,
                args.hidden_dim,
                args.mlp_dim,
                args.vocab_dim,
                args.bits,
            )
        elapsed = (time.time() - start) * 1e3
        peak_mem = max_rss_mb()

        print(
            f"[plaintext] run {run_id}: {elapsed:.3f} ms, mem={peak_mem:.2f} MB "
            f"mode={args.mode} blocks={args.num_blocks} hidden={args.hidden_dim} "
            f"mlp={args.mlp_dim} vocab={args.vocab_dim} bits={args.bits}"
        )

        if args.csv:
            row = (
                f"{run_id},{elapsed:.3f},{peak_mem:.2f},{args.mode},{args.num_blocks},"
                f"{args.hidden_dim},{args.mlp_dim},{args.vocab_dim},{args.bits}"
            )
            write_csv(args.csv, header, row)


if __name__ == "__main__":
    main()
