"""Benchmark reduced-dim GPT-2 blocks using dumped real weights."""

from __future__ import annotations

import argparse
import time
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


def load_q88(path: Path, rows: int, cols: int) -> np.ndarray:
    arr = np.load(path)
    sliced = arr[:rows, :cols]
    return sliced.astype(np.float32) / 256.0


def load_embedding(path: Path, hidden: int) -> np.ndarray:
    emb = np.load(path)
    return (emb[:hidden].astype(np.float32) / 256.0).copy()


def block_float(
    x: np.ndarray,
    qkv_weight: np.ndarray,
    o_weight: np.ndarray,
    fc1_weight: np.ndarray,
    fc2_weight: np.ndarray,
) -> np.ndarray:
    hidden = qkv_weight.shape[0]
    q = x @ qkv_weight[:, :hidden]
    k = x @ qkv_weight[:, hidden : 2 * hidden]
    v = x @ qkv_weight[:, 2 * hidden :]
    score = q @ k / np.sqrt(hidden)
    weights = softmax_exact(np.array([score], dtype=np.float32))
    attn_out = v * weights[0]
    attn_proj = attn_out @ o_weight
    attn_resid = x + attn_proj
    attn_norm = layernorm_exact(attn_resid)
    mlp_hidden = attn_norm @ fc1_weight
    mlp_act = gelu_exact(mlp_hidden)
    mlp_out = mlp_act @ fc2_weight
    mlp_resid = attn_norm + mlp_out
    return layernorm_exact(mlp_resid)


def block_int8(
    x: np.ndarray,
    qkv_weight: np.ndarray,
    o_weight: np.ndarray,
    fc1_weight: np.ndarray,
    fc2_weight: np.ndarray,
) -> np.ndarray:
    hidden = qkv_weight.shape[0]
    q, k, v = qkv_from_concat(x, qkv_weight, 8)
    score = q @ k / np.sqrt(hidden)
    weights = softmax_exact(np.array([score], dtype=np.float32))
    attn_out = v * weights[0]
    attn_proj = quantized_linear(attn_out, o_weight, 8)
    attn_resid = x + attn_proj
    attn_norm = layernorm_exact(attn_resid)
    mlp_hidden = quantized_linear(attn_norm, fc1_weight, 8)
    mlp_act = gelu_exact(mlp_hidden)
    mlp_out = quantized_linear(mlp_act, fc2_weight, 8)
    mlp_resid = attn_norm + mlp_out
    return layernorm_exact(mlp_resid)


def write_csv(path: Path, header: str, row: str) -> None:
    if not path.exists():
        path.write_text(header + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--embedding", type=Path, default=Path("embedding.npy"))
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--mlp-dim", type=int, default=512)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--mode", choices=["float", "int8"], default="int8")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    header = "run_id,wall_time_ms,mode,hidden_dim,mlp_dim,num_blocks"
    for run_id in range(1, args.runs + 1):
        x = load_embedding(args.embedding, args.hidden_dim)
        start = time.time()
        for block_idx in range(args.num_blocks):
            q = load_q88(
                args.weights_dir / f"block_{block_idx}_q.npy",
                args.hidden_dim,
                args.hidden_dim,
            )
            k = load_q88(
                args.weights_dir / f"block_{block_idx}_k.npy",
                args.hidden_dim,
                args.hidden_dim,
            )
            v = load_q88(
                args.weights_dir / f"block_{block_idx}_v.npy",
                args.hidden_dim,
                args.hidden_dim,
            )
            o = load_q88(
                args.weights_dir / f"block_{block_idx}_o.npy",
                args.hidden_dim,
                args.hidden_dim,
            )
            qkv = np.concatenate([q, k, v], axis=1)
            fc1 = load_q88(
                args.weights_dir / f"block_{block_idx}_fc1.npy",
                args.hidden_dim,
                args.mlp_dim,
            )
            fc2 = load_q88(
                args.weights_dir / f"block_{block_idx}_fc2.npy",
                args.mlp_dim,
                args.hidden_dim,
            )

            if args.mode == "float":
                x = block_float(x, qkv, o, fc1, fc2)
            else:
                x = block_int8(x, qkv, o, fc1, fc2)

        elapsed = (time.time() - start) * 1000.0
        print(
            f"[plaintext-sliced] {args.mode} run {run_id}: {elapsed:.3f} ms "
            f"hidden={args.hidden_dim} mlp={args.mlp_dim} blocks={args.num_blocks}"
        )
        write_csv(
            args.out,
            header,
            f"{run_id},{elapsed:.3f},{args.mode},{args.hidden_dim},{args.mlp_dim},{args.num_blocks}",
        )


if __name__ == "__main__":
    main()
