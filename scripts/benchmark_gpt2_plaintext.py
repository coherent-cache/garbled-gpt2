"""Benchmark GPT-2 small plaintext float and int8 baselines."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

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


def float_logits(model: GPT2LMHeadModel, ids: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        logits = model(ids).logits[0, -1].cpu().numpy()
    return logits


def int8_logits(model: GPT2LMHeadModel, ids: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        emb = model.transformer.wte(ids)[0, -1].cpu().numpy()

    hidden = emb.shape[0]
    x = emb
    for block in model.transformer.h:
        qkv_weight = block.attn.c_attn.weight.detach().cpu().numpy()
        o_weight = block.attn.c_proj.weight.detach().cpu().numpy()
        fc1_weight = block.mlp.c_fc.weight.detach().cpu().numpy()
        fc2_weight = block.mlp.c_proj.weight.detach().cpu().numpy()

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
        x = layernorm_exact(mlp_resid)

    lm_head = model.lm_head.weight.detach().cpu().numpy()
    logits = quantized_linear(x, lm_head.T, 8)
    return logits


def write_csv(path: Path, header: str, row: str) -> None:
    if not path.exists():
        path.write_text(header + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default="The quick brown fox")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/benchmarks"))
    args = parser.parse_args()

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    ids = tokenizer(args.text, return_tensors="pt")["input_ids"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    float_csv = args.out_dir / "gpt2_small_plaintext_float.csv"
    int8_csv = args.out_dir / "gpt2_small_plaintext_int8.csv"

    header = "run_id,wall_time_ms,mode,text"

    for run_id in range(1, args.runs + 1):
        start = time.time()
        float_out = float_logits(model, ids)
        float_ms = (time.time() - start) * 1000.0
        _ = float_out

        start = time.time()
        int8_out = int8_logits(model, ids)
        int8_ms = (time.time() - start) * 1000.0
        _ = int8_out

        write_csv(float_csv, header, f"{run_id},{float_ms:.3f},float,{args.text}")
        write_csv(int8_csv, header, f"{run_id},{int8_ms:.3f},int8,{args.text}")

        print(f"[plaintext] float run {run_id}: {float_ms:.3f} ms")
        print(f"[plaintext] int8 run {run_id}: {int8_ms:.3f} ms")


if __name__ == "__main__":
    main()
