"""Generate accuracy summary for int8/int4 quantization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from quantization import (
    gelu_exact,
    layernorm_exact,
    mse,
    qkv_from_concat,
    quantized_linear,
    softmax_exact,
    softmax_approx,
    top1_mismatch,
)


def float_block_reference(
    emb: np.ndarray,
    qkv_weight: np.ndarray,
    o_weight: np.ndarray,
    fc1_weight: np.ndarray,
    fc2_weight: np.ndarray,
) -> np.ndarray:
    hidden = qkv_weight.shape[0]
    q = emb @ qkv_weight[:, :hidden]
    k = emb @ qkv_weight[:, hidden : 2 * hidden]
    v = emb @ qkv_weight[:, 2 * hidden :]
    score = q @ k / np.sqrt(hidden)
    weights = softmax_exact(np.array([score], dtype=np.float32))
    attn_out = v * weights[0]
    attn_proj = attn_out @ o_weight
    attn_resid = emb + attn_proj
    attn_norm = layernorm_exact(attn_resid)
    mlp_hidden = attn_norm @ fc1_weight
    mlp_act = gelu_exact(mlp_hidden)
    mlp_out = mlp_act @ fc2_weight
    mlp_resid = attn_norm + mlp_out
    return layernorm_exact(mlp_resid)


def quant_block_reference(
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
    weights = softmax_approx(np.array([score], dtype=np.float32))
    attn_out = v * weights[0]
    attn_proj = quantized_linear(attn_out, o_weight, bits)
    attn_resid = emb + attn_proj
    attn_norm = layernorm_exact(attn_resid)
    mlp_hidden = quantized_linear(attn_norm, fc1_weight, bits)
    mlp_act = gelu_exact(mlp_hidden)
    mlp_out = quantized_linear(mlp_act, fc2_weight, bits)
    mlp_resid = attn_norm + mlp_out
    return layernorm_exact(mlp_resid)


def summarize_metric(name: str, float_out: np.ndarray, quant_out: np.ndarray) -> str:
    error = mse(float_out, quant_out)
    mismatch = top1_mismatch(float_out, quant_out)
    return f"- {name}: mse={error:.6e}, top1_mismatch={int(mismatch)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default="The quick brown fox")
    parser.add_argument("--block-id", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("docs/accuracy_summary.md"))
    args = parser.parse_args()

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(args.text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0, 0].cpu().numpy()
        block = model.transformer.h[args.block_id]
        qkv_weight = block.attn.c_attn.weight.cpu().numpy()
        o_weight = block.attn.c_proj.weight.cpu().numpy()
        fc1_weight = block.mlp.c_fc.weight.cpu().numpy()
        fc2_weight = block.mlp.c_proj.weight.cpu().numpy()
        lm_head = model.lm_head.weight.cpu().numpy()

    hidden = qkv_weight.shape[0]
    float_q = emb @ qkv_weight[:, :hidden]
    float_k = emb @ qkv_weight[:, hidden : 2 * hidden]
    float_v = emb @ qkv_weight[:, 2 * hidden :]
    float_score = np.array([float_q @ float_k / np.sqrt(hidden)], dtype=np.float32)
    float_attn_out = float_v * softmax_exact(float_score)[0]
    float_mlp_out = (
        gelu_exact((layernorm_exact(emb + float_attn_out @ o_weight) @ fc1_weight))
    ) @ fc2_weight
    float_block = float_block_reference(
        emb, qkv_weight, o_weight, fc1_weight, fc2_weight
    )
    float_logits = emb @ lm_head.T

    lines = [
        "# Accuracy Summary",
        "",
        f"Prompt: `{args.text}`",
        f"Block: {args.block_id}",
        "",
        "## int8",
    ]

    for bits in (8, 4):
        q, k, v = qkv_from_concat(emb, qkv_weight, bits)
        score = np.array([q @ k / np.sqrt(hidden)], dtype=np.float32)
        attn_out = v * softmax_approx(score)[0]
        mlp_out = quantized_linear(
            gelu_exact(
                quantized_linear(
                    layernorm_exact(emb + quantized_linear(attn_out, o_weight, bits)),
                    fc1_weight,
                    bits,
                )
            ),
            fc2_weight,
            bits,
        )
        block_out = quant_block_reference(
            emb, qkv_weight, o_weight, fc1_weight, fc2_weight, bits
        )
        logits = quantized_linear(emb, lm_head.T, bits)

        if bits == 4:
            lines.append("")
            lines.append("## int4")

        lines.extend(
            [
                summarize_metric("Q projection", float_q, q),
                summarize_metric("K projection", float_k, k),
                summarize_metric("V projection", float_v, v),
                summarize_metric("Attention score", float_score, score),
                summarize_metric("Attention output", float_attn_out, attn_out),
                summarize_metric("MLP output", float_mlp_out, mlp_out),
                summarize_metric("Block output", float_block, block_out),
                summarize_metric("LM head logits", float_logits, logits),
            ]
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[python] wrote accuracy summary to {args.out}")


if __name__ == "__main__":
    main()
