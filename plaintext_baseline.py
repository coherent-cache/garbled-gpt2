"""Plaintext baseline + quantisation helper.

Usage examples
--------------
Run timing baseline:
    python plaintext_baseline.py --text "The quick brown fox"

Dump quantised embedding (Q8.8) for the first token of a prompt:
    python plaintext_baseline.py --dump-embedding --text "The quick brown fox" --out embedding.npy

Dump transformer block weights:
    python plaintext_baseline.py --dump-block-weights --block-id 0 --out-dir weights/
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

from quantization import (
    attention_dot_product,
    gelu_exact,
    layernorm_exact,
    mse,
    mlp_quantized,
    qkv_from_concat,
    quantized_linear,
    softmax_exact,
    transformer_block_quantized,
    top1_mismatch,
)


def quantise_to_q88(tensor: torch.Tensor) -> np.ndarray:
    """Quantise a float32 tensor to signed-16-bit Q8.8 fixed-point."""
    return torch.round(tensor * 256).to(torch.int16).cpu().numpy()


def dump_embedding(text: str, output: Path | str) -> None:
    """Save the first-token embedding (quantised) to *output* (.npy)."""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0, 0]  # first token
        np.save(output, quantise_to_q88(emb))

    print(f"[python] wrote quantised embedding to {output}")


def dump_embeddings(text: str, output: Path | str) -> None:
    """Save quantised embeddings for *all* tokens in the prompt to *output* (.npy).

    Output shape: (n_tokens, hidden_size).
    """
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0]  # shape (seq_len, hidden)
        np.save(output, quantise_to_q88(emb))

    print(f"[python] wrote quantised embeddings for {emb.shape[0]} tokens to {output}")


def dump_transformer_block_weights(block_id: int, out_dir: Path | str) -> None:
    """Extract and quantize weights for Q, K, V, O, FC1, FC2 from a transformer block.

    Args:
        block_id: Which transformer block to extract (0-11 for GPT-2 small)
        out_dir: Directory to save the .npy weight files

    Saves files:
        {out_dir}/block_{block_id}_q.npy - Query projection weights
        {out_dir}/block_{block_id}_k.npy - Key projection weights
        {out_dir}/block_{block_id}_v.npy - Value projection weights
        {out_dir}/block_{block_id}_o.npy - Output projection weights
        {out_dir}/block_{block_id}_fc1.npy - First FFN layer weights
        {out_dir}/block_{block_id}_fc2.npy - Second FFN layer weights
    """
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True, parents=True)

    block = model.transformer.h[block_id]

    # Extract attention weights (Q, K, V are packed in c_attn)
    # c_attn contains [Q, K, V] concatenated along the output dimension
    c_attn_weight = block.attn.c_attn.weight  # shape: [hidden_size, 3 * hidden_size]
    hidden_size = c_attn_weight.shape[0]

    # Split into Q, K, V
    q_weight = c_attn_weight[:, :hidden_size]  # Query weights
    k_weight = c_attn_weight[:, hidden_size : 2 * hidden_size]  # Key weights
    v_weight = c_attn_weight[:, 2 * hidden_size :]  # Value weights

    # Output projection weights
    o_weight = block.attn.c_proj.weight  # shape: [hidden_size, hidden_size]

    # FFN weights
    fc1_weight = block.mlp.c_fc.weight  # shape: [hidden_size, 4 * hidden_size]
    fc2_weight = block.mlp.c_proj.weight  # shape: [4 * hidden_size, hidden_size]

    # Quantize and save each matrix
    weights = {
        "q": q_weight,
        "k": k_weight,
        "v": v_weight,
        "o": o_weight,
        "fc1": fc1_weight,
        "fc2": fc2_weight,
    }

    for name, weight in weights.items():
        filename = out_dir / f"block_{block_id}_{name}.npy"
        quantized = quantise_to_q88(weight)
        np.save(filename, quantized)
        print(f"[python] wrote {name} weights {weight.shape} -> {filename}")

    print(f"[python] saved all transformer block {block_id} weights to {out_dir}")


def dump_lm_head_weights(out_path: Path | str) -> None:
    """Extract and quantize GPT-2 LM head weights."""
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    lm_head_weight = model.lm_head.weight  # shape: [vocab_size, hidden_size]
    quantized = quantise_to_q88(lm_head_weight)
    np.save(out_path, quantized)
    print(f"[python] wrote lm_head weights {lm_head_weight.shape} -> {out_path}")


def run_baseline(text: str) -> None:
    """Plaintext GPT-2 forward & log timing."""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    inputs = tokenizer(text, return_tensors="pt")
    start = time.time()
    with torch.no_grad():
        _ = model(**inputs)
    elapsed = (time.time() - start) * 1e3
    print(f"[python] baseline inference: {elapsed:.1f} ms")


def run_quantization_check(text: str, bits_list: list[int], block_id: int) -> None:
    """Compare quantized linear projection vs float baseline."""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0, 0].cpu().numpy()
        block = model.transformer.h[block_id]
        c_attn_weight = block.attn.c_attn.weight
        hidden_size = c_attn_weight.shape[0]
        q_weight_float = c_attn_weight[:, :hidden_size].cpu().numpy()

    float_out = emb @ q_weight_float

    print("[python] quantization check: Q projection")
    print(f"[python] text='{text}', block={block_id}, hidden={hidden_size}")
    for bits in bits_list:
        quant_out = quantized_linear(emb, q_weight_float, bits)

        error = mse(float_out, quant_out)
        mismatch = top1_mismatch(float_out, quant_out)
        print(f"[python] int{bits}: mse={error:.6e}, top1_mismatch={int(mismatch)}")


def dump_qkv_reference(
    text: str, block_id: int, bits_list: list[int], output: Path | str
) -> None:
    """Dump Q/K/V reference vectors for a fixed input."""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0, 0].cpu().numpy()
        block = model.transformer.h[block_id]
        c_attn_weight = block.attn.c_attn.weight.cpu().numpy()

    hidden = c_attn_weight.shape[0]
    q_float = emb @ c_attn_weight[:, :hidden]
    k_float = emb @ c_attn_weight[:, hidden : 2 * hidden]
    v_float = emb @ c_attn_weight[:, 2 * hidden :]

    payload: dict[str, np.ndarray] = {
        "input_embedding": emb,
        "q_float": q_float,
        "k_float": k_float,
        "v_float": v_float,
    }

    for bits in bits_list:
        q_out, k_out, v_out = qkv_from_concat(emb, c_attn_weight, bits)
        payload[f"q_int{bits}"] = q_out
        payload[f"k_int{bits}"] = k_out
        payload[f"v_int{bits}"] = v_out

    np.savez(output, **payload)
    print(f"[python] wrote QKV reference to {output}")


def dump_attention_reference(
    text: str, block_id: int, bits_list: list[int], output: Path | str
) -> None:
    """Dump attention dot-product reference values for a fixed input."""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0, 0].cpu().numpy()
        block = model.transformer.h[block_id]
        c_attn_weight = block.attn.c_attn.weight.cpu().numpy()

    hidden = c_attn_weight.shape[0]
    q_float = emb @ c_attn_weight[:, :hidden]
    k_float = emb @ c_attn_weight[:, hidden : 2 * hidden]
    score_float = attention_dot_product(q_float, k_float)

    payload: dict[str, np.ndarray] = {
        "input_embedding": emb,
        "q_float": q_float,
        "k_float": k_float,
        "attention_score_float": np.array(score_float, dtype=np.float32),
    }

    for bits in bits_list:
        q_out, k_out, _ = qkv_from_concat(emb, c_attn_weight, bits)
        score = attention_dot_product(q_out, k_out)
        payload[f"q_int{bits}"] = q_out
        payload[f"k_int{bits}"] = k_out
        payload[f"attention_score_int{bits}"] = np.array(score, dtype=np.float32)

    np.savez(output, **payload)
    print(f"[python] wrote attention reference to {output}")


def dump_mlp_reference(
    text: str, block_id: int, bits_list: list[int], output: Path | str
) -> None:
    """Dump MLP reference vectors for a fixed input."""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0, 0].cpu().numpy()
        block = model.transformer.h[block_id]
        fc1_weight = block.mlp.c_fc.weight.cpu().numpy()
        fc2_weight = block.mlp.c_proj.weight.cpu().numpy()

    hidden_float = emb @ fc1_weight
    activated_float = gelu_exact(hidden_float)
    output_float = activated_float @ fc2_weight

    payload: dict[str, np.ndarray] = {
        "input_embedding": emb,
        "mlp_hidden_float": hidden_float,
        "mlp_output_float": output_float,
    }

    for bits in bits_list:
        output = mlp_quantized(emb, fc1_weight, fc2_weight, bits)
        payload[f"mlp_output_int{bits}"] = output

    np.savez(output, **payload)
    print(f"[python] wrote MLP reference to {output}")


def dump_block_reference(
    text: str, block_id: int, bits_list: list[int], output: Path | str
) -> None:
    """Dump full block reference vectors for a fixed input."""
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    with torch.no_grad():
        ids = tokenizer(text, return_tensors="pt")["input_ids"]
        emb = model.transformer.wte(ids)[0, 0].cpu().numpy()
        block = model.transformer.h[block_id]
        qkv_weight = block.attn.c_attn.weight.cpu().numpy()
        o_weight = block.attn.c_proj.weight.cpu().numpy()
        fc1_weight = block.mlp.c_fc.weight.cpu().numpy()
        fc2_weight = block.mlp.c_proj.weight.cpu().numpy()

    hidden = qkv_weight.shape[0]
    q_float = emb @ qkv_weight[:, :hidden]
    k_float = emb @ qkv_weight[:, hidden : 2 * hidden]
    v_float = emb @ qkv_weight[:, 2 * hidden :]
    score = attention_dot_product(q_float, k_float)
    weights = softmax_exact(np.array([score / np.sqrt(hidden)], dtype=np.float32))
    attn_out = v_float * weights[0]
    attn_proj = attn_out @ o_weight
    attn_resid = emb + attn_proj
    attn_norm = layernorm_exact(attn_resid)
    mlp_hidden = attn_norm @ fc1_weight
    mlp_act = gelu_exact(mlp_hidden)
    mlp_out = mlp_act @ fc2_weight
    mlp_resid = attn_norm + mlp_out
    output_float = layernorm_exact(mlp_resid)

    payload: dict[str, np.ndarray] = {
        "input_embedding": emb,
        "block_output_float": output_float,
    }

    for bits in bits_list:
        output = transformer_block_quantized(
            emb, qkv_weight, o_weight, fc1_weight, fc2_weight, bits
        )
        payload[f"block_output_int{bits}"] = output

    np.savez(output, **payload)
    print(f"[python] wrote block reference to {output}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--text", type=str, help="Prompt text")
    p.add_argument(
        "--dump-embedding",
        action="store_true",
        help="Write Q8.8 embedding .npy and exit",
    )
    p.add_argument("--out", type=Path, default=Path("embedding.npy"))
    p.add_argument(
        "--dump-embeddings",
        action="store_true",
        help="Write Q8.8 embeddings for all tokens (.npy) and exit",
    )
    p.add_argument(
        "--dump-block-weights",
        action="store_true",
        help="Extract transformer block weights (Q,K,V,O,FC1,FC2) and exit",
    )
    p.add_argument(
        "--dump-lm-head-weights",
        action="store_true",
        help="Extract LM head weights (vocab x hidden) and exit",
    )
    p.add_argument(
        "--block-id",
        type=int,
        default=0,
        help="Which transformer block to extract (0-11)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("weights"),
        help="Directory for weight files",
    )
    p.add_argument(
        "--quantization-check",
        action="store_true",
        help="Run int8/int4 quantization accuracy check",
    )
    p.add_argument(
        "--quantization-bits",
        type=str,
        default="8,4",
        help="Comma-separated quantization bit widths (default: 8,4)",
    )
    p.add_argument(
        "--quantization-block",
        type=int,
        default=0,
        help="Transformer block ID to use for quantization check",
    )
    p.add_argument(
        "--dump-qkv-reference",
        action="store_true",
        help="Dump Q/K/V reference vectors for a fixed input",
    )
    p.add_argument(
        "--dump-attention-reference",
        action="store_true",
        help="Dump Q·K^T attention reference values for a fixed input",
    )
    p.add_argument(
        "--dump-mlp-reference",
        action="store_true",
        help="Dump MLP reference values for a fixed input",
    )
    p.add_argument(
        "--dump-block-reference",
        action="store_true",
        help="Dump full transformer block reference values for a fixed input",
    )
    args = p.parse_args()

    if args.dump_embedding:
        if not args.text:
            p.error("--dump-embedding requires --text")
        dump_embedding(args.text, args.out)
    elif args.dump_embeddings:
        if not args.text:
            p.error("--dump-embeddings requires --text")
        dump_embeddings(args.text, args.out)
    elif args.dump_block_weights:
        dump_transformer_block_weights(args.block_id, args.out_dir)
    elif args.dump_lm_head_weights:
        dump_lm_head_weights(args.out)
    elif args.quantization_check:
        if not args.text:
            p.error("--quantization-check requires --text")
        bits_list = [int(x) for x in args.quantization_bits.split(",") if x]
        run_quantization_check(args.text, bits_list, args.quantization_block)
    elif args.dump_qkv_reference:
        if not args.text:
            p.error("--dump-qkv-reference requires --text")
        bits_list = [int(x) for x in args.quantization_bits.split(",") if x]
        dump_qkv_reference(args.text, args.quantization_block, bits_list, args.out)
    elif args.dump_attention_reference:
        if not args.text:
            p.error("--dump-attention-reference requires --text")
        bits_list = [int(x) for x in args.quantization_bits.split(",") if x]
        dump_attention_reference(
            args.text, args.quantization_block, bits_list, args.out
        )
    elif args.dump_mlp_reference:
        if not args.text:
            p.error("--dump-mlp-reference requires --text")
        bits_list = [int(x) for x in args.quantization_bits.split(",") if x]
        dump_mlp_reference(args.text, args.quantization_block, bits_list, args.out)
    elif args.dump_block_reference:
        if not args.text:
            p.error("--dump-block-reference requires --text")
        bits_list = [int(x) for x in args.quantization_bits.split(",") if x]
        dump_block_reference(args.text, args.quantization_block, bits_list, args.out)
    else:
        if not args.text:
            p.error("--text is required for baseline run")
        run_baseline(args.text)


if __name__ == "__main__":
    main()
