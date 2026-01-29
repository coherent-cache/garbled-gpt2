# Garbled GPT-2 (Private Weights) Plan

This plan is built around the fancy-garbling library and uses the
`garbled-neural-network-experiments` repo as the implementation reference.
Target model: GPT-2 small. Quantization: int8 and int4 (compare accuracy).
Softmax: GC-friendly approximation implemented in GC and plaintext.

## Phase 0: Reference Extraction (small, testable)
1) Audit the reference repo for fancy-garbling patterns. (done)
    - Inputs: `/Users/rbkv2/src/garbled-neural-network-experiments`
    - Output: `docs/reference_map.md` describing OT wiring, CRT bundles,
      Garbler/Evaluator setup, TrackChannel usage, and benchmark logging.
    - Test: not applicable (documentation only).

2) Define quantization policy (int8 + int4). (done)
   - Implement quantization/dequantization in plaintext baseline.
   - Output: accuracy stats (MSE, top-1 mismatch) vs float baseline.
   - Test: deterministic fixed inputs produce reproducible outputs.

## Phase 1: Plaintext GPT-2 Baseline (small, testable)
1) Weight loading from real GPT-2 small .npy files. (done)
   - Output: validated shapes for Q/K/V/O and FC1/FC2.
   - Test: assert shapes and bias-free requirements.

2) Plaintext linear layer (quantized int8/int4). (done)
   - Output: deterministic matmul outputs.
   - Test: compare to reference Python result for fixed inputs.

3) Plaintext Q/K/V projections (block 0). (done)
   - Output: stored reference vectors for fixed inputs.
   - Test: equality vs Python reference (quantized).

4) Plaintext attention dot-product (Q·K^T). (done)
   - Output: reference scalar or vector scores.
   - Test: match direct dot-product reference.

5) Plaintext softmax approximation (GC-compatible). (done)
   - Output: approximate softmax outputs.
   - Test: bounded error vs exact softmax; match approximation across runs.

6) Plaintext MLP (FC1 + GELU approx + FC2). (done)
   - Output: reference MLP outputs.
   - Test: deterministic match vs Python reference (quantized).

7) Plaintext block (attention + MLP + residual + LayerNorm approx). (done)
   - Output: reference block output.
   - Test: match Python reference for fixed input.

## Phase 2: GC/OT Infrastructure (small, testable)
1) GC session wrapper modeled on reference repo. (done)
   - Implement `GarbledSession` helpers for CRT encode/receive.
   - Test: encode/reveal round-trip for small values.

2) Garbled linear layer (public and private weights). (done)
   - Private: `crt_encode` + `crt_mul` (OT).
   - Test: 1x1, 2x2, 4x8 matrices equal plaintext outputs.

3) GC linear benchmarks. (done)
   - Output: CSV with time, comm, OT bytes, memory.
   - Test: metrics recorded and consistent across runs.

## Phase 3: GC Attention (small, testable)
1) GC Q/K/V projections (private weights). (done)
   - Test: GC outputs == plaintext quantized outputs.

2) GC Q·K^T. (done)
   - Test: GC == plaintext dot-product.

3) GC softmax approximation. (done)
   - Test: GC approximation == plaintext approximation.

4) GC attention output (softmax x V). (done)
   - Test: GC == plaintext output.

## Phase 4: GC MLP (small, testable)
1) GC FC1. (done)
   - Test: GC == plaintext.

2) GC GELU approximation. (done)
   - Test: GC == plaintext approximation.

3) GC FC2. (done)
   - Test: GC == plaintext.

4) MLP benchmark. (done)
   - Output: CSV metrics for time/comm/memory.

## Phase 5: Full Block + Scaling (small, testable)
1) Single GPT-2 block (private weights). (done)
   - Test: GC block output == plaintext block output.

2) Two blocks. (done)
   - Test: GC == plaintext; log scaling metrics.

3) Block benchmark. (done)
   - Output: CSV metrics for int8 vs int4.

## Phase 6: Full GPT-2 Small (small, testable)
1) Embeddings + LM head (private weights). (done)
   - Test: GC logits == plaintext logits.

2) Full model benchmark. (done)
   - Output: end-to-end latency, comm, memory.
   - Compare int8 vs int4 accuracy and cost.

## Phase 7: Reporting
1) Accuracy summary (int8 vs int4, per-layer + full model). (done)
2) Performance summary (GC vs plaintext, comm, memory). (done)
3) Recommendation on quantization choice. (done)

## Phase 8: Quantized Plaintext Baseline (GC-comparable)
1) Plaintext benchmark using quantized weights (int8 only) with minimal GC-specific
   approximations.
   - Prefer exact softmax/GELU/LayerNorm where feasible; avoid GC-only polynomials.
   - Output: CSV metrics for block + full model on synthetic sizes.
   - Test: outputs stable across runs with fixed seeds.
   (done)

## Phase 9: GC vs Plaintext Overhead Report
1) Compute GC/Plaintext ratios for latency, memory, and communication.
   - Output: `docs/performance_summary.md` updated with slowdown factors.
   - Output: `docs/performance_overhead.csv` for plotting.
   (done)
2) Update GC benchmarks to report RSS and OT/setup time explicitly.
   - End-to-end time must include setup + eval + reveal.
   - Use RSS for cross-language memory comparisons.
   (done)
3) Fix timing attribution issues from review.
   - Define setup/end-to-end in projection demo path to avoid build break.
   - Ensure gc_eval_time covers all GC computation and setup_ot_time excludes it.
   (done)

## Phase 10: Scaling Study (GPT-2-like sizes)
1) Run GC + plaintext at increasing sizes (hidden 128/256/384/512, mlp=4x, vocab proxy).
   - Partial: hidden 32/64/128 block benchmarks complete; 256+ pending.
2) Plot scaling curves (latency, comm, memory) and extrapolate to GPT-2 small.
   - Partial: plots generated for hidden 32/64.

## Phase 11: End-to-End GPT-2 Small (Real Weights)
1) Plaintext GPT-2 small float baseline (PyTorch).
2) Plaintext GPT-2 small int8 baseline (same quantization policy as GC).
3) GC pipeline with real GPT-2 weights (allow imperfect approximations where needed).
   - Output: end-to-end latency, comm, memory vs plaintext baselines.
   - Partial: plaintext float/int8 complete; GC run timed out on 1 block + vocab 128.
   - Block-only GC (1 block, no LM head): hidden 128 completed (~3.67 minutes), hidden 768 completed (~15.96 hours).
   - Block-only GC (hidden 128) multi-block baselines complete (2/4 blocks).
   (in progress)

## Phase 12: Final Report + Plots
1) Consolidated report: accuracy vs overhead tradeoffs.
2) Graphs: latency/comm/memory vs size, and end-to-end comparisons.
3) Final recommendation on privacy tradeoff viability for GPT-2 small.
   (done)

## Verification Policy
- Every GC stage must match the plaintext quantized reference outputs.
- Use fixed inputs and seed for reproducibility.
- Benchmarks recorded at each phase for regression tracking.

## Softmax Strategy (GC)
- Implement GC-friendly piecewise linear exp + reciprocal normalization.
- Use identical approximation in plaintext for verification.
- Optionally evaluate a polynomial alternative if accuracy insufficient.

## Reference Docs
- `docs/fancy-garbling-reference.md` (fancy-garbling summary)
- `docs/reference_map.md` (garbled-neural-network-experiments mapping)
