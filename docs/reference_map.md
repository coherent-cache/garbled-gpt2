# Reference Map: garbled-neural-network-experiments

This file maps key implementation patterns from the CNN demo repo to the
planned GPT-2 private-weight implementation. It is a living document.

Reference Repo
- Path: `/Users/rbkv2/src/garbled-neural-network-experiments`
- README: `/Users/rbkv2/src/garbled-neural-network-experiments/readme.md`

Key Patterns to Reuse

1) Quantization Pipeline
- Reference: `model/quantize.py`
- Outputs quantized weights + per-tensor scales
- GPT-2 plan: implement int8/int4 quantization with explicit scale tracking
  and deterministic rounding to ensure GC vs plaintext equality.

2) NPZ / Weight Loading
- Reference: `src/npz_loader.rs`
- Loads quantized arrays and validates shapes
- GPT-2 plan: mirror loader for .npy or NPZ with shape + scale validation

3) Matmul Gadgets + Gate Counting
- Reference: `src/matmul.rs`
- Implements quantized matmul and tracks gate counts
- GPT-2 plan: use this pattern for linear layers (Q/K/V, FC1/FC2) and log
  CMUL/ADD counts for benchmarking

4) FancyInput + CRT Bundles
- Reference: `src/neural_net.rs`, `src/util.rs`
- Uses `FancyInput` with `CrtBundle` and `BinaryBundle` to carry CRT-encoded
  values through layers.
- `encode_crt`/`decode_crt` helpers map signed i64 to CRT factors via
  `fancy_garbling::util`.
- GPT-2 plan: mirror this CRT encoding pipeline for private weights and
  evaluator inputs so GC outputs can be decoded deterministically.

5) CLI + Driver Structure
- Reference: `src/bin/garbler_cli.rs`, `src/bin/evaluator_cli.rs`,
  `scripts/driver.py`
- Separates garbler/evaluator roles and automates pipeline
- GPT-2 plan: adopt the same CLI flow with explicit roles and benchmark output

6) Benchmark Reporting
- Reference: README section "Performance Benchmarking"
- Uses CSV or summary outputs for gate counts and runtime
- GPT-2 plan: standardize CSV schema for GC time, OT bytes, memory, accuracy

7) Simple GC Layer Patterns
- Reference: `src/gc_layers.rs`, `src/transformer.rs`
- `const_vec` uses `f.constant` for public inputs.
- `matvec` uses `cmul` + `add` per term (public weights, secret activations).
- `gt_const` and `relu` use projection tables (`f.proj`) for comparisons.
- GPT-2 plan: use projection tables for GC-friendly approximations where
  possible (softmax, GELU, LayerNorm).

Gaps to Address for GPT-2
- Attention softmax (needs GC-friendly approximation)
- LayerNorm (fixed-point or approximation)
- Larger circuit sizes (streaming required)

Notes
- Keep the reference repo unmodified; treat it as canonical implementation
  guidance for fancy-garbling usage patterns.
