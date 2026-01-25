# fancy-garbling Reference Notes

These notes summarize key points from the upstream fancy-garbling documentation
for quick reference when implementing garbled GPT-2 with private weights.

Source
- README: `/Users/rbkv2/.cargo/git/checkouts/swanky-5da08cbc633fe94e/439f721/fancy-garbling/README.md`
- API docs: https://galoisinc.github.io/swanky/fancy_garbling

Key Concepts
- Streaming garbling: gates are garbled and sent as they are produced; circuits
  do not need to be materialized in memory.
- Arithmetic garbling (BMR16): free addition for large moduli, multiplication
  is the primary cost driver.
- Semi-honest two-party protocol is implemented in `twopac`, with OT handled
  by ocelot.

Usage Patterns
- Model the computation using the Fancy DSL; evaluation is streamed as the DSL
  is executed.
- Inputs
  - Garbler: `crt_encode(value, modulus)` for known private values.
  - Evaluator: `crt_receive(modulus)` for OT-received inputs.
- Operations
  - Addition is free: `crt_add`.
  - Private multiplication: `crt_mul` (OT-backed).
- Public constants: `crt_cmul` for constant multiplication.
- Bundles + encoding helpers (from reference repo)
  - Use `CrtBundle`/`BinaryBundle` to group wires per value.
  - `fancy_garbling::util::{crt_factor, crt_inv_factor}` used to encode/decode
    signed values to CRT factors for deterministic round trips.
- Lookup/projection gates
  - `f.proj` provides a table-lookup gate (used for comparisons, ReLU).
  - Useful for GC-friendly approximations (softmax, GELU, LayerNorm) when a
    small LUT is acceptable.
  - Swanky emits a security warning for arithmetic projection gates; treat
    proj-based approximations as experimental until addressed.

Implementation Implications for GPT-2
- Favor arithmetic circuits (CRT bundles) for linear layers and dot-products.
- Reduce multiplication gate count via quantization and careful ordering.
- Implement softmax via GC-friendly approximation to control circuit size.
