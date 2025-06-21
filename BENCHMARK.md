# Benchmarking Plan for Garbled GPT-2 (Pre-Feasibility)

This document outlines **experiments and metrics** needed to quantify the overhead of using arithmetic garbled circuits (via `fancy-garbling`) _before_ implementing the full GPT-2 model. Results obtained from this plan will inform a go/no-go decision on whether a full garbled implementation is worthwhile.

**Assumption (updated):** Model weights are public. The **user device runs as _Garbler_**, supplying its private input tokens, while the **cloud service runs as _Evaluator_**. Because the weights are already known to both parties, _no Oblivious Transfer (OT) is required_. Benchmarks therefore target garbling, evaluation, and communication costs under this trust split.

---

## Metrics to Collect (no-OT setting)

- Circuit rows (aka garbled rows / gates)
- Multiplicative depth
- Garbling time (Garbler CPU wall-clock)
- Evaluation time (Evaluator CPU wall-clock)
- Bytes sent / received (no OT setup traffic)
- Peak resident memory (RSS) per role

---

## Leaf-Level Task List

Every step below is **Easy** and can be validated in isolation.

| Step                                                                   | Description                                                                                             | Difficulty  | Confidence |
| ---------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- | ----------- | ---------- |
| **0. Instrumentation Foundations**                                     |                                                                                                         |             |            |
| 0.1                                                                    | Add feature-flag `measure` in `Cargo.toml` enabling gate-count & timer macros                           | Easy        | 95 %       |
| 0.2                                                                    | Wrap `fancy_garbling::util::current_time_millis()` in helper `Timer` struct                             | Easy        | 95 %       |
| 0.3                                                                    | Expose `ChannelStats` object (bytes_sent / received) using `TcpChannel` getters                         | Easy        | 90 %       |
| **1. Circuit-Size Estimation (offline)**                               |                                                                                                         |             |            |
| 1.1                                                                    | Write Rust helper `measure_depth_rows<F>(f) -> (usize, usize)` that runs closure under `depth_informer` | Easy        | 90 %       |
| 1.2                                                                    | Unit-test helper with a 4 × 4 matmul                                                                    | Easy        | 90 %       |
| **2. Micro-Kernel Benchmarks**                                         |                                                                                                         |             |            |
| 2.1                                                                    | Benchmark sizes: 32×32, 64×64, 128×128, 256×256                                                         | Easy        | 95 %       |
| 2.2                                                                    | Build naïve arithmetic matmul circuit for each size                                                     | Easy        | 85 %       |
| 2.3                                                                    | Record (depth, rows) to CSV                                                                             | Easy        | 90 %       |
| 2.4                                                                    | Time garbling & evaluation locally with `Dummy` backend                                                 | Easy        | 85 %       |
| **3. Two-Party Timing Benchmarks (User = Garbler, Cloud = Evaluator)** |                                                                                                         |             |            |
| 3.1                                                                    | Launch local **Garbler** process (user) and remote **Evaluator** (cloud) on port 9000                   | Easy        | 95 %       |
| 3.2                                                                    | For 128×128, run 10 warm-ups + 30 timed trials                                                          | Easy        | 90 %       |
| 3.3                                                                    | Log garbling ms, evaluation ms, TX/RX bytes (no OT), peak RSS                                           | Easy        | 85 %       |
| **4. Arithmetic vs Boolean Encoding Study**                            |                                                                                                         |             |            |
| 4.1                                                                    | Repeat Steps 2–3 for Boolean (bit-decomposed) matmul                                                    | Easy        | 80 %       |
| 4.2                                                                    | Compute ratios of rows/time/comm.                                                                       | Easy        | 85 %       |
| **5. Non-Linearity Approximation Cost**                                |                                                                                                         |             |            |
| 5.1                                                                    | Implement toy GELU poly `ax + bx³` using arithmetic gadgets                                             | Easy        | 80 %       |
| 5.2                                                                    | Measure rows/depth/garbling time for vector length 128                                                  | Easy        | 85 %       |
| **6. Scaling-Law Extrapolation**                                       |                                                                                                         |             |            |
| 6.1                                                                    | Regress rows vs matrix size → cost model                                                                | Easy        | 90 %       |
| 6.2                                                                    | Extrapolate full GPT-2 small (12 layers, d_model = 768)                                                 | Easy        | 90 %       |
| 6.3                                                                    | Table: predicted rows, garbling time, network MB                                                        | Easy        | 90 %       |
| **8. Baseline Python Timing**                                          |                                                                                                         |             |            |
| 8.1                                                                    | Run identical fixed-point matmuls in PyTorch CPU                                                        | **Done ✅** | 95 %       |
| 8.2                                                                    | Export CSV matching Rust schema                                                                         | **Done ✅** | 95 %       |
| **9. Results Synthesis**                                               |                                                                                                         |             |            |
| 9.1                                                                    | Jupyter notebook: load CSVs, plot metrics vs N                                                          | **Done ✅** | 95 %       |
| 9.2                                                                    | Markdown summary of slowdown & comms blow-up                                                            | **Done ✅** | 90 %       |
| 9.3                                                                    | Compare projected GPT-2 numbers to prior art                                                            | **Done ✅** | 80 %       |
| **10. Decision Memo**                                                  |                                                                                                         |             |            |
| 10.1                                                                   | Draft 1-page "go/no-go" memo based on findings                                                          | Easy        | 90 %       |

---

## GPT-2 Scale Matrix Operations (Step 7 Details)

**CRITICAL CORRECTION:** The primary goal of Step 7 is to benchmark matrix operations that accurately represent **single-token inference** in GPT-2. The initial analysis was flawed by a fundamental misunderstanding: it calculated costs for full matrix-matrix multiplications (e.g., `d_model × d_model × d_model`), while single-token inference primarily uses matrix-vector multiplications.

To prevent this error, all benchmarks must be framed as `input_vector × weight_matrix`. For our `(m, k, n)` matmul kernel, this means the input vector is treated as a `1 × k` matrix. Therefore, **`m` must always be 1.**

**Correct operations to benchmark:**

- **Attention Projections (Q, K, V, O):**

  - **Operation**: `input[1, 768] × weights[768, 768]`
  - **Benchmark parameters**: `m=1, k=768, n=768`
  - **Total Operations**: `1 × 768 × 768 = 589,824` (NOT `768³`)

- **Feed-Forward Layer 1 (Expansion):**

  - **Operation**: `input[1, 768] × weights[768, 3072]`
  - **Benchmark parameters**: `m=1, k=768, n=3072`
  - **Total Operations**: `1 × 768 × 3072 = 2,359,296`

- **Feed-Forward Layer 2 (Contraction):**
  - **Operation**: `input[1, 3072] × weights[3072, 768]`
  - **Benchmark parameters**: `m=1, k=3072, n=768`
  - **Total Operations**: `1 × 3072 × 768 = 2,359,296`

### Updated Sub-Tasks for Step 7:

| Step | Description                                                                                                                          | Status      |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------ | ----------- |
| 7.1  | Validate that GPT-2 single-token inference consists of matrix-vector, not matrix-matrix, operations.                                 | **Done ✅** |
| 7.2  | Extend microkernel to support rectangular matrices (`m × k × n`), ensuring `m=1` for all GPT-2 benchmarks.                           | **Done ✅** |
| 7.3  | Add intermediate scaling points (e.g., `1×512×512`, `1×1024×1024`) for regression analysis.                                          | **Done ✅** |
| 7.4  | Implement `1×768×768` benchmark (attention projection).                                                                              | **Done ✅** |
| 7.5  | Implement `1×768×3072` benchmark (feed-forward layer 1).                                                                             | **Done ✅** |
| 7.6  | Implement `1×3072×768` benchmark (feed-forward layer 2).                                                                             | **Done ✅** |
| 7.7  | Run extended benchmarks for all defined sizes and collect data (rows, time, memory, communication).                                  | **Done ✅** |
| 7.8  | **Re-calculate scaling laws** using the new, correct data. Ensure memory per operation and time per row are consistent.              | **Done ✅** |
| 7.9  | **Re-extrapolate full GPT-2 cost** based on the sum of correct component operations (4x attention + 2x FF per layer, for 12 layers). | **Done ✅** |

### Execution Phases

1. **Foundations (Steps 0–1)** – Obtain measurement hooks & verify counts.
2. **Micro-kernels (Steps 2–3)** – Gather empirical data on core matmuls.
3. **Comparative Studies (Steps 4–5)** – Understand encoding & non-linear costs.
4. **Initial Projection (Step 6)** – Preliminary model for full GPT-2.
5. **GPT-2 Scale Validation (Step 7)** – Benchmark actual GPT-2 matrix sizes for accurate extrapolation.
6. **Final Analysis (Steps 8–9)** – Model full GPT-2 and benchmark vs plaintext with improved data.
7. **Recommendation (Step 10)** – Decide whether to pursue full garbled GPT-2.

> **Notes:**
>
> 1. All networking experiments must avoid port 7000 (use 9000 or another free port).
> 2. Public weights enable deterministic circuits; future work could cache or pre-garble these circuits on the cloud side to reduce online latency, but this optimisation is _not_ benchmarked here.
