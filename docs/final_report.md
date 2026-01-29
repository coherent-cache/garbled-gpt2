# Final Report: Garbled GPT-2 Private Weights

## Scope
This report evaluates the performance overhead of garbled circuits (GC) for GPT-2 small with private weights, compared to plaintext inference with int8 quantization. The GC pipeline uses fancy-garbling with CRT bundles and OT for private weights, and is validated against plaintext references at each stage.

## Methodology
- Plaintext baselines
  - GPT-2 small float baseline (PyTorch).
  - GPT-2 small int8 baseline using the same quantization policy as GC.
  - Reduced-dimension (sliced) int8 baselines using real GPT-2 weights for hidden=128.
- GC benchmarks
  - Synthetic scaling (hidden=32/64/128).
  - Real-weight block-only runs (hidden=128 and hidden=768), no LM head.
  - End-to-end timing includes setup/OT + GC eval + reveal.
  - Memory uses RSS for cross-language comparability; communication is total bytes sent+received.

## Key Results
### Plaintext GPT-2 Small
- Float GPT-2: 1495.753 ms
- Int8 GPT-2: 798.138 ms

### GC Real-Weight Block-Only
- Hidden 768, 1 block, no LM head
  - End-to-end: 54,305,010 ms (~15.1 hours)
  - Setup/OT: 54,304,684 ms
  - Peak RSS: 2054.28 MB
  - Total bytes: 12,363,068,400

- Hidden 128 (sliced weights), no LM head
  - 2 blocks: 408,773 ms (~6.81 min)
  - 4 blocks: 829,498 ms (~13.82 min)
  - Communication scales roughly linearly with blocks

### Overhead Ratios
- GC block-only (hidden 768) vs float GPT-2: ~36,316x slower
- GC block-only (hidden 768) vs int8 GPT-2: ~68,056x slower
- GC sliced (hidden 128): ~19,754x to ~20,130x slower (2–4 blocks)

## Findings
- **Setup/OT dominates** GC runtime at scale. GC eval is negligible compared to OT and input/weight encoding.
- **Communication cost is massive**, reaching 12.36 GB for a single full-width block.
- **Memory is large but not the primary bottleneck**. RSS peaks at ~2.05 GB for the full block run.
- **LM head is infeasible at full vocab** in GC on this machine. Even block-only is hours-long.

## Conclusion
GC provides private-weight inference but introduces extreme overheads at GPT-2 small scale. With current tooling and OT protocols, end-to-end GC inference is not practical: the bottleneck is OT/garbling and communication rather than evaluation itself.

## Recommendations
1. Treat GC for GPT-2 small as **infeasible without major protocol changes** (e.g., OT optimizations, packing, or alternative MPC schemes).
2. If privacy is mandatory, consider:
   - Smaller models or distilled architectures.
   - Hybrid approaches (split inference, secure enclaves, or trusted execution).
3. Use GC only for **small, latency-tolerant** workloads or as a research prototype.

## Artifacts
- Performance summary: `docs/performance_summary.md`
- Overhead CSV: `docs/performance_overhead.csv`
- Plots: `docs/plots/*.png`
