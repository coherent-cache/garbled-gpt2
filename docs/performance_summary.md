# Performance Summary

This summary reports the latest small-size GC benchmarks run locally. These are
not GPT-2 scale; they are sanity checks for correctness and relative costs.

## Block Benchmark (hidden=2, mlp=3, runs=1)
- Garbler: wall=170.538 ms, garble=64.925 ms, gc_eval=61.630 ms, reveal=1.137 ms
- Setup/OT: 2.157 ms, end-to-end=64.924 ms
- Peak RSS: 8.70 MB
- Total bytes: 96,828 (both directions)
- Plaintext int8 (exact ops): wall=1.601 ms, peak_rss=31.09 MB
- Overhead ratios in table below

## Full Model Benchmark (2 blocks, hidden=2, mlp=3, vocab=5, runs=1)
- Garbler: wall=205.996 ms, garble=120.759 ms, gc_eval=112.396 ms, reveal=2.205 ms
- Setup/OT: 5.453 ms, end-to-end=120.054 ms
- Peak RSS: 8.75 MB
- Total bytes: 204,150 (both directions)
- Plaintext int8 (exact ops): wall=1.871 ms, peak_rss=32.84 MB
- Overhead ratios in table below

## Overhead Ratios (GC/Plaintext)
| Benchmark | End-to-end (x) | Peak RSS (x) | Total bytes |
| --- | --- | --- | --- |
| Block | 40.55x | 0.28x | 96,828 |
| Full model | 64.17x | 0.27x | 204,150 |

Notes
- Swanky reports a security warning for arithmetic projection gates.
- CSVs: `docs/benchmarks/block_{garbler,evaluator}.csv`, `docs/benchmarks/full_model_{garbler,evaluator}.csv`
- Overhead CSV: `docs/performance_overhead.csv`
- Plots: `docs/plots/latency_overhead.png`, `docs/plots/memory_overhead.png`, `docs/plots/comm_bytes.png`
- Memory uses RSS for cross-language comparison; jemalloc allocated metrics remain in CSV for GC.
- GC metrics are reported per-role (garbler/evaluator); totals use end-to-end timings and combined bytes.

## Scaling Study (block, int8)
- Sizes run: hidden=32,64,128 (mlp=4x)
- CSVs: `docs/benchmarks/scale_gc_{garbler,evaluator}.csv`, `docs/benchmarks/scale_plaintext.csv`
- Plots: `docs/plots/scaling_latency.png`, `docs/plots/scaling_memory.png`, `docs/plots/scaling_comm.png`

## GPT-2 Small Baselines (real weights)
- Plaintext float (PyTorch): 1495.753 ms
- Plaintext int8 (exact ops): 798.138 ms
- GC real-weight run (1 block, vocab 128) exceeded 60-minute timeout
- GC block-only run (1 block, no LM head, hidden 128):
  - end-to-end=198,616.665 ms (~3.31 minutes)
  - setup/OT=37,087.786 ms, gc_eval=161,475.100 ms, reveal=53.780 ms
  - peak RSS=273.32 MB
  - total bytes=346,102,000
- GC block-only run (1 block, no LM head, hidden 768) completed:
  - end-to-end=54,305,010.477 ms (~15.1 hours)
  - setup/OT=54,304,684.165 ms, reveal=326.311 ms
  - peak RSS=2054.28 MB
  - total bytes=12,363,068,400

## GPT-2 Small Overhead (real weights)
- GC block-only (hidden 768) vs float GPT-2: ~36,316x slower
- GC block-only (hidden 768) vs int8 GPT-2: ~68,056x slower
- Note: GC result is a single block without LM head; plaintext is full model.

## GPT-2 Small (sliced weights, hidden 128)
- Plaintext int8 (2 blocks): 20.693 ms
- Plaintext int8 (4 blocks): 41.207 ms
- GC block-only (2 blocks, no LM head): end-to-end=395,601.731 ms (~6.59 minutes)
- GC block-only (4 blocks, no LM head): end-to-end=766,112.902 ms (~12.77 minutes)
- Communication (2 blocks): 692,060,864 bytes
- Communication (4 blocks): 1,383,978,592 bytes
- Peak RSS: 314.55 MB (2 blocks), 309.87 MB (4 blocks)

## GPT-2 Small (sliced weights) Overhead Ratios
| Blocks | End-to-end (GC/Plaintext) |
| --- | --- |
| 2 | 19,118x |
| 4 | 18,592x |
