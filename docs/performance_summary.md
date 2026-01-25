# Performance Summary

This summary reports the latest small-size GC benchmarks run locally. These are
not GPT-2 scale; they are sanity checks for correctness and relative costs.

## Block Benchmark (hidden=2, mlp=3, runs=1)
- Garbler: wall=106.570 ms, garble=41.457 ms, eval=38.916 ms, reveal=0.812 ms
- Evaluator: wall=106.494 ms, eval=38.898 ms, reveal=0.773 ms
- Total bytes: 96,828 (both directions)

## Full Model Benchmark (2 blocks, hidden=2, mlp=3, vocab=5, runs=1)
- Garbler: wall=155.365 ms, garble=90.948 ms, eval=7.555 ms, reveal=2.585 ms
- Evaluator: wall=154.752 ms, eval=7.574 ms, reveal=1.814 ms
- Total bytes: 204,150 (both directions)

Notes
- Swanky reports a security warning for arithmetic projection gates.
- CSVs: `docs/benchmarks/block_{garbler,evaluator}.csv`, `docs/benchmarks/full_model_{garbler,evaluator}.csv`
