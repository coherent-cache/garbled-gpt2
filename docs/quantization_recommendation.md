# Quantization Recommendation

Based on the accuracy summary in `docs/accuracy_summary.md`:

## Recommendation
- Prefer **int8** for correctness-sensitive stages. It keeps top-1 mismatch at 0
  across the measured Q/K/V, attention, block output, and LM head logits.
- Use **int4** only when size/throughput dominate and occasional top-1 mismatch
  is acceptable (notably MLP output, block output, and LM head logits).

## Rationale
- int8 MSE stays small across layers and matches top-1 decisions.
- int4 shows larger errors and top-1 mismatches for MLP, block output, and logits.
