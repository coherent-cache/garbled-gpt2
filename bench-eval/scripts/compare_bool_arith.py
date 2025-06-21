#!/usr/bin/env python3
"""Compare Boolean vs Arithmetic micro-kernel metrics.

Reads `microkernel_results.csv` (arithmetic) and `microkernel_bool_results.csv`
(Boolean) produced by the micro-kernel benchmark binaries and outputs a CSV
`boolean_vs_arithmetic_ratios.csv` containing per-size ratios:

    rows_ratio         = rows_bool / rows_arith
    garbling_ratio     = garbling_ms_bool / garbling_ms_arith
    evaluation_ratio   = evaluation_ms_bool / evaluation_ms_arith

Usage (from workspace root):
    python bench-eval/scripts/compare_bool_arith.py

All paths are resolved relative to the *bench-eval/* directory.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # bench-eval/
ARITH_CSV = ROOT / "microkernel_results.csv"
BOOL_CSV = ROOT / "microkernel_bool_results.csv"
OUT_CSV = ROOT / "boolean_vs_arithmetic_ratios.csv"


def read_csv(path: Path) -> dict[int, dict[str, str]]:
    """Return mapping size → row dict for a simple CSV with a 'size' column."""
    if not path.exists():
        print(f"❌ Missing required CSV: {path}")
        sys.exit(1)

    mapping: dict[int, dict[str, str]] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            size = int(row["size"])
            mapping[size] = row
    return mapping


def main() -> None:
    arith = read_csv(ARITH_CSV)
    boolean = read_csv(BOOL_CSV)

    common_sizes = sorted(set(arith) & set(boolean))
    if not common_sizes:
        print("❌ No matching sizes found between arithmetic and boolean CSVs.")
        sys.exit(1)

    with OUT_CSV.open("w", newline="") as f:
        fieldnames = [
            "size",
            "rows_ratio",
            "garbling_ratio",
            "evaluation_ratio",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for size in common_sizes:
            a = arith[size]
            b = boolean[size]
            try:
                rows_ratio = float(b["rows"]) / float(a["rows"])
                garbling_ratio = float(b["garbling_ms"]) / float(a["garbling_ms"])
                evaluation_ratio = float(b["evaluation_ms"]) / float(a["evaluation_ms"])
            except (ValueError, ZeroDivisionError) as e:
                print(f"⚠️  Skipping size {size}: {e}")
                continue

            writer.writerow(
                {
                    "size": size,
                    "rows_ratio": f"{rows_ratio:.4f}",
                    "garbling_ratio": f"{garbling_ratio:.4f}",
                    "evaluation_ratio": f"{evaluation_ratio:.4f}",
                }
            )

    print(f"✅ Ratio table written to {OUT_CSV}")


if __name__ == "__main__":
    main()
