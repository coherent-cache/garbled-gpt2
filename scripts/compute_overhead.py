"""Compute GC vs plaintext overhead metrics from CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_single_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if not rows:
            raise ValueError(f"No rows in {path}")
        return rows[-1]


def compute_overhead(
    gc_row: dict[str, str], pt_row: dict[str, str]
) -> list[dict[str, str]]:
    gc_wall = float(gc_row["end_to_end_ms"])
    gc_mem = float(gc_row["peak_rss_mb"])
    gc_bytes = float(gc_row["total_bytes"])

    pt_wall = float(pt_row["wall_time_ms"])
    pt_mem = float(pt_row["peak_mem_mb"])

    rows = []
    rows.append(
        {
            "metric": "end_to_end_ms",
            "gc_value": f"{gc_wall:.3f}",
            "plaintext_value": f"{pt_wall:.3f}",
            "overhead_factor": f"{gc_wall / pt_wall:.2f}",
        }
    )
    rows.append(
        {
            "metric": "peak_rss_mb",
            "gc_value": f"{gc_mem:.2f}",
            "plaintext_value": f"{pt_mem:.2f}",
            "overhead_factor": f"{gc_mem / pt_mem:.2f}",
        }
    )
    rows.append(
        {
            "metric": "total_bytes",
            "gc_value": f"{gc_bytes:.0f}",
            "plaintext_value": "0",
            "overhead_factor": "",
        }
    )
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    header = ["benchmark", "metric", "gc_value", "plaintext_value", "overhead_factor"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-gc", type=Path, required=True)
    parser.add_argument("--block-pt", type=Path, required=True)
    parser.add_argument("--full-gc", type=Path, required=True)
    parser.add_argument("--full-pt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    block_gc = read_single_row(args.block_gc)
    block_pt = read_single_row(args.block_pt)
    full_gc = read_single_row(args.full_gc)
    full_pt = read_single_row(args.full_pt)

    rows = []
    for row in compute_overhead(block_gc, block_pt):
        row["benchmark"] = "block"
        rows.append(row)
    for row in compute_overhead(full_gc, full_pt):
        row["benchmark"] = "full_model"
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, rows)
    print(f"[python] wrote overhead CSV to {args.out}")


if __name__ == "__main__":
    main()
