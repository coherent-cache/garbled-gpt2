"""Generate performance overhead plots from CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def plot_gc_vs_plaintext(
    gc_values: dict[str, float],
    pt_values: dict[str, float],
    title: str,
    ylabel: str,
    out_path: Path,
    value_fmt: str,
) -> None:
    labels = list(gc_values.keys())
    x = list(range(len(labels)))
    width = 0.35
    gc_data = [gc_values[label] for label in labels]
    pt_data = [pt_values[label] for label in labels]

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar([v - width / 2 for v in x], gc_data, width, label="GC", color="#35618d")
    ax.bar(
        [v + width / 2 for v in x], pt_data, width, label="Plaintext", color="#7aa25c"
    )
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=8)
    ax.set_ylim(bottom=0)

    for idx, val in enumerate(gc_data):
        ax.text(
            idx - width / 2,
            val,
            value_fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for idx, val in enumerate(pt_data):
        ax.text(
            idx + width / 2,
            val,
            value_fmt.format(val),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/plots"))
    args = parser.parse_args()

    rows = load_rows(args.csv)
    block = [row for row in rows if row["benchmark"] == "block"]
    full = [row for row in rows if row["benchmark"] == "full_model"]

    def get_values(rows: list[dict[str, str]], metric: str) -> tuple[float, float]:
        for row in rows:
            if row["metric"] == metric:
                gc_val = float(row["gc_value"])
                pt_val = float(row["plaintext_value"])
                return gc_val, pt_val
        return 0.0, 0.0

    def get_bytes(rows: list[dict[str, str]]) -> tuple[float, float]:
        for row in rows:
            if row["metric"] == "total_bytes":
                gc_val = float(row["gc_value"])
                return gc_val, 0.0
        return 0.0, 0.0

    block_latency = get_values(block, "end_to_end_ms")
    full_latency = get_values(full, "end_to_end_ms")
    plot_gc_vs_plaintext(
        {"block": block_latency[0], "full": full_latency[0]},
        {"block": block_latency[1], "full": full_latency[1]},
        "End-to-End Latency",
        "Milliseconds",
        args.out_dir / "latency_overhead.png",
        "{:.2f}",
    )

    block_mem = get_values(block, "peak_rss_mb")
    full_mem = get_values(full, "peak_rss_mb")
    plot_gc_vs_plaintext(
        {"block": block_mem[0], "full": full_mem[0]},
        {"block": block_mem[1], "full": full_mem[1]},
        "Peak RSS",
        "MB",
        args.out_dir / "memory_overhead.png",
        "{:.2f}",
    )

    block_bytes = get_bytes(block)
    full_bytes = get_bytes(full)
    plot_gc_vs_plaintext(
        {"block": block_bytes[0], "full": full_bytes[0]},
        {"block": block_bytes[1], "full": full_bytes[1]},
        "Communication (Total Bytes)",
        "Bytes",
        args.out_dir / "comm_bytes.png",
        "{:.0f}",
    )

    print(f"[python] wrote plots to {args.out_dir}")


if __name__ == "__main__":
    main()
