"""Plot scaling curves for GC vs plaintext."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def load_gc(path: Path) -> dict[int, dict[str, float]]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    data: dict[int, dict[str, float]] = {}
    for row in rows:
        hidden = int(row["input_size"])
        data[hidden] = {
            "end_to_end_ms": float(row["end_to_end_ms"]),
            "peak_rss_mb": float(row["peak_rss_mb"]),
            "total_bytes": float(row["total_bytes"]),
        }
    return data


def load_plaintext(path: Path) -> dict[int, dict[str, float]]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    data: dict[int, dict[str, float]] = {}
    for row in rows:
        hidden = int(row["hidden_dim"])
        data[hidden] = {
            "end_to_end_ms": float(row["wall_time_ms"]),
            "peak_rss_mb": float(row["peak_mem_mb"]),
            "total_bytes": 0.0,
        }
    return data


def plot_metric(
    sizes: list[int],
    gc_vals: list[float],
    pt_vals: list[float],
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(sizes, gc_vals, marker="o", label="GC", color="#35618d")
    ax.plot(sizes, pt_vals, marker="o", label="Plaintext", color="#7aa25c")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Hidden size")
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gc", type=Path, required=True)
    parser.add_argument("--pt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/plots"))
    args = parser.parse_args()

    gc = load_gc(args.gc)
    pt = load_plaintext(args.pt)
    sizes = sorted(set(gc.keys()) & set(pt.keys()))

    gc_latency = [gc[size]["end_to_end_ms"] for size in sizes]
    pt_latency = [pt[size]["end_to_end_ms"] for size in sizes]
    plot_metric(
        sizes,
        gc_latency,
        pt_latency,
        "Scaling: End-to-End Latency",
        "Milliseconds",
        args.out_dir / "scaling_latency.png",
    )

    gc_mem = [gc[size]["peak_rss_mb"] for size in sizes]
    pt_mem = [pt[size]["peak_rss_mb"] for size in sizes]
    plot_metric(
        sizes,
        gc_mem,
        pt_mem,
        "Scaling: Peak RSS",
        "MB",
        args.out_dir / "scaling_memory.png",
    )

    gc_bytes = [gc[size]["total_bytes"] for size in sizes]
    pt_bytes = [0.0 for _ in sizes]
    plot_metric(
        sizes,
        gc_bytes,
        pt_bytes,
        "Scaling: Communication",
        "Bytes",
        args.out_dir / "scaling_comm.png",
    )

    print(f"[python] wrote scaling plots to {args.out_dir}")


if __name__ == "__main__":
    main()
