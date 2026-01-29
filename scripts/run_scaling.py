"""Run scaling benchmarks for GC and plaintext (block-level)."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def run_gc(hidden: int, mlp_dim: int, csv_path: Path) -> None:
    subprocess.run(
        [
            "cargo",
            "run",
            "--bin",
            "benchmark_private_block",
            "--",
            "--hidden-dim",
            str(hidden),
            "--mlp-dim",
            str(mlp_dim),
            "--runs",
            "1",
            "--csv",
            str(csv_path),
        ],
        check=True,
    )


def run_plaintext(hidden: int, mlp_dim: int, csv_path: Path) -> None:
    subprocess.run(
        [
            "uv",
            "run",
            "python",
            "scripts/benchmark_plaintext_quantized.py",
            "--mode",
            "block",
            "--num-blocks",
            "1",
            "--hidden-dim",
            str(hidden),
            "--mlp-dim",
            str(mlp_dim),
            "--runs",
            "1",
            "--bits",
            "8",
            "--csv",
            str(csv_path),
        ],
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        type=str,
        default="32,64,128",
        help="Comma-separated hidden sizes",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/benchmarks"),
    )
    args = parser.parse_args()

    sizes = [int(x) for x in args.sizes.split(",") if x]
    gc_csv = args.out_dir / "scale_gc.csv"
    pt_csv = args.out_dir / "scale_plaintext.csv"

    if gc_csv.exists():
        gc_csv.unlink()
    if pt_csv.exists():
        pt_csv.unlink()

    for hidden in sizes:
        mlp_dim = hidden * 4
        print(f"[scale] GC hidden={hidden} mlp={mlp_dim}")
        run_gc(hidden, mlp_dim, gc_csv)
        print(f"[scale] plaintext hidden={hidden} mlp={mlp_dim}")
        run_plaintext(hidden, mlp_dim, pt_csv)


if __name__ == "__main__":
    main()
