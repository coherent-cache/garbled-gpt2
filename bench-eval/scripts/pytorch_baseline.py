import csv
import time
from pathlib import Path

import torch

# Matrix dimensions (m, k, n) for single-token inference (mat-vec product)
# These match the dimensions used in the Rust `microkernel` benchmark.
MATRIX_SIZES = [
    # Intermediate scaling points
    (1, 256, 256),
    (1, 512, 512),
    # Attention projection
    (1, 768, 768),
    # Feed-forward layer 1
    (1, 768, 3072),
    # Feed-forward layer 2
    (1, 3072, 768),
]


def main():
    """
    Runs plaintext PyTorch matmul benchmarks for sizes relevant to GPT-2
    and saves the timing results to a CSV file.
    """
    results_path = Path("pytorch_baseline_results.csv")
    with open(results_path, "w", newline="") as csvfile:
        wtr = csv.writer(csvfile)
        # Write header matching the Rust benchmark schema for easy comparison
        wtr.writerow(["m", "k", "n", "ops", "pytorch_ms"])

        print("Running PyTorch baseline benchmarks...")

        for m, k, n in MATRIX_SIZES:
            # Use CPU for a fair comparison with the Rust CPU benchmarks
            device = torch.device("cpu")

            # Create random integer tensors to simulate fixed-point-like inputs
            # The Rust code uses small constants, so dtype and value range are comparable.
            a = torch.randint(0, 10, (m, k), dtype=torch.int16, device=device)
            b = torch.randint(0, 10, (k, n), dtype=torch.int16, device=device)

            # Perform a warm-up run to exclude one-time setup costs
            _ = torch.matmul(a.float(), b.float())

            # Time the actual execution
            start_time = time.perf_counter()
            _ = torch.matmul(a.float(), b.float())
            end_time = time.perf_counter()

            # Convert to milliseconds
            pytorch_ms = (end_time - start_time) * 1000
            ops = m * k * n

            wtr.writerow([m, k, n, ops, f"{pytorch_ms:.4f}"])

            print(f"matrix={m}x{k}x{n} ops={ops} pytorch_ms={pytorch_ms:.4f}")

    print(f"\nSuccessfully wrote PyTorch baseline results to {results_path}")


if __name__ == "__main__":
    main()
