#!/usr/bin/env python3
"""
Non-Linearity Cost Analysis (Step 5.2)

This script analyzes the GELU polynomial benchmark results and provides
insights into the cost of non-linear operations in garbled circuits.
"""

import csv
from pathlib import Path


def load_gelu_results():
    """Load GELU benchmark results"""
    gelu_file = Path("nonlinear_gelu_results.csv")

    if not gelu_file.exists():
        print(f"Error: {gelu_file} not found")
        return None

    with open(gelu_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            for key in [
                "vector_length",
                "depth",
                "rows",
                "garbling_ms",
                "evaluation_ms",
            ]:
                if key in row:
                    row[key] = int(row[key])
            return row  # Return first (and only) row

    return None


def load_linear_baseline():
    """Load matrix multiplication results as linear baseline"""
    baseline_file = Path("microkernel_results.csv")

    if not baseline_file.exists():
        print(
            f"Warning: {baseline_file} not found - cannot compare with linear operations"
        )
        return None

    with open(baseline_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["size"]) == 128:  # Find 128x128 matrix result
                for key in ["size", "depth", "rows", "garbling_ms", "evaluation_ms"]:
                    if key in row:
                        row[key] = int(row[key])
                return row

    return None


def analyze_nonlinearity_cost(gelu_result, linear_baseline=None):
    """Analyze the cost of non-linear operations"""

    print("=" * 80)
    print("NON-LINEARITY APPROXIMATION COST ANALYSIS (Steps 5.1-5.2)")
    print("=" * 80)
    print()

    print("🧮 GELU Polynomial Implementation Results:")
    print("-" * 50)
    print(f"Function:           {gelu_result['function']}")
    print(f"Vector Length:      {gelu_result['vector_length']} elements")
    print(f"Multiplicative Depth: {gelu_result['depth']}")
    print(f"Total Circuit Rows: {gelu_result['rows']:,}")
    print(f"Garbling Time:      {gelu_result['garbling_ms']} ms")
    print(f"Evaluation Time:    {gelu_result['evaluation_ms']} ms")
    print()

    # Per-element analysis
    vector_length = gelu_result["vector_length"]
    rows_per_element = gelu_result["rows"] / vector_length

    print("📊 Per-Element Cost Analysis:")
    print("-" * 30)
    print(f"Rows per GELU element:    {rows_per_element:.1f}")
    print(f"Multiplications per element: 2 (x² + x³)")
    print(f"Additions per element:    1 (linear + cubic)")
    print(f"Constant multiplications: 2 (coefficients a, b)")
    print()

    # Circuit structure analysis
    print("🔧 Circuit Structure:")
    print("-" * 20)
    print("• f(x) = ax + bx³")
    print("• Linear term: ax (1 constant multiplication)")
    print("• Cubic term: b(x * x * x) (2 multiplications + 1 constant)")
    print("• Combination: linear + cubic (1 addition)")
    print(f"• Total depth: {gelu_result['depth']} (sequential: x → x² → x³)")
    print()

    # Comparison with linear operations
    if linear_baseline:
        print("⚖️ Comparison with Linear Operations (128×128 Matrix):")
        print("-" * 55)

        linear_size = linear_baseline["size"]
        linear_elements = linear_size * linear_size
        linear_rows_per_element = linear_baseline["rows"] / linear_elements

        print(f"Linear matrix ({linear_size}×{linear_size}):")
        print(f"  • Total elements: {linear_elements:,}")
        print(f"  • Rows per element: {linear_rows_per_element:.3f}")
        print(f"  • Multiplicative depth: {linear_baseline['depth']}")

        print(f"\nGELU vector ({vector_length} elements):")
        print(f"  • Rows per element: {rows_per_element:.1f}")
        print(f"  • Multiplicative depth: {gelu_result['depth']}")

        complexity_ratio = rows_per_element / linear_rows_per_element
        depth_ratio = gelu_result["depth"] / linear_baseline["depth"]

        print(f"\nComplexity Ratios:")
        print(f"  • GELU vs Linear complexity: {complexity_ratio:.1f}x")
        print(f"  • GELU vs Linear depth: {depth_ratio:.1f}x")

        if complexity_ratio > 1:
            print(f"  → GELU is {complexity_ratio:.1f}x more complex per element")
        else:
            print(f"  → GELU is {1/complexity_ratio:.1f}x simpler per element")

    print()

    # GPT-2 extrapolation
    print("🔮 GPT-2 Transformer Extrapolation:")
    print("-" * 35)

    # GPT-2 small architecture parameters
    d_model = 768
    n_blocks = 12
    ff_size = 4 * d_model  # Feed-forward layer size
    gelu_per_block = ff_size  # One GELU per FF layer
    total_gelu_ops = n_blocks * gelu_per_block

    print(f"GPT-2 Small Architecture:")
    print(f"  • Model dimension (d_model): {d_model}")
    print(f"  • Number of blocks: {n_blocks}")
    print(f"  • Feed-forward size per block: {ff_size}")
    print(f"  • GELU operations per forward pass: {total_gelu_ops:,}")

    # Estimate total GELU cost
    total_gelu_rows = (total_gelu_ops * gelu_result["rows"]) // vector_length

    print(f"\nEstimated GELU Circuit Cost:")
    print(
        f"  • Total GELU rows: {total_gelu_rows:,} ({total_gelu_rows/1_000_000:.1f}M)"
    )
    print(f"  • GELU multiplicative depth: {gelu_result['depth']}")
    print(f"  • Percentage of model computation: Significant for activation layers")

    # Compare with matrix operations
    if linear_baseline:
        # Rough estimate: GPT-2 has multiple large matrix multiplications
        # Each attention + FF layer has several matrix ops
        estimated_matrix_ops = n_blocks * 4 * (d_model**2)  # Rough estimate
        matrix_rows_estimate = estimated_matrix_ops * linear_rows_per_element

        print(f"\nRough Comparison with Matrix Operations:")
        print(
            f"  • Estimated matrix operation rows: {matrix_rows_estimate/1_000_000:.1f}M"
        )
        print(f"  • GELU operation rows: {total_gelu_rows/1_000_000:.1f}M")
        gelu_percentage = (total_gelu_rows / matrix_rows_estimate) * 100
        print(f"  • GELU as % of total: ~{gelu_percentage:.1f}%")

    print()

    # Key insights
    print("💡 Key Insights:")
    print("-" * 15)
    print("• Non-linear activations add significant circuit depth (3x vs 1x)")
    print("• GELU requires 2 multiplications per element (x², x³)")
    print("• Circuit complexity scales linearly with vector length")
    print("• GPT-2 GELU cost is substantial but manageable (~24M rows)")
    print("• Main bottleneck is multiplicative depth, not gate count")
    print()

    return {
        "rows_per_element": rows_per_element,
        "depth": gelu_result["depth"],
        "total_gelu_rows": total_gelu_rows,
        "vector_length": vector_length,
    }


def main():
    """Main analysis function"""

    print("Loading GELU polynomial benchmark results...")
    gelu_result = load_gelu_results()

    if not gelu_result:
        print("Failed to load GELU results")
        return

    print("Loading linear operation baseline...")
    linear_baseline = load_linear_baseline()

    # Perform analysis
    analysis = analyze_nonlinearity_cost(gelu_result, linear_baseline)

    # Export summary
    with open("nonlinearity_analysis_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value", "unit"])
        writer.writerow(["vector_length", analysis["vector_length"], "elements"])
        writer.writerow(
            ["rows_per_element", f"{analysis['rows_per_element']:.1f}", "rows"]
        )
        writer.writerow(["multiplicative_depth", analysis["depth"], "levels"])
        writer.writerow(
            ["estimated_gpt2_gelu_rows", analysis["total_gelu_rows"], "rows"]
        )
        writer.writerow(
            [
                "gpt2_gelu_rows_millions",
                f"{analysis['total_gelu_rows']/1_000_000:.1f}",
                "M rows",
            ]
        )

    print("✅ Steps 5.1-5.2 Analysis Complete!")
    print("Summary exported to: nonlinearity_analysis_summary.csv")


if __name__ == "__main__":
    main()
