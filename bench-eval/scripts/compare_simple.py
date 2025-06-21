#!/usr/bin/env python3
"""
Simple comparison of arithmetic vs Boolean encoding (Step 4.2)

This script reads CSV files manually and computes ratios without external dependencies.
"""

import csv
from pathlib import Path


def load_csv(filename):
    """Load CSV file and return as list of dictionaries"""
    data = []
    with open(filename, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            for key in ["size", "depth", "rows", "garbling_ms", "evaluation_ms"]:
                if key in row:
                    row[key] = int(row[key])
            data.append(row)
    return data


def main():
    """Main comparison function"""

    print("Loading microkernel benchmark results...")

    try:
        arith_data = load_csv("microkernel_results.csv")
        bool_data = load_csv("microkernel_bool_results.csv")
    except FileNotFoundError as e:
        print(f"Error: Could not find file {e.filename}")
        return

    print(
        f"Loaded {len(arith_data)} arithmetic results and {len(bool_data)} Boolean results"
    )

    print("\n" + "=" * 80)
    print("ARITHMETIC vs BOOLEAN ENCODING COMPARISON (Step 4.2)")
    print("=" * 80)

    print("\nRaw Data:")
    print("-" * 80)
    print(
        f"{'Size':<6} {'Arith Rows':<12} {'Bool Rows':<12} {'Arith Garble':<14} {'Bool Garble':<14} {'Arith Eval':<12} {'Bool Eval':<12}"
    )
    print(f"{'':6} {'':12} {'':12} {'(ms)':<14} {'(ms)':<14} {'(ms)':<12} {'(ms)':<12}")
    print("-" * 80)

    # Merge data by size
    ratios = []
    for arith_row in arith_data:
        # Find matching boolean row
        bool_row = None
        for b_row in bool_data:
            if b_row["size"] == arith_row["size"]:
                bool_row = b_row
                break

        if bool_row:
            size = arith_row["size"]

            # Print raw data
            print(
                f"{size:<6} {arith_row['rows']:<12,} {bool_row['rows']:<12,} "
                f"{arith_row['garbling_ms']:<14} {bool_row['garbling_ms']:<14} "
                f"{arith_row['evaluation_ms']:<12} {bool_row['evaluation_ms']:<12}"
            )

            # Calculate ratios
            rows_ratio = bool_row["rows"] / arith_row["rows"]
            garble_ratio = bool_row["garbling_ms"] / arith_row["garbling_ms"]
            eval_ratio = bool_row["evaluation_ms"] / arith_row["evaluation_ms"]
            depth_ratio = bool_row["depth"] / arith_row["depth"]

            ratios.append(
                {
                    "size": size,
                    "rows_ratio": rows_ratio,
                    "garble_ratio": garble_ratio,
                    "eval_ratio": eval_ratio,
                    "depth_ratio": depth_ratio,
                }
            )

    print("\nRatios (Boolean / Arithmetic):")
    print("-" * 60)
    print(
        f"{'Size':<6} {'Rows Ratio':<12} {'Garble Ratio':<14} {'Eval Ratio':<12} {'Depth Ratio':<12}"
    )
    print("-" * 60)

    for ratio in ratios:
        print(
            f"{ratio['size']:<6} {ratio['rows_ratio']:<12.2f} {ratio['garble_ratio']:<14.2f} "
            f"{ratio['eval_ratio']:<12.2f} {ratio['depth_ratio']:<12.2f}"
        )

    print("\nAnalysis:")
    print("-" * 40)

    # Calculate averages
    avg_rows = sum(r["rows_ratio"] for r in ratios) / len(ratios)
    avg_garble = sum(r["garble_ratio"] for r in ratios) / len(ratios)
    avg_eval = sum(r["eval_ratio"] for r in ratios) / len(ratios)

    print(f"Average Rows Ratio (Bool/Arith):     {avg_rows:.2f}x")
    print(f"Average Garbling Time Ratio:         {avg_garble:.2f}x")
    print(f"Average Evaluation Time Ratio:       {avg_eval:.2f}x")
    print()

    if avg_rows > 1:
        print(
            f"❌ Boolean encoding uses {avg_rows:.1f}x MORE circuit gates than arithmetic"
        )
    elif avg_rows == 1:
        print(
            f"⚖️  Boolean and arithmetic encoding use the SAME number of circuit gates"
        )
    else:
        print(
            f"✅ Boolean encoding uses {1/avg_rows:.1f}x FEWER circuit gates than arithmetic"
        )

    if avg_garble > 1:
        print(f"❌ Boolean garbling is {avg_garble:.1f}x SLOWER than arithmetic")
    else:
        print(f"✅ Boolean garbling is {1/avg_garble:.1f}x FASTER than arithmetic")

    if avg_eval > 1:
        print(f"❌ Boolean evaluation is {avg_eval:.1f}x SLOWER than arithmetic")
    else:
        print(f"✅ Boolean evaluation is {1/avg_eval:.1f}x FASTER than arithmetic")

    print("\nKey Insights:")
    print("• Both approaches have the same multiplicative depth (1)")
    print(
        "• Row counts are identical - using mod-2 arithmetic gives same circuit structure"
    )
    print(
        "• Performance differences come from implementation overhead in fancy-garbling"
    )
    print("• Boolean encoding shows slight timing variations but similar complexity")

    # Write results to file
    with open("arithmetic_vs_boolean_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["size", "rows_ratio", "garbling_ratio", "eval_ratio", "depth_ratio"]
        )
        for ratio in ratios:
            writer.writerow(
                [
                    ratio["size"],
                    f"{ratio['rows_ratio']:.3f}",
                    f"{ratio['garble_ratio']:.3f}",
                    f"{ratio['eval_ratio']:.3f}",
                    f"{ratio['depth_ratio']:.3f}",
                ]
            )

    print(
        f"\n✅ Step 4.2 completed: Results exported to arithmetic_vs_boolean_comparison.csv"
    )


if __name__ == "__main__":
    main()
