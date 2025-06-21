#!/usr/bin/env python3
"""
Scaling-Law Extrapolation Analysis (Steps 6.1-6.3)

This script performs regression analysis on microkernel benchmark results
to derive cost models and extrapolate to full GPT-2 requirements.
"""

import csv
import math
from pathlib import Path


def load_microkernel_data():
    """Load matrix multiplication microkernel results"""
    data_file = Path("microkernel_results.csv")

    if not data_file.exists():
        print(f"Error: {data_file} not found")
        return None

    data = []
    with open(data_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            for key in ["size", "depth", "rows", "garbling_ms", "evaluation_ms"]:
                if key in row:
                    row[key] = int(row[key])
            data.append(row)

    return data


def load_nonlinearity_data():
    """Load GELU non-linearity results"""
    data_file = Path("nonlinear_gelu_results.csv")

    if not data_file.exists():
        print(f"Warning: {data_file} not found - using default GELU estimates")
        return None

    with open(data_file, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key in [
                "vector_length",
                "depth",
                "rows",
                "garbling_ms",
                "evaluation_ms",
            ]:
                if key in row:
                    row[key] = int(row[key])
            return row  # Return first row

    return None


def linear_regression(x_vals, y_vals):
    """Simple linear regression: y = ax + b"""
    n = len(x_vals)
    sum_x = sum(x_vals)
    sum_y = sum(y_vals)
    sum_xy = sum(x * y for x, y in zip(x_vals, y_vals))
    sum_x2 = sum(x * x for x in x_vals)

    # Calculate slope (a) and intercept (b)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x * sum_x)
    b = (sum_y - a * sum_x) / n

    # Calculate R-squared
    y_mean = sum_y / n
    ss_tot = sum((y - y_mean) ** 2 for y in y_vals)
    ss_res = sum((y - (a * x + b)) ** 2 for x, y in zip(x_vals, y_vals))
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return a, b, r_squared


def polynomial_regression_n3(sizes, rows_data):
    """Fit to O(n³) model: rows = a * n³ + b"""
    # Transform sizes to n³
    n3_vals = [size**3 for size in sizes]

    # Use linear regression on transformed data
    a, b, r_squared = linear_regression(n3_vals, rows_data)

    return a, b, r_squared


def analyze_scaling_laws(microkernel_data):
    """Step 6.1: Regress rows vs matrix size → cost model"""

    print("=" * 80)
    print("SCALING-LAW EXTRAPOLATION ANALYSIS (Steps 6.1-6.3)")
    print("=" * 80)
    print()

    print("📊 Step 6.1: Regression Analysis - Rows vs Matrix Size")
    print("-" * 55)

    # Extract data for regression
    sizes = [row["size"] for row in microkernel_data]
    rows = [row["rows"] for row in microkernel_data]
    garbling_times = [row["garbling_ms"] for row in microkernel_data]
    eval_times = [row["evaluation_ms"] for row in microkernel_data]

    print("Matrix multiplication benchmark data:")
    for i, row in enumerate(microkernel_data):
        print(
            f"  {row['size']}×{row['size']}: {row['rows']:,} rows, "
            f"{row['garbling_ms']}ms garbling, {row['evaluation_ms']}ms eval"
        )
    print()

    # Fit O(n³) model for matrix multiplication (expected theoretical complexity)
    a_n3, b_n3, r2_n3 = polynomial_regression_n3(sizes, rows)

    print("Cost Model Regression Results:")
    print(f"  Model: rows = {a_n3:.6f} × n³ + {b_n3:.1f}")
    print(f"  R-squared: {r2_n3:.4f}")
    print(f"  Theoretical complexity: O(n³) for naive matrix multiplication")

    # Validate model predictions
    print("\nModel Validation:")
    for size in sizes:
        predicted = a_n3 * (size**3) + b_n3
        actual = next(row["rows"] for row in microkernel_data if row["size"] == size)
        error_pct = abs(predicted - actual) / actual * 100
        print(
            f"  {size}×{size}: predicted={predicted:.0f}, actual={actual}, error={error_pct:.1f}%"
        )

    # Fit timing models
    a_garb, b_garb, r2_garb = linear_regression(
        [r["rows"] for r in microkernel_data], garbling_times
    )
    a_eval, b_eval, r2_eval = linear_regression(
        [r["rows"] for r in microkernel_data], eval_times
    )

    print(f"\nTiming Models:")
    print(
        f"  Garbling: time_ms = {a_garb:.6f} × rows + {b_garb:.1f} (R²={r2_garb:.3f})"
    )
    print(
        f"  Evaluation: time_ms = {a_eval:.6f} × rows + {b_eval:.1f} (R²={r2_eval:.3f})"
    )

    return {
        "matrix_cost_coeff": a_n3,
        "matrix_cost_offset": b_n3,
        "matrix_r2": r2_n3,
        "garbling_coeff": a_garb,
        "garbling_offset": b_garb,
        "eval_coeff": a_eval,
        "eval_offset": b_eval,
    }


def extrapolate_gpt2(cost_model, gelu_data=None):
    """Step 6.2: Extrapolate full GPT-2 small (12 layers, d_model = 768)"""

    print("\n🔮 Step 6.2: GPT-2 Small Extrapolation")
    print("-" * 40)

    # GPT-2 small architecture
    d_model = 768
    n_heads = 12
    n_layers = 12
    d_ff = 4 * d_model  # 3072
    vocab_size = 50257
    max_seq_len = 1024

    print("GPT-2 Small Architecture:")
    print(f"  • Model dimension (d_model): {d_model}")
    print(f"  • Number of heads: {n_heads}")
    print(f"  • Number of layers: {n_layers}")
    print(f"  • Feed-forward dimension: {d_ff}")
    print(f"  • Vocabulary size: {vocab_size}")
    print(f"  • Max sequence length: {max_seq_len}")
    print()

    # Estimate matrix operations per layer
    # Each transformer layer has:
    # 1. Self-attention: Q, K, V projections + output projection
    # 2. Feed-forward: 2 linear layers

    # For sequence length = 1 (single token inference)
    seq_len = 1

    # Per layer matrix operations (for seq_len=1):
    attention_ops = [
        ("Q projection", d_model, d_model),
        ("K projection", d_model, d_model),
        ("V projection", d_model, d_model),
        ("Attention output", d_model, d_model),
    ]

    ff_ops = [
        ("FF layer 1", d_model, d_ff),
        ("FF layer 2", d_ff, d_model),
    ]

    # Per layer cost calculation
    layer_rows = 0
    layer_ops_detail = []

    print("Per-Layer Operation Analysis:")
    for name, m, n in attention_ops + ff_ops:
        # Use smaller dimension for cost (since we're doing vector-matrix mult)
        cost_size = min(m, n)
        if m != n:
            # For non-square matrices, estimate cost based on larger dimension
            cost_size = max(m, n)

        # Use cost model: rows = a * n³ + b (treating as n×n for simplicity)
        op_rows = (
            cost_model["matrix_cost_coeff"] * (cost_size**3)
            + cost_model["matrix_cost_offset"]
        )
        layer_rows += op_rows
        layer_ops_detail.append((name, m, n, cost_size, op_rows))
        print(f"  • {name}: {m}×{n} → cost_size={cost_size} → {op_rows:,.0f} rows")

    print(f"  Total per layer: {layer_rows:,.0f} rows")

    # Add GELU costs
    gelu_rows_per_layer = 0
    if gelu_data:
        gelu_ops_per_layer = d_ff  # One GELU per FF layer
        gelu_rows_per_element = gelu_data["rows"] / gelu_data["vector_length"]
        gelu_rows_per_layer = gelu_ops_per_layer * gelu_rows_per_element
        print(
            f"  • GELU activations: {gelu_ops_per_layer} ops × {gelu_rows_per_element:.1f} rows/op = {gelu_rows_per_layer:,.0f} rows"
        )
        layer_rows += gelu_rows_per_layer

    # Total model costs
    total_layers_rows = layer_rows * n_layers

    # Add embedding costs (simplified)
    embedding_rows = (
        cost_model["matrix_cost_coeff"] * (vocab_size**2)
        + cost_model["matrix_cost_offset"]
    )
    # Note: This is a very rough estimate - actual embedding is lookup, not full matrix mult
    embedding_rows = embedding_rows * 0.01  # Scale down significantly

    total_rows = total_layers_rows + embedding_rows

    print(f"\nTotal Model Costs:")
    print(f"  • {n_layers} transformer layers: {total_layers_rows:,.0f} rows")
    print(f"  • Embedding (estimated): {embedding_rows:,.0f} rows")
    print(
        f"  • **Total circuit rows: {total_rows:,.0f} ({total_rows/1_000_000:.1f}M rows)**"
    )

    # Estimate timing
    total_garbling_ms = (
        cost_model["garbling_coeff"] * total_rows + cost_model["garbling_offset"]
    )
    total_eval_ms = cost_model["eval_coeff"] * total_rows + cost_model["eval_offset"]

    print(f"\nEstimated Performance:")
    print(
        f"  • Garbling time: {total_garbling_ms:,.0f} ms ({total_garbling_ms/1000:.1f} seconds)"
    )
    print(
        f"  • Evaluation time: {total_eval_ms:,.0f} ms ({total_eval_ms/1000:.1f} seconds)"
    )

    # Estimate communication (rough approximation)
    # Each garbled gate requires ~2 ciphertexts of ~16 bytes each
    bytes_per_row = 32  # Approximate
    total_network_bytes = total_rows * bytes_per_row
    total_network_mb = total_network_bytes / (1024 * 1024)

    print(f"  • Network communication: {total_network_mb:.1f} MB")

    return {
        "total_rows": total_rows,
        "garbling_ms": total_garbling_ms,
        "evaluation_ms": total_eval_ms,
        "network_mb": total_network_mb,
        "layers_rows": total_layers_rows,
        "embedding_rows": embedding_rows,
        "gelu_rows_per_layer": gelu_rows_per_layer,
    }


def create_prediction_table(gpt2_predictions, cost_model):
    """Step 6.3: Table: predicted rows, garbling time, network MB"""

    print("\n📋 Step 6.3: GPT-2 Prediction Summary Table")
    print("-" * 45)

    # Create comprehensive table
    table_data = [
        ["Component", "Rows", "Garbling (s)", "Evaluation (s)", "Network (MB)"],
        ["=" * 15, "=" * 10, "=" * 12, "=" * 14, "=" * 12],
    ]

    # Add component breakdown
    layers_garb_s = (
        cost_model["garbling_coeff"] * gpt2_predictions["layers_rows"]
        + cost_model["garbling_offset"]
    ) / 1000
    layers_eval_s = (
        cost_model["eval_coeff"] * gpt2_predictions["layers_rows"]
        + cost_model["eval_offset"]
    ) / 1000
    layers_net_mb = gpt2_predictions["layers_rows"] * 32 / (1024 * 1024)

    emb_garb_s = (
        cost_model["garbling_coeff"] * gpt2_predictions["embedding_rows"]
        + cost_model["garbling_offset"]
    ) / 1000
    emb_eval_s = (
        cost_model["eval_coeff"] * gpt2_predictions["embedding_rows"]
        + cost_model["eval_offset"]
    ) / 1000
    emb_net_mb = gpt2_predictions["embedding_rows"] * 32 / (1024 * 1024)

    table_data.extend(
        [
            [
                "12 Transformer Layers",
                f"{gpt2_predictions['layers_rows']:,.0f}",
                f"{layers_garb_s:.1f}",
                f"{layers_eval_s:.1f}",
                f"{layers_net_mb:.1f}",
            ],
            [
                "Embedding (est.)",
                f"{gpt2_predictions['embedding_rows']:,.0f}",
                f"{emb_garb_s:.1f}",
                f"{emb_eval_s:.1f}",
                f"{emb_net_mb:.1f}",
            ],
            ["-" * 15, "-" * 10, "-" * 12, "-" * 14, "-" * 12],
            [
                "**TOTAL GPT-2**",
                f"**{gpt2_predictions['total_rows']:,.0f}**",
                f"**{gpt2_predictions['garbling_ms']/1000:.1f}**",
                f"**{gpt2_predictions['evaluation_ms']/1000:.1f}**",
                f"**{gpt2_predictions['network_mb']:.1f}**",
            ],
        ]
    )

    # Print table
    for row in table_data:
        print(f"{row[0]:<15} {row[1]:>10} {row[2]:>12} {row[3]:>14} {row[4]:>12}")

    print()

    # Additional metrics table
    print("📈 Scaling Comparison Table:")
    print("-" * 30)

    comparison_data = [
        ["Matrix Size", "Rows", "Time Ratio vs 32×32"],
        ["=" * 12, "=" * 10, "=" * 18],
    ]

    # Load actual microkernel data for comparison
    microkernel_data = load_microkernel_data()
    if not microkernel_data:
        print("Warning: Could not load microkernel data for comparison table")
        return

    base_time = microkernel_data[0]["garbling_ms"]  # 32×32 time

    for row in microkernel_data:
        size = row["size"]
        rows = row["rows"]
        time_ratio = row["garbling_ms"] / base_time if base_time > 0 else 1
        comparison_data.append([f"{size}×{size}", f"{rows:,}", f"{time_ratio:.1f}x"])

    # Add GPT-2 extrapolation
    gpt2_time_ratio = (
        gpt2_predictions["garbling_ms"] / base_time if base_time > 0 else 1
    )
    comparison_data.extend(
        [
            ["-" * 12, "-" * 10, "-" * 18],
            [
                "**GPT-2 Full**",
                f"**{gpt2_predictions['total_rows']:,.0f}**",
                f"**{gpt2_time_ratio:,.0f}x**",
            ],
        ]
    )

    for row in comparison_data:
        print(f"{row[0]:<12} {row[1]:>10} {row[2]:>18}")

    print()

    # Export to CSV
    with open("gpt2_scaling_predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["component", "rows", "garbling_ms", "evaluation_ms", "network_mb"]
        )
        writer.writerow(
            [
                "transformer_layers",
                gpt2_predictions["layers_rows"],
                layers_garb_s * 1000,
                layers_eval_s * 1000,
                layers_net_mb,
            ]
        )
        writer.writerow(
            [
                "embedding",
                gpt2_predictions["embedding_rows"],
                emb_garb_s * 1000,
                emb_eval_s * 1000,
                emb_net_mb,
            ]
        )
        writer.writerow(
            [
                "total_gpt2",
                gpt2_predictions["total_rows"],
                gpt2_predictions["garbling_ms"],
                gpt2_predictions["evaluation_ms"],
                gpt2_predictions["network_mb"],
            ]
        )

    print("✅ Prediction table exported to: gpt2_scaling_predictions.csv")


def main():
    """Main scaling analysis function"""

    print("Loading microkernel benchmark data...")
    microkernel_data = load_microkernel_data()

    if not microkernel_data:
        print("Failed to load microkernel data")
        return

    print("Loading non-linearity data...")
    gelu_data = load_nonlinearity_data()

    # Step 6.1: Regression analysis
    cost_model = analyze_scaling_laws(microkernel_data)

    # Step 6.2: GPT-2 extrapolation
    gpt2_predictions = extrapolate_gpt2(cost_model, gelu_data)

    # Step 6.3: Create prediction table
    create_prediction_table(gpt2_predictions, cost_model)

    print("\n🎯 Key Findings Summary:")
    print("-" * 25)
    print(
        f"• Circuit cost model: rows = {cost_model['matrix_cost_coeff']:.6f} × n³ + {cost_model['matrix_cost_offset']:.1f}"
    )
    print(
        f"• GPT-2 total circuit: {gpt2_predictions['total_rows']:,.0f} rows ({gpt2_predictions['total_rows']/1_000_000:.1f}M)"
    )
    print(
        f"• Estimated garbling time: {gpt2_predictions['garbling_ms']/1000:.1f} seconds"
    )
    print(f"• Network communication: {gpt2_predictions['network_mb']:.1f} MB")
    print(
        f"• Scaling factor vs 32×32: {gpt2_predictions['total_rows'] / microkernel_data[0]['rows']:,.0f}x"
    )

    print("\n✅ Steps 6.1-6.3 completed: Scaling-law extrapolation analysis finished!")


if __name__ == "__main__":
    main()
