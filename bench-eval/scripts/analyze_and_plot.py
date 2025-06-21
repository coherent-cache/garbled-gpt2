import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def analyze_results():
    """
    Loads garbled circuit and plaintext benchmark results, merges them,
    calculates the performance slowdown, generates plots, and saves the
    combined analysis.
    """
    # Define paths relative to the script's location in bench-eval/
    base_path = Path(__file__).parent.parent
    gc_results_path = base_path / "microkernel_results.csv"
    pt_results_path = base_path / "pytorch_baseline_results.csv"
    output_dir = base_path
    output_dir.mkdir(exist_ok=True)

    # Load the datasets
    try:
        gc_df = pd.read_csv(gc_results_path)
        pt_df = pd.read_csv(pt_results_path)
    except FileNotFoundError as e:
        print(f"Error: Could not find result file: {e.filename}")
        print(
            "Please ensure both microkernel_results.csv and pytorch_baseline_results.csv exist."
        )
        return

    # Merge the dataframes
    df = pd.merge(gc_df, pt_df, on=["m", "k", "n", "ops"])

    # Calculate total garbled circuit time and the slowdown factor
    df["gc_total_ms"] = df["garbling_ms"] + df["evaluation_ms"]
    df["slowdown_factor"] = df["gc_total_ms"] / df["pytorch_ms"]

    # --- Generate Plots ---
    sns.set_theme(style="whitegrid")

    # 1. Performance Slowdown Comparison (Bar Plot)
    plt.figure(figsize=(12, 7))
    # Using a log scale for the y-axis to better visualize the huge difference
    ax = sns.barplot(x=df.index, y=df["slowdown_factor"])
    ax.set_yscale("log")
    ax.set_xticks(df.index)
    ax.set_xticklabels(
        [f"{r['k']}x{r['n']}" for _, r in df.iterrows()], rotation=45, ha="right"
    )
    ax.set_ylabel("Slowdown Factor (Log Scale)")
    ax.set_xlabel("Matrix Operation (input_vector[1,k] x weights[k,n])")
    plt.title("Garbled Circuit vs. Plaintext PyTorch Performance Slowdown")
    # Add labels to the bars
    for index, row in df.iterrows():
        ax.text(
            index,
            row.slowdown_factor,
            f"{row.slowdown_factor:,.0f}x",
            color="black",
            ha="center",
            va="bottom",
        )
    plt.tight_layout()
    slowdown_plot_path = output_dir / "slowdown_comparison.png"
    plt.savefig(slowdown_plot_path)
    print(f"Saved slowdown plot to {slowdown_plot_path}")

    # 2. Memory Scaling (Line Plot)
    plt.figure(figsize=(12, 7))
    ax = sns.lineplot(
        x="ops", y="total_peak_mb", data=df, marker="o", label="Peak Memory"
    )
    ax.set_xlabel("Number of Operations")
    ax.set_ylabel("Peak Memory Usage (MB)")
    plt.title("Memory Scaling of Garbled Circuit Construction")
    plt.tight_layout()
    memory_plot_path = output_dir / "memory_scaling.png"
    plt.savefig(memory_plot_path)
    print(f"Saved memory scaling plot to {memory_plot_path}")

    # Save the combined dataframe
    combined_results_path = output_dir / "combined_analysis_results.csv"
    df.to_csv(combined_results_path, index=False)
    print(f"Saved combined analysis to {combined_results_path}")

    # Print the final dataframe to the console
    print("\n--- Combined Analysis Results ---")
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    analyze_results()
