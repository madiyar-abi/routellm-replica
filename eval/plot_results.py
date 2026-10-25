import json
import os
import matplotlib.pyplot as plt
import numpy as np

def generate_plots(results_path: str = "data/benchmark_results.json", output_dir: str = "assets/"):
    os.makedirs(output_dir, exist_ok=True)

    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    thresholds = [x["threshold"] for x in data]
    costs = [x["cost_per_100_usd"] for x in data]
    savings = [x["savings_percentage"] for x in data]
    qualities = [x["quality_score"] * 100 for x in data]
    strong_pcts = [x["strong_percentage"] for x in data]
    weak_pcts = [x["weak_percentage"] for x in data]
    latencies = [x["average_latency_ms"] for x in data]

    # Style configuration
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams['font.sans-serif'] = 'Helvetica, Arial, DejaVu Sans'

    # -------------------------------------------------------------
    # Plot 1: The Pareto Frontier (Quality vs. Cost Savings)
    # -------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(9, 5.5), dpi=300)

    color_qual = '#10b981' # Emerald Green
    color_cost = '#3b82f6' # Blue

    ax1.set_xlabel('Routing Threshold (τ) [Higher = Stricter for Strong Model]', fontsize=11, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Effective Quality (%)', color=color_qual, fontsize=11, fontweight='bold')
    line1 = ax1.plot(thresholds, qualities, color=color_qual, marker='o', linewidth=2.5, markersize=7, label='Effective Quality Score')
    ax1.tick_params(axis='y', labelcolor=color_qual)
    ax1.set_ylim(70, 102)

    ax2 = ax1.twinx()
    ax2.set_ylabel('API Cost Savings (%)', color=color_cost, fontsize=11, fontweight='bold')
    line2 = ax2.plot(thresholds, savings, color=color_cost, marker='s', linewidth=2.5, markersize=7, linestyle='--', label='API Cost Savings')
    ax2.tick_params(axis='y', labelcolor=color_cost)
    ax2.set_ylim(0, 100)

    # Optimal operating point annotation (e.g. tau = 0.5 or 0.6)
    opt_idx = 4 # tau = 0.5
    ax1.annotate(
        f'Sweet Spot (τ=0.5)\nQuality: {qualities[opt_idx]:.1f}%\nSavings: {savings[opt_idx]:.1f}%',
        xy=(thresholds[opt_idx], qualities[opt_idx]),
        xytext=(thresholds[opt_idx] - 0.15, qualities[opt_idx] - 12),
        arrowprops=dict(facecolor='#1e293b', shrink=0.08, width=1.5, headwidth=6),
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8fafc', edgecolor='#cbd5e1', lw=1.2),
        fontsize=9,
        fontweight='bold'
    )

    plt.title('RouteLLM Replica: Cost-Accuracy Pareto Frontier', fontsize=14, fontweight='bold', pad=15)
    fig.tight_layout()
    pareto_path = os.path.join(output_dir, 'pareto_frontier.png')
    plt.savefig(pareto_path)
    plt.close()
    print(f"[Plotter] Saved Pareto Frontier to: {pareto_path}")

    # -------------------------------------------------------------
    # Plot 2: Routing Distribution Across Thresholds
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

    x = np.arange(len(thresholds))
    width = 0.6

    p1 = ax.bar(x, weak_pcts, width, label='Lightweight (GPT-4o-mini)', color='#38bdf8')
    p2 = ax.bar(x, strong_pcts, width, bottom=weak_pcts, label='Frontier (GPT-4o)', color='#6366f1')

    ax.set_ylabel('Query Share (%)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Routing Threshold (τ)', fontsize=11, fontweight='bold')
    ax.set_title('Query Dispatch Split Across Routing Thresholds', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t:.1f}" for t in thresholds])
    ax.legend(loc='upper right', frameon=True)
    ax.set_ylim(0, 105)

    fig.tight_layout()
    dist_path = os.path.join(output_dir, 'threshold_dynamics.png')
    plt.savefig(dist_path)
    plt.close()
    print(f"[Plotter] Saved Distribution Plot to: {dist_path}")

    # -------------------------------------------------------------
    # Plot 3: Latency Distribution Breakdown
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)

    # Collect latencies from all decisions across one run
    all_lats = [d["latency_ms"] for d in data[4]["decisions"]]

    ax.hist(all_lats, bins=12, color='#8b5cf6', edgecolor='white', alpha=0.85)
    mean_lat = np.mean(all_lats)
    ax.axvline(mean_lat, color='#ef4444', linestyle='dashed', linewidth=2, label=f'Mean: {mean_lat:.2f} ms')

    ax.set_xlabel('Router Processing Latency (ms)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Query Count', fontsize=11, fontweight='bold')
    ax.set_title('Sub-5ms Latency Profile (Embedding + Inference)', fontsize=14, fontweight='bold', pad=15)
    ax.legend(frameon=True)

    fig.tight_layout()
    lat_path = os.path.join(output_dir, 'latency_profile.png')
    plt.savefig(lat_path)
    plt.close()
    print(f"[Plotter] Saved Latency Profile to: {lat_path}")

if __name__ == "__main__":
    generate_plots()
