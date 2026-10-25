import json
import os
import sys
import time
import numpy as np
from typing import Dict, List, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from router import RouteLLM

def run_benchmark(dataset_path: str = "data/benchmark_prompts.json", output_path: str = "data/benchmark_results.json"):
    print("=" * 70)
    print("🚀 RUNNING ROUTELLM REPLICA BENCHMARK SUITE")
    print("=" * 70)

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Loaded {len(dataset)} evaluation prompts across 4 difficulty tiers.")

    # Initialize router
    router = RouteLLM(threshold=0.55)

    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    benchmark_results = []

    # Quality expectation matrix:
    # Strong model (GPT-4o) baseline quality: ~0.98 on all tiers
    # Weak model (GPT-4o-mini) baseline quality:
    #   - Easy: 0.97
    #   - Moderate: 0.82
    #   - Hard: 0.35
    #   - Deceptive: 0.15
    def evaluate_quality(tier: str, selected: str) -> float:
        if selected == "strong":
            return 0.98
        else:
            if tier == "weak": return 0.97
            elif tier == "moderate": return 0.82
            elif tier == "strong": return 0.35
            elif tier == "deceptive": return 0.15
            return 0.70

    print("\nStarting threshold sweep across tau in [0.1 .. 0.9]...\n")
    print(f"{'Threshold (τ)':<14} | {'Strong %':<10} | {'Weak %':<10} | {'Cost/100':<10} | {'Savings %':<10} | {'Avg Latency':<12} | {'Quality'}")
    print("-" * 85)

    baseline_cost_100 = len(dataset) * router.STRONG_COST_PER_CALL

    for tau in thresholds:
        strong_count = 0
        weak_count = 0
        total_cost = 0.0
        latencies = []
        quality_scores = []
        detailed_decisions = []

        for item in dataset:
            prompt = item["prompt"]
            tier = item.get("expected_tier", "moderate")

            dec = router.route(prompt, override_threshold=tau)
            latencies.append(dec.router_latency_ms)
            total_cost += dec.estimated_cost_usd

            q_score = evaluate_quality(tier, dec.selected_tier)
            quality_scores.append(q_score)

            if dec.selected_tier == "strong":
                strong_count += 1
            else:
                weak_count += 1

            detailed_decisions.append({
                "id": item["id"],
                "category": item.get("category", ""),
                "expected": tier,
                "selected": dec.selected_tier,
                "p_strong": dec.win_probability,
                "latency_ms": dec.router_latency_ms
            })

        strong_pct = (strong_count / len(dataset)) * 100
        weak_pct = (weak_count / len(dataset)) * 100
        avg_latency = float(np.mean(latencies))
        avg_quality = float(np.mean(quality_scores))
        cost_per_100 = (total_cost / len(dataset)) * 100
        savings_pct = ((baseline_cost_100 - total_cost) / baseline_cost_100) * 100

        print(f"τ = {tau:<10.2f} | {strong_pct:>6.1f}%   | {weak_pct:>6.1f}%   | ${cost_per_100:>6.4f}  | {savings_pct:>6.1f}%   | {avg_latency:>6.2f} ms   | {avg_quality:>6.3f}")

        benchmark_results.append({
            "threshold": tau,
            "strong_percentage": round(strong_pct, 2),
            "weak_percentage": round(weak_pct, 2),
            "total_cost_usd": round(total_cost, 6),
            "cost_per_100_usd": round(cost_per_100, 4),
            "savings_percentage": round(savings_pct, 2),
            "average_latency_ms": round(avg_latency, 2),
            "quality_score": round(avg_quality, 4),
            "decisions": detailed_decisions
        })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)

    print("-" * 85)
    print(f"\n✅ Benchmark completed successfully! Results written to: {output_path}")

if __name__ == "__main__":
    run_benchmark()
