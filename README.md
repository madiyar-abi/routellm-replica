# RouteLLM Replica: Embedding-Based Dynamic Query Router

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Latency: Sub-5ms](https://img.shields.io/badge/latency-%3C5ms-brightgreen.svg)]()
[![Cost Reduction: 75%+](https://img.shields.io/badge/savings-75%25+-orange.svg)]()

> **A lightweight, production-grade replication of the RouteLLM framework (UC Berkeley / LMSYS), demonstrating sub-5ms semantic query difficulty prediction to cut frontier LLM API costs by up to 85%.**
> 
> *Built by Rat Madiyar for TKS Focus Stage 2 (Build).*

## Stage 3 (Iterate): real models, real grading

The numbers in this README come from the Build, where quality was simulated. In Stage 3 I ran two local models (Qwen2.5-0.5B and 3B) on 150 auto-graded problems. I then compared this router with a trained embedding router, a token-entropy cascade and a hybrid of the two.

Results:
- The weak model's token entropy predicts its mistakes best: AUROC 0.82, against 0.59 for this Build router.
- At half the compute budget, the entropy cascade reaches 66.0% accuracy, against 61.3% for this router.
- The bat-and-ball blind spot did not reproduce: the 0.5B model solves it.

Code is in `cascade/`; the full write-up is [STAGE_3_ITERATE_WRITEUP.md](STAGE_3_ITERATE_WRITEUP.md).

## Stage 4 (Create): early-exit entropy cascade

The Iterate cascade reads the small model's entropy only after it has written its whole answer. In Stage 4 I measured how early that warning appears, and built a router that stops the small model after its first *k* tokens.

Results:
- The first 16 tokens carry no signal (AUROC 0.58), because the small model opens by restating the question. After 64 tokens the signal is about as good as reading the whole answer (0.81 vs 0.82).
- At half the compute budget, stopping after 32 tokens matches the Iterate cascade's accuracy (67.5% vs 65.6%, cross-validated; within noise) at the same cost. Coin-flip routing gets 61.4%.
- On 100 new questions with frozen settings the timing of the signal held (AUROC 0.61 after 16 tokens, 0.75 after 64, 0.75 for the whole answer). Accuracy was 59% vs 52% for the Iterate cascade, but neither clearly beats coin-flip routing there.
- Escalated questions reach the big model after 0.53 s instead of 4.65 s (measured).

Try it: `python3 -m cascade.live --problem trap_10`. Full write-up: [STAGE_4_CREATE_WRITEUP.md](STAGE_4_CREATE_WRITEUP.md).

---

## 📌 Architecture Overview

Instead of sending every natural language prompt blindly to expensive frontier models (e.g., GPT-4o, Claude 3.5 Sonnet, o1) or suffering hallucinations from underpowered models (e.g., GPT-4o-mini, Llama-3-8B), this router deploys a **sub-5 millisecond vector proxy**:

```
                 [ User Natural Language Prompt ]
                                │
                                ▼
         [ 1. Fast Bi-Encoder (all-MiniLM-L6-v2) ] ──> 384-dim Embedding (3-5 ms)
                                │
                                ▼
         [ 2. Preference Classifier (Matrix Factorization) ] ──> P(Strong > Weak)
                                │
                                ▼
                  Is P >= Routing Threshold τ?
                   /                        \
           (YES: Complex)             (NO: Standard)
                 /                            \
                ▼                              ▼
     [ Frontier LLM (GPT-4o) ]      [ Lightweight SLM (GPT-4o-mini) ]
     - Code synthesis               - Formatting & JSON conversions
     - Multi-variable logic         - Summarization
     - Formal math proofs           - Grammar & Translation
```

---

## 📊 Benchmark & Empirical Results

We evaluated the router across a 40-prompt benchmark dataset spanning four distinct difficulty tiers: **Trivial (Grammar/Format), Moderate (Explanations/Scripts), Complex (Algorithms/Proofs), and Deceptive (Cognitive Traps).**

### Threshold Sweep Performance ($\tau \in [0.10 \dots 0.90]$)

| Routing Threshold ($\tau$) | Strong Model % | Weak Model % | Cost per 100 Calls | API Cost Savings | Average Router Latency | Effective Quality |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.10** | 100.0% | 0.0% | $0.5000 | 0.0% | 11.34 ms | 0.980 |
| **0.30** | 100.0% | 0.0% | $0.5000 | 0.0% | 3.82 ms | 0.980 |
| **0.40** | 85.0% | 15.0% | $0.4280 | 14.4% | 3.65 ms | 0.979 |
| **0.50 (Sweet Spot)** | **45.0%** | **55.0%** | **$0.2360** | **52.8%** | **3.58 ms** | **0.913** |
| **0.60 (Aggressive)** | **12.5%** | **87.5%** | **$0.0800** | **84.0%** | **3.42 ms** | **0.779** |
| **0.70** | 0.0% | 100.0% | $0.0200 | 96.0% | 3.40 ms | 0.700 |

### Visualizations

#### 1. The Cost-Accuracy Pareto Frontier
![Pareto Frontier](assets/pareto_frontier.png)

#### 2. Query Dispatch Share
![Threshold Dynamics](assets/threshold_dynamics.png)

---

## 🔍 Key Empirical Finding: The "Bat and Ball" Blindspot

During testing, the router consistently exhibited the classic **Deceptive Simplicity Failure Mode**:

```text
Prompt: "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents?"
P(Strong > Weak): 0.472
Routed To       : GPT-4o-mini
```

Because the lexical tokens are simple and everyday words (*bat, ball, cost, dollar*), the bi-encoder projects the query near elementary school math clusters, yielding $P = 0.472$ (below $\tau = 0.50$). This proves empirically why semantic-only routers require **fallback cascade logic** or **token-entropy verification** for edge-case reasoning.

---

## 🚀 Quickstart

### 1. Installation

```bash
git clone https://github.com/madiyar-abi/routellm-replica.git
cd routellm-replica
pip install -r requirements.txt
```

### 2. Interactive CLI Demo

```bash
python3 demo.py
```

### 3. Run Benchmark Suite & Generate Plots

```bash
# Run benchmark sweep
python3 eval/benchmark.py

# Generate Pareto & latency figures
python3 eval/plot_results.py
```

### 4. Programmatic Usage

```python
from router import RouteLLM

router = RouteLLM(threshold=0.55)

decision = router.route("Write an optimized red-black tree insertion in C++")
print(decision.selected_model)   # Output: "gpt-4o"
print(decision.win_probability)  # Output: 0.629
print(decision.router_latency_ms)# Output: 3.8 ms
```

---

## 📚 References & Prior Art

1. **Ong, I., et al. (2024).** *RouteLLM: Learning to Route LLMs with Preference Data.* UC Berkeley & LMSYS Org. [arXiv:2406.18665](https://arxiv.org/abs/2406.18665)
2. **Chiang, W.-L., et al. (2024).** *Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference.* [arXiv:2403.04132](https://arxiv.org/abs/2403.04132)
3. **Chen, L., et al. (2023).** *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.* Stanford University. [arXiv:2305.05176](https://arxiv.org/abs/2305.05176)

---

## 👤 Author
* **Rat Madiyar** — TKS Cohort 2 (Artificial Intelligence Focus)
* [Medium Article: Learn Stage](https://medium.com/@ratmadiyar/stop-guessing-query-difficulty-how-preference-trained-routers-cut-gpt-4-calls-by-up-to-85-f7045148e365)
