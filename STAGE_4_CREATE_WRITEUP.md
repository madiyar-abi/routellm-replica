# Stage 4 (Create): Early-Exit Entropy Cascade

*TKS Focus, Stage 4. Built by Rat Madiyar.*

## The question

In my Iterate ([write-up](STAGE_3_ITERATE_WRITEUP.md)) a small model's own uncertainty turned out to be the best signal for "this answer will be wrong": the mean entropy of its tokens predicted its mistakes with AUROC 0.82, against 0.59 for my Build router, which only reads the question.

But that cascade has a built-in delay. It reads the entropy only **after the small model has written its whole answer**, 284 tokens on average. Every question that ends up going to the big model first waits for the small model to finish an answer nobody will use.

So the Create asks one question:

> **How many of the small model's first tokens do you need to read to know it will be wrong?**

If the warning shows up early, the router can stop the small model mid-answer and hand the question to the big model right away.

## What I built

- **Per-token entropy for every answer.** Iterate stored only the mean and max entropy per answer. Instead of generating again, I ran one teacher-forced forward pass of Qwen2.5-0.5B over each cached answer, which recovers the entropy at every position (`cascade/trace.py`). Check: the recomputed means match the cached ones for all 150 answers (largest difference 0.009 nats). The whole pass took 18 seconds.
- **An early-exit router** (`cascade/early_exit.py`). After *k* tokens it looks at their mean entropy; at or above a threshold τ it stops the small model and escalates. With *k* = whole answer it is exactly the Iterate cascade.
- **Evaluation** (`cascade/create_eval.py`) on the same 150 problems, the same two models and the same compute-cost scale as Iterate (parameters × tokens, always-big = 1.0). An escalated question costs the small model's *k* tokens plus the big model's answer; a kept one costs the small model's full answer.
- **Two ways to set τ.** *In-sample* (best threshold on all 150, the method Iterate used, so the numbers are directly comparable) and *5-fold cross-validated* (τ chosen on 120 problems, scored on the other 30). The cross-validated numbers are the honest ones.
- **Time, not just compute.** Iterate measured how long each model took on each problem. From that I compute the seconds an escalated question spends in the small model before the big one starts.
- **A live terminal demo** (`python3 -m cascade.live`): the small model's tokens stream coloured by entropy, the router decides at token *k*, and the big model takes over when it escalates.

Every number below comes from `data/create/results.json`.

## Results

### The warning appears between token 16 and token 64

![AUROC vs tokens read](assets/create/auroc_vs_k.png)

| Tokens read | First 8 | First 16 | First 32 | First 64 | First 128 | Whole answer |
|---|---|---|---|---|---|---|
| AUROC (predicting the small model is wrong) | 0.59 | 0.58 | 0.73 | **0.81** | 0.82 | 0.82 |

After 64 tokens (about a quarter of a typical answer; the median answer is 276 tokens) the signal is as good as reading everything. After 16 tokens it is no better than my Build router.

The reason is visible in the answers. The small model almost always opens by restating the question ("To determine how many meters are in 6 kilometers, we need to..."). Those tokens look the same whether the answer will be right or wrong. As soon as the first real step starts, the answers that end up wrong get unsure:

![Entropy by position](assets/create/entropy_by_position.png)

| Mean entropy at token positions | 0–8 | 8–16 | 16–32 | 32–64 | 64–128 |
|---|---|---|---|---|---|
| Answers that end up wrong (82) | 0.46 | 0.42 | **0.62** | 0.49 | 0.36 |
| Answers that end up right (68) | 0.42 | 0.40 | **0.41** | 0.29 | 0.21 |

### Same accuracy and cost, much faster handoff

At half the cost of always using the big model (budget 0.5), early exit after 32 tokens against the Iterate cascade:

| Budget 0.5 | Iterate cascade (whole answer) | Early exit after 32 tokens |
|---|---|---|
| Accuracy, in-sample | 66.0% | 68.7% |
| Accuracy, cross-validated | 67.3% | 68.7% |
| Compute cost (in-sample) | 0.49 | 0.50 |
| Questions sent to the big model | 31% | 38% |
| **Seconds in the small model before the big one starts** (escalated questions) | **4.8 s** | **0.6 s** |
| Mean seconds to a final answer, all questions | 10.5 s | 9.8 s |

![Handoff wait](assets/create/handoff_wait.png)

- **Accuracy: a tie.** Early exit is 2.7 points higher in-sample, but the 95% paired bootstrap interval for that difference is −2.7 to +8.0 points. With 150 problems this is within noise, and I count it as matching the Iterate cascade, not beating it.
- **Hard questions reach the big model about 8× sooner.** That is the real gain. The small model is stopped after 32 tokens instead of finishing an answer that gets thrown away.
- **It escalates more, and that is fine.** Its signal at token 32 is weaker (AUROC 0.73 vs 0.82), so it sends more questions up. But each escalation is cheaper, so it fits in the same budget.

![Cost vs accuracy](assets/create/pareto_early_exit.png)

### Across budgets (cross-validated accuracy)

| Budget | Whole answer | After 8 | After 16 | After 32 | After 64 | After 128 |
|---|---|---|---|---|---|---|
| 0.25 | 49.3% | 50.0% | 48.7% | 50.0% | 53.3% | 52.0% |
| 0.5 | 67.3% | 61.3% | 60.7% | 68.7% | 67.3% | 65.3% |
| 0.75 | 75.3% | 76.7% | 72.7% | 76.0% | 78.7% | 77.3% |

Reading 32 or 64 tokens is never worse than reading the whole answer at any budget, and the differences are small. One surprise: at the high budget even *k* = 8 holds up. When most questions get escalated anyway, escalating them cheaply matters more than choosing them well.

I also let cross-validation pick *k* together with τ. That did **not** help: at budget 0.5 it chose 32 in four folds and "whole answer" in one, giving 66.0%. At 0.75 it jumped between 8 and 64 and got 74.7%, below simply fixing *k* = 64. With 150 problems, choosing *k* from the data is noisier than fixing it to a sensible value.

### A worked example

"You are running a race and you pass the person in second place. What place are you in now?" The small model's first 32 tokens have mean entropy 0.82, above the threshold of 0.51. The router stops it and asks the big model, which answers 2 (correct). Left alone, the small model would have written 328 more tokens and answered 101.

![trap_10 trace](assets/create/trace_trap_10.png)

## Honest limits

- **Compute savings are small here.** The 0.5B model costs only 17% as much as the 3B model, so stopping it early can't save much compute; most of the money goes to the big model either way. The gain is time. With a bigger small model, or real API prices where the small model is a larger share, it would also save more money.
- **The early stop is simulated** on cached answers. Under the decoding Iterate used (greedy, with each model's default repetition penalty: 1.1 for 0.5B, 1.05 for 3B), stopping after *k* tokens produces exactly the first *k* tokens of the cached answer. The live demo checks this: its first 32 tokens for the race question match the cache token for token.
- **Latency is estimated** from Iterate's measured per-problem generation times (seconds per token × tokens read). It ignores model loading, and assumes the big model starts right after the small one stops.
- **150 problems, one model pair, mostly math word problems.** The "restating the question" pattern may not hold for other prompts or models. Thresholds were tuned on these same problems; cross-validation helps but is not a fresh test set.
- **The threshold τ = 0.51 for the demo is in-sample** (best at budget 0.5 across all 150 problems).

## What's next

- Test on a fresh set of problems and a second model pair (for example 1.5B → 7B) to see whether the 16-to-64-token window holds.
- Skip the first ~16 "restating" tokens instead of averaging over them.
- Stream the big model's answer while the small one is still in its first tokens, so an escalated question loses almost no time at all.

## Reproduce

```bash
pip install -r requirements-iterate.txt
python3 -m cascade.trace          # one forward pass of the 0.5B model, ~20 s
python3 -m cascade.create_eval    # -> data/create/results.json
python3 -m cascade.create_plots   # -> assets/create/*.png
python3 -m cascade.live --problem trap_10
python3 -m pytest tests -q
```
