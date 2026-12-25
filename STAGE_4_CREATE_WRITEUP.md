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
- **Two ways to set τ.** *In-sample* (best threshold on all 150, the method Iterate used, so the numbers are directly comparable) and *5-fold cross-validated* (τ chosen on 120 problems, scored on the other 30, averaged over 20 random splits because a single split moves the result by a point or two). The cross-validated numbers are the honest ones.
- **A real stop, timed** (`cascade/stop_check.py`). Accuracy and cost are computed on cached answers, so I also ran the small model again on all 150 questions, really stopped it after *k* tokens, checked the result against the cache and timed the wait.
- **A live terminal demo** (`python3 -m cascade.live`): the small model's tokens stream coloured by entropy, the router decides at token *k*, and the big model takes over when it escalates.

Every number below comes from `results.json`, `stop_check.json` or `fresh_results.json` in `data/create/`.

## Results

### The warning appears between token 16 and token 64

![AUROC vs tokens read](assets/create/auroc_vs_k.png)

| Tokens read | First 8 | First 16 | First 32 | First 64 | First 128 | Whole answer |
|---|---|---|---|---|---|---|
| AUROC (predicting the small model is wrong) | 0.59 | 0.58 | 0.73 | **0.81** | 0.82 | 0.82 |
| 95% interval | 0.50–0.68 | 0.48–0.67 | 0.64–0.81 | 0.73–0.87 | 0.75–0.88 | 0.75–0.88 |

After 64 tokens (about a quarter of a typical answer; the median answer is 276 tokens) I can't tell the signal apart from reading everything: the 95% interval for the difference is −0.09 to +0.06. After 32 tokens it is useful but clearly weaker (−0.18 to −0.01). After 16 tokens it is no better than my Build router.

The reason is visible in the answers. The small model almost always opens by restating the question ("To determine how many meters are in 6 kilometers, we need to..."). Those tokens look the same whether the answer will be right or wrong. As soon as the first real step starts, the answers that end up wrong get unsure:

![Entropy by position](assets/create/entropy_by_position.png)

| Mean entropy at token positions | 0–8 | 8–16 | 16–32 | 32–64 | 64–128 |
|---|---|---|---|---|---|
| Answers that end up wrong (82) | 0.46 | 0.42 | **0.62** | 0.49 | 0.36 |
| Answers that end up right (68) | 0.42 | 0.40 | **0.41** | 0.29 | 0.21 |

### Same accuracy and cost, much faster handoff

At half the cost of always using the big model (budget 0.5), early exit after 32 tokens against the Iterate cascade:

| Budget 0.5 | Coin-flip routing | Iterate cascade (whole answer) | Early exit after 32 tokens |
|---|---|---|---|
| Accuracy, cross-validated (mean of 20 random splits) | 61.4% | 65.6% | 67.5% |
| Range over the 20 splits | | 64.0–67.3% | 66.7–68.7% |
| Accuracy, in-sample | | 66.0% | 68.7% |
| Compute cost (in-sample) | 0.50 | 0.49 | 0.50 |
| Questions sent to the big model (in-sample) | | 31% | 38% |
| **Seconds in the small model before the big one can start** (measured, escalated questions) | | **4.65 s** | **0.53 s** |

![Handoff wait](assets/create/handoff_wait.png)

- **Accuracy: a tie.** Early exit is 2.7 points higher in-sample, but the 95% paired bootstrap interval for that difference is −2.7 to +8.0 points. With 150 problems this is within noise, and I count it as matching the Iterate cascade, not beating it.
- **Hard questions reach the big model about 9× sooner.** This is measured, not simulated: `cascade/stop_check.py` really stops the small model after 32 tokens on every question. The text matched the cached answer on 150 of 150 questions, and the routing decision matched on 149 of 150 (one score sits right at the threshold).
- **It escalates more, and that is fine.** Its signal at token 32 is weaker (AUROC 0.73 vs 0.82), so it sends more questions up. But each escalation is cheaper, so it fits in the same budget.
- **Both beat a coin flip.** Deciding at random who answers, at the same cost, gives 61.4%. Stopping after 8 or 16 tokens (59.8% and 60.6%) is no better than that.

![Cost vs accuracy](assets/create/pareto_early_exit.png)

### Across budgets (cross-validated accuracy, mean of 20 splits)

| Budget | Coin flip | Whole answer | After 8 | After 16 | After 32 | After 64 | After 128 |
|---|---|---|---|---|---|---|---|
| 0.25 | 49.1% | 49.7% | 49.7% | 48.8% | 50.7% | 53.4% | 51.5% |
| 0.5 | 61.4% | 65.6% | 59.8% | 60.6% | 67.5% | 66.8% | 65.6% |
| 0.75 | 73.7% | 76.1% | 77.4% | 72.8% | 76.3% | 78.2% | 77.4% |

On average, reading 32 or 64 tokens is at least as good as reading the whole answer at every budget, but the differences are small.

**Choosing *k* from the data.** The *k* = 32 row has a hidden advantage: I picked 32 after seeing all the results. The fair version lets each training split pick *k* together with τ. At budget 0.5 that gives 66.7%, still level with the whole-answer cascade (65.6%); it picked 32 in 80 of 100 folds and 64 in 14.

**Skipping the restated question.** Averaging only tokens 16–64 instead of 0–64 gives the same AUROC (0.81) and 67.9% instead of 66.8% at budget 0.5, too small a difference to matter. The restating tokens carry no information, but they don't hurt much either.

### Is it just spotting question types?

The benchmark mixes easy arithmetic, GSM8K and trick questions, so a router could score well only by telling these groups apart. Inside each group the pattern holds, but more weakly for GSM8K:

| AUROC inside one group | First 16 | First 32 | First 64 | Whole answer |
|---|---|---|---|---|
| GSM8K (100) | 0.56 | 0.67 | 0.75 | 0.82 |
| Trick questions (30) | 0.47 | 0.73 | 0.82 | 0.83 |
| Easy (20) | 0.80 | 0.97 | 0.98 | 0.92 |

On GSM8K alone the whole answer looks better than the first 64 tokens, so on real math problems part of the warning may come later. With 100 questions that gap is still within noise.

### On 100 questions it had never seen

The router was tuned on the 150 problems above, so I drew 100 new GSM8K problems and ran both models on them with *k* = 32 and both thresholds frozen (`cascade/fresh_test.py`, results in `data/create/fresh_results.json`).

| AUROC on the new questions | First 8 | First 16 | First 32 | First 64 | First 128 | Whole answer |
|---|---|---|---|---|---|---|
| Predicting the small model is wrong | 0.60 | 0.61 | 0.70 | 0.75 | 0.78 | 0.75 |

**The timing of the warning held up.** The first 16 tokens again say little, and 64 tokens are again as good as the whole answer.

| Frozen settings, 100 new questions | Iterate cascade | Early exit after 32 tokens |
|---|---|---|
| Accuracy (small alone 39%, big alone 88%) | 52% | 59% |
| Compute cost | 0.43 | 0.46 |
| Coin-flip routing at the same cost | 54.5% | 56.2% |
| Gain over the coin flip, 95% interval | −6.7 to +1.9 points | −1.7 to +7.2 points |

**The routing gain is not proven here.** Early exit did at least as well as the Iterate cascade, but on these questions neither one clearly beats a coin flip at the same cost. The new set is harder and all one type: without easy and trick questions to separate, the signal is weaker (0.75 against 0.82 for the whole answer), and thresholds tuned on the mixed set let too many wrong answers through.

### A worked example

"You are running a race and you pass the person in second place. What place are you in now?" The small model's first 32 tokens have mean entropy 0.82, above the threshold of 0.51. The router stops it and asks the big model, which answers 2 (correct). Left alone, the small model would have written 328 more tokens and answered 101.

![trap_10 trace](assets/create/trace_trap_10.png)

## Honest limits

- **Compute savings are small here.** The 0.5B model costs only 17% as much as the 3B model, so stopping it early can't save much compute; most of the money goes to the big model either way. The gain is time. With a bigger small model, or real API prices where the small model is a larger share, it would also save more money.
- **Accuracy and cost are computed on cached answers.** Under the decoding Iterate used (greedy, with each model's default repetition penalty: 1.1 for 0.5B, 1.05 for 3B), stopping after *k* tokens produces exactly the first *k* tokens of the full answer, and the real run confirms it.
- **The measured wait is only the small model's part**, on one laptop, with the model already loaded. The full time to an answer is still dominated by the big model, which takes 16.3 s on average here.
- **150 problems, one model pair, mostly math word problems.** The "restating the question" pattern may not hold for other prompts or models. Thresholds were tuned on these same problems; on 100 new questions the timing held, but the gain over random routing did not reach significance.
- **The threshold τ = 0.51 for the demo is in-sample** (best at budget 0.5 across all 150 problems).

## Related work

The pieces of this idea exist, and I found the closest ones only after building mine:

- **EDAR** ([Olufadewa et al., 2026](https://arxiv.org/abs/2609.35831)) is the nearest. It averages token entropy over the first 30 tokens of a retrieval-based answer and, above a threshold, drops it and sends the full documents to a long-context model. It uses one fixed window, for document question answering.
- **Temporal Predictors of Outcome** ([David, 2025](https://arxiv.org/abs/2511.14773)) trains probes on a model's hidden states and predicts correctness on MATH problems after only a few reasoning tokens (AUROC 0.84 at 4 tokens). It calls entropy a weak baseline early on, which agrees with my first 16 tokens. It does no routing.
- **R-Stitch** ([Chen et al., 2025](https://arxiv.org/abs/2507.17307)) switches between a small and a large model token by token, using entropy.

So I don't claim to have invented stopping on early entropy. What I add is a measurement: how the warning grows with the number of tokens read (8 to the whole answer) for a small-to-big cascade on graded math and trick questions, why the first 16 tokens are empty, and what it buys in accuracy, cost and real waiting time.

## What's next

- **Better thresholds for hard questions.** On new GSM8K problems the frozen thresholds escalated too few wrong answers. Setting them per question type, or on a larger tuning set, is the first thing to fix.
- A second model pair (for example 1.5B → 7B) to see whether the 16-to-64-token window holds.
- A small probe on hidden states instead of entropy, which David (2025) suggests could decide even earlier.

## Reproduce

```bash
pip install -r requirements-iterate.txt
python3 -m cascade.trace          # one forward pass of the 0.5B model, ~20 s
python3 -m cascade.create_eval    # -> data/create/results.json
python3 -m cascade.stop_check     # really stops the 0.5B model and times it, ~5 min
python3 -m cascade.fresh_test --generate   # 100 new questions, both models, ~40 min of GPU
python3 -m cascade.create_plots   # -> assets/create/*.png
python3 -m cascade.live --problem trap_10
python3 -m pytest tests -q
```
