# Stage 3 (Iterate): Entropy Cascade Routing with Real Models

*TKS Focus, Stage 3. Built by Rat Madiyar.*

## What changed since the Build

My Build ([routellm-replica](README.md)) copied RouteLLM: embed the prompt, predict whether the strong model is needed, route. It had two problems I couldn't see from inside it:

1. **It never ran a model.** Quality scores were looked up from a hard-coded table, so "91% quality at 53% savings" was a number I chose, not one I measured.
2. **It only looks at the question.** I predicted that deceptively simple puzzles (the "bat and ball" problem) would fool it, and argued that a cascade that watches the small model's own uncertainty would fix that.

For the Iterate I tested that claim for real:

- Two open models run locally on my laptop (Apple M5, MPS): **Qwen2.5-0.5B-Instruct** (weak) and **Qwen2.5-3B-Instruct** (strong).
- **150 problems with checkable numeric answers**: 100 random GSM8K test problems, 30 trap questions I wrote (bat-and-ball and three variants, exponential growth, rates, fence posts, percentages), and 20 easy arithmetic and unit-conversion questions.
- Every answer is **auto-graded** against the gold number. No quality number in this write-up is invented.
- For every token the weak model generates, I record the **entropy** of its next-token distribution. High entropy means the model was unsure what to write.
- **Five routing policies** are compared on the same cached answers:

| Router | How it decides | Needs labels? | Weak model always runs? |
|---|---|---|---|
| Build router | my Stage 2 router, 20 anchor prompts | no | no |
| Trained embedding router | logistic regression on the prompt embedding, 5-fold cross-validated | yes | no |
| Entropy cascade (mean) | weak answers first; escalate if mean token entropy ≥ τ | no | yes |
| Entropy cascade (max) | same, using the single most uncertain token | no | yes |
| Hybrid | logistic regression on embedding + entropy, 5-fold cross-validated | yes | yes |

**Cost** is compute: parameters × generated tokens, scaled so that sending everything to the 3B model costs 1.0. A cascade pays for the weak call every time, plus the strong call when it escalates, so its cost can go above 1.0.

## Results

Every number below comes from `data/iterate/results.json`.

### The two models

| | Weak (0.5B) | Strong (3B) |
|---|---|---|
| Accuracy, all 150 | **45.3%** | **86.0%** |
| GSM8K (100) | 45% | 80% |
| Trap questions (30) | 33% | 97% |
| Easy arithmetic (20) | 65% | 100% |
| Mean time per answer | 5.3 s | 16.3 s |
| Answers cut off at 512 tokens | 7 | 5 |

The weak model costs **17.3%** of the strong model. A perfect router (an oracle that always knows which model is right) would reach 86.7%, barely above the strong model alone. So in this pair, routing can save cost but cannot add accuracy.

### Which signal knows when the small model is wrong?

AUROC measures how well a score separates "weak model will be wrong" from "weak model will be right" (0.5 = coin flip, 1.0 = perfect):

| Router | AUROC |
|---|---|
| Build router (anchors) | 0.59 |
| Trained embedding router | 0.74 |
| Hybrid | 0.79 |
| Entropy, max token | 0.81 |
| **Entropy, mean** | **0.82** |

![Entropy separates right from wrong answers](assets/iterate/entropy_by_correctness.png)

58 of the weak model's 68 correct answers have a mean entropy below 0.3 nats. 55 of its 82 wrong answers are at 0.3 or above. **The entropy signal needs no training data at all**, yet it beats a router trained on these exact labels.

My Build router barely beats chance here (0.59). Its 20 anchors contrast code and proofs with grammar and translation. All 150 problems land in the same narrow middle zone (P between 0.41 and 0.53), so its threshold sorts them almost at random.

### Cost vs accuracy

![Cost vs accuracy frontier](assets/iterate/pareto.png)

Best accuracy each router reaches without going over a cost budget:

| Budget | Build | Trained embedding | Entropy (mean) | Entropy (max) | Hybrid |
|---|---|---|---|---|---|
| ≤ 0.25 | **52.0%** | 50.7% | 50.0% | 50.7% | 50.0% |
| ≤ 0.50 | 61.3% | 64.7% | **66.0%** | 64.7% | 61.3% |
| ≤ 0.75 | 72.0% | **78.0%** | 76.7% | 76.0% | 75.3% |

Cheapest way to reach at least 95% of the strong model's accuracy (≥ 81.7%):

| Router | Cost |
|---|---|
| **Trained embedding** | **0.84** |
| Build | 0.91 |
| Entropy (max) | 0.92 |
| Entropy (mean) | 0.93 |
| Hybrid | 0.95 |

So the best detector is not always the cheapest router:

- **Around half the budget, the entropy cascade wins.** It reaches 66.0% at cost 0.49, against 61.3% for the Build router.
- **Near strong-model accuracy, the cascade's overhead decides.** The cascade has already paid for the weak answer on every problem it escalates. When most problems need escalating, that extra 17% per problem adds up, and a router that skips the weak call becomes cheaper.
- **The hybrid did worse than entropy alone.** With 384 embedding features and only 150 examples it overfits, and the embedding dilutes the entropy signal.

### The bat-and-ball blind spot did not show up

![Trap questions](assets/iterate/traps.png)

In the Build I predicted the classic bat-and-ball question would fool a small model. It didn't. **The 0.5B model answered "5 cents" correctly, and also got all three variants I wrote** (glove and cap, pen and notebook, sandwich and juice). This puzzle and its algebra pattern are probably well represented in the training data.

The traps that did break the small model were different:

- exponential growth (lily pads, bacteria, algae): answered 2, 3 and 1 instead of 47, 59 and 29;
- "you pass the person in second place": answered 101;
- 5 machines and 5 widgets;
- the pill schedule;
- the clock strikes;
- the fence posts.

It got 20 of the 30 traps wrong. The 3B model missed one ("when I was 6 my sister was half my age").

On 15 of those 20 failures the weak model's mean entropy was 0.3 nats or higher, for example 0.81 on "second place" and 0.63 on the lily pads. The Build router gave every trap nearly the same score. The trained embedding router could also spot some of them, but only after it had seen labelled examples from the same benchmark.

## Honest limits

- **Small models and a small benchmark.** 0.5B vs 3B on 150 problems; one wrong answer moves accuracy by 0.7 points.
- **The cost is a compute proxy, not an API bill.** With real API prices the gap is bigger (my Build's own price table puts the mini model at 4% of the frontier model, not 17%), which would shrink the cascade's overhead. I did not measure that.
- **Greedy decoding, one run.** A 512-token limit cut off 7 weak and 5 strong answers, and those count as wrong.
- **Same data for training and testing.** The trained routers use 5-fold cross-validation on the same 150 problems, so they see the benchmark's distribution; the entropy cascade does not.
- **Trap questions are mine.** I wrote them, so they reflect what I expected to be hard.

## What this sets up for Create

1. **Entropy is a strong, training-free signal**, but a cascade has to pay for the weak answer before it can read it. A natural next step is to read the entropy of the first few tokens and escalate early, before the full weak answer is paid for.
2. **Predicting difficulty from the prompt alone failed in my own Build.** The useful information was in the model's behaviour, not in the words of the question.

## Reproduce

```bash
pip install -r requirements-iterate.txt
python3 -m pytest tests -q                       # 18 tests
python3 -m cascade.dataset                       # data/iterate/problems.json (150)
python3 -m cascade.generate --model weak         # ~15 min on an M5, resumable
python3 -m cascade.generate --model strong       # ~45 min, resumable
python3 -m cascade.evaluate                      # data/iterate/results.json
python3 -m cascade.plots                         # assets/iterate/*.png
```

Code: `cascade/` (grading, dataset, generation with entropy, routers, evaluation, plots) and `tests/`. The Build code in `router/` is reused unchanged.
