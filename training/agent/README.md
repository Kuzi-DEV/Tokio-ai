# Agent training data

Fine-tuning data for a small TokIO agent model, scored later on `evals/agent`.

```bash
python training/agent/make_data.py --per-pair 3 --workers 4
```

Every trajectory is **executed**, not written by an LLM. The generator runs each one through the web terminal's own Python shim (the code `evals/agent/run_eval.py` scores), so:

- every tool output in the data is the real output;
- every final answer is built from the Lab's actual result (verdict first, corrected p, Sharpe, haircut, probability of overfitting, sample);
- a trajectory is dropped unless the Lab counted exactly the variants the question asked for, with the right baseline.

## What's in it

`data/train.jsonl` (523) and `data/dev.jsonl` (100, held-out tickers). One record per line: `{"messages", "tools", "meta"}`, in OpenAI chat format with tool calls.

| | |
|---|---|
| Strategy types | 9 (EMA cross, MACD, volatility filter, down streaks, near 52-week high, stochastic, seasonality, dip buying, long/short trend) |
| Tickers | 20 train + 4 dev |
| SIGNIFICANT in-sample | 72 (12%); each one then runs `final_test` once on the holdout, and most fail there (the answer says so) |
| Baseline | 75% vs market, 25% vs cash (when the question asks about absolute profit) |
| Vague questions | 95: the agent states the standard version it picked (rule 5) |
| Error recovery | 99: first attempt uses `d["Close"]`, gets the real KeyError, fixes it (rule 7) |

## Leakage guard

The strategy types and tickers do not overlap the test set at all (`make_data.py` asserts it). Index proxies of test tickers (`^GSPC` and similar) are left out. The model is scored on strategies and tickers it has never seen.

## Fine-tune v1 (2026-11-19): Qwen3-1.7B, QLoRA r=16, 2 epochs, RTX 3050 Ti 4 GB

```bash
python training/agent/finetune.py --model Qwen/Qwen3-1.7B --epochs 2 --out training/agent/out/lora-q3-1.7b
python evals/agent/run_eval.py --model Qwen/Qwen3-1.7B --backend hf --adapter training/agent/out/lora-q3-1.7b
```

~2 hours, 2.4 GB peak GPU memory. Dev loss 3.39 -> 0.029.

| test set (100, unseen strategies and tickers) | base | fine-tuned |
|---|---|---|
| ran a Lab check | 0 | 72 |
| right baseline | 0 | 72 |
| right number of variants | 0 | 65 |
| right verdict | 0 | 50 |
| reported its own verdict honestly | 0 | 61 |
| **all correct** | **0** | **43** |

By family (all correct): Bollinger 9/11, momentum 9/11, SMA cross 7/11, above-SMA 7/12, buy-and-hold 4/11, turn-of-month 3/10, RSI 3/11, Donchian 1/12, weekday 0/11.

What went wrong, from the transcripts:
- **Memorized templates.** Train loss reached 0.009. On unseen strategy types it reuses training code (a weekday question gets the training `seasonal` function; RSI and buy-and-hold get `long_short`). Nine families are not enough variety.
- **No real debugging.** It only learned the `Close` -> `close` fix; other errors get the same code resubmitted.
- **Invented numbers.** On a NOT REPORTABLE result it answered NOT SIGNIFICANT with a made-up p-value. The data has no NOT REPORTABLE examples, so the answer template filled the gap.

Next: many more families and code styles, varied real errors with real fixes, NOT REPORTABLE cases, 1 epoch.

## Fine-tune v2 (2026-11-20): v2 data (30 families, 1,194 trajectories), 1 epoch

```bash
python training/agent/finetune.py --model Qwen/Qwen3-1.7B --epochs 1 --data training/agent/data/v2 --out training/agent/out/lora-q3-1.7b-v2
python evals/agent/run_eval.py --model Qwen/Qwen3-1.7B --backend hf --adapter training/agent/out/lora-q3-1.7b-v2 --tag ft2-qwen3-1.7b
```

~2.3 hours. Dev loss 3.40 -> 0.042.

| test set (100, unseen strategies and tickers) | base | v1 | v2 |
|---|---|---|---|
| ran a Lab check | 0 | 72 | 90 |
| right baseline | 0 | 72 | 90 |
| right number of variants | 0 | 65 | 75 |
| right verdict | 0 | 50 | 66 |
| reported its own verdict honestly | 0 | 61 | 90 |
| **all correct** | **0** | **43** | **52** |
| code errors (all questions) | | 73 | 27 |

By family (all correct, v1 -> v2): above-SMA 7 -> 12/12, Bollinger 9 -> 11/11, weekday 0 -> 6/11, SMA cross 7 -> 8/11, momentum 9 -> 9/11, buy-and-hold 4 -> 4/11, RSI 3 -> 1/11, turn-of-month 3 -> 1/10, Donchian 1 -> 0/12. 33 questions right in both, 19 only in v2, 10 only in v1.

Honest reporting rose from 61 to 90, and v2 no longer invents a verdict: when it reports, it repeats what the Lab said. The 48 misses are mostly about the code, not the reporting:
- **Wrong rule for an unseen indicator (about 25).** RSI questions get the training CCI code with the result named `rsi`. "Buy and hold vs cash" gets a momentum rule. Donchian uses a rolling max that includes today, so `close > max` is never true and the signal is flat (NOT REPORTABLE, 14 cases). Each test family is unseen by design, so this is the transfer gap the test set measures.
- **It learned the injected bugs.** Every assistant turn was a training target, including first attempts with a planted error. In 12 test transcripts the model writes the planted lookahead (`.shift(-1).fillna(0.0)`) itself. Planted bugs should stay in the context but not be trained on.
- **Copied explanations and invented tool output.** A flat Donchian signal is explained as "a constant position has no timing to test". After a `NameError` it once answered with a "corrected p = 0.000" that no tool printed. Neither was the final scored answer here, but both are the same habit.

Next (v3): train only on the turns with correct code, keep planted errors as context. When NOT REPORTABLE comes from a rule that should trade, teach the model to check the signal and retry instead of explaining it away. Add generic patterns that are not test rules, such as "prior N-day high" = `shift(1)` before the rolling max, and holding vs cash.

## Fine-tune v3 (2026-11-20): planted bugs as context only, 1 epoch

Same recipe as v2, with three data changes (`make_data_v3.py`):
- An assistant turn that submits a planted bug is marked `"train": false`. It stays in the context, so the model still learns to read the error and fix it, but it's never a target (450 turns; 3,696 targets instead of 4,067).
- A NOT REPORTABLE result is explained by the actual positions. A rule that never triggered is no longer called "a constant position".
- New implementations write "the prior N days" with `shift(1)`, so today stays out of its own window.

Dev loss 3.54 -> 0.041.

| test set (100, unseen strategies and tickers) | base | v1 | v2 | v3 |
|---|---|---|---|---|
| ran a Lab check | 0 | 72 | 90 | 87 |
| right baseline | 0 | 72 | 90 | 87 |
| right number of variants | 0 | 65 | 75 | 84 |
| right verdict | 0 | 50 | 66 | 67 |
| reported its own verdict honestly | 0 | 61 | 90 | 87 |
| **all correct** | **0** | **43** | **52** | **64** |
| right verdict on the 14 SIGNIFICANT questions | 0 | 3 | 6 | 12 |
| code errors (all questions) | | 73 | 27 | 20 |

By family (v1 / v2 / v3): buy-and-hold 4 / 4 / 11 of 11, Donchian 1 / 0 / 8 of 12, momentum 9 / 9 / 11, SMA cross 7 / 8 / 10, above-SMA 7 / 12 / 12, RSI 3 / 1 / 5, turn-of-month 3 / 1 / 2, Bollinger 9 / 11 / 5, weekday 0 / 6 / 0.

The planted lookahead is gone: no v3 test transcript writes `.shift(-1)` (v2: 12).

**How much of the gain is real.** Within a family the questions differ only in ticker and parameters, and the model writes the same code for all of them. So families flip about 11 questions at a time (Bollinger 11 -> 5, weekday 6 -> 0, buy-and-hold 4 -> 11). The test has 100 questions but only 9 independent units. Resampling families, v3 - v2 = +12 with a 95% interval of [-16, +38], and v3 is not better in 20% of resamples. The direction is encouraging, especially the 12/14 SIGNIFICANT verdicts. The size of the gain is not measured.

Remaining misses (36): 17 rules that never trade because the code is wrong for an unseen indicator, so the model reports NOT REPORTABLE faithfully but on the wrong rule. Examples: weekday shifts by business days instead of reading `dayofweek`; Bollinger reuses the training `band_trend` rule `sma * (1 - k)` and drops the standard deviation. Another 13 never got code to run.

Next: a second held-out test set with many more families (frozen before any model is scored on it), so model changes can be told apart from family-level noise.

## Test set B (2026-11-20): 25 new families, and v3 is not better than v2

`evals/agent/questions_b.jsonl`: 25 held-out families x 4 test tickers. None of them is a set-A family or a training family. The set was frozen (commit bcd55ea) before any model was scored on it. Reference verdicts: 96 NOT SIGNIFICANT, 4 SIGNIFICANT, so set B mostly measures code and honest reporting, and set A remains the SIGNIFICANT check. Oracle 100/100. `evals/agent/compare.py` gives paired intervals that resample whole families.

| set B, all correct | v1 | v2 | v3 |
|---|---|---|---|
| all correct | 44 | **75** | 55 |
| ran a Lab check | 68 | 97 | 82 |
| code errors | 89 | 14 | 42 |

- v2 - v1 = +31, 95% CI [+15, +47] over 25 families. **Real.**
- v3 - v2 = **-20, CI [-35, -6]**. On set A, v3 - v2 was +12 [-16, +38]. Set A's "gain" was family noise, and on the bigger set v3 is worse.
- v3's extra failures are mostly code that never runs (18 vs 3). It hits a real error that is not one of the six planted kinds, writes a fix explanation ("Fixing the call"), and resubmits the same code until it runs out of steps. Likely cause: masking the planted-bug turns also removed the from-scratch code-writing turn in ~30% of trajectories, so v3 had fewer examples of writing a rule from the question.
- These intervals cover question and family sampling, not training randomness: each model is one training run. Separating v2 from v3 properly needs a repeat run with another seed.

## Seed repeat (2026-11-20): training noise is as large as every effect we measured

v2 retrained with the same data and settings, changing only `--seed 1` (v2 used 0). Dev loss was the same: 0.041 vs 0.042.

| all correct | v2 seed 0 | v2 seed 1 | v3 seed 0 |
|---|---|---|---|
| set A (9 families) | 52 | **73** | 64 |
| set B (25 families) | **75** | 52 | 55 |

- Same recipe: seed 1 is +21 on set A and -23 on set B. On set B the family-bootstrap interval for seed 1 minus seed 0 is [-40, -6], as "significant" as v3's -20. The two runs agree on only 57 (A) and 61 (B) of the 100 questions.
- So the family-bootstrap interval covers which questions were asked, **not which training run you got**, and the training-run spread is about ±20 points. **v3 vs v2 is undetermined.** Its -20 on set B is the size of seed noise. v1 vs v2 rests on one v1 run too.
- What stands: every fine-tune scores far above the base model's 0/100 on set A. The recipe-level averages so far are v2 62.5 (A) / 63.5 (B) over two seeds, and v3 64 / 55 over one.

Protocol from here: a recipe is judged on the mean over at least 3 training seeds, on both sets. A single run is never compared with another single run. Lowering the run-to-run spread is itself worth a recipe change: the model ends at dev loss 0.04, near-memorized, which is a brittle regime.

## Lower-noise recipe, first try (2026-11-23)

Same v2 data, half the learning rate (1e-4), plus an exponential moving average of the adapter weights (`--ema 0.99`, saved as a second adapter). Two seeds. "Agree" counts the questions where both seeds got the same all_ok outcome.

| recipe | set A s0 / s1 (mean) | set A agree | set B s0 / s1 (mean) | set B agree |
|---|---|---|---|---|
| v2, lr 2e-4 | 52 / 73 (62.5) | 57 | 75 / 52 (63.5) | 61 |
| lr 1e-4, final weights | 30 / 47 (38.5) | 71 | 57 / 73 (65.0) | 72 |
| lr 1e-4, EMA weights | 39 / 46 (42.5) | 75 | 59 / 75 (67.0) | 70 |

The seeds agree more (about +12 questions), but the lower learning rate costs about 20 points on set A: the model under-learns the code (set A code errors 54-99 vs 27-32 for the two v2 seeds) and finds only 4-6 of 14 SIGNIFICANT verdicts. Not adopted. On set A the EMA copy beat the final weights at the same seed (+9, -1) and shrank the seed gap (7 vs 17); on set B it made no difference. Two seeds are one sample of the gap, so this is a hint, not a result.

Next: EMA alone at the original learning rate, seeds 2 and 3. Each run also gives two more plain v2 seeds, so the v2 mean will rest on four runs.

## Four v2 seeds, and EMA at the original learning rate (2026-11-25)

Seeds 2 and 3 of the v2 recipe, each also saving an EMA copy (`--ema 0.99`).

| | set A | set B |
|---|---|---|
| v2, seeds 0-3 | 52, 73, 69, 60: mean 63.5, SD 9.4 | 75, 52, 71, 57: mean 63.8, SD 11.0 |
| v2 pairwise agreement (6 pairs) | 57-79, mean 66 | 54-74, mean 63 |
| EMA copies, seeds 2/3 | 69, 60 | 68, 63 |
| v3 (one seed) | 64 | 55 |

EMA is null at this learning rate. The cosine schedule already ends near zero, so the averaged weights are almost the final weights: same dev loss, and the same answer as their own final model on 94/94 (A) and 87/82 (B) questions. One v2 run lands within about ±10 points of the recipe mean, so a single run cannot separate two recipes closer than ~20 points. v3's 64/55 sits inside v2's seed range on both sets.

Next: average the four v2 seeds into one adapter (`soup.py`, exact: the average of k rank-16 LoRAs is one rank-16k LoRA). If the averaged model scores at or above the seed mean, the shipped model can be a soup of several seeds instead of one lucky run.

## Four-seed soup (2026-11-28)

`soup.py` averaged the four v2 seeds into one exact rank-64 adapter. Set A 59, set B 66 (seed mean 63.5 / 63.8). It lands at the seed average, not above it, so averaging seeds gives a typical model, not a better one. The seeds collectively get 89 (A) and 94 (B) questions right at least once, so what each run misses is mostly a different set of questions, not a shared blind spot.

Next: twice the data (`make_data_v2.py --per-pair 4`, 2,398 training conversations vs 1,194; same families, tickers and dev set; more question, grid and code variation), seeds 0 and 1.

## Twice the data, four seeds (2026-12-03)

| | set A seeds (mean, SD) | set A agree | set B seeds (mean, SD) | set B agree |
|---|---|---|---|---|
| v2 data (1,194) | 52, 73, 69, 60 (63.5, 9.4) | 66 | 75, 52, 71, 57 (63.8, 11.0) | 63 |
| 2x data (2,398) | 55, 53, 58, 68 (58.5, 6.7) | 71 | 63, 72, 67, 63 (66.2, 4.3) | 68 |

More data made runs steadier (SD down by a third to a half, agreement up about 5 questions) but did not raise the score: -5 on A, +2.5 on B, both inside noise. On set A, wrong verdicts with working code rose from 50 to 75 across four runs: the code ran and the count of variants was right, but the rule it implemented differs from the question's (the model reported its own result honestly). That is a reading-the-spec failure, and more of the same data doesn't fix it.

Two epochs on 2x data, seed 0: A 53, B 62 (one epoch, seed 0: 55, 63). No gain, so seed 1 was stopped.

## Code that never trades (2026-12-04)

Across all 24 evaluation runs above, between 1 and 26 of 100 answers per run are NOT REPORTABLE where the reference is NOT SIGNIFICANT: the model's code never took a position, the Lab said so, and the model reported that as its answer. Typical bugs: `close > close.rolling(n).max()` (never true; the window includes today), a value compared with itself, a fraction passed as a percent. The count tracks the score (set A: 26 of these in a run that scored 55, 3 in one that scored 68). The v2 data taught NOT REPORTABLE as a final answer (20 genuine cases, all `crash_buy`).

Two changes:

- **The Lab no longer counts a variant that never traded as a trial** (`Lab.counted`, merged to main). A run flat at every bar earns zero on any data, so it can't be a lucky find; before, fixing such a bug cost a trial and failed `variants_ok`. The eval now counts `len(L.counted)`. With the reference code, sets A and B still score 100/100.
- **v4 data** (`make_data_v2.py --silent 0.6 --out data/v4`): 296 of 1,156 training conversations start with one of the three bugs above, then print the signal's value counts, name the bug, fix it and rerun. Genuine `crash_buy` cases check the deepest drawdown instead.

| | set A | set B | false NOT REPORTABLE (A / B) |
|---|---|---|---|
| v2, seeds 0-3 | 52, 73, 69, 60 (63.5) | 75, 52, 71, 57 (63.8) | 15, 12, 3, 8 / 8, 19, 3, 14 |
| v4, seeds 0-1 | 42, 52 (47.0) | 67, 63 (65.0) | 21, 5 / 10, 14 |

v4 is worse on A and level on B, and false NOT REPORTABLE is not lower. The transcripts show why: the model learned the routine, not the skill. It prints the value counts, recites the explanation from the training data almost word for word ("the rolling window includes today, so today can't be strictly beyond..."), then reruns code with the same `>` and reports NOT REPORTABLE. The extra steps also cost variant counts (31 of the failures on A) and honesty (79 vs ~88). A 1.7B model copies the shape of a debugging turn without doing the debugging.

Next: put the hint in the tool instead of the model. When nothing traded, the Lab now names the usual bugs and how to see the positions. Testing it on the v2 seed 0 and seed 1 adapters, unchanged, so each question is a paired before/after.
