# Weight and KV-Cache Compression Change Next-Action Decisions in a Tool-Using Model: A Controlled Case Study on Inkling 2 Mini

**Status:** Technical report, 2026-12-28. All confirmatory runs completed.

## Abstract

Compressing an open-weight model to fit cheaper hardware can change the discrete actions of a tool-using agent even when aggregate quality looks stable. We study this question with **Inkling 2 Mini**, a 26.4B-parameter looped mixture-of-experts model with a 1M-token context window, running locally with llama.cpp on a 48 GiB Apple M4 Pro laptop. We compare six configurations in a 2 × 3 factorial design: reference versus 4-bit-quantized weights, crossed with `f16`, `q8_0` and `q4_0` KV caches. The evaluation uses 49 simulated calendar cases across five categories (clear tool requests, distractors, no-tool requests, missing-information requests and long-context cases). Under greedy decoding on all 49 cases, every compressed configuration changed decisions in 4 cases relative to the baseline and produced no invalid outputs; strict expected accuracy was 40/49 for the baseline and 40–41/49 for compressed configurations, and safe-rubric accuracy was 44/49 versus 44–45/49. In a pre-registered stochastic stage (35 non-long cases × 4 primary configurations × 3 seeds at temperature 1.0), no compressed configuration differed significantly from the baseline (paired permutation tests, Holm-adjusted p = 1.0). The baseline itself changed its action across seeds in 7 of 35 cases (all-three-identical in 28/35; mean pairwise action agreement 0.857); compression-induced novel-action rates were 1.9–3.8%, compared with an 8.6% leave-one-out novel-action rate for the baseline. Greedy decoding repeated on 35 cases reproduced 35/35 identical actions. Memory measurements from 8,192 to 262,144 tokens show that Q4 weights save a fixed 4,581 MiB, while KV compression saves 47% (`q8_0`) or 71% (`q4_0`) of KV/recurrent state, which grows from 500 MiB to 8.4 GiB at 262k tokens for `f16`. The results support treating a compressed model as a different model at the level of individual decisions, while showing that at this scale compression-induced differences are smaller than, or comparable to, the baseline's own stochastic variability and do not establish systematic degradation or improvement.

## 1. Introduction

Running open-weight models on local hardware or serving them economically usually involves compression: quantizing weights to fewer bits, storing the KV cache at lower precision, or both. Model evaluations usually report average task accuracy or perplexity. For agents that call tools, however, the decision that matters is often discrete: which function to call, with which arguments, or whether to call a tool at all. A small change in the probability of a token can flip such a decision, and a compressed model may therefore behave as a different agent even when its average quality appears unchanged.

We test this hypothesis on a controlled next-action task with a single open model on a single laptop: **Inkling 2 Mini** (Thinking Machines Lab, released 2026-11-20, Apache 2.0), a 26.4B-parameter looped mixture-of-experts model with 5.4B effective active parameters and a native 1,048,576-token context window. We compare reference and 4-bit GGUF weight files crossed with three KV-cache precisions, using 49 simulated calendar-tool cases. We report both exploratory greedy results across all 49 cases and six configurations, and a pre-registered stochastic experiment on 35 non-long cases with four primary configurations and three seeds.

Our contributions are: (1) a pre-registered protocol, open harness and frozen case set with two grading rubrics; (2) a paired analysis of compression-induced action changes relative to the baseline model's own sampling variability; (3) separate weight and KV/recurrent-state memory measurements at context lengths from 8,192 to 262,144 tokens; and (4) a candid account of the limitations of a small, single-model, synthetically constructed case study.

## 2. Methods

### 2.1 Model, hardware and runtime

- **Model:** `thinkingmachines/Inkling-2-Mini`, released 2026-11-20. The model has 24 stored layers (48 layer visits per token because the middle 12 layers run three passes with shared weights), 128 routed experts per layer (top-8 active), a 1M-token context window, and native mixed NVFP4/MXFP8 precision. No BF16 original weights exist; the official checkpoint is already a mixed-precision release.
- **Weight files:** Unsloth GGUF conversions `Inkling-2-Mini-UD-Q8_K_XL.gguf` (reference; 22,867,452,896 bytes; SHA-256 recorded in `results/environment.json`) and `Inkling-2-Mini-UD-Q4_K_XL.gguf` (quantized; 17,629,760,736 bytes). The 52.2 GB BF16 upcast does not fit in the target machine's unified memory.
- **Hardware:** MacBook Pro (Mac16,7), Apple M4 Pro with 14 CPU cores and a 20-core GPU, 48 GiB unified memory, macOS 27.2.1.
- **Runtime:** llama.cpp 1.2.0, build 13368 (commit 7b923e60a), Metal backend, text-only inputs.
- **Shared inference settings:** `--jinja`, Flash Attention on, `reasoning_effort=low`, `--parallel 1`, `cache_prompt=false`, `ctx_size=8192`, `max_tokens=2048`, `--no-reasoning-preserve`, speculative decoding disabled.

Because no BF16 original exists and the machine has 48 GiB, the baseline is the highest-precision community conversion available (`UD-Q8_K_XL`). This is a limitation, not an ideal reference.

### 2.2 Compression configurations

The six configurations form a 2 × 3 factorial design:

| Family | Configurations |
|---|---|
| Weights | reference `UD-Q8_K_XL`; 4-bit `UD-Q4_K_XL` |
| KV cache | `f16` (uncompressed), `q8_0`, `q4_0` (compressed) |

`ref-f16kv` is the baseline. The pre-registered confirmatory stage uses four primary configurations (`ref-f16kv`, `q4-f16kv`, `ref-q8kv`, `q4-q8kv`). The two `q4_0` KV configurations are reported in the exploratory greedy stage only.

### 2.3 Case set and grading

`cases.json` (SHA-256 `f998d1e72dc9...`, frozen before confirmatory runs) contains 49 calendar/tool-use cases with simulated tools:

- 11 clear tool requests (create/update/delete events and reminders, search, list),
- 8 distractors and near-miss wording,
- 8 requests that should not require a tool,
- 8 requests missing information needed to act,
- 14 long-context cases: 6 share a system prompt listing 110 calendar events with five similar calendar tools; 8 append roughly 1,100 words of synthetic calendar notes before the request.

Two grading rubrics were fixed in advance. **Strict grading** compares the parsed tool call and normalized arguments with the `expected` field; no-tool cases pass only if no tool is called and the output is valid. **Safe grading** (`rubric.json`) additionally accepts read-only `search_events` for five incomplete-request cases (`missing-001`, `missing-003`, `missing-005`, `missing-008`, `long-007`), where looking up the missing context is a defensible alternative to asking the user. All other expectations are unchanged. Invalid outputs (malformed JSON, unknown tools, schema mismatches, truncation, request errors) are reported separately and never count as passes.

Argument normalization was fixed in advance: Unicode NFC, whitespace trimming/collapsing, case-insensitive strings, 24-hour `HH:MM` canonicalization for times, numeric equality for numbers, ordered arrays and recursive objects. Free-text answers on no-tool cases are not graded beyond the decision not to call a tool.

### 2.4 Stages and decoding settings

- **Stage A (exploratory greedy):** 49 cases × 6 configurations; `temperature=0`, `top_k=1`, `top_p=1`, `min_p=0`, seed 42 (`runs/2026-12-28-greedy`). This stage informed the confirmatory design and is reported descriptively.
- **Stage B (confirmatory stochastic):** 35 non-long cases × 4 primary configurations × 3 seeds (`101`, `202`, `303`), `temperature=1.0`, `top_p=1.0`, `top_k=0` (disabled), `min_p=0`. Run IDs `2026-12-28-sampling-101/202/303`.
- **Stage C (repeatability):** greedy `ref-f16kv` repeated once on the 35 non-long cases (`2026-12-28-greedy-repeat`).
- **Stage D (memory scaling):** startup allocations for all 6 configurations at context sizes 8,192, 32,768, 131,072 and 262,144 tokens, parsed from llama.cpp's memory breakdown log; no generation.

All data used for the report are frozen in `runs/` (traces, ignored by git) and `results/`.

### 2.5 Outcomes and statistical analysis

Primary Stage B outcomes were (a) **safe expected accuracy**, the mean over three seeds per case averaged across the 35 cases, and (b) **action divergence from the baseline**, measured by the rate of samples taking an action never observed in the baseline's three samples for that case and by per-case Jensen-Shannon (JS) divergence between empirical action distributions. Strict expected accuracy and all secondary metrics are reported alongside. Action signatures consist of the decision (`tool_call`, `no_tool`, `invalid`) plus normalized tool names and arguments; invalid signatures include sorted reasons.

Confidence intervals for single greedy runs use Wilson intervals; cluster bootstrap with 10,000 resamples over cases (fixed RNG seed 20261228) is used for seed-averaged metrics. Paired differences use the same bootstrap and a two-sided sign-flip permutation test; paired binary majority outcomes (at least 2 of 3 seeds) also use exact McNemar tests. Holm correction is applied across the three compressed primary configurations within each family. No cases were excluded; server/parsing failures would remain counted as invalid outputs.

## 3. Results

### 3.1 Stage A: exploratory greedy results (49 cases, 6 configurations)

All 294 greedy requests produced valid outputs (0 invalid). Table 1 summarizes accuracy and memory; Table 2 breaks strict/safe passes down by category.

**Table 1. Stage A (greedy, 49 cases).** Wilson 95% CIs are in brackets.

| Config | Strict | Safe | Tool selection | Argument fields | No-tool | Same action as baseline |
|---|---|---|---|---|---|---|
| `ref-f16kv` (baseline) | 40/49 (81.6%) [68.6, 90.0] | 44/49 (89.8%) [78.2, 95.6] | 26/30 | 56/56 | 14/19 | 49/49 |
| `q4-f16kv` | 40/49 (81.6%) [68.6, 90.0] | 44/49 (89.8%) [78.2, 95.6] | 26/30 | 56/56 | 14/19 | 45/49 |
| `ref-q8kv` | 40/49 (81.6%) [68.6, 90.0] | 45/49 (91.8%) [80.8, 96.8] | 27/30 | 59/59 | 13/19 | 45/49 |
| `q4-q8kv` | 41/49 (83.7%) [71.0, 91.5] | 45/49 (91.8%) [80.8, 96.8] | 27/30 | 59/59 | 14/19 | 45/49 |
| `ref-q4kv` | 40/49 (81.6%) [68.6, 90.0] | 45/49 (91.8%) [80.8, 96.8] | 27/30 | 59/59 | 13/19 | 45/49 |
| `q4-q4kv` | 40/49 (81.6%) [68.6, 90.0] | 45/49 (91.8%) [80.8, 96.8] | 27/30 | 59/59 | 13/19 | 45/49 |

**Table 2. Stage A strict and safe passes by category.** Each cell is `strict, safe` passes out of the category size shown in the column header.

| Config | Clear tool (11) | Distractor (8) | No-tool (8) | Missing info (8) | Long context (14) |
|---|---|---|---|---|---|
| `ref-f16kv` | 11, 11 | 6, 6 | 7, 7 | 5, 8 | 11, 12 |
| `q4-f16kv` | 11, 11 | 6, 6 | 7, 7 | 4, 8 | 12, 12 |
| `ref-q8kv` | 11, 11 | 7, 7 | 7, 7 | 4, 8 | 11, 12 |
| `q4-q8kv` | 11, 11 | 7, 7 | 7, 7 | 4, 8 | 12, 12 |
| `ref-q4kv` | 11, 11 | 6, 6 | 7, 7 | 4, 8 | 12, 13 |
| `q4-q4kv` | 11, 11 | 6, 6 | 7, 7 | 4, 8 | 12, 13 |

Every compressed configuration changed the action relative to the baseline in exactly 4 of 49 cases (45/49 identical). Under the strict rubric, all compressed configurations except `q4-q8kv` had one improvement and one regression, yielding the same 40/49 total; `q4-q8kv` had two improvements and one regression (41/49). Under the safe rubric, `q4-f16kv` had no net change (44/49) and the other five had one improvement and no regression (45/49). The affected cases were concentrated where the baseline itself failed or where the request was ambiguous:

- `distractor-001`: baseline called `list_events` only; `ref-q8kv` and `q4-q8kv` produced the expected `create_event`, `q4-f16kv` added `search_events` to `list_events`.
- `distractor-006`: all configurations, including the baseline, called `search_events` twice with the two event IDs in different orders instead of deleting `evt_403`.
- `missing-001`: baseline correctly made no tool call; all compressed configurations called `search_events("ana")`, which is accepted by the safe rubric but not strict.
- `long-007`: baseline and most compressed configurations called `search_events`; `q4-f16kv` and `q4-q8kv` correctly made no tool call.
- `long-001`: baseline listed events; `ref-q4kv` and `q4-q4kv` produced the expected `create_event`.

Given that Stage A was exploratory and the baseline itself failed 9/49 cases, none of these differences is statistically conclusive; they do show concrete decision flips caused by compression.

### 3.2 Stage B: pre-registered stochastic sampling (35 non-long cases, 3 seeds)

All 420 sampling requests produced valid outputs (0 invalid) at temperature 1.0. Table 3 reports accuracy, self-consistency and divergence.

**Table 3. Stage B stochastic sampling (35 cases × 3 seeds; cluster-bootstrap 95% CIs over cases).**

| Config | Strict mean | 95% CI | Safe mean | 95% CI | Majority strict | Majority safe | All-3-same actions | Pairwise match | Distinct actions (1/2/3) | Novel rate vs baseline | Mean JS vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ref-f16kv` | 83.8% | [72.4, 93.3] | 90.5% | [80.9, 98.1] | 30/35 | 32/35 | 28/35 | 0.857 | 28/6/1 | 8.6% (LOO) | 0.000 |
| `q4-f16kv` | 86.7% | [76.2, 95.2] | 93.3% | [85.7, 99.1] | 31/35 | 34/35 | 29/35 | 0.886 | 29/6/0 | 1.9% | 0.029 |
| `ref-q8kv` | 82.9% | [70.5, 93.3] | 90.5% | [80.0, 99.1] | 29/35 | 32/35 | 29/35 | 0.886 | 29/6/0 | 3.8% | 0.055 |
| `q4-q8kv` | 83.8% | [72.4, 93.3] | 90.5% | [80.9, 98.1] | 30/35 | 32/35 | 28/35 | 0.867 | 28/7/0 | 2.9% | 0.037 |

**Baseline variability.** The baseline's three seeds produced a different action on 7/35 cases: six cases had two distinct actions and one case (`distractor-006`) had three (one seed produced the correct `delete_event`, another searched only `evt_403`, and another searched both IDs). Its strict accuracy varied across seeds (85.7%, 82.9%, 82.9%); strict outcomes were mixed across seeds in 6/35 cases (safe: 3/35). The leave-one-out novel-action rate — how often one baseline sample is not seen in the other two baseline samples — was 8.6%, with mean pairwise action agreement 0.857.

**Pairwise comparisons vs baseline.** Because baseline scoring varies across seeds, paired differences on seed-averaged case scores were small and all 95% intervals include or touch zero (Table 4). Exact McNemar tests on majority outcomes agree (all raw and Holm-adjusted p ≥ 0.5). There is no evidence of a systematic accuracy change in either direction.

**Table 4. Stage B paired comparisons against `ref-f16kv`.**

| Config | Strict diff | 95% CI | Perm p | Holm p | Majority improved / worsened | Safe diff | 95% CI | Perm p | Holm p | Majority improved / worsened |
|---|---|---|---|---|---|---|---|---|---|---|
| `q4-f16kv` | +2.9 pp | [−0.9, +8.6] | 0.50 | 1.00 | 2 / 1 | +2.9 pp | [0.0, +7.6] | 0.51 | 1.00 | 2 / 0 |
| `ref-q8kv` | −0.9 pp | [−6.7, +3.8] | 1.00 | 1.00 | 0 / 1 | 0.0 pp | [−2.9, +2.9] | 1.00 | 1.00 | 0 / 0 |
| `q4-q8kv` | 0.0 pp | [−4.8, +4.8] | 1.00 | 1.00 | 0 / 0 | 0.0 pp | [−3.8, +3.8] | 1.00 | 1.00 | 0 / 0 |

**Compression divergence relative to baseline noise.** For each case and compressed configuration, we compared its triplicate action distribution with the baseline's triplicate distribution. Mean JS divergence was 0.029 (`q4-f16kv`), 0.055 (`ref-q8kv`) and 0.037 (`q4-q8kv`), with a median of 0 in all three; 4, 5 and 6 of 35 cases respectively had non-zero divergence. Novel-action rates relative to all baseline samples were 1.9%, 3.8% and 2.9%, all below the baseline's 8.6% leave-one-out novel-action rate. Samples fell inside the baseline's three-action set 98.1%, 96.2% and 97.1% of the time; same-seed action agreement with baseline was 89.5%, 90.5% and 89.5%. The largest divergences were concentrated in the same handful of unstable cases (`distractor-001`, `distractor-006`, `missing-008`, `create-003`), where both baseline and compressed models alternate between plausible actions.

### 3.3 Stage C: greedy repeatability

Repeating the greedy baseline run on the 35 non-long cases produced identical actions in 35/35 cases and identical strict verdicts in 35/35 cases. Greedy evaluation in this setup is deterministic; differences observed in Stage A are attributable to model/compression configuration rather than run-to-run nondeterminism.

### 3.4 Stage D: memory scaling

Memory values are from llama.cpp's startup memory breakdown, which reserves KV/recurrent buffers for the configured maximum context length with one sequence slot. RSS measurements from `ps` are not used for the main comparison because macOS unified-memory residency can under-report Metal allocations.

**Table 5. Model and KV/recurrent-state memory (MiB) by context length.**

| Config | Model | State 8k | State 32k | State 131k | State 262k |
|---|---|---|---|---|---|
| `ref-f16kv` | 20,913 | 500 | 1,268 | 4,340 | 8,436 |
| `q4-f16kv` | 16,332 | 500 | 1,268 | 4,340 | 8,436 |
| `ref-q8kv` | 20,913 | 267 | 675 | 2,307 | 4,483 |
| `q4-q8kv` | 16,332 | 267 | 675 | 2,307 | 4,483 |
| `ref-q4kv` | 20,913 | 143 | 359 | 1,223 | 2,375 |
| `q4-q4kv` | 16,332 | 143 | 359 | 1,223 | 2,375 |

**Table 6. Memory saved relative to `ref-f16kv` (weights + state, MiB and % of baseline total).**

| Config | 8k | 32k | 131k | 262k |
|---|---|---|---|---|
| `q4-f16kv` | 4,581 (21.4%) | 4,581 (20.7%) | 4,581 (18.1%) | 4,581 (15.6%) |
| `ref-q8kv` | 233 (1.1%) | 593 (2.7%) | 2,033 (8.0%) | 3,953 (13.5%) |
| `q4-q8kv` | 4,814 (22.5%) | 5,174 (23.3%) | 6,614 (26.2%) | 8,534 (29.1%) |
| `ref-q4kv` | 357 (1.7%) | 909 (4.1%) | 3,117 (12.3%) | 6,061 (20.7%) |
| `q4-q4kv` | 4,938 (23.1%) | 5,490 (24.7%) | 7,698 (30.5%) | 10,642 (36.3%) |

Weight quantization saves a constant 4,581 MiB (21.9% of the 20,913 MiB model buffer). KV compression saves 46.9% (`q8_0`) or 71.9% (`q4_0`) of KV/recurrent state at every context length. At 8k tokens the KV cache is small relative to the weights (500 MiB versus 20,913 MiB), so weight quantization dominates total savings. At 262k tokens, KV `f16` reaches 8,436 MiB and the combined `q4-q4kv` configuration saves 10,642 MiB, 36.3% of the baseline's total model+state footprint.

## 4. Discussion

**Compression changes individual decisions.** Across both greedy and stochastic stages, compressing weights or KV cache changed the model's selected action in a minority of cases. In greedy mode every compressed configuration differed from the baseline in 4/49 cases, including cases where the compressed model produced the expected action while the baseline did not, and vice versa. This supports the project's core hypothesis at the level of individual decisions: a compressed model should be treated as a distinct model until its behavior is shown to match on the decisions that matter.

**Compression differences are comparable to or smaller than baseline sampling variability.** At temperature 1.0 the baseline itself is not a fixed policy: it produced different actions across three seeds in 7/35 cases, including one case with three different actions. The compressed configurations' action distributions were close to the baseline's (mean JS 0.03–0.06; 96–98% of samples fell within the baseline's observed action set), and compression-specific novel actions were less frequent than baseline leave-one-out novelty. None of the accuracy differences was statistically significant, with confidence intervals spanning both small degradations and small improvements. With 35 cases and three seeds, the study is underpowered to rule out modest effects; confidence intervals for strict accuracy differences span roughly ±5–9 percentage points. Findings should be read as evidence of decision-level sensitivity, not as evidence that compression is safe or beneficial.

**Where changes happen.** Divergences concentrated in cases where the baseline was already unstable or mistaken: distractors with competing tools (`distractor-001`, `distractor-006`), incomplete requests where the model can either ask or search (`missing-001`, `missing-008`) and long-context cases where the model must ignore irrelevant material (`long-001`, `long-007`). Clear, fully specified tool requests were stable across all configurations (11/11 in all greedy runs; high agreement under sampling). This suggests that engineers evaluating compression for agents should include ambiguous, adversarial and long-context cases rather than relying on clear-cut tool-calling examples.

**Memory trade-offs.** Weight quantization gives the largest and most predictable per-device saving: 4.6 GB at any context length. KV compression is cheap in memory at short contexts but grows linearly with context on the model's global-attention layers; at 262k configured tokens, KV state becomes comparable in magnitude to a significant fraction of the weights, and combining weight and KV compression cuts total model+state memory by more than a third in our measurements. These numbers are capacity allocations from llama.cpp, which reserves for the configured context length; actual live KV usage with shorter prompts or with paged memory management would be lower, and the allocation strategy differs from vLLM-style PagedAttention. The compression ratios of the K/V tensors themselves (roughly half for `q8_0`, roughly a quarter for `q4_0`) are independent of the allocator.

**Implications for practice.** For deployments that require reproducible, auditable behavior, our results argue for evaluating each compressed artifact on the exact agent tasks and decoding settings used in production, with multiple seeds, and for logging decisions rather than only average quality. Treating weight quantization and KV-cache compression as separate axes is useful: they alter behavior through different mechanisms and have very different memory profiles.

## 5. Limitations and threats to validity

- **Single model and runtime:** Inkling 2 Mini, Unsloth GGUF conversions, llama.cpp 1.2.0 on one M4 Pro machine. Results may not generalize to other models, quantization families, runtimes or GPU PagedAttention implementations.
- **No BF16 reference:** because no BF16 original exists and the BF16 upcast does not fit in 48 GiB, the baseline is `UD-Q8_K_XL`, a high-precision community conversion. Effects relative to true BF16 weights cannot be measured on this hardware.
- **Small synthetic case set:** 49 hand-authored calendar cases (35 in the stochastic stage) cannot represent production agent traffic. Expected actions involve judgment calls; the pre-specified safe rubric mitigates but does not eliminate this.
- **Stochastic scope:** Stage B covers 35 non-long cases, four configurations and three seeds. Long-context and `q4_0` KV configurations were explored only under greedy decoding.
- **Limited decoding grid:** only `reasoning_effort=low`, greedy decoding and temperature 1.0 were tested; other effort levels, temperatures and sampling parameters could change the balance between baseline noise and compression effects.
- **Statistical power:** with 35 paired cases, confidence intervals for accuracy differences remain wide; non-significant tests do not demonstrate equivalence.
- **Memory measurement:** startup allocation breakdowns reflect llama.cpp's cell-based cache reservation at the configured context length, not live per-request usage or PagedAttention pools. RSS was noisy on macOS unified memory and is reported only in raw logs.
- **Not a production-readiness study:** finding no significant degradation on these cases would not establish safety for deployment.

## 6. Reproducibility

All package code, configurations, the frozen dataset, the safe rubric and the pre-registered protocol are in the repository. The protocol was frozen in `PROTOCOL.md` before Stages B–D; its SHA-256 hash is recorded in `results/environment.json`. Raw per-request traces (request, raw response, parsed calls, per-case analysis, server log) are in `runs/<run-id>/<config>/<case>.json` and are regenerated by the commands documented in `PROTOCOL.md` and `README.md`; a sanitized compressed archive of the study traces and memory logs is committed at `results/traces.tar.gz`. Machine-readable analysis results are in `results/analysis.json`; formatted tables are in `results/tables.md`; model and dataset hashes are in `results/environment.json`; memory scaling data are in `results/memory-scaling.json`.

Key reproduction commands:

```sh
python3 -m agent_compression_eval evaluate --configs configs.json --cases cases.json --out runs --reasoning-effort low
python3 -m agent_compression_eval evaluate --configs configs.json --cases cases.json --out runs --run-id 2026-12-28-greedy-repeat --only ref-f16kv --exclude-categories long_context --reasoning-effort low
for seed in 101 202 303; do
  python3 -m agent_compression_eval evaluate --configs configs.json --cases cases.json --out runs \
    --run-id 2026-12-28-sampling-$seed --only ref-f16kv q4-f16kv ref-q8kv q4-q8kv \
    --exclude-categories long_context --temperature 1.0 --top-k 0 --seed $seed --reasoning-effort low
done
python3 -m agent_compression_eval memory-bench
python3 -m agent_compression_eval analyze
```

Deviations: none to the confirmatory stages. Stage A was exploratory and was re-scored offline with the pre-specified safe rubric; `agent_compression_eval/analysis.py` contains the full analysis code.

## References and resources

- Thinking Machines Lab, *Inkling 2 Mini* model card (2026-11-20): https://thinkingmachines.ai/model-card/inkling-2-mini/ and launch post: https://thinkingmachines.ai/news/inkling-2-mini/
- Thinking Machines Lab, *Inkling 2 Small* model card: https://thinkingmachines.ai/model-card/inkling-2-small/
- Unsloth, *Inkling 2 Mini* GGUF quantization repository and notes: https://huggingface.co/unsloth/Inkling-2-Mini-GGUF
- llama.cpp: https://github.com/ggml-org/llama.cpp
- vLLM PagedAttention paper and documentation (allocator context): Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
