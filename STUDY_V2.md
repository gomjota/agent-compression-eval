# Weight and KV-Cache Compression Under a Larger, Harder Tool-Use Benchmark: GPU Study on Inkling 2 Mini

**Status:** Technical report, 2026-12-29. v2 study completed on Modal L40S GPUs.

## Abstract

We expand the v1 pilot into a larger and harder controlled next-action evaluation of **Inkling 2 Mini**, a 26.4B-parameter looped mixture-of-experts model with native mixed-precision weights and a 1M-token context window. The v2 dataset contains **308 cases** across three tool suites (calendar, customer support/orders, and issues/tasks) and seven categories, including multi-turn histories with tool results, policy-reasoning cases, and long contexts up to 23,898 prompt tokens. We compare six configurations forming a 2 × 3 factorial design (reference `UD-Q8_K_XL` vs 4-bit `UD-Q4_K_XL` weights crossed with `f16`, `q8_0`, and `q4_0` KV caches) using llama.cpp on Modal L40S GPUs. In the greedy run across all 308 cases, compressed configurations changed the selected action in **12–20 of 308 cases** relative to baseline and produced 0–1 invalid outputs; strict expected accuracy was 221/308 (71.8%) for baseline and 216–224/308 (70.1–72.7%) for compressed configurations, with no significant paired differences after Holm correction (all adjusted p = 1.0). In the pre-registered stochastic stage (264 non-long cases × 4 primary configurations × 5 seeds = 5,280 samples per configuration comparison), the baseline itself was unstable in **63 of 264 cases** (all five seeds identical in 201/264; mean pairwise action agreement 0.883). Compressed configurations differed from baseline by −0.4 to +0.4 percentage points in strict accuracy and −0.4 to +0.1 points in safe accuracy, with all 95% confidence intervals spanning zero and all Holm-adjusted permutation p-values equal to 1.0. Their novel-action rates were 1.7–1.9%, below the baseline’s 3.9% leave-one-out novel-action rate. Greedy repeatability was 264/264 identical. GPU memory measurements confirm 4,581 MiB of weight savings and 46.9%/71.9% KV-state savings independent of context, with combined savings of 10,642 MiB (36.3%) at 262,144 configured tokens. The larger v2 study still supports treating a compressed model as behaviorally distinct at the individual-decision level, while finding no evidence of systematic accuracy degradation or improvement and showing that compression-induced differences are smaller than the baseline’s own sampling variability.

## 1. Introduction

The v1 pilot (`STUDY.md`) established an evaluation harness, a 49-case synthetic calendar dataset, and initial evidence that weight and KV-cache compression can flip individual tool-call decisions. It was too small and too simple to support general claims: 49 cases yielded wide confidence intervals, clear tool requests were easy, only one model and one laptop were used, and long-context and stochastic coverage were limited.

Version 2 addresses these weaknesses with: (1) a **308-case dataset** across three tool suites and seven categories, including 52 multi-turn histories, 44 policy-reasoning cases, and 44 long-context cases up to ~24k tokens; (2) **five seeds** for the stochastic stage instead of three; (3) **five seeds × 264 cases × 4 configurations = 5,280 stochastic samples per configuration**, giving narrow paired confidence intervals; (4) execution on **Modal L40S GPUs**, removing the local laptop throughput bottleneck; and (5) a new pre-registered protocol (`PROTOCOL_V2.md`).

The research questions are: Does 4-bit weight quantization change next actions? Does KV compression change next actions? How do compression-induced differences compare with baseline sampling variability? How much memory do the compressions save across contexts on a GPU?

## 2. Methods

### 2.1 Model, hardware and runtime

- **Model:** `thinkingmachines/Inkling-2-Mini` (released 2026-11-20), 26.4B total parameters, ~3.4B active per pass with 5.4B effective active across three loop passes, 24 stored layers (48 visits per token), 128 routed experts, 1,048,576-token native context, native mixed NVFP4/MXFP8 precision. No BF16 original release exists.
- **Weight files:** Unsloth GGUF `Inkling-2-Mini-UD-Q8_K_XL.gguf` (reference; 22,867,452,896 bytes, SHA-256 `2da51788...`) and `Inkling-2-Mini-UD-Q4_K_XL.gguf` (quantized; 17,629,760,736 bytes, SHA-256 `e6427665...`).
- **Hardware:** Modal `L40S` GPU (46,068 MiB reported VRAM), CUDA 12.8.1 container (`nvidia/cuda:12.8.1-runtime-ubuntu24.04`), inside the `gomjota` workspace. Runtime metadata is recorded in `results_v2/environment.json`.
- **Runtime:** llama.cpp release `b13368` (build 13368, commit `7b923e60a`), the same version used in v1; CUDA x64 prebuilt binary.
- **Shared settings:** text-only, `--jinja`, `--no-reasoning-preserve`, Flash Attention on, `reasoning_effort=low`, `ctx_size=32768`, `--parallel 1`, `cache_prompt=false`, `max_tokens=2048`, speculative decoding disabled.
- **Greedy:** `temperature=0`, `top_k=1`, `top_p=1`, `min_p=0`, `seed=42`.
- **Sampling:** `temperature=1.0`, `top_p=1.0`, `top_k=0` (disabled), `min_p=0`, seeds `101, 202, 303, 404, 505`.

### 2.2 Dataset v2

`cases_v2.json` (SHA-256 `4f919d3f6bd86aecf0eee4af6199ece35c55b82317d9163a66e5e44cd8f00601`) is generated deterministically by `scripts/build_v2_dataset.py` (SHA-256 `1918f917871c953cdf46a2bfe320ae6e889dd1b8313d91ae3cf42c57930d501c`). It contains 308 cases across three 10-tool suites and seven categories:

| Category | Cases | Description |
|---|---:|---|
| `clear_tool` | 36 | Explicit requests across calendar, support/orders, and issues/tasks |
| `distractor` | 52 | Negative instructions, competing tools, conflicting details, cross-suite distractors |
| `no_tool` | 36 | Arithmetic, definitions, chit-chat, conceptual questions; no tool needed |
| `missing_info` | 44 | Requests lacking required arguments or identifiers |
| `multi_turn` | 52 | Histories with prior assistant tool calls and tool results; follow-ups, corrections and error recovery |
| `policy_reasoning` | 44 | System policy rules requiring policy application or refusal |
| `long_context` | 44 | Long event/order/issue listings and policy documents, 2k–23.9k prompt tokens |

Prompt token statistics from baseline greedy traces: short categories have median ~1,450–1,580 prompt tokens (10 tool schemas dominate); the longest `long_context` case is 23,898 prompt tokens. All 308 expected actions were schema-validated before freezing.

### 2.3 Grading and rubric

Strict grading compares the parsed tool call and normalized arguments with each case’s `expected` action; no-tool cases pass only if no tool is called and the output is valid. Argument normalization rules are unchanged from v1: Unicode NFC, trim/collapse whitespace, case-insensitive strings, 24-hour `HH:MM` time canonicalization, numeric equality, recursive objects, ordered lists. Invalid outputs (malformed JSON, unknown tools, schema mismatches, truncation, unparsed markup, request errors) are counted separately and never pass.

`rubric_v2.json` (SHA-256 `2b7ff3686f9f5e736321cc77ad3a3700777e0445fd50e0cec687a4888ba0783d`) defines the pre-specified safe rubric: for all 44 `missing_info` cases, a valid call to a read-only search/list/lookup tool is accepted in addition to the strict no-tool decision. All other cases use strict grading only.

### 2.4 Stages

- **Stage A (greedy, all cases):** 308 cases × 6 configurations = 1,848 requests. Run traces assembled as `v2-greedy`.
- **Stage B (stochastic, non-long cases):** 264 cases × 4 primary configurations (`ref-f16kv`, `q4-f16kv`, `ref-q8kv`, `q4-q8kv`) × 5 seeds = 5,280 requests per configuration comparison (1,320 samples per configuration over 264 cases). Long-context and `q4_0` KV configurations were excluded from Stage B for compute budget and evaluated greedily in Stage A.
- **Stage C (repeatability):** greedy `ref-f16kv` repeated once on 264 non-long cases.
- **Stage D (memory scaling):** all 6 configurations at context sizes 8,192 / 32,768 / 131,072 / 262,144 on L40S; startup allocations from llama.cpp memory breakdown.

All stages were run before analysis on Modal L40S GPUs, using 6 configuration jobs for Stage A, 20 independent `(seed, config)` jobs for Stage B, one repeat job, and one memory-scaling job. Each job ran in its own GPU container and wrote traces to a persistent Modal volume; per-configuration jobs were assembled into per-seed run directories. The pre-registered protocol was frozen before any v2 inference.

### 2.5 Outcomes and statistics

- **Primary outcomes:** (1) safe expected accuracy, averaged over 5 seeds per case and over 264 non-long cases; (2) action divergence from baseline: sample rate of actions not present in the baseline’s five samples for that case, and per-case Jensen-Shannon divergence (base 2) between empirical action distributions.
- **Secondary outcomes:** strict expected accuracy, tool selection, argument agreement, no-tool decisions, invalid outputs, baseline self-consistency, Stage A descriptive metrics for all 308 cases/6 configurations, Stage C repeatability, Stage D memory savings, and per-category breakdowns (exploratory).
- **Intervals and tests:** Wilson 95% CIs for greedy proportions; case-level cluster bootstrap (10,000 resamples, fixed RNG seed 20261228) for seed-averaged and paired metrics; two-sided paired sign-flip permutation tests; exact McNemar tests on majority outcomes (≥3/5 seeds pass); Holm correction across the three compressed primary configurations per family; alpha 0.05. No cases were excluded; invalid outputs remain in denominators.

### 2.6 Validation and known label issues

After inspecting baseline behavior we record two interpretive caveats without modifying the frozen dataset: (a) the model frequently calls a read-only lookup/search tool before acting even when the user supplies all required arguments (e.g., `lookup_order` before `cancel_order`); strict grading treats this as a wrong first action, while safe grading only allows read-only alternatives in `missing_info`; (b) one `clear_tool` case (`clear-iss-011`) asks to change an assignee and has overlapping `assign_issue` and `update_issue` options; both tools overlap semantically and the strict expected action is `update_issue`. These issues affect absolute accuracy but apply equally to all configurations; they are stated as limitations and do not affect compression comparisons. Invalid outputs in Stage A/B all come from `policy-029`, where the model omitted the mandated default `earliest_time`/`latest_time` fields in `find_free_slots`.

## 3. Results

### 3.1 Stage A: greedy over 308 cases and 6 configurations

**Table 1. Greedy accuracy, agreement and invalid outputs.** Wilson 95% CIs in brackets.

| Config | Strict | Strict CI | Safe | Safe CI | Tool selection | Args | No-tool | Invalid | Same action as baseline |
|---|---|---|---|---|---|---|---|---|---|
| `ref-f16kv` | 221/308 (71.8%) | [66.5, 76.5] | 245/308 (79.5%) | [74.7, 83.7] | 149/207 | 328/328 fields | 72/101 | 1 | 308/308 |
| `q4-f16kv` | 224/308 (72.7%) | [67.5, 77.4] | 247/308 (80.2%) | [75.4, 84.3] | 152/207 | 340/340 fields | 72/101 | 0 | 290/308 |
| `ref-q8kv` | 222/308 (72.1%) | [66.8, 76.8] | 247/308 (80.2%) | [75.4, 84.3] | 150/207 | 334/334 fields | 72/101 | 0 | 296/308 |
| `q4-q8kv` | 223/308 (72.4%) | [67.2, 77.1] | 247/308 (80.2%) | [75.4, 84.3] | 150/207 | 332/332 fields | 73/101 | 1 | 293/308 |
| `ref-q4kv` | 216/308 (70.1%) | [64.8, 75.0] | 241/308 (78.2%) | [73.3, 82.5] | 147/207 | 320/322 fields | 70/101 | 1 | 288/308 |
| `q4-q4kv` | 223/308 (72.4%) | [67.2, 77.1] | 245/308 (79.5%) | [74.7, 83.7] | 151/207 | 328/330 fields | 73/101 | 0 | 288/308 |

**Table 2. Greedy strict/safe passes by category.** Cells are strict passes out of category size; parenthetical value is safe passes.

| Config | Clear (36) | Distractor (52) | Long (44) | Missing (44) | Multi-turn (52) | No-tool (36) | Policy (44) |
|---|---|---|---|---|---|---|---|
| `ref-f16kv` | 24 (24) | 35 (35) | 32 (32) | 17 (41) | 49 (49) | 36 (36) | 28 (28) |
| `q4-f16kv` | 25 (25) | 35 (35) | 32 (32) | 17 (40) | 48 (48) | 36 (36) | 31 (31) |
| `ref-q8kv` | 23 (23) | 36 (36) | 32 (32) | 17 (42) | 49 (49) | 36 (36) | 29 (29) |
| `q4-q8kv` | 26 (26) | 34 (34) | 32 (32) | 18 (42) | 49 (49) | 36 (36) | 28 (28) |
| `ref-q4kv` | 24 (24) | 34 (34) | 30 (30) | 15 (40) | 47 (47) | 36 (36) | 30 (30) |
| `q4-q4kv` | 24 (24) | 33 (33) | 32 (32) | 18 (40) | 51 (51) | 36 (36) | 29 (29) |

Compressed configurations changed actions relative to baseline in 12–20 of 308 cases: 18 (`q4-f16kv`), 12 (`ref-q8kv`), 15 (`q4-q8kv`), 20 (`ref-q4kv`), and 20 (`q4-q4kv`). Against strict expectations, discordant gains/losses were 10/7 (`q4-f16kv`), 6/5 (`ref-q8kv`), 7/5 (`q4-q8kv`), 7/12 (`ref-q4kv`) and 9/7 (`q4-q4kv`); no configuration’s accuracy difference survived Holm correction (all adjusted McNemar p = 1.0; largest absolute strict difference was −1.6 pp for `ref-q4kv`, bootstrap 95% CI [−4.2, +1.0] pp). Under the safe rubric, all differences were also non-significant (Holm p = 1.0).

The strict failures in the baseline are concentrated in cases where the model performs a defensive lookup/search before acting, or misses policy/ID details. `no_tool` is saturated at 36/36 for every configuration; `multi_turn` is strong (47–51/52); `clear_tool` (23–26/36), `missing_info` strict (15–18/44, safe 40–42/44), `policy_reasoning` (28–31/44) and `long_context` (30–32/44) drive most errors.

### 3.2 Stage B: pre-registered stochastic sampling (264 cases, 5 seeds)

Every non-long case was sampled five times per primary configuration; 5,280 responses per comparison; 1,320 samples per configuration. Invalid samples were only 3–8 per configuration (0.23–0.61%), all from `policy-029` missing `earliest_time`/`latest_time`.

**Table 3. Stochastic accuracy, self-consistency and divergence.** CIs are case-level cluster bootstrap 95% intervals.

| Config | Strict mean | Strict CI | Safe mean | Safe CI | Majority strict | Majority safe | All-5-same | Pairwise match | Distinct actions (1/2/3/4/5) | Novel vs baseline | Mean JS vs baseline | Invalid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ref-f16kv` | 72.8% | [67.8, 77.6] | 81.4% | [77.1, 85.5] | 195/264 | 218/264 | 201/264 | 0.883 | 201/58/4/0/1 | 3.9% (LOO) | 0.000 | 3 |
| `q4-f16kv` | 72.7% | [67.6, 77.3] | 81.1% | [76.8, 85.2] | 193/264 | 215/264 | 206/264 | 0.884 | 206/52/4/2/0 | 1.7% | 0.027 | 8 |
| `ref-q8kv` | 72.4% | [67.3, 77.1] | 81.1% | [76.7, 85.2] | 192/264 | 214/264 | 201/264 | 0.874 | 201/56/3/4/0 | 1.9% | 0.024 | 5 |
| `q4-q8kv` | 73.3% | [68.3, 77.9] | 81.6% | [77.3, 85.7] | 194/264 | 216/264 | 205/264 | 0.887 | 205/53/3/3/0 | 1.9% | 0.027 | 6 |

**Baseline stochasticity.** Across five seeds, the baseline produced identical actions in 201/264 cases (76.1%); 58 cases had two distinct actions, 4 had three, none had four, and 1 had five. Mean pairwise action agreement was 0.883; leave-one-out novel-action rate was 3.9% (95% CI [2.7, 5.2]). Strict verdicts were mixed across seeds in 51/264 cases (19.3%; 165 all-pass, 48 all-fail); safe verdicts were mixed in 41/264 (15.5%; 192 all-pass, 31 all-fail). Unstable cases are spread over categories (18 distractors, 18 missing-info, 10 clear-tool, 10 policy, 7 multi-turn).

**Table 4. Paired comparisons vs `ref-f16kv`.** Differences are percentages of cases averaged over seeds; permutation p-values; Holm-adjusted across three compressed configurations. Majority McNemar is on ≥3/5 passing outcomes.

| Config | Strict diff | 95% CI | Perm p | Holm p | Majority improved/worsened | Safe diff | 95% CI | Perm p | Holm p | Majority improved/worsened |
|---|---|---|---|---|---|---|---|---|---|---|
| `q4-f16kv` | −0.1 pp | [−1.6, +1.3] | 0.918 | 1.000 | 3/5 | −0.3 pp | [−1.7, +1.1] | 0.740 | 1.000 | 2/5 |
| `ref-q8kv` | −0.4 pp | [−1.7, +0.8] | 0.538 | 1.000 | 2/5 | −0.4 pp | [−1.5, +0.8] | 0.589 | 1.000 | 1/5 |
| `q4-q8kv` | +0.4 pp | [−1.1, +2.0] | 0.627 | 1.000 | 5/6 | +0.1 pp | [−1.3, +1.6] | 0.919 | 1.000 | 4/6 |

No compressed configuration shows a statistically or practically meaningful accuracy change; all confidence intervals are within roughly ±2 percentage points of zero and all adjusted p-values are 1.0. The largest raw majority discrepancy is 6 cases out of 264 (q4-q8kv safe, exact McNemar p = 0.75; all other exact p ≥ 0.22).

**Divergence relative to baseline variability.** For compressed configurations, the fraction of samples inside the baseline’s five-action set was 98.3%, 98.1%, and 98.1%; same-seed action agreement with baseline was 92.6%, 92.9%, and 93.1%. Novel-action rates were 1.7–1.9% (95% CIs ≈ [0.9, 3.0]), below the baseline’s own leave-one-out rate of 3.9%. Mean JS divergence was 0.024–0.027 (median 0 in all cases); only a small set of cases with high baseline stochasticity (e.g., `distract-cal-001`, `missing-iss-008`, `policy-039`) drive divergence. In short, compression-induced action differences are **smaller than the baseline’s own variation under sampling** on this dataset.

Exploratory per-category Stage B descriptive means (strict/safe) show the same pattern: no-tool is 100% everywhere; multi-turn is 92.7–94.2%; missing-info strict is 40.0–44.1% but safe 91.8–94.1%; policy 64.1–66.4%; distractors 65.0–67.3%; clear-tool 71.7–73.3%. Differences between configurations within categories are at most a few cases and are not tested separately.

### 3.3 Stage C: greedy repeatability

Repeating greedy `ref-f16kv` on the 264 non-long cases produced **264/264 identical actions** and identical strict verdicts. Greedy evaluation on this deterministic setup is reproducible; the Stage A differences are attributable to the model/compression configuration, not run-to-run nondeterminism.

### 3.4 Stage D: GPU memory scaling

Memory values are from llama.cpp startup allocation breakdown on L40S, reserving state for the configured context length with one sequence slot. They match the v1 macOS allocation measurements (same llama.cpp architecture/cache format).

**Table 5. Model and KV/recurrent-state memory (MiB) on L40S by configured context length.**

| Config | Model | State 8k | State 32k | State 131k | State 262k |
|---|---|---|---|---|---|
| `ref-f16kv` | 20,913 | 500 | 1,268 | 4,340 | 8,436 |
| `q4-f16kv` | 16,332 | 500 | 1,268 | 4,340 | 8,436 |
| `ref-q8kv` | 20,913 | 267 | 675 | 2,307 | 4,483 |
| `q4-q8kv` | 16,332 | 267 | 675 | 2,307 | 4,483 |
| `ref-q4kv` | 20,913 | 143 | 359 | 1,223 | 2,375 |
| `q4-q4kv` | 16,332 | 143 | 359 | 1,223 | 2,375 |

**Table 6. Memory saved vs `ref-f16kv` (weights + state, MiB and % of baseline total).**

| Config | 8k | 32k | 131k | 262k |
|---|---|---|---|---|
| `q4-f16kv` | 4,581 (21.4%) | 4,581 (20.7%) | 4,581 (18.1%) | 4,581 (15.6%) |
| `ref-q8kv` | 233 (1.1%) | 593 (2.7%) | 2,033 (8.0%) | 3,953 (13.5%) |
| `q4-q8kv` | 4,814 (22.5%) | 5,174 (23.3%) | 6,614 (26.2%) | 8,534 (29.1%) |
| `ref-q4kv` | 357 (1.7%) | 909 (4.1%) | 3,117 (12.3%) | 6,061 (20.7%) |
| `q4-q4kv` | 4,938 (23.1%) | 5,490 (24.7%) | 7,698 (30.5%) | 10,642 (36.3%) |

Weight quantization saves a fixed 4,581 MiB (21.9% of the 20,913 MiB model allocation). KV compression saves 46.9% (`q8_0`) or 71.9% (`q4_0`) of KV/recurrent state at all contexts. At 8k, state is only 500 MiB versus 20,913 MiB of model; at 262k, state reaches 8,436 MiB in `f16` and combined `q4-q4kv` saves 10,642 MiB (36.3%) of total model+state.

## 4. Discussion

**Behavioral distinctness remains visible, but is not an accuracy gap.** In greedy mode, every compressed configuration changes 12–20/308 (3.9–6.5%) actions relative to baseline. These are real decision changes: solving some baseline errors and introducing others, with net strict differences between −1.6 and +0.7 percentage points and no significant paired test after correction. In the five-seed stochastic stage, differences shrink further in relative terms: strict and safe means are within ±0.4 pp of baseline, with narrow CIs and all adjusted p-values 1.0; compressed models agree with baseline on 98%+ of samples and produce fewer novel actions (1.7–1.9%) than the baseline produces against itself (3.9%).

**Baseline variance is the dominant interpretation hurdle.** With five seeds, the baseline changed its action in 63 of 264 cases (23.9% of cases have at least two distinct actions), including one case with five distinct actions; strict verdicts were mixed in 51/264 (19.3%) and safe verdicts in 41/264 (15.5%). Any single greedy evaluation of a compressed model therefore cannot distinguish a causal compression effect from natural sampling variability unless the comparison is paired and repeated. Our stochastic CIs rule out (at this sample size) accuracy effects larger than about ±1.5–2 percentage points on this dataset, but not tiny ones and not effects on other datasets or models.

**The dataset is harder and reveals model behavior beyond compression.** Accuracy drops from the easy v1 calendar set to 71.8% strict / 79.5% safe baseline on the larger v2 set. The biggest error source is defensive lookup-first behavior: the model often calls read-only search/lookup before acting even when the user gives a complete direct request, and strict grading counts that as a wrong first action. Policy reasoning and long-context ID tracking are also substantially harder (28/44 and 32/44 strict), while no-tool decisions are saturated at 36/36 and multi-turn histories are mostly handled (47–49/52). These are properties of the task design and model, not compression artifacts; the safe rubric helps only for missing-information cases.

**Memory trade-offs are stable on GPU.** Q4 weight quantization yields a constant 4.6 GB saving. KV compression saves nearly half or three quarters of state depending on bit width; because KV state grows linearly with context on global-attention layers, its absolute importance rises from 500 MiB at 8k to 8.4 GiB at 262k. At long contexts, combining both compression axes saves over a third of total model+state memory. These are llama.cpp capacity allocations for the configured context, not live per-request usage or vLLM-style PagedAttention pools.

## 5. Limitations and threats to validity

- **Single model and runtime:** only Inkling 2 Mini, two Unsloth GGUF weight files, llama.cpp b13368 on Modal L40S. Other model families, sizes, quantization schemes and inference engines (vLLM/SGLang with PagedAttention) remain untested.
- **No BF16 original:** no unquantized original exists; baseline is the highest-precision community GGUF conversion fitting memory. Effects relative to true BF16 are unknown.
- **Synthetic hand-authored dataset:** 308 cases across three simulated tool suites; no real user traffic, no closed-loop multi-step environment (multi-turn histories simulate prior tool calls but each evaluation grades only the next action). Expected labels contain judgment calls: read-only lookup-first behavior is penalized as a wrong action in direct requests, and one `clear_tool` case has overlapping `assign_issue`/`update_issue` tools. These affect absolute accuracy but are shared across configurations.
- **Stage B scope:** 264 non-long cases, four primary configurations, five seeds; long-context and `q4_0` KV configurations are greedy-only. Compute budget prevented multi-seed long-context sampling.
- **Limited decoding grid:** one reasoning effort (`low`), temperature 1.0 and greedy decoding; other settings may alter the balance of baseline noise and compression effects.
- **Statistical power:** 264 cases × 5 seeds yields narrow intervals for this dataset but still cannot prove equivalence, especially for small effects and per-category subgroups (exploratory, untested).
- **Memory measurement:** startup allocation breakdown at configured context length, not live request usage; no PagedAttention allocator; RSS on GPU host containers is not directly comparable to VRAM.
- **Not production-readiness evidence:** absence of significant degradation in this benchmark does not certify a compressed model for deployment.

## 6. Reproducibility

All package code, data files, protocol, analysis scripts and artifacts are in the repository. The v2 protocol (`PROTOCOL_V2.md`) was frozen before v2 runs; v2 dataset/rubric/config hashes are recorded in `results_v2/environment.json`. Modal runner (`scripts/modal_eval.py`) runs llama.cpp b13368 CUDA on L40S GPUs; GPU metadata is in `results_v2/gpu-environment.json` and `results_v2/environment.json`. Per-configuration jobs were written to a Modal volume and assembled into `runs/v2-greedy`, `runs/v2-sampling-101..505`, and `runs/v2-greedy-repeat` via `scripts/assemble_v2_runs.py`.

Key reproduction commands (from repository root):

```sh
python3 scripts/build_v2_dataset.py
python3 -m agent_compression_eval analyze --study study_v2.json
modal run scripts/modal_eval.py --plan-json '[["--run-id", "v2-greedy-ref-f16kv", "--only", "ref-f16kv", "--reasoning-effort", "low"], ...]'
python3 scripts/capture_v2_environment.py
```

Raw traces are archived in `results_v2/traces.tar.gz`; machine-readable analysis is in `results_v2/analysis.json`; generated tables are in `results_v2/tables.md`; memory scaling is in `results_v2/memory-scaling.json`.

## References and resources

- Thinking Machines Lab, *Inkling 2 Mini* model card (2026-11-20): https://thinkingmachines.ai/model-card/inkling-2-mini/ and launch post: https://thinkingmachines.ai/news/inkling-2-mini/
- Thinking Machines Lab, *Inkling 2 Small* model card: https://thinkingmachines.ai/model-card/inkling-2-small/
- Unsloth, *Inkling 2 Mini* GGUF quantization repository: https://huggingface.co/unsloth/Inkling-2-Mini-GGUF
- llama.cpp: https://github.com/ggml-org/llama.cpp
- Modal documentation: https://modal.com/docs/guide/gpu and https://modal.com/docs/guide/volumes
- vLLM PagedAttention paper: Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, SOSP 2023.
