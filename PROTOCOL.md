# Pre-registered protocol: Inkling 2 Mini compression evaluation

Version 2. Frozen on 2026-12-28T16:10Z before the stochastic sampling, greedy-repeat and memory-scaling runs. The earlier full greedy run (`runs/2026-12-28-greedy`) informed the design and is reported as exploratory.

## Research questions

- **RQ1.** Does 4-bit weight quantization (`UD-Q4_K_XL` vs the reference `UD-Q8_K_XL`) change the next action selected by the model?
- **RQ2.** Does KV cache compression (`q8_0` or `q4_0` vs `f16`) change the next action selected by the model?
- **RQ3.** How large are compression-induced differences compared with the baseline model's own run-to-run variability under sampling?
- **RQ4.** How much memory do weight and KV cache compression save, and how do the savings scale with context length?

## Model, hardware and runtime

- Model: `thinkingmachines/Inkling-2-Mini` converted to GGUF by Unsloth.
- Weight configurations: reference `Inkling-2-Mini-UD-Q8_K_XL.gguf` and quantized `Inkling-2-Mini-UD-Q4_K_XL.gguf`. The model has no BF16 original release; the reference file is the highest-precision community conversion that fits the hardware. File sizes and SHA-256 hashes are recorded in `results/environment.json`.
- Hardware: MacBook Pro, Apple M4 Pro (20-core GPU), 48 GiB unified memory, macOS 27.2.1.
- Runtime: llama.cpp 1.2.0, build 13368 (commit 7b923e60a), Metal backend.
- Shared settings: text-only, `--jinja`, `--no-reasoning-preserve`, Flash Attention on, `reasoning_effort=low`, `ctx_size=8192`, `--parallel 1`, prefix/prompt caching disabled per request (`cache_prompt=false`), `max_tokens=2048`, speculative decoding disabled.
- Greedy decoding: `temperature=0`, `top_k=1`, `top_p=1`, `min_p=0`, `seed=42`.
- Sampling decoding: `temperature=1.0`, `top_p=1.0`, `top_k=0` (disabled), `min_p=0`, `seed` in {101, 202, 303}.

## Dataset and grading

- `cases.json`: 49 calendar/tool-use cases in five categories: 11 clear tool requests, 8 distractors, 8 no-tool requests, 8 missing-information requests and 14 long-context cases (6 with a shared system prompt listing 110 calendar events, 8 with ~1,100 words of calendar notes).
- The dataset is frozen for the confirmatory stage. Strict grading uses the `expected` field. Metadata fields such as `category` do not affect prompts.
- Safe grading (`rubric.json`) adds read-only lookup (`search_events`) as an acceptable action for five incomplete-request cases where resolving missing information by lookup is defensible. All other strict expectations are unchanged. Both strict and safe outcomes are reported.
- Tool-call normalization: Unicode NFC, trim, collapse internal whitespace, case-insensitive strings; `time` values canonicalized to 24-hour `HH:MM`; dates compared as trimmed `YYYY-MM-DD`; numeric/boolean/null exact; arrays ordered; objects recursive.
- Invalid outputs are counted separately: request errors, malformed responses, invalid JSON arguments, unknown tools, schema mismatches, truncation (`finish_reason=length`) and unparsed tool-call markup.
- Answer text on no-tool cases is not graded beyond the decision not to call a tool.

## Stages

- **Stage A (exploratory, already collected).** Greedy run `runs/2026-12-28-greedy`: 49 cases × 6 configurations (2 weight variants × 3 KV cache types). Used descriptively; no confirmatory claims.
- **Stage B (confirmatory, stochastic).** 35 non-long cases (clear tools, distractors, no-tool and missing-information categories) × 4 primary configurations (`ref-f16kv`, `q4-f16kv`, `ref-q8kv`, `q4-q8kv`) × 3 seeds. The `q4_0` KV configurations are exploratory and not included in Stage B. Each case/config/seed is requested once. Run IDs: `2026-12-28-sampling-101`, `-202`, `-303`.
- **Stage C (repeatability check).** Greedy `ref-f16kv` repeated once on the 35 non-long cases (`run_id=2026-12-28-greedy-repeat`) to check whether greedy outputs reproduce Stage A.
- **Stage D (memory scaling).** Server startup memory breakdown for all 6 configurations at context sizes 8192, 32768, 131072 and 262144 tokens. No generation; model weights and KV/recurrent state allocations parsed from llama.cpp logs.

## Primary and secondary outcomes

- **Primary (Stage B):** per-configuration safe expected accuracy (mean over seeds and cases, with paired case-level bootstrap 95% CI for differences vs the baseline `ref-f16kv`), and action divergence from the baseline measured by the rate of samples taking an action never observed in the baseline's three seeded samples and mean per-case Jensen-Shannon divergence between empirical action distributions.
- **Secondary:** strict expected accuracy; tool selection; argument agreement; no-tool decisions; invalid outputs; baseline self-consistency (fraction of cases with identical action across all three seeds, mean pairwise agreement, number of distinct actions); Stage A descriptive metrics for all 49 cases and 6 configurations; Stage C greedy repeat agreement; Stage D memory savings by context length.
- Action signature: decision (`tool_call`, `no_tool`, `invalid`) plus normalized tool names and arguments; invalid signatures include sorted invalid reasons.

## Analysis plan

- Report all outcomes with confidence intervals. Confidence intervals for proportions use Wilson 95% intervals; paired comparisons use 10,000 case-level bootstrap resamples with a fixed RNG seed (20261228). Exact two-sided McNemar tests are reported for paired binary majority outcomes (at least 2 of 3 seeds passing). Holm correction is applied across the three compressed primary configurations within each family of tests.
- No case exclusions. Server or parsing failures remain in the denominator as invalid outputs.
- Any deviation from this protocol is recorded in the final report. Exploratory analyses are labeled as such.
- Limitations are explicit: one model family, one hardware/runtime, synthetic calendar tasks, no BF16 original, limited sample size; results are not production-readiness evidence.

## Reproducibility

- Commands and configuration files are committed in this repository. Expected outputs: `results/analysis.json`, `results/tables.md`, `results/memory-scaling.json` and `STUDY.md`.
- Model files live outside the repository in `~/.cache/agent-compression-eval/models/inkling-2-mini/`.
- Frozen file hashes (SHA-256): recorded in `results/environment.json`; `cases.json` and `rubric.json` are committed and must not change during Stages B–D.
