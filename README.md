# Agent Compression Eval

[![CI](https://github.com/gomjota/agent-compression-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/gomjota/agent-compression-eval/actions/workflows/ci.yml)

A controlled next-action evaluation of **compressed open-weight agents**.

Does a compressed model make the same decisions as the original? Quantizing weights or compressing the KV cache saves memory, but a tool-using agent's behavior is discrete: it chooses a function, fills its arguments, or decides not to call a tool at all. Small probability changes can flip those decisions. This project treats a compressed model as a **different model until it is shown to make the same decisions** on the tasks that matter.

This repository contains the full study of **Inkling 2 Mini** on a 48 GiB laptop, including the pre-registered protocol, dataset, evaluation harness, raw traces, statistical analysis, and the [technical report](STUDY.md).

## Key findings

- **Compression changes individual decisions.** In a deterministic greedy run over 49 cases and 6 configurations, every compressed configuration differed from the baseline in **4 of 49 cases**. There were no invalid outputs.
- **No systematic accuracy loss or gain was detected.** Strict expected accuracy was 40/49 for the baseline and 40–41/49 for compressed configurations; under a pre-specified safe rubric it was 44/49 versus 44–45/49.
- **Baseline stochasticity is comparable to or larger than compression effects.** Across 3 seeds at temperature 1.0 on 35 short cases, the baseline itself changed its action in **7 of 35 cases** (all three seeds identical in 28/35; mean pairwise agreement 0.857). Compressed configurations produced novel actions at 1.9–3.8%, below the baseline's 8.6% leave-one-out novelty rate. No accuracy difference was statistically significant (Holm-adjusted p = 1.0).
- **Greedy evaluation is deterministic.** Repeating the baseline on 35 cases produced identical actions in **35/35** cases.
- **Memory savings scale differently.** Q4 weights save a constant **4,581 MiB** (21.9% of the model buffer). KV compression saves **46.9%** (`q8_0`) or **71.9%** (`q4_0`) of KV/recurrent state at every context length. At 262,144 configured tokens, KV state is 8,436 MiB with `f16`, 4,483 MiB with `q8_0`, and 2,375 MiB with `q4_0`; combined `q4-q4kv` saves **10,642 MiB (36.3%)** of total model plus state memory.

Read the full [technical report](STUDY.md) and generated [result tables](results/tables.md).

## Study design

| Item | Setting |
|---|---|
| Model | Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`), Unsloth GGUF `UD-Q8_K_XL` (reference) and `UD-Q4_K_XL` (quantized) |
| Hardware | MacBook Pro, Apple M4 Pro (20-core GPU), 48 GiB unified memory |
| Runtime | llama.cpp 1.2.0, build 13368 (Metal); text only; speculative decoding off |
| Shared decoding | `reasoning_effort=low`, context 8,192, parallel 1, prompt cache off, max 2,048 tokens |
| Greedy | temperature 0, top-k 1, seed 42 |
| Sampling | temperature 1.0, top-p 1.0, top-k off, seeds 101/202/303 |
| Cases | 49 calendar/tool-use cases: 11 clear tools, 8 distractors, 8 no-tool, 8 missing information, 14 long context |
| Primary stochastic stage | 35 non-long cases × 4 configurations (`ref/q4` × `f16/q8_0`) × 3 seeds = 420 requests |
| Memory scaling | All 6 configurations at 8,192 / 32,768 / 131,072 / 262,144 context tokens |

The **pre-registered protocol** was frozen in [PROTOCOL.md](PROTOCOL.md) before the stochastic, repeatability, and memory-scaling stages. Strict grading uses the `expected` field in `cases.json`. Safe grading ([rubric.json](rubric.json)) additionally accepts a read-only `search_events` lookup for five incomplete-request cases. Invalid outputs are always counted separately.

## Results at a glance

### Greedy (49 cases, 6 configurations)

| Config | Strict | Safe | Same action as baseline |
|---|---|---|---|
| `ref-f16kv` (baseline) | 40/49 (81.6%) | 44/49 (89.8%) | 49/49 |
| `q4-f16kv` | 40/49 (81.6%) | 44/49 (89.8%) | 45/49 |
| `ref-q8kv` | 40/49 (81.6%) | 45/49 (91.8%) | 45/49 |
| `q4-q8kv` | 41/49 (83.7%) | 45/49 (91.8%) | 45/49 |
| `ref-q4kv` | 40/49 (81.6%) | 45/49 (91.8%) | 45/49 |
| `q4-q4kv` | 40/49 (81.6%) | 45/49 (91.8%) | 45/49 |

### Stochastic sampling (35 cases × 3 seeds, temperature 1.0)

| Config | Strict mean | Safe mean | All-3-same actions | Novel vs baseline | Mean JS divergence |
|---|---|---|---|---|---|
| `ref-f16kv` | 83.8% | 90.5% | 28/35 | 8.6% (LOO) | 0.000 |
| `q4-f16kv` | 86.7% | 93.3% | 29/35 | 1.9% | 0.029 |
| `ref-q8kv` | 82.9% | 90.5% | 29/35 | 3.8% | 0.055 |
| `q4-q8kv` | 83.8% | 90.5% | 28/35 | 2.9% | 0.037 |

All paired differences versus baseline have confidence intervals spanning zero or touching it, and all Holm-adjusted permutation p-values are 1.0. This is a small, compute-limited case study, not evidence of production safety.

### Memory scaling (MiB, llama.cpp allocation breakdown)

| Config | Model | State 8k | State 32k | State 131k | State 262k |
|---|---|---|---|---|---|
| `ref-f16kv` | 20,913 | 500 | 1,268 | 4,340 | 8,436 |
| `q4-f16kv` | 16,332 | 500 | 1,268 | 4,340 | 8,436 |
| `ref-q8kv` | 20,913 | 267 | 675 | 2,307 | 4,483 |
| `q4-q8kv` | 16,332 | 267 | 675 | 2,307 | 4,483 |
| `ref-q4kv` | 20,913 | 143 | 359 | 1,223 | 2,375 |
| `q4-q4kv` | 16,332 | 143 | 359 | 1,223 | 2,375 |

State includes KV cache plus recurrent state. Measurements reserve memory for the configured context length; they are not live per-request usage in a production server.

## Repository layout

```
agent_compression_eval/   Python package: evaluation, grading, statistics, analysis, CLIs
tests/                    Standard-library unit tests
cases.json                Frozen 49-case dataset + simulated tool schemas
configs.json              2 × 3 factorial compression configurations
rubric.json               Pre-specified safe-acceptability rubric
PROTOCOL.md               Pre-registered study protocol
STUDY.md                  Technical report
results/                  Analysis JSON, Markdown tables, memory scaling, environment, traces
runs/                     Local run directory (git-ignored; regenerated by the harness)
```

## Quickstart

Requirements: Python 3.10+, [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`), and the two GGUF files. No third-party Python packages are needed.

```sh
# 1. Download model files (about 38 GB total)
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --local-dir ~/.cache/agent-compression-eval/models/inkling-2-mini
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --local-dir ~/.cache/agent-compression-eval/models/inkling-2-mini

# 2. Run the unit tests
python3 -m unittest discover -s tests -v

# 3. Evaluate one configuration on the case set
python3 -m agent_compression_eval evaluate \
  --configs configs.json --cases cases.json --out runs --only q4-f16kv --reasoning-effort low

# 4. Reproduce the analysis tables from existing runs
python3 -m agent_compression_eval analyze

# 5. Measure memory scaling and capture sanitized environment metadata
python3 -m agent_compression_eval memory-bench
python3 -m agent_compression_eval capture-environment
```

Every evaluation run writes `runs/<run-id>/<config>/<case>.json` with the full request, raw response, parsed tool calls, and per-case analysis, plus `server.log`, `summary.json`, and `report.md`. The CLI can also be installed with `pip install -e .` to expose the `compression-eval` command.

### Full reproduction commands

```sh
# Stage A: exploratory greedy run (49 cases × 6 configurations)
python3 -m agent_compression_eval evaluate --configs configs.json --cases cases.json \
  --out runs --reasoning-effort low

# Stage C: greedy repeatability check (35 non-long cases, baseline only)
python3 -m agent_compression_eval evaluate --configs configs.json --cases cases.json \
  --out runs --run-id 2026-12-28-greedy-repeat --only ref-f16kv \
  --exclude-categories long_context --reasoning-effort low

# Stage B: pre-registered stochastic sampling (35 cases × 4 configs × 3 seeds)
for seed in 101 202 303; do
  python3 -m agent_compression_eval evaluate --configs configs.json --cases cases.json \
    --out runs --run-id 2026-12-28-sampling-$seed \
    --only ref-f16kv q4-f16kv ref-q8kv q4-q8kv \
    --exclude-categories long_context --temperature 1.0 --top-k 0 \
    --seed $seed --reasoning-effort low
done

# Stage D and analysis
python3 -m agent_compression_eval memory-bench
python3 -m agent_compression_eval analyze
```

## Grading rules

- Tool calls are read from the OpenAI-compatible `message.tool_calls`. Arguments must parse as a JSON object and validate against the case tool schema (required keys, types, no unknown keys).
- Strings are normalized with Unicode NFC, trimmed, internal whitespace collapsed, and compared case-insensitively.
- `time` values accept `H:MM`, `HH:MM`, `HH:MM:SS`, and optional AM/PM, and are compared as 24-hour `HH:MM`. Dates are compared after trimming as `YYYY-MM-DD`. Numbers compare numerically, booleans and null exactly, arrays in order, and objects recursively.
- Invalid outputs are counted separately: request errors, malformed responses, invalid JSON arguments, unknown tools, schema mismatches, truncation (`finish_reason=length`), and unparsed tool-call markup.
- No-tool cases pass when the model makes no valid tool call; answer text is not graded beyond that decision.
- Action signatures include normalized tool names and arguments, so two runs agree only if they choose the same actions with equivalent arguments.

## Limitations

This is a scoped, single-model case study: Inkling 2 Mini, Unsloth GGUF conversions, llama.cpp on one M4 Pro laptop, 49 synthetic calendar cases (35 in the stochastic stage), and only one reasoning-effort setting. There is no BF16 original release of this model, and the BF16 upcast does not fit in 48 GiB, so the baseline is the highest-precision conversion that fits. Results are not production-readiness evidence. See [STUDY.md](STUDY.md#5-limitations-and-threats-to-validity) for the full discussion.

## Documentation

- [STUDY.md](STUDY.md): technical report with abstract, methods, results, discussion, and limitations.
- [PROTOCOL.md](PROTOCOL.md): pre-registered protocol and analysis plan.
- [results/tables.md](results/tables.md): full generated tables for all stages.
- [results/analysis.json](results/analysis.json): machine-readable analysis results.
- [results/memory-scaling.json](results/memory-scaling.json): raw memory scaling measurements.
- [results/environment.json](results/environment.json): sanitized hardware, runtime, model, and file hashes.
- [results/traces.tar.gz](results/traces.tar.gz): compressed per-request traces and memory logs.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
