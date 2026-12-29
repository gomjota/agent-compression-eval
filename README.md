# Agent Compression Eval

[![CI](https://github.com/gomjota/agent-compression-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/gomjota/agent-compression-eval/actions/workflows/ci.yml)

A controlled next-action evaluation of **compressed open-weight agents**.

Does a compressed model make the same decisions as the original? Quantizing weights or compressing the KV cache saves memory, but a tool-using agent's behavior is discrete: it chooses a function, fills its arguments, or decides not to call a tool at all. Small probability changes can flip those decisions. This project treats a compressed model as a **different model until it is shown to make the same decisions** on the tasks that matter.

The repository contains the pre-registered v2 study of **Inkling 2 Mini** on Modal L40S GPUs: 308 cases across three tool suites and seven categories, 6 compression configurations, 5-seed stochastic sampling, 49-case v1 pilot artifacts, and the full evaluation/analysis package.

## Key findings (v2)

- **Compression changes individual decisions.** In the greedy run over **308 cases and 6 configurations**, every compressed configuration changed the selected action in **12–20 of 308 cases** (3.9–6.5%). There were 0–1 invalid outputs per configuration.
- **No systematic accuracy degradation or improvement was detected.** Strict expected accuracy was 221/308 (71.8%) for baseline and 216–224/308 (70.1–72.7%) for compressed configurations; under the pre-specified safe rubric it was 245/308 (79.5%) versus 241–247/308 (78.2–80.2%). No paired comparison survived Holm correction (all adjusted p = 1.0).
- **Baseline stochasticity remains larger than compression effects.** Across 264 non-long cases × 5 seeds at temperature 1.0, the baseline changed action in **63 of 264 cases (23.9%)**; all five seeds were identical in 201/264 (76.1%), mean pairwise agreement was 0.883, and its leave-one-out novel-action rate was 3.9%. Compressed configurations differed by **−0.4 to +0.4 percentage points** in strict accuracy and **−0.4 to +0.1 points** in safe accuracy, with all 95% CIs spanning zero and all Holm-adjusted permutation p-values equal to 1.0. Their novel-action rates were **1.7–1.9%**, below the baseline's own 3.9%.
- **Greedy evaluation is deterministic.** Repeating baseline greedy evaluation on 264 cases produced **264/264 identical actions**.
- **Memory savings are stable on GPU.** Q4 weights save **4,581 MiB** (21.9% of the model allocation). KV compression saves **46.9% (`q8_0`)** or **71.9% (`q4_0`)** of KV/recurrent state. At 262,144 configured tokens state is 8,436 MiB (`f16`), 4,483 MiB (`q8_0`), or 2,375 MiB (`q4_0`); combined `q4-q4kv` saves **10,642 MiB (36.3%)** of total model+state memory.

Read the full [v2 technical report](STUDY_V2.md), generated [v2 result tables](results_v2/tables.md), and the [v1 pilot report](STUDY.md).

## Study design (v2)

| Item | Setting |
|---|---|
| Model | Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`), Unsloth GGUF `UD-Q8_K_XL` (reference) and `UD-Q4_K_XL` (quantized) |
| Hardware | Modal **NVIDIA L40S** (46,068 MiB VRAM), CUDA 12.8.1 container |
| Runtime | llama.cpp release `b13368` (build 13368, commit `7b923e60a`), CUDA x64 |
| Shared decoding | `reasoning_effort=low`, context 32,768, parallel 1, prompt cache off, max 2,048 tokens, speculative decoding off |
| Greedy | temperature 0, top-k 1, seed 42 |
| Sampling | temperature 1.0, top-p 1.0, top-k off, seeds 101/202/303/404/505 |
| Dataset | **308 cases** across calendar (10 tools), customer-support/orders (10 tools), and issues/tasks (10 tools) suites |
| Categories | 36 clear tools, 52 distractors, 36 no-tool, 44 missing-info, 52 multi-turn, 44 policy-reasoning, 44 long-context (up to 23,898 prompt tokens) |
| Stage A | Greedy: 308 cases × 6 configurations = 1,848 requests |
| Stage B | Stochastic: 264 non-long cases × 4 primary configs (`ref/q4` × `f16/q8_0`) × 5 seeds = 5,280 samples per comparison |
| Stage C | Greedy repeatability: baseline on 264 non-long cases |
| Stage D | Memory scaling: all 6 configurations at 8,192 / 32,768 / 131,072 / 262,144 context tokens |

The **pre-registered protocol** was frozen in [PROTOCOL_V2.md](PROTOCOL_V2.md) before any v2 inference. Strict grading uses the `expected` field in `cases_v2.json`. Safe grading ([rubric_v2.json](rubric_v2.json)) additionally accepts a valid read-only lookup/search/list call for the 44 missing-information cases. Invalid outputs are always counted separately.

## Results at a glance (v2)

### Stage A — Greedy (308 cases, 6 configurations)

| Config | Strict | Safe | Same action as baseline | Invalid |
|---|---|---|---|---|
| `ref-f16kv` (baseline) | 221/308 (71.8%) | 245/308 (79.5%) | 308/308 | 1 |
| `q4-f16kv` | 224/308 (72.7%) | 247/308 (80.2%) | 290/308 | 0 |
| `ref-q8kv` | 222/308 (72.1%) | 247/308 (80.2%) | 296/308 | 0 |
| `q4-q8kv` | 223/308 (72.4%) | 247/308 (80.2%) | 293/308 | 1 |
| `ref-q4kv` | 216/308 (70.1%) | 241/308 (78.2%) | 288/308 | 1 |
| `q4-q4kv` | 223/308 (72.4%) | 245/308 (79.5%) | 288/308 | 0 |

### Stage B — Stochastic sampling (264 non-long cases × 5 seeds, temperature 1.0)

| Config | Strict mean | Safe mean | All-5-same actions | Novel vs baseline | Mean JS divergence | Invalid samples |
|---|---|---|---|---|---|---|
| `ref-f16kv` | 72.8% | 81.4% | 201/264 | 3.9% (LOO) | 0.000 | 3/1,320 |
| `q4-f16kv` | 72.7% | 81.1% | 206/264 | 1.7% | 0.027 | 8/1,320 |
| `ref-q8kv` | 72.4% | 81.1% | 201/264 | 1.9% | 0.024 | 5/1,320 |
| `q4-q8kv` | 73.3% | 81.6% | 205/264 | 1.9% | 0.027 | 6/1,320 |

All paired differences versus baseline have confidence intervals within about ±2 percentage points and all Holm-adjusted permutation p-values are 1.0. Baseline strict verdicts were mixed across seeds in 51/264 cases (19.3%); safe verdicts were mixed in 41/264 (15.5%). This remains a compute-limited synthetic case study, not production-readiness evidence.

### Stage D — Memory scaling on L40S (MiB, llama.cpp allocation breakdown)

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
scripts/                  v2 dataset generator, Modal runner, run assembler, environment capture
tests/                    Standard-library unit tests
cases_v2.json             Frozen 308-case v2 dataset + simulated tool schemas
configs_v2.json           2 × 3 compression configurations for v2 (ctx 32,768)
rubric_v2.json            Pre-specified safe-acceptability rubric for v2
PROTOCOL_V2.md            Pre-registered v2 protocol
STUDY_V2.md               v2 technical report
study_v2.json             Analysis configuration for v2
cases.json / configs.json / rubric.json / PROTOCOL.md / STUDY.md   Frozen v1 pilot artifacts
results_v2/               v2 analysis JSON, tables, memory scaling, environment, traces
results/                  v1 pilot analysis and traces
runs/                     Local run directory (git-ignored; regenerated by harness)
```

## Quickstart

Requirements: Python 3.10+, [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`), and the two GGUF files. No third-party Python packages are needed for local runs; Modal runs require the `modal` CLI/SDK and credentials.

```sh
# 1. Download model files (about 38 GB total)
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --local-dir ~/.cache/agent-compression-eval/models/inkling-2-mini
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q8_K_XL.gguf \
  --local-dir ~/.cache/agent-compression-eval/models/inkling-2-mini

# 2. Run the unit tests
python3 -m unittest discover -s tests -v

# 3. Evaluate one configuration on a subset
python3 -m agent_compression_eval evaluate \
  --configs configs.json --cases cases.json --out runs --only q4-f16kv \
  --case-ids create-001 no-tool-001 --reasoning-effort low

# 4. Reproduce v2 analysis tables from existing traces
python3 -m agent_compression_eval analyze --study study_v2.json

# 5. Local memory scaling and sanitized environment capture
python3 -m agent_compression_eval memory-bench
python3 -m agent_compression_eval capture-environment
```

Every evaluation run writes `runs/<run-id>/<config>/<case>.json` with the full request, raw response, parsed tool calls, and per-case analysis. The CLI can also be installed with `pip install -e .` to expose the `compression-eval` command.

### v2 Modal reproduction

```sh
# Download models into the Modal volume (one-time)
modal run scripts/modal_eval.py::download_models

# Run one greedy configuration
modal run scripts/modal_eval.py::run_evaluate \
  --extra-args-json '["--run-id","v2-greedy-q4-f16kv","--only","q4-f16kv","--reasoning-effort","low"]'

# Spawn multiple evaluation jobs in one Modal app (avoids app-create rate limits)
modal run scripts/modal_eval.py --plan-json '[["--run-id","v2-greedy-q4-f16kv","--only","q4-f16kv","--reasoning-effort","low"]]'

# GPU memory scaling and sanitized GPU metadata
modal run scripts/modal_eval.py::run_memory_bench
modal run scripts/modal_eval.py::capture_gpu_environment

# Assemble per-configuration jobs into per-seed run directories
python3 scripts/assemble_v2_runs.py --source /tmp/modal_runs --target runs
python3 scripts/capture_v2_environment.py
python3 -m agent_compression_eval analyze --study study_v2.json
```

## Grading rules

- Tool calls are read from the OpenAI-compatible `message.tool_calls`. Arguments must parse as a JSON object and validate against the case tool schema (required keys, types, no unknown keys).
- Strings are normalized with Unicode NFC, trimmed, internal whitespace collapsed, and compared case-insensitively.
- `time` values accept `H:MM`, `HH:MM`, `HH:MM:SS`, and optional AM/PM, and are compared as 24-hour `HH:MM`. Dates are compared after trimming as `YYYY-MM-DD`. Numbers compare numerically, booleans and null exactly, arrays in order, and objects recursively.
- Invalid outputs are counted separately: request errors, malformed responses, invalid JSON arguments, unknown tools, schema mismatches, truncation (`finish_reason=length`), and unparsed tool-call markup.
- No-tool cases pass when the model makes no valid tool call; answer text is not graded beyond that decision.
- Action signatures include normalized tool names and arguments, so two runs agree only if they choose the same actions with equivalent arguments.
- The v2 safe rubric additionally accepts read-only `search_events`/`list_events`, `lookup_order`/`search_orders`, or `search_issues`/`list_issues` calls in the 44 missing-information cases.

## Limitations

This remains a scoped synthetic case study: one model family (Inkling 2 Mini), Unsloth GGUF conversions, llama.cpp on one GPU class, hand-authored calendar/support/issues cases, no BF16 original release, and only one reasoning-effort setting. Multi-turn histories evaluate the next action rather than closed-loop multi-step trajectories; PagedAttention/vLLM serving and independent human annotation are future work. The model often performs a defensive read-only lookup before taking a direct action, and one clear case has overlapping `assign_issue`/`update_issue` tools; these affect absolute accuracy but apply equally across configurations. Results are not production-readiness evidence. See [STUDY_V2.md](STUDY_V2.md#5-limitations-and-threats-to-validity) for the full discussion.

## Documentation

- [STUDY_V2.md](STUDY_V2.md): v2 technical report (primary).
- [PROTOCOL_V2.md](PROTOCOL_V2.md): pre-registered v2 protocol.
- [results_v2/tables.md](results_v2/tables.md): full generated v2 tables.
- [results_v2/analysis.json](results_v2/analysis.json): machine-readable v2 analysis.
- [results_v2/memory-scaling.json](results_v2/memory-scaling.json): GPU memory scaling data.
- [results_v2/environment.json](results_v2/environment.json): sanitized v2 environment, model and file hashes.
- [results_v2/traces.tar.gz](results_v2/traces.tar.gz): compressed v2 per-case traces.
- [STUDY.md](STUDY.md) and [results/](results/): frozen v1 pilot artifacts.

## Citation

Citation metadata is in [CITATION.cff](CITATION.cff).

## License

MIT. See [LICENSE](LICENSE).
