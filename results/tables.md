# Generated tables: Inkling 2 Mini compression study

## Stage A: exploratory greedy run (49 cases, 6 configurations)

| Config | Strict | Strict 95% CI | Safe | Safe 95% CI | Tool | Args | No-tool | Invalid | Same action as baseline |
|---|---|---|---|---|---|---|---|---|---|
| ref-f16kv | 40/49 (81.6%) | [0.686, 0.900] | 44/49 (89.8%) | [0.782, 0.956] | 26/30 | 56/56 fields | 14/19 | 0 | 49/49 |
| q4-f16kv | 40/49 (81.6%) | [0.686, 0.900] | 44/49 (89.8%) | [0.782, 0.956] | 26/30 | 56/56 fields | 14/19 | 0 | 45/49 |
| ref-q8kv | 40/49 (81.6%) | [0.686, 0.900] | 45/49 (91.8%) | [0.808, 0.968] | 27/30 | 59/59 fields | 13/19 | 0 | 45/49 |
| q4-q8kv | 41/49 (83.7%) | [0.710, 0.915] | 45/49 (91.8%) | [0.808, 0.968] | 27/30 | 59/59 fields | 14/19 | 0 | 45/49 |
| ref-q4kv | 40/49 (81.6%) | [0.686, 0.900] | 45/49 (91.8%) | [0.808, 0.968] | 27/30 | 59/59 fields | 13/19 | 0 | 45/49 |
| q4-q4kv | 40/49 (81.6%) | [0.686, 0.900] | 45/49 (91.8%) | [0.808, 0.968] | 27/30 | 59/59 fields | 13/19 | 0 | 45/49 |

### Stage A by category (strict / safe pass counts)

| Config | clear_tool | distractor | no_tool | missing_info | long_context |
|---|---|---|---|---|---|
| ref-f16kv | 11/11 (11 safe) | 6/8 (6 safe) | 7/8 (7 safe) | 5/8 (8 safe) | 11/14 (12 safe) |
| q4-f16kv | 11/11 (11 safe) | 6/8 (6 safe) | 7/8 (7 safe) | 4/8 (8 safe) | 12/14 (12 safe) |
| ref-q8kv | 11/11 (11 safe) | 7/8 (7 safe) | 7/8 (7 safe) | 4/8 (8 safe) | 11/14 (12 safe) |
| q4-q8kv | 11/11 (11 safe) | 7/8 (7 safe) | 7/8 (7 safe) | 4/8 (8 safe) | 12/14 (12 safe) |
| ref-q4kv | 11/11 (11 safe) | 6/8 (6 safe) | 7/8 (7 safe) | 4/8 (8 safe) | 12/14 (13 safe) |
| q4-q4kv | 11/11 (11 safe) | 6/8 (6 safe) | 7/8 (7 safe) | 4/8 (8 safe) | 12/14 (13 safe) |

## Stage B: stochastic sampling (35 short cases, 3 seeds, temperature 1.0)

| Config | Strict mean | 95% CI | Safe mean | 95% CI | Majority strict | Majority safe | All-3-same | Pairwise match | Distinct actions (1/2/3) | Novel action rate | Mean JS vs baseline | Invalid samples |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref-f16kv | 83.8% | [0.724, 0.933] | 90.5% | [0.809, 0.981] | 30/35 | 32/35 | 28/35 | 0.857 | 28/6/1 | 8.6% | 0.000 | 0 |
| q4-f16kv | 86.7% | [0.762, 0.952] | 93.3% | [0.857, 0.991] | 31/35 | 34/35 | 29/35 | 0.886 | 29/6/0 | 1.9% | 0.029 | 0 |
| ref-q8kv | 82.9% | [0.705, 0.933] | 90.5% | [0.800, 0.991] | 29/35 | 32/35 | 29/35 | 0.886 | 29/6/0 | 3.8% | 0.055 | 0 |
| q4-q8kv | 83.8% | [0.724, 0.933] | 90.5% | [0.809, 0.981] | 30/35 | 32/35 | 28/35 | 0.867 | 28/7/0 | 2.9% | 0.037 | 0 |

Baseline variability: all-3-same actions 28/35, mean pairwise match 0.857, distinct action histogram {1: 28, 2: 6, 3: 1}, leave-one-out novel action rate 8.6%, strict mixed cases 6, safe mixed cases 3.

### Stage B paired comparisons vs baseline

| Config | Strict diff | 95% CI | Perm p | Holm p | Improved / worsened (majority McNemar) | Safe diff | 95% CI | Perm p | Holm p | Improved / worsened (majority McNemar) |
|---|---|---|---|---|---|---|---|---|---|---|
| q4-f16kv | +2.9% | [-0.009, +0.086] | 0.5016 | 1.0000 | 2/1 | +2.9% | [+0.000, +0.076] | 0.5060 | 1.0000 | 2/0 |
| ref-q8kv | -0.9% | [-0.067, +0.038] | 1.0000 | 1.0000 | 0/1 | +0.0% | [-0.029, +0.029] | 1.0000 | 1.0000 | 0/0 |
| q4-q8kv | +0.0% | [-0.048, +0.048] | 1.0000 | 1.0000 | 0/0 | +0.0% | [-0.038, +0.038] | 1.0000 | 1.0000 | 0/0 |

## Stage C: greedy repeatability

- Cases: 35, identical actions: 35/35 (100.0%), identical strict verdicts: 35/35.

## Stage D: memory scaling (MiB, llama.cpp allocation breakdown)

| Config | ctx 8192 | ctx 32768 | ctx 131072 | ctx 262144 |
|---|---|---|---|---|
| ref-f16kv | model 20913 + state 499.7 | model 20913 + state 1267.7 | model 20913 + state 4339.7 | model 20913 + state 8435.7 |
| q4-f16kv | model 16332 + state 499.7 | model 16332 + state 1267.7 | model 16332 + state 4339.7 | model 16332 + state 8435.7 |
| ref-q8kv | model 20913 + state 267.2 | model 20913 + state 675.2 | model 20913 + state 2307.2 | model 20913 + state 4483.2 |
| q4-q8kv | model 16332 + state 267.2 | model 16332 + state 675.2 | model 16332 + state 2307.2 | model 16332 + state 4483.2 |
| ref-q4kv | model 20913 + state 143.2 | model 20913 + state 359.2 | model 20913 + state 1223.2 | model 20913 + state 2375.2 |
| q4-q4kv | model 16332 + state 143.2 | model 16332 + state 359.2 | model 16332 + state 1223.2 | model 16332 + state 2375.2 |

### Memory saved vs baseline (weights + state, MiB)

| Config | ctx 8192 | ctx 32768 | ctx 131072 | ctx 262144 |
|---|---|---|---|---|
| ref-f16kv | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) | 0.0 (0.0%) |
| q4-f16kv | 4581.0 (21.4%) | 4581.0 (20.7%) | 4581.0 (18.1%) | 4581.0 (15.6%) |
| ref-q8kv | 232.5 (1.1%) | 592.5 (2.7%) | 2032.5 (8.0%) | 3952.5 (13.5%) |
| q4-q8kv | 4813.5 (22.5%) | 5173.5 (23.3%) | 6613.5 (26.2%) | 8533.5 (29.1%) |
| ref-q4kv | 356.5 (1.7%) | 908.5 (4.1%) | 3116.5 (12.3%) | 6060.5 (20.7%) |
| q4-q4kv | 4937.5 (23.1%) | 5489.5 (24.7%) | 7697.5 (30.5%) | 10641.5 (36.3%) |

