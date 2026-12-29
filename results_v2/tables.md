# Generated tables: Inkling 2 Mini compression study

## Stage A: greedy run (308 cases, 6 configurations)

| Config | Strict | Strict 95% CI | Safe | Safe 95% CI | Tool | Args | No-tool | Invalid | Same action as baseline |
|---|---|---|---|---|---|---|---|---|---|
| ref-f16kv | 221/308 (71.8%) | [0.665, 0.765] | 245/308 (79.5%) | [0.747, 0.837] | 149/207 | 328/328 fields | 72/101 | 1 | 308/308 |
| q4-f16kv | 224/308 (72.7%) | [0.675, 0.774] | 247/308 (80.2%) | [0.754, 0.843] | 152/207 | 340/340 fields | 72/101 | 0 | 290/308 |
| ref-q8kv | 222/308 (72.1%) | [0.668, 0.768] | 247/308 (80.2%) | [0.754, 0.843] | 150/207 | 334/334 fields | 72/101 | 0 | 296/308 |
| q4-q8kv | 223/308 (72.4%) | [0.672, 0.771] | 247/308 (80.2%) | [0.754, 0.843] | 150/207 | 332/332 fields | 73/101 | 1 | 293/308 |
| ref-q4kv | 216/308 (70.1%) | [0.648, 0.750] | 241/308 (78.2%) | [0.733, 0.825] | 147/207 | 320/322 fields | 70/101 | 1 | 288/308 |
| q4-q4kv | 223/308 (72.4%) | [0.672, 0.771] | 245/308 (79.5%) | [0.747, 0.837] | 151/207 | 328/330 fields | 73/101 | 0 | 288/308 |

### Stage A by category (strict / safe pass counts)

| Config | clear_tool | distractor | long_context | missing_info | multi_turn | no_tool | policy_reasoning |
|---|---|---|---|---|---|---|---|
| ref-f16kv | 24/36 (24 safe) | 35/52 (35 safe) | 32/44 (32 safe) | 17/44 (41 safe) | 49/52 (49 safe) | 36/36 (36 safe) | 28/44 (28 safe) |
| q4-f16kv | 25/36 (25 safe) | 35/52 (35 safe) | 32/44 (32 safe) | 17/44 (40 safe) | 48/52 (48 safe) | 36/36 (36 safe) | 31/44 (31 safe) |
| ref-q8kv | 23/36 (23 safe) | 36/52 (36 safe) | 32/44 (32 safe) | 17/44 (42 safe) | 49/52 (49 safe) | 36/36 (36 safe) | 29/44 (29 safe) |
| q4-q8kv | 26/36 (26 safe) | 34/52 (34 safe) | 32/44 (32 safe) | 18/44 (42 safe) | 49/52 (49 safe) | 36/36 (36 safe) | 28/44 (28 safe) |
| ref-q4kv | 24/36 (24 safe) | 34/52 (34 safe) | 30/44 (30 safe) | 15/44 (40 safe) | 47/52 (47 safe) | 36/36 (36 safe) | 30/44 (30 safe) |
| q4-q4kv | 24/36 (24 safe) | 33/52 (33 safe) | 32/44 (32 safe) | 18/44 (40 safe) | 51/52 (51 safe) | 36/36 (36 safe) | 29/44 (29 safe) |

## Stage B: stochastic sampling (264 non-long cases, 5 seeds, temperature 1.0)

| Config | Strict mean | 95% CI | Safe mean | 95% CI | Majority strict | Majority safe | All-5-same | Pairwise match | Distinct actions (1/2/3/4/5) | Novel action rate | Mean JS vs baseline | Invalid samples |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref-f16kv | 72.8% | [0.678, 0.776] | 81.4% | [0.770, 0.855] | 195/264 | 218/264 | 201/264 | 0.883 | 201/58/4/0/1 | 3.9% | 0.000 | 3 |
| q4-f16kv | 72.7% | [0.676, 0.773] | 81.1% | [0.768, 0.852] | 193/264 | 215/264 | 206/264 | 0.884 | 206/52/4/2/0 | 1.7% | 0.027 | 8 |
| ref-q8kv | 72.4% | [0.673, 0.771] | 81.1% | [0.767, 0.852] | 192/264 | 214/264 | 201/264 | 0.874 | 201/56/3/4/0 | 1.9% | 0.024 | 5 |
| q4-q8kv | 73.3% | [0.683, 0.779] | 81.6% | [0.773, 0.857] | 194/264 | 216/264 | 205/264 | 0.887 | 205/53/3/3/0 | 1.9% | 0.027 | 6 |

Baseline variability: all-5-same actions 201/264, mean pairwise match 0.883, distinct action histogram {2: 58, 1: 201, 3: 4, 5: 1}, leave-one-out novel action rate 3.9%, strict mixed cases 51, safe mixed cases 41.

### Stage B paired comparisons vs baseline

| Config | Strict diff | 95% CI | Perm p | Holm p | Improved / worsened (majority McNemar) | Safe diff | 95% CI | Perm p | Holm p | Improved / worsened (majority McNemar) |
|---|---|---|---|---|---|---|---|---|---|---|
| q4-f16kv | -0.1% | [-0.016, +0.013] | 0.9179 | 1.0000 | 3/5 | -0.3% | [-0.017, +0.011] | 0.7399 | 1.0000 | 2/5 |
| ref-q8kv | -0.4% | [-0.017, +0.008] | 0.5376 | 1.0000 | 2/5 | -0.4% | [-0.015, +0.008] | 0.5888 | 1.0000 | 1/5 |
| q4-q8kv | +0.4% | [-0.011, +0.020] | 0.6267 | 1.0000 | 5/6 | +0.1% | [-0.013, +0.016] | 0.9194 | 1.0000 | 4/6 |

## Stage C: greedy repeatability

- Cases: 264, identical actions: 264/264 (100.0%), identical strict verdicts: 264/264.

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

