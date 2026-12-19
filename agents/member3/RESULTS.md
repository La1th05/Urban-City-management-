# Member 3 | Zoning and transit results

17 December 2026 · Integration commit 8649e3a047ab · City seed 0

All 48 isolated PPO evaluations exceeded the random policy at the corresponding seed. Infrastructure alone produced the highest mean PPO return for both tasks. Simulated annealing still scored higher than every learned zoning policy.

## Isolated episode returns

Mean ± population standard deviation over seeds 0, 1 and 2. Each policy received eight updates. Transit used a fixed rule-based zoning plan.

| Input | Zoning MLP | Zoning GNN | Transit MLP | Transit GNN |
|---|---:|---:|---:|---:|
| No image features | 142.31 ± 0.81 | 137.80 ± 2.46 | 0.2550 ± 0.0334 | 0.2651 ± 0.0191 |
| Frozen MAE | 136.93 ± 1.53 | 131.22 ± 3.86 | 0.2568 ± 0.0199 | 0.2146 ± 0.0173 |
| Random encoder | 133.04 ± 2.29 | 132.60 ± 1.85 | 0.2357 ± 0.0219 | 0.2318 ± 0.0332 |
| Handcrafted | 128.42 ± 0.29 | 131.84 ± 1.08 | 0.2550 ± 0.0334 | 0.2229 ± 0.0107 |

The frozen MAE improved the MLP means over a randomly initialized encoder on both tasks. The GNN means fell in both comparisons. With only three seeds on one city, these differences cannot establish a general advantage.

## Reference policies

Five seeds per policy, with deterministic methods repeating the same decisions.

| Task | Policy | Mean | SD |
|---|---|---:|---:|
| Transit | Greedy | 0.2078 | 0.0000 |
| Transit | Random | 0.1318 | 0.0144 |
| Transit | Shortest | 0.1938 | 0.0000 |
| Zoning | Anneal | 146.6219 | 0.4514 |
| Zoning | Random | -42.9492 | 6.5528 |
| Zoning | Rule | 137.4959 | 0.0000 |

## Transit after learned zoning

Each trained transit policy received the plan from the zoning policy with the same architecture, input and seed. The plan changes demand and route candidates. These returns measure different scenarios from isolated transit.

| Input | MLP | GNN |
|---|---:|---:|
| No image features | 0.2581 ± 0.0493 | 0.2878 ± 0.0652 |
| Frozen MAE | 0.2720 ± 0.0171 | 0.3616 ± 0.0977 |
| Random encoder | 0.2492 ± 0.0283 | 0.3101 ± 0.0464 |
| Handcrafted | 0.3716 ± 0.1034 | 0.2817 ± 0.1183 |

All 24 handoffs passed the pricing and maintenance interface checks using fixed decisions. These checks do not measure learned pricing or maintenance performance.

## Scope

The run decoded 27,000 EuroSAT images and composed one 20 × 20 grid. Each image encoder produced 64 features per cell. The frozen checkpoint recorded 150 pretraining epochs. The infrastructure control used zero image features. All rewards came from a synthetic simulator. No held-out city or real-world validation was performed. The shared simulator still needs team review.

Source: the Windows training log for run 20261217_223029. The run used a temporary image loader now included in the package. The original per-task CSV labels describe the synthetic simulator. The comparison distinguishes composed image inputs from the synthetic control.
