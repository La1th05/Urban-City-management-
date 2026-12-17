# Member 3 | zoning and transit

Run these from the repository root on feature/mustafa-zoning-transit with the team's populated .env. The original day-one scripts still use placeholder rewards. Use this package for the scored environments.

    python -m pip install -r agents/member3/requirements.txt
    python -m agents.member3.check
    python -m agents.member3.learn
    python -m agents.member3.pipeline

The learning command runs both architectures on both stages, seeds 0–2, eight rollout updates each. Baselines use seeds 0–4. The same synthetic city (seed 0) is held fixed. These are in-sample sanity tests. Rule and shortest-path policies are deterministic. Scores are episode totals, comparable within a stage. The transit training plan is the rule plan. Integrated scores use the learned plan at inference only.

Outputs under outputs/member3 include summary.csv, scores.csv, curves.png, run-specific learning.csv and step-*.zip checkpoints, integrated.csv and handoff files. Never commit outputs or data. Only load your own trusted SB3 checkpoints. To continue, run learn with --epochs 12 (total target) then pipeline again. Checkpoints retain weights, optimizer, step count and history. A resumed rollout restarts at reset and can differ from an uninterrupted run. Select a fresh --out for new inputs. Pass that directory to pipeline too.

## Windows save recovery

Each update creates a separate ZIP. Resume uses the largest verified step count including legacy latest.zip and next.zip files. Invalid ZIPs trigger a warning and are skipped. Existing checkpoints are preserved. Keep checkpoints from trusted local runs only. Close any open report in Excel before restarting. Use the commands above to resume. Do not reinstall the original ZIP over the patched files.

## Inputs

- Default --embedding-source none uses infrastructure and zero embeddings. No noise stub is used for training.
- --embedding-source handcrafted adds local spatial and road interaction features. This is a local baseline, separate from the team's image encoder.
- --embedding-source real consumes data/embeddings_city0.npy or data/embeddings.npy and data/city_seed0.npz. The random setting consumes data/embeddings_random_s0_city0.npy plus that same metadata. Adjust --encoder-seed and --city-seed as appropriate. Verify export provenance yourself. The checks enforce shape, dtype, finite values and a matching water mask. No source is assumed to encode the desired zoning decisions.
- --map-path expects an NPZ produced by the main branch map adapter with water, street, outside. Outside is blocked. Street informs accessibility. The walking graph is synthetic, not the app street graph. Do not pair this with EuroSAT city exports.
- To try other inputs use e.g. python -m agents.member3.learn --embedding-source handcrafted --out outputs/m3_hand. Config also exposes --k, --budget and --data-dir. The default k is 8. Small or disconnected maps can require fewer corridors.

## Proposed rewards pending Member 2 review

Every step reports float components in info['reward_terms']. These measures are synthetic proxies and should be replaced by the shared simulator when available.

| Stage | Term | Definition |
|---|---|---|
| Zoning | suitability | Local class score in city.py minus 0.5 based on access, roads and boundary proximity |
| Zoning | industrial_buffer | -0.15 per newly adjacent residential and industrial pair |
| Zoning | green_access | +0.06 per newly adjacent residential and green pair |
| Transit | accessibility | Additional share of population within one cell of a built corridor |
| Transit | ridership | Additional share of covered origin and destination trip ends, a demand proxy |
| Transit | cost | -0.35 times construction cost, 0.09 plus 0.025 per edge |

BFS creates connected corridors between high-demand cells. Greedy chooses uncovered demand. Shortest ranks uncovered demand per shortest-path edge. No-op consumes one turn. Built routes reduce edge times by 55% in the exported synthetic state. State fields match the reviewed stage34_sim StandInCityState. With that module present use state.stage34() to convert, or construct it from handoff NPZ fields with scalar fields converted to float. No changes are made to other branches.

## Validation record

The reference run uses Python 3.12 CPU, the supplied city_tiles, stub loader and zoning scaffold, and a local settings fixture matching the team's 20 x 20, D=64, C=3, T=64 config. Interface, mask, budget, mock export input, integration and checkpoint continuation tests passed. Isolated PPO exceeded matched random for all 12 (stage, architecture, seed) combinations. Annealing exceeded learned zoning on average. The paired check applies only to the isolated tasks. Real encoder files, Windows execution, the app map and Member 4 runtime were not available for end-to-end testing. No real-city performance claim.
