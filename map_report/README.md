# Per-map plots

Every map you import gets its own set of plots. The pipeline runs Stage 1 to Stage 4 on that map
and saves seven figures plus the numbers behind them.

## Run it

From the app: import or paint a map, open the **Apply** tab, click **Generate Plots**, and then
click **Generate**. Training runs in a background process, so the app stays usable. A gallery of
the plots appears when the run finishes.

From the command line (repository root, `.env` present):

    python -m map_report --grid map_grid.json            # full: 3 seeds, 8 PPO updates
    python -m map_report --grid map_grid.json --quick    # preview: 1 seed, 3 updates

`map_grid.json` is the file the app's **Export Grid** button writes.

Tests: `python -m unittest map_report.test_map_report`

## Output: `outputs/maps/<name>-<hash>/`

The folder name is the map name plus a hash of the map content:

- A new or edited map gets a new folder, so earlier results are never overwritten.
- Running the same map again uses the same folder and resumes its saved Stage 3 checkpoints.
- Quick then full on the same map: the full run continues the quick run's seed 0 checkpoint up to
  8 updates instead of starting it again.

| File | Content |
|---|---|
| `plots/01_map_input.png` | Imported app grid, the 20 × 20 agent grid with existing land use, and street share with the street graph |
| `plots/02_zoning_plans.png` | Plans from rule-based, simulated annealing, PPO MLP and PPO GNN (best seed) |
| `plots/03_transit_routes.png` | Built and candidate routes for annealing + greedy and the best PPO run, with the % of route links on street cells |
| `plots/04_results_zoning_transit.png` | PPO against baselines on both tasks, plus the exact transit optimum (every route subset checked) |
| `plots/05_training_curves.png` | Reward curves for zoning, transit, pricing and maintenance PPO |
| `plots/06_pricing_maintenance.png` | Stage 4 PPO against Member 4's baselines, plus the fare and congestion charge PPO chose |
| `plots/07_equity.png` | Accessibility Gini and burden gap per policy, and Hansen accessibility per district |
| `summary.json` | Settings, map statistics, mean ± SD for every policy, the transit optimum, and warnings |
| `*.csv` | Raw scores, curves, integrated runs and equity rows behind the plots |
| `map_city.npz`, `runs/` | Adapted map, PPO checkpoints and Stage 3 → 4 handoffs |

## How it is built (nothing existing is changed)

- **Stage 1:** `encoders.map_adapter.adapt`, using the 20 × 20 grid size from `.env`.
- **Stage 3:** `agents.member3`:
  - `City(Config(map_path=...))`
  - `learn.train` for PPO
  - `learn.play` for baselines
  - The zoning → transit → handoff chain, mirroring `member3/pipeline.py`
- **Stage 4:** Member 4's `PricingEnv`, `MaintenanceEnv`, baselines and `experiments.equity`, run on
  the best PPO handoff city. `agents/train_ppo.py` always creates a fresh dummy city, so Stage 4 PPO
  is trained here with sb3-contrib `MaskablePPO`, with `initial_state` set to the handoff.
- **App:** `main.py` gets two lines that add the button (see `gui.py`).

## Things the plots will show honestly

- **Synthetic rewards:** all rewards come from the synthetic proxy simulator. Imported maps have no
  satellite tiles, so agents use `embedding_source = none`.
- **Route links on streets:** with the street fix, transit routes run on the imported street graph,
  so `03_transit_routes.png` should show 100% of route links on imported streets. If a map's
  street network is too small, routes fall back to the full grid; the plot title and `summary.json`
  say so.
- **Maintenance:** on a handoff city every road starts at condition 1.0, and only the first 32 edges
  can be repaired. All maintenance policies then score almost the same. The plots and
  `summary.json` say so instead of zooming into noise.
- **Small maps:** if a map has too little connected land for 8 distinct candidate routes, `k` is
  lowered and a warning is recorded.
