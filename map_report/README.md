# Per-map plots

Every map you import gets its own set of plots. The pipeline runs Stage 1 to Stage 4 on that map
and saves nine figures plus the numbers behind them. The eighth compares the map with the
synthetic baseline city, run with the same settings. The ninth shows the zoning at the imported
map's own size.

## Run it

From the app: import or paint a map, open the **Apply** tab, click **Generate Plots**, and then
click **Generate**. Training runs in a background process, so the app stays usable. A gallery of
the plots appears when the run finishes.

From the command line (repository root, `.env` present):

    python -m map_report --grid map_grid.json            # full: 3 seeds, 8 PPO updates
    python -m map_report --grid map_grid.json --quick    # preview: 1 seed, 3 updates
    python -m map_report --grid map_grid.json --no-compare   # skip the synthetic-city comparison
    python -m map_report --grid map_grid.json --plan-cells 1200  # finer planning grid (default 400)

`map_grid.json` is the file the app's **Export Grid** button writes.

Tests: `python -m unittest map_report.test_map_report`

## Map size: plan on blocks, output at the imported size

Agents cannot run on every app cell. The zoning city and the Stage 4 simulator both build a
cell-to-cell demand matrix, which for a 300 × 200 import (60,000 cells) would take about 14 GB.
So:

1. **Planning grid with the map's shape.** `encoders.map_adapter.plan_grid` picks about
   `--plan-cells` cells (default 400) with the map's aspect ratio, so blocks are square:
   300 × 200 → 24 × 16, a square map → 20 × 20.
2. **Each map run uses its own H and W.** pydantic-settings lets environment variables
   override `.env`, so the map's evaluation runs with `H` and `W` set to the planning grid.
   Every member's code (City, ZoningEnv, Stage 4 simulator, equity) sizes itself from
   `common.get_settings()` and follows. Outside that block `.env` applies again, so the
   synthetic city stays 20 × 20.
3. **Painted back at full size.** Each app cell takes its block's zone (the same blocks
   `coarsen` uses). Streets, water and out-of-bound cells, and every cell of a water or outside
   block, keep their imported label. Results are in `zoning_full_<policy>.json`, which uses the
   app's grid format, and in `plots/09_zoning_full_size.png`.

The PPO zoning policy decides one cell at a time from that cell's features, so it does not
depend on the grid size. More plan cells give finer zoning but longer episodes: a quick run on
a 187 × 300 import took 15 s at 400 cells, 31 s at 1200 and 113 s at 2500.

## Output: `outputs/maps/<name>-<hash>_plan<H>x<W>/`

The folder name is the map name plus a hash of the map content:

- A new or edited map gets a new folder, so earlier results are never overwritten.
- Running the same map again uses the same folder and resumes its saved Stage 3 checkpoints.
  Checkpoints sit in `runs/ckpt-<city fingerprint>/`. The fingerprint covers the grid, demand,
  road links and candidate routes, so after a change to the importer, adapter or `City` code the
  policies are retrained instead of resumed on a city they were not trained on.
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
| `plots/09_zoning_full_size.png` | Annealing, PPO MLP and PPO GNN zoning painted onto the imported map at its own size |
| `zoning_full_<policy>.json` | The same zoning as an app grid (same size as the import); open it with the app's Load JSON |
| `map_grid.json` | The imported app grid, so the app can show a handoff at full size |
| `plots/08_map_vs_synthetic.png` | Every policy on this map and on the synthetic city, on each city's own 0–100 scale (see below) |
| `comparison.csv` | The numbers behind plot 08: raw and scaled mean ± SD per stage, policy and city |
| `summary.json` | Settings, map statistics, mean ± SD for every policy, the transit optimum, `vs_synthetic_pct_of_reference`, and warnings |
| `*.csv` | Raw scores, curves, integrated runs and equity rows behind the plots |
| `map_city.npz`, `runs/` | Adapted map, PPO checkpoints and Stage 3 → 4 handoffs |

## Comparison with the synthetic city

The synthetic baseline is the city all earlier results come from: `City(Config(city_seed=0))`
with no image features. It runs through the same code as the map, with the same seeds, PPO
updates, k and budget. It runs once per setting and is cached in
`outputs/maps/_synthetic_city0/<settings>_<fingerprint>/results.json`, so later maps reuse it.

Raw rewards cannot be compared across cities, because a city with more cells or more demand gives
bigger numbers. So every score is placed on its own city's scale, seed by seed:

    score % = (reward − random mean) / (reference − random mean) × 100

- 0% is what random play gets on that city.
- 100% is the best known solution on that city.

| Stage | 100% = |
|---|---|
| Zoning | Simulated annealing |
| Transit | Exact optimum (every route subset) |
| Pricing | Grid search |
| Maintenance | Worst-first repair |

A score above 100% means the policy beat the reference. In the plot, hollow markers are the
synthetic city and filled markers are this map, and the right column is the gap in percentage
points. A stage whose reference beats random by less than 0.5% on either city has no usable scale,
so it is left out and the note says so. This is usually maintenance.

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
  `add_plots_button(..., on_done=callback)` calls `callback(out_dir)` after a successful run,
  for example to load `out_dir/runs/handoff_gnn_0.npz` into the window.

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
