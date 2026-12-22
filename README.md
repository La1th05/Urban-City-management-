# City Imagine — CityRL Studio

A desktop laboratory for studying how urban land use changes travel demand, route selection, pricing and maintenance. Import a map, compare planning policies, and inspect who can reach jobs and who pays. Results describe a **synthetic simulator**. A map supplies geometry and streets. Population, jobs, demand, travel time and prices are model assumptions.

**Deep Learning, Al al-Bayt University, December 2026**  
Laith Jaber, Yousef Kifaya, Mustafa Abughareebeh and Mohammed Odeh

This guide targets [main at 6a62a65](https://github.com/La1th05/Urban-City-management-/tree/6a62a65102e31a3ddea23cbc076ce331717f4443). The classroom ZIP includes the complete tracked tree plus example inputs, saved results and convenience launchers. A plain Git checkout needs the manual setup below.

## Run the classroom example on Windows

Extract the whole archive to a short writable path such as `C:\CityRL`. Open the folder containing `main.py` in VS Code. Avoid running inside the ZIP or moving an existing virtual environment. The following extras are specific to the classroom bundle.

| File | What it does |
| --- | --- |
| `OPEN_RESULTS.html` | Opens the saved plots and numerical outputs offline. No setup, network or training. |
| `1_SETUP.cmd` | Creates a local virtual environment with Python 3.13 or 3.12, installs both dependency lists, creates a missing `.env` and verifies the saved examples. The first install needs internet. |
| `2_DEMO.cmd` | Opens the actual Qt studio on the saved Stage 3 handoff used for the full map run. It does not train. |
| `3_TRY_MAP.cmd` | Runs a quick evaluation on the exported slide 4 grid. Subsequent runs may resume local checkpoints. |

For the live demo, start with the saved handoff. Toggle **Transit Routes** and **Map Streets**, select **population** or **demand** in **Overlay**, then open **Plots**. To reproduce the import, use **Import → Import Map Screenshot**, choose `demo/slide4.png` and **Main roads only**. Alternatively use **I/O → Load Grid (.json)** with `demo/slide4.json`. Use the original grid as the starting point for training. A handoff already contains the resulting land uses.

The optional classroom launcher converts the 400 × 400 demand matrix into a 16 × 25 display of trip-end shares, using half the sum of each cell’s inbound and outbound demand. This is a display-only addition in `demo/show.py`. The original studio accepts cell-shaped overlays and can leave this matrix invisible. The launcher hides the per-edge asset layer because every handoff asset initially has condition 1.0. No rewards or training code are changed.

Choose **I/O → Generate Plots → Quick preview → Generate**. Keep the synthetic comparison enabled for all nine plots. For a clean canvas without the classroom launcher, run `.\.venv\Scripts\python.exe main.py`. The screenshot was extracted from slide 4 of the team's presentation. Its 2 metres per cell setting is the GUI default, not a surveyed measurement. A second generated example with water is available as `demo/campus.json`.

## Install from the repository

Use a fresh location if another checkout contains local work. In PowerShell, omit the first two commands if already in the directory containing `main.py`.

```powershell
git clone https://github.com/La1th05/Urban-City-management-.git CityRL
Set-Location .\CityRL
git rev-parse --short HEAD
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt -r agents/member3/requirements.txt
```

To reproduce the exact reviewed revision in a fresh clone, run `git switch --detach 6a62a65102e31a3ddea23cbc076ce331717f4443` before setup. Python 3.12 also works for the map workflow. On Linux, create the environment with `python3.12 -m venv .venv`, activate it with `source .venv/bin/activate`, then use `python -m pip install -r requirements.txt -r agents/member3/requirements.txt`. Qt requires a graphical desktop. The command-line report can run headlessly with `MPLBACKEND=Agg`.

Create `.env` in the project root. The repository's `.env.example` contains empty fields. Keep a valid existing file. The example below uses the team's default label order, which determines the meaning of action IDs.

```dotenv
H=20
W=20
D=64
C=3
T=64
METERS_PER_PIXEL=10
LAND_USE=["residential","commercial","industrial","green","mixed"]
EUROSAT_CLASSES=["AnnualCrop","Forest","HerbaceousVegetation","Highway","Industrial","Pasture","PermanentCrop","Residential","River","SeaLake"]
```

Select the new environment in VS Code or invoke the interpreter explicitly. Activation is optional.

```powershell
& $python -c "from common import get_settings; print(get_settings())"
& $python main.py
```

For the commands below, `python` refers to the virtual environment. In PowerShell substitute `& $python` for `python` if the environment is inactive.

## Generate a report from your own map

1. Draw a closed, solid black boundary on a light street map and import a PNG. Inspect the street layer. Use **Main roads only** on dense images or repair missed links using **Labels**.
2. Check **Meters / Cell** under **Size**. This calibrates imported cells separately from the satellite setting. Under **I/O**, export the original map as `map_grid.json`. The file contains `meters_per_cell` and a rectangular `cells` array of app labels.
3. Run one of these commands from the root. Use a different output directory for an independent, clean experiment.

```powershell
python -m map_report --grid map_grid.json --quick
python -m map_report --grid map_grid.json --out outputs/full
python -m map_report --grid map_grid.json --plan-cells 1200 --quick --no-compare
```

| Setting | Quick | Full default |
| --- | ---: | ---: |
| PPO training seeds | 1 | 3 |
| Stage 3 updates per policy | 3 | 8 |
| Stage 4 updates per policy | 8 | 20 |
| Target planning cells | 400 | 400 |
| Maximum candidate routes | 8 | 8 |
| Initial budget | 1.0 | 1.0 |

An imported 187 × 300 grid becomes 16 × 25 at the default target. The synthetic reference remains 20 × 20. Increasing the planning resolution makes the dense origin–destination matrix grow quadratically. Missing scale can be supplied with `--fine-cell-m`. The CLI also accepts `--seeds`, `--epochs`, `--stage4-updates`, `--k` and `--budget`. The quick preset overrides the three training counts. Keep the route set small because exact enumeration checks every subset.

## What the system computes

| Module | Responsibility |
| --- | --- |
| `main.py`, `encoders/map_adapter.py` | PySide6 import, editing, masks, block fractions, street crossings, full-size display and export. |
| `common/config.py`, `encoders/` | Settings, synthetic city construction, EuroSAT images and masked autoencoding. Map screenshots have no matched satellite tiles. |
| `agents/member3/city.py`, `envs.py` | Sequential land allocation, population, jobs, normalized trips, BFS route candidates, budget masks, reward terms and city export. |
| `agents/member3/learn.py`, `checkpoints.py` | MaskablePPO with MLP or a GraphSAGE-style mean aggregator, baselines and recoverable training. |
| `agents/stage34_sim.py`, `pricing_env.py`, `maintenance_env.py` | Stand-in city dynamics, pricing and repair decisions. |
| `map_report/run.py`, `stage4.py`, `compare.py`, `plots.py` | Per-map evaluation, exact transit reference, selected city handoff, stage-specific training, comparison and figures. |
| `experiments/equity.py` | District indicators, population-weighted accessibility inequality and burden gap. |

The zoning reward combines suitability minus 0.5, a penalty of 0.15 for each new residential–industrial pair and a bonus of 0.06 for each new residential–green pair. The transit agent selects affordable, unbuilt corridors. A route of E edges costs 0.09 + 0.025E. Its reward adds newly covered population and trip-end shares, then subtracts 0.35 times cost. The full cost comes out of the budget. Each built link retains 45% of its original time in both directions.

Isolated transit uses fixed rule-based zoning. Integrated transit rebuilds the demand and candidates after learned zoning. Compare policies under matching conditions. The map workflow trains pricing and maintenance separately from copies of the selected handoff. Standalone Stage 4 training uses dummy cities.

## Read the outputs

New results appear in `outputs/maps/<map>-<hash>_plan<H>x<W>/` by default. The classroom copies are under `outputs/maps/LectureQuick/` and `outputs/maps/LectureFull/`. Their summary files retain the original generated folder name. These snapshots contain no model checkpoints. Keep `map_city.npz` and `map_grid.json` next to the `runs/` directory so the studio can reconstruct street and full-size overlays.

| File or plot | Interpretation |
| --- | --- |
| `summary.json`, `stage3_scores.csv` | Map statistics, settings, warnings, isolated scores and exact transit subset. Stored route indices start at 0. Environment build actions start at 1, with 0 reserved for waiting. |
| `integrated.csv`, `runs/handoff_*.npz` | Paired zoning and transit outcomes and the city passed downstream. `stage4_city` in the summary identifies the selected city. The GUI can initially show another handoff. |
| `stage4_scores.csv`, `equity.csv` | Prices, repairs, returns and equity by evaluation. |
| `stage3_curves.csv`, `stage4_curves.csv` | Evaluation returns by update. |
| Plots 01–03 | Import and street graph, zoning choices and routes on different plans. |
| Plots 04–07 | Isolated baselines, training progress, pricing and maintenance, and district equity. |
| Plot 08 and `comparison.csv` | Relative performance on each city. Zero is random and 100 is the designated reference. A weak reference gap suppresses that comparison. Skipped with `--no-compare`. |
| Plot 09 and `zoning_full_*.json` | Block decisions painted back at source size. Streets, water, outside cells and blocked blocks are kept. In the display format industrial maps to Building and mixed maps to Commercial. Keep the NPZ for unambiguous zone IDs. |

The synthetic comparison is cached per configuration. Stage 3 checkpoints use a city fingerprint. Use a fresh `--out` if code, paths or configuration change. Only resume checkpoints you trust.

## Tests and separate research experiment

```powershell
python -m unittest -v encoders.test_plan_grid encoders.test_street_import agents.member3.check agents.member3.test_checkpoints agents.member3.test_ablation agents.member3.test_streets map_report.test_map_report
python -m agents.check_pricing
python -m agents.check_maintenance
python -m agents.check_ppo
python -m experiments.check_harness
python -m experiments.check_equity
```

The first command runs 26 tests, including small training jobs. The older `agents.check_zoning` and `agents.check_transit` exercise the initial interfaces with placeholder rewards. Use `agents.member3` and `map_report` for project results.

For the separate encoder study, see [the results](agents/member3/RESULTS.md) and [reproduction notes](agents/member3/README.md). In a clean full-history Git clone, run `python -m agents.member3.ablation`. It reads the archived encoder from revision `b5e85a4`, obtains EuroSAT RGB if needed and trains 48 policies. A source ZIP has no Git history. Running the map demo does not require the dataset or the encoder. Separate encoder training and t-SNE utilities may require compatible `torchvision` and `scikit-learn` installations.

## Troubleshooting and scope

- **Missing settings or modules.** Check the directory containing `main.py`, the eight fields in `.env`, interpreter selection and both requirements files.
- **Missing streets.** Inspect plot 01 and `summary.json`. Insufficient connected road cells trigger a grid fallback. Try a clearer PNG or edit the road layer. The report can reduce the route count on small maps.
- **Windows file locks.** Extract to a short, writable, non-synced path. Close applications holding output files. Rerun with the same inputs to resume, or use a separate output directory.
- **Changed numbers.** The presentation's 48-run study used one synthetic city. A new imported map, a different seed count or integrated zoning changes the problem. Scores are episode returns, not accuracy or measured public benefits.

Keep virtual environments, `.env`, datasets, caches and generated outputs out of Git. The classroom bundle contains saved examples for offline review. No Git history, Python runtime or external training datasets are bundled.
