# Zoning and transit

See [the measured results](RESULTS.md). Run from the integrated repository root with Python 3.13, a full Git history and the team settings in .env. Copy .env.example only if .env is missing.

    python -m pip install -r agents/member3/requirements.txt
    python -m unittest agents.member3.check agents.member3.test_checkpoints agents.member3.test_ablation
    python -m agents.member3.ablation

The last command starts or resumes 48 CPU training runs. It reads the frozen encoder from Git revision b5e85a4, downloads EuroSAT RGB if needed and saves features, checkpoints and timestamped reports under outputs/member3/encoder_study. Use a clean checkout. Choose a new --work-dir after changing code or inputs. Only resume trusted local checkpoints. Do not commit generated files.

To check a completed study without training, replace STAMP with the report directory name.

    python -m agents.member3.audit outputs/member3/encoder_study/report/STAMP --data-dir outputs/member3/encoder_study/data --replay outputs/member3/encoder_study/runs

For individual runs use python -m agents.member3.learn with --embedding-source none, real, random or handcrafted and a distinct --out. Pass the same output folder to python -m agents.member3.pipeline --out. The none setting retains infrastructure. The three image settings require matching city metadata and exported arrays in --data-dir. Handcrafted now requires the image feature file instead of silently using spatial features. Prior spatial checkpoints should stay separate. Do not pair these image exports with an app map.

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
