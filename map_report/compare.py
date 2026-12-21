"""Imported map vs the synthetic baseline city (city seed 0, no image features).

Raw rewards cannot be compared across cities: a bigger city or more demand gives bigger numbers.
So each score is placed on its own city's scale, per seed:

    score % = (reward - random mean) / (reference - random mean) x 100

0 % = what random play gets on that city, 100 % = the best known solution on that city:
  zoning  -> simulated annealing,   transit -> exact optimum (every route subset),
  pricing -> grid search over fares.
  maintenance -> worst-first repair.
A stage is left out of the figure when its reference beats random by less than MIN_RANGE on either
city: there is no usable scale (maintenance on fresh handoffs, where every asset starts at 1.0).
"""

from __future__ import annotations

import math

import numpy as np

from .plots import GNN, GRID, INK, MLP, MUTED, REF, _save, plt

MIN_RANGE = 0.005  # reference must beat random by 0.5 % of its size for a usable scale

# stage -> (random policy, reference policy or "optimum", [(policy, label), ...] to compare)
SCALES = {
    "zoning": ("random", "anneal", [("rule", "Rule-based"), ("mlp", "PPO MLP"), ("gnn", "PPO GNN")]),
    "transit": ("random", "optimum", [("greedy", "Greedy"), ("shortest", "Shortest-path"),
                                      ("mlp", "PPO MLP"), ("gnn", "PPO GNN")]),
    "pricing": ("Random", "Grid search", [("Fixed", "Fixed fare"), ("PPO", "PPO")]),
    "maintenance": ("Random", "Worst first", [("Do nothing", "Do nothing"), ("Fixed schedule", "Fixed schedule"),
                                              ("PPO", "PPO")]),
}
REF_LABEL = {"zoning": "simulated annealing", "transit": "exact optimum", "pricing": "grid search",
             "maintenance": "worst-first repair"}
STAGE4 = ("pricing", "maintenance")
BASELINE_COLOR = "#8a9096"  # BASE darkened so hollow markers stay visible on white


def _rewards(rows, stage, policy):
    return [float(r["reward"]) for r in rows if r["stage"] == stage and r["policy"] == policy]


def _scale(result, stage):
    """(random mean, reference mean) on one city, or None when the scale is unusable."""
    rand, ref, _ = SCALES[stage]
    rows = result["stage4"] if stage in STAGE4 else result["rows"]
    lo = _rewards(rows, stage, rand)
    hi = [result["opt"]] if ref == "optimum" else _rewards(rows, stage, ref)
    if not lo or not hi:
        return None
    lo, hi = float(np.mean(lo)), float(np.mean(hi))
    if hi - lo <= MIN_RANGE * max(abs(hi), abs(lo), 1e-9):
        return None
    return lo, hi


def compare(mine: dict, synthetic: dict) -> list[dict]:
    """One row per (stage, policy): raw and scaled mean / sd on both cities."""
    out = []
    for stage, (_, _, policies) in SCALES.items():
        scales = {"map": _scale(mine, stage), "synthetic": _scale(synthetic, stage)}
        for policy, label in policies:
            row = dict(stage=stage, policy=policy, label=label, reference=REF_LABEL[stage])
            for city, res in (("map", mine), ("synthetic", synthetic)):
                rows = res["stage4"] if stage in STAGE4 else res["rows"]
                v = _rewards(rows, stage, policy)
                sc = scales[city]
                pct = [(x - sc[0]) / (sc[1] - sc[0]) * 100 for x in v] if sc and v else []
                row[f"{city}_raw"] = float(np.mean(v)) if v else math.nan
                row[f"{city}_pct"] = float(np.mean(pct)) if pct else math.nan
                row[f"{city}_pct_sd"] = float(np.std(pct)) if pct else math.nan
                row[f"{city}_n"] = len(v)
            row["gap_pct_points"] = row["map_pct"] - row["synthetic_pct"]
            out.append(row)
    return out


def _color(policy):
    return {"mlp": MLP, "gnn": GNN, "PPO": MLP}.get(policy, BASELINE_COLOR)


def _facts(f):
    links = "" if f.get("street_links") is None else f", {f['street_links']} street links"
    return f"{f['name']}: {f['buildable_cells']} buildable cells{links}, transit on {f['routes_on']}."


def plot(table: list[dict], mine_facts: dict, syn_facts: dict, path, seeds: int, epochs: int) -> None:
    rows = [r for r in table if not (math.isnan(r["map_pct"]) or math.isnan(r["synthetic_pct"]))]
    skipped = sorted({r["stage"] for r in table} - {r["stage"] for r in rows})
    stages = [s for s in SCALES if any(r["stage"] == s for r in rows)]

    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 0.6 * len(stages) + 1.6))
    y, ticks, labels = 0.0, [], []
    for stage in stages:
        y -= 0.5
        ax.text(-0.01, y, f"{stage.capitalize()}  (100 % = {REF_LABEL[stage]})", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)
        y -= 0.75
        for r in (r for r in rows if r["stage"] == stage):
            c, m, s = _color(r["policy"]), r["map_pct"], r["synthetic_pct"]
            if not (math.isnan(m) or math.isnan(s)):
                ax.plot([s, m], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
            if not math.isnan(s):
                ax.errorbar(s, y, xerr=r["synthetic_pct_sd"], fmt="o", ms=9, mfc="white", mec=c, mew=2,
                            ecolor=c, elinewidth=1, capsize=0, alpha=0.9, zorder=3)
            if not math.isnan(m):
                ax.errorbar(m, y, xerr=r["map_pct_sd"], fmt="o", ms=9, mfc=c, mec=c, ecolor=c,
                            elinewidth=1, capsize=0, zorder=4)
            if not (math.isnan(m) or math.isnan(s)):
                d = m - s
                ax.text(1.01, y, f"{d:+.0f} pts", transform=ax.get_yaxis_transform(), va="center",
                        fontsize=9, color=INK if abs(d) >= 5 else MUTED)
            ticks.append(y)
            labels.append(r["label"])
            y -= 1.0

    vals = [v for r in rows for v in (r["map_pct"], r["synthetic_pct"]) if not math.isnan(v)]
    lo, hi = min([-10.0] + [v - 8 for v in vals]), max([115.0] + [v + 8 for v in vals])
    ax.set_xlim(lo, hi)
    ax.set_ylim(y + 0.3, 0.2)
    for x in (0, 100):
        ax.axvline(x, color=REF, lw=1, ls=(0, (4, 3)), zorder=0)
    ticks_x = [t for t in range(-100, 301, 20) if lo <= t <= hi]
    ax.set_xticks(ticks_x, [{0: "0\nrandom", 100: "100\nreference"}.get(t, str(t)) for t in ticks_x])
    ax.set_yticks(ticks, labels)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Score on each city's own scale (%): 0 = random play, 100 = best known solution")
    ax.set_title("This map vs the synthetic baseline city", pad=22)
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=INK, mew=2, label="Synthetic city (seed 0)"),
               plt.Line2D([], [], marker="o", ls="", ms=8, mfc=INK, mec=INK, label="This map"),
               plt.Line2D([], [], marker="o", ls="", ms=8, mfc=MLP, mec=MLP, label="PPO MLP"),
               plt.Line2D([], [], marker="o", ls="", ms=8, mfc=GNN, mec=GNN, label="PPO GNN"),
               plt.Line2D([], [], marker="o", ls="", ms=8, mfc=BASELINE_COLOR, mec=BASELINE_COLOR, label="Baselines")]
    ax.legend(handles=handles, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5,
              handletextpad=0.3, columnspacing=1.2)

    note = [_facts(mine_facts), _facts(syn_facts),
            f"Same settings on both cities: {seeds} seed(s), {epochs} PPO updates; baselines over 5 seeds. "
            "Bars = ±1 SD across seeds; right column = map minus synthetic, in percentage points.",
            "Raw rewards are not comparable across cities (size and demand differ), so each city is scaled "
            "between its own random and reference scores."]
    if skipped:
        note.append(f"Not shown: {', '.join(skipped)}: reference and random differ by under "
                    f"{MIN_RANGE:.1%} on at least one city, so there is no meaningful scale.")
    _save(fig, path, "\n".join(note))
