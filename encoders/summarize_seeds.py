"""Aggregate multi-seed linear probe results (mean +/- std) for the final report.

Run from the project root:
    python -m encoders.summarize_seeds outputs/mae outputs/mae_seed1 outputs/mae_seed2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "dirs",
        nargs="*",
        type=Path,
        default=[Path("outputs/mae"), Path("outputs/mae_seed1"), Path("outputs/mae_seed2")],
        help="Checkpoint directories containing probe_results.json",
    )
    ap.add_argument("--out", type=Path, default=Path("outputs/multi_seed_probe_summary.json"))
    args = ap.parse_args()

    runs: list[tuple[str, dict]] = []
    for d in args.dirs:
        p = d / "probe_results.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p} — run encoders.probe on {d} first.")
        runs.append((d.name, json.loads(p.read_text(encoding="utf-8"))))

    variants = [k for k in ("ssl", "handcrafted", "random", "color") if k in runs[0][1]]
    classes = sorted(runs[0][1][variants[0]]["per_class_acc"].keys())
    ddof = 1 if len(runs) > 1 else 0

    summary: dict[str, dict] = {"n_seeds": len(runs), "dirs": [r[0] for r in runs], "variants": {}}

    print(f"\nMulti-seed summary across {len(runs)} runs ({', '.join(r[0] for r in runs)})\n")
    print(f"{'variant':<13} {'dim':>4}   {'overall (%)':>16}   {'5-group (%)':>16}")
    print("-" * 58)

    for v in variants:
        ov = np.array([r[1][v]["overall_acc"] * 100.0 for r in runs], dtype=np.float64)
        gr = np.array([r[1][v]["group_acc"] * 100.0 for r in runs], dtype=np.float64)
        dim = int(runs[0][1][v]["feature_dim"])

        per_class = {}
        for c in classes:
            vals = np.array([r[1][v]["per_class_acc"][c] * 100.0 for r in runs], dtype=np.float64)
            per_class[c] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=ddof)),
                "values": vals.tolist(),
            }

        summary["variants"][v] = {
            "feature_dim": dim,
            "overall_mean": float(ov.mean()),
            "overall_std": float(ov.std(ddof=ddof)),
            "group_mean": float(gr.mean()),
            "group_std": float(gr.std(ddof=ddof)),
            "per_class": per_class,
        }
        print(
            f"{v:<13} {dim:>4}   "
            f"{ov.mean():6.2f} +/- {ov.std(ddof=ddof):4.2f}   "
            f"{gr.mean():6.2f} +/- {gr.std(ddof=ddof):4.2f}"
        )

    print("\nPer-class accuracy (mean +/- std %):")
    header = f"{'class':<22}" + "".join(f"{v:>17}" for v in variants)
    print(header)
    print("-" * len(header))
    for c in classes:
        row = f"{c:<22}"
        for v in variants:
            pc = summary["variants"][v]["per_class"][c]
            row += f"  {pc['mean']:5.1f} +/- {pc['std']:4.1f}  "
        print(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
