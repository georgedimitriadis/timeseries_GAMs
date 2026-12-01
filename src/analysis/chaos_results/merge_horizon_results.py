"""
Merge the per-system results of horizon_calculator.py into one table and a summary.

    <root_dir>/<system>/gams_horizon.json   (one per system)
 -> <out_pkl>       pickle of a pandas DataFrame, one row per system (index: system) with the
                    valid horizons, truth check, sMAPEs and a 'usable' column;
                    df.attrs["summary"]: mean / std / sem / median / min / max of
                    valid_horizon_cum_lyap (Lyapunov times) over the usable systems, the
                    not-usable and missing systems, min_truth_agreement_steps
 -> <out_csv>       the same table as CSV
    Load: df = pd.read_pickle(<out_pkl>); df.attrs["summary"]

A system is usable if its forecast is finite, its integrated truth matches the stored data for at
least --min_agree of the first 200 steps (truth_agreement_steps), and its valid horizon is defined.

Called by run_dysts_gams_horizon_on_all_systems.sh; can also be run on its own:
    python src/analysis/chaos_results/merge_horizon_results.py \
        --root_dir src/exps/2026_11_dysts_gams_ar2_3lags
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["system", "valid_horizon_cum_lyap", "valid_horizon_cum_steps", "valid_horizon_lyap",
           "forecast_lyapunov_times", "truth_agreement_steps", "truth_check_steps",
           "finite_forecast", "smape_first_200_vs_stored", "smape_full_horizon", "head", "lambda_max"]
RESULT_FILE = "gams_horizon.json"


def parse_args():
    p = argparse.ArgumentParser(description="Merge per-system gams_horizon.json files.")
    p.add_argument("--root_dir", required=True, help="folder with one sub-folder per system")
    p.add_argument("--out_csv", default=None,
                   help="default <root_dir>/gams_horizon_all_systems.csv")
    p.add_argument("--out_pkl", default=None,
                   help="default <root_dir>/gams_horizon_all_systems.pkl")
    p.add_argument("--min_agree", type=int, default=150,
                   help="minimum truth_agreement_steps for a system to count")
    p.add_argument("--systems", nargs="*", default=None,
                   help="systems to merge (default: every sub-folder with gams_horizon.json)")
    return p.parse_args()


def load_rows(root: Path, systems: list[str], min_agree: int):
    """-> rows (dicts with 'system' and 'usable' added), systems without a result file."""
    rows, missing = [], []
    for s in systems:
        p = root / s / RESULT_FILE
        if not p.exists():
            missing.append(s)
            continue
        r = json.loads(p.read_text())
        r["system"] = s
        r["usable"] = (bool(r.get("finite_forecast"))
                       and (r.get("truth_agreement_steps") or 0) >= min_agree
                       and r.get("valid_horizon_cum_lyap") is not None)
        rows.append(r)
    return rows, missing


def to_frame(rows: list[dict]) -> pd.DataFrame:
    """One row per system, index 'system', columns COLUMNS[1:] + 'usable'."""
    cols = COLUMNS + ["usable"]
    return pd.DataFrame([{c: r.get(c) for c in cols} for r in rows], columns=cols).set_index("system")


def summarise(rows: list[dict], missing: list[str], min_agree: int) -> dict:
    h = np.array([r["valid_horizon_cum_lyap"] for r in rows if r["usable"]], float)
    stats = None
    if h.size:
        std = float(h.std(ddof=1)) if h.size > 1 else None
        stats = {"mean": float(h.mean()), "std": std,
                 "sem": std / float(np.sqrt(h.size)) if std is not None else None,
                 "median": float(np.median(h)), "min": float(h.min()), "max": float(h.max())}
    return {"n_systems_run": len(rows), "n_usable": int(h.size),
            "min_truth_agreement_steps": min_agree,
            "not_usable": [r["system"] for r in rows if not r["usable"]],
            "missing_results": missing, "valid_horizon_cum_lyap": stats}


def main():
    args = parse_args()
    root = Path(args.root_dir)
    out_csv = Path(args.out_csv or root / "gams_horizon_all_systems.csv")
    out_pkl = Path(args.out_pkl or root / "gams_horizon_all_systems.pkl")
    systems = args.systems if args.systems else sorted(p.parent.name for p in root.glob(f"*/{RESULT_FILE}"))

    rows, missing = load_rows(root, systems, args.min_agree)
    summary = summarise(rows, missing, args.min_agree)
    df = to_frame(rows)
    df.attrs["summary"] = summary
    df.to_pickle(out_pkl)
    df.to_csv(out_csv)

    print(f"{len(rows)} systems -> {out_pkl} (and {out_csv})")
    print(f"usable (finite forecast, truth_agreement_steps >= {args.min_agree}): {summary['n_usable']}; "
          f"not usable: {summary['not_usable'] or 'none'}; missing results: {missing or 'none'}")
    v = summary["valid_horizon_cum_lyap"]
    if v:
        print(f"valid horizon (Lyapunov times) over usable systems: mean {v['mean']:.2f} "
              f"(std {v['std']}, sem {v['sem']}), median {v['median']:.2f}")


if __name__ == "__main__":
    main()