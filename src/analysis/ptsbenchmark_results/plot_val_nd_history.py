"""
Validation ND per epoch of every GAM run in one experiment folder (src/exps/<experiment>/).

Reads <exp_dir>/<run>/summary.json (written by src/run_commands/run_gams_on_probts.py):
    meta.dataset, meta.prediction_length, train.history[i]["epoch" / "val_ND"], train.best_epoch
Run folders without train.history (e.g. ProbTS DLinear runs) are skipped with a message.

Two figures:
    <out_dir>/val_nd_long.png    one panel per long-term dataset, one line per prediction length
    <out_dir>/val_nd_short.png   one panel per short-term (*_nips) dataset
The selected epoch of each run (train.best_epoch) is marked with a dot. Epochs with a
non-finite val_ND are left out (gaps in the line).

Run from the repo root:
    python src/analysis/ptsbenchmark_results/plot_val_nd_history.py \
        --exp_dir src/exps/2026_10_probTS_all_data_gams_autoregres_ar2_3lags
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LONG_ORDER = ["etth1", "etth2", "ettm1", "ettm2", "electricity_ltsf", "traffic_ltsf",
              "exchange_ltsf", "weather_ltsf", "illness_ltsf"]
SHORT_ORDER = ["exchange_rate_nips", "solar_nips", "electricity_nips", "traffic_nips", "wiki2000_nips"]


def is_short(dataset: str) -> bool:
    return dataset.endswith("_nips")


def read_runs(exp_dir: Path, metric: str):
    """-> {dataset: {horizon: (epochs, values, best_epoch)}}"""
    runs = {}
    for run in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        path = run / "summary.json"
        if not path.exists():
            continue
        with open(path) as f:
            s = json.load(f)
        hist = (s.get("train") or {}).get("history")
        meta = s.get("meta") or {}
        if not hist or "dataset" not in meta:
            print(f"skip {run.name}: no train.history / meta in summary.json")
            continue
        ep = np.array([h.get("epoch", i) for i, h in enumerate(hist)], dtype=float)
        val = np.array([h.get(metric) if h.get(metric) is not None else np.nan for h in hist], dtype=float)
        horizon = int(meta.get("prediction_length"))
        runs.setdefault(meta["dataset"], {})[horizon] = (ep, val, s["train"].get("best_epoch"))
    return runs


def order(names, preferred):
    return [n for n in preferred if n in names] + sorted(n for n in names if n not in preferred)


def plot(runs: dict, datasets: list, title: str, out_png: Path, metric: str, log: bool, ncol: int):
    if not datasets:
        print(f"no runs for {out_png.name}")
        return
    nrow = int(np.ceil(len(datasets) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
    for ax, ds in zip(axs.flat, datasets):
        for i, h in enumerate(sorted(runs[ds])):
            ep, val, best = runs[ds][h]
            ok = np.isfinite(val)
            line, = ax.plot(ep[ok], val[ok], lw=1.2, color=f"C{i}", label=f"pred {h}")
            if best is not None and best >= 0:
                j = np.where(ep == best)[0]
                if len(j) and np.isfinite(val[j[0]]):
                    ax.plot(best, val[j[0]], "o", ms=4, color=line.get_color())
            n_bad = int((~ok).sum())
            if n_bad:
                line.set_label(f"pred {h} ({n_bad} non-finite)")
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("epoch", fontsize=8)
        if log:
            ax.set_yscale("log")
        ax.grid(lw=0.3, alpha=0.6)
        ax.legend(fontsize=7, frameon=False)
    for ax in axs.flat[len(datasets):]:
        ax.axis("off")
    for row in axs:
        row[0].set_ylabel(metric)
    fig.suptitle(f"{title}: {metric} per epoch (dot: selected epoch)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"saved {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", required=True, help="experiment folder, e.g. src/exps/<experiment>")
    p.add_argument("--out_dir", default=None, help="default: the experiment folder")
    p.add_argument("--metric", default="val_ND", help="key of train.history (val_ND, val_CRPS, train_loss, ...)")
    p.add_argument("--log", action="store_true", help="log y axis")
    p.add_argument("--ncol", type=int, default=4)
    args = p.parse_args()

    exp_dir = Path(args.exp_dir)
    out_dir = Path(args.out_dir) if args.out_dir else exp_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = read_runs(exp_dir, args.metric)
    if not runs:
        raise SystemExit(f"no runs with a training history in {exp_dir}")
    long_ds = order([d for d in runs if not is_short(d)], LONG_ORDER)
    short_ds = order([d for d in runs if is_short(d)], SHORT_ORDER)
    stem = args.metric.lower()
    plot(runs, long_ds, f"{exp_dir.name} - long term", out_dir / f"{stem}_long.png", args.metric,
         args.log, args.ncol)
    plot(runs, short_ds, f"{exp_dir.name} - short term", out_dir / f"{stem}_short.png", args.metric,
         args.log, min(args.ncol, max(len(short_ds), 1)))


if __name__ == "__main__":
    main()