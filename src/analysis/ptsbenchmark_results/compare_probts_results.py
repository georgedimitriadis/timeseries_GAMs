"""
Compare ProbTS benchmark results of several experiments (src/exps/<experiment>/).

Each experiment folder holds one run folder per dataset and prediction length:
    <dataset>_<Model>_CTX<context>_PRED<prediction>_seed<seed>/horizons_results.csv
horizons_results.csv: test_CRPS, test_ND, test_NRMSE, test_MSE, test_MASE, ..., horizon.
The horizon is read from the csv (column `horizon`), not from the folder name.

Reference: the DLinear values of the ProbTS paper (paper_dlinear_long_term.csv,
paper_dlinear_short_term.csv in the DLinear reproduction folder), drawn as black markers.

To add an experiment: add one line to EXPERIMENTS (label, folder). Folders that do not exist
yet are skipped with a message, so a running experiment can be listed already.

Output (--out_dir, default src/analysis/ptsbenchmark_results/figures):
    probts_results_long.csv       one row per experiment, dataset, horizon, metric
    probts_<metric>.png           one panel per long-term dataset (x: horizon), one panel with
                                  the short-term (nips) datasets; bars per experiment
    probts_<metric>_ratio.png     same, divided by the reference experiment (--relative_to);
                                  < 1: better than the reference

GAM runs (run_gams_on_probts.py) write the ridge-head test metrics to horizons_results.csv
(when a ridge head was fitted) and both heads to summary.json. --gam_head chooses which one
is shown, for every run folder that has a summary.json with test_dense_head:
    ridge     horizons_results.csv (the ridge head if fitted)            [default]
    dense     summary.json test_dense_head (the Dense(1) head)
    best_val  per run, the head with the lower validation metric (--head_select_metric,
              default val_CRPS: summary.json train.val_dense vs train.val_ridge)
The head used is in probts_results_long.csv (column head). Runs without summary.json
(DLinear) are not affected.

Run from the repo root:
    python src/analysis/ptsbenchmark_results/compare_probts_results.py
    python src/analysis/ptsbenchmark_results/compare_probts_results.py --metrics CRPS NRMSE MASE
    python src/analysis/ptsbenchmark_results/compare_probts_results.py --gam_head best_val
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[3]
EXPS_DIR = REPO_DIR / "src/exps"

# (label in the figures, folder in src/exps[, horizon remap]) -- order = order of the bars
# horizon remap {run horizon: horizon shown}: applied to the long-term (non-nips) datasets of
# that experiment; the run horizon is kept in probts_results_long.csv (column horizon_run).
EXPERIMENTS = [
    ("DLinear multistep", "2026_09_probTS_alldata_dlinear_multistep_reproduction", {132: 192}),
    ("DLinear autoregressive", "2026_09_probTS_alldata_dlinear_autoregres"),
    #("GAM AR arity 1, lags = context", "2026_10_probTS_all_data_gams_autoregres_ar1_cntxlags"),
    ("GAM AR arity 2, 3 lags, cross channels", "2026_10_probTS_all_data_gams_autoregres_cross_ar2_3lags"),
    ("GAM AR arity 2, 3 lags", "2026_10_probTS_all_data_gams_autoregres_ar2_3lags"),
]
PAPER_DIR = "2026_09_probTS_alldata_dlinear_multistep_reproduction"   # holds the paper csv files
PAPER_LABEL = "DLinear (ProbTS paper)"
PAPER_OVER = "DLinear multistep"   # the paper's DLinear is multistep: its line is drawn over this bar
                                   # (group centre if this experiment is not shown)
COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]

RUN_RE = re.compile(r"^(?P<dataset>.+)_(?P<model>[^_]+)_CTX(?P<ctx>\d+)_PRED(?P<pred>\d+)_seed(?P<seed>\d+)$")
LONG_ORDER = ["etth1", "etth2", "ettm1", "ettm2", "electricity_ltsf", "traffic_ltsf",
              "exchange_ltsf", "weather_ltsf", "illness_ltsf"]
SHORT_ORDER = ["exchange_rate_nips", "solar_nips", "electricity_nips", "traffic_nips", "wiki2000_nips"]


def is_short(dataset: str) -> bool:
    return dataset.endswith("_nips")


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def gam_test_metrics(run: Path, gam_head: str, select_metric: str):
    """GAM run folder -> (test metrics dict, head name), or None to keep horizons_results.csv.
    Uses summary.json (test, test_head, test_dense_head, train.val_dense / train.val_ridge)."""
    if gam_head == "ridge":
        return None
    path = run / "summary.json"
    if not path.exists():
        return None
    with open(path) as f:
        s = json.load(f)
    if "test_dense_head" not in s:
        return None
    if s.get("test_head", "ridge") == "dense":                 # no ridge head was fitted
        return s["test_dense_head"], "dense"
    if gam_head == "dense":
        return s["test_dense_head"], "dense"
    tr = s.get("train", {})
    v_dense = (tr.get("val_dense") or {}).get(select_metric)
    v_ridge = (tr.get("val_ridge") or {}).get(select_metric)
    if v_ridge is None or (v_dense is not None and v_dense <= v_ridge):
        return s["test_dense_head"], "dense"
    return s["test"], "ridge"


def read_experiment(label: str, folder: Path, remap: dict | None = None, gam_head: str = "ridge",
                    select_metric: str = "val_CRPS") -> pd.DataFrame:
    """All runs of one experiment -> long table (experiment, model, dataset, horizon, horizon_run,
    ctx, seed, head, metric, value). remap {run horizon: horizon}: long-term datasets only.
    gam_head / select_metric: see the module docstring."""
    rows = []
    for run in sorted(p for p in folder.iterdir() if p.is_dir()):
        m = RUN_RE.match(run.name)
        csv = run / "horizons_results.csv"
        if m is None or not csv.exists():
            if m is not None:
                print(f"  [{label}] no horizons_results.csv in {run.name}")
            continue
        df = pd.read_csv(csv, index_col=0)
        pred = int(m["pred"])
        if "horizon" in df and (df["horizon"] == pred).any():
            r = df[df["horizon"] == pred].iloc[0]
        else:
            r = df.iloc[-1]
        horizon = int(r["horizon"]) if "horizon" in r else pred
        if horizon != pred:
            print(f"  [{label}] {run.name}: folder says PRED{pred}, csv horizon {horizon} (using {horizon})")
        head = "csv"
        gam = gam_test_metrics(run, gam_head, select_metric)
        if gam is not None:
            r, head = pd.Series({**gam[0], "horizon": horizon}), gam[1]
        horizon_run = horizon
        if remap and not is_short(m["dataset"]) and horizon in remap:
            horizon = int(remap[horizon])
            print(f"  [{label}] {run.name}: horizon {horizon_run} shown as {horizon}")
        for col, v in r.items():
            if col.startswith("test_"):
                rows.append(dict(experiment=label, model=m["model"], dataset=m["dataset"], horizon=horizon,
                                 horizon_run=horizon_run, head=head,
                                 ctx=int(m["ctx"]), seed=int(m["seed"]), metric=col[5:], value=float(v)))
    return pd.DataFrame(rows)


def read_paper(folder: Path) -> pd.DataFrame:
    """ProbTS paper DLinear values -> long table (metric CRPS and ND; paper NMAE = ND)."""
    rows = []
    lt, st = folder / "paper_dlinear_long_term.csv", folder / "paper_dlinear_short_term.csv"
    if lt.exists():
        df = pd.read_csv(lt)
        for _, r in df.iterrows():
            metric = "ND" if r["Metric"] == "NMAE" else r["Metric"]
            for ds in df.columns[2:]:
                rows.append(dict(experiment=PAPER_LABEL, dataset=ds, horizon=int(r["Horizon"]),
                                 metric=metric, value=float(r[ds])))
    if st.exists():
        df = pd.read_csv(st)
        for _, r in df.iterrows():
            metric = "ND" if r["Metric"] == "NMAE" else r["Metric"]
            for ds in df.columns[1:]:
                rows.append(dict(experiment=PAPER_LABEL, dataset=ds, horizon=np.nan, metric=metric,
                                 value=float(r[ds])))
    return pd.DataFrame(rows)


def load_all(exps_dir: Path, gam_head: str = "ridge", select_metric: str = "val_CRPS"):
    frames, labels = [], []
    for label, folder, *rest in EXPERIMENTS:
        path = exps_dir / folder
        if not path.is_dir():
            print(f"skip {label}: {path} not found")
            continue
        df = read_experiment(label, path, rest[0] if rest else None, gam_head, select_metric)
        print(f"{label}: {df[['dataset', 'horizon']].drop_duplicates().shape[0]} dataset/horizon runs")
        if len(df):
            frames.append(df)
            labels.append(label)
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(res):
        dup = res.duplicated(["experiment", "dataset", "horizon", "metric"], keep=False)
        if dup.any():
            raise SystemExit("two runs map to the same experiment/dataset/horizon:\n"
                             + res[dup][["experiment", "dataset", "horizon", "horizon_run"]]
                             .drop_duplicates().to_string())
    paper = read_paper(exps_dir / PAPER_DIR)
    # short-term paper values: horizon = the prediction length used by the runs
    if len(paper) and len(res):
        st_h = res[res.dataset.map(is_short)].groupby("dataset").horizon.first()
        paper.loc[paper.horizon.isna(), "horizon"] = paper.loc[paper.horizon.isna(), "dataset"].map(st_h)
        paper = paper.dropna(subset=["horizon"])
        paper["horizon"] = paper["horizon"].astype(int)
    return res, paper, labels


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def bar_panel(ax, table, labels, x_keys, x_labels, paper=None, log=False):
    """Grouped bars: table[(label, key)] -> value; paper[key] -> black line over the
    PAPER_OVER bar (bar width)."""
    n = len(labels)
    width = 0.8 / max(n, 1)
    x = np.arange(len(x_keys))
    for i, lab in enumerate(labels):
        vals = [table.get((lab, k), np.nan) for k in x_keys]
        ax.bar(x - 0.4 + width * (i + 0.5), vals, width, color=COLORS[i % len(COLORS)], label=lab)
    if paper:
        pv = np.array([paper.get(k, np.nan) for k in x_keys], dtype=float)
        if PAPER_OVER in labels:
            xc, half = x - 0.4 + width * (labels.index(PAPER_OVER) + 0.5), width / 2
        else:
            xc, half = x.astype(float), 0.4
        ax.hlines(pv, xc - half, xc + half, colors="k", lw=2.5, label=PAPER_LABEL, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", lw=0.3, alpha=0.6)
    ax.set_axisbelow(True)


def plot_metric(res, paper, labels, metric, out_png, relative_to=None, log=False):
    d = res[res.metric == metric]
    if d.empty:
        print(f"no values for metric {metric}")
        return
    p = paper[paper.metric == metric] if len(paper) else paper
    if relative_to is not None:
        ref = d[d.experiment == relative_to].set_index(["dataset", "horizon"]).value
        d = d.assign(value=d.value.values / d.set_index(["dataset", "horizon"]).index.map(ref).values)
        if len(p):
            p = p.assign(value=p.value.values / p.set_index(["dataset", "horizon"]).index.map(ref).values)
        d, p = d.dropna(subset=["value"]), (p.dropna(subset=["value"]) if len(p) else p)   # no reference
    table = {(r.experiment, (r.dataset, r.horizon)): r.value for r in d.itertuples()}
    ptab = {(r.dataset, r.horizon): r.value for r in p.itertuples()} if len(p) else {}

    datasets = set(d.dataset)
    long_ds = [x for x in LONG_ORDER if x in datasets] + sorted(x for x in datasets
                                                                 if not is_short(x) and x not in LONG_ORDER)
    short_ds = [x for x in SHORT_ORDER if x in datasets] + sorted(x for x in datasets
                                                                  if is_short(x) and x not in SHORT_ORDER)
    panels = [(ds, sorted(d[d.dataset == ds].horizon.unique())) for ds in long_ds]
    if short_ds:
        panels.append(("short-term (nips)", None))
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.0 * nrow), squeeze=False)
    for ax, (name, hs) in zip(axs.flat, panels):
        if hs is None:
            keys = [(ds, d[d.dataset == ds].horizon.iloc[0]) for ds in short_ds]
            xl = [f"{ds.replace('_nips', '')}\n({h})" for ds, h in keys]
        else:
            keys = [(name, h) for h in hs]
            xl = [str(h) for h in hs]
        bar_panel(ax, table, labels, keys, xl, ptab, log)
        ax.set_title(name, fontsize=10)
        if relative_to is not None:
            ax.axhline(1.0, color="k", lw=0.8, ls="--")
        if hs is not None:
            ax.set_xlabel("prediction length", fontsize=8)
    for ax in axs.flat[len(panels):]:
        ax.axis("off")
    ylab = f"{metric} / {relative_to}" if relative_to else metric
    for row in axs:
        row[0].set_ylabel(ylab)
    handles, labs = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=len(labs), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"ProbTS test {ylab}" + ("  (< 1: better than the reference)" if relative_to else
                                         "  (lower is better)"), fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"saved {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exps_dir", default=str(EXPS_DIR))
    p.add_argument("--out_dir", default=str(Path(__file__).resolve().parent / "figures"))
    p.add_argument("--metrics", nargs="+", default=["CRPS", "NRMSE", "MASE"],
                   help="columns of horizons_results.csv without 'test_' (CRPS, ND, NRMSE, MSE, MASE, ...)")
    p.add_argument("--relative_to", default=EXPERIMENTS[0][0],
                   help="label of the reference experiment for the ratio figures ('' = no ratio figures)")
    p.add_argument("--log", action="store_true", help="log y axis on the absolute figures")
    p.add_argument("--gam_head", choices=["ridge", "dense", "best_val"], default="ridge",
                   help="GAM test metrics: ridge head (horizons_results.csv), Dense(1) head, or the "
                        "head with the lower validation --head_select_metric, per run")
    p.add_argument("--head_select_metric", default="val_CRPS",
                   help="validation metric for --gam_head best_val (lower = better)")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res, paper, labels = load_all(Path(args.exps_dir), args.gam_head, args.head_select_metric)
    if "head" in res:
        print("heads used:", res.drop_duplicates(["experiment", "dataset", "horizon"])
              .groupby(["experiment", "head"]).size().to_dict())
    if res.empty:
        raise SystemExit("no results found")
    pd.concat([res, paper], ignore_index=True).to_csv(out / "probts_results_long.csv", index=False)

    for metric in args.metrics:
        plot_metric(res, paper, labels, metric, out / f"probts_{metric}.png", log=args.log)
        if args.relative_to and args.relative_to in labels:
            plot_metric(res, paper, labels, metric, out / f"probts_{metric}_ratio.png",
                        relative_to=args.relative_to)

    # wide table of the first metric: rows dataset/horizon, columns experiments (+ paper)
    m0 = args.metrics[0]
    wide = pd.concat([res, paper])[lambda x: x.metric == m0].pivot_table(
        index=["dataset", "horizon"], columns="experiment", values="value")
    wide = wide[[c for c in labels + [PAPER_LABEL] if c in wide.columns]]
    wide.to_csv(out / f"probts_{m0}_table.csv")
    print(wide.round(4).to_string())


if __name__ == "__main__":
    main()