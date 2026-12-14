"""
Step 1 (dlinear_vs_gams) — build the datasets of the DLinear vs GAM model-selection experiment.

Question: on a dataset of unknown type (chaotic or not), does comparing DLinear (autoregressive,
no teacher forcing) and the GAM (autoregressive, no teacher forcing) on validation predict which
of the two is better on test?

Every series is written in the ProbTS custom long-term format, so the existing pipelines run on
it unchanged: ProbTS + src/our_models/dlinear_autoreg (DLinear) and src/run_gams_on_probts.py
(GAM, channel-independent and cross-channel).

    20 series, same form for all:
        10 ProbTS datasets   last N points of the raw data, all channels      chaotic = false
        10 dysts systems     own trajectory of N points (pts_per_period),     chaotic = true
                             seeded random initial condition, transient dropped
    CSV  <out_dir>/<name>.csv      columns: date, <channel 0>, <channel 1>, ...
         date: synthetic, weekly from 2000-01-01 (freq "W": ProbTS lags [1], so
         history_length = context_length + 1)
    JSON <out_dir>/<name>.json     name, source, original name, chaotic, n_channels, n_points, freq,
                                   split ratios, data_path, cross_channel (n_channels <= max_cross_channels),
                                   and for dysts: pts_per_period, transient, initial condition, seed
    CSV  <out_dir>/index.csv       one row per series (the json fields)

    ProbTS reads a series with (data_manager.init_args):
        dataset: <name>   path: <datasets dir>   data_path: <subdir>/<name>.csv   freq: W
        train_ratio: 0.6  test_ratio: 0.2        (val = 0.2; same rule for every series)

Run from the repo root (ptsbenchmark/ on PYTHONPATH for the ProbTS dataset paths and --check):
    PYTHONPATH=.:src:ptsbenchmark python src/our_models/dlinear_vs_gams/make_datasets.py --check
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import dysts.flows
import numpy as np
import pandas as pd
from gluonts.dataset.multivariate_grouper import MultivariateGrouper
from gluonts.dataset.repository import datasets as gluonts_datasets

from probts.data.data_manager import DataManager
from probts.data.data_utils.get_datasets import get_dataset_info
from our_models.gam_autoreg.for_dysts.dysts_data import load_lyapunov

REPO_DIR = Path(__file__).resolve().parents[3]
DATASETS_DIR = REPO_DIR / "ptsbenchmark/datasets"
SUBDIR = "dlinear_vs_gams"
DYSTS_LIST = REPO_DIR / "dysts_data/dysts_data/data/lyapunov_exponents_qr.txt"   # names + largest LE

PROBTS_LONG = ["etth1", "etth2", "ettm1", "ettm2", "exchange_ltsf", "weather_ltsf",
               "electricity_ltsf", "traffic_ltsf"]
PROBTS_SHORT = ["solar_nips", "exchange_rate_nips"]          # GluonTS multivariate datasets
FREQ = "W"


# ----------------------------------------------------------------------
# ProbTS series
# ----------------------------------------------------------------------
def probts_long(name: str, datasets_dir: Path):
    """Raw long-term dataset (the csv ProbTS reads) -> (values [T, C], channel names)."""
    data_path, _ = get_dataset_info(name)
    df = pd.read_csv(datasets_dir / data_path)
    return df.drop(columns=["date"]).to_numpy(np.float32), list(df.columns.drop("date"))


def probts_short(name: str, datasets_dir: Path):
    """GluonTS multivariate dataset -> (values [T, C], channel names): the longest (last) test series,
    grouped as ProbTS does (MultivariateGrouper with num_test_dates)."""
    ds = gluonts_datasets.get_dataset(name, path=datasets_dir, regenerate=False)
    C = int(ds.metadata.feat_static_cat[0].cardinality)
    n_dates = int(len(ds.test) / len(ds.train))
    test = MultivariateGrouper(num_test_dates=n_dates, max_target_dim=C)(ds.test)
    arr = np.asarray(test[-1]["target"], dtype=np.float32).T                  # [T, C]
    return arr, [f"c{i}" for i in range(C)]


# ----------------------------------------------------------------------
# dysts series
# ----------------------------------------------------------------------
def dysts_names(path: Path) -> dict:
    """{system: largest Lyapunov exponent} for the systems with a positive exponent (chaotic),
    from the dysts Lyapunov exponent file ('Name: value' lines)."""
    return {k: v for k, v in sorted(load_lyapunov(path).items()) if np.isfinite(v) and v > 0}


def dysts_trajectory(name: str, n: int, transient: int, pts_per_period: int,
                     rng: np.random.Generator, ic_scale: float):
    """Trajectory of n points after `transient` points, from the default initial condition
    perturbed by ic_scale * |ic| * N(0, 1). Returns (values [n, D], initial condition) or
    None if the system is not available or the trajectory is not usable."""
    cls = getattr(dysts.flows, name, None)
    if cls is None:
        return None
    eq = cls()
    ic0 = np.asarray(eq.ic, dtype=np.float64)
    ic = ic0 + ic_scale * np.abs(ic0).mean() * rng.standard_normal(ic0.shape)
    eq.ic = ic
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            x = eq.make_trajectory(transient + n, pts_per_period=pts_per_period, resample=True)
        except Exception:
            return None
    if x is None:
        return None
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    x = x[transient:]
    if x.shape[0] != n or not np.isfinite(x).all() or (x.std(axis=0) < 1e-8).any():
        return None
    return x.astype(np.float32), ic


# ----------------------------------------------------------------------
# Writing / checking
# ----------------------------------------------------------------------
def write_series(values: np.ndarray, columns, meta: dict, out_dir: Path):
    """values [N, C] -> <name>.csv (date + channels) and <name>.json."""
    n = values.shape[0]
    df = pd.DataFrame(values, columns=[str(c) for c in columns])
    df.insert(0, "date", pd.date_range("2000-01-01", periods=n, freq=FREQ))
    df.to_csv(out_dir / f"{meta['name']}.csv", index=False)
    with open(out_dir / f"{meta['name']}.json", "w") as f:
        json.dump(meta, f, indent=2)


def check_series(meta: dict, datasets_dir: Path, context_length: int, prediction_length: int):
    """Load one series with the ProbTS DataManager as the runs will (standard scaler, split_val)."""
    dm = DataManager(dataset=meta["name"], path=str(datasets_dir), data_path=meta["data_path"],
                     freq=meta["freq"], context_length=context_length,
                     prediction_length=prediction_length, split_val=True, scaler="standard",
                     train_ratio=meta["train_ratio"], test_ratio=meta["test_ratio"])
    return {"target_dim": int(dm.target_dim), "history_length": int(dm.history_length),
            "border_end": [int(b) for b in dm.border_end]}


def main():
    p = argparse.ArgumentParser(description="Build the dlinear_vs_gams datasets.")
    p.add_argument("--datasets_dir", default=str(DATASETS_DIR), help="ProbTS datasets folder (path)")
    p.add_argument("--subdir", default=SUBDIR, help="output folder inside datasets_dir")
    p.add_argument("--n_points", type=int, default=6000)
    p.add_argument("--train_ratio", type=float, default=0.6)
    p.add_argument("--test_ratio", type=float, default=0.2)
    p.add_argument("--probts", nargs="+", default=PROBTS_LONG + PROBTS_SHORT)
    p.add_argument("--n_dysts", type=int, default=10)
    p.add_argument("--dysts", nargs="*", default=None, help="dysts systems (default: random, seeded)")
    p.add_argument("--dysts_list", default=str(DYSTS_LIST))
    p.add_argument("--pts_per_period", type=int, default=100)
    p.add_argument("--transient", type=int, default=1000, help="points dropped at the start")
    p.add_argument("--ic_scale", type=float, default=0.1, help="relative perturbation of the initial condition")
    p.add_argument("--max_cross_channels", type=int, default=10,
                   help="series with at most this many channels also get the cross-channel GAM")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true",
                   help="load every series with the ProbTS DataManager (context 96, prediction 720)")
    args = p.parse_args()

    datasets_dir = Path(args.datasets_dir)
    out_dir = datasets_dir / args.subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    n = args.n_points
    common = {"freq": FREQ, "n_points": n, "train_ratio": args.train_ratio, "test_ratio": args.test_ratio}
    rows = []

    # 1. ProbTS: last n points
    for name in args.probts:
        values, cols = (probts_short if name in PROBTS_SHORT else probts_long)(name, datasets_dir)
        if values.shape[0] < n:
            print(f"skip {name}: {values.shape[0]} points < {n}")
            continue
        n_orig = int(values.shape[0])
        values = values[-n:]
        meta = {"name": f"dvg_probts_{name}", "source": "probts", "original": name, "chaotic": False,
                "n_channels": int(values.shape[1]), "original_points": n_orig,
                "data_path": f"{args.subdir}/dvg_probts_{name}.csv", **common,
                "cross_channel": bool(values.shape[1] <= args.max_cross_channels),
                "missing_values": int(np.isnan(values).sum())}
        write_series(values, cols, meta, out_dir)
        rows.append(meta)
        print(f"{meta['name']}: C={meta['n_channels']} missing={meta['missing_values']}", flush=True)

    # 2. dysts: own trajectories, systems drawn at random (seeded) until n_dysts are usable
    rng = np.random.default_rng(args.seed)
    lyap = dysts_names(Path(args.dysts_list))
    candidates = args.dysts if args.dysts else [str(s) for s in rng.permutation(list(lyap))]
    n_done = 0
    for name in candidates:
        if n_done >= (len(candidates) if args.dysts else args.n_dysts):
            break
        out = dysts_trajectory(name, n, args.transient, args.pts_per_period, rng, args.ic_scale)
        if out is None:
            print(f"skip dysts {name}: not available or trajectory not usable", flush=True)
            continue
        values, ic = out
        meta = {"name": f"dvg_dysts_{name}", "source": "dysts", "original": name, "chaotic": True,
                "n_channels": int(values.shape[1]), "data_path": f"{args.subdir}/dvg_dysts_{name}.csv",
                **common, "cross_channel": bool(values.shape[1] <= args.max_cross_channels),
                "missing_values": 0, "pts_per_period": args.pts_per_period,
                "transient": args.transient, "ic_scale": args.ic_scale,
                "initial_condition": [float(v) for v in ic], "seed": args.seed,
                "lyapunov_max": lyap.get(name)}
        write_series(values, [f"x{i}" for i in range(values.shape[1])], meta, out_dir)
        rows.append(meta)
        n_done += 1
        print(f"{meta['name']}: C={meta['n_channels']}", flush=True)

    index = pd.DataFrame([{k: v for k, v in r.items() if k != "initial_condition"} for r in rows])
    index.to_csv(out_dir / "index.csv", index=False)
    print(f"\n{len(rows)} series -> {out_dir}")
    print(index[["name", "source", "chaotic", "n_channels", "cross_channel"]].to_string(index=False))

    # 3. optional: load every series as the runs will
    if args.check:
        for meta in rows:
            try:
                info = check_series(meta, datasets_dir, context_length=96, prediction_length=720)
                print(f"check {meta['name']}: OK {info}", flush=True)
            except Exception as e:
                print(f"check {meta['name']}: FAILED {e!r}", flush=True)


if __name__ == "__main__":
    main()