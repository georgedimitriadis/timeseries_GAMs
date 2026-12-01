"""Recompute Fig. 3 of Zhang & Gilpin 2025 from the raw forecasts in GilpinLab/dysts_data/benchmark_results.

Per system and initial condition: horizoned sMAPE(T) = sMAPE over steps 1..T (all channels), as utils.horizoned_smape;
VPT = first T with horizoned sMAPE > threshold (utils.vpt_smape), in Lyapunov times (30 points per Lyapunov time).
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

PTS_PER_LYAP = 30
CHRONOS = {"tiny": "Chronos-8M", "mini": "Chronos-20M", "small": "Chronos-46M", "base": "Chronos-200M",
           "large": "Chronos-710M"}
DARTS = ["LSTM", "Transformer", "NVAR", "TiDE", "NBEATS"]


def smape_cum(y, yhat, scale):
    """y, yhat: [N, T, D] -> [N, T] horizoned sMAPE (scale 200: 0-200, scale 100: 0-100)."""
    r = np.abs(y - yhat) / (np.abs(y) + np.abs(yhat) + 1e-10)          # [N, T, D]
    per_t = r.mean(-1)                                                   # equal channel counts per step
    return scale * np.cumsum(per_t, 1) / np.arange(1, r.shape[1] + 1)


def vpt(cum, thr):
    ex = cum > thr
    return np.where(ex.any(1), ex.argmax(1), cum.shape[1]) / PTS_PER_LYAP


def load(path):
    a = np.load(path, allow_pickle=True)
    if a.dtype == object:
        try:
            a = a.astype(float)
        except (TypeError, ValueError):
            return None
    return np.asarray(a, float)


def collect(pred_dir, truth_glob, model_files, scale, thr):
    curves, vpts = {}, []
    for tpath in sorted(glob.glob(os.path.join(pred_dir, truth_glob))):
        sysname = re.match(r"forecast_(.+?)_granularity", os.path.basename(tpath)).group(1)
        y = load(tpath)
        for label, fname in model_files(sysname):
            p = os.path.join(pred_dir, fname)
            if not os.path.exists(p):
                continue
            yh = load(p)
            if yh is None:
                continue
            if yh.ndim == 4:
                yh = yh[..., 0]                                        # Chronos: [N, T, D, 1 sample]
            n = yh.shape[0]                                            # some runs saved fewer ICs (first n)
            if yh.ndim != 3 or yh.shape[1:] != y.shape[1:] or n > y.shape[0]:
                print(f"skip {label} {sysname}: shape {yh.shape} vs {y.shape}")
                continue
            yt = y[:n]
            ok = np.isfinite(yh).all((1, 2))
            if not ok.any():
                continue
            c = smape_cum(yt[ok], yh[ok], scale)
            curves.setdefault(label, {})[sysname] = c.mean(0)
            v = vpt(c, thr)
            vpts.append(dict(model=label, system=sysname, n_ic=int(ok.sum()), vpt_mean=v.mean(),
                             vpt_median=np.median(v)))
    return curves, pd.DataFrame(vpts)


def summarise(curves, order):
    rows = []
    h = np.arange(1, 301) / PTS_PER_LYAP
    for m in order:
        if m not in curves:
            continue
        A = np.stack(list(curves[m].values()))
        mean = A.mean(0); sem = A.std(0, ddof=1) / np.sqrt(len(A)); med = np.median(A, 0)
        for i in range(A.shape[1]):
            rows.append((m, h[i], mean[i], sem[i], med[i], len(A)))
    return pd.DataFrame(rows, columns=["model", "horizon_lyap", "smape_mean", "smape_sem", "smape_median", "n_systems"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="dysts_data/benchmark_results")
    p.add_argument("--darts_dir", default="darts_benchmarks_univariate_granularity_30",
                   help="univariate (channel-independent) runs match the paper; multivariate: darts_benchmarks_granularity_30")
    p.add_argument("--scale", type=int, choices=[100, 200], default=200)
    p.add_argument("--vpt_threshold", type=float, default=30.0)
    p.add_argument("--out_dir", default="dysts_data/results/_2025_one_shot_paper_results")
    a = p.parse_args()

    zdir = os.path.join(a.root, "zero-shot", "chronos_benchmarks_context_512_granularity_30")
    tdir = os.path.join(a.root, "trained", a.darts_dir)
    c1, v1 = collect(zdir, "forecast_*_granularity30_true_chronos.npy",
                     lambda s: [(CHRONOS[k], f"forecast_{s}_{k}_granularity30.npy") for k in CHRONOS],
                     a.scale, a.vpt_threshold)
    c2, v2 = collect(tdir, "forecast_*_granularity_30_true_dysts.npy",
                     lambda s: [(m, f"forecast_{s}_{m}_granularity30.npy") for m in DARTS],
                     a.scale, a.vpt_threshold)
    os.makedirs(a.out_dir, exist_ok=True)
    summarise(c1, CHRONOS.values()).to_csv(os.path.join(a.out_dir, "fig3_left_from_forecasts.csv"), index=False)
    summarise(c2, DARTS).to_csv(os.path.join(a.out_dir, "fig3_right_from_forecasts.csv"), index=False)
    pd.concat([v1.assign(panel="left"), v2.assign(panel="right")]).to_csv(
        os.path.join(a.out_dir, "fig3_vpt_by_system_from_forecasts.csv"), index=False)
    for v in (v1, v2):
        print(v.groupby("model", sort=False).agg(n=("system", "size"),
              med_of_mean=("vpt_mean", "median"), med_of_median=("vpt_median", "median"),
              q1=("vpt_mean", lambda x: x.quantile(.25)), q3=("vpt_mean", lambda x: x.quantile(.75)),
              mn=("vpt_mean", "min"), mx=("vpt_mean", "max")).round(3).to_string())


if __name__ == "__main__":
    main()