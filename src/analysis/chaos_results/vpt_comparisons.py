"""Fig. 3 of Zhang & Gilpin 2025 (sMAPE vs Lyapunov time + VPT box plots), with the GAM added.

Paper data, default: recomputed from the raw forecasts in GilpinLab/dysts_data (compute_fig3_from_forecasts.py)
  fig3_left_from_forecasts.csv, fig3_right_from_forecasts.csv : model, horizon_lyap, smape_mean, smape_sem, ...
  fig3_vpt_by_system_from_forecasts.csv                       : panel, model, system, vpt_mean, vpt_median
Paper data, --digitised: read off the figure
  fig3_left.csv, fig3_right.csv : model, horizon_lyap, smape_mean, smape_lo, smape_hi, mean_source
  fig3_vpt.csv                  : panel, model, whisker_lo, q1, median, q3, whisker_hi
GAM data (from gam_smape_vs_lyapunov.py):
  gams_smape_vs_lyapunov.csv    : horizon_lyap, smape_mean, smape_sem, ...
  gams_vpt_by_system.csv        : system, usable, vpt_mean, vpt_median, ...
Outputs: <out>.png (curves with VPT insets) and <out>_vpt.png (VPT box plots only).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_DIR = "dysts_data/results/_2025_one_shot_paper_results"
GAM_DIR = "src/exps/2026_11_dysts_gams_ar2_3lags"
CHAOS_RESULTS_DIR = 'src/analysis/chaos_results'
COLORS = ["#5F98FF", "#BA81EC", "#35AD99", "#EAAE1B", "#FF6347"]   # paper colours, model order
GAM_COLOR = "k"
TITLES = {"left": "Chronos (zero-shot)", "right": "Trained models"}
SHORT = {"Chronos-8M": "8M", "Chronos-20M": "20M", "Chronos-46M": "46M", "Chronos-200M": "200M",
         "Chronos-710M": "710M", "Transformer": "Transf."}
VPT_FLOOR = 1e-2      # VPT = 0 (first step already above threshold) is drawn at this value on the log axis


def load_gam_curve(path):
    g = pd.read_csv(path)
    m = g["smape_mean"].to_numpy()
    if "smape_sem" in g:
        lo, hi = m - g["smape_sem"].to_numpy(), m + g["smape_sem"].to_numpy()
    else:
        lo, hi = g["lo"].to_numpy(), g["hi"].to_numpy()
    return g["horizon_lyap"].to_numpy(), m, lo, hi


def box_stats(x, whis, label):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    if whis == "range":
        lo, hi = x.min(), x.max()
    elif whis == "p5-95":
        lo, hi = np.percentile(x, [5, 95])
    else:
        iqr = q3 - q1
        lo = x[x >= q1 - 1.5 * iqr].min(); hi = x[x <= q3 + 1.5 * iqr].max()
    print(f"{label:13s} n={len(x):3d}  VPT=0: {int((x <= 0).sum()):2d}  whisker {lo:.3f}  q1 {q1:.3f}  "
          f"median {med:.3f}  q3 {q3:.3f}  whisker {hi:.3f}  mean {x.mean():.3f}")
    return dict(label=SHORT.get(label, label), whislo=max(lo, VPT_FLOOR), q1=max(q1, VPT_FLOOR),
                med=max(med, VPT_FLOOR), q3=max(q3, VPT_FLOOR), whishi=max(hi, VPT_FLOOR), fliers=[])


def gam_box_stats(path, stat, whis, label):
    v = pd.read_csv(path)
    if "usable" in v:
        v = v[v["usable"].astype(bool)]
    return box_stats(v[f"vpt_{stat}"], whis, label)


def paper_box_stats_from_systems(v, panel, stat, whis):
    d = v[v.panel == panel]
    return [box_stats(g[f"vpt_{stat}"], whis, m) for m, g in d.groupby("model", sort=False)]


def paper_box_stats(vpt, panel):
    d = vpt[vpt.panel == panel]
    return [dict(label=SHORT.get(r.model, r.model), whislo=r.whisker_lo, q1=r.q1, med=r.median, q3=r.q3,
                 whishi=r.whisker_hi, fliers=[]) for r in d.itertuples()]


def draw_boxes(ax, stats, colors, fontsize):
    bp = ax.bxp(stats, showfliers=False, patch_artist=True, widths=0.6,
                medianprops=dict(color="w", lw=1.5), whiskerprops=dict(lw=1.5), capprops=dict(lw=1.5))
    for i, c in enumerate(colors):
        bp["boxes"][i].set(facecolor=c, edgecolor=c)
        for art in bp["whiskers"][2 * i:2 * i + 2] + bp["caps"][2 * i:2 * i + 2]:
            art.set_color(c)
    ax.set_yscale("log")
    ax.set_ylim(VPT_FLOOR, 12)
    ax.tick_params(labelsize=fontsize)
    ax.tick_params(axis="x", rotation=45)


def draw_curves(ax, df, gam, gam_label):
    for (name, d), c in zip(df.groupby("model", sort=False), COLORS):
        ax.plot(d.horizon_lyap, d.smape_mean, color=c, lw=1.6, label=name)
        lo, hi = ((d.smape_mean - d.smape_sem, d.smape_mean + d.smape_sem) if "smape_sem" in d
                  else (d.smape_lo, d.smape_hi))
        ax.fill_between(d.horizon_lyap, lo, hi, color=c, alpha=0.25, lw=0)
    x, m, lo, hi = gam
    ok = (x >= 1 / 30) & (x <= 10) & np.isfinite(m)
    ax.plot(x[ok], m[ok], color=GAM_COLOR, lw=1.8, ls="--", label=gam_label)
    ax.fill_between(x[ok], lo[ok], hi[ok], color=GAM_COLOR, alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlim(1 / 30, 10)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Forecast Horizon (Lyapunov time)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--paper_dir", default=PAPER_DIR)
    p.add_argument("--digitised", action="store_true",
                   help="use the values read off the figure instead of those recomputed from the forecasts")
    p.add_argument("--left_csv", default=None)
    p.add_argument("--right_csv", default=None)
    p.add_argument("--vpt_csv", default=None)
    p.add_argument("--gam_csv", default=os.path.join(GAM_DIR, "gams_smape_vs_lyapunov.csv"))
    p.add_argument("--gam_vpt_csv", default=os.path.join(GAM_DIR, "gams_vpt_by_system.csv"))
    p.add_argument("--vpt_stat", choices=["mean", "median"], default="mean",
                   help="per-system VPT over the initial conditions (paper: mean)")
    p.add_argument("--whis", choices=["p5-95", "range", "1.5iqr"], default="p5-95",
                   help="whiskers for all boxes; the paper's whisker rule is not stated")
    p.add_argument("--gam_label", default="GAM")
    p.add_argument("--out", default=os.path.join(CHAOS_RESULTS_DIR, "fig3_with_gam.pdf"))
    args = p.parse_args()
    sfx = "" if args.digitised else "_from_forecasts"
    left_csv = args.left_csv or os.path.join(args.paper_dir, f"fig3_left{sfx}.csv")
    right_csv = args.right_csv or os.path.join(args.paper_dir, f"fig3_right{sfx}.csv")
    vpt_csv = args.vpt_csv or os.path.join(
        args.paper_dir, "fig3_vpt.csv" if args.digitised else "fig3_vpt_by_system_from_forecasts.csv")

    gam = load_gam_curve(args.gam_csv)
    vpt = pd.read_csv(vpt_csv)
    gbox = gam_box_stats(args.gam_vpt_csv, args.vpt_stat, args.whis, args.gam_label)
    boxes = {panel: (paper_box_stats(vpt, panel) if args.digitised
                     else paper_box_stats_from_systems(vpt, panel, args.vpt_stat, args.whis))
             for panel in ("left", "right")}

    # curves with VPT insets
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, panel, csv in zip(axs, ["left", "right"], [left_csv, right_csv]):
        draw_curves(ax, pd.read_csv(csv), gam, args.gam_label)
        ax.set_title(TITLES[panel], fontsize=10)
        ins = ax.inset_axes([0.62, 0.09, 0.36, 0.27])
        draw_boxes(ins, boxes[panel] + [gbox], COLORS + [GAM_COLOR], 6)
        ins.set_title("VPT", fontsize=7)
    axs[0].set_ylabel("Error (sMAPE)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)

    # VPT box plots only
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, panel in zip(axs, ["left", "right"]):
        draw_boxes(ax, boxes[panel] + [gbox], COLORS + [GAM_COLOR], 9)
        ax.set_title(TITLES[panel], fontsize=10)
    axs[0].set_ylabel("VPT (Lyapunov times)")
    fig.tight_layout()
    out_vpt = os.path.splitext(args.out)[0] + "_vpt.pdf"
    fig.savefig(out_vpt, dpi=200)
    print(args.out, out_vpt)


if __name__ == "__main__":
    main()