"""
sMAPE of the trained dysts GAMs against forecast horizon in Lyapunov times, averaged over systems
and 20 initial conditions per system: the GAM counterpart of Fig. 3 (right panel) of
Zhang & Gilpin, "Zero-shot forecasting of chaotic systems", ICLR 2025.

Paper setup (Sec. 4 and B.2) and what is done here
-------------------------------------------------
  * error curve: sMAPE(x, x_hat) = 2 * 100 / T * sum_{t=1..T} |x_t - x_hat_t| / (|x_t| + |x_hat_t|)
    (0-200 scale) for forecast horizons T = 1, 2, ...; the error at horizon T is the sMAPE over the
    first T forecast steps. Here: averaged over the D coordinates at each step (the paper forecasts
    each coordinate separately and averages).
  * horizon in Lyapunov times: lambda_max * t. A paper step is 1/30 Lyapunov time, so its 300
    steps are 10 Lyapunov times for every system. A GAM step is the step it was trained on (the
    data-file dt, 1/100 of a period), i.e. lambda_max * dt Lyapunov times, which differs between
    systems. Each GAM therefore keeps predicting, one step at a time, for
    ceil(max_lyap / (lambda_max * dt)) steps (37 to 18,300 steps for 10 Lyapunov times; --max_steps
    only caps run time). To average over systems, each system's curve (computed at every one of its
    steps) is read off at a common grid of 1/30, 2/30, ..., max_lyap Lyapunov times (linear
    interpolation between its steps; NaN before its first step).
  * VPT (Eq. 1): first time at which the pointwise sMAPE (0-200) of one step exceeds eps = 30; in
    Lyapunov times. If it never exceeds within the forecast, the VPT is censored at the forecast end.
  * 20 initial conditions per system on the attractor: one long trajectory is integrated (scipy
    DOP853 on the dysts right-hand side, at the data-file dt) from the stored test-file point
    values[1000]; 20 forecast starts are drawn along it, separated by random gaps of
    --gap_min..2*--gap_min steps. Each forecast gets the max_lag points before its start as
    context and is compared with the integrated trajectory after it.
  * Not reproduced: the paper trains a separate model per initial condition on that trajectory's
    first 512 points; here one GAM per system (trained on the test-file trajectory) forecasts
    from all 20 starts.

Per-system check: the integration from values[1000] is compared with the stored values[1000:1200];
truth_agreement_steps = steps with relative error <= 1e-2. Systems below --min_agree are kept in the
per-system file but left out of the averages (dysts parameters differ from the data generation).

Per system   -> <root_dir>/<system>/gams_lyap_curve.npz
                (grid, cum_smape[n_ic, n_grid], point_smape[n_ic, n_grid], vpt[n_ic], vpt_censored,
                 lambda_max, dt, steps, truth_agreement_steps)
Aggregate    -> <out_dir>/gams_smape_vs_lyapunov.csv  grid; mean / sem / median over systems
                                                      (each system = mean of its 20 ICs); n_systems
                <out_dir>/gams_vpt_by_system.csv      VPT mean / median per system
                <out_dir>/gams_smape_vs_lyapunov.png  curve with standard-error band, VPT inset

Usage (from the repo root; repo root, src/, ptsbenchmark/ on PYTHONPATH):
    python src/analysis/chaos_results/gam_smape_vs_lyapunov.py                       # all systems
    python src/analysis/chaos_results/gam_smape_vs_lyapunov.py --systems Lorenz Rossler
    python src/analysis/chaos_results/gam_smape_vs_lyapunov.py --aggregate_only      # re-plot
Systems already done (gams_lyap_curve.npz present) are skipped unless --overwrite.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import argparse
import pickle
import time
import warnings
from pathlib import Path

import dysts.flows
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from our_models.gam_autoreg.for_dysts.dysts_data import data_path, load_gz_json, load_lyapunov, split_point_of
from our_models.gam_autoreg.for_dysts.dysts_gam_model import DystsGAM

REPO_DIR = Path(__file__).resolve().parents[3]
DYSTS_DATA = REPO_DIR / "dysts_data/dysts_data/data"
RESULT_FILE = "gams_lyap_curve.npz"
AGREE_TOL = 1e-2
EPS = 1e-10

# true trajectory cannot be continued from a stored point (see run_dysts_paper_horizon_all_systems.sh)
SKIP_SYSTEMS = {
    "ArnoldBeltramiChildress", "ArnoldWeb", "BickleyJet", "BlinkingRotlet", "CircadianRhythm",
    "DoubleGyre", "DoublePendulum", "Duffing", "FluidTrampoline", "ForcedBrusselator",
    "ForcedFitzHughNagumo", "ForcedVanDerPol", "LidDrivenCavityFlow", "OscillatingFlow",
    "StickSlipOscillator", "SwingingAtwood", "TurchinHanski",
    "IkedaDelay", "MackeyGlass", "ScrollDelay", "SprottDelay", "VossDelay",
}


def parse_args():
    p = argparse.ArgumentParser(description="GAM sMAPE vs forecast horizon in Lyapunov times.")
    p.add_argument("--root_dir", default=str(REPO_DIR / "src/exps/2026_11_dysts_gams_ar2_3lags"),
                   help="folder with <system>/gam_state.pkl")
    p.add_argument("--out_dir", default=None, help="aggregate outputs (default: root_dir)")
    p.add_argument("--systems", nargs="*", default=None,
                   help="default: every sub-folder with gam_state.pkl, minus the skip list")
    p.add_argument("--data_dir", default=str(DYSTS_DATA))
    p.add_argument("--data_file", default="test", help="trajectory the GAMs were fitted on")
    p.add_argument("--lyapunov_file", default=str(DYSTS_DATA / "lyapunov_exponents_qr.txt"))
    p.add_argument("--n_ics", type=int, default=20, help="initial conditions per system (paper: 20)")
    p.add_argument("--max_lyap", type=float, default=10.0, help="horizon in Lyapunov times (paper: 10)")
    p.add_argument("--pts_per_lyap", type=int, default=30, help="grid points per Lyapunov time (paper: 30)")
    p.add_argument("--max_steps", type=int, default=20000, help="cap on forecast steps per system")
    p.add_argument("--gap_min", type=int, default=300, help="min steps between forecast starts")
    p.add_argument("--vpt_eps", type=float, default=30.0, help="VPT threshold, sMAPE 0-200")
    p.add_argument("--min_agree", type=int, default=150, help="min truth_agreement_steps of 200")
    p.add_argument("--rtol", type=float, default=1e-10)
    p.add_argument("--use_ridge", choices=["auto", "true", "false"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--aggregate_only", action="store_true")
    return p.parse_args()


# ----------------------------------------------------------------------
# Per system
# ----------------------------------------------------------------------
def integrate(system: str, x0: np.ndarray, n: int, dt: float, rtol: float) -> np.ndarray:
    """n points from x0 at times 0, dt, ..., (n-1) dt (dysts right-hand side, scipy DOP853)."""
    eq = getattr(dysts.flows, system)()
    t = np.arange(n) * dt
    sol = solve_ivp(lambda tt, x: np.asarray(eq.rhs(x, tt), dtype=float), (0.0, t[-1]),
                    np.asarray(x0, dtype=float), t_eval=t, method="DOP853", rtol=rtol, atol=rtol)
    if sol.y.shape[1] < n:
        raise RuntimeError(f"integration stopped after {sol.y.shape[1]} of {n} points ({sol.message})")
    return sol.y.T


def agreement_steps(a: np.ndarray, b: np.ndarray, tol: float = AGREE_TOL) -> int:
    rel = np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-12)
    bad = np.nonzero(rel > tol)[0]
    return int(bad[0]) if bad.size else len(rel)


def pointwise_smape(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """[N, H, D] -> [N, H]: 200 * mean_d |x - x_hat| / (|x| + |x_hat|) per step."""
    return 200.0 * np.mean(np.abs(truth - pred) / (np.abs(truth) + np.abs(pred) + EPS), axis=-1)


def to_grid(values: np.ndarray, step_lyap: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """[N, H] at Lyapunov times step_lyap [H] -> [N, len(grid)]; NaN outside the forecast."""
    out = np.full((values.shape[0], grid.size), np.nan)
    inside = (grid >= step_lyap[0]) & (grid <= step_lyap[-1])
    for i in range(values.shape[0]):
        out[i, inside] = np.interp(grid[inside], step_lyap, values[i])
    return out


def run_system(system: str, args, grid: np.ndarray, lyap: dict, rng: np.random.Generator) -> dict:
    run_dir = Path(args.root_dir) / system
    with open(run_dir / "gam_state.pkl", "rb") as f:
        model = DystsGAM.from_state_dict(pickle.load(f))
    sys_data = load_gz_json(data_path(args.data_dir, args.data_file))[system]
    values = np.asarray(sys_data["values"], dtype=float)
    dt, lam = float(sys_data["dt"]), lyap.get(system)
    if lam is None or not np.isfinite(lam) or lam <= 0:
        raise ValueError(f"lambda_max = {lam}: no Lyapunov time")
    split, L = split_point_of(len(values)), model.max_lag

    # forecast length: max_lyap Lyapunov times, capped
    H = int(min(np.ceil(args.max_lyap / (lam * dt)), args.max_steps))
    # forecast starts along one long trajectory from values[split]
    gaps = rng.integers(args.gap_min, 2 * args.gap_min + 1, size=args.n_ics)
    starts = L + np.cumsum(gaps) - gaps[0]                       # first start at L
    traj = integrate(system, values[split], int(starts[-1] + H), dt, args.rtol)
    n_check = min(200, len(values) - split, len(traj))
    agree = agreement_steps(traj[:n_check], values[split:split + n_check])

    past = np.stack([traj[s - L:s] for s in starts]).astype(np.float32)     # [N, L, D]
    truth = np.stack([traj[s:s + H] for s in starts])                       # [N, H, D]
    use_ridge = None if args.use_ridge == "auto" else args.use_ridge == "true"
    pred = np.asarray(model.forecast(past, H, use_ridge=use_ridge), dtype=float)

    point = pointwise_smape(truth, pred)                                    # [N, H]
    cum = np.cumsum(point, axis=1) / np.arange(1, H + 1)                    # sMAPE over steps 1..T
    step_lyap = np.arange(1, H + 1) * dt * lam                              # horizon of step k
    exceed = point >= args.vpt_eps
    first = np.where(exceed.any(axis=1), exceed.argmax(axis=1), H)          # valid steps
    return {
        "grid": grid, "cum_smape": to_grid(cum, step_lyap, grid),
        "point_smape": to_grid(point, step_lyap, grid),
        "vpt": first * dt * lam, "vpt_censored": ~exceed.any(axis=1),
        "finite": np.isfinite(pred).all(axis=(1, 2)), "starts": starts,
        "lambda_max": lam, "dt": dt, "steps": H, "horizon_lyap": H * dt * lam,
        "truth_agreement_steps": agree, "truth_check_steps": n_check,
    }


# ----------------------------------------------------------------------
# Aggregate over systems
# ----------------------------------------------------------------------
def vpt_cumulative(grid, cum, eps):
    """VPT per IC as in the paper: grid[j] = (j+1)/pts; first j with cum > eps -> j/pts; none -> grid[-1]."""
    dg = grid[1] - grid[0]
    ex = np.nan_to_num(cum, nan=-np.inf) > eps
    return np.where(ex.any(axis=1), ex.argmax(axis=1) * dg, grid[-1])


def aggregate(root: Path, out_dir: Path, systems: list, min_agree: int, vpt_eps: float):
    per_sys, rows = {}, []
    for s in systems:
        p = root / s / RESULT_FILE
        if not p.exists():
            continue
        r = dict(np.load(p))
        usable = int(r["truth_agreement_steps"]) >= min_agree and bool(r["finite"].all())
        vc = vpt_cumulative(r["grid"], r["cum_smape"], vpt_eps)
        rows.append({"system": s, "usable": usable, "lambda_max": float(r["lambda_max"]),
                     "steps": int(r["steps"]), "horizon_lyap": float(r["horizon_lyap"]),
                     "truth_agreement_steps": int(r["truth_agreement_steps"]),
                     # paper (dysts_data scripts/utils.py vpt_smape): first horizon where the
                     # cumulative sMAPE over steps 1..T exceeds vpt_eps; mean over ICs per system
                     "vpt_mean": float(np.mean(vc)), "vpt_median": float(np.median(vc)),
                     "vpt_point_mean": float(np.mean(r["vpt"])), "vpt_point_median": float(np.median(r["vpt"])),
                     "vpt_censored_frac": float(np.mean(r["vpt_censored"]))})
        if usable:
            per_sys[s] = r
    if not per_sys:
        print("no usable systems with results")
        return
    grid = next(iter(per_sys.values()))["grid"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # all-NaN columns
        sys_curves = np.stack([np.nanmean(r["cum_smape"], axis=0) for r in per_sys.values()])
        n = np.sum(np.isfinite(sys_curves), axis=0)
        mean = np.nanmean(sys_curves, axis=0)
        sem = np.nanstd(sys_curves, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
        median = np.nanmedian(sys_curves, axis=0)
    curve = pd.DataFrame({"horizon_lyap": grid, "smape_mean": mean, "smape_sem": sem,
                          "smape_median": median, "n_systems": n})
    vpt = pd.DataFrame(rows).set_index("system")
    out_dir.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out_dir / "gams_smape_vs_lyapunov.csv", index=False)
    vpt.to_csv(out_dir / "gams_vpt_by_system.csv")

    u = vpt[vpt.usable]
    vpt_mean, vpt_sem = u.vpt_mean.mean(), u.vpt_mean.std(ddof=1) / np.sqrt(len(u))
    fig, ax = plt.subplots(figsize=(5, 4))
    ok = n > 0
    ax.plot(grid[ok], mean[ok], color="C0", label=f"GAM (mean over {len(per_sys)} systems)")
    ax.fill_between(grid[ok], (mean - sem)[ok], (mean + sem)[ok], color="C0", alpha=0.25)
    ax.set_xlabel("Forecast Horizon (Lyapunov time)")
    ax.set_ylabel("Error (sMAPE)")
    ax.set_xscale("log")                     # log x axis: limits must be > 0
    ax.set_xlim(grid[0], grid[-1])           # 1/pts_per_lyap .. max_lyap Lyapunov times
    ax.legend(loc="upper left", frameon=False)
    ins = ax.inset_axes([0.68, 0.1, 0.25, 0.3])
    ins.bar([0], [vpt_mean], yerr=[vpt_sem], color="C0", width=0.6)
    ins.set_xticks([0], ["GAM"])
    ins.set_title(f"VPT (eps={vpt_eps:g})", fontsize=8)
    ins.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "gams_smape_vs_lyapunov.png", dpi=200)
    print(f"{len(per_sys)} usable systems of {len(rows)} with results "
          f"(not usable: {list(vpt[~vpt.usable].index) or 'none'})")
    for T in (1, 2, 5, 10):
        i = int(np.argmin(np.abs(grid - T)))
        print(f"  sMAPE at {grid[i]:.2f} Lyapunov times: mean {mean[i]:.1f} +/- {sem[i]:.1f} "
              f"(median {median[i]:.1f}, n={n[i]})")
    print(f"  VPT (eps={vpt_eps:g}): mean of system means {vpt_mean:.2f} +/- {vpt_sem:.2f} Lyapunov times; "
          f"median of system means {u.vpt_mean.median():.2f} (cumulative sMAPE > eps, as in the paper); "
          f"pointwise version: median {u.vpt_point_mean.median():.2f}")
    print(f"-> {out_dir}/gams_smape_vs_lyapunov.{{csv,png}}, gams_vpt_by_system.csv")


def main():
    args = parse_args()
    root = Path(args.root_dir)
    out_dir = Path(args.out_dir or root)
    if args.systems:
        systems = list(args.systems)
    else:
        systems = sorted(p.parent.name for p in root.glob("*/gam_state.pkl"))
    skipped = [s for s in systems if s in SKIP_SYSTEMS]
    systems = [s for s in systems if s not in SKIP_SYSTEMS]
    if skipped:
        print(f"skipped (post-processed / delay): {skipped}")
    grid = np.arange(1, int(round(args.max_lyap * args.pts_per_lyap)) + 1) / args.pts_per_lyap

    if not args.aggregate_only:
        lyap = load_lyapunov(args.lyapunov_file)
        for k, s in enumerate(systems):
            out = root / s / RESULT_FILE
            if out.exists() and not args.overwrite:
                continue
            t0 = time.time()
            rng = np.random.default_rng([args.seed, k])
            try:
                r = run_system(s, args, grid, lyap, rng)
            except Exception as e:                                          # keep going
                print(f"[{s}] FAILED: {e!r}", flush=True)
                continue
            np.savez(out, **r)
            print(f"[{s}] {r['steps']} steps = {r['horizon_lyap']:.2f} Lyapunov times, "
                  f"truth agreement {r['truth_agreement_steps']}/{r['truth_check_steps']}, "
                  f"VPT mean {np.mean(r['vpt']):.2f}, {time.time() - t0:.0f}s", flush=True)

    aggregate(root, out_dir, systems, args.min_agree, args.vpt_eps)


if __name__ == "__main__":
    main()