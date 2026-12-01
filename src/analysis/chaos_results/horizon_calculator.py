"""
Valid forecast horizon of a trained dysts GAM, computed as in Gilpin, Phys. Rev. Research 2023
(arXiv 2303.08011, Appendix A): the latest forecast time t at which the running-average sMAPE
(0-200 scale) over forecast steps 1..t is below 50, in Lyapunov times (lambda_max * t).

    1. model     : DystsGAM.from_state_dict(<run_dir>/gam_state.pkl)  (saved by run_gams_on_dysts.py)
    2. history   : data-file values[:split]  (split = int(5/6 * 1200) = 1000, as the benchmark)
    3. truth     : the data file has values only up to 1200 (200 forecast steps). The paper
                   evaluates forecasts up to 50 periods. The true continuation is integrated
                   with dysts from values[split] (n_periods * pts_per_period steps, resampled
                   at pts_per_period points per period, as the benchmark data).
                   Check: the first steps of the integrated truth are compared with the stored
                   values[split:]; `truth_agreement_steps` = number of steps before the relative
                   error exceeds 1e-3. Small values mean the integration does not reproduce the
                   data (other dt, postprocessed or delay system) and the result is not usable.
    4. forecast  : model.forecast(history[-max_lag:], H) free-running (ridge heads if fitted,
                   unless --use_ridge false)
    5. metrics   : valid_horizon_cumulative (paper) and valid_horizon (per-step, this repo),
                   sMAPE over the first 200 steps (= benchmark window) and over the full horizon

Output: <run_dir>/paper_horizon.json (metrics, cumulative sMAPE curve) and
        <run_dir>/paper_horizon.npz (truth, forecast).

Run from the repo root (repo root, src/ and ptsbenchmark/ on PYTHONPATH):
    PYTHONPATH=.:src:ptsbenchmark python src/dysts_paper_horizon.py --system Lorenz
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import argparse
import json
import pickle
from pathlib import Path

import dysts.flows
import numpy as np

from src.metrics import smape_0_200, valid_horizon, valid_horizon_cumulative
from our_models.gam_autoreg.for_dysts.dysts_data import data_path, load_gz_json, load_lyapunov, split_point_of
from our_models.gam_autoreg.for_dysts.dysts_gam_model import DystsGAM
from scipy.integrate import solve_ivp

REPO_DIR = Path(__file__).resolve().parent.parent
DYSTS_DATA = REPO_DIR / "dysts_data/dysts_data/data"
AGREE_TOL = 1e-2                 # relative error for the truth check


def parse_args():
    p = argparse.ArgumentParser(description="Paper valid horizon of a trained dysts GAM.")
    p.add_argument("--system", required=True)
    p.add_argument("--run_dir", default=None,
                   help="folder with gam_state.pkl (default dysts_data/results/gams/<system>)")
    p.add_argument("--data_dir", default=str(DYSTS_DATA))
    p.add_argument("--data_file", default="test", help="trajectory the model was fitted on")
    p.add_argument("--lyapunov_file", default=str(DYSTS_DATA / "lyapunov_exponents_qr.txt"))
    p.add_argument("--n_periods", type=float, default=50.0, help="forecast length in periods (paper: 50)")
    p.add_argument("--pts_per_period", type=int, default=100)
    p.add_argument("--threshold", type=float, default=50.0, help="running-average sMAPE, 0-200 scale")
    p.add_argument("--step_threshold", type=float, default=50.0, help="per-step sMAPE, 0-100 scale")
    p.add_argument("--use_ridge", choices=["auto", "true", "false"], default="auto")
    return p.parse_args()


def integrate_from(system: str, x0: np.ndarray, n: int, dt: float) -> np.ndarray:
    """n points of the system from x0 at the data-file time step dt (t = 0, dt, ..., (n-1)*dt).
    Integrates the right-hand side directly: make_trajectory(resample=True) picks its own
    time step from its period estimate, which differs from the dt of the stored data."""
    eq = getattr(dysts.flows, system)()
    t = np.arange(n) * dt
    sol = solve_ivp(lambda tt, x: np.asarray(eq.rhs(x, tt), dtype=float), (0.0, t[-1]),
                    np.asarray(x0, dtype=float), t_eval=t, method="DOP853", rtol=1e-12, atol=1e-12)
    if sol.y.shape[1] < n:
        raise RuntimeError(f"{system}: integration stopped after {sol.y.shape[1]} of {n} points "
                           f"({sol.message})")
    return sol.y.T


def agreement_steps(a: np.ndarray, b: np.ndarray, tol: float = AGREE_TOL) -> int:
    """Number of leading steps with ||a - b|| / ||b|| <= tol."""
    rel = np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-12)
    bad = np.nonzero(rel > tol)[0]
    return int(bad[0]) if bad.size else len(rel)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir or REPO_DIR / "dysts_data/results/gams" / args.system)

    # 1. model
    with open(run_dir / "gam_state.pkl", "rb") as f:
        model = DystsGAM.from_state_dict(pickle.load(f))
    use_ridge = None if args.use_ridge == "auto" else args.use_ridge == "true"

    # 2. data
    sys_data = load_gz_json(data_path(args.data_dir, args.data_file))[args.system]
    values = np.asarray(sys_data["values"], dtype=float)
    dt = float(sys_data["dt"])
    split = split_point_of(len(values))
    lam = load_lyapunov(args.lyapunov_file).get(args.system)
    H = int(round(args.n_periods * args.pts_per_period))

    # 3. truth: integrated from values[split]; check against the stored values[split:]
    truth = integrate_from(args.system, values[split], H, dt)
    stored = values[split:]
    n_check = min(len(stored), H)
    agree = agreement_steps(truth[:n_check], stored[:n_check])
    print(f"[{args.system}] truth check: integrated truth matches the stored values for "
          f"{agree}/{n_check} steps (rel. error <= {AGREE_TOL})", flush=True)

    # 4. forecast
    past = values[None, split - model.max_lag:split].astype(np.float32)
    forecast = np.asarray(model.forecast(past, H, use_ridge=use_ridge))[0]

    # 5. metrics
    c_steps, c_time, c_lyap, cum = valid_horizon_cumulative(truth, forecast, dt, lam, args.threshold)
    p_step, p_time, p_lyap, _ = valid_horizon(truth, forecast, dt, lam, args.step_threshold)
    n_bench = min(len(stored), H)
    out = {
        "system": args.system, "dt": dt, "lambda_max": lam, "split": split,
        "forecast_steps": H, "forecast_periods": args.n_periods,
        "forecast_lyapunov_times": None if not lam else H * dt * lam,
        "head": "ridge" if (use_ridge if use_ridge is not None else model.ridge is not None) else "dense",
        "finite_forecast": bool(np.all(np.isfinite(forecast))),
        "truth_agreement_steps": agree, "truth_check_steps": n_check,
        "valid_horizon_cum_steps": c_steps, "valid_horizon_cum_time": c_time,
        "valid_horizon_cum_lyap": c_lyap, "threshold_cum_0_200": args.threshold,
        "valid_horizon_step": p_step, "valid_horizon_time": p_time, "valid_horizon_lyap": p_lyap,
        "threshold_step_0_100": args.step_threshold,
        "smape_first_200_vs_stored": smape_0_200(stored[:n_bench], forecast[:n_bench]),
        "smape_full_horizon": smape_0_200(truth, forecast),
        "horizon_smape_cum_0_200": cum,
    }
    with open(run_dir / "gams_horizon.json", "w") as f:
        json.dump(out, f, indent=2)
    np.savez(run_dir / "gams_horizon.npz", truth=truth, forecast=forecast)
    print(f"[{args.system}] paper valid horizon: {c_steps} steps = {c_lyap} Lyapunov times "
          f"(per-step: {p_lyap}); forecast covers {out['forecast_lyapunov_times']} Lyapunov times; "
          f"Current trajectory agreed with the first {agree} steps with the paper's trajectory; "
          f"saved to {run_dir}", flush=True)


if __name__ == "__main__":
    main()