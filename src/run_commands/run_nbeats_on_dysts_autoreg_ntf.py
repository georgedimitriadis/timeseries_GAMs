"""
Step 4 (dysts) — experiment 5: N-BEATS on ONE dysts system, autoregressive, no teacher forcing
(trained on its own free-running rollout).

    data (gam_autoreg/for_dysts/dysts_data.py) -> model (nbeats_autoreg/for_dysts/dysts_nbeats_model.py)
    -> training (gam_autoreg/for_dysts/dysts_training_loop.py) -> test (gam_autoreg/for_dysts/dysts_evaluation.py)
    -> save
Data, training loop and evaluation are the GAM's (experiment 6); only the model differs.

Architecture: darts NBEATSModel (generic) with input_chunk_length per system from the tuned
hyperparameter file used by experiment 4 (run_nbeats_on_dysts_data_for_paper.py), unless the
config sets it; output_chunk_length 1. Systems without N-BEATS hyperparameters are skipped
(exit code 3), as in experiment 4.

Settings: --nbeats_config (src/configs/nbeats/nbeats_autoreg_dysts.yaml): `data`, `model`,
`training`, `evaluation` sections. Command-line arguments override it.

Output: <root_dir>/<system>/
    result.json        {system: {"NBEATSAutoReg": {"prediction": [...], "smape": ..., ...}}}
                       (the entry format of the N-BEATS results file)
    summary.json       configs, training history, val / test metrics, device, timings
    nbeats_state.pkl   model.state_dict(): config, dt, scaler lo/hi, keras weights

Run from the repo root; the repo root, src/ and ptsbenchmark/ on PYTHONPATH:
    PYTHONPATH=.:src:ptsbenchmark python src/run_nbeats_on_dysts_autoreg_ntf.py --system Lorenz --require_gpu
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import argparse
import json
import pickle
import sys
import time
import warnings
from dataclasses import asdict
from functools import partial
from pathlib import Path

import jax
import keras
import numpy as np
import yaml

from our_models.gam_autoreg.for_dysts.dysts_data import data_path, load_dysts_system, load_gz_json
from our_models.gam_autoreg.for_dysts.dysts_evaluation import evaluate_dysts
from our_models.gam_autoreg.for_dysts.dysts_training_loop import DystsTrainConfig, train_dysts_gam
from our_models.nbeats_autoreg.for_dysts.dysts_nbeats_model import DystsNBEATS, DystsNBEATSConfig

MODEL_NAME = "NBEATSAutoReg"
DATANAME = "multivariate__pts_per_period_100__periods_12"
REPO_DIR = Path(__file__).resolve().parents[2]
DYSTS_DATA = REPO_DIR / "dysts_data/dysts_data/data"
HP_FILE = (REPO_DIR / "dysts_data/dysts_data/benchmarks/hyperparameters"
           / f"hyperparameters_multivariate_train_{DATANAME}.json")
EXIT_SKIPPED = 3


def parse_args():
    p = argparse.ArgumentParser(description="N-BEATS, autoregressive, on one dysts system.")
    p.add_argument("--system", required=True, help='dysts system name, e.g. "Lorenz"')
    p.add_argument("--nbeats_config", default=str(REPO_DIR / "src/configs/nbeats/nbeats_autoreg_dysts.yaml"))
    p.add_argument("--hyperparameter_file", default=str(HP_FILE))
    p.add_argument("--data_dir", default=str(DYSTS_DATA))
    p.add_argument("--lyapunov_file", default=str(DYSTS_DATA / "lyapunov_exponents_qr.txt"))
    p.add_argument("--root_dir", default=str(REPO_DIR / "dysts_data/results/nbeats_autoreg"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_epochs", type=int, default=None)
    p.add_argument("--input_chunk_length", type=int, default=None)
    p.add_argument("--history_length", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--require_gpu", action="store_true", help="Stop if JAX does not run on a GPU")
    return p.parse_args()


def build_configs(args):
    """yaml + hyperparameter file + command line -> data kwargs, DystsNBEATSConfig (or None
    if the system has no N-BEATS hyperparameters), DystsTrainConfig, threshold."""
    with open(args.nbeats_config) as f:
        cfg = yaml.safe_load(f) or {}
    data_kw = dict(cfg.get("data", {}))
    if args.history_length is not None:
        data_kw["history_length"] = args.history_length
    if "val_starts" in data_kw:
        data_kw["val_starts"] = tuple(data_kw["val_starts"])

    # architecture: hyperparameter file, then non-null yaml values, then command line
    with open(args.hyperparameter_file) as f:
        hp = json.load(f).get(args.system, {}).get("NBEATSModel")
    model_kw = {k: v for k, v in dict(cfg.get("model", {})).items() if v is not None or k == "feedback_clip"}
    if args.input_chunk_length is not None:
        model_kw["input_chunk_length"] = args.input_chunk_length
    if hp is None and "input_chunk_length" not in model_kw:
        nb_cfg = None
    else:
        nb_cfg = DystsNBEATSConfig.from_darts_hyperparameters(hp or {}, **model_kw, seed=args.seed)

    train_kw = dict(cfg.get("training", {}))
    if args.max_epochs is not None:
        train_kw["max_epochs"] = args.max_epochs
    if args.learning_rate is not None:
        train_kw["learning_rate"] = args.learning_rate
    train_kw["fit_ridge"] = False                              # no ridge stage for N-BEATS
    train_cfg = DystsTrainConfig(**train_kw, seed=args.seed)

    threshold = float(cfg.get("evaluation", {}).get("threshold", 50.0))
    return data_kw, nb_cfg, hp, train_cfg, threshold


def to_jsonable(x):
    """numpy scalars / arrays -> python types (for json.dump)."""
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    args = parse_args()

    backend, devices = jax.default_backend(), [str(d) for d in jax.devices()]
    print(f"[{args.system}] JAX backend={backend} devices={devices}", flush=True)
    if args.require_gpu and backend != "gpu":
        sys.exit(f"[{args.system}] --require_gpu: JAX backend is {backend}, not gpu")

    data_kw, nb_cfg, hp, train_cfg, threshold = build_configs(args)
    if nb_cfg is None:
        print(f"[{args.system}] no NBEATSModel hyperparameters in {args.hyperparameter_file}; skipping",
              flush=True)
        sys.exit(EXIT_SKIPPED)
    np.random.seed(args.seed)

    # 1. data
    t0 = time.time()
    train_file, val_file = data_kw.get("train_file", "train"), data_kw.get("val_file", "test")
    d = load_dysts_system(args.system, args.data_dir, lyapunov_file=args.lyapunov_file,
                          equation_data=load_gz_json(data_path(args.data_dir, train_file)),
                          val_equation_data=load_gz_json(data_path(args.data_dir, val_file)),
                          **data_kw)
    if nb_cfg.input_chunk_length > d.history_length:
        raise ValueError(f"input_chunk_length {nb_cfg.input_chunk_length} > history_length {d.history_length}")
    save_dir = Path(args.root_dir) / args.system
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{args.system}] D={d.dim} dt={d.dt:.5g} lambda_max={d.lyapunov} L={d.history_length} "
          f"input_chunk_length={nb_cfg.input_chunk_length} train_windows={len(d.train)} "
          f"val_windows={len(d.val)} load_time={time.time() - t0:.1f}s", flush=True)

    # 2. model (initial weights from --seed)
    keras.utils.set_random_seed(args.seed)
    model = DystsNBEATS(nb_cfg, dim=d.dim, dt=d.dt)
    print(f"[{args.system}] N-BEATS {nb_cfg.num_stacks} stacks x {nb_cfg.num_blocks} blocks, "
          f"{model.n_params} parameters", flush=True)

    # 3. training (shared GAM loop; no ridge)
    evaluate = partial(evaluate_dysts, dt=d.dt, lam=d.lyapunov, threshold=threshold)
    result = train_dysts_gam(model, d.train, d.val, train_cfg, evaluate, test=d.test)

    # 4. test (one window: values[1000:1200])
    t_test = time.time()
    test = evaluate(model, d.test, stage="test", use_ridge=False, return_details=True)
    test_time = time.time() - t_test
    print(f"[{args.system}] test sMAPE={test['test_smape']} "
          f"valid_horizon_lyap={test['test_valid_horizon_lyap']}", flush=True)

    # 5. save
    entry = test["test_windows"][0]
    with open(save_dir / "result.json", "w") as f:
        json.dump(to_jsonable({args.system: {MODEL_NAME: entry}}), f, indent=2)
    with open(save_dir / "nbeats_state.pkl", "wb") as f:
        pickle.dump(model.state_dict(), f)
    summary = {
        "system": args.system, "model": MODEL_NAME, "dim": d.dim, "dt": d.dt,
        "lyapunov": d.lyapunov, "jax_backend": backend, "devices": devices,
        "data": {**data_kw, "split_point": d.split_point, "n_train_windows": len(d.train)},
        "nbeats_config": asdict(nb_cfg), "darts_hyperparameters": hp,
        "train_config": asdict(train_cfg), "threshold": threshold,
        "n_trainable_params": model.n_params,
        "train": asdict(result),
        "test": {k: v for k, v in test.items() if k != "test_windows"},
        "test_time_s": test_time,
    }
    with open(save_dir / "summary.json", "w") as f:
        json.dump(to_jsonable(summary), f, indent=2, default=str)
    print(f"[{args.system}] saved to {save_dir}", flush=True)


if __name__ == "__main__":
    main()