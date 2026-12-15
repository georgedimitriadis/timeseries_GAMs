"""
Step 3 — training loop for the autoregressive GAM, no teacher forcing.
General: used by both the ProbTS and the dysts pipelines.

    result = train_gam(model, train, val, TrainConfig(...), evaluate,
                       select_metric="val_CRPS", log_metrics=("val_ND", "val_CRPS"))

    evaluate(model, windows, stage=..., use_ridge=...) -> dict of metrics
        pipeline-specific (for_probts/evaluation.py, for_dysts/evaluation.py);
        keys are prefixed with the stage, e.g. "val_CRPS". Lower = better for
        select_metric.

What it does
------------
1. Fits the per-channel MinMax scaler on the train series (model.fit_scaler).
2. Trains the ec network + Dense(1) head on free-running rollouts:
     - batch      : TrainWindows.sample_batch -> rows (one per window x channel)
     - forward    : model.rollout(training=True) over train.prediction_length steps,
                    each prediction fed back as the newest input
     - loss       : MSE in the train-series space (standard-scaled for ProbTS,
                    original for dysts), weighted by the observed mask (as ProbTS
                    Forecaster.get_weighted_loss), plus the EquationLayer penalty
     - optimiser  : keras AdamW (stateless, on the JAX backend) + EMA of the
                    weights; EMA weights are used for every evaluation, as
                    AdamW(use_ema=True) + SwapEMAWeights in ECBase._fit
     - accumulate_grad_batches
   Rollback (as for_dysts/dysts_training_loop.py, same settings): an epoch is bad if a
   batch has a non-finite loss / gradient or a gradient norm > rollback_grad_norm (the
   epoch is stopped at that batch, before the update), or if its mean frac_clipped >
   rollback_frac_clipped or the weights are non-finite. On a bad epoch e, weights,
   optimiser state and EMA go back to the end of epoch e-2 (initial state if e < 2; the
   oldest kept state if e-2 is older than the last rollback_keep_epochs), the records of
   the undone epochs are dropped and training continues from there with new batches.
   When epoch e has been bad more than max_epoch_retries times, training stops and the
   best epoch so far is used.
   Learning rate: constant, or cosine decay from learning_rate to lr_min over max_epochs
   (lr_schedule="cosine"); it follows the optimiser step counter, so a rollback also
   restores the learning rate. Optional global_clipnorm (keras AdamW).
3. After every epoch: evaluate(val) with the Dense(1) head. Epoch selection (as
   for_dysts/dysts_training_loop.py, same settings; defaults = the lowest select_metric
   of a single epoch, as before):
     select_smoothing = k > 1: the score of epoch c is the select_stat (mean, median or max)
     of select_metric over the k epochs centred on c (c - (k-1)//2 .. c + k//2), known k//2
     epochs later; the EMA weights of the last (k-1)//2 + 1 epochs are kept for this. If no
     full window is available, the epoch with the lowest raw select_metric is used.
     select_last_epochs = N > 0: only epochs among the last N epochs of training can be
     picked (sliding-window minimum during training); if none of them has a score, the best
     epoch over all epochs is used.
4. Puts the best weights in the model and fits the RidgeCV head on rollout
   features (model.fit_ridge); reports val metrics with both heads.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import jax
import jax.numpy as jnp
import keras
import numpy as np

from our_models.gam_autoreg.for_probts.probts_gam_model import ChannelMinMaxScaler, GAMAutoReg
from our_models.gam_autoreg.windows import EvalWindows, TrainWindows, series_weights, to_series


# ----------------------------------------------------------------------
# Config / result
# ----------------------------------------------------------------------
@dataclass
class TrainConfig:
    max_epochs: int = 50                  # (ProbTS: trainer.max_epochs)
    batches_per_epoch: int = 100          # (ProbTS: trainer.limit_train_batches)
    batch_size: int = 32                  # windows per batch; rows = batch_size * C
    accumulate_grad_batches: int = 1      # (ProbTS: trainer.accumulate_grad_batches)
    eval_batch_size: int = 32             # (ProbTS: data.test_batch_size, metric averaging per batch)
    learning_rate: float = 0.01           # ECBase default; initial value with lr_schedule="cosine"
    lr_schedule: str = "constant"         # "constant" | "cosine" (cosine decay over max_epochs)
    lr_min: float = 0.0                   # final learning rate of the cosine schedule
    weight_decay: float = 0.004           # keras AdamW default
    ema_momentum: float = 0.99            # keras optimizer EMA default
    quantiles_num: int = 20               # ProbTS Evaluator (unused for dysts)
    fit_ridge: bool = True
    # protection against diverging training (names and meaning as DystsTrainConfig);
    # defaults = off, so earlier configs train as before
    global_clipnorm: Optional[float] = None           # gradient clipping (None = off)
    max_epoch_retries: int = 0                        # bad epoch e -> back to the end of epoch e-2;
                                                      # epoch e bad more than this many times -> stop,
                                                      # use the best epoch (0: stop at the first bad epoch)
    rollback_keep_epochs: int = 10                    # end-of-epoch states kept for going back (+ initial)
    rollback_grad_norm: Optional[float] = None        # bad if a batch grad norm exceeds it (None = off)
    rollback_frac_clipped: Optional[float] = None     # bad if the epoch mean frac_clipped exceeds it (None = off)
    # epoch selection (names and meaning as DystsTrainConfig); defaults = lowest single-epoch score
    select_smoothing: int = 1               # window of epochs centred on each epoch (1 = raw score)
    select_stat: str = "mean"               # "mean" | "median" | "max" over that window
    select_last_epochs: int = -1            # pick only among the last N epochs of training (-1 = all)
    seed: int = 0
    verbose: bool = True


@dataclass
class TrainResult:
    best_epoch: int
    best_score: float
    selection_metric: str
    history: list = field(default_factory=list)
    val_dense: Optional[dict] = None      # val metrics, Dense(1) head
    val_ridge: Optional[dict] = None      # val metrics, ridge head
    ridge: Optional[object] = None        # dict (GAMAutoReg) or list of dicts, one per channel (GAMAutoRegCross)
    rollbacks: list = field(default_factory=list)   # {"epoch", "retry", "reason", "restart_epoch"}
    stopped_diverged: Optional[dict] = None         # {"epoch", "reason"} if stopped after max_epoch_retries
    ridge_error: Optional[str] = None               # set if fit_ridge failed (the Dense(1) head is used)
    train_time_s: float = 0.0


# ----------------------------------------------------------------------
# Jitted training step
# ----------------------------------------------------------------------
def make_train_fns(model: GAMAutoReg, optimizer, H: int, ema_momentum: float):
    """
    compute_grads(tv, ntv, buf, future_s, w, lo, hi) -> grads, ntv, loss, mse, frac_clipped, grad_norm
        buf      [n, max_lag]  last values before the forecast start (z space)
        future_s [n, H]        true future (standard-scaled)
        w        [n, H]        observed weights
        lo, hi   [n]           per-row MinMax parameters
    apply_grads(tv, opt_vars, ema, grads) -> tv, opt_vars, ema
    """

    def loss_fn(tv, ntv, buf, future_s, w, lo, hi):
        z_pred, ntv, reg = model.rollout(tv, ntv, buf, H, training=True)
        pred_s = ChannelMinMaxScaler.inverse_rows(z_pred, lo, hi)        # back to standard-scaled
        se = (pred_s - future_s) ** 2
        se_w = jnp.where(w != 0, se * w, 0.0)                            # probts weighted_average
        per_row = se_w.sum(axis=1) / jnp.maximum(w.sum(axis=1), 1.0)
        mse = per_row.mean()
        clip = model.cfg.feedback_clip
        frac_clipped = (jnp.mean(jnp.abs(z_pred) >= clip) if clip is not None
                        else jnp.asarray(0.0))                           # share of predictions at the bound
        return mse + reg, (ntv, mse, frac_clipped)

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)

    @jax.jit
    def compute_grads(tv, ntv, buf, future_s, w, lo, hi):
        (loss, (ntv, mse, frac_clipped)), grads = grad_fn(tv, ntv, buf, future_s, w, lo, hi)
        grad_norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in grads))   # before clipping
        return grads, ntv, loss, mse, frac_clipped, grad_norm

    @jax.jit
    def apply_grads(tv, opt_vars, ema, grads):
        tv, opt_vars = optimizer.stateless_apply(opt_vars, grads, tv)
        ema = [ema_momentum * e + (1.0 - ema_momentum) * v for e, v in zip(ema, tv)]
        return tv, opt_vars, ema

    return compute_grads, apply_grads


def prepare_batch(model: GAMAutoReg, past, future, obs):
    """Windows [B, *, C] -> jnp arrays for compute_grads (rows = window x channel)."""
    past_rows, future_rows = to_series(past), to_series(future)
    lo, hi = model.scaler.row_params(past_rows.shape[0])
    buf = model.initial_buffer(model.scaler.transform_rows(past_rows, lo, hi))
    return (jnp.asarray(buf), jnp.asarray(future_rows), jnp.asarray(series_weights(obs)),
            jnp.asarray(lo), jnp.asarray(hi))


def ridge_alphas(ridge):
    """Chosen RidgeCV alpha(s): one dict (GAMAutoReg) -> float; list of dicts, one per
    channel (GAMAutoRegCross) -> list; None -> None."""
    if ridge is None:
        return None
    if isinstance(ridge, dict):
        return ridge["alpha"]
    return [r["alpha"] for r in ridge]


# ----------------------------------------------------------------------
# Training loop
# ----------------------------------------------------------------------
def train_gam(model: GAMAutoReg, train: TrainWindows, val: EvalWindows, cfg: TrainConfig,
              evaluate: Callable[..., dict], select_metric: str = "val_CRPS",
              log_metrics: Sequence[str] = ()) -> TrainResult:
    """
    train          TrainWindows (training rollouts of train.prediction_length steps)
    val            EvalWindows  (epoch selection and RidgeCV fold)
    evaluate       evaluate(model, windows, stage=..., use_ridge=...) -> dict
    select_metric  key of the evaluate() output used to pick the epoch (lower = better)
    log_metrics    extra evaluate() keys written to the epoch log
    """
    if val is None:
        raise ValueError("A validation split is needed (model selection and RidgeCV).")
    t_start = time.time()
    H = train.prediction_length
    rng = np.random.default_rng(cfg.seed)
    keras.utils.set_random_seed(cfg.seed)

    def log(rec):
        if cfg.verbose:
            print(json.dumps(rec), flush=True)

    # 1. scaler
    model.fit_scaler(train)

    # 2. optimiser state (keras stateless API)
    accum = max(int(cfg.accumulate_grad_batches), 1)
    updates_per_epoch = -(-cfg.batches_per_epoch // accum)       # ceil
    if cfg.lr_schedule == "cosine":
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=cfg.learning_rate,
            decay_steps=max(cfg.max_epochs * updates_per_epoch, 1),
            alpha=cfg.lr_min / cfg.learning_rate)
    elif cfg.lr_schedule == "constant":
        lr = cfg.learning_rate
    else:
        raise ValueError(f"lr_schedule {cfg.lr_schedule!r}: use 'constant' or 'cosine'")
    optimizer = keras.optimizers.AdamW(learning_rate=lr,
                                       weight_decay=cfg.weight_decay,
                                       global_clipnorm=cfg.global_clipnorm)
    optimizer.build(model.trainable_variables)          # all networks (one for GAMAutoReg)
    opt_vars = [v.value for v in optimizer.variables]
    tv, ntv = list(model.tv), list(model.ntv)
    ema = [jnp.array(v) for v in tv]
    it_idx = next((i for i, v in enumerate(optimizer.variables) if v is optimizer.iterations), None)

    def current_lr(ov):                                       # learning rate of the next update (log)
        if not callable(lr):
            return float(lr)
        return float(lr(ov[it_idx])) if it_idx is not None else None

    compute_grads, apply_grads = make_train_fns(model, optimizer, H, cfg.ema_momentum)
    all_finite = lambda xs: all(bool(jnp.all(jnp.isfinite(x))) for x in xs)

    def run_epoch(tv, ntv, opt_vars, ema):
        """One epoch of batches_per_epoch random batches.
        Returns (tv, ntv, opt_vars, ema, stats, bad_reason or None)."""
        losses, mses, clipped, gnorms = [], [], [], []
        acc, n_acc = None, 0
        stats = lambda: {"train_loss": float(np.mean(losses)) if losses else None,
                         "train_mse": float(np.mean(mses)) if mses else None,
                         "frac_clipped": float(np.mean(clipped)) if clipped else None,
                         "grad_norm_median": float(np.median(gnorms)) if gnorms else None,
                         "grad_norm_max": float(np.max(gnorms)) if gnorms else None}
        for b in range(cfg.batches_per_epoch):
            batch = prepare_batch(model, *train.sample_batch(rng, cfg.batch_size))
            grads, ntv_new, loss, mse, frac_clipped, grad_norm = compute_grads(tv, ntv, *batch)
            loss, grad_norm = float(loss), float(grad_norm)
            if not (np.isfinite(loss) and np.isfinite(grad_norm)):
                return tv, ntv, opt_vars, ema, stats(), f"non-finite loss/gradient (batch {b})"
            if cfg.rollback_grad_norm is not None and grad_norm > cfg.rollback_grad_norm:
                return tv, ntv, opt_vars, ema, stats(), f"grad norm {grad_norm:.3g} (batch {b})"
            ntv = ntv_new
            acc = grads if acc is None else [a + g for a, g in zip(acc, grads)]
            n_acc += 1
            if n_acc == accum:
                tv, opt_vars, ema = apply_grads(tv, opt_vars, ema, [g / accum for g in acc])
                acc, n_acc = None, 0
            losses.append(loss)
            mses.append(float(mse))
            clipped.append(float(frac_clipped))
            gnorms.append(grad_norm)
        if n_acc > 0:                                         # leftover accumulated batches
            tv, opt_vars, ema = apply_grads(tv, opt_vars, ema, [g / n_acc for g in acc])
        st = stats()
        if cfg.rollback_frac_clipped is not None and st["frac_clipped"] > cfg.rollback_frac_clipped:
            return tv, ntv, opt_vars, ema, st, f"frac_clipped {st['frac_clipped']:.3g}"
        if not (all_finite(tv) and all_finite(ema)):
            return tv, ntv, opt_vars, ema, st, "non-finite weights"
        return tv, ntv, opt_vars, ema, st, None

    best = {"score": np.inf, "epoch": -1, "tv": ema, "ntv": ntv}       # selection (smoothed)
    best_raw = dict(best)                                               # fallback: raw val score
    k_sm = max(int(cfg.select_smoothing), 1)
    stat_fn = {"mean": np.mean, "median": np.median, "max": np.max}.get(cfg.select_stat)
    if stat_fn is None:
        raise ValueError(f"select_stat {cfg.select_stat!r}: use 'mean', 'median' or 'max'")
    half = (k_sm - 1) // 2                                              # centre = half epochs back
    recent_ema = {}                                    # epoch -> (EMA weights, ntv), last half+1 epochs
    n_last = int(cfg.select_last_epochs)
    cand = []      # select_last_epochs > 0: (score, centre, scored_at, tv, ntv), scores increasing
    finite = lambda x: x is not None and np.isfinite(x)
    history, rollbacks, stopped = [], [], None
    snapshots = {-1: (tv, opt_vars, ema)}      # end-of-epoch states (tv, opt_vars, ema); -1 = initial
    n_bad = {}                                 # epoch -> number of bad runs
    epoch = 0
    while epoch < cfg.max_epochs:
        t0 = time.time()
        start = snapshots[epoch - 1]                          # state at the end of the previous epoch
        tv_e, ntv, opt_e, ema_e, st, bad = run_epoch(start[0], ntv, start[1], start[2])
        if bad is not None:
            n_bad[epoch] = n_bad.get(epoch, 0) + 1
            back = max(epoch - 2, -1)                         # go back two epochs
            if back not in snapshots:                         # older than the kept states:
                back = min(k for k in snapshots if k >= 0)    # oldest kept epoch
            rollbacks.append({"epoch": epoch, "retry": n_bad[epoch], "reason": bad,
                              "restart_epoch": back + 1})
            log({"epoch": epoch, "retry": n_bad[epoch], "rollback": bad,
                 "restart_epoch": back + 1, **st})
            if n_bad[epoch] > cfg.max_epoch_retries:
                stopped = {"epoch": epoch, "reason": f"{n_bad[epoch]} bad runs (last: {bad})"}
                log({"stop_diverged": epoch, "reason": stopped["reason"], "best_epoch": best["epoch"]})
                break
            history = [h for h in history if h["epoch"] <= back]
            snapshots = {k: v for k, v in snapshots.items() if k <= back}
            recent_ema = {k: v for k, v in recent_ema.items() if k <= back}
            cand = [c for c in cand if c[2] <= back]          # scores computed from undone epochs
            epoch = back + 1
            continue
        tv, opt_vars, ema = tv_e, opt_e, ema_e
        snapshots[epoch] = (tv, opt_vars, ema)
        snapshots = {k: v for k, v in snapshots.items()                      # initial + last kept
                     if k == -1 or k > epoch - cfg.rollback_keep_epochs}

        # 3. validation with the EMA weights, Dense(1) head
        model.set_params(ema, ntv)
        val_m = evaluate(model, val, stage="val", use_ridge=False)
        score = val_m[select_metric]
        rec = {"epoch": epoch, **st, "retries": n_bad.get(epoch, 0), "lr": current_lr(opt_vars),
               **{k: val_m[k] for k in log_metrics if k != select_metric},
               select_metric: score, f"{select_metric}_smoothed": None,
               "epoch_time_s": round(time.time() - t0, 2)}
        history.append(rec)
        if finite(score) and score < best_raw["score"]:
            best_raw = {"score": float(score), "epoch": epoch,
                        "tv": [jnp.array(e) for e in ema], "ntv": ntv}

        # smoothed selection: select_stat over the k_sm epochs centred on epoch c = epoch - half
        recent_ema[epoch] = ([jnp.array(e) for e in ema], ntv)
        recent_ema = {k: v for k, v in recent_ema.items() if k >= epoch - half}
        if len(history) >= k_sm:
            window = [h[select_metric] for h in history[-k_sm:]]
            centre = history[-1 - half]
            if all(finite(w) for w in window) and centre["epoch"] in recent_ema:
                sm = float(stat_fn(window))
                centre[f"{select_metric}_smoothed"] = sm
                rec["smoothed_centre"] = centre["epoch"]
                rec["smoothed_score"] = sm
                w_tv, w_ntv = recent_ema[centre["epoch"]]
                if sm < best["score"]:
                    best = {"score": sm, "epoch": centre["epoch"], "tv": w_tv, "ntv": w_ntv}
                if n_last > 0:                                # sliding-window minimum
                    while cand and cand[-1][0] >= sm:
                        cand.pop()
                    cand.append((sm, centre["epoch"], epoch, w_tv, w_ntv))
        if n_last > 0:
            cand = [c for c in cand if c[1] > epoch - n_last]
        log(rec)
        epoch += 1

    if n_last > 0 and history:                # best among the last n_last epochs of training
        last = history[-1]["epoch"]
        cand = [c for c in cand if c[1] > last - n_last]
        if cand:
            sm, c_ep, _, w_tv, w_ntv = cand[0]
            best = {"score": sm, "epoch": c_ep, "tv": w_tv, "ntv": w_ntv}
        else:
            log({"select_last_epochs": n_last, "note": "no scored epoch in that range; "
                 "using the best epoch over all epochs", "best_epoch": best["epoch"]})
    if best["epoch"] < 0:                     # fewer than select_smoothing finite epochs
        best = best_raw

    # 4. best weights -> model; ridge head on rollout features
    model.set_params(best["tv"], best["ntv"])
    result = TrainResult(best_epoch=best["epoch"], best_score=best["score"],
                         selection_metric=select_metric, history=history,
                         rollbacks=rollbacks, stopped_diverged=stopped)
    result.val_dense = evaluate(model, val, stage="val", use_ridge=False)
    if cfg.fit_ridge:
        try:                                       # a failed ridge fit (e.g. out of memory) keeps
            result.ridge = model.fit_ridge(train, val)   # the trained network: Dense(1) head used
            result.val_ridge = evaluate(model, val, stage="val", use_ridge=True)
        except Exception as e:
            model.ridge, result.ridge, result.val_ridge = None, None, None
            result.ridge_error = repr(e)[:2000]
            log({"ridge_failed": result.ridge_error[:300], "using": "Dense(1) head"})
    log({"best_epoch": result.best_epoch, f"{select_metric}_dense": result.val_dense[select_metric],
         f"{select_metric}_ridge": result.val_ridge[select_metric] if result.val_ridge else None,
         "ridge_alpha": ridge_alphas(result.ridge)})
    result.train_time_s = time.time() - t_start
    return result