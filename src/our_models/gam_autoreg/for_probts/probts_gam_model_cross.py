"""
Step 2 (ProbTS) — autoregressive GAM with cross-channel inputs (as the dysts model):
one separate GAM per channel, every GAM sees the lagged values of ALL channels, so with
arity 2 the pairwise products include cross-channel terms (e.g. c0[t-1] * c3[t-10]).

For a dataset with C channels and lags (l_1, ..., l_K):

    inputs (same for every channel's GAM), channel-major order:
        c0[t-l_1], ..., c0[t-l_K], c1[t-l_1], ..., c{C-1}[t-l_K]   -> C * K values
    GAM c (c = 0..C-1): ECRegressor.get_features() -> Dense(1) -> c[t] in z space
    all C predictions are appended to the history together and fed back
    (free-running rollout, no teacher forcing)

Number of features per GAM grows with (C * K)^2 / 2 (pairs), and there are C GAMs, so this
is meant for the small ProbTS datasets (ETTh1/2, ETTm1/2, illness: C = 7; exchange: C = 8;
weather: C = 21 is already large).

Drop-in replacement for GAMAutoReg (probts_gam_model.py): the same interface in the
row layout of windows.to_series (row n*C + c = channel c of window n), so
probts_training_loop.train_gam, probts_evaluation.evaluate_probts and
run_gams_on_probts.py are used unchanged. Internally rows are regrouped per window
([N*C, L] -> [N, L, C]); a batch must therefore hold whole windows (all C rows of each
window, consecutive), which is the case for to_series(...) of a window batch.

Pipeline per GAM (as GAMAutoReg):
    1. ChannelMinMaxScaler   per-channel min/max of the standard-scaled train series -> [-1, 1]
    2. ec network            trained by probts_training_loop on free-running rollouts
    3. RidgeCV               one per channel, replaces Dense(1) after training; fitted on the
                             GAM's features along the network's own rollout; alpha chosen on
                             the val windows (PredefinedSplit)
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

from dataclasses import asdict
from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from our_models.gam_autoreg.basis_gam_model import BaseGAM, GAMConfig, call_network, fit_ridge_cv
from our_models.gam_autoreg.windows import EvalWindows, TrainWindows


RIDGE_CHUNK_BYTES = 512 * 2**20   # GPU memory for the features of one rollout chunk in _collect
                                  # (windows x H x C x F float32); the chunk size follows from it


# ----------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------
def rows_to_windows(x, C: int):
    """[N*C, L] (to_series layout) -> [N, L, C]. numpy or jax."""
    NC, L = x.shape
    return x.reshape(NC // C, C, L).transpose(0, 2, 1)


def windows_to_rows(x):
    """[N, L, C] -> [N*C, L]. numpy or jax."""
    N, L, C = x.shape
    return x.transpose(0, 2, 1).reshape(N * C, L)


def gather_inputs(buf, lag_pos):
    """buf [N, max_lag, C] -> GAM inputs [N, C*K], channel-major
    (all lags of channel 0, then all lags of channel 1, ...)."""
    x = buf[:, lag_pos, :]                        # [N, K, C]
    N, K, C = x.shape
    return x.transpose(0, 2, 1).reshape(N, C * K)


def to_z(x, lo, hi):
    """x [..., C] -> [-1, 1] per channel."""
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def from_z(z, lo, hi):
    return (z + 1.0) / 2.0 * (hi - lo) + lo


def input_names(n_channels: int, lags) -> list:
    return [f"c{c}[t-{l}]" for c in range(n_channels) for l in lags]


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class GAMAutoRegCross(BaseGAM):
    def __init__(self, cfg: GAMConfig, n_channels: int):
        if cfg.lags is None:
            raise ValueError("cfg.lags is None: call cfg.resolve_lags(context_length) first")
        self.cfg = cfg
        self.n_channels = int(n_channels)
        self.lags = np.asarray(cfg.lags, dtype=np.int32)
        self.max_lag = int(self.lags.max())
        self.lag_pos = np.asarray(self.max_lag - self.lags)
        self.n_inputs = self.n_channels * len(self.lags)

        # C separate networks (same structure, separate weights), scaler, flat parameters
        self._init_networks(cfg, n_inputs=self.n_inputs,
                            names=[f"gam_c{c}" for c in range(self.n_channels)])
        self.net = self.nets[0]                      # (single-network code paths; use .nets)
        self.ridge = None                            # list of C dicts after fit_ridge

    def input_names(self):
        return input_names(self.n_channels, self.cfg.lags)

    # ---------------- pure-JAX forward ----------------
    def rollout_windows(self, tv, ntv, buf, H: int, training: bool,
                        ridge_coef=None, ridge_intercept=None, return_features: bool = False):
        """
        Free-running rollout in z space, window layout.
        buf [N, max_lag, C] (z); ridge_coef [C, F], ridge_intercept [C]: ridge heads.
        Returns z [N, H, C], ntv, reg (sum of the C EquationLayer penalties, first step),
        and features [N, H, C, F] if return_features.
        """
        use_ridge = ridge_coef is not None
        lag_pos = jnp.asarray(self.lag_pos)

        def step(carry, _):
            b, ntv_ = carry
            x = gather_inputs(b, lag_pos)                              # [N, C*K]
            ys, fs, reg, new_ntv = [], [], jnp.asarray(0.0, jnp.float32), list(ntv_)
            for c, net in enumerate(self.nets):
                f, y, ntvc, reg_c = call_network(net, tv[self._tv_slices[c]],
                                                 ntv_[self._ntv_slices[c]], x, training)
                new_ntv[self._ntv_slices[c]] = ntvc
                reg = reg + reg_c
                if use_ridge:
                    y = (f @ ridge_coef[c] + ridge_intercept[c]).astype(jnp.float32)
                ys.append(y)
                fs.append(f)
            y = jnp.stack(ys, axis=1)                                  # [N, C]
            if self.cfg.feedback_clip is not None:
                y = jnp.clip(y, -self.cfg.feedback_clip, self.cfg.feedback_clip)
            b = jnp.concatenate([b[:, 1:, :], y[:, None, :]], axis=1)  # feed predictions back
            out = (y, reg, jnp.stack(fs, axis=1)) if return_features else (y, reg)
            return (b, new_ntv), out

        (_, ntv_out), outs = jax.lax.scan(jax.checkpoint(step), (buf, list(ntv)), None, length=H)
        z = jnp.swapaxes(outs[0], 0, 1)                                # [N, H, C]
        reg = outs[1][0]
        if return_features:
            return z, ntv_out, reg, jnp.swapaxes(outs[2], 0, 1)        # [N, H, C, F]
        return z, ntv_out, reg

    def rollout(self, tv, ntv, buf, H: int, training: bool, **kw):
        """Row layout (as GAMAutoReg.rollout, used by probts_training_loop):
        buf [N*C, max_lag] -> z [N*C, H], ntv, reg."""
        if kw:
            raise ValueError("use rollout_windows for ridge heads / features")
        z, ntv, reg = self.rollout_windows(tv, ntv, rows_to_windows(buf, self.n_channels), H, training)
        return windows_to_rows(z), ntv, reg

    def initial_buffer(self, past_z):
        """past_z [N*C, L] -> last max_lag values [N*C, max_lag]."""
        return past_z[:, -self.max_lag:]

    # ---------------- forecasting (numpy in / out) ----------------
    @partial(jax.jit, static_argnums=(0, 4, 5))
    def _forecast_z(self, tv, ntv, buf, H, use_ridge, coef, intercept):
        if use_ridge:
            z, _, _ = self.rollout_windows(tv, ntv, buf, H, training=False,
                                           ridge_coef=coef, ridge_intercept=intercept)
        else:
            z, _, _ = self.rollout_windows(tv, ntv, buf, H, training=False)
        return z

    def forecast(self, past_s: np.ndarray, H: int, use_ridge: Optional[bool] = None,
                 batch: int = 4096) -> np.ndarray:
        """past_s [N, L, C] standard-scaled windows -> forecasts [N, H, C] (standard-scaled).
        use_ridge: None -> ridge heads if fitted, else Dense(1). batch: windows per call."""
        use_ridge = (self.ridge is not None) if use_ridge is None else use_ridge
        coef, icpt = self._ridge_arrays() if use_ridge else (None, None)
        lo, hi = self.scaler.lo, self.scaler.hi
        out = np.empty((past_s.shape[0], H, self.n_channels), dtype=np.float32)
        for i in range(0, past_s.shape[0], batch):
            buf = to_z(past_s[i:i + batch, -self.max_lag:, :], lo, hi)
            z = self._forecast_z(self.tv, self.ntv, jnp.asarray(buf, jnp.float32), int(H),
                                 bool(use_ridge), coef, icpt)
            out[i:i + batch] = from_z(np.asarray(z), lo, hi)
        return out

    # ---------------- stage 3: ridge per channel on rollout features ----------------
    @partial(jax.jit, static_argnums=(0, 4))
    def _rollout_features(self, tv, ntv, buf, H):
        _, _, _, f = self.rollout_windows(tv, ntv, buf, H, training=False, return_features=True)
        return f

    def _chunk_windows(self, H: int) -> int:
        """Windows per rollout chunk: features [chunk, H, C, F] float32 within
        RIDGE_CHUNK_BYTES, at most cfg.ridge_batch."""
        per_window = H * self.n_channels * self.n_features * 4
        return int(max(1, min(self.cfg.ridge_batch, RIDGE_CHUNK_BYTES // per_window)))

    def _max_windows(self, H: int) -> int:
        """Windows per split for the ridge fit. A row (window, step) holds C x F features, so
        ridge_max_rows counts channel-rows, as in GAMAutoReg (one channel per row): host
        memory per split ~ ridge_max_rows x F x 4 bytes."""
        return max(1, self.cfg.ridge_max_rows // (H * self.n_channels))

    def _collect(self, past, future, observed):
        """past [N, L, C], future [N, H, C] (standard-scaled), observed [N, H, C] ->
        features [rows, C, F], targets [rows, C] (z), rows = (window, step) with all
        channels observed; features along the Dense(1) rollout, in chunks of
        _chunk_windows(H) windows."""
        lo, hi = self.scaler.lo, self.scaler.hi
        chunk = self._chunk_windows(future.shape[1])
        X, Y = [], []
        for i in range(0, past.shape[0], chunk):
            p, fut = past[i:i + chunk], future[i:i + chunk]
            buf = to_z(p[:, -self.max_lag:, :], lo, hi)
            f = np.asarray(self._rollout_features(self.tv, self.ntv, jnp.asarray(buf, jnp.float32),
                                                  fut.shape[1]))
            keep = observed[i:i + chunk].min(axis=-1).reshape(-1) > 0
            X.append(f.reshape(-1, self.n_channels, f.shape[-1])[keep])
            Y.append(to_z(fut, lo, hi).reshape(-1, self.n_channels)[keep])
        return np.concatenate(X), np.concatenate(Y)

    def fit_ridge(self, train: TrainWindows, val: EvalWindows):
        """
        One RidgeCV per channel on features from the network's own rollout.
          rows   : (window, step), targets = true future values (z)
          train  : train windows (seeded subset of _max_windows(H) windows if more)
          split  : train rows -> -1, val rows -> fold 0 (PredefinedSplit); alpha chosen on
                   val, then refit on train + val (RidgeCV behaviour)
        """
        rng = np.random.default_rng(self.cfg.seed)
        H = train.prediction_length
        n_keep = min(len(train), self._max_windows(H))
        starts = train.starts if n_keep == len(train) else \
            np.sort(rng.choice(train.starts, n_keep, replace=False))
        p, f, o = train.windows(starts)
        X_tr, y_tr = self._collect(p, f, o)
        n_val = min(len(val), self._max_windows(val.future_s.shape[1]))
        idx = np.arange(len(val)) if n_val == len(val) else \
            np.sort(rng.choice(len(val), n_val, replace=False))
        X_va, y_va = self._collect(val.past_s[idx], val.future_s[idx], val.future_observed[idx])

        self.ridge = [fit_ridge_cv(X_tr[:, c], y_tr[:, c], X_va[:, c], y_va[:, c],
                                   self.cfg.ridge_alphas) for c in range(self.n_channels)]
        return self.ridge

    def _ridge_arrays(self):
        return (jnp.asarray(np.stack([r["coef"] for r in self.ridge])),
                jnp.asarray(np.array([r["intercept"] for r in self.ridge], np.float32)))

    # ---------------- state ----------------
    def active_features(self):
        """Per channel: EquationLayer.get_active_features() plus input names."""
        self.sync_to_keras()
        names = self.input_names()
        out = {}
        for c, eq in enumerate(self.equation_layers):
            a = eq.get_active_features()
            a["input_names"] = names
            out[f"c{c}"] = a
        return out

    def state_dict(self):
        self.sync_to_keras()
        return {"model": "GAMAutoRegCross", "config": asdict(self.cfg),
                "n_channels": self.n_channels, "input_names": self.input_names(),
                "scaler_lo": self.scaler.lo, "scaler_hi": self.scaler.hi,
                "weights": self.network_weights(), "ridge": self.ridge}