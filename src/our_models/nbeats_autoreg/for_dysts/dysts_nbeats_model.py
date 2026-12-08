"""
Step 2 (dysts) — autoregressive N-BEATS for the dysts systems: one network for all D
coordinates (multivariate, as darts NBEATSModel on a D-dimensional TimeSeries), one-step
output, free-running rollout (no teacher forcing).

    input   the last L = input_chunk_length values of all D coordinates (z space),
            flattened time-major -> [N, L*D]
    output  x[t] for all D coordinates (z space) -> [N, D]
    rollout the D predictions are appended to the history together and fed back

Same interface as DystsGAM (for_dysts/dysts_gam_model.py in gam_autoreg), so the dysts
data, training loop and evaluation are shared:
    fit_scaler, trainable_variables, tv / ntv, set_params, prepare_batch, loss, rollout,
    forecast, state_dict / from_state_dict, max_lag
Differences:
    no EquationLayer penalty (reg = 0); no ridge stage (fit_ridge raises: set
    training.fit_ridge: false); no predict_increment option.

Pipeline:
    1. ChannelMinMaxScaler  per-coordinate min/max of the train series -> [-1, 1] (z space)
    2. N-BEATS network      trained by the dysts training loop on the free-running rollout
Loss: MSE on z-scaled values (each coordinate weighted equally); metrics on forecasts mapped
back to the original scale.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

from dataclasses import asdict, dataclass
from functools import partial
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from our_models.gam_autoreg.basis_gam_model import ChannelMinMaxScaler
from our_models.gam_autoreg.for_dysts.dysts_gam_model import from_z, to_z
from our_models.gam_autoreg.windows import EvalWindows, TrainWindows
from our_models.nbeats_autoreg.basis_nbeats_model import NBEATSConfig, build_nbeats_network, call_network


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
@dataclass
class DystsNBEATSConfig(NBEATSConfig):
    """NBEATSConfig (darts architecture, feedback_clip, init, seed); nothing dysts-specific yet."""


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
class DystsNBEATS:
    def __init__(self, cfg: DystsNBEATSConfig, dim: int, dt: float):
        if cfg.input_chunk_length is None:
            raise ValueError("cfg.input_chunk_length is None: call cfg.resolve_input_length(L) first")
        self.cfg = cfg
        self.dim = int(dim)
        self.dt = float(dt)
        self.max_lag = int(cfg.input_chunk_length)        # values of history used (buffer length)
        self.scaler = ChannelMinMaxScaler()
        self.net = build_nbeats_network(cfg, self.dim, name="nbeats")
        self.tv = [v.value for v in self.net.trainable_variables]
        self.ntv = [v.value for v in self.net.non_trainable_variables]
        self.n_params = int(sum(np.prod(v.shape) for v in self.net.trainable_variables))
        self.ridge = None                                 # no ridge stage

    # ---------------- parameters ----------------
    @property
    def trainable_variables(self):
        """keras variables in the same order as self.tv (for optimizer.build)."""
        return list(self.net.trainable_variables)

    def fit_scaler(self, train: TrainWindows):
        self.scaler.fit(train.series, train.observed)
        return self

    def set_params(self, tv, ntv):
        self.tv, self.ntv = list(tv), list(ntv)

    def sync_to_keras(self):
        for v, x in zip(self.net.trainable_variables, self.tv):
            v.assign(x)
        for v, x in zip(self.net.non_trainable_variables, self.ntv):
            v.assign(x)

    # ---------------- pure-JAX forward ----------------
    def rollout(self, tv, ntv, buf, H: int, training: bool):
        """
        Free-running rollout in z space.
        buf [N, L, D] last L values (z) before the forecast start.
        Returns z_pred [N, H, D], ntv, reg (= 0, no penalty).
        """
        N, L, D = buf.shape

        def step(carry, _):
            b, ntv_ = carry
            y, ntv_ = call_network(self.net, tv, ntv_, b.reshape(N, L * D), training)   # [N, D]
            if self.cfg.feedback_clip is not None:
                y = jnp.clip(y, -self.cfg.feedback_clip, self.cfg.feedback_clip)
            b = jnp.concatenate([b[:, 1:, :], y[:, None, :]], axis=1)                  # feed back
            return (b, ntv_), y

        (_, ntv_out), ys = jax.lax.scan(jax.checkpoint(step), (buf, list(ntv)), None, length=H)
        return jnp.swapaxes(ys, 0, 1), ntv_out, jnp.asarray(0.0, jnp.float32)

    # ---------------- training helpers (used by the dysts training loop) ----------------
    def prepare_batch(self, past, future, observed):
        """Windows [B, L', D], [B, H, D], [B, H, D] -> jnp (buf_z [B, L, D], future_z, w [B, H])."""
        lo, hi = self.scaler.lo, self.scaler.hi
        buf = to_z(past[:, -self.max_lag:, :], lo, hi)
        return (jnp.asarray(buf, jnp.float32), jnp.asarray(to_z(future, lo, hi), jnp.float32),
                jnp.asarray(observed.min(axis=-1), jnp.float32))

    def loss(self, tv, ntv, buf, future_z, w):
        """Free-running rollout over H = future_z.shape[1] steps; weighted MSE on z values
        (mean over coordinates). Returns loss, (ntv, mse, frac_clipped)."""
        H = future_z.shape[1]
        z, ntv, reg = self.rollout(tv, ntv, buf, H, training=True)
        se = ((z - future_z) ** 2).mean(axis=-1)                       # [B, H]
        se_w = jnp.where(w != 0, se * w, 0.0)
        mse = (se_w.sum(axis=1) / jnp.maximum(w.sum(axis=1), 1.0)).mean()
        clip = self.cfg.feedback_clip
        frac_clipped = jnp.mean(jnp.abs(z) >= clip) if clip is not None else jnp.asarray(0.0)
        return mse + reg, (ntv, mse, frac_clipped)

    # ---------------- forecasting ----------------
    @partial(jax.jit, static_argnums=(0, 4))
    def _forecast_z(self, tv, ntv, buf, H):
        z, _, _ = self.rollout(tv, ntv, buf, H, training=False)
        return z

    def forecast(self, past: np.ndarray, H: int, use_ridge: Optional[bool] = None) -> np.ndarray:
        """past [N, L', D] original scale -> forecasts [N, H, D] original scale."""
        if use_ridge:
            raise ValueError("DystsNBEATS has no ridge heads")
        lo, hi = self.scaler.lo, self.scaler.hi
        buf = jnp.asarray(to_z(past[:, -self.max_lag:, :], lo, hi), jnp.float32)
        return from_z(np.asarray(self._forecast_z(self.tv, self.ntv, buf, int(H))), lo, hi)

    def fit_ridge(self, train: TrainWindows, val: EvalWindows):
        raise NotImplementedError("DystsNBEATS has no ridge stage: set training.fit_ridge: false")

    # ---------------- state ----------------
    def state_dict(self):
        self.sync_to_keras()
        return {"model": "DystsNBEATS", "config": asdict(self.cfg), "dim": self.dim, "dt": self.dt,
                "scaler_lo": self.scaler.lo, "scaler_hi": self.scaler.hi,
                "weights": {v.path: np.asarray(v.value) for v in self.net.weights}}

    @classmethod
    def from_state_dict(cls, state: dict) -> "DystsNBEATS":
        """Rebuild a trained model from state_dict() (config, scaler, keras weights in
        net.weights order, shapes checked)."""
        model = cls(DystsNBEATSConfig(**state["config"]), dim=int(state["dim"]), dt=float(state["dt"]))
        model.scaler.lo = np.asarray(state["scaler_lo"], np.float32)
        model.scaler.hi = np.asarray(state["scaler_hi"], np.float32)
        arrays = list(state["weights"].values())
        if len(arrays) != len(model.net.weights):
            raise ValueError(f"{len(arrays)} saved arrays, {len(model.net.weights)} weights")
        for v, a in zip(model.net.weights, arrays):
            if tuple(v.shape) != tuple(np.shape(a)):
                raise ValueError(f"{v.path} shape {tuple(v.shape)} != saved {np.shape(a)}")
            v.assign(a)
        model.tv = [v.value for v in model.net.trainable_variables]
        model.ntv = [v.value for v in model.net.non_trainable_variables]
        return model