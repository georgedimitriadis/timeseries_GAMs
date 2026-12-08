"""
Parts of the autoregressive N-BEATS that do not depend on the dataset
(the dysts model is in for_dysts/dysts_nbeats_model.py).

    NBEATSConfig          darts NBEATSModel architecture options + feedback_clip, init, seed
    build_nbeats_network  keras N-BEATS, generic architecture, as darts' NBEATSModule
    call_network          one stateless call of the network (training / inference)

Architecture (darts NBEATSModel, generic_architecture=True, nr_params=1):
    input  x [n, L*D]   the last L values of the D channels, flattened time-major
                        (x[t-L] all channels, ..., x[t-1] all channels), as darts reshapes
                        its [n, L, D] input
    num_stacks stacks x num_blocks blocks; each block:
        h      = num_layers x Dense(layer_widths, ReLU)
        x_hat  = Dense(L*D)(Dense(expansion_coefficient_dim)(h))      backcast
        y_hat  = Dense(O*D)(Dense(expansion_coefficient_dim)(h))      forecast
        x     <- x - x_hat (input of the next block);  y += y_hat
    output y [n, O*D] -> [n, O, D]   (O = output_chunk_length)
darts defaults: num_stacks 30, num_blocks 1, num_layers 4, layer_widths 256,
expansion_coefficient_dim 5, no batch norm, no dropout.

init="torch": every Dense kernel and bias ~ U(-1/sqrt(fan_in), 1/sqrt(fan_in)), the
PyTorch nn.Linear default that darts gets; init="keras": glorot_uniform kernels, zero biases.

Keras runs on the JAX backend; KERAS_BACKEND is set before keras is imported.
"""

from __future__ import annotations

import os

os.environ.setdefault("KERAS_BACKEND", "jax")

from dataclasses import dataclass
from typing import Optional

import jax.numpy as jnp
import keras
import numpy as np
from keras import layers


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
DARTS_KEYS = ("input_chunk_length", "output_chunk_length", "num_stacks", "num_blocks",
              "num_layers", "layer_widths", "expansion_coefficient_dim")


@dataclass
class NBEATSConfig:
    input_chunk_length: Optional[int] = None   # L; None = history_length (resolve_input_length)
    output_chunk_length: int = 1               # O; only 1 is supported by the autoregressive rollout
    num_stacks: int = 30
    num_blocks: int = 1
    num_layers: int = 4
    layer_widths: int = 256
    expansion_coefficient_dim: int = 5
    init: str = "torch"                        # "torch" (as darts) or "keras"
    feedback_clip: Optional[float] = 3.0       # clip each prediction to [-c, c] (z space) before
                                               # it is fed back; None = no clip
    seed: int = 0

    def __post_init__(self):
        if self.output_chunk_length != 1:
            raise ValueError("output_chunk_length must be 1 (one-step model, rolled out)")
        if isinstance(self.layer_widths, (list, tuple)):
            if len(set(self.layer_widths)) != 1:
                raise ValueError(f"layer_widths per stack are not supported: {self.layer_widths}")
            self.layer_widths = int(self.layer_widths[0])
        if self.init not in ("torch", "keras"):
            raise ValueError(f"init must be 'torch' or 'keras', got {self.init}")

    def resolve_input_length(self, history_length: int):
        """input_chunk_length=None -> history_length. No effect if it is given."""
        if self.input_chunk_length is None:
            self.input_chunk_length = int(history_length)
        return self

    @classmethod
    def from_darts_hyperparameters(cls, hp: dict, **overrides):
        """darts NBEATSModel kwargs (e.g. one entry of the dysts hyperparameter json) ->
        NBEATSConfig. Keys other than the architecture keys (pl_trainer_kwargs, ...) are
        ignored; overrides (feedback_clip, init, seed, ...) are applied on top."""
        if hp.get("generic_architecture", True) is False:
            raise ValueError("only the generic architecture is implemented")
        kw = {k: hp[k] for k in DARTS_KEYS if k in hp}
        kw.update(overrides)
        return cls(**kw)


# ----------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------
def _dense(units, fan_in, init, activation=None, name=None):
    if init == "torch":
        b = 1.0 / np.sqrt(fan_in)
        k_init = keras.initializers.RandomUniform(-b, b)
        b_init = keras.initializers.RandomUniform(-b, b)
    else:
        k_init, b_init = "glorot_uniform", "zeros"
    return layers.Dense(units, activation=activation, kernel_initializer=k_init,
                        bias_initializer=b_init, name=name)


def build_nbeats_network(cfg: NBEATSConfig, dim: int, name: Optional[str] = None):
    """keras.Model: x [n, L*D] -> y [n, O*D]. See the module docstring."""
    L, O, W, E = cfg.input_chunk_length, cfg.output_chunk_length, cfg.layer_widths, \
        cfg.expansion_coefficient_dim
    n_in, n_out = L * dim, O * dim
    inputs = keras.Input(shape=(n_in,), name="x")
    x, y = inputs, None
    for s in range(cfg.num_stacks):
        for k in range(cfg.num_blocks):
            p = f"s{s}_b{k}_"
            h, fan = x, n_in
            for j in range(cfg.num_layers):
                h = _dense(W, fan, cfg.init, activation="relu", name=p + f"fc{j}")(h)
                fan = W
            theta_b = _dense(E, W, cfg.init, name=p + "theta_b")(h)
            theta_f = _dense(E, W, cfg.init, name=p + "theta_f")(h)
            x_hat = _dense(n_in, E, cfg.init, name=p + "g_b")(theta_b)
            y_hat = _dense(n_out, E, cfg.init, name=p + "g_f")(theta_f)
            x = layers.Subtract(name=p + "residual")([x, x_hat])
            y = y_hat if y is None else layers.Add(name=p + "sum")([y, y_hat])
    return keras.Model(inputs, y, name=name)


def call_network(net, tv, ntv, x, training: bool):
    """One stateless call: x [n, L*D] -> y [n, O*D] (float32), updated ntv."""
    y, ntv = net.stateless_call(tv, ntv, x, training=training)
    return y.astype(jnp.float32), ntv