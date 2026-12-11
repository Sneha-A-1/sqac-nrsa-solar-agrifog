"""Signal Quality Index (SQI) and the Kalman signal-reconstruction module."""

from __future__ import annotations
import numpy as np
import pandas as pd

from data import RSSI_MIN, RSSI_MAX, DRIFT_MAX

W1, W2, W3 = 0.40, 0.40, 0.20      # RSSI / PER / drift weights, sum = 1
PER_MAX = 0.15


def compute_sqi(df: pd.DataFrame) -> np.ndarray:
    """SQI in [0,1]:  1 = clean link and freshly calibrated probe."""
    r = (df["rssi_dbm"].to_numpy(float) - RSSI_MIN) / (RSSI_MAX - RSSI_MIN)
    p = 1.0 - df["per"].to_numpy(float) / PER_MAX
    d = 1.0 - df["drift"].to_numpy(float) / DRIFT_MAX
    sqi = W1 * np.clip(r, 0, 1) + W2 * np.clip(p, 0, 1) + W3 * np.clip(d, 0, 1)
    return np.clip(sqi, 0.0, 1.0)


def band(sqi: np.ndarray) -> np.ndarray:
    """Noise-level band used for the per-band reporting."""
    return np.where(sqi > 0.8, "low", np.where(sqi >= 0.5, "medium", "high"))


class ScalarKalman:
    """1-D Kalman filter for a single sensor stream (random-walk model).

    `gate` enables the SQI-gated robust update: a measurement whose
    normalised innovation exceeds `gate` standard deviations is treated as a
    bit-error outlier and only the prediction is retained. The gate needs the
    per-packet measurement variance, which is available only from the
    channel-quality model, so a channel-blind filter cannot apply it.
    """

    def __init__(self, q: float = 0.05, x0: float = 0.0, p0: float = 1.0,
                 gate: float = 0.0):
        self.q, self.x, self.p, self.gate = q, x0, p0, gate

    def update(self, z: float, r: float) -> float:
        # predict (H = 1, A = 1)
        self.p += self.q
        s = self.p + max(r, 1e-9)
        if self.gate and abs(z - self.x) > self.gate * np.sqrt(s):
            return self.x                      # reject impulsive outlier
        # correct
        k = self.p / s
        self.x += k * (z - self.x)
        self.p *= (1.0 - k)
        return self.x


def kalman_stream(values, sigmas, nodes, q: float = 0.05, gate: float = 0.0):
    """Per-node Kalman pass over an interleaved multi-node stream."""
    values = np.asarray(values, float)
    sigmas = np.asarray(sigmas, float)
    nodes = np.asarray(nodes)
    gates = np.broadcast_to(np.asarray(gate, float), values.shape)
    out = np.empty_like(values)
    filters: dict = {}
    for i, (z, s, nd) in enumerate(zip(values, sigmas, nodes)):
        f = filters.get(nd)
        if f is None:
            f = filters[nd] = ScalarKalman(q=q, x0=z, p0=s * s)
        f.gate = gates[i]
        out[i] = f.update(z, s * s)
    return out


def kalman_smooth_stream(values, sigmas, nodes, q: float = 0.05, w: int = 8,
                         gate: float = 0.0):
    """Fixed-lag forward-backward (RTS) smoother, per node.

    This is the reconstruction module invoked by NRSA for low-SQI packets: it
    buffers a short window of `w` samples and refines the causal estimate with
    a backward pass, which removes a further part of the measurement noise at
    the cost of extra memory and compute.
    """
    values = np.asarray(values, float)
    sigmas = np.asarray(sigmas, float)
    nodes = np.asarray(nodes)
    out = np.empty_like(values)
    for nd in np.unique(nodes):
        m = np.where(nodes == nd)[0]
        z, r = values[m], sigmas[m] ** 2
        gt = np.broadcast_to(np.asarray(gate, float), values.shape)[m]
        n = len(z)
        xf = np.empty(n); pf = np.empty(n)
        x, p = z[0], r[0]
        for i in range(n):
            p += q
            sv = p + max(r[i], 1e-9)
            if gt[i] and abs(z[i] - x) > gt[i] * np.sqrt(sv):
                xf[i], pf[i] = x, p
                continue
            k = p / sv
            x = x + k * (z[i] - x)
            p = p * (1.0 - k)
            xf[i], pf[i] = x, p
        xs = xf.copy()
        for i in range(n - 2, max(-1, n - 1 - 4 * w), -1):
            a = pf[i] / (pf[i] + q)
            xs[i] = xf[i] + a * (xs[i + 1] - xf[i])
        for i in range(n - 2, -1, -1):
            a = pf[i] / (pf[i] + q)
            xs[i] = xf[i] + a * (xs[i + 1] - xf[i])
        out[m] = xs
    return out


def median_stream(values, nodes, w: int = 5):
    """Causal running median of width `w`, per node."""
    values = np.asarray(values, float)
    nodes = np.asarray(nodes)
    out = np.empty_like(values)
    buf: dict = {}
    for i, (v, nd) in enumerate(zip(values, nodes)):
        b = buf.setdefault(nd, [])
        b.append(v)
        if len(b) > w:
            b.pop(0)
        out[i] = float(np.median(b))
    return out
