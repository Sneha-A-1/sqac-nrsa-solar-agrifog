"""Urgency classifiers operating on channel-impaired sensor packets.

Baselines
  B1 FIXED   : agronomic thresholds applied to the raw received value
  B2 MEDIAN  : causal running median (w = 5) + fixed thresholds
  B3 KALMAN  : per-node scalar Kalman filter + fixed thresholds

Proposed
  SQAC       : drift removal, channel-matched and PER-gated Kalman update,
               SQI-driven guard band (Eqs. 5-8 of the paper)
"""

from __future__ import annotations
import numpy as np
import pandas as pd

from data import SIGMA, urgency
from sqi import PER_MAX, compute_sqi, kalman_stream, median_stream

BETA = 0.18          # guard-band coefficient beta (Eq. 8)
GAMMA_LO, GAMMA_HI = 2.2, 6.0   # innovation gate limits (std. deviations)
CH = ("ec", "sm", "ph")
# process-noise variance of the random-walk state model, per channel
# (selected on the validation split; identical for the baseline and SQAC)
Q = {"ec": 0.0015, "sm": 0.35, "ph": 0.0002}


def _cols(df, suffix):
    return [df[f"{c}_{suffix}"].to_numpy(float) for c in CH]


def fixed(df: pd.DataFrame) -> np.ndarray:
    ec, sm, ph = _cols(df, "meas")
    return urgency(ec, sm, ph).astype(int)


def median_fixed(df: pd.DataFrame) -> np.ndarray:
    nd = df["node"].to_numpy()
    v = [median_stream(df[f"{c}_meas"], nd, w=5) for c in CH]
    return urgency(*v).astype(int)


def kalman_fixed(df: pd.DataFrame) -> np.ndarray:
    """B3: Kalman filter with the *nominal* datasheet measurement variance.

    A channel-blind gateway cannot know the per-packet measurement variance,
    because that requires the RSSI/PER-derived noise model introduced here; it
    therefore has to assume the nominal calibration value sigma_s.
    """
    nd = df["node"].to_numpy()
    n = len(df)
    v = [kalman_stream(df[f"{c}_meas"], np.full(n, SIGMA[c]), nd, q=Q[c])
         for c in CH]
    return urgency(*v).astype(int)


def sqac(df: pd.DataFrame, beta: float = BETA, drift: bool = True,
         channel_var: bool = True, per_gate: bool = True,
         guard_band: bool = True):
    """Proposed classifier. Returns (labels, sqi, corrected values).

    The four switches turn off one component each and are used only for the
    ablation of Fig. 3a (A0 = all off = KALMAN baseline, A1 + drift removal,
    A2 + channel-matched variance, A3 + PER gate, A4 + guard band = SQAC).
    The defaults give the full method of Eqs. (5)-(8).
    """
    s = compute_sqi(df)
    nd = df["node"].to_numpy()
    n = len(df)
    # Eq. 7 - PER-adaptive innovation gate: a clean link carries no bit-error
    # risk, so the gate is effectively open; a lossy link tightens it
    gate = GAMMA_LO + (GAMMA_HI - GAMMA_LO) * \
        (1.0 - np.clip(df["per"].to_numpy(float) / PER_MAX, 0.0, 1.0))
    corr = {}
    for c in CH:
        # Eq. 5 - remove the deterministic drift bias and take the measurement
        # variance from the channel; Eq. 6 - Kalman-smooth the residual
        x = df[f"{c}_meas"].to_numpy(float)
        if drift:
            x = x / (1.0 + df["drift"].to_numpy(float))
        if channel_var:
            r = df[f"{c}_sigma"].to_numpy(float) * (1.6 - 0.6 * s)
        else:
            r = np.full(n, SIGMA[c])
        if per_gate:
            corr[c] = kalman_stream(x, r, nd, q=Q[c], gate=gate)
        else:
            corr[c] = kalman_stream(x, r, nd, q=Q[c])
    # Eq. 8 - the guard band grows as the link degrades, scaled by the
    # physical measurement uncertainty of each channel
    b = beta if guard_band else 0.0
    g = {c: b * (1.0 - s) * df[f"{c}_sigma"].to_numpy(float) for c in CH}
    lab = urgency(corr["ec"], corr["sm"], corr["ph"],
                  g_ec=g["ec"], g_sm=g["sm"], g_ph=g["ph"]).astype(int)
    return lab, s, corr
