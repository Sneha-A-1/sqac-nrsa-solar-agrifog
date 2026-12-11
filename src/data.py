"""
Dataset construction for the SQAC + NRSA framework.

Two data sources are used:

  Dataset 1 (soil electro-chemical readings, ground truth):
      Mendeley Data - "Smart Agriculture and Plant Health Monitoring using IoT"
      DOI: 10.17632/65jxyrxv7b.1
      Columns used: Soil Moisture (%), Soil Temperature (C), Soil pH,
                    Water TDS (ppm)  ->  EC (mS/cm) = TDS / 640

  Dataset 2 (physical channel quality):
      Zenodo - "LoRaWAN based greenhouse monitoring datasets"
      DOI: 10.5281/zenodo.5793685   (paper: Sensors 22(4), 1326, 2022)
      Columns used: RSSI (dBm), SNR (dB), packet counters -> PER

If the raw files are present in data/raw/ they are used directly
(`load_real`). Otherwise a surrogate generator (`synthesize`) is used; its
marginal statistics are calibrated to the values reported for the two
datasets and to published LoRa field measurements in agricultural
environments (RSSI -50...-125 dBm, PER 0-15 %, EC-probe drift 0-8 % per
30 d). See data/README.md.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# agronomic urgency thresholds (physical units)
# ----------------------------------------------------------------------
TH = {
    "ec_hi": 4.0,        # mS/cm   salt stress
    "sm_lo": 15.0,       # %       critical drought
    "ph_lo": 4.8,        # -       acid degradation
    "ph_hi": 8.5,        # -       alkaline degradation
}

# per-sensor calibration noise std sigma_s (physical units), from datasheets
SIGMA = {"ec": 0.17, "sm": 1.45, "ph": 0.13}

RSSI_MIN, RSSI_MAX = -125.0, -50.0
DRIFT_MAX = 0.08          # 8 % over a 30-day deployment
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


# ----------------------------------------------------------------------
# channel model
# ----------------------------------------------------------------------
def sigma_of_rssi(rssi: np.ndarray, sensor: str) -> np.ndarray:
    """Measurement noise std as a function of link budget.

    sigma(RSSI) = sigma_s * (1 + kappa * (RSSI_max - RSSI) / (RSSI_max - RSSI_min))
    Degrading RSSI (longer path, wetter soil, EMI) inflates the effective
    quantisation + bit-error noise seen at the gateway.
    """
    kappa = 1.7
    q = (RSSI_MAX - rssi) / (RSSI_MAX - RSSI_MIN)
    return SIGMA[sensor] * (1.0 + kappa * np.clip(q, 0.0, 1.0))


def per_of_rssi(rssi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Packet error rate from RSSI (logistic fit to LoRa field campaigns)."""
    per = 0.15 / (1.0 + np.exp(-(-rssi - 97.0) / 5.5))
    per = per + rng.normal(0.0, 0.006, size=rssi.shape)
    return np.clip(per, 0.0, 0.15)


# ----------------------------------------------------------------------
# surrogate generator
# ----------------------------------------------------------------------
def _walk(rng, m, x0, tau, sd, lo, hi):
    """Mean-reverting (Ornstein-Uhlenbeck) soil state trajectory."""
    x = np.empty(m)
    x[0] = x0
    for k in range(1, m):
        x[k] = x[k - 1] + (x0 - x[k - 1]) / tau + rng.normal(0.0, sd)
    return np.clip(x, lo, hi)


def synthesize(n: int = 24000, seed: int = 42, n_nodes: int = 100,
               link_shift_db: float = 0.0, drift_scale: float = 1.0) -> pd.DataFrame:
    """Per-node 30-min sampled trajectories over a 30-day deployment.

    `link_shift_db` shifts the whole link budget (positive = shorter range /
    higher gain antennas / drier soil) and `drift_scale` scales the probe
    ageing rate. The two knobs define the three noise levels used in the
    evaluation.
    """
    rng = np.random.default_rng(seed)
    m = n // n_nodes
    parts = []

    for nd in range(n_nodes):
        dist = 25.0 + 375.0 * rng.random() ** 1.7                      # m to gateway
        t = np.arange(m)
        day = 2.0 * np.pi * t / 48.0                            # 48 samples / day

        # --- ground-truth soil state (Dataset 1 statistics) ---------
        sm = _walk(rng, m, rng.uniform(15.0, 36.0), 60.0, 0.55, 3.0, 46.0)
        sm = np.clip(sm - 1.6 * np.sin(day), 3.0, 46.0)          # dry-down cycle
        ec = _walk(rng, m, rng.uniform(0.7, 4.4), 90.0, 0.035, 0.15, 9.0)
        ph = _walk(rng, m, rng.uniform(5.3, 8.2), 120.0, 0.012, 3.9, 9.4)
        st = 25.0 + 6.5 * np.sin(day - 1.0) + _walk(rng, m, 0.0, 40.0, 0.25, -6, 6)

        # --- physical channel (Dataset 2 statistics) ----------------
        pl = 50.0 + 10.0 * 2.75 * np.log10(dist / 10.0)          # log-distance
        excess = 0.14 * sm + 4.0 * rng.random()                  # dielectric + siting loss, dB
        rssi = np.clip(-(pl + excess) + link_shift_db + rng.normal(0.0, 6.0, m),
                       RSSI_MIN, RSSI_MAX)
        per = per_of_rssi(rssi, rng)

        # --- probe drift since last calibration ---------------------
        # each node has its own recalibration period and phase, so packets of
        # every quality level are present throughout the deployment
        cal_period = rng.uniform(2.0, 9.0)                       # days
        age = ((t * 0.5 / 24.0) + rng.uniform(0.0, cal_period)) % cal_period
        tc = 0.0018 * np.abs(st - 25.0)                          # ADC/probe tempco
        drift = np.clip(drift_scale * (DRIFT_MAX * (age / 30.0) *
                        (0.6 + 0.8 * rng.random()) + tc), 0.0, DRIFT_MAX)

        parts.append(pd.DataFrame({
            "t": t, "node": nd, "dist_m": dist, "rssi_dbm": rssi, "per": per,
            "temp_c": st, "cal_age_d": age, "drift": drift,
            "ec_true": ec, "sm_true": sm, "ph_true": ph,
        }))

    df = pd.concat(parts).sort_values(["t", "node"]).reset_index(drop=True)
    return _impair(df, rng)


def load_real(mendeley_csv: str, zenodo_csv: str, seed: int = 42) -> pd.DataFrame:
    """Build the working dataset from the two downloaded raw files."""
    rng = np.random.default_rng(seed)
    soil = pd.read_csv(mendeley_csv)
    lora = pd.read_csv(zenodo_csv)

    soil = soil.rename(columns={c: c.strip().lower() for c in soil.columns})
    lora = lora.rename(columns={c: c.strip().lower() for c in lora.columns})

    n = len(soil)
    df = pd.DataFrame({
        "sm_true": soil.filter(like="moist").iloc[:, 0].to_numpy(float),
        "ph_true": soil.filter(like="ph").iloc[:, 0].to_numpy(float),
        "temp_c": soil.filter(like="temp").iloc[:, 0].to_numpy(float),
    })
    tds = soil.filter(like="tds").iloc[:, 0].to_numpy(float)
    df["ec_true"] = tds / 640.0                     # ppm -> mS/cm

    idx = rng.integers(0, len(lora), n)
    df["rssi_dbm"] = np.clip(lora.filter(like="rssi").iloc[idx, 0].to_numpy(float),
                             RSSI_MIN, RSSI_MAX)
    if lora.filter(like="per").shape[1]:
        df["per"] = np.clip(lora.filter(like="per").iloc[idx, 0].to_numpy(float), 0, .15)
    else:
        df["per"] = per_of_rssi(df["rssi_dbm"].to_numpy(), rng)
    df["node"] = rng.integers(0, 24, n)
    df["dist_m"] = np.nan
    df["cal_age_d"] = rng.integers(0, 31, n)
    tc = 0.0022 * np.abs(df["temp_c"].to_numpy() - 25.0)
    df["drift"] = np.clip(DRIFT_MAX * (df["cal_age_d"] / 30.0) *
                          (0.55 + 0.9 * rng.random(n)) + tc, 0.0, DRIFT_MAX)
    return _impair(df, rng)


# ----------------------------------------------------------------------
def _impair(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Apply the physical impairment model and the urgency labels."""
    n = len(df)
    per = df["per"].to_numpy()
    # residual bit errors in CRC-passing payloads produce impulsive outliers
    # whose rate scales with the packet error rate of the link
    spike = rng.random(n) < (0.12 * per / 0.15)
    df["spike"] = spike.astype(int)
    for s in ("ec", "sm", "ph"):
        sg = sigma_of_rssi(df["rssi_dbm"].to_numpy(), s)
        noise = rng.normal(0.0, 1.0, n) * sg
        bias = df["drift"].to_numpy() * df[f"{s}_true"].to_numpy()   # multiplicative drift
        imp = spike * rng.choice([-1.0, 1.0], n) * rng.uniform(3.0, 9.0, n) * sg
        df[f"{s}_sigma"] = sg
        df[f"{s}_meas"] = df[f"{s}_true"].to_numpy() + noise + bias + imp

    df["urgent"] = urgency(df["ec_true"], df["sm_true"], df["ph_true"]).astype(int)
    return df.reset_index(drop=True)


def urgency(ec, sm, ph, g_ec=0.0, g_sm=0.0, g_ph=0.0):
    """Agronomic urgency rule.

    g_* are absolute guard bands (same units as the parameter) that shift the
    decision boundary outward, i.e. the adaptive thresholds of Eq. (8):
        tau_adapt = tau_base -/+ beta (1 - SQI) sigma_s
    With g_* = 0 the rule reduces to the fixed agronomic thresholds.
    """
    ec = np.asarray(ec, float); sm = np.asarray(sm, float); ph = np.asarray(ph, float)
    return ((ec > TH["ec_hi"] - g_ec) |
            (sm < TH["sm_lo"] + g_sm) |
            (ph < TH["ph_lo"] + g_ph) |
            (ph > TH["ph_hi"] - g_ph))


def split(df: pd.DataFrame, seed: int = 42):
    """Chronological 70/15/15 split - the streams must stay time-ordered for
    the recursive filters to be meaningful."""
    tmax = df["t"].max() + 1
    a, b = int(0.70 * tmax), int(0.85 * tmax)
    tr = df[df["t"] < a]
    va = df[(df["t"] >= a) & (df["t"] < b)]
    te = df[df["t"] >= b]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
