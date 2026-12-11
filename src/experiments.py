"""Full evaluation: 3 noise levels x 10 seeded repetitions, Wilcoxon tests, CSVs.

Noise levels (link budget shift / probe ageing scale):
    L  mean SQI ~ 0.84   clean links, freshly calibrated probes
    M  mean SQI ~ 0.68   nominal field deployment
    H  mean SQI ~ 0.46   long range, wet soil, aged probes

Also: link-budget sweep (Fig. 2), SQAC ablation and beta sensitivity (Fig. 3),
the gateway energy model of Eq. (12) (Table 3) and per-SQI-band errors.
"""

from __future__ import annotations
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(__file__))

import classifiers as C
from data import split, synthesize
from metrics import ci95, cern, dqs, miss_rate, prf
from scheduler import arrival_process, simulate
from sqi import band, compute_sqi, kalman_smooth_stream, kalman_stream

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
REPS = 10
BASE_SEED = 42
CH = ("ec", "sm", "ph")
CLASSIFIERS = ("FIXED", "MEDIAN", "KALMAN", "SQAC")
POLICIES = ("FCFS", "PRIO", "QAS", "NRSA")
LEVELS = {"L": (14.0, 0.5), "M": (0.0, 1.0), "H": (-13.0, 1.6)}
# gateway energy model, Eq. (12): measured Raspberry Pi 4 idle / max power [16]
P_IDLE_W, P_MAX_W, N_FOG = 2.7, 6.4, 5
SCHED_METRICS = ("energy_j", "eq_mj", "dqs_pct", "latency_ms", "latency_urgent_ms", "latency_p95_ms",
                 "exec_time_s", "utilization_pct", "cpu_ms_per_task",
                 "recon_frac_pct", "recon_overhead_ms")


SWEEP = [(18.0, 0.4), (12.0, 0.6), (6.0, 0.8), (0.0, 1.0),
         (-6.0, 1.2), (-12.0, 1.5), (-18.0, 1.8)]


def gateway_energy(m: dict, n_tasks: int) -> dict:
    """Eq. (12): E = N P_idle T_exec + (P_max - P_idle) sum_j B_j, and the
    energy per quality-weighted packet E_q = E / (M mean DQS)."""
    busy_s = m["cpu_ms_per_task"] * n_tasks / 1000.0
    e = N_FOG * P_IDLE_W * m["exec_time_s"] + (P_MAX_W - P_IDLE_W) * busy_s
    return {"energy_j": e,
            "eq_mj": 1000.0 * e / (n_tasks * m["dqs_pct"] / 100.0)}


def sweep(reps: int = 3):
    """Link-budget sweep: CERN and F1 as functions of the mean SQI.

    This is the electronic-system performance curve of the classification
    layer, analogous to a BER-vs-SNR characteristic.
    """
    rows = []
    for shift, dscale in SWEEP:
        for rep in range(reps):
            seed = BASE_SEED + rep
            df = synthesize(n=24000, seed=seed, link_shift_db=shift,
                            drift_scale=dscale)
            _, _, te = split(df, seed=seed)
            y = te["urgent"].to_numpy(int)
            preds = {"FIXED": C.fixed(te), "MEDIAN": C.median_fixed(te),
                     "KALMAN": C.kalman_fixed(te)}
            lab, s, _ = C.sqac(te)
            preds["SQAC"] = lab
            for n in CLASSIFIERS:
                p, r, f1 = prf(y, preds[n])
                rows.append(dict(shift_db=shift, drift_scale=dscale, rep=rep,
                                 clf=n, sqi=float(s.mean()), f1=f1,
                                 cern=cern(y, preds[n]),
                                 miss=miss_rate(y, preds[n])))
    d = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    d.to_csv(f"{RES}/sweep_raw.csv", index=False)
    g = d.groupby(["clf", "shift_db"]).mean(numeric_only=True).round(4).reset_index()
    g.to_csv(f"{RES}/sweep_summary.csv", index=False)
    return g


def run(reps: int = REPS):
    rows_cls, rows_sch, scatter, rows_band = [], [], [], []

    for lvl, (shift, dscale) in LEVELS.items():
        for rep in range(reps):
            seed = BASE_SEED + rep
            df = synthesize(n=24000, seed=seed, link_shift_db=shift,
                            drift_scale=dscale)
            _, _, te = split(df, seed=seed)
            y = te["urgent"].to_numpy(int)

            preds = {"FIXED": C.fixed(te),
                     "MEDIAN": C.median_fixed(te),
                     "KALMAN": C.kalman_fixed(te)}
            lab, s, corr = C.sqac(te)
            preds["SQAC"] = lab

            for name in CLASSIFIERS:
                p, r, f1 = prf(y, preds[name])
                rows_cls.append(dict(level=lvl, rep=rep, clf=name, precision=p,
                                     recall=r, f1=f1, cern=cern(y, preds[name]),
                                     miss=miss_rate(y, preds[name]),
                                     false_urgent_per_1000=1000.0 * float(
                                         ((preds[name] == 1) & (y == 0)).mean()),
                                     sqi_mean=float(s.mean())))
            # per-packet SQI bands (> 0.8, 0.5-0.8, < 0.5), all seeds
            b = band(s)
            for name in ("KALMAN", "SQAC"):
                for bb in ("low", "medium", "high"):
                    msk = b == bb
                    if msk.any():
                        rows_band.append(dict(level=lvl, rep=rep, clf=name,
                                              noise_band=bb, n=int(msk.sum()),
                                              errors=int((preds[name][msk] != y[msk]).sum())))

            # ---- fog scheduling ---------------------------------------
            # delivered-output fidelity of the four possible processing paths
            nd = te["node"].to_numpy()
            d_raw = np.mean([dqs(te[f"{c}_meas"], te[f"{c}_true"])
                             for c in CH], axis=0)                  # no processing
            d_uni = np.mean([dqs(kalman_stream(te[f"{c}_meas"], te[f"{c}_sigma"],
                                               nd, q=C.Q[c]), te[f"{c}_true"])
                             for c in CH], axis=0)                  # uniform pass
            d_cheap = np.mean([dqs(corr[c], te[f"{c}_true"])
                               for c in CH], axis=0)                # single-pass KF
            d_full = np.mean([dqs(kalman_smooth_stream(
                te[f"{c}_meas"].to_numpy() / (1 + te["drift"].to_numpy()),
                te[f"{c}_sigma"].to_numpy() * (1.6 - 0.6 * s), nd, q=C.Q[c]),
                te[f"{c}_true"]) for c in CH], axis=0)              # KF + RTS bank

            arr = arrival_process(len(te), seed=seed)
            paths = {"FCFS": (d_raw, d_raw), "PRIO": (d_raw, d_raw),
                     "QAS": (d_uni, d_uni), "NRSA": (d_cheap, d_full)}
            for pol in POLICIES:
                lo, hi = paths[pol]
                m = simulate(pol, arr, s, preds["SQAC"], lo, hi, seed=seed)
                m.update(gateway_energy(m, len(te)))
                m.update(level=lvl, rep=rep)
                rows_sch.append(m)

            if rep == 0:
                scatter.append(pd.DataFrame({
                    "level": lvl, "node": nd, "sqi": s,
                    "err_fixed": (preds["FIXED"] != y).astype(int),
                    "err_kalman": (preds["KALMAN"] != y).astype(int),
                    "err_sqac": (preds["SQAC"] != y).astype(int)}))

    cls = pd.DataFrame(rows_cls)
    sch = pd.DataFrame(rows_sch)
    sca = pd.concat(scatter, ignore_index=True)
    bnd = pd.DataFrame(rows_band)

    os.makedirs(RES, exist_ok=True)
    cls.to_csv(f"{RES}/classification_raw.csv", index=False)
    sch.to_csv(f"{RES}/scheduling_raw.csv", index=False)
    sca.to_csv(f"{RES}/per_packet_errors_seed0.csv", index=False)
    bnd.to_csv(f"{RES}/sqi_band_errors_raw.csv", index=False)
    g = bnd.groupby(["clf", "noise_band"])[["n", "errors"]].sum()
    g["error_pct"] = 100.0 * g.errors / g.n
    red = (1.0 - g.loc["SQAC", "error_pct"] / g.loc["KALMAN", "error_pct"]) * 100.0
    pd.DataFrame({"kalman_error_pct": g.loc["KALMAN", "error_pct"],
                  "sqac_error_pct": g.loc["SQAC", "error_pct"],
                  "sqac_reduction_vs_kalman_pct": red}).round(2) \
        .to_csv(f"{RES}/sqi_band_summary.csv")
    cls.groupby(["level", "clf"]).mean(numeric_only=True).round(4) \
       .to_csv(f"{RES}/classification_summary.csv")
    sch.groupby(["level", "policy"]).mean(numeric_only=True).round(3) \
       .to_csv(f"{RES}/scheduling_summary.csv")

    # ------------------------------------------------------------------
    out = {"reps": reps, "levels": {k: {"link_shift_db": v[0], "drift_scale": v[1]}
                                    for k, v in LEVELS.items()}}
    for lvl in LEVELS:
        c = cls[cls.level == lvl]
        s_ = sch[sch.level == lvl]
        out[lvl] = {
            "sqi_mean": round(float(c.sqi_mean.mean()), 3),
            "classification": {
                n: {"f1": round(float(c[c.clf == n].f1.mean()), 4),
                    "f1_ci95": round(float(ci95(c[c.clf == n].f1)), 4),
                    "precision": round(float(c[c.clf == n].precision.mean()), 4),
                    "recall": round(float(c[c.clf == n].recall.mean()), 4),
                    "cern": round(float(c[c.clf == n].cern.mean()), 3),
                    "false_urgent_per_1000": round(float(
                        c[c.clf == n].false_urgent_per_1000.mean()), 1),
                    "miss": round(float(c[c.clf == n].miss.mean()), 3)}
                for n in CLASSIFIERS},
            "scheduling": {
                p: {k: round(float(s_[s_.policy == p][k].mean()), 3)
                    for k in SCHED_METRICS} for p in POLICIES},
        }
        out[lvl]["cern_reduction_pct"] = round(
            100 * (out[lvl]["classification"]["FIXED"]["cern"] -
                   out[lvl]["classification"]["SQAC"]["cern"]) /
            out[lvl]["classification"]["FIXED"]["cern"], 2)
        out[lvl]["dqs_gain_vs_fcfs_pp"] = round(
            out[lvl]["scheduling"]["NRSA"]["dqs_pct"] -
            out[lvl]["scheduling"]["FCFS"]["dqs_pct"], 2)

    def pv(a, b):
        return float(wilcoxon(a, b).pvalue)

    cH, sH = cls[cls.level == "H"], sch[sch.level == "H"]
    out["wilcoxon_high_noise"] = {
        "f1_sqac_vs_fixed": pv(cH[cH.clf == "SQAC"].f1.to_numpy(),
                               cH[cH.clf == "FIXED"].f1.to_numpy()),
        "f1_sqac_vs_median": pv(cH[cH.clf == "SQAC"].f1.to_numpy(),
                                cH[cH.clf == "MEDIAN"].f1.to_numpy()),
        "f1_sqac_vs_kalman": pv(cH[cH.clf == "SQAC"].f1.to_numpy(),
                                cH[cH.clf == "KALMAN"].f1.to_numpy()),
        "dqs_nrsa_vs_qas": pv(sH[sH.policy == "NRSA"].dqs_pct.to_numpy(),
                              sH[sH.policy == "QAS"].dqs_pct.to_numpy()),
        "dqs_nrsa_vs_fcfs": pv(sH[sH.policy == "NRSA"].dqs_pct.to_numpy(),
                               sH[sH.policy == "FCFS"].dqs_pct.to_numpy()),
        "lat_nrsa_vs_fcfs": pv(sH[sH.policy == "NRSA"].latency_ms.to_numpy(),
                               sH[sH.policy == "FCFS"].latency_ms.to_numpy()),
    }

    # dataset statistics (nominal level, seed 42)
    df0 = synthesize(n=24000, seed=BASE_SEED)
    s0 = compute_sqi(df0)
    b0 = band(s0)
    out["dataset"] = {
        "records": int(len(df0)), "nodes": int(df0.node.nunique()),
        "span_days": round(float(df0.t.max() * 0.5 / 24.0), 1),
        "rssi_mean_dbm": round(float(df0.rssi_dbm.mean()), 1),
        "rssi_range_dbm": [round(float(df0.rssi_dbm.min()), 1),
                           round(float(df0.rssi_dbm.max()), 1)],
        "per_mean_pct": round(100 * float(df0.per.mean()), 2),
        "per_max_pct": round(100 * float(df0.per.max()), 2),
        "drift_mean_pct": round(100 * float(df0.drift.mean()), 2),
        "sqi_mean": round(float(s0.mean()), 3), "sqi_std": round(float(s0.std()), 3),
        "ec_mean_mScm": round(float(df0.ec_true.mean()), 2),
        "sm_mean_pct": round(float(df0.sm_true.mean()), 2),
        "ph_mean": round(float(df0.ph_true.mean()), 2),
        "temp_mean_c": round(float(df0.temp_c.mean()), 1),
        "urgent_pct": round(100 * float(df0.urgent.mean()), 2),
        "band_pct": {x: round(100 * float((b0 == x).mean()), 1)
                     for x in ("low", "medium", "high")},
        "test_records": int(len(split(df0)[2])),
    }

    with open(f"{RES}/summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


# ----------------------------------------------------------------------
ABLATION = [("A0", dict(drift=False, channel_var=False, per_gate=False, guard_band=False)),
            ("A1", dict(drift=True, channel_var=False, per_gate=False, guard_band=False)),
            ("A2", dict(drift=True, channel_var=True, per_gate=False, guard_band=False)),
            ("A3", dict(drift=True, channel_var=True, per_gate=True, guard_band=False)),
            ("A4", dict())]
BETAS = (0.0, 0.06, 0.12, 0.18, 0.24, 0.30, 0.40, 0.50)


def ablation_and_beta(reps: int = REPS):
    """Fig. 3: (a) SQAC components added one at a time, (b) guard-band
    coefficient beta on the validation and test splits."""
    rows_a, rows_b = [], []
    for lvl in ("M", "H"):
        shift, dscale = LEVELS[lvl]
        for rep in range(reps):
            seed = BASE_SEED + rep
            df = synthesize(n=24000, seed=seed, link_shift_db=shift,
                            drift_scale=dscale)
            _, va, te = split(df, seed=seed)
            y = te["urgent"].to_numpy(int)
            for step, kw in ABLATION:
                lab = C.sqac(te, **kw)[0]
                _, _, f1 = prf(y, lab)
                rows_a.append(dict(level=lvl, rep=rep, step=step, f1=f1,
                                   miss=miss_rate(y, lab)))
            for part, d in (("validation", va), ("test", te)):
                yy = d["urgent"].to_numpy(int)
                for b in BETAS:
                    lab = C.sqac(d, beta=b)[0]
                    _, _, f1 = prf(yy, lab)
                    rows_b.append(dict(level=lvl, rep=rep, split=part, beta=b,
                                       f1=f1, miss=miss_rate(yy, lab)))
    a, bt = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    os.makedirs(RES, exist_ok=True)
    a.to_csv(f"{RES}/ablation_raw.csv", index=False)
    bt.to_csv(f"{RES}/beta_sweep_raw.csv", index=False)
    sa = a.groupby(["level", "step"])[["f1", "miss"]].mean().round(4)
    sa.to_csv(f"{RES}/ablation_summary.csv")
    bt.groupby(["level", "split", "beta"])[["f1", "miss"]].mean().round(4) \
      .to_csv(f"{RES}/beta_sweep_summary.csv")
    p = {}
    for lvl in ("M", "H"):
        x = a[a.level == lvl]
        f = lambda st, k: x[x.step == st].sort_values("rep")[k].to_numpy()
        p[lvl] = {"f1_A1_vs_A0": float(wilcoxon(f("A1", "f1"), f("A0", "f1")).pvalue),
                  "f1_A2_vs_A1": float(wilcoxon(f("A2", "f1"), f("A1", "f1")).pvalue)}
    with open(f"{RES}/ablation_wilcoxon.json", "w") as fh:
        json.dump(p, fh, indent=2)
    return sa


if __name__ == "__main__":
    sweep()
    r = run()
    for lvl in LEVELS:
        print(f"\n=== level {lvl}  (mean SQI {r[lvl]['sqi_mean']}) ===")
        for n, v in r[lvl]["classification"].items():
            print(f"  {n:7s} F1={v['f1']:.3f} P={v['precision']:.3f} "
                  f"R={v['recall']:.3f} CERN={v['cern']:.2f} miss={v['miss']:.2f}")
        for p, v in r[lvl]["scheduling"].items():
            print(f"  {p:5s} DQS={v['dqs_pct']:.2f} lat={v['latency_ms']:.1f} "
                  f"latU={v['latency_urgent_ms']:.1f} exec={v['exec_time_s']:.2f} "
                  f"util={v['utilization_pct']:.1f} cpu/task={v['cpu_ms_per_task']:.1f} "
                  f"recon={v['recon_frac_pct']:.0f}%")
        print("  CERN reduction %", r[lvl]["cern_reduction_pct"],
              "| DQS gain pp", r[lvl]["dqs_gain_vs_fcfs_pp"])
    print("\nWilcoxon (H):", json.dumps(r["wilcoxon_high_noise"], indent=2))
    print("\nDataset:", json.dumps(r["dataset"], indent=2))
