"""Compare the regenerated results with the values printed in the paper.

Prints one line per quoted number and exits with status 1 if any differs by
more than the rounding of the paper.
"""

from __future__ import annotations
import json
import os
import sys

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = f"{ROOT}/results"

# (description, value in paper, decimals printed in the paper, getter)
def checks():
    c = pd.read_csv(f"{RES}/classification_raw.csv").groupby(["clf", "level"]).mean(numeric_only=True)
    s = pd.read_csv(f"{RES}/scheduling_raw.csv").groupby(["policy", "level"]).mean(numeric_only=True)
    a = pd.read_csv(f"{RES}/ablation_summary.csv").set_index(["level", "step"])
    b = pd.read_csv(f"{RES}/beta_sweep_summary.csv").set_index(["level", "split", "beta"])
    bd = pd.read_csv(f"{RES}/sqi_band_summary.csv").set_index("noise_band")
    sw = pd.read_csv(f"{RES}/sweep_summary.csv")
    L = []
    paper_t1 = {"FIXED": [0.765, 17.3, 0.688, 18.8, 0.608, 19.6], "MEDIAN": [0.860, 11.0, 0.818, 12.2, 0.761, 13.7],
                "KALMAN": [0.886, 8.7, 0.828, 10.8, 0.747, 13.9], "SQAC": [0.895, 8.3, 0.855, 9.1, 0.795, 10.1]}
    for n, v in paper_t1.items():
        for i, l in enumerate("LMH"):
            L.append((f"Table 1 {n} {l} F1", v[2 * i], 3, c.loc[(n, l), "f1"]))
            L.append((f"Table 1 {n} {l} MUR %", v[2 * i + 1], 1, c.loc[(n, l), "miss"]))
    paper_t2 = {"FIXED": [0.713, 0.827, 0.598, 0.812, 0.490, 0.804], "MEDIAN": [0.833, 0.890, 0.766, 0.878, 0.682, 0.863],
                "KALMAN": [0.861, 0.913, 0.774, 0.892, 0.661, 0.861], "SQAC": [0.875, 0.917, 0.809, 0.909, 0.714, 0.899]}
    for n, v in paper_t2.items():
        for i, l in enumerate("LMH"):
            L.append((f"Table 2 {n} {l} precision", v[2 * i], 3, c.loc[(n, l), "precision"]))
            L.append((f"Table 2 {n} {l} recall", v[2 * i + 1], 3, c.loc[(n, l), "recall"]))
    paper_t3 = {"FCFS": [92.9, 90.4, 86.9, 188.8, 193.6, 192.0, 197.3, 202.9, 210.9],
                "QAS": [96.8, 95.4, 93.6, 32.2, 40.7, 71.0, 177.7, 189.8, 207.0],
                "NRSA": [97.2, 96.9, 96.1, 27.3, 32.9, 41.7, 172.2, 184.7, 201.2]}
    for p, v in paper_t3.items():
        for j, (k, m) in enumerate((("DQS %", "dqs_pct"), ("Lu ms", "latency_urgent_ms"), ("Eq mJ", "eq_mj"))):
            for i, l in enumerate("LMH"):
                L.append((f"Table 3 {p} {l} {k}", v[3 * j + i], 1, s.loc[(p, l), m]))
    for l, f1, mur in (("H", [0.747, 0.776, 0.801], [None, None, 14.8]),):
        for st, v in zip(("A0", "A1", "A2"), f1):
            L.append((f"Fig. 3a {l} {st} F1", v, 3, a.loc[(l, st), "f1"]))
    L += [("Fig. 3a H A2 MUR %", 14.8, 1, a.loc[("H", "A2"), "miss"]),
          ("Fig. 3a H A3 MUR %", 13.1, 1, a.loc[("H", "A3"), "miss"]),
          ("Fig. 3a H A4 MUR %", 10.1, 1, a.loc[("H", "A4"), "miss"]),
          ("Fig. 3a M A3 MUR %", 10.6, 1, a.loc[("M", "A3"), "miss"]),
          ("Fig. 3a M A4 MUR %", 9.1, 1, a.loc[("M", "A4"), "miss"]),
          ("Fig. 3b H beta=0 MUR %", 13.1, 1, b.loc[("H", "test", 0.0), "miss"]),
          ("Fig. 3b H beta=0.5 MUR %", 6.6, 1, b.loc[("H", "test", 0.5), "miss"]),
          ("Fig. 3b H F1 cost beta 0->0.5", 0.029, 3, b.loc[("H", "test", 0.0), "f1"] - b.loc[("H", "test", 0.5), "f1"]),
          ("Sec. 3.1 band SQI>0.8 reduction %", 9.9, 1, bd.loc["low", "sqac_reduction_vs_kalman_pct"]),
          ("Sec. 3.1 band 0.5-0.8 reduction %", 19.0, 1, bd.loc["medium", "sqac_reduction_vs_kalman_pct"]),
          ("Sec. 3.1 band SQI<0.5 reduction %", 18.6, 1, bd.loc["high", "sqac_reduction_vs_kalman_pct"]),
          ("Sec. 3.1 false urgent/1000 FIXED H", 130.8, 1, c.loc[("FIXED", "H"), "false_urgent_per_1000"]),
          ("Sec. 3.1 false urgent/1000 KALMAN H", 69.3, 1, c.loc[("KALMAN", "H"), "false_urgent_per_1000"]),
          ("Sec. 3.1 false urgent/1000 SQAC H", 56.5, 1, c.loc[("SQAC", "H"), "false_urgent_per_1000"]),
          ("Fig. 2 SQAC CERN max %", 9.5, 1, sw[sw.clf == "SQAC"].cern.max()),
          ("Fig. 2 SQAC CERN min %", 3.2, 1, sw[sw.clf == "SQAC"].cern.min()),
          ("Fig. 2 FIXED CERN max %", 18.7, 1, sw[sw.clf == "FIXED"].cern.max()),
          ("Sec. 3.2 NRSA CPU/task L ms", 22.0, 1, s.loc[("NRSA", "L"), "cpu_ms_per_task"]),
          ("Sec. 3.2 NRSA reconstructed L %", 27, 0, s.loc[("NRSA", "L"), "recon_frac_pct"]),
          ("Sec. 3.2 NRSA reconstructed H %", 97, 0, s.loc[("NRSA", "H"), "recon_frac_pct"]),
          ("Sec. 3.2 NRSA p95 latency L ms", 46.5, 1, s.loc[("NRSA", "L"), "latency_p95_ms"]),
          ("Sec. 3.2 NRSA p95 latency H ms", 188.2, 1, s.loc[("NRSA", "H"), "latency_p95_ms"]),
          ("Sec. 3.2 NRSA utilisation H %", 90.9, 1, s.loc[("NRSA", "H"), "utilization_pct"])]
    for i, l in enumerate("LMH"):
        L.append((f"Sec. 3.2 NRSA Eq below FCFS {l} %", [12.7, 9.0, 4.6][i], 1,
                  100 * (1 - s.loc[("NRSA", l), "eq_mj"] / s.loc[("FCFS", l), "eq_mj"])))
    return L


def main():
    bad = 0
    for name, paper, dec, got in checks():
        ok = abs(round(float(got), dec) - paper) <= 10 ** (-dec) * 0.5 + 1e-9
        bad += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {name:40s} paper {paper:<8} code {round(float(got), dec)}")
    print(f"\n{len(checks()) - bad} of {len(checks())} quoted numbers reproduced.")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
