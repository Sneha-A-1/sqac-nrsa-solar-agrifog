"""Tables 1-3 of the paper, written to tables/ as CSV and Markdown."""

from __future__ import annotations
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, TAB = f"{ROOT}/results", f"{ROOT}/tables"
LEVELS = ["L", "M", "H"]
CLFS = ["FIXED", "MEDIAN", "KALMAN", "SQAC"]
NAMES = {"FIXED": "Fixed", "MEDIAN": "Median", "KALMAN": "Kalman", "SQAC": "SQAC"}


def _write(df, name, title, note):
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(f"{TAB}/{name}.csv")
    with open(f"{TAB}/{name}.md", "w") as f:
        f.write(f"**{title}**\n\n{df.to_markdown()}\n\n{note}\n")


def all_tables():
    c = pd.read_csv(f"{RES}/classification_raw.csv").groupby(["clf", "level"]).mean(numeric_only=True)
    t1 = pd.DataFrame({f"{l} {k}": [round(c.loc[(n, l), m], r) for n in CLFS]
                       for l in LEVELS for k, m, r in (("F1", "f1", 3), ("MUR", "miss", 1))},
                      index=[NAMES[n] for n in CLFS])
    _write(t1, "table1_f1_mur",
           "Table 1 - The urgent-class F1-score and missed-urgency rate of the four classifiers at three noise levels.",
           "Note: MUR in %; mean of 10 seeds; L, M, H = mean SQI 0.84, 0.68, 0.46.")
    t2 = pd.DataFrame({f"{l} {k}": [round(c.loc[(n, l), m], 3) for n in CLFS]
                       for l in LEVELS for k, m in (("P", "precision"), ("R", "recall"))},
                      index=[NAMES[n] for n in CLFS])
    _write(t2, "table2_precision_recall",
           "Table 2 - The urgent-class precision and recall of the four classifiers at three noise levels.",
           "Note: P - precision, R - recall; mean of 10 seeds.")
    s = pd.read_csv(f"{RES}/scheduling_raw.csv").groupby(["policy", "level"]).mean(numeric_only=True)
    pols = ["FCFS", "QAS", "NRSA"]
    t3 = pd.DataFrame({f"{k} {l}": [round(s.loc[(p, l), m], 1) for p in pols]
                       for k, m in (("DQS", "dqs_pct"), ("Lu", "latency_urgent_ms"), ("Eq", "eq_mj"))
                       for l in LEVELS}, index=pols)
    _write(t3, "table3_scheduling_energy",
           "Table 3 - The data quality, urgent latency and energy per quality-weighted packet of the three schedulers at three noise levels.",
           "Note: DQS in %, Lu in ms and Eq in mJ; L, M and H - low, medium and high noise; mean of 10 seeds. "
           "Urgency priority equals FCFS in DQS and Eq (see results/scheduling_summary.csv).")
    return t1, t2, t3


if __name__ == "__main__":
    for t in all_tables():
        print(t, "\n")
