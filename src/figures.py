"""Figures 2-5 of the paper, written to figures/ as 400-dpi PNG.

Fig. 1 (the framework diagram) is a drawn illustration and is kept as
figures/fig1_architecture.jpg.  Sizing targets one journal column (3.35 in).
"""

from __future__ import annotations
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, FIG = f"{ROOT}/results", f"{ROOT}/figures"
CW = 3.35
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 7.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "savefig.dpi": 400, "savefig.bbox": "tight", "lines.linewidth": 1.0,
})
LEVELS = ["L", "M", "H"]
SQI = {"L": 0.84, "M": 0.68, "H": 0.46}
GREY, RED = "#4d4d4d", "#c0392b"
POL_COL = {"FCFS": "#9e9e9e", "PRIO": "#5f6b7a", "QAS": "#3d3d3d", "NRSA": RED}


def _sched():
    d = pd.read_csv(f"{RES}/scheduling_raw.csv")
    return d.groupby(["level", "policy"]).mean(numeric_only=True)


# ----------------------------------------------------------------------
def fig2_cern_vs_sqi():
    """The classification error rate under noise versus mean SQI along a
    link-budget sweep."""
    d = pd.read_csv(f"{RES}/sweep_summary.csv")
    style = {"FIXED": ("s--", "#000000", "Fixed threshold"),
             "MEDIAN": ("^-.", "#7f7f7f", "Median + fixed"),
             "KALMAN": ("D:", "#3d6fb4", "Kalman + fixed"),
             "SQAC": ("o-", RED, "SQAC (proposed)")}
    fig, ax = plt.subplots(figsize=(CW, 2.2))
    for clf, (m, c, lab) in style.items():
        g = d[d.clf == clf].sort_values("sqi")
        ax.plot(g.sqi, g.cern, m, color=c, ms=3, label=lab,
                mfc=c if clf == "SQAC" else "none")
    ax.set_xlabel("Mean signal quality index, SQI")
    ax.set_ylabel("CERN (%)")
    ax.set_xlim(0.90, 0.33)
    ax.set_ylim(0, 25)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.legend(loc="upper left", ncol=2, handlelength=2.0)
    ax.text(0.97, 0.05, "degrading link budget →", transform=ax.transAxes,
            ha="right", fontsize=7)
    fig.savefig(f"{FIG}/fig2_cern_vs_sqi.png")
    plt.close(fig)


# ----------------------------------------------------------------------
def fig3_ablation_beta():
    """The ablation of the SQAC components and the sensitivity of SQAC to the
    guard-band coefficient beta (solid: F1-score, dotted: MUR)."""
    a = pd.read_csv(f"{RES}/ablation_summary.csv")
    b = pd.read_csv(f"{RES}/beta_sweep_summary.csv")
    b = b[b.split == "test"]
    steps = ["A0", "A1", "A2", "A3", "A4"]
    fig, ax = plt.subplots(2, 2, figsize=(CW, 3.0), sharex="col",
                           gridspec_kw=dict(hspace=0.15, wspace=0.42))
    for lvl, col, lab in (("M", GREY, "medium noise (SQI 0.68)"),
                          ("H", RED, "high noise (SQI 0.46)")):
        x = a[a.level == lvl].set_index("step").loc[steps]
        ax[0, 0].plot(range(5), x.f1, "s-", color=col, ms=3, label=lab)
        ax[1, 0].plot(range(5), x.miss, "s:", color=col, ms=3)
        y = b[b.level == lvl].sort_values("beta")
        ax[0, 1].plot(y.beta, y.f1, "o-", color=col, ms=2.5)
        ax[1, 1].plot(y.beta, y.miss, "o:", color=col, ms=2.5)
    for r in (0, 1):
        ax[r, 1].axvline(0.18, color="#999999", lw=0.6, ls="--")
    ax[1, 0].set_xticks(range(5)); ax[1, 0].set_xticklabels(steps)
    ax[1, 0].set_xlabel("Ablation step")
    ax[1, 1].set_xlabel("Guard-band coefficient β")
    ax[0, 0].set_ylabel("F1-score"); ax[1, 0].set_ylabel("MUR (%)")
    ax[0, 0].legend(loc="upper center", bbox_to_anchor=(1.15, 1.32), ncol=2)
    ax[0, 0].text(-0.38, 1.02, "a", transform=ax[0, 0].transAxes, weight="bold", fontsize=8.5)
    ax[0, 1].text(-0.38, 1.02, "b", transform=ax[0, 1].transAxes, weight="bold", fontsize=8.5)
    for axx in ax.flat:
        axx.margins(x=0.06, y=0.12)
    fig.savefig(f"{FIG}/fig3_ablation_beta.png")
    plt.close(fig)


# ----------------------------------------------------------------------
def fig4_tradeoff():
    """The trade-off between data quality and urgent-task latency of the four
    schedulers at three noise levels."""
    sm = _sched()
    mk = {"FCFS": "v", "PRIO": "^", "QAS": "D", "NRSA": "o"}
    name = {"FCFS": "FCFS", "PRIO": "Priority", "QAS": "QAS", "NRSA": "NRSA"}
    fig, ax = plt.subplots(figsize=(CW, 2.05))
    for p in ("FCFS", "PRIO", "QAS", "NRSA"):
        xs = [sm.loc[(l, p), "latency_urgent_ms"] for l in LEVELS]
        ys = [sm.loc[(l, p), "dqs_pct"] for l in LEVELS]
        ax.plot(xs, ys, "-", color=POL_COL[p], lw=0.7, zorder=1)
        for i, (xv, yv) in enumerate(zip(xs, ys)):
            ax.scatter(xv, yv, marker=mk[p], s=22, zorder=3,
                       color=POL_COL[p] if i < 2 else "white",
                       edgecolor=POL_COL[p], lw=0.9, alpha=[1, 0.6, 1][i])
    ax.set_xscale("log")
    ax.set_xticks([30, 50, 100, 200]); ax.set_xticklabels(["30", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("Urgent-task latency $L_u$ (ms, log scale)")
    ax.set_ylabel("DQS (%)")
    ax.set_ylim(85.5, 98.8); ax.set_yticks([86, 90, 94, 98]); ax.margins(x=0.08)
    for p, (xv, yv, ha) in {"NRSA": (29.5, 97.75, "left"), "QAS": (76, 93.0, "left"),
                            "PRIO": (33.5, 87.4, "left"), "FCFS": (178, 91.6, "right")}.items():
        ax.text(xv, yv, name[p], color=POL_COL[p], ha=ha, fontsize=7)
    ax.text(0.56, 0.05, "filled: SQI 0.84, 0.68\nopen: SQI 0.46", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7, color="#555555")
    fig.savefig(f"{FIG}/fig4_tradeoff.png")
    plt.close(fig)


# ----------------------------------------------------------------------
def fig5_fog_cost():
    """The fog processing time per task and the cluster utilisation of the
    three schedulers at three noise levels."""
    sm = _sched()
    fig, (a, b) = plt.subplots(1, 2, figsize=(CW, 1.95), gridspec_kw=dict(wspace=0.55))
    xb, w = np.arange(3), 0.27
    for k, p in enumerate(("FCFS", "QAS", "NRSA")):
        a.bar(xb + (k - 1) * w, [sm.loc[(l, p), "cpu_ms_per_task"] for l in LEVELS], w,
              color=POL_COL[p], edgecolor="k", lw=0.4, label=p)
        b.bar(xb + (k - 1) * w, [sm.loc[(l, p), "utilization_pct"] for l in LEVELS], w,
              color=POL_COL[p], edgecolor="k", lw=0.4)
    for xi, l in zip(xb, LEVELS):
        top = max(sm.loc[(l, "NRSA"), "cpu_ms_per_task"], sm.loc[(l, "QAS"), "cpu_ms_per_task"])
        a.text(xi + w, top + 0.8, f"{sm.loc[(l, 'NRSA'), 'recon_frac_pct']:.0f}%",
               ha="center", fontsize=7, color=RED)
    for axx in (a, b):
        axx.set_xticks(xb); axx.set_xticklabels([f"{SQI[l]:.2f}" for l in LEVELS])
        axx.set_xlabel("Mean SQI")
    a.set_ylabel("CPU per task (ms)"); a.set_ylim(0, 37); a.set_yticks([0, 10, 20, 30])
    b.set_ylabel("Utilisation (%)"); b.set_ylim(0, 105); b.set_yticks([0, 25, 50, 75, 100])
    fig.legend(*a.get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(0.55, 1.04), handlelength=1.2, columnspacing=1.0)
    a.text(-0.42, 1.0, "a", transform=a.transAxes, weight="bold", fontsize=8.5)
    b.text(-0.42, 1.0, "b", transform=b.transAxes, weight="bold", fontsize=8.5)
    fig.savefig(f"{FIG}/fig5_fog_cost.png")
    plt.close(fig)


def all_figures():
    os.makedirs(FIG, exist_ok=True)
    fig2_cern_vs_sqi()
    fig3_ablation_beta()
    fig4_tradeoff()
    fig5_fog_cost()


if __name__ == "__main__":
    all_figures()
    print("figures written to", FIG)
