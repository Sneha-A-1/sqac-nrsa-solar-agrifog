"""Fog-layer scheduling simulator (online, per-node queues).

Fog nodes are heterogeneous gateway-class processors with relative capacity
`SPEED`. Every task carries the urgency label and the SQI produced by Layer 2.

  FCFS : arrival order, capacity-blind cyclic placement, no reconstruction
  PRIO : urgency-first local queues, capacity-blind cyclic placement,
         no reconstruction
  QAS  : quality-aware baseline - least-completion-time placement and a
         uniform Kalman pass applied to *every* task (uniform effort)
  NRSA : proposed - SQI-weighted local queues, capacity-matched
         least-completion-time placement, and reconstruction effort
         allocated only where the SQI is low (Eqs. 9-10)

Reported quantities: mean / 95th-percentile task latency, execution time
(makespan of the fog cluster), resource utilisation, and mean Data Quality
Score of the delivered output.
"""

from __future__ import annotations
import heapq
import numpy as np

BASE_MS = 24.0                                    # nominal service demand
SPEED = np.array([0.70, 0.85, 1.00, 1.20, 1.50])  # relative node capacity
ALPHA = 0.55                                      # reconstruction effort coeff.
SQI_RECON = 0.80                                  # NRSA reconstruction trigger
W_U, W_Q = 0.65, 0.35                             # NRSA ordering weights


def service_ms(sqi: float, recon: float, speed: float) -> float:
    """Eq. 9 - allocated effort inflates the service demand of noisy packets."""
    return BASE_MS * (1.0 + ALPHA * (1.0 - sqi) * recon) / speed


def simulate(policy, arrivals, sqi, urgent, dqs_raw, dqs_rec,
             n_nodes: int = 5, seed: int = 42):
    arrivals = np.asarray(arrivals, float)
    sqi = np.asarray(sqi, float)
    urgent = np.asarray(urgent, float)
    n = len(arrivals)
    speed = SPEED[:n_nodes]

    recon = np.zeros(n)
    if policy == "QAS":
        recon[:] = 1.0
    elif policy == "NRSA":
        recon[sqi < SQI_RECON] = 1.0

    # ---------------- placement -----------------------------------------
    assign = np.empty(n, dtype=int)
    order = np.argsort(arrivals, kind="stable")
    if policy in ("FCFS", "PRIO"):
        for k, i in enumerate(order):
            assign[i] = k % n_nodes                       # capacity-blind
    else:
        proj = np.zeros(n_nodes)                          # projected free time
        for i in order:
            cand = np.maximum(proj, arrivals[i]) + \
                np.array([service_ms(sqi[i], recon[i], sp) for sp in speed])
            j = int(np.argmin(cand))
            assign[i] = j
            proj[j] = cand[j]

    # ---------------- per-node execution --------------------------------
    lat = np.zeros(n)
    busy = np.zeros(n_nodes)
    finish = np.zeros(n_nodes)

    for j in range(n_nodes):
        idx = np.where(assign == j)[0]
        if not len(idx):
            continue
        idx = idx[np.argsort(arrivals[idx], kind="stable")]
        t = arrivals[idx[0]]
        pos, pending = 0, []
        while pos < len(idx) or pending:
            while pos < len(idx) and arrivals[idx[pos]] <= t:
                i = int(idx[pos])
                if policy == "PRIO":
                    key = (-urgent[i], arrivals[i])
                elif policy == "NRSA":
                    key = (-(W_U * urgent[i] + W_Q * (1.0 - sqi[i])), arrivals[i])
                else:
                    key = (arrivals[i], 0.0)
                heapq.heappush(pending, (key, i))
                pos += 1
            if not pending:
                t = arrivals[idx[pos]]
                continue
            _, i = heapq.heappop(pending)
            s = service_ms(sqi[i], recon[i], speed[j])
            t += s
            busy[j] += s
            lat[i] = t - arrivals[i]
        finish[j] = t

    makespan = float(finish.max())
    dqs = np.where(recon > 0, dqs_rec, dqs_raw)
    ov = [service_ms(sqi[i], 1.0, speed[assign[i]]) - BASE_MS / speed[assign[i]]
          for i in range(n) if recon[i] > 0]

    urg = urgent > 0.5
    return {
        "policy": policy,
        "latency_ms": float(lat.mean()),
        "latency_urgent_ms": float(lat[urg].mean()) if urg.any() else float("nan"),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "exec_time_s": makespan / 1000.0,
        "utilization_pct": 100.0 * float(busy.sum() / (n_nodes * makespan)),
        "dqs_pct": 100.0 * float(np.mean(dqs)),
        "recon_frac_pct": 100.0 * float((recon > 0).mean()),
        "cpu_ms_per_task": float(busy.sum() / n),
        "recon_overhead_ms": float(np.mean(ov)) if ov else 0.0,
    }


def arrival_process(n: int, mean_gap_ms: float = 6.4, seed: int = 42):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(mean_gap_ms, n))
