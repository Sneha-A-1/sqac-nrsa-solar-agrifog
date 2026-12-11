# SQAC + NRSA: signal-quality-aware classification and energy-efficient fog scheduling for solar-powered nanosensor networks

Reference implementation for the paper

> Sneha, P. D. Singh and V. Tripathi, *Signal-Quality-Aware Classification and
> Energy-Efficient Fog Scheduling for Solar-Powered Nanosensor Networks in Smart
> Agriculture*, Journal of Nano- and Electronic Physics (submitted, 2026).

One command regenerates every table, figure and number quoted in the paper. It
then checks each of them against the printed value.

![Framework](figures/fig1_architecture.jpg)

## What the code does

Field nanosensor nodes (EC probe, capacitive moisture sensor, ion-selective pH
sensor, MEMS weather unit) send their readings over LoRaWAN links. Interference,
fading, soil dielectric loss and probe drift corrupt those readings. The code
computes a per-packet **Signal Quality Index (SQI)** from RSSI, packet error rate
(PER) and probe calibration age. It then uses the SQI in two places:

* **SQAC**, the signal-quality-aware classifier. It removes drift, runs a
  Kalman update whose variance and outlier gate follow the physical channel, and
  widens the urgency boundary in proportion to the remaining uncertainty
  (Eqs. 5–8).
* **NRSA**, the noise-resilient fog scheduler. It orders tasks by urgency and
  unreliability, places them on the fog node with the earliest completion time,
  and reconstructs (Kalman + Rauch–Tung–Striebel smoother) only the packets with
  SQI < 0.8 (Eqs. 9–10). Gateway energy follows Eq. (12) with measured
  Raspberry Pi 4 power figures.

## Quick start

```bash
git clone https://github.com/<your-account>/sqac-nrsa-solar-agrifog.git
cd sqac-nrsa-solar-agrifog
pip install -r requirements.txt
python run_all.py
```

The run takes about 20–30 s on a laptop. It writes `results/` (raw and summary
CSVs), `tables/` (Tables 1–3 as CSV and Markdown) and `figures/` (Figs. 2–5,
400 dpi). It finishes with a line-by-line comparison against the paper:

```
OK   Table 1 SQAC H F1                        paper 0.795    code 0.795
OK   Table 3 NRSA H Eq mJ                     paper 201.2    code 201.2
...
103 of 104 quoted numbers reproduced.
```

The one listed difference is a rounding slip in the submitted manuscript: the
QAS data quality at low noise is 96.747 %, which rounds to 96.7 %, but Table 3
prints 96.8 %.

## Where each result comes from

| Paper item | Produced by | Output |
|---|---|---|
| Fig. 1 framework | drawn illustration | `figures/fig1_architecture.jpg` |
| Fig. 2 CERN vs mean SQI (link-budget sweep) | `experiments.sweep()` | `results/sweep_summary.csv`, `figures/fig2_cern_vs_sqi.png` |
| Table 1 F1 and missed-urgency rate | `experiments.run()` | `results/classification_raw.csv`, `tables/table1_f1_mur.*` |
| Table 2 precision and recall | `experiments.run()` | `tables/table2_precision_recall.*` |
| Sec. 3.1 false urgent decisions per 1 000 packets | `experiments.run()` | column `false_urgent_per_1000` in `results/classification_raw.csv` |
| Sec. 3.1 error by per-packet SQI band | `experiments.run()` | `results/sqi_band_summary.csv` |
| Fig. 3 SQAC ablation (A0–A4) and β sensitivity | `experiments.ablation_and_beta()` | `results/ablation_summary.csv`, `results/beta_sweep_summary.csv`, `figures/fig3_ablation_beta.png` |
| Table 3 DQS, urgent latency, energy per quality-weighted packet | `experiments.run()`, `gateway_energy()` | `results/scheduling_raw.csv`, `tables/table3_scheduling_energy.*` |
| Fig. 4 quality–latency trade-off | `figures.fig4_tradeoff()` | `figures/fig4_tradeoff.png` |
| Fig. 5 CPU per task, reconstruction share, utilisation | `figures.fig5_fog_cost()` | `figures/fig5_fog_cost.png` |
| Wilcoxon signed-rank tests (p = 0.002 with 10 pairs) | `experiments.run()`, `ablation_and_beta()` | `results/summary.json`, `results/ablation_wilcoxon.json` |
| Check of every quoted number | `check_paper.py` | console output |

The per-SQI-band figures (9.9 / 19.0 / 18.6 %) pool all 10 seeds and three noise
levels. `results/per_packet_errors_seed0.csv` holds only seed 0, for plotting,
and does not reproduce them on its own.

## Repository layout

| Path | Contents |
|---|---|
| `src/data.py` | soil traces, LoRa channel model, impairment injection, urgency labels, loader for the real datasets |
| `src/sqi.py` | SQI (Eq. 4), scalar Kalman filter with innovation gate, forward–backward smoother, median filter |
| `src/classifiers.py` | baselines (fixed, median + fixed, Kalman + fixed) and SQAC with switchable components for the ablation |
| `src/scheduler.py` | fog simulator: FCFS, urgency priority, uniform quality-aware (QAS), NRSA |
| `src/metrics.py` | F1, precision, recall, CERN, missed-urgency rate, DQS (Eq. 11) |
| `src/experiments.py` | 3 noise levels × 10 seeds, link-budget sweep, ablation, β sweep, energy model (Eq. 12), Wilcoxon tests |
| `src/tables.py`, `src/figures.py` | Tables 1–3 and Figs. 2–5 |
| `src/check_paper.py` | compares regenerated values with the paper |
| `run_all.py` | runs everything above |

## Model and experiment settings

| Item | Value |
|---|---|
| Path loss | log-distance, n = 2.75, 50 dB at 10 m, 6 dB shadowing, +0.14 dB per % soil moisture |
| RSSI range / PER | −125 … −50 dBm; logistic in RSSI, 0–15 % |
| Sensor noise | σ_eff = σ_c [1 + 1.7 (RSSI_max − RSSI)/(RSSI_max − RSSI_min)] |
| Probe drift | up to 8 % per 30 d calibration interval, node factor U(0.6, 1.4), 1.8·10⁻³ K⁻¹ |
| Bit errors | probability 0.8·PER, amplitude ±U(3, 9) σ_eff |
| SQI weights | (w₁, w₂, w₃) = (0.4, 0.4, 0.2) for RSSI, PER, drift |
| SQAC | γ_lo = 2.2, γ_hi = 6.0, β = 0.18 (selected on the validation split) |
| NRSA | s₀ = 24 ms, α = 0.55, reconstruction if SQI < 0.8, w_u = 0.65, w_q = 0.35 |
| Fog cluster | 5 nodes, relative capacity 0.70–1.50, Poisson arrivals (mean gap 6.4 ms) |
| Gateway power | P_idle = 2.7 W, P_max = 6.4 W (Raspberry Pi 4) |
| Traces | 100 nodes, 30 min sampling, 5 days, 24 000 packets, 15.2 % urgent; chronological 70/15/15 split, 3 600 test packets |
| Noise levels | low (+14 dB, drift ×0.5, mean SQI 0.84), medium (0 dB, ×1, 0.68), high (−13 dB, ×1.6, 0.46) |
| Seeds | 42–51 |

## Data

Two public datasets set the reference statistics:

* **Soil:** Mendeley Data, *Smart Agriculture and Plant Health Monitoring using
  IoT*, doi:[10.17632/65jxyrxv7b.1](https://doi.org/10.17632/65jxyrxv7b.1)
  (EC = TDS / 640).
* **Channel:** LoRaWAN greenhouse dataset, Zenodo,
  doi:[10.5281/zenodo.5793685](https://doi.org/10.5281/zenodo.5793685)
  (Singh et al., *Sensors* 22(4), 1326, 2022).

By default, `run_all.py` generates surrogate traces whose statistics are
calibrated to these datasets. Because the clean value of every packet is known
before impairment, every error can be traced to the channel. To run on the
downloaded files instead, see `data/README.md`.

## Citation

If you use this code, please cite the paper (details will be updated on
acceptance) and this repository; see `CITATION.cff`.

## License

MIT, see `LICENSE`.
