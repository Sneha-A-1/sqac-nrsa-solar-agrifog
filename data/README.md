# Using the published datasets

`src/data.py` supports two modes.

## 1. Surrogate traces (default)

`data.synthesize()` generates mean-reverting soil trajectories and channel
records whose statistics are calibrated to the two datasets below. No download
needed; this is what `run_all.py` uses.

## 2. The real files

Download and place here:

* `data/raw/mendeley_soil.csv` — export the `.xlsx` from
  <https://data.mendeley.com/datasets/65jxyrxv7b/1> to CSV.
  Required columns (case-insensitive substring match): a moisture column, a
  `ph` column, a `temp` column and a `tds` column.
* `data/raw/zenodo_lora.csv` — from
  <https://zenodo.org/records/5793685>; requires an `rssi` column and,
  optionally, a `per` column (otherwise PER is derived from RSSI with the
  logistic model of Sec. 2.2 of the paper).

Then:

```python
from data import load_real
df = load_real("data/raw/mendeley_soil.csv", "data/raw/zenodo_lora.csv")
```

To make `run_all.py` use them, replace the `synthesize(...)` calls in
`src/experiments.py` with `load_real(...)`. Note that the real records are not
uniformly sampled per node, so re-check the Kalman process-noise values `Q` in
`src/classifiers.py` against the actual sampling interval.
