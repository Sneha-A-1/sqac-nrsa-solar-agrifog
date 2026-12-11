"""Evaluation metrics."""

from __future__ import annotations
import numpy as np


def prf(y_true, y_pred):
    y_true = np.asarray(y_true, int); y_pred = np.asarray(y_pred, int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def cern(y_true, y_pred):
    """Classification Error Rate under Noise (%): urgency decisions that
    differ from the clean-signal ground truth."""
    y_true = np.asarray(y_true, int); y_pred = np.asarray(y_pred, int)
    return 100.0 * float((y_true != y_pred).mean())


def miss_rate(y_true, y_pred):
    """Missed-urgency rate (%): urgent events classified as non-urgent."""
    y_true = np.asarray(y_true, int); y_pred = np.asarray(y_pred, int)
    pos = (y_true == 1).sum()
    return 100.0 * float(((y_pred == 0) & (y_true == 1)).sum() / pos) if pos else 0.0


def dqs(x_out, x_true):
    x_out = np.asarray(x_out, float); x_true = np.asarray(x_true, float)
    return np.clip(1.0 - np.abs(x_out - x_true) / np.maximum(np.abs(x_true), 1e-9), 0, 1)


def ci95(v):
    v = np.asarray(v, float)
    return 1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
