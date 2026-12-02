"""Visibility from the peak matching score and the cycle-consistency error.

A visible match should have a high peak score and a small return error. The
rules below combine the two cues, optionally after three-frame median
smoothing; thresholds are selected on synthetic Kubric clips by average
Jaccard (scripts/select_visibility.py) and transferred unchanged.

    raw            score > thr
    median3        median3(score) > thr
    cycle          cycle_err < thr
    cycle_median3  median3(cycle_err) < thr
    combo          median3(score) > thr[0] and median3(cycle_err) < thr[1]
    always         every point visible
"""
from __future__ import annotations

import numpy as np


def median3(x: np.ndarray) -> np.ndarray:
    """Median over a three-frame window along time (axis 1), edge-padded."""
    pad = np.pad(x, ((0, 0), (1, 1)), mode="edge")
    return np.median(np.stack([pad[:, :-2], pad[:, 1:-1], pad[:, 2:]], 0), axis=0)


# rule -> (signal, visible when the signal is greater (True) or smaller (False), Kubric search grid)
RULES = {
    "raw": (lambda s, c: s, True, np.arange(0.0, 1.0 + 1e-9, 0.01)),
    "median3": (lambda s, c: median3(s), True, np.arange(0.0, 1.0 + 1e-9, 0.01)),
    "cycle": (lambda s, c: c, False, np.arange(0.0, 8.0 + 1e-9, 0.25)),
    "cycle_median3": (lambda s, c: median3(c), False, np.arange(0.0, 8.0 + 1e-9, 0.25)),
}
COMBO_GRID = (np.arange(0.03, 0.20 + 1e-9, 0.01), np.arange(0.5, 4.0 + 1e-9, 0.25))


def visible_mask(scores: np.ndarray, cycle_err: np.ndarray, rule: str, threshold) -> np.ndarray:
    """(N, T) boolean visibility for one video."""
    if rule == "always":
        return np.ones(scores.shape, bool)
    if rule == "combo":
        t_score, t_cycle = threshold
        return (median3(scores) > t_score) & (median3(cycle_err) < t_cycle)
    signal, greater, _ = RULES[rule]
    value = signal(scores, cycle_err)
    return value > threshold if greater else value < threshold


def search_grid(rule: str) -> list:
    """Candidate thresholds for one rule, as searched in the paper."""
    if rule == "combo":
        return [(float(a), float(b)) for a in COMBO_GRID[0] for b in COMBO_GRID[1]]
    return [float(x) for x in RULES[rule][2]]
