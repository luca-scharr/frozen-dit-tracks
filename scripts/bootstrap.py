#!/usr/bin/env python
"""95% confidence intervals by percentile bootstrap over videos (10,000
resamples, seed 0), as in the paper. Queries and calibration stay fixed.

    # interval of one run
    python scripts/bootstrap.py runs/davis_cogvideox_2b
    # paired interval of a difference (A minus B), resampling videos jointly
    python scripts/bootstrap.py runs/davis_cogvideox_2b runs/davis_wan21_1_3b

A run is a directory with per_video/<video>.json (scripts/evaluate.py), or a
summary_<rule>.json written by scripts/select_visibility.py apply.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METRICS = {"AJ": "average_jaccard", "delta_avg": "average_pts_within_thresh", "OA": "occlusion_accuracy"}


def per_video(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())["per_video"]
    return {p.stem: json.loads(p.read_text()) for p in sorted((path / "per_video").glob("*.json"))}


def interval(values: np.ndarray, n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return {"point": float(values.mean()), "lo": float(lo), "hi": float(hi), "n_videos": len(values)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, nargs="+", help="one run, or two runs for a paired difference")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if len(args.runs) > 2:
        raise SystemExit("give one run, or two for a paired difference")
    runs = [per_video(r) for r in args.runs]
    videos = sorted(runs[0])
    if len(runs) == 2 and set(runs[1]) != set(videos):
        raise SystemExit("a paired interval needs the same videos in both runs")
    out = {}
    for name, key in METRICS.items():
        values = np.array([100 * runs[0][v][key] for v in videos], np.float64)
        if len(runs) == 2:
            values = values - np.array([100 * runs[1][v][key] for v in videos], np.float64)
        out[name] = interval(values, args.n, args.seed)
    label = "A - B" if len(runs) == 2 else "mean"
    for name, r in out.items():
        print(f"{name:9s} {label}: {r['point']:+7.2f}  [{r['lo']:+.2f}, {r['hi']:+.2f}]  ({r['n_videos']} videos)")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
