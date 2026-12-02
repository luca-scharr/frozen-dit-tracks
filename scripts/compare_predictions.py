#!/usr/bin/env python
"""Compare two directories of predictions (<video>.npz), e.g. a new run against
the released predictions, and optionally score both on the same benchmark.

    python scripts/compare_predictions.py runs/davis_cogvideox_2b/predictions \
        results/davis/cogvideox_2b --data data/tapvid_davis.pkl

Bit-identical tracks are not expected across GPUs and library builds; report
how far positions move and how often visibility flips.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frozen_dit_tracks.tapvid import aggregate, evaluate, iter_samples  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--data", help="TAP-Vid pickle to score both sets of predictions")
    ap.add_argument("--json", type=Path, help="write the comparison here")
    args = ap.parse_args()

    names = sorted(p.stem for p in args.new.glob("*.npz"))
    if not names:
        raise SystemExit(f"no predictions in {args.new}")
    errors, flips, n_points = [], 0, 0
    for name in names:
        with np.load(args.new / f"{name}.npz") as a, np.load(args.reference / f"{name}.npz") as b:
            if not np.allclose(a["query_points"], b["query_points"]):
                raise SystemExit(f"{name}: query points differ")
            errors.append(np.linalg.norm(a["tracks"] - b["tracks"], axis=-1).ravel())
            flips += int((a["visible"] != b["visible"]).sum())
            n_points += a["visible"].size
    err = np.concatenate(errors)
    report = {"videos": len(names), "points": int(err.size),
              "track_diff_px": {"max": float(err.max()), "p99.9": float(np.percentile(err, 99.9)),
                                "mean": float(err.mean()), "frac_over_0.5": float((err > 0.5).mean())},
              "visibility_flips": flips, "visibility_flip_frac": flips / n_points}
    if args.data:
        per = {"new": {}, "reference": {}}
        for sample in iter_samples(args.data, "first", names):
            for key, root in (("new", args.new), ("reference", args.reference)):
                with np.load(root / f"{sample.name}.npz") as d:
                    per[key][sample.name] = evaluate(d["tracks"], d["visible"].astype(bool), sample)
        for key in per:
            agg = aggregate(per[key])
            report[key] = {m: round(agg[m], 4) for m in ("AJ", "delta_avg", "OA")}
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
