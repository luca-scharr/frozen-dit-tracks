#!/usr/bin/env python
"""Select the visibility rule and thresholds on Kubric, or rescore a run with them.

    # 1. track Kubric, then search rules and thresholds by AJ
    python scripts/evaluate.py --config cogvideox_2b --data data/tapvid_kubric_val.pkl \
        --out runs/kubric_cogvideox_2b
    python scripts/select_visibility.py select runs/kubric_cogvideox_2b --data data/tapvid_kubric_val.pkl \
        --out runs/kubric_cogvideox_2b/visibility.json

    # 2. apply the selected rule, unchanged, to another benchmark's predictions
    python scripts/select_visibility.py apply runs/davis_cogvideox_2b --data data/tapvid_davis.pkl \
        --rule-json runs/kubric_cogvideox_2b/visibility.json

Predictions store the raw peak scores and cycle errors, so the search reads
only those and needs no new transformer passes; the rule a run was tracked
with does not matter. `apply` writes summary_<rule>.json next to the run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frozen_dit_tracks.tapvid import aggregate, evaluate, iter_samples  # noqa: E402
from frozen_dit_tracks.visibility import RULES, search_grid, visible_mask  # noqa: E402


def load(run: Path, data: str):
    """(tracks, scores, cycle_err, sample) per video of a run."""
    preds = {p.stem: p for p in sorted((run / "predictions").glob("*.npz"))}
    if not preds:
        raise SystemExit(f"no predictions in {run}")
    out = {}
    for sample in iter_samples(data, "first", list(preds)):
        with np.load(preds[sample.name]) as d:
            if not np.allclose(d["query_points"], sample.query_points):
                raise SystemExit(f"{sample.name}: query points differ from {data}")
            out[sample.name] = (d["tracks"], d["scores"], d["cycle_err"], sample)
        sample.video = sample.video[:, :0, :0]  # only the frame count is needed for scoring
    return out


def score(data, rule, threshold):
    per = {}
    for name, (tracks, scores, cycle_err, sample) in data.items():
        vis = visible_mask(scores, cycle_err, rule, threshold)
        vis[np.arange(len(sample.query_points)), np.round(sample.query_points[:, 0]).astype(int)] = True
        per[name] = evaluate(tracks, vis, sample)
    return aggregate(per), per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("run", type=Path)
    s.add_argument("--data", required=True)
    s.add_argument("--rules", nargs="+", default=list(RULES) + ["combo"])
    s.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("apply")
    a.add_argument("run", type=Path)
    a.add_argument("--data", required=True)
    a.add_argument("--rule-json", type=Path, required=True)
    args = ap.parse_args()

    data = load(args.run, args.data)
    if args.cmd == "select":
        table, best = [], None
        for rule in args.rules:
            for thr in search_grid(rule):
                agg, _ = score(data, rule, thr)
                row = {"rule": rule, "threshold": thr, "AJ": agg["AJ"], "delta_avg": agg["delta_avg"], "OA": agg["OA"]}
                table.append(row)
                if best is None or row["AJ"] > best["AJ"]:
                    best = row
        result = {"chosen": best, "selected_on": str(args.run), "videos": len(data), "table": table}
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"chosen {best['rule']} {best['threshold']}: AJ {best['AJ']:.2f} OA {best['OA']:.2f} "
              f"on {len(data)} videos")
        return
    chosen = json.loads(args.rule_json.read_text())["chosen"]
    thr = tuple(chosen["threshold"]) if isinstance(chosen["threshold"], list) else chosen["threshold"]
    agg, per = score(data, chosen["rule"], thr)
    tag = chosen["rule"] + "_" + "_".join(f"{x:g}" for x in np.atleast_1d(thr))
    (args.run / f"summary_{tag}.json").write_text(
        json.dumps({"aggregate": agg, "rule": chosen, "per_video": per}, indent=2) + "\n")
    print(f"{chosen['rule']} {thr}: AJ {agg['AJ']:.2f} delta_avg {agg['delta_avg']:.2f} OA {agg['OA']:.2f}")


if __name__ == "__main__":
    main()
