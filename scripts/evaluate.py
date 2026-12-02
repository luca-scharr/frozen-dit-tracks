#!/usr/bin/env python
"""Track a TAP-Vid benchmark with a frozen backbone and score it.

    python scripts/evaluate.py --config cogvideox_2b --data data/tapvid_davis.pkl --out runs/davis_cogvideox_2b

Writes, under --out:
    predictions/<video>.npz   tracks, visible, scores, cycle_err, query_points
    per_video/<video>.json    TAP-Vid metrics of that video
    summary.json              mean over videos (AJ, delta_avg, OA in percent)
    run.json                  settings, command and environment

--block, --t, --beta, --model-hw, --visibility and --threshold override the
paper settings, e.g. for a Kubric sweep. Runs can be split with --shard /
--num-shards and continued with --resume; rerun without --shard to merge.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frozen_dit_tracks import SETTINGS, build_backbone, track  # noqa: E402
from frozen_dit_tracks.tapvid import aggregate, evaluate, iter_samples  # noqa: E402


def parse_threshold(values):
    if values is None:
        return None
    return float(values[0]) if len(values) == 1 else tuple(float(v) for v in values)


def git_commit():
    try:
        root = Path(__file__).resolve().parents[1]
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", choices=sorted(SETTINGS), default="cogvideox_2b")
    ap.add_argument("--data", required=True, help="TAP-Vid pickle, or a directory of Kinetics shards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--videos", nargs="+", help="subset of video names")
    ap.add_argument("--query-mode", choices=["first", "strided"], default="first")
    ap.add_argument("--block", type=int)
    ap.add_argument("--t", type=int)
    ap.add_argument("--beta", type=float)
    ap.add_argument("--model-hw", type=int, nargs=2)
    ap.add_argument("--visibility", choices=["combo", "cycle", "cycle_median3", "raw", "median3", "always"])
    ap.add_argument("--threshold", nargs="+", help="one value, or score and cycle thresholds for combo")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--resume", action="store_true", help="skip videos that already have predictions")
    ap.add_argument("--offload-blocks", type=int, default=0, help="keep the first N blocks in host memory")
    ap.add_argument("--cache-dir", type=Path, help="where empty-prompt embeddings are cached")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    settings = SETTINGS[args.config]
    overrides = {"block": args.block, "t": args.t, "beta": args.beta,
                 "model_hw": tuple(args.model_hw) if args.model_hw else None,
                 "visibility": args.visibility, "threshold": parse_threshold(args.threshold)}
    settings = dataclasses.replace(settings, **{k: v for k, v in overrides.items() if v is not None})

    out = args.out
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    (out / "per_video").mkdir(exist_ok=True)
    config_path = out / "settings.json"
    config = {"settings": dataclasses.asdict(settings), "data": str(args.data), "query_mode": args.query_mode}
    if config_path.exists():
        if json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
            raise SystemExit(f"{out} holds a run with different settings")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    model = None
    seconds = {}
    for sample in iter_samples(args.data, args.query_mode, args.videos, args.shard, args.num_shards):
        pred_path = out / "predictions" / f"{sample.name}.npz"
        if pred_path.exists():
            if not args.resume:
                raise SystemExit(f"{pred_path} exists; pass --resume to keep it")
            continue
        if model is None:
            model = build_backbone(settings.model, settings.block, args.device, args.cache_dir,
                                   offload_blocks=args.offload_blocks)
        result = track(model, sample.video, sample.query_points, settings)
        metrics = evaluate(result.tracks, result.visible, sample, args.query_mode)
        tmp = pred_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, tracks=result.tracks, visible=result.visible, scores=result.scores,
                            cycle_err=result.cycle_err, query_points=sample.query_points)
        tmp.replace(pred_path)
        (out / "per_video" / f"{sample.name}.json").write_text(
            json.dumps({**metrics, "seconds": result.seconds, "forwards": result.forwards}, indent=2) + "\n")
        seconds[sample.name] = result.seconds
        print(f"{sample.name}: AJ {100 * metrics['average_jaccard']:.2f}  "
              f"delta {100 * metrics['average_pts_within_thresh']:.2f}  {result.seconds:.1f} s", flush=True)

    record = {"command": shlex.join(sys.argv), "git_commit": git_commit(),
              "timestamp": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              **config}
    if args.num_shards > 1:
        (out / f"run_shard{args.shard}.json").write_text(json.dumps(record, indent=2) + "\n")
        return
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    per_video = {}
    for path in sorted((out / "per_video").glob("*.json")):
        metrics = json.loads(path.read_text())
        per_video[path.stem] = {k: v for k, v in metrics.items() if k not in ("seconds", "forwards")}
    summary = aggregate(per_video)
    (out / "summary.json").write_text(json.dumps({"aggregate": summary, **config}, indent=2) + "\n")
    print(f"{summary['n_videos']} videos: AJ {summary['AJ']:.2f}  delta_avg {summary['delta_avg']:.2f}  "
          f"OA {summary['OA']:.2f}")


if __name__ == "__main__":
    main()
