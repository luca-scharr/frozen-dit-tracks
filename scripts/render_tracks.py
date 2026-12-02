#!/usr/bin/env python
"""Render benchmark predictions as videos with ground truth, as on the project page.

    python scripts/render_tracks.py runs/davis_cogvideox_2b --data data/tapvid_davis.pkl \
        --videos kite-surf horsejump-high --out videos/

Ten evenly spaced queries are drawn for legibility; the AJ in the caption
scores every query of the video over every evaluated frame.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frozen_dit_tracks.render import draw_video  # noqa: E402
from frozen_dit_tracks.tapvid import evaluate, iter_samples  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="directory with predictions/<video>.npz")
    ap.add_argument("--data", required=True)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("videos"))
    ap.add_argument("--max-points", type=int, default=10)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()
    for sample in iter_samples(args.data, "first", args.videos):
        with np.load(args.run / "predictions" / f"{sample.name}.npz") as d:
            tracks, visible = d["tracks"], d["visible"].astype(bool)
            np.testing.assert_allclose(d["query_points"], sample.query_points, atol=1e-4)
        aj = 100 * evaluate(tracks, visible, sample)["average_jaccard"]
        sel = np.linspace(0, len(tracks) - 1, min(args.max_points, len(tracks))).astype(int)
        path = draw_video(args.out / f"{sample.name}.mp4", sample.video, tracks[sel], visible[sel],
                          np.round(sample.query_points[sel, 0]).astype(int), sample.target_points[sel],
                          sample.occluded[sel], title=f"{sample.name}   AJ {aj:.1f}", fps=args.fps)
        print(f"wrote {path} (AJ {aj:.1f}, {len(sel)} of {len(tracks)} queries drawn)")


if __name__ == "__main__":
    main()
