#!/usr/bin/env python
"""Track points in your own video.

    # a 6 x 6 grid of queries on the first frame
    python scripts/track_video.py my_video.mp4 --grid 6 --out out/
    # explicit queries, one "t,x,y" per point in pixels of the video
    python scripts/track_video.py my_video.mp4 --points 0,120,80 0,300,200 10,50,60 --out out/

Writes out/<name>.npz (tracks as (x, y) pixels, visible, scores, cycle_err,
queries as (t, y, x)) and out/<name>.mp4 with the tracks drawn. The paper
settings for CogVideoX-2B are used unless --config says otherwise. Every frame
is resized to the model input (480 x 720 for CogVideoX), so very long or very
high-resolution videos are best subsampled first (--stride, --max-frames).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frozen_dit_tracks import SETTINGS, build_backbone, track  # noqa: E402
from frozen_dit_tracks.render import draw_video  # noqa: E402


def read_video(path: Path, stride: int, max_frames: int | None) -> tuple[np.ndarray, float]:
    import imageio.v2 as imageio

    reader = imageio.get_reader(path)
    fps = float(reader.get_meta_data().get("fps", 10.0))
    frames = [np.asarray(f)[..., :3] for i, f in enumerate(reader) if i % stride == 0]
    reader.close()
    if max_frames:
        frames = frames[:max_frames]
    return np.stack(frames).astype(np.uint8), fps / stride


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--config", choices=sorted(SETTINGS), default="cogvideox_2b")
    ap.add_argument("--grid", type=int, help="query an N x N grid on the first frame")
    ap.add_argument("--points", nargs="+", help='queries as "t,x,y" in video pixels')
    ap.add_argument("--stride", type=int, default=1, help="keep every k-th frame")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cache-dir", type=Path)
    args = ap.parse_args()

    frames, fps = read_video(args.video, args.stride, args.max_frames)
    T, H, W = frames.shape[:3]
    if args.points:
        queries = np.array([[float(v) for v in p.split(",")] for p in args.points], np.float32)
        queries = queries[:, [0, 2, 1]]  # (t, x, y) -> (t, y, x)
    else:
        n = args.grid or 6
        ys, xs = np.meshgrid((np.arange(n) + 0.5) * H / n, (np.arange(n) + 0.5) * W / n, indexing="ij")
        queries = np.stack([np.zeros(n * n), ys.ravel(), xs.ravel()], -1).astype(np.float32)
    if queries[:, 0].max() >= T:
        raise SystemExit(f"a query frame is beyond the last frame ({T - 1})")

    settings = SETTINGS[args.config]
    model = build_backbone(settings.model, settings.block, args.device, args.cache_dir)
    result = track(model, frames, queries, settings)
    print(f"{len(queries)} points, {T} frames: {result.forwards} transformer passes, {result.seconds:.1f} s")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    np.savez_compressed(args.out / f"{stem}.npz", tracks=result.tracks, visible=result.visible,
                        scores=result.scores, cycle_err=result.cycle_err, queries=queries)
    path = draw_video(args.out / f"{stem}.mp4", frames, result.tracks, result.visible,
                      np.round(queries[:, 0]).astype(int), fps=max(1, round(fps)),
                      scale=max(1.0, 720 / max(W, 1)))
    print(f"wrote {args.out / (stem + '.npz')} and {path}")


if __name__ == "__main__":
    main()
