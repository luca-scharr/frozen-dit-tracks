"""TAP-Vid loading and scoring (DAVIS, Kinetics, RGB-Stacking, Kubric).

Samples are built as tapnet's create_davis_dataset builds them: frames resized
to 256x256 with mediapy, points scaled by the resized width and height, and
queries sampled with tapnet's own samplers ('first': each track is queried at
its first visible frame). TAP-Vid Kinetics is a directory of *_of_*.pkl
shards whose examples hold JPEG bytes; they are decoded as tapnet does and
named <shard>_<index>.
"""
from __future__ import annotations

import gc
import io
import pickle
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

import mediapy
import numpy as np
from PIL import Image

from .tapvid_metrics import compute_tapvid_metrics, sample_queries_first, sample_queries_strided


@dataclass
class Sample:
    name: str
    video: np.ndarray          # uint8 (T, 256, 256, 3)
    query_points: np.ndarray   # float32 (N, 3) as (t, y, x)
    target_points: np.ndarray  # float32 (N, T, 2) as (x, y)
    occluded: np.ndarray       # bool (N, T)


def _decode_frames(video) -> np.ndarray:
    if isinstance(video, np.ndarray) and video.ndim == 4 and video.dtype == np.uint8:
        return video
    if len(video) and isinstance(video[0], (bytes, np.bytes_)):
        return np.stack([np.asarray(Image.open(io.BytesIO(bytes(f))).convert("RGB")) for f in video]).astype(np.uint8)
    return np.asarray(video)


def load_pickle(path) -> dict:
    """name -> raw example for a TAP-Vid pickle file or one Kinetics shard."""
    path = Path(path)
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        return data
    return {f"{path.stem}_{i:04d}": e for i, e in enumerate(data)}


def make_sample(name: str, raw: dict, query_mode: str = "first") -> Sample:
    video = _decode_frames(raw["video"])
    if video.shape[1:3] != (256, 256):
        video = mediapy.resize_video(video, (256, 256))
    height, width = video.shape[1:3]
    points = raw["points"].astype(np.float32) * np.array([width, height], np.float32)
    occluded = raw["occluded"].astype(bool)
    sampler = {"first": sample_queries_first, "strided": sample_queries_strided}[query_mode]
    converted = sampler(occluded, points, video)
    return Sample(name, video, converted["query_points"][0].astype(np.float32),
                  converted["target_points"][0].astype(np.float32), converted["occluded"][0].astype(bool))


def iter_samples(path, query_mode: str = "first", names: Optional[Sequence[str]] = None,
                 shard: int = 0, num_shards: int = 1) -> Iterator[Sample]:
    """Yield samples sorted by name; `path` is a pickle or a directory of shards.
    With num_shards > 1, yields every num_shards-th video starting at `shard`."""
    path = Path(path)
    files = sorted(path.glob("*_of_*.pkl")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"no TAP-Vid pickle at {path}")
    index = []
    for f in files:
        part = load_pickle(f)
        index.extend((f, n) for n in part)
        del part
    index.sort(key=lambda x: x[1])
    if names is not None:
        missing = sorted(set(names) - {n for _, n in index})
        if missing:
            raise ValueError(f"videos not found: {missing}")
        index = [x for x in index if x[1] in set(names)]
    index = index[shard::num_shards]
    for f, group in groupby(sorted(index, key=lambda x: (str(x[0]), x[1])), key=lambda x: x[0]):
        part = load_pickle(f)
        for _, n in group:
            yield make_sample(n, part[n], query_mode)
        del part
        gc.collect()


def evaluate(tracks: np.ndarray, visible: np.ndarray, sample: Sample, query_mode: str = "first") -> dict:
    """TAP-Vid metrics for one video (fractions in [0, 1])."""
    n, t = sample.query_points.shape[0], sample.video.shape[0]
    if tracks.shape != (n, t, 2) or visible.shape != (n, t):
        raise ValueError(f"prediction shapes {tracks.shape}, {visible.shape} do not match {(n, t)}")
    raw = compute_tapvid_metrics(
        query_points=sample.query_points[None], gt_occluded=sample.occluded[None],
        gt_tracks=sample.target_points[None], pred_occluded=~visible.astype(bool)[None],
        pred_tracks=tracks.astype(np.float32)[None], query_mode=query_mode)
    return {k: float(np.asarray(v)[0]) for k, v in raw.items()}


def aggregate(per_video: Mapping[str, Mapping[str, float]]) -> dict:
    """Mean over videos (tapnet's convention) plus AJ, delta_avg and OA in percent."""
    if not per_video:
        raise ValueError("no videos")
    keys = sorted({k for m in per_video.values() for k in m})
    out = {k: float(np.mean([m[k] for m in per_video.values() if k in m])) for k in keys}
    out["n_videos"] = len(per_video)
    out["AJ"] = 100.0 * out["average_jaccard"]
    out["delta_avg"] = 100.0 * out["average_pts_within_thresh"]
    out["OA"] = 100.0 * out["occlusion_accuracy"]
    return out
