"""Point tracking from a frozen video DiT's attention (Section 3 of the paper).

For every query, the anchor frame is processed jointly with targets from across
the whole video (anchor passes). Per head, a bidirectional softmax of
query-key similarities gives a matching map between the anchor and a target;
heads are weighted per source token by their peak matching score raised to
beta; the query's row is sampled bilinearly at its continuous position, and a
5x5 local weighted mean around the maximum gives the position. Visibility uses
the peak score and the cycle-consistency error of a return match.

Coordinates: queries are (t, y, x) and tracks are (x, y), both in pixels of the
input video. Internally the video is resized to the model input size; token
(i, j) is centred at model pixel (16 j + 8, 16 i + 8).
"""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .backbones import STRIDE
from .visibility import visible_mask


@dataclass(frozen=True)
class Settings:
    """Everything the tracker needs besides the checkpoint weights.

    model_hw is the (height, width) the transformer sees; block and t are the
    transformer block read and its conditioning timestep; beta is the head
    confidence exponent (0 averages heads uniformly); visibility and threshold
    are the Kubric-selected visibility rule (see visibility.visible_mask).
    """

    model: str
    model_hw: tuple[int, int]
    block: int
    t: int
    beta: float
    visibility: str
    threshold: float | tuple[float, float]
    chunk_len: int = 13
    window: int = 5


@dataclass
class Tracks:
    tracks: np.ndarray      # (N, T, 2) float32, (x, y) in input-video pixels
    visible: np.ndarray     # (N, T) bool
    scores: np.ndarray      # (N, T) float32, peak matching score
    cycle_err: np.ndarray   # (N, T) float32, return error in tokens
    forwards: int           # transformer passes
    seconds: float          # tracking time, excluding model loading


def preprocess_video(video_u8: np.ndarray, model_hw: tuple[int, int]) -> torch.Tensor:
    """(T, H, W, 3) uint8 -> (T, 3, *model_hw) float in [-1, 1], bilinear resize."""
    x = torch.from_numpy(np.ascontiguousarray(video_u8)).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=model_hw, mode="bilinear", align_corners=False)
    return x * 2.0 - 1.0


def anchor_chunks(n_frames: int, anchor: int, chunk_len: int = 13) -> list[list[int]]:
    """Frame lists for the anchor passes of one anchor frame.

    Following DiffTrack's interleaved chunks: remove the anchor from the frame
    list, sample up to chunk_len - 1 targets at stride max(1, T // 12), and shift
    the start by one entry per chunk until every target is covered. The anchor
    is always first; temporal positions inside a pass are chunk-local.
    """
    others = [f for f in range(n_frames) if f != anchor]
    n, m = len(others), chunk_len - 1
    interval = max(1, n_frames // m)
    chunks, visited, start = [], set(), 0
    end = (m - 1) * interval
    while len(visited) < n:
        pos = list(range(start, min(end, n - 1) + 1, interval))
        if not pos:
            raise RuntimeError("empty chunk")
        visited.update(pos)
        chunks.append([anchor] + [others[p] for p in pos])
        start += 1
        end = min(start + (m - 1) * interval, n - 1)
    return chunks


def per_head_maps(Q: torch.Tensor, K: torch.Tensor, target: int) -> torch.Tensor:
    """Equation 1 per head: the average of the forward softmax and the transposed
    reverse softmax. Q, K: (heads, frames, tokens, d); frame 0 is the anchor.
    Returns (heads, tokens_anchor, tokens_target)."""
    scale = math.sqrt(Q.shape[-1])
    fwd = torch.einsum("hid,hjd->hij", Q[:, 0].float(), K[:, target].float()) / scale
    bwd = torch.einsum("hid,hjd->hij", Q[:, target].float(), K[:, 0].float()) / scale
    return 0.5 * (fwd.softmax(-1) + bwd.softmax(-1).transpose(1, 2))


def head_weights(maps: torch.Tensor, beta: float) -> torch.Tensor:
    """Equation 2: per source token, each head's peak score to the power beta,
    normalised over heads. maps: (heads, M, M) -> (heads, M)."""
    peak = maps.amax(-1)
    values = peak.clamp_min(1e-12) ** beta
    return values / values.sum(0, keepdim=True).clamp_min(1e-12)


def _source_grid(q_model_xy: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Model-pixel positions -> grid_sample coordinates over token centres."""
    cells = q_model_xy / STRIDE - 0.5
    return cells / cells.new_tensor([w - 1, h - 1]) * 2 - 1


def _sample_rows(corr: torch.Tensor, grid: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Bilinearly interpolate rows of corr (M, M) at continuous source positions."""
    maps = corr.transpose(-1, -2).contiguous().reshape(1, -1, h, w)
    out = F.grid_sample(maps, grid[None, :, None, :], mode="bilinear", padding_mode="zeros", align_corners=True)
    return out[0, :, :, 0].transpose(-1, -2)


def _localize(rows: torch.Tensor, h: int, w: int, window: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """Equation 3: weighted mean of token coordinates in a window around the
    maximum, clipped at the image boundary. Returns (token xy, peak score)."""
    peak, index = rows.max(-1)
    xy = torch.stack((index % w, index // w), -1).float()
    if window == 1:
        return xy, peak
    r = window // 2
    offsets = torch.arange(-r, r + 1, device=rows.device)
    yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
    points = xy[..., None, :] + torch.stack((xx.flatten(), yy.flatten()), -1)
    valid = (points[..., 0] >= 0) & (points[..., 0] < w) & (points[..., 1] >= 0) & (points[..., 1] < h)
    indices = (points[..., 1] * w + points[..., 0]).long().clamp(0, h * w - 1)
    weights = rows.gather(-1, indices) * valid
    weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
    return (weights[..., None] * points).sum(-2), peak


def _decode(corr, q_model_xy, model_hw, video_wh, window=5):
    """Decode positions in video pixels and peak scores for model-pixel queries."""
    H, W = model_hw
    h, w = H // STRIDE, W // STRIDE
    rows = _sample_rows(corr, _source_grid(q_model_xy, h, w), h, w)
    xy, peak = _localize(rows, h, w, window)
    Vw, Vh = video_wh
    return (xy + 0.5) * xy.new_tensor([STRIDE * Vw / W, STRIDE * Vh / H]), peak


@torch.inference_mode()
def track(model, video: np.ndarray, queries: np.ndarray, settings: Settings) -> Tracks:
    """Track `queries` through `video` with a frozen backbone.

    video: (T, H, W, 3) uint8. queries: (N, 3) as (t, y, x) in pixels of `video`.
    Predictions at a query's own frame are set to the query, and visible.
    """
    device = model.device
    H, W = settings.model_hw
    h, w = H // STRIDE, W // STRIDE
    T, Vh, Vw = video.shape[:3]
    n = len(queries)
    to_model = torch.tensor([W / Vw, H / Vh], device=device)
    qxy = torch.as_tensor(queries[:, [2, 1]], device=device) * to_model
    tracks = np.zeros((n, T, 2), np.float32)
    scores = np.zeros((n, T), np.float32)
    cycle = np.zeros((n, T), np.float32)
    frames = preprocess_video(video, settings.model_hw)
    latent_cache: dict[int, torch.Tensor] = {}
    forwards = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    qtimes = np.round(queries[:, 0]).astype(int)
    for anchor in np.unique(qtimes):
        ids = np.flatnonzero(qtimes == anchor)
        q = qxy[ids]
        qcentre = q / STRIDE - 0.5
        chunks = anchor_chunks(T, int(anchor), settings.chunk_len)
        counts = Counter(f for chunk in chunks for f in chunk[1:])
        remaining = counts.copy()
        accumulated: dict[int, torch.Tensor] = {}
        for frame_ids in chunks:
            missing = [f for f in frame_ids if f not in latent_cache]
            if missing:
                latent_cache.update(zip(missing, model.encode_frames(frames[missing])))
            Q, K = model.forward_capture(torch.stack([latent_cache[f] for f in frame_ids]), settings.t)
            Q, K = (x.view(model.heads, len(frame_ids), h * w, -1) for x in (Q, K))
            forwards += 1
            for k, frame in enumerate(frame_ids[1:], 1):
                p = per_head_maps(Q, K, k)
                corr = torch.einsum("hi,hij->ij", head_weights(p, settings.beta), p)
                del p
                remaining[frame] -= 1
                if counts[frame] > 1:
                    # A target covered by several passes: average its weighted maps.
                    if frame in accumulated:
                        accumulated[frame].add_(corr.cpu())
                    else:
                        accumulated[frame] = corr.cpu()
                    if remaining[frame]:
                        continue
                    corr = (accumulated.pop(frame) / counts[frame]).to(device)
                xy, peak = _decode(corr, q, settings.model_hw, (Vw, Vh), settings.window)
                back, _ = _decode(corr.T, xy * to_model, settings.model_hw, (Vw, Vh), settings.window)
                back_cells = back * (to_model / STRIDE) - 0.5
                tracks[ids, frame] = xy.cpu().numpy()
                scores[ids, frame] = peak.cpu().numpy()
                cycle[ids, frame] = (back_cells - qcentre).norm(dim=-1).cpu().numpy()
        if accumulated:
            raise RuntimeError("unfinished repeated-pair accumulators")
    rows = np.arange(n)
    tracks[rows, qtimes] = queries[:, [2, 1]]
    scores[rows, qtimes] = 1
    cycle[rows, qtimes] = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    visible = visible_mask(scores, cycle, settings.visibility, settings.threshold)
    visible[rows, qtimes] = True
    return Tracks(tracks, visible, scores, cycle, forwards, seconds)
