"""CPU tests that need no checkpoint: run with `python -m pytest tests`."""
import numpy as np
import pytest
import torch

from frozen_dit_tracks.tapvid import Sample, aggregate, evaluate
from frozen_dit_tracks.tracker import Settings, _localize, anchor_chunks, head_weights, per_head_maps, track
from frozen_dit_tracks.visibility import median3, search_grid, visible_mask


@pytest.mark.parametrize("n_frames", [24, 50, 81, 250])
@pytest.mark.parametrize("anchor_frac", [0.0, 0.37, 1.0])
def test_anchor_chunks_cover_every_target(n_frames, anchor_frac):
    anchor = round(anchor_frac * (n_frames - 1))
    chunks = anchor_chunks(n_frames, anchor)
    assert all(c[0] == anchor and len(c) <= 13 for c in chunks)
    assert {f for c in chunks for f in c[1:]} == set(range(n_frames)) - {anchor}


def test_fifty_frames_need_five_passes():
    assert len(anchor_chunks(50, 0)) == 5


def test_localize_recovers_subtoken_peak():
    h, w = 6, 8
    ys, xs = np.mgrid[0:h, 0:w]
    centre = np.array([3.3, 2.6])  # (x, y) in tokens
    row = np.exp(-((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / 0.5)
    xy, peak = _localize(torch.tensor(row, dtype=torch.float32).reshape(1, -1), h, w, window=5)
    assert np.allclose(xy[0].numpy(), centre, atol=0.05)
    assert peak.item() == pytest.approx(row.max(), rel=1e-6)


def test_head_weights_uniform_at_beta_zero():
    maps = torch.rand(4, 10, 10)
    assert torch.allclose(head_weights(maps, 0.0), torch.full((4, 10), 0.25))
    w = head_weights(maps, 2.0)
    assert torch.allclose(w.sum(0), torch.ones(10))


def test_per_head_maps_shape_and_mass():
    Q, K = torch.randn(3, 2, 12, 8), torch.randn(3, 2, 12, 8)
    p = per_head_maps(Q, K, 1)
    assert p.shape == (3, 12, 12)
    assert torch.allclose(p.sum((1, 2)), torch.full((3,), 12.0), atol=1e-4)


def test_visibility_rules():
    scores = np.array([[0.9, 0.05, 0.9, 0.9]])
    cycle = np.array([[0.0, 5.0, 0.2, 0.1]])
    assert visible_mask(scores, cycle, "combo", (0.1, 1.0)).tolist() == [[True, True, True, True]]
    assert visible_mask(scores, cycle, "raw", 0.1).tolist() == [[True, False, True, True]]
    assert visible_mask(scores, cycle, "cycle", 1.0).tolist() == [[True, False, True, True]]
    assert median3(scores).tolist() == [[0.9, 0.9, 0.9, 0.9]]
    assert len(search_grid("combo")) == 18 * 15


def test_metrics_perfect_prediction():
    rng = np.random.default_rng(0)
    T, N = 8, 5
    target = rng.uniform(0, 256, (N, T, 2)).astype(np.float32)
    occluded = np.zeros((N, T), bool)
    occluded[0, 5:] = True
    sample = Sample("toy", np.zeros((T, 256, 256, 3), np.uint8),
                    np.stack([np.zeros(N), target[:, 0, 1], target[:, 0, 0]], -1).astype(np.float32),
                    target, occluded)
    m = evaluate(target, ~occluded, sample)
    assert m["average_jaccard"] == pytest.approx(1.0)
    agg = aggregate({"toy": m})
    assert agg["AJ"] == pytest.approx(100.0) and agg["OA"] == pytest.approx(100.0)


class _ToyBackbone:
    """Queries and keys that encode each token's own position, so the readout
    should keep every point where it is."""

    device = torch.device("cpu")
    heads = 2

    def encode_frames(self, frames):
        return frames[:, :1, ::8, ::8]

    def forward_capture(self, latents, t):
        n, _, h8, w8 = latents.shape
        h, w = h8 // 2, w8 // 2
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        code = torch.stack([xs.flatten(), ys.flatten()], -1).float()
        feats = torch.cat([code, -0.5 * (code ** 2).sum(-1, keepdim=True)], -1)  # q.k = -|xq - xk|^2 / 2 + const
        q = torch.cat([code * 4, torch.ones(h * w, 1) * 4], -1)
        Q = q.repeat(n, 1)[None].repeat(self.heads, 1, 1)
        K = feats.repeat(n, 1)[None].repeat(self.heads, 1, 1)
        return Q, K


def test_track_runs_end_to_end_and_enforces_queries():
    T = 20
    video = np.zeros((T, 64, 96, 3), np.uint8)
    queries = np.array([[0, 24.0, 40.0], [7, 40.0, 16.0]], np.float32)
    settings = Settings("toy", (64, 96), block=0, t=0, beta=2.0, visibility="combo", threshold=(0.0, 1.0))
    out = track(_ToyBackbone(), video, queries, settings)
    assert out.tracks.shape == (2, T, 2) and out.visible.shape == (2, T)
    assert np.allclose(out.tracks[0, 0], [40.0, 24.0]) and np.allclose(out.tracks[1, 7], [16.0, 40.0])
    assert out.visible[0, 0] and out.visible[1, 7]
    # static scene: every target position stays within half a token of the query
    assert np.abs(out.tracks[0] - out.tracks[0, :1]).max() < 8.0
