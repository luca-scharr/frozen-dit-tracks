"""Draw tracks over a video, in the style of the paper's figures and videos.

Each colour is one track, and the line behind a point shows its previous
frames. A filled dot means the point is predicted visible and a hollow dot
means it is predicted occluded. A pale ring, if ground truth is given, marks
the annotated position where it is visible.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def draw_video(path, frames: np.ndarray, tracks: np.ndarray, visible: np.ndarray, query_frames: np.ndarray,
               gt: np.ndarray | None = None, gt_occluded: np.ndarray | None = None, title: str = "",
               trail: int = 12, fps: int = 10, scale: float = 1.1) -> Path:
    """Write an mp4. frames (T, H, W, 3) uint8; tracks (N, T, 2) as (x, y) in
    frame pixels; visible (N, T) bool; query_frames (N,) int."""
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    T, h, w = frames.shape[:3]
    n = tracks.shape[0]
    # Hues ordered left to right by query position, as in Figure 1.
    order = np.argsort(tracks[np.arange(n), query_frames, 0] + 0.001 * tracks[np.arange(n), query_frames, 1])
    hue = np.empty(n)
    hue[order] = np.linspace(0.04, 0.96, n) if n > 1 else 0.5
    cmap = plt.get_cmap("turbo")
    # libx264 with yuv420p needs even frame sizes.
    px_w, px_h = 2 * round(w * scale / 2), 2 * round(h * scale / 2)
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1, quality=8) as writer:
        for t in range(T):
            fig = plt.figure(figsize=(px_w / 100, px_h / 100), dpi=100)
            ax = fig.add_axes((0, 0, 1, 1))
            ax.imshow(frames[t])
            ax.set_axis_off()
            for j in range(n):
                if t < query_frames[j]:
                    continue
                lo = max(int(query_frames[j]), t - trail)
                col = cmap(hue[j])
                if gt is not None and not gt_occluded[j, t]:
                    ax.plot(gt[j, t, 0], gt[j, t, 1], marker="o", ms=7.5, mfc="none", mec="#ffffff",
                            mew=1.1, ls="none", alpha=0.45, zorder=3)
                ax.plot(tracks[j, lo:t + 1, 0], tracks[j, lo:t + 1, 1], color=col, lw=1.3, alpha=0.9, zorder=4)
                ax.plot(tracks[j, t, 0], tracks[j, t, 1], marker="o", ms=4.5,
                        mfc=col if visible[j, t] else "none", mec=col, mew=1.2, ls="none", zorder=5)
            label = f"{title}   frame {t}/{T - 1}" if title else f"frame {t}/{T - 1}"
            ax.text(0.015, 0.975, label, transform=ax.transAxes, va="top", ha="left", fontsize=7, color="white",
                    bbox=dict(boxstyle="round,pad=0.25", fc="black", alpha=0.45, lw=0))
            # imshow centres pixel i at i, so the image spans [-0.5, w - 0.5]; limits
            # of (0, w) would leave a blank half-pixel strip on the right and bottom.
            ax.set_xlim(-0.5, w - 0.5)
            ax.set_ylim(h - 0.5, -0.5)
            fig.canvas.draw()
            writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
            plt.close(fig)
    return path
