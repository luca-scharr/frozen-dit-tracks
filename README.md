<h1 align="center">Reading Point Tracks from Frozen Video Diffusion Transformers</h1>

<p align="center">Luca Scharr and Paolo Favaro<br>University of Bern</p>

<p align="center">
  <img src="https://img.shields.io/badge/arXiv-coming%20soon-lightgrey" alt="arXiv: coming soon">
  <a href="https://luca-scharr.github.io/frozen-dit-tracks/"><img src="https://img.shields.io/badge/Project-Page-1f4e79" alt="Project page"></a>
  <a href="https://github.com/luca-scharr/frozen-dit-tracks/releases/tag/v1.0"><img src="https://img.shields.io/badge/Predictions-v1.0-2e7d5b" alt="Predictions"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow" alt="MIT licence"></a>
</p>

This repository contains the tracker from the paper and the code to reproduce its main results. The tracker reads point tracks from the attention of a frozen video diffusion transformer (CogVideoX, Wan2.1 or Cosmos-Predict2) without training a tracking network. It processes each query's anchor frame jointly with targets from across the whole video, weights attention heads by their peak matching score, samples the query's score map bilinearly, decodes the position with a 5×5 local mean around the maximum, and estimates visibility from the peak score and a cycle-consistency check. All settings were selected on 20 synthetic Kubric clips and are used unchanged on real video.

<p align="center"><img src="docs/teaser.gif" width="70%" alt="Predicted tracks on three DAVIS videos"></p>

## Results

TAP-Vid first-mode queries; average Jaccard (AJ), position accuracy (δ) and occlusion accuracy (OA), each 0 to 100. These are the paper's numbers; rescoring the released predictions with this code reproduces them (see below).

| Backbone | Input | DAVIS AJ / δ / OA | Kinetics AJ / δ / OA |
|---|---|---|---|
| CogVideoX-2B | 480×720 | 45.21 / 61.27 / 76.14 | 44.00 / 59.53 / 79.08 |
| Wan2.1-1.3B | 480×832 | 43.64 / 57.42 / 79.22 | 38.98 / 53.10 / 79.55 |
| Cosmos-Predict2-2B | 480×720 | 39.73 / 54.83 / 74.64 | 39.63 / 54.70 / 77.58 |
| Cosmos-Predict2-2B | 704×1280 | 39.93 / 56.37 / 70.52 | |

On RGB-Stacking, CogVideoX-2B reaches 54.21 / 73.49 / 77.70. The checkpoint-size study (Table 5) uses CogVideoX-5B (39.06 DAVIS AJ), Wan2.1-14B (42.33) and Cosmos-Predict2-14B (41.67). Kinetics uses the 1,144 of 1,147 TAP-Vid Kinetics clips we could recover. On one H100 NVL, CogVideoX-2B tracks a DAVIS video in 19 s on average and peaks at 7 GB of GPU memory.

## Installation

Python 3.12 and a CUDA GPU. The pinned versions are the ones the paper's numbers were produced with.

```bash
git clone https://github.com/luca-scharr/frozen-dit-tracks.git
cd frozen-dit-tracks
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .
```

Checkpoints are downloaded from Hugging Face on first use, pinned to the revisions in `frozen_dit_tracks/backbones.py`, and only the VAE, transformer, scheduler and text encoder are fetched. The text encoder runs once to embed the empty prompt; the embedding is cached in `~/.cache/frozen_dit_tracks` (set `FROZEN_DIT_TRACKS_CACHE` to move it). Wan2.1 and Cosmos-Predict2 require accepting their licences on Hugging Face.

## Track your own video

```bash
python scripts/track_video.py my_video.mp4 --grid 6 --out out/
python scripts/track_video.py my_video.mp4 --points 0,120,80 0,300,200 --out out/   # "t,x,y" in pixels
```

This writes the tracks to `out/my_video.npz` and draws them into `out/my_video.mp4`. From Python:

```python
from frozen_dit_tracks import SETTINGS, build_backbone, track

settings = SETTINGS["cogvideox_2b"]
model = build_backbone(settings.model, settings.block)
result = track(model, video, queries, settings)  # video (T, H, W, 3) uint8; queries (N, 3) as (t, y, x)
result.tracks, result.visible                     # (N, T, 2) as (x, y) pixels; (N, T) bool
```

## Reproducing the paper

### Data

TAP-Vid DAVIS and RGB-Stacking are single pickles from the [TAP-Vid release](https://github.com/google-deepmind/tapnet/tree/main/tapnet/tapvid):

```bash
mkdir -p data && cd data
wget https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip && unzip tapvid_davis.zip
wget https://storage.googleapis.com/dm-tapnet/tapvid_rgb_stacking.zip && unzip tapvid_rgb_stacking.zip
cd ..
```

TAP-Vid Kinetics needs the Kinetics-700-2020 validation videos. `scripts/prepare_kinetics.py` extracts the annotated clips from the validation archives, and tapnet's `generate_tapvid.py` turns them into ten pickle shards; the script's docstring gives both commands. The Kubric selection clips are exported from MOVi-E with `scripts/prepare_kubric.py`, which needs TensorFlow.

### Benchmarks

```bash
python scripts/evaluate.py --config cogvideox_2b --data data/tapvid_davis/tapvid_davis.pkl --out runs/davis/cogvideox_2b
python scripts/evaluate.py --config cogvideox_2b --data data/tapvid_kinetics --out runs/kinetics/cogvideox_2b
python scripts/evaluate.py --config cogvideox_2b --data data/tapvid_rgb_stacking/tapvid_rgb_stacking.pkl --out runs/rgb_stacking/cogvideox_2b
```

The configurations are `cogvideox_2b`, `wan21_1_3b`, `cosmos_predict2_2b`, `cosmos_predict2_2b_704x1280`, `cogvideox_5b`, `wan21_14b` and `cosmos_predict2_14b` (see `frozen_dit_tracks/configs.py`). Kinetics is long; split it with `--shard i --num-shards n` and merge by running once more with `--resume`. Cosmos-Predict2-14B fits on a 24 GB card with `--offload-blocks 16`. Each run writes per-video predictions and metrics and a `summary.json`; `scripts/bootstrap.py` gives the paper's 95% intervals (10,000 video resamples), and two runs give a paired interval of their difference.

Tracks are not bit-identical across GPUs and library versions. To compare a run with ours, download `predictions.zip` from the [release](https://github.com/luca-scharr/frozen-dit-tracks/releases/tag/v1.0) and run

```bash
python scripts/compare_predictions.py runs/davis/cogvideox_2b/predictions predictions/davis/cogvideox_2b --data data/tapvid_davis/tapvid_davis.pkl
```

The release holds the predictions behind every number in the table above, in the same format as `scripts/evaluate.py` writes them, and each `summary.json` there was recomputed from them with this code.

### Selection on Kubric

Settings were selected on the first 20 exported clips, `movi_e_val_00000` to `movi_e_val_00019`. Block, timestep and confidence exponent were chosen by position accuracy, for example by sweeping

```bash
KUBRIC="--data data/tapvid_kubric_val.pkl --videos $(printf 'movi_e_val_%05d ' $(seq 0 19))"
python scripts/evaluate.py --config cogvideox_2b $KUBRIC --out runs/kubric/cogvideox_2b
python scripts/evaluate.py --config cogvideox_2b $KUBRIC --block 15 --out runs/kubric/cogvideox_2b_block15
```

over `--block`, `--t` and `--beta`. The visibility rule and thresholds are then searched by average Jaccard on the saved scores and cycle errors, with no further transformer passes:

```bash
python scripts/select_visibility.py select runs/kubric/cogvideox_2b --data data/tapvid_kubric_val.pkl --out visibility.json
python scripts/select_visibility.py apply runs/davis/cogvideox_2b --data data/tapvid_davis/tapvid_davis.pkl --rule-json visibility.json
```

## Scope

This repository covers the tracker, its settings and the evaluation behind the main results. The baselines we ran (HeFT, DiffTrack, CoTracker3) and the appendix analyses use the baselines' own released code and are not included here.

## Citation

```bibtex
@misc{scharr2026reading,
  title  = {Reading Point Tracks from Frozen Video Diffusion Transformers},
  author = {Scharr, Luca and Favaro, Paolo},
  year   = {2026}
}
```

## Acknowledgements

This work builds on open-source models, code and data, and we thank everyone who released them. We are grateful to the authors of [CogVideoX](https://github.com/zai-org/CogVideo), [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [Cosmos-Predict2](https://github.com/nvidia-cosmos/cosmos-predict2) for releasing their models, to the [Hugging Face diffusers](https://github.com/huggingface/diffusers) team for the implementations we load them with, and to the authors of [TAP-Vid](https://github.com/google-deepmind/tapnet), [Kubric](https://github.com/google-research/kubric) and [DAVIS](https://davischallenge.org/) for their benchmarks and data. We also thank the authors of [DiffTrack](https://github.com/cvlab-kaist/DiffTrack), [HeFT](https://github.com/yuantianyu177/heft) and [CoTracker](https://github.com/facebookresearch/co-tracker) for releasing their code, which made the comparisons in the paper possible.

This work was supported by the Swiss National Science Foundation (SNSF), project 200304. Calculations were performed on UBELIX, the HPC cluster at the University of Bern.

## Licence

The code is released under the MIT licence. `frozen_dit_tracks/tapvid_metrics.py` is copied from [tapnet](https://github.com/google-deepmind/tapnet) (Apache-2.0). The checkpoints, datasets and DAVIS videos keep their own licences.
