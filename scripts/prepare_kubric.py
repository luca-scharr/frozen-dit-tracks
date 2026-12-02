#!/usr/bin/env python
"""Export Kubric MOVi-E validation clips to a TAP-Vid pickle for selection.

Uses kubric's point-tracking code (challenges/point_tracking/dataset.py) with
the settings of tapnet's create_kubric_eval_dataset: 256 x 256 frames, 256
tracks per clip, sampling stride 4, max_seg_id 25, max_sampled_frac 0.1, no
flip or crop. Track sampling is random, so TensorFlow is seeded (--seed 0).

    python scripts/prepare_kubric.py --kubric-root kubric --data-dir movi_e/256x256/1.0.0 \
        --shards 12 --out data/tapvid_kubric_val.pkl

Shards 00000-00011 of 64 give 47 clips; the paper selects settings on the first
20 of them (movi_e_val_00000 to movi_e_val_00019). Our export used
kubric commit 61f2422c84bab75006df33c6989e0b483db3ccfe, tensorflow 2.21.0 and
tensorflow-datasets 4.9.10.
Track sampling may differ across TensorFlow versions, which changes the
Kubric scores slightly but not the protocol. Needs tensorflow and
tensorflow_datasets; tensorflow_graphics is replaced by the one quaternion
function kubric uses if it is not installed.
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import pickle
import sys
import types
from glob import glob
from pathlib import Path

import numpy as np

TRAIN_SIZE = (256, 256)


def install_tensorflow_graphics_fallback(tf):
    """rotation_matrix_3d.from_quaternion, the only tensorflow_graphics call in
    kubric's dataset.py (standard unit quaternion (x, y, z, w) to matrix)."""
    try:
        import tensorflow_graphics.geometry.transformation.rotation_matrix_3d  # noqa: F401
        return
    except Exception:
        pass

    def from_quaternion(quaternion, name=None):
        x, y, z, w = tf.unstack(tf.convert_to_tensor(quaternion), axis=-1)
        tx, ty, tz = 2.0 * x, 2.0 * y, 2.0 * z
        twx, twy, twz = tx * w, ty * w, tz * w
        txx, txy, txz = tx * x, ty * x, tz * x
        tyy, tyz, tzz = ty * y, tz * y, tz * z
        m = tf.stack((1.0 - (tyy + tzz), txy - twz, txz + twy,
                      txy + twz, 1.0 - (txx + tzz), tyz - twx,
                      txz - twy, tyz + twx, 1.0 - (txx + tyy)), axis=-1)
        return tf.reshape(m, tf.concat((tf.shape(quaternion)[:-1], (3, 3)), axis=-1))

    names = ["tensorflow_graphics", "tensorflow_graphics.geometry",
             "tensorflow_graphics.geometry.transformation",
             "tensorflow_graphics.geometry.transformation.rotation_matrix_3d"]
    mods = [types.ModuleType(n) for n in names]
    mods[3].from_quaternion = from_quaternion
    mods[2].rotation_matrix_3d, mods[1].transformation, mods[0].geometry = mods[3], mods[2], mods[1]
    sys.modules.update(zip(names, mods))


def load_kubric_dataset(kubric_root: Path, tf):
    sys.path.insert(0, str(kubric_root))
    install_tensorflow_graphics_fallback(tf)
    path = kubric_root / "challenges" / "point_tracking" / "dataset.py"
    spec = importlib.util.spec_from_file_location("kubric_point_tracking_dataset", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kubric-root", type=Path, required=True, help="a clone of google-research/kubric")
    ap.add_argument("--data-dir", type=Path, required=True, help="tfds directory movi_e/256x256/1.0.0")
    ap.add_argument("--shards", type=int, default=12, help="use validation shards 0..N-1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import tensorflow as tf
    import tensorflow_datasets as tfds

    kb = load_kubric_dataset(args.kubric_root, tf)
    tf.random.set_seed(args.seed)
    builder = tfds.builder_from_directory(str(args.data_dir))
    shards = sorted(glob(str(args.data_dir / "movi_e-validation.tfrecord-*-of-*")))[:args.shards]
    if len(shards) < args.shards:
        raise SystemExit(f"found {len(shards)} validation shards, need {args.shards}")
    ds = tf.data.TFRecordDataset(shards).map(builder.info.features.deserialize_example,
                                             num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    add_tracks = functools.partial(kb.add_tracks, train_size=TRAIN_SIZE, vflip=False, random_crop=False,
                                   tracks_to_sample=256, sampling_stride=4, max_seg_id=25, max_sampled_frac=0.1)
    ds = ds.map(add_tracks, num_parallel_calls=1, deterministic=True)
    out = {}
    for i, ex in enumerate(tfds.as_numpy(ds)):
        video = np.clip(np.round((np.asarray(ex["video"]) + 1.0) * (255.0 / 2.0)), 0, 255).astype(np.uint8)
        points = np.asarray(ex["target_points"], np.float32) / np.array(TRAIN_SIZE[::-1], np.float32)
        out[f"movi_e_val_{i:05d}"] = {"video": video, "points": points,
                                      "occluded": np.asarray(ex["occluded"], bool)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = {"shards": [Path(s).name for s in shards], "clips": len(out), "seed": args.seed}
    args.out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(out)} clips to {args.out}")


if __name__ == "__main__":
    main()
