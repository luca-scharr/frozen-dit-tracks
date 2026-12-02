#!/usr/bin/env python
"""Extract the TAP-Vid-annotated clips from the Kinetics-700-2020 validation tarballs.

TAP-Vid Kinetics annotates the distinct (youtube_id, start, end) clips named
in tapvid_kinetics.csv. Instead of unpacking all 700 k700_val_*.tar.gz
archives (about 47 GB), this streams each archive once and writes out only
the annotated clips, flattened into one directory:

    python scripts/prepare_kinetics.py --csv tapvid_kinetics.csv \
        --tar-dir kinetics700_2020/val --out-dir data/kinetics_clips

Then build the pickle shards with tapnet's generator (needs absl-py,
ffmpeg-python and an ffmpeg binary, no TensorFlow):

    python tapnet/tapnet/tapvid/generate_tapvid.py --input_csv_path=tapvid_kinetics.csv \
        --video_root_path=data/kinetics_clips --output_base_path=data/tapvid_kinetics --num_shards=10

Our copy of the archives held 1,144 of the 1,147 annotated clips; the
missing names are written to <out-dir>/../kinetics_clips.manifest.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import tarfile
from pathlib import Path


def wanted_clip_names(csv_path: Path) -> set[str]:
    names = set()
    with open(csv_path) as f:
        for line in f:
            if line.strip():
                youtube_id, start, end = line.split(",", 3)[:3]
                names.add(f"{youtube_id}_{int(start):06d}_{int(end):06d}.mp4")
    return names


def scan(task):
    tar_path, out_dir, wanted = task
    found = []
    try:
        with tarfile.open(tar_path, "r|gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if not member.isfile() or name not in wanted:
                    continue
                src = tar.extractfile(member)
                if src is None:
                    continue
                tmp = Path(out_dir) / (name + ".part")
                with open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                tmp.replace(Path(out_dir) / name)
                found.append(name)
    except Exception as exc:
        return tar_path, found, f"{type(exc).__name__}: {exc}"
    return tar_path, found, ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--tar-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wanted = wanted_clip_names(args.csv)
    tars = sorted(args.tar_dir.glob("k700_val_*.tar.gz"))
    print(f"{len(wanted)} annotated clips; scanning {len(tars)} archives", flush=True)
    found, errors = set(), {}
    with mp.Pool(args.workers) as pool:
        for i, (tar_path, names, err) in enumerate(
                pool.imap_unordered(scan, [(str(t), str(args.out_dir), frozenset(wanted)) for t in tars]), 1):
            found.update(names)
            if err:
                errors[Path(tar_path).name] = err
            if i % 50 == 0 or i == len(tars):
                print(f"  {i}/{len(tars)} archives, {len(found)} clips", flush=True)
    missing = sorted(wanted - found)
    manifest = {"num_wanted": len(wanted), "num_found": len(found), "missing": missing, "archive_errors": errors}
    path = args.out_dir.parent / "kinetics_clips.manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(found)} clips extracted, {len(missing)} missing; wrote {path}")


if __name__ == "__main__":
    main()
