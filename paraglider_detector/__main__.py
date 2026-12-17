"""Run the detector on image files or folders and print one JSON line per image.

    python -m paraglider_detector photo.jpg more_photos/ [--config config.yaml] [--all]

Exit code is 0 if any image was positive, 1 if none were (handy for shell scripts).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import build_detector, load_config
from .stages.fetch import IMAGE_EXTS


def iter_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXTS)
        else:
            yield p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m paraglider_detector", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="image files and/or folders")
    ap.add_argument("--config", help="path to config.yaml")
    ap.add_argument("--all", action="store_true", help="also print sub-threshold detections")
    args = ap.parse_args(argv)

    detector = build_detector(load_config(args.config))
    any_positive = False
    for path in iter_images(args.paths):
        ctx = detector.run(path)
        out = {"image": str(path), **ctx.result}
        if args.all:
            out["all_detections"] = ctx.detections
        any_positive |= ctx.result["detected"]
        print(json.dumps(out))
    return 0 if any_positive else 1


if __name__ == "__main__":
    sys.exit(main())
