"""Daily review video per camera: every saved frame of the day, in order, with the model's boxes drawn.

    python -m paraglider_detector.video                          # today so far, every enabled camera
    python -m paraglider_detector.video --date 2026-12-19 --camera merewether

Built from log.csv (boxes, classes, scores, session state) and the saved frames, so the model is not
re-run. Only frames that were saved (see `frames:` in config.yaml) can appear: with negatives off, the
video jumps from one hit / near miss to the next.

Layout (1760 x 720): on the left the whole frame scaled down to 1280 x 720 with every box the model
found (>= `floor`), coloured by class, thick and labelled when it is over that class's threshold, thin
when below. On the right up to three insets cut from the full-resolution frame at 1:1 (no scaling),
centred on the highest-scoring boxes, numbered to match the boxes on the left. A header shows the camera,
time and session state.

The monitor builds these by itself when `videos.enabled` is true (see Monitor.maintain_videos): each
day's video after the active hours end (or after midnight when running around the clock), plus any
earlier day that has frames but no up-to-date video. Files: <data_dir>/videos/<camera>/<YYYY-MM-DD>.mp4.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from .config import FRAME_KINDS, Camera, Config, load_config

log = logging.getLogger("paraglider_detector")

MAIN_W, MAIN_H = 1280, 720
PANEL_W = 480
N_INSETS = 3
LABEL_H = 26
INSET_H = MAIN_H // N_INSETS - LABEL_H         # 214
CANVAS_W, CANVAS_H = MAIN_W + PANEL_W, MAIN_H
FPS = 8

COLOURS = {"Paraglider": (60, 220, 60), "Hang glider": (0, 160, 255)}   # BGR
OTHER = (255, 220, 0)


def video_path(cfg: Config, camera_id: str, date: str) -> Path:
    return cfg.path(cfg.data_dir) / "videos" / camera_id / f"{date}.mp4"


def frame_days(cfg: Config, camera_id: str) -> dict[str, float]:
    """date -> newest saved frame's mtime, over every frame kind, for one camera."""
    out: dict[str, float] = {}
    root = cfg.path(cfg.data_dir) / "frames"
    for kind in FRAME_KINDS:
        cam_dir = root / kind / camera_id
        if not cam_dir.is_dir():
            continue
        for d in cam_dir.iterdir():
            if not d.is_dir() or not _is_date(d.name):
                continue
            newest = max((f.stat().st_mtime for f in d.iterdir() if f.is_file()), default=0.0)
            if newest:
                out[d.name] = max(out.get(d.name, 0.0), newest)
    return out


def pending(cfg: Config, cameras: list[Camera], now: datetime, include_today: bool) -> list[tuple[Camera, str]]:
    """(camera, date) pairs whose video is missing or older than that day's newest frame, within keep_days."""
    today = now.strftime("%Y-%m-%d")
    oldest = (now - timedelta(days=cfg.videos.keep_days)).strftime("%Y-%m-%d") if cfg.videos.keep_days else ""
    todo = []
    for cam in cameras:
        for date, newest in sorted(frame_days(cfg, cam.id).items()):
            if date > today or (date == today and not include_today) or date <= oldest:
                continue
            out = video_path(cfg, cam.id, date)
            if not out.exists() or out.stat().st_mtime < newest:
                todo.append((cam, date))
    return todo


def prune(cfg: Config, cameras: list[Camera], now: datetime) -> list[Path]:
    """Delete videos older than videos.keep_days (for these cameras). Returns what was deleted."""
    days = cfg.videos.keep_days
    if not days:
        return []
    cutoff = (now - timedelta(days=days)).strftime("%Y-%m-%d")
    removed = []
    for cam in cameras:
        cam_dir = cfg.path(cfg.data_dir) / "videos" / cam.id
        if not cam_dir.is_dir():
            continue
        for f in cam_dir.glob("*.mp4"):
            if _is_date(f.stem) and f.stem <= cutoff:
                f.unlink(missing_ok=True)
                removed.append(f)
    return removed


def _is_date(s: str) -> bool:
    try:
        datetime.strptime(s, "%Y-%m-%d")
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------- rendering
def read_rows(cfg: Config, camera_id: str, date: str) -> list[dict]:
    """The day's evaluated rows for one camera whose frame is still on disk, in time order."""
    log_path = cfg.path(cfg.data_dir) / "log.csv"
    if not log_path.exists():
        return []
    data_dir = cfg.path(cfg.data_dir)
    rows = []
    with log_path.open(newline="") as f:
        for r in csv.DictReader(f):
            if (r["camera"] == camera_id and r["time"].startswith(date) and r["status"] in ("ok", "collected")
                    and r["frame"] and (data_dir / r["frame"]).is_file()):
                rows.append(r)
    rows.sort(key=lambda r: r["time"])
    return rows


def _text(img, text, org, scale=0.55, colour=(255, 255, 255), thick=1, bg=None):
    import cv2
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 3, y - h - 4), (x + w + 3, y + base + 1), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)
    return w


def render(full, row: dict, thresholds: dict[str, float], title: str):
    """One video frame (CANVAS_H x CANVAS_W BGR) from a full-resolution BGR image and its log row."""
    import cv2
    import numpy as np
    H, W = full.shape[:2]
    s = min(MAIN_W / W, MAIN_H / H)
    sw, sh = int(round(W * s)), int(round(H * s))
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), np.uint8)
    ox, oy = (MAIN_W - sw) // 2, (MAIN_H - sh) // 2
    canvas[oy:oy + sh, ox:ox + sw] = cv2.resize(full, (sw, sh), interpolation=cv2.INTER_AREA)

    dets = sorted(json.loads(row.get("detections") or "[]"), key=lambda d: -d["conf"])
    for i, d in enumerate(dets):
        colour = COLOURS.get(d["cls"], OTHER)
        counted = d["cls"] in thresholds and d["conf"] >= thresholds[d["cls"]]
        x1, y1, x2, y2 = d["xyxy"]
        p1 = (int(ox + x1 * s) - 5, int(oy + y1 * s) - 5)
        p2 = (int(ox + x2 * s) + 5, int(oy + y2 * s) + 5)
        cv2.rectangle(canvas, p1, p2, colour, 3 if counted else 1)
        # short label (the colour gives the class, the inset spells it out) so nearby boxes don't collide
        tag = f"{i + 1}:" if i < N_INSETS else ""
        _text(canvas, f"{tag}{d['conf']:.2f}", (p1[0], max(46, p1[1] - 6)),
              scale=0.5 if counted else 0.4, colour=(0, 0, 0) if counted else colour,
              bg=colour if counted else None)

    # header
    cv2.rectangle(canvas, (0, 0), (MAIN_W, 30), (0, 0, 0), -1)
    x = 8 + _text(canvas, f"{title}   {row['time'].replace('T', '  ')}", (8, 21), 0.6)
    if row.get("detected") == "1":
        x += 16 + _text(canvas, "HIT", (x + 16, 21), 0.6, (0, 0, 0), 2, bg=(60, 220, 60))
    if row.get("in_session") == "1":
        _text(canvas, f"IN SESSION  hits {row.get('hits', '')}", (x + 16, 21), 0.6, (255, 255, 255), 2,
              bg=(0, 0, 200))
    x = MAIN_W - 330                                   # legend
    for cls, colour in COLOURS.items():
        x += 14 + _text(canvas, cls, (x, 21), 0.5, colour, 1)
    _text(canvas, "thick = counts", (x + 4, 21), 0.45, (200, 200, 200))

    # insets: full resolution, 1:1
    for i in range(N_INSETS):
        y0 = i * (INSET_H + LABEL_H)
        cv2.rectangle(canvas, (MAIN_W, y0), (CANVAS_W - 1, y0 + LABEL_H - 1), (40, 40, 40), -1)
        if i >= len(dets):
            if i == 0:
                _text(canvas, "no detections", (MAIN_W + 8, y0 + 18), 0.5, (160, 160, 160))
            continue
        d = dets[i]
        colour = COLOURS.get(d["cls"], OTHER)
        counted = d["cls"] in thresholds and d["conf"] >= thresholds[d["cls"]]
        _text(canvas, f"{i + 1}  {d['cls']} {d['conf']:.2f}" + ("  (counts)" if counted else ""),
              (MAIN_W + 8, y0 + 18), 0.55, colour, 2 if counted else 1)
        x1, y1, x2, y2 = d["xyxy"]
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        cx0 = int(min(max(cx - PANEL_W / 2, 0), max(W - PANEL_W, 0)))
        cy0 = int(min(max(cy - INSET_H / 2, 0), max(H - INSET_H, 0)))
        crop = full[cy0:cy0 + INSET_H, cx0:cx0 + PANEL_W].copy()
        cv2.rectangle(crop, (int(x1 - cx0) - 4, int(y1 - cy0) - 4), (int(x2 - cx0) + 4, int(y2 - cy0) + 4),
                      colour, 1)
        canvas[y0 + LABEL_H:y0 + LABEL_H + crop.shape[0], MAIN_W:MAIN_W + crop.shape[1]] = crop
    cv2.line(canvas, (MAIN_W, 0), (MAIN_W, CANVAS_H), (90, 90, 90), 1)
    return canvas


class _Writer:
    """H.264 through ffmpeg when available (plays anywhere), else OpenCV's mp4v."""

    def __init__(self, path: Path):
        self.path = path
        ffmpeg = shutil.which("ffmpeg")
        self.proc = self.cv = None
        if ffmpeg:
            self.proc = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{CANVAS_W}x{CANVAS_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset",
                 "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4",
                 str(path)], stdin=subprocess.PIPE)
        else:
            import cv2
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (CANVAS_W, CANVAS_H))

    def write(self, frame) -> None:
        if self.proc:
            self.proc.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self) -> None:
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {self.path}")
        else:
            self.cv.release()


def build(cfg: Config, cam: Camera, date: str) -> Path | None:
    """Write <data_dir>/videos/<camera>/<date>.mp4. Returns its path, or None if there were no frames."""
    import cv2
    rows = read_rows(cfg, cam.id, date)
    if not rows:
        return None
    out = video_path(cfg, cam.id, date)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    thresholds = cfg.thresholds_for(cam)
    data_dir = cfg.path(cfg.data_dir)
    writer = _Writer(tmp)
    n = 0
    try:
        for r in rows:
            img = cv2.imread(str(data_dir / r["frame"]), cv2.IMREAD_COLOR)
            if img is None:
                continue
            writer.write(render(img, r, thresholds, cam.name or cam.id))
            n += 1
    finally:
        writer.close()
    if not n:
        tmp.unlink(missing_ok=True)
        return None
    os.replace(tmp, out)
    log.info("[%s] video %s: %d frames", cam.id, out.relative_to(data_dir), n)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m paraglider_detector.video", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="YYYY-MM-DD (default today)")
    ap.add_argument("--camera", action="append", help="camera id (repeatable; default every enabled camera)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    cams = [c for c in cfg.cameras if (c.id in args.camera if args.camera else c.enabled)]
    if args.camera and len(cams) != len(set(args.camera)):
        raise SystemExit(f"unknown camera(s); known: {[c.id for c in cfg.cameras]}")
    for cam in cams:
        if build(cfg, cam, args.date) is None:
            log.info("[%s] no saved frames for %s", cam.id, args.date)


if __name__ == "__main__":
    main()
