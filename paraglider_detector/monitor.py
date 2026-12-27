"""Live loop over several cameras: every `interval` seconds, poll each camera -> chain -> that camera's
own session trigger -> notify ("session started" / "session over").

    python -m paraglider_detector.monitor                        # all enabled cameras in config.yaml
    python -m paraglider_detector.monitor --camera strzelecki     # just one (repeatable)
    python -m paraglider_detector.monitor --collect-only          # no model: save new frames from ALL cameras (incl. disabled)
    python -m paraglider_detector.monitor --source folder:some/frames --interval 0   # dry run on saved images
    python -m paraglider_detector.monitor --test-email            # send one sample email and exit

Each camera is independent: its own fetcher (ETag/Last-Modified), stale check, thresholds and
session, so a hit on one camera never counts toward another. They share one loaded YOLO model.

Sessions (per camera): one notification when `min_hits` positive frames arrive within
`hit_window_minutes`, then silence while it continues, then one more when nothing has been seen for
`session_end_minutes` (or when `active_hours` end, e.g. 21:00). Outside `active_hours` nothing is
fetched or run.

Every new frame is appended to <data_dir>/log.csv (camera, per-class max confidence, ...) so replay.py
can re-tune thresholds later. Each frame is a hit (counted toward a session), a near miss (some logged
class >= frames.near_miss_conf) or a negative; per `frames:` in config.yaml it is saved to
<data_dir>/frames/<kind>/<camera>/YYYY-MM-DD/ and that kind's day folders older than its keep_days are
deleted (checked hourly). The `frames:` section is re-read on every poll, so it needs no restart.
--collect-only saves every frame to frames/collected/ and never deletes anything.
Unchanged images (HTTP 304 / same bytes) are not logged; failed fetches are logged as errors.
Neither counts as a hit or a miss. Session starts and ends are logged as their own rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import signal
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from . import build_detector, load_config, make_detect
from .chain import Chain, Context
from . import video
from .config import FRAME_KINDS, Camera, Config, in_hours, load_live, next_start
from .notify import Notifier, SessionEvent, build_message, check_email_config, describe_recipients, send
from .trigger import Session, SessionTrigger

log = logging.getLogger("paraglider_detector")


def _ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".img"


@dataclass
class CameraWorker:
    camera: Camera
    chain: Chain
    session: dict = field(default_factory=dict)  # SessionTrigger keyword arguments (Config.session_for)
    chain_thresholds: dict[str, float] = None    # the classes (and thresholds) that count as a hit
    triggers: dict[str, SessionTrigger] = field(init=False)   # one per class: each has its own sessions + emails
    stale_polls: int = 0
    exhausted: bool = False

    def __post_init__(self):
        if self.chain_thresholds is None:
            decide = next((s for s in self.chain.stages if hasattr(s, "thresholds")), None)
            self.chain_thresholds = dict(decide.thresholds) if decide else {}
        self.triggers = {c: SessionTrigger(**self.session) for c in self.chain_thresholds}

    @property
    def active(self) -> bool:
        return any(t.active for t in self.triggers.values())

    @property
    def hits(self) -> int:
        """The furthest-along class's hits (running session first), for the log and the review video."""
        return max(((t.active, t.hits) for t in self.triggers.values()), default=(False, 0))[1]


class Monitor:
    def __init__(self, cfg: Config, workers: list[CameraWorker],
                 notify: Callable[[SessionEvent], None] | None = None, collect_only: bool = False,
                 use_schedule: bool = True, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep):
        if not workers:
            raise ValueError("no cameras to monitor")
        self.cfg = cfg
        self.workers = workers
        self.notify = notify if notify is not None else Notifier(cfg)
        self.collect_only = collect_only
        self.hours = cfg.hours() if use_schedule else None
        self.clock = clock
        self.sleep = sleep
        self.paused = False
        self.next_prune = 0.0
        self._settings_error = ""
        # first video check 5 min after start (a quick dry run / test never starts a build), then hourly
        self.next_video = clock() + 300
        self.video_thread: threading.Thread | None = None
        self.data_dir = cfg.path(cfg.data_dir)
        self.log_path = self.data_dir / "log.csv"
        self.fields = (["time", "camera", "status", "image_hash", "last_modified", "detected", "in_session", "hits"]
                       + [f"max_conf_{c}" for c in cfg.log_classes]
                       + ["n_detections", "frame", "note", "detections"])
        self._check_log_header()

    # ------------------------------------------------------------------ log + frames
    def _check_log_header(self) -> None:
        if self.log_path.exists():
            with self.log_path.open(newline="") as f:
                header = next(csv.reader(f), None)
            if header and header != self.fields:
                raise RuntimeError(f"{self.log_path} has different columns (log_classes changed, or an older "
                                   f"version of the log). Rename or move it and start again.")

    def _write_row(self, row: dict) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with self.log_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.fields)
            if new:
                w.writeheader()
            w.writerow(row)

    def frame_kind(self, ctx: Context) -> str:
        """hits | near_misses | negatives (collected, with --collect-only: no model, nothing to sort by)."""
        if self.collect_only:
            return "collected"
        r = ctx.result
        if r.get("detected"):
            return "hits"
        if any(v >= self.cfg.frames.near_miss_conf for v in r.get("max_conf", {}).values()):
            return "near_misses"
        return "negatives"

    def _save_frame(self, cam: Camera, ctx: Context) -> str:
        if not ctx.image_bytes:
            return ""
        kind = self.frame_kind(ctx)
        if kind != "collected" and not self.cfg.frames.rule(kind).save:
            return ""
        t = datetime.fromtimestamp(ctx.timestamp)
        out = (self.data_dir / "frames" / kind / cam.id / t.strftime("%Y-%m-%d")
               / f"{t.strftime('%H%M%S')}_{(ctx.image_hash or 'nohash')[:8]}{_ext(ctx.image_bytes)}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(ctx.image_bytes)
        return str(out.relative_to(self.data_dir))

    def refresh_settings(self) -> None:
        """Re-read the `frames:` and `videos:` sections of config.yaml (every poll), so edits apply without a
        restart. A broken edit (bad yaml, a typo) is reported once and the last good settings are kept."""
        if self.cfg.source is None:
            return
        try:
            frames, videos = load_live(self.cfg.source)
        except Exception as e:  # noqa: BLE001
            if str(e) != self._settings_error:
                log.warning("frames/videos settings not reloaded (%s); keeping the previous ones", e)
                self._settings_error = str(e)
            return
        self._settings_error = ""
        if frames != self.cfg.frames:
            log.info("frames settings changed: %s", describe_frames(frames))
            self.cfg.frames = frames
            self.next_prune = 0.0                   # apply new keep_days now, not in up to an hour
        if videos != self.cfg.videos:
            log.info("videos settings changed: %s", describe_videos(videos))
            self.cfg.videos = videos
            self.next_video = 0.0

    def maintain_videos(self) -> threading.Thread | None:
        """Hourly (and right after a settings change or when the active hours end): delete videos older than
        videos.keep_days and, if videos.enabled, build every missing / out-of-date daily video in a
        background thread, so polling carries on. Today's video is only built once monitoring has paused
        for the night (or tomorrow, when running around the clock). Returns the thread, if one was started."""
        now = self.clock()
        if self.collect_only or now < self.next_video:
            return None
        if self.video_thread is not None and self.video_thread.is_alive():
            return None                             # still busy: look again next poll
        self.next_video = now + 3600
        cams = [w.camera for w in self.workers]
        today = datetime.fromtimestamp(now)
        removed = video.prune(self.cfg, cams, today)
        if removed:
            log.info("deleted %d video(s) older than %d days", len(removed), self.cfg.videos.keep_days)
        if not self.cfg.videos.enabled:
            return None
        todo = video.pending(self.cfg, cams, today, include_today=self.paused)
        if not todo:
            return None

        def work():
            for cam, date in todo:
                try:
                    video.build(self.cfg, cam, date)
                except Exception:  # noqa: BLE001 - a failed video must never kill the monitor
                    log.exception("[%s] video for %s failed", cam.id, date)

        log.info("building %d video(s) in the background: %s", len(todo),
                 ", ".join(f"{c.id} {d}" for c, d in todo))
        self.video_thread = threading.Thread(target=work, name="videos", daemon=True)
        self.video_thread.start()
        return self.video_thread

    def housekeeping(self) -> None:
        self.refresh_settings()
        self.prune_frames()
        self.maintain_videos()

    def prune_frames(self) -> list[Path]:
        """Delete day folders older than each kind's keep_days, for this monitor's cameras only.
        Returns what was deleted. At most once an hour (and straight after a settings change).
        Never in --collect-only, and frames/collected/ is never touched."""
        now = self.clock()
        if self.collect_only or now < self.next_prune:
            return []
        self.next_prune = now + 3600
        today = datetime.fromtimestamp(now)
        removed = []
        for kind in FRAME_KINDS:
            days = self.cfg.frames.rule(kind).keep_days
            if not days:
                continue
            cutoff = (today - timedelta(days=days)).strftime("%Y-%m-%d")
            for w in self.workers:
                cam_dir = self.data_dir / "frames" / kind / w.camera.id
                if not cam_dir.is_dir():
                    continue
                for d in sorted(cam_dir.iterdir()):
                    try:
                        datetime.strptime(d.name, "%Y-%m-%d")
                    except ValueError:
                        continue                          # not a day folder: leave it alone
                    if d.is_dir() and d.name <= cutoff:
                        shutil.rmtree(d, ignore_errors=True)
                        removed.append(d)
        if removed:
            log.info("deleted %d old day folder(s) of frames: %s", len(removed),
                     ", ".join(f"{p.parent.parent.name}/{p.parent.name}/{p.name}" for p in removed))
        return removed

    # ------------------------------------------------------------------ sessions
    def _emit(self, w: CameraWorker, cls: str, kind: str, s: Session, ctx: Context | None = None, frame: str = "") -> None:
        row = {k: "" for k in self.fields}
        t = s.confirmed if kind == "start" else (s.ended or self.clock())
        row.update(time=datetime.fromtimestamp(t).isoformat(timespec="seconds"), camera=w.camera.id,
                   status=f"session_{kind}", in_session=int(kind == "start"), hits=s.hits, frame=frame,
                   note=f"{cls}: " + (f"first seen {datetime.fromtimestamp(s.started):%H:%M:%S}" if kind == "start"
                                       else f"{s.end_reason}; last seen {datetime.fromtimestamp(s.last_seen):%H:%M:%S}"))
        self._write_row(row)
        ev = SessionEvent(kind=kind, camera=w.camera, session=replace(s), cls=cls,  # session: a snapshot
                          image=ctx.image if ctx is not None else None,
                          detections=[d for d in ctx.result.get("detections", []) if d["cls"] == cls]
                          if ctx is not None else [],
                          frame=frame)
        try:
            self.notify(ev)
        except Exception:  # noqa: BLE001 - a failed email must never kill the monitor
            log.exception("[%s] notify failed", w.camera.id)

    def _check_end(self, w: CameraWorker, t: float) -> None:
        for cls, trig in w.triggers.items():
            s = trig.check(t)
            if s:
                self._emit(w, cls, "end", s)

    def close_sessions(self, reason: str) -> None:
        """End every open session now (sends 'session over'), e.g. when the active hours end."""
        now = self.clock()
        for w in self.workers:
            for cls, trig in w.triggers.items():
                s = trig.close(now, reason)
                if s:
                    self._emit(w, cls, "end", s)

    # ------------------------------------------------------------------ one camera, one poll
    def poll(self, w: CameraWorker) -> dict | None:
        """Poll one camera. Returns the logged row, or None if there was nothing new."""
        cam = w.camera
        row = {k: "" for k in self.fields}
        row["camera"] = cam.id
        try:
            ctx = w.chain.run()
        except Exception as e:  # noqa: BLE001 - a bad frame must never kill the monitor
            log.error("[%s] frame failed: %s: %s", cam.id, type(e).__name__, e)
            row.update(time=datetime.now().isoformat(timespec="seconds"), status="error",
                       note=f"{type(e).__name__}: {e}"[:300], in_session=int(w.active), hits=w.hits)
            self._write_row(row)
            self._check_end(w, self.clock())
            return row

        if ctx.halted:
            if ctx.halt_reason == "source exhausted":
                w.exhausted = True
            elif ctx.halt_reason == "stale":
                w.stale_polls += 1
                if w.stale_polls == self.cfg.stale_warn_after:
                    log.warning("[%s] no new image for %d polls - camera offline?", cam.id, w.stale_polls)
            self._check_end(w, self.clock())
            return None

        if w.stale_polls >= self.cfg.stale_warn_after:
            log.info("[%s] new images again", cam.id)
        w.stale_polls = 0
        row.update(time=datetime.fromtimestamp(ctx.timestamp).isoformat(timespec="seconds"),
                   image_hash=ctx.image_hash or "", last_modified=ctx.meta.get("last_modified", ""),
                   note=ctx.meta.get("source_file", ""))

        if self.collect_only:
            row.update(status="collected", frame=self._save_frame(cam, ctx))
            self._write_row(row)
            log.info("[%s] saved %s", cam.id, row["frame"])
            return row

        r = ctx.result
        self._check_end(w, ctx.timestamp)
        started = {}
        for cls, trig in w.triggers.items():
            conf = r["max_conf"].get(cls, 0.0)
            started[cls] = trig.update(ctx.timestamp, conf >= w.chain_thresholds[cls], conf)
        row.update(status="ok", detected=int(r["detected"]), in_session=int(w.active),
                   hits=w.hits, n_detections=len(ctx.detections), detections=json.dumps(ctx.detections),
                   **{f"max_conf_{c}": f"{v:.4f}" for c, v in r["max_conf"].items()})
        row["frame"] = self._save_frame(cam, ctx)
        self._write_row(row)

        log.info("[%s] detected=%s session=%s hits=%d max_conf=%s", cam.id, r["detected"],
                 "yes" if w.active else "no", w.hits,
                 {c: round(v, 2) for c, v in r["max_conf"].items()})
        for cls, s in started.items():
            if s:
                self._emit(w, cls, "start", s, ctx, row["frame"])
        return row

    def tick(self) -> bool:
        """Poll every camera once. Returns False when every source is exhausted (folder replay)."""
        self.housekeeping()
        for w in self.workers:
            if not w.exhausted:
                self.poll(w)
        return not all(w.exhausted for w in self.workers)

    def active_now(self) -> bool:
        """Handles the active-hours schedule. Returns False (after closing sessions once) outside it."""
        if self.hours is None:
            return True
        now = datetime.fromtimestamp(self.clock())
        if in_hours(now, self.hours):
            if self.paused:
                self.paused = False
                log.info("active hours started: monitoring again")
            return True
        if not self.paused:
            self.paused = True
            self.close_sessions(f"monitoring stopped for the night at {now:%H:%M}")
            self.next_video = 0.0                   # the day is over: build today's videos now
            log.info("outside active hours (%s): paused until %s", self.cfg.active_hours,
                     next_start(now, self.hours).strftime("%Y-%m-%d %H:%M"))
        return False

    def run(self, max_ticks: int | None = None) -> None:
        interval = max(0.0, float(self.cfg.interval))
        start = time.monotonic()
        n = 0
        while max_ticks is None or n < max_ticks:
            if not self.active_now():
                self.housekeeping()                 # settings, clean-up and videos still run at night
                now = datetime.fromtimestamp(self.clock())
                self.sleep(max(1.0, min(60.0, (next_start(now, self.hours) - now).total_seconds())))
                start = time.monotonic()
                continue
            if not self.tick():
                log.info("all sources exhausted, stopping")
                return
            n += 1
            if interval:
                # stay on a fixed grid; if a tick overran, skip to the next slot instead of bunching up
                slots = int((time.monotonic() - start) // interval) + 1
                self.sleep(max(0.0, start + slots * interval - time.monotonic()))


def describe_frames(f) -> str:
    def one(kind):
        r = f.rule(kind)
        return f"{kind} {'saved' if r.save else 'not saved'}, kept {f'{r.keep_days} d' if r.keep_days else 'forever'}"
    return "; ".join(one(k) for k in FRAME_KINDS) + f" (near miss >= {f.near_miss_conf:g})"


def describe_videos(v) -> str:
    return (f"{'on' if v.enabled else 'off'}, kept {f'{v.keep_days} d' if v.keep_days else 'forever'}")


def build_workers(cfg: Config, collect_only: bool = False, detect=None) -> list[CameraWorker]:
    """One chain (and one trigger per class) per camera; a single Detect (model) shared by all of them.

    Detection runs on enabled cameras only; collect_only fetches every camera in cfg.cameras
    (a disabled camera can still supply training frames, e.g. negatives).
    """
    from .stages.fetch import FetchURL
    cams = [c for c in cfg.cameras if c.enabled or collect_only]
    if not collect_only and detect is None:
        detect = make_detect(cfg)
    return [CameraWorker(
        camera=cam,
        chain=build_detector(cfg, detect=detect, thresholds=cfg.thresholds_for(cam),
                             source_stage=FetchURL(cam.url, timeout=cfg.fetch_timeout),
                             skip_unchanged=True, collect_only=collect_only),
        session=cfg.session_for(cam),
        chain_thresholds=cfg.thresholds_for(cam),
    ) for cam in cams]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m paraglider_detector.monitor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--camera", action="append", help="only this camera id (repeatable)")
    ap.add_argument("--source", help="testing: replace the cameras with folder:<path> (one pseudo-camera 'test')")
    ap.add_argument("--interval", type=float, help="override config interval (seconds)")
    ap.add_argument("--max-ticks", type=int)
    ap.add_argument("--collect-only", action="store_true", help="no model: just save every new frame")
    ap.add_argument("--ignore-hours", action="store_true", help="run around the clock (ignore active_hours)")
    ap.add_argument("--test-email", action="store_true", help="send one sample 'session started' email to each list and exit")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.interval is not None:
        cfg.interval = args.interval

    if args.test_email:
        cfg.email.enabled = True
        check_email_config(cfg.email)
        now = time.time()
        cam = Camera(id="test", url="", name="Test camera")
        for cls, people in cfg.email.recipients.items():
            if not people:
                continue
            ev = SessionEvent("start", cam, Session(started=now - 120, confirmed=now, last_seen=now, hits=2,
                                                    peak_conf=0.8), cls=cls)
            send(build_message(ev, cfg.email), cfg.email)
            log.info("%s test email sent to %s", cls, ", ".join(people))
        return
    if not args.collect_only:
        check_email_config(cfg.email)

    if args.source:
        from .stages.fetch import FolderSource
        kind, _, value = args.source.partition(":")
        if kind != "folder":
            raise SystemExit("--source must be folder:<path>")
        cam = Camera(id="test", url="", name=f"folder {value}")
        workers = [CameraWorker(cam, build_detector(cfg, source_stage=FolderSource(cfg.path(value)),
                                                    skip_unchanged=True, collect_only=args.collect_only),
                                cfg.session_for(cam), cfg.thresholds_for(cam))]
    else:
        if args.camera:
            known = {c.id for c in cfg.cameras}
            missing = set(args.camera) - known
            if missing:
                raise SystemExit(f"unknown camera(s) {sorted(missing)}; known: {sorted(known)}")
            # an explicitly named camera runs even if `enabled: false`
            cfg.cameras = [c for c in cfg.cameras if c.id in args.camera]
            for c in cfg.cameras:
                c.enabled = True
        workers = build_workers(cfg, collect_only=args.collect_only)

    for w in workers:
        log.info("[%s] %s  thresholds=%s  session: %d hits within %g min, ends after %g min quiet",
                 w.camera.id, w.camera.url or w.camera.name, w.chain_thresholds, w.session["min_hits"],
                 w.session["window_s"] / 60, w.session["end_after_s"] / 60)
    use_schedule = not (args.ignore_hours or args.source)
    if not args.collect_only:
        log.info("frames: %s", describe_frames(cfg.frames))
        log.info("videos: %s", describe_videos(cfg.videos))
    log.info("polling %d camera(s) every %ss%s, %s, email %s", len(workers), cfg.interval,
             " (collect only, no model)" if args.collect_only else "",
             f"active {cfg.active_hours}" if use_schedule and cfg.active_hours else "around the clock",
             "on -> " + describe_recipients(cfg.email) if cfg.email.enabled else "off (log only)")
    mon = Monitor(cfg, workers, collect_only=args.collect_only, use_schedule=use_schedule)

    def _stop(signum, frame):              # systemctl stop / restart sends SIGTERM: stop like Ctrl-C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _stop)
    try:
        mon.run(args.max_ticks)
    except KeyboardInterrupt:
        open_ = [w.camera.id for w in workers if w.active]
        log.info("stopped%s", f" (sessions still open, no 'over' email sent: {open_})" if open_ else "")


if __name__ == "__main__":
    main()
