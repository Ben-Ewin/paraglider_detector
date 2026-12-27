"""Tests for everything except the YOLO model itself (a fake Detect stage stands in for it).

    python -m unittest discover -s tests -v
"""
import csv
import functools
import http.server
import io
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paraglider_detector import build_detector  # noqa: E402
from paraglider_detector.chain import Chain, Context  # noqa: E402
from paraglider_detector import notify as notify_mod  # noqa: E402
from paraglider_detector.config import (Camera, Config, EmailConfig, FrameRule, FramesConfig, VideosConfig,  # noqa: E402
                                        in_hours, load_config, next_start, parse_cameras, parse_frames,
                                        parse_hours)
from paraglider_detector.monitor import CameraWorker, Monitor, build_workers  # noqa: E402
from paraglider_detector.stages import Decide, FetchURL, FolderSource, Load, SkipIfUnchanged  # noqa: E402
from paraglider_detector.trigger import Session, SessionTrigger  # noqa: E402
import replay  # noqa: E402

THRESH = {"Paraglider": 0.5, "Hang glider": 0.6}


def jpeg(color, size=(32, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "JPEG")
    return buf.getvalue()


class FakeDetect:
    """Returns canned detections keyed by the source file's stem; a stem containing "boom" raises.
    ``times`` optionally sets the frame time (seconds) per stem, to test the time-based session logic."""

    def __init__(self, table, times=None):
        self.table = table
        self.times = times or {}

    def __call__(self, ctx):
        stem = Path(ctx.meta.get("source_file", "")).stem
        if "boom" in stem:
            raise RuntimeError("model exploded")
        if stem in self.times:
            ctx.timestamp = self.times[stem]
        ctx.detections = [{"cls": c, "conf": p, "xyxy": [0, 0, 1, 1]} for c, p in self.table.get(stem, [])]
        return ctx


class TestDecide(unittest.TestCase):
    def run_decide(self, dets, thresholds=THRESH):
        ctx = Context(detections=[{"cls": c, "conf": p} for c, p in dets])
        return Decide(thresholds, ["Paraglider", "Hang glider"])(ctx).result

    def test_per_class_thresholds(self):
        self.assertTrue(self.run_decide([("Paraglider", 0.5)])["detected"])     # >= is inclusive
        self.assertFalse(self.run_decide([("Paraglider", 0.49)])["detected"])
        self.assertFalse(self.run_decide([("Hang glider", 0.55)])["detected"])   # below its own 0.6
        r = self.run_decide([("Hang glider", 0.7), ("Paraglider", 0.2), ("Paraglider", 0.9)])
        self.assertTrue(r["detected"])
        self.assertEqual(r["count"], 2)
        self.assertEqual(r["max_conf"], {"Paraglider": 0.9, "Hang glider": 0.7})

    def test_class_not_in_thresholds_is_ignored_but_logged(self):
        r = self.run_decide([("Hang glider", 0.99)], thresholds={"Paraglider": 0.5})
        self.assertFalse(r["detected"])
        self.assertEqual(r["max_conf"]["Hang glider"], 0.99)

    def test_no_detections(self):
        r = self.run_decide([])
        self.assertEqual((r["detected"], r["count"]), (False, 0))
        self.assertEqual(r["max_conf"], {"Paraglider": 0.0, "Hang glider": 0.0})


class TestSessionTrigger(unittest.TestCase):
    def test_two_hits_within_window_start_a_session(self):
        tr = SessionTrigger(min_hits=2, window_s=600, end_after_s=2700)
        self.assertIsNone(tr.update(0, True, 0.6))
        self.assertIsNone(tr.update(60, False))            # a miss in between doesn't matter
        s = tr.update(300, True, 0.8)
        self.assertIsNotNone(s)
        self.assertEqual((s.started, s.confirmed, s.hits, s.peak_conf), (0, 300, 2, 0.8))
        self.assertIsNone(tr.update(360, True, 0.9))       # already in a session: no second "start"
        self.assertEqual((tr.session.hits, tr.session.last_seen, tr.session.peak_conf), (3, 360, 0.9))

    def test_hits_too_far_apart_never_start(self):
        tr = SessionTrigger(2, 600, 2700)
        self.assertIsNone(tr.update(0, True))
        self.assertIsNone(tr.update(601, True))            # 10 min + 1 s later: the first hit has expired
        self.assertFalse(tr.active)
        self.assertIsNotNone(tr.update(1000, True))        # 601 and 1000 are within 10 min

    def test_ends_after_quiet_period_then_restarts(self):
        tr = SessionTrigger(2, 600, 2700)
        tr.update(0, True)
        tr.update(60, True)
        tr.update(1000, True)                              # last seen 1000
        self.assertIsNone(tr.check(1000 + 2699))
        s = tr.check(1000 + 2700)
        self.assertEqual((s.ended, s.end_reason, s.started, s.last_seen), (3700, "no detections for 45 min", 0, 1000))
        self.assertFalse(tr.active)
        self.assertIsNone(tr.update(3800, True))           # a new session needs 2 hits again
        self.assertIsNotNone(tr.update(3900, True))

    def test_close(self):
        tr = SessionTrigger(2, 600, 2700)
        self.assertIsNone(tr.close(5, "night"))
        tr.update(0, True)
        tr.update(1, True)
        s = tr.close(10, "night")
        self.assertEqual((s.end_reason, s.ended), ("night", 10))
        self.assertFalse(tr.active)

    def test_min_hits_one_and_invalid(self):
        self.assertIsNotNone(SessionTrigger(1).update(0, True))
        with self.assertRaises(ValueError):
            SessionTrigger(0)


class TestConfig(unittest.TestCase):
    def test_per_camera_overrides(self):
        cams = parse_cameras([{"id": "a", "url": "u"}, {"id": "b", "url": "u", "thresholds": {"Paraglider": 0.7},
                                                       "min_hits": 3, "hit_window_minutes": 15}])
        cfg = Config(thresholds=THRESH, min_hits=2, hit_window_minutes=10, session_end_minutes=45, cameras=cams)
        self.assertEqual(cfg.thresholds_for(cams[0]), THRESH)
        self.assertEqual(cfg.thresholds_for(cams[1]), {"Paraglider": 0.7})
        self.assertEqual(cfg.session_for(cams[0]), {"min_hits": 2, "window_s": 600, "end_after_s": 2700})
        self.assertEqual(cfg.session_for(cams[1]), {"min_hits": 3, "window_s": 900, "end_after_s": 2700})

    def test_old_consecutive_key_explains_itself(self):
        with self.assertRaisesRegex(ValueError, "min_hits"):
            parse_cameras([{"id": "a", "url": "u", "consecutive": 2}])

    def test_active_hours(self):
        h = parse_hours("05:00-21:00")
        at = lambda hh, mm=0: datetime(2026, 12, 18, hh, mm)
        self.assertEqual([in_hours(at(x, m), h) for x, m in [(4, 59), (5, 0), (12, 0), (20, 59), (21, 0), (23, 0)]],
                         [False, True, True, True, False, False])
        self.assertEqual(next_start(at(21, 0), h), datetime(2026, 12, 19, 5, 0))
        self.assertEqual(next_start(at(3, 0), h), datetime(2026, 12, 18, 5, 0))
        night = parse_hours("22:00-02:00")                 # spans midnight
        self.assertEqual([in_hours(at(x), night) for x in (21, 23, 1, 2)], [False, True, True, False])
        self.assertTrue(in_hours(at(3), None))
        for bad in ("5-21", "05:00", "05:00-05:00"):
            with self.assertRaises(ValueError):
                parse_hours(bad)

    def test_bad_cameras(self):
        with self.assertRaises(ValueError):
            parse_cameras([{"id": "a", "url": "u"}, {"id": "a", "url": "v"}])
        with self.assertRaises(ValueError):
            parse_cameras([{"id": "a/b", "url": "u"}])
        with self.assertRaises(ValueError):
            parse_cameras([{"id": "a", "url": "u", "threshold": 0.5}])     # typo'd key

    def test_shipped_config_loads(self):
        cfg = load_config()
        self.assertEqual(cfg.thresholds, {"Paraglider": 0.60, "Hang glider": 0.60})
        self.assertIn("Hang glider", cfg.log_classes)                        # logged every frame, for replay.py
        self.assertEqual((cfg.min_hits, cfg.hit_window_minutes, cfg.active_hours), (2, 10, "05:00-21:00"))
        self.assertTrue(30 <= cfg.session_end_minutes <= 60)
        self.assertEqual([c.id for c in cfg.cameras], ["merewether", "dudley", "dudley_west", "strzelecki"])
        self.assertEqual(len({c.url for c in cfg.cameras}), 4)
        self.assertEqual([c.id for c in cfg.cameras if not c.enabled], ["dudley_west"])


class TestLoadAndChain(unittest.TestCase):
    def test_load_bytes_path_and_hash(self):
        data = jpeg("red")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.jpg"
            p.write_bytes(data)
            a = Load()(Context(source=p))
            b = Load()(Context(source=data))
        self.assertEqual(a.image.size, (32, 24))
        self.assertEqual(a.image.mode, "RGB")
        self.assertEqual(a.image_hash, b.image_hash)

    def test_skip_if_unchanged_halts_chain(self):
        seen = []
        chain = Chain(Load(), SkipIfUnchanged(), lambda ctx: seen.append(1) or ctx)
        self.assertFalse(chain.run(jpeg("red")).halted)
        ctx = chain.run(jpeg("red"))
        self.assertEqual((ctx.halted, ctx.halt_reason), (True, "stale"))
        self.assertFalse(chain.run(jpeg("blue")).halted)
        self.assertEqual(len(seen), 2)


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


class TestFetchURL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        handler = functools.partial(_QuietHandler, directory=str(cls.dir))
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        shutil.rmtree(cls.dir)

    def put(self, name, data, mtime_offset=0):
        p = self.dir / name
        p.write_bytes(data)
        t = time.time() + mtime_offset
        os.utime(p, (t, t))

    def test_new_then_304_then_changed(self):
        self.put("cam.jpg", jpeg("red"))
        f = FetchURL(f"{self.base}/cam.jpg", timeout=5)
        ctx = f(Context())
        self.assertFalse(ctx.halted)
        self.assertEqual(ctx.image_bytes, jpeg("red"))
        self.assertTrue(ctx.meta["last_modified"])
        self.assertEqual(f(Context()).halt_reason, "stale")              # 304, nothing downloaded
        self.put("cam.jpg", jpeg("blue"), mtime_offset=5)                # Last-Modified has 1 s resolution
        ctx = f(Context())
        self.assertFalse(ctx.halted)
        self.assertEqual(ctx.image_bytes, jpeg("blue"))

    def test_truncated_jpeg_raises_and_is_refetched(self):
        good = jpeg("green")
        self.put("trunc.jpg", good[:-50])
        f = FetchURL(f"{self.base}/trunc.jpg", timeout=5)
        with self.assertRaises(IOError):
            f(Context())
        self.put("trunc.jpg", good)       # same second: would be a 304 if validators had been stored
        self.assertEqual(f(Context()).image_bytes, good)

    def test_not_an_image_and_404(self):
        self.put("page.html", b"<html></html>")
        with self.assertRaises(ValueError):
            FetchURL(f"{self.base}/page.html", timeout=5)(Context())
        with self.assertRaises(Exception):
            FetchURL(f"{self.base}/missing.jpg", timeout=5)(Context())

    def test_build_workers_shares_one_model(self):
        self.put("a.jpg", jpeg("red"))
        self.put("b.jpg", jpeg("blue"))
        cams = parse_cameras([{"id": "a", "url": f"{self.base}/a.jpg"},
                              {"id": "b", "url": f"{self.base}/b.jpg", "min_hits": 3},
                              {"id": "c", "url": f"{self.base}/c.jpg", "enabled": False}])
        cfg = Config(thresholds=THRESH, cameras=cams, min_hits=2)
        shared = FakeDetect({})
        workers = build_workers(cfg, detect=shared)
        self.assertEqual([w.camera.id for w in workers], ["a", "b"])
        self.assertEqual([w.triggers["Paraglider"].min_hits for w in workers], [2, 3])
        self.assertEqual(workers[0].chain_thresholds, THRESH)
        self.assertIs(workers[0].chain.stages[3], workers[1].chain.stages[3])
        self.assertIsNot(workers[0].chain.stages[0], workers[1].chain.stages[0])   # own fetcher each
        # collect-only also fetches disabled cameras (e.g. a negatives-only camera)
        self.assertEqual([w.camera.id for w in build_workers(cfg, collect_only=True)], ["a", "b", "c"])


class MonitorTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)

    def folder(self, name, frames):
        """frames: list of (stem, colour); identical colour = identical bytes = stale frame."""
        d = self.tmp / name
        d.mkdir()
        for stem, colour in frames:
            (d / f"{stem}.jpg").write_bytes(jpeg(colour))
        return d

    def cfg(self, **kw):
        return Config(thresholds=THRESH, interval=0, data_dir=str(self.tmp / "out"),
                      **{"frames": FramesConfig(near_miss_conf=0.25),
                         "videos": VideosConfig(enabled=False), **kw})    # video tests turn them on

    def worker(self, cfg, cam_id, folder, table, min_hits=None, thresholds=None, times=None):
        cam = Camera(id=cam_id, url="", thresholds=thresholds, min_hits=min_hits)
        chain = build_detector(cfg, detect=FakeDetect(table, times), thresholds=cfg.thresholds_for(cam),
                               source_stage=FolderSource(folder), skip_unchanged=True)
        return CameraWorker(cam, chain, cfg.session_for(cam), cfg.thresholds_for(cam))

    def monitor(self, cfg, workers, events, **kw):
        """Monitor that records (kind, camera, ...) for every session event instead of emailing."""
        return Monitor(cfg, workers, notify=lambda ev: events.append(ev), use_schedule=kw.pop("use_schedule", False), **kw)

    def read_log(self, cfg):
        with (cfg.path(cfg.data_dir) / "log.csv").open(newline="") as f:
            return list(csv.DictReader(f))


class TestMonitor(MonitorTestBase):
    def setUp(self):
        super().setUp()
        self.frames = self.folder("cam", [("01", "red"), ("02", "green"), ("03", "green"), ("04", "blue"),
                                          ("05boom", "white"), ("06", "black"), ("07", "gray")])
        self.table = {
            "01": [],
            "02": [("Paraglider", 0.8)],
            "03": [("Paraglider", 0.8)],     # stale copy of 02: must not count as a 2nd positive
            "04": [("Paraglider", 0.3)],     # sub-threshold
            "06": [("Hang glider", 0.7)],
            "07": [("Paraglider", 0.55)],
        }

    def test_end_to_end(self):
        cfg = self.cfg(min_hits=2)
        events = []
        self.monitor(cfg, [self.worker(cfg, "cam", self.frames, self.table)], events).run()
        rows = self.read_log(cfg)
        # stale frame 03 is not logged; the model error is; the session start gets its own row
        self.assertEqual([r["status"] for r in rows], ["ok", "ok", "ok", "error", "ok", "ok", "session_start"])
        self.assertEqual({r["camera"] for r in rows}, {"cam"})
        # 02 hit, 03 stale (ignored), 04 below threshold, error ignored, 06 is a hang glider (counted separately),
        # 07 hit -> 2 paraglider hits within 10 min: start on 07
        self.assertEqual([(e.kind, e.camera.id) for e in events], [("start", "cam")])
        ev = events[0]
        self.assertEqual(ev.session.hits, 2)
        self.assertEqual((ev.cls, [d["cls"] for d in ev.detections]), ("Paraglider", ["Paraglider"]))
        self.assertIsNotNone(ev.image)
        self.assertTrue(ev.frame)                          # frame saved, path passed on for the email
        self.assertEqual((rows[-2]["in_session"], rows[-2]["hits"]), ("1", "2"))      # 07 itself
        self.assertTrue(rows[-1]["note"].startswith("Paraglider: first seen"))
        self.assertIn("model exploded", rows[3]["note"])
        frames = cfg.path(cfg.data_dir) / "frames"
        self.assertEqual(len(list((frames / "hits" / "cam").rglob("*.jpg"))), 3)          # 02, 06, 07
        self.assertEqual(len(list((frames / "near_misses" / "cam").rglob("*.jpg"))), 1)   # 04 (0.3 >= 0.25)
        self.assertFalse((frames / "negatives").exists())                                 # 01: not saved by default

        # replay over the same log agrees with the live run, and can re-tune
        by_cam = replay.read_log(cfg.path(cfg.data_dir) / "log.csv", cfg.log_classes)
        pos, ss = replay.simulate(by_cam["cam"], THRESH, 2)
        self.assertEqual(pos, 3)
        self.assertEqual([Path(s["row"]["note"]).name for s in ss], ["07.jpg"])
        self.assertTrue(ss[0]["open"])
        _, ss1 = replay.simulate(by_cam["cam"], THRESH, 1)
        self.assertEqual([Path(s["row"]["note"]).name for s in ss1], ["02.jpg", "06.jpg"])
        self.assertEqual([s["cls"] for s in ss1], ["Paraglider", "Hang glider"])
        _, ss_pg = replay.simulate(by_cam["cam"], {"Paraglider": 0.5}, 2)
        self.assertEqual([Path(s["row"]["note"]).name for s in ss_pg], ["07.jpg"])

    def test_session_ends_after_quiet_period_and_restarts(self):
        names = ["f1", "f2", "f3", "f4", "f5", "f6"]
        frames = self.folder("quiet", [(n, c) for n, c in zip(names, ["red", "green", "blue", "white", "black", "gray"])])
        hit = [("Paraglider", 0.9)]
        table = {"f1": hit, "f2": hit, "f3": hit, "f4": [], "f5": hit, "f6": hit}
        t0 = datetime(2026, 12, 18, 10, 0).timestamp()
        times = {"f1": t0, "f2": t0 + 60, "f3": t0 + 600, "f4": t0 + 600 + 45 * 60, "f5": t0 + 3600, "f6": t0 + 3660}
        cfg = self.cfg(min_hits=2, hit_window_minutes=10, session_end_minutes=45)
        events = []
        # clock pinned to the last frame: otherwise the end-of-replay check uses today's date, and the
        # second session "ends" too whenever the test runs more than 45 min after these frame times
        self.monitor(cfg, [self.worker(cfg, "cam", frames, table, times=times)], events,
                     clock=lambda: t0 + 3660).run()
        self.assertEqual([e.kind for e in events], ["start", "end", "start"])
        end = events[1]
        self.assertEqual((end.session.started, end.session.last_seen, end.session.hits), (t0, t0 + 600, 3))
        self.assertEqual(end.session.end_reason, "no detections for 45 min")
        self.assertEqual([r["status"] for r in self.read_log(cfg)],
                         ["ok", "ok", "session_start", "ok", "session_end", "ok", "ok", "ok", "session_start"])

    def test_session_ends_even_when_camera_goes_quiet(self):
        frames = self.folder("stale", [("f1", "red"), ("f2", "green"), ("f3", "green"), ("f4", "green")])
        hit = [("Paraglider", 0.9)]
        t0 = 1_000_000.0
        clock = [t0]
        cfg = self.cfg()
        events = []
        mon = self.monitor(cfg, [self.worker(cfg, "cam", frames, {"f1": hit, "f2": hit},
                                             times={"f1": t0, "f2": t0 + 60})], events, clock=lambda: clock[0])
        mon.run(max_ticks=2)
        self.assertEqual([e.kind for e in events], ["start"])
        clock[0] = t0 + 60 + 44 * 60
        mon.tick()                                         # stale frame, 44 min quiet: still open
        self.assertEqual(len(events), 1)
        clock[0] = t0 + 60 + 45 * 60
        mon.tick()                                         # stale frame, 45 min quiet: over
        self.assertEqual([e.kind for e in events], ["start", "end"])

    def test_active_hours_close_sessions_once(self):
        frames = self.folder("night", [("f1", "red")])
        cfg = self.cfg(active_hours="05:00-21:00")
        events = []
        clock = [datetime(2026, 12, 18, 20, 59).timestamp()]
        w = self.worker(cfg, "cam", frames, {})
        mon = self.monitor(cfg, [w], events, use_schedule=True, clock=lambda: clock[0])
        self.assertTrue(mon.active_now())
        w.triggers["Paraglider"].update(clock[0] - 120, True, 0.7)
        w.triggers["Paraglider"].update(clock[0] - 60, True, 0.8)
        clock[0] = datetime(2026, 12, 18, 21, 0).timestamp()
        self.assertFalse(mon.active_now())
        self.assertFalse(mon.active_now())                 # still night: no second email
        self.assertEqual([e.kind for e in events], ["end"])
        self.assertEqual(events[0].session.end_reason, "monitoring stopped for the night at 21:00")
        clock[0] = datetime(2026, 12, 19, 5, 0).timestamp()
        self.assertTrue(mon.active_now())

    def test_run_sleeps_outside_active_hours(self):
        frames = self.folder("night", [("f1", "red")])
        cfg = self.cfg(active_hours="05:00-21:00")
        clock = [datetime(2026, 12, 18, 23, 0).timestamp()]
        slept = []

        def sleep(s):
            slept.append(s)
            clock[0] = datetime(2026, 12, 19, 6, 0).timestamp()   # wake up in the morning

        polled = []
        mon = self.monitor(cfg, [self.worker(cfg, "cam", frames, {})], [], use_schedule=True,
                           clock=lambda: clock[0], sleep=sleep)
        mon.poll = lambda w: polled.append(datetime.fromtimestamp(clock[0]).hour)
        mon.run(max_ticks=1)
        self.assertEqual(slept[0], 60.0)                   # nothing fetched at 23:00, just waited
        self.assertEqual(polled, [6])

    def test_frames_sorted_by_kind(self):
        cfg = self.cfg(frames=FramesConfig(near_miss_conf=0.25, negatives=FrameRule(True, 3),
                                           near_misses=FrameRule(False, 14)))
        self.monitor(cfg, [self.worker(cfg, "cam", self.frames, self.table)], []).run()
        frames = cfg.path(cfg.data_dir) / "frames"
        count = {k: len(list((frames / k).rglob("*.jpg"))) for k in ("hits", "near_misses", "negatives")}
        self.assertEqual(count, {"hits": 3, "near_misses": 0, "negatives": 1})
        rows = self.read_log(cfg)
        self.assertTrue(all(r["frame"].startswith(("frames/hits/cam/", "frames/negatives/cam/"))
                            for r in rows if r["frame"]))

    def test_frames_settings_are_live_and_pruned_per_kind(self):
        src = self.tmp / "config.yaml"

        def write(hits_days=30, near_days=14, neg_save="false"):
            src.write_text("frames:\n"
                           f"  hits: {{save: true, keep_days: {hits_days}}}\n"
                           f"  near_misses: {{save: true, keep_days: {near_days}}}\n"
                           f"  negatives: {{save: {neg_save}, keep_days: 3}}\n")

        write()
        cfg = self.cfg(source=src, frames=load_config(src).frames)
        now = [datetime(2026, 12, 18, 12, 0).timestamp()]
        frames = cfg.path(cfg.data_dir) / "frames"
        days = ("2026-11-01", "2026-12-01", "2026-12-10", "2026-12-15", "2026-12-18", "notes")
        for kind in ("hits", "near_misses", "negatives", "collected"):
            for cam in ("cam", "other"):                         # "other" isn't watched by this monitor
                for day in days:
                    (frames / kind / cam / day).mkdir(parents=True)
        mon = self.monitor(cfg, [self.worker(cfg, "cam", self.frames, self.table)], [], clock=lambda: now[0])

        def pruned():
            return sorted(f"{p.parent.parent.name}/{p.name}" for p in mon.prune_frames())

        self.assertEqual(pruned(), ["hits/2026-11-01",                                  # > 30 days
                                    "near_misses/2026-11-01", "near_misses/2026-12-01",  # > 14 days
                                    "negatives/2026-11-01", "negatives/2026-12-01",      # > 3 days
                                    "negatives/2026-12-10", "negatives/2026-12-15"])
        self.assertEqual(len(list((frames / "hits" / "other").iterdir())), 6)
        self.assertEqual(len(list((frames / "collected" / "cam").iterdir())), 6)      # never touched
        now[0] += 600
        self.assertEqual(pruned(), [])                                                   # at most hourly ...
        write(hits_days=5, neg_save="true")                                              # edited while running
        mon.refresh_settings()
        self.assertTrue(cfg.frames.negatives.save)
        self.assertEqual(pruned(), ["hits/2026-12-01", "hits/2026-12-10"])              # ... but at once on a change
        src.write_text("frames: {hits: {save: maybe}}\n")                                # bad edit: keep the last good
        mon.refresh_settings()
        self.assertEqual(cfg.frames.hits.keep_days, 5)
        write(hits_days="null", near_days="null")                                       # keep forever
        mon.refresh_settings()
        now[0] += 365 * 86400
        self.assertEqual(pruned(), ["negatives/2026-12-18"])
        self.assertTrue((frames / "hits" / "cam" / "2026-12-18").exists())

    def test_frames_config_checks(self):
        f = parse_frames({"negatives": {"save": True}}, "x")
        self.assertEqual((f.negatives, f.hits), (FrameRule(True, 3), FrameRule(True, 30)))   # defaults fill in
        for bad in ({"hits": {"save": "yes"}}, {"hits": {"keep_days": 0}}, {"hits": {"keep_days": 2.5}},
                    {"hits": {"keep": 3}}, {"near_miss_conf": 2}, {"misses": {}}, {"hits": True}):
            with self.assertRaises(ValueError, msg=bad):
                parse_frames(bad, "x")
        with self.assertRaisesRegex(ValueError, "frames:"):
            from paraglider_detector.config import _check_keys
            _check_keys({"save_frames": "all"}, Config, "x")

    def test_daily_video(self):
        from paraglider_detector import video
        import cv2
        cfg = self.cfg(frames=FramesConfig(near_miss_conf=0.25, negatives=FrameRule(True, 3)))
        w = self.worker(cfg, "cam", self.frames, self.table)
        self.monitor(cfg, [w], []).run()
        date = datetime.now().strftime("%Y-%m-%d")
        out = video.build(cfg, w.camera, date)
        self.assertEqual(out, cfg.path(cfg.data_dir) / "videos" / "cam" / f"{date}.mp4")
        cap = cv2.VideoCapture(str(out))
        n, size = 0, None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n, size = n + 1, frame.shape
        self.assertEqual(n, 5)                                   # 7 frames - 1 stale - 1 error
        self.assertEqual(size, (video.CANVAS_H, video.CANVAS_W, 3))
        self.assertFalse(list(out.parent.glob("*.partial")))
        self.assertIsNone(video.build(cfg, w.camera, "2001-01-01"))   # no frames that day: no video

    def test_videos_pending_prune_and_background_build(self):
        from paraglider_detector import video
        src = self.tmp / "config.yaml"
        src.write_text("videos: {enabled: true, keep_days: 14}\n")
        cfg = self.cfg(source=src, frames=FramesConfig(negatives=FrameRule(True, 3)))
        w = self.worker(cfg, "cam", self.frames, self.table)
        now = [datetime.now().timestamp()]
        mon = self.monitor(cfg, [w], [], clock=lambda: now[0])
        mon.run()                                                # frames for today
        today = datetime.now().strftime("%Y-%m-%d")
        old = cfg.path(cfg.data_dir) / "videos" / "cam" / "2000-01-01.mp4"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"x")
        mon.refresh_settings()
        self.assertTrue(cfg.videos.enabled)
        self.assertIsNone(mon.maintain_videos())                 # not in the first 5 minutes
        self.assertTrue(old.exists())
        mon.next_video = 0
        self.assertIsNone(mon.maintain_videos())                 # today isn't finished: nothing to build
        self.assertFalse(old.exists())                           # ... but the old video was pruned
        self.assertEqual(video.pending(cfg, [w.camera], datetime.now(), include_today=True), [(w.camera, today)])
        mon.paused, mon.next_video = True, 0                     # night: build today's in the background
        t = mon.maintain_videos()
        t.join(60)
        self.assertTrue(video.video_path(cfg, "cam", today).exists())
        self.assertEqual(video.pending(cfg, [w.camera], datetime.now(), include_today=True), [])  # up to date
        src.write_text("videos: {enabled: false, keep_days: 14}\n")   # switched off while running
        mon.refresh_settings()
        self.assertFalse(cfg.videos.enabled)
        self.assertEqual(mon.next_video, 0)                      # a change is acted on at the next poll
        src.write_text("videos: {enabled: maybe}\n")             # bad edit: keep the last good settings
        mon.refresh_settings()
        self.assertFalse(cfg.videos.enabled)

    def test_videos_config_checks(self):
        from paraglider_detector.config import VideosConfig, parse_videos
        self.assertEqual(parse_videos(None, "x"), VideosConfig(True, 14))
        self.assertEqual(parse_videos({"keep_days": None}, "x"), VideosConfig(True, None))
        for bad in ({"enabled": "yes"}, {"keep_days": 0}, {"keep": 3}, True):
            with self.assertRaises(ValueError, msg=bad):
                parse_videos(bad, "x")

    def test_collect_only(self):
        cfg = self.cfg()
        cam = Camera(id="cam", url="")
        chain = build_detector(cfg, source_stage=FolderSource(self.frames), skip_unchanged=True, collect_only=True)
        Monitor(cfg, [CameraWorker(cam, chain)], collect_only=True, use_schedule=False).run()
        rows = self.read_log(cfg)
        self.assertEqual(len(rows), 6)                     # 7 frames, one stale
        self.assertEqual({r["status"] for r in rows}, {"collected"})
        self.assertEqual(len(list((cfg.path(cfg.data_dir) / "frames" / "collected").rglob("*.jpg"))), 6)

    def test_log_header_mismatch_is_refused(self):
        cfg = self.cfg()
        w = self.worker(cfg, "cam", self.frames, self.table)
        self.monitor(cfg, [w], []).run(max_ticks=1)
        cfg.log_classes = ["Paraglider"]
        with self.assertRaises(RuntimeError):
            Monitor(cfg, [w])


class TestCamerasAreIndependent(MonitorTestBase):
    def test_hits_on_different_cameras_never_combine(self):
        # min_hits=2. a1 and b2 are hits: a shared trigger would start a session on tick 2. Separately,
        # neither has 2 hits until a3 -> only camera a starts a session (a1 + a3).
        colours = ["red", "green", "blue"]
        a = self.folder("a", [(f"a{i}", c) for i, c in enumerate(colours, 1)])
        b = self.folder("b", [(f"b{i}", c) for i, c in enumerate(colours, 1)])
        hit = [("Paraglider", 0.9)]
        cfg = self.cfg(min_hits=2)
        events = []
        self.monitor(cfg, [self.worker(cfg, "a", a, {"a1": hit, "a3": hit}),
                           self.worker(cfg, "b", b, {"b2": hit})], events).run()
        self.assertEqual([(e.kind, e.camera.id) for e in events], [("start", "a")])

        by_cam = replay.read_log(cfg.path(cfg.data_dir) / "log.csv", cfg.log_classes)
        self.assertEqual(len(replay.simulate(by_cam["a"], THRESH, 2)[1]), 1)
        self.assertEqual(len(replay.simulate(by_cam["b"], THRESH, 2)[1]), 0)

    def test_classes_have_separate_sessions(self):
        # a hang glider arriving during a paraglider session gets its own start event (and so its own email)
        names = ["f1", "f2", "f3", "f4"]
        frames = self.folder("mix", list(zip(names, ["red", "green", "blue", "white"])))
        p, h = ("Paraglider", 0.9), ("Hang glider", 0.8)
        cfg = self.cfg(min_hits=2)
        events = []
        mon = self.monitor(cfg, [self.worker(cfg, "cam", frames, {"f1": [p], "f2": [p], "f3": [p, h], "f4": [p, h]})],
                           events)
        mon.run()
        mon.close_sessions("night")
        self.assertEqual([(e.kind, e.cls, e.session.hits, e.session.peak_conf) for e in events],
                         [("start", "Paraglider", 2, 0.9), ("start", "Hang glider", 2, 0.8),
                          ("end", "Paraglider", 4, 0.9), ("end", "Hang glider", 2, 0.8)])
        self.assertEqual([d["cls"] for d in events[1].detections], ["Hang glider"])
        ss = replay.simulate(replay.read_log(cfg.path(cfg.data_dir) / "log.csv", cfg.log_classes)["cam"], THRESH, 2)[1]
        self.assertEqual([(s["cls"], s["hits"]) for s in ss], [("Paraglider", 4), ("Hang glider", 2)])

    def test_per_camera_threshold_and_min_hits(self):
        a = self.folder("a", [("a1", "red"), ("a2", "green")])
        b = self.folder("b", [("b1", "red"), ("b2", "green")])
        c = self.folder("c", [("c1", "red"), ("c2", "green")])
        table = {f"{x}{i}": [("Paraglider", 0.55)] for x in "abc" for i in (1, 2)}
        cfg = self.cfg(min_hits=2)
        events = []
        self.monitor(cfg, [self.worker(cfg, "a", a, table),
                           self.worker(cfg, "b", b, table, thresholds={"Paraglider": 0.6}),
                           self.worker(cfg, "c", c, table, min_hits=3)], events).run()
        # a starts on its 2nd hit; b never reaches its stricter 0.6; c needs 3 hits
        self.assertEqual([e.camera.id for e in events], ["a"])


class TestEmail(unittest.TestCase):
    def event(self, kind="start"):
        cam = Camera(id="merewether", url="http://cam/x.jpg", name="Merewether")
        t0 = datetime(2026, 12, 18, 14, 30).timestamp()
        s = Session(started=t0 - 240, confirmed=t0, last_seen=t0 + (3000 if kind == "end" else 0), hits=7,
                    peak_conf=0.83, ended=None if kind == "start" else t0 + 5700,
                    end_reason="" if kind == "start" else "no detections for 45 min")
        img = Image.new("RGB", (400, 300), "skyblue")
        dets = [{"cls": "Paraglider", "conf": 0.83, "xyxy": [100, 100, 140, 120]}]
        return notify_mod.SessionEvent(kind, cam, s, "Paraglider", img if kind == "start" else None,
                                       dets if kind == "start" else [], "frames/merewether/x.jpg")

    def email(self, **kw):
        return EmailConfig(**{"enabled": True, "username": "me@example.com",
                              "recipients": {"Paraglider": ["a@example.com", "b@example.com"],
                                             "Hang glider": ["h@example.com"]}, **kw})

    def test_start_message(self):
        msg = notify_mod.build_message(self.event("start"), self.email())
        self.assertEqual(msg["Subject"], "Paragliders spotted at Merewether (14:30)")
        self.assertEqual(msg["To"], "a@example.com, b@example.com")
        self.assertEqual(msg["From"], "me@example.com")
        text = msg.get_body(("plain",)).get_content()
        self.assertIn("First seen:       14:26", text)
        self.assertIn("http://cam/x.jpg", text)
        att = list(msg.iter_attachments())
        self.assertEqual(len(att), 1)
        self.assertEqual(att[0].get_content_type(), "image/jpeg")
        self.assertEqual(Image.open(io.BytesIO(att[0].get_content())).size, (400, 300))
        self.assertEqual(len(list(notify_mod.build_message(self.event(), self.email(attach_frame=False))
                                  .iter_attachments())), 0)

    def test_end_message(self):
        msg = notify_mod.build_message(self.event("end"), self.email())
        self.assertEqual(msg["Subject"], "Paraglider session over at Merewether (14:26-15:20)")
        text = msg.get_body(("plain",)).get_content()
        self.assertIn("no detections for 45 min", text)
        self.assertIn("about 54 min", text)
        self.assertEqual(len(list(msg.iter_attachments())), 0)

    def test_config_checks(self):
        notify_mod.check_email_config(EmailConfig())                     # disabled: nothing required
        with self.assertRaisesRegex(ValueError, "recipients"):
            notify_mod.check_email_config(self.email(recipients={"Paraglider": [], "Hang glider": []}))
        env = "PARAGLIDER_TEST_PW_UNSET"
        os.environ.pop(env, None)
        with self.assertRaisesRegex(ValueError, env):
            notify_mod.check_email_config(self.email(password_env=env))
        with self.assertRaises(ValueError) as cm:                         # a password pasted in by mistake
            notify_mod.check_email_config(self.email(password_env="abcd efgh ijkl mnop"))
        self.assertNotIn("abcd", str(cm.exception))                      # ... is never echoed back

    def test_notifier_sends_over_smtp(self):
        sent = []

        class FakeSMTP:
            def __init__(self, host, port, timeout=None, **kw):
                sent.append(("connect", host, port))

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def starttls(self, context=None):
                sent.append(("starttls",))

            def login(self, user, pw):
                sent.append(("login", user, pw))

            def send_message(self, msg):
                sent.append(("send", msg["Subject"]))

        os.environ["PARAGLIDER_TEST_PW"] = "s3cret"
        self.addCleanup(os.environ.pop, "PARAGLIDER_TEST_PW", None)
        cfg = Config(email=self.email(password_env="PARAGLIDER_TEST_PW"))
        notify_mod.Notifier(cfg, smtp_factory=FakeSMTP)(self.event("start"))
        self.assertEqual(sent, [("connect", "smtp.gmail.com", 587), ("login", "me@example.com", "s3cret"),
                                ("send", "Paragliders spotted at Merewether (14:30)")])
        sent.clear()
        notify_mod.Notifier(Config())(self.event("end"))                # email disabled: log only
        self.assertEqual(sent, [])


    def test_each_class_emails_its_own_list(self):
        from dataclasses import replace
        from unittest import mock
        hang = replace(self.event(), cls="Hang glider")
        cfg = Config(email=self.email(password_env="PARAGLIDER_TEST_PW"))
        with mock.patch.object(notify_mod, "send") as send:
            notify_mod.Notifier(cfg)(self.event())
            notify_mod.Notifier(cfg)(hang)
            cfg.email.recipients["Hang glider"] = []                    # empty list: nobody is emailed
            notify_mod.Notifier(cfg)(hang)
        self.assertEqual([(c.args[0]["To"], c.args[0]["Subject"]) for c in send.call_args_list],
                         [("a@example.com, b@example.com", "Paragliders spotted at Merewether (14:30)"),
                          ("h@example.com", "Hang gliders spotted at Merewether (14:30)")])

    def test_recipient_lists_are_checked(self):
        from paraglider_detector.config import parse_email
        classes = ["Paraglider", "Hang glider"]
        ok = parse_email({"recipients": {"Paraglider": ["a@example.com"], "Hang glider": None}}, "x", classes)
        self.assertEqual(ok.recipients, {"Paraglider": ["a@example.com"], "Hang glider": []})
        for bad in (["a@example.com"], {"Hangglider": ["a@example.com"]}, {"Paraglider": "a@example.com"}):
            with self.assertRaises(ValueError, msg=bad):
                parse_email({"recipients": bad}, "x", classes)

    def test_notifier_rereads_email_settings(self):
        to = []

        class FakeSMTP:
            def __init__(self, *a, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def starttls(self, context=None): pass
            def login(self, user, pw): pass
            def send_message(self, msg): to.append(msg["To"])

        os.environ["PARAGLIDER_TEST_PW"] = "s3cret"
        self.addCleanup(os.environ.pop, "PARAGLIDER_TEST_PW", None)
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        path = d / "config.yaml"

        def write(recipients, enabled="true"):
            path.write_text(f"email:\n  enabled: {enabled}\n  username: me@example.com\n"
                            f"  password_env: PARAGLIDER_TEST_PW\n  recipients: {{Paraglider: {recipients}}}\n")

        write("[a@example.com]")
        n = notify_mod.Notifier(load_config(path), smtp_factory=FakeSMTP)
        n(self.event())
        write("[a@example.com, c@example.com]")                          # edited while running
        n(self.event())
        path.write_text("email: [this is: not valid")                     # half-saved / broken yaml
        n(self.event())                                                   # -> last good settings
        write("[]")                                                       # invalid: no recipients
        n(self.event())
        write("[a@example.com]", enabled="false")                         # switched off
        n(self.event())
        self.assertEqual(to, ["a@example.com", "a@example.com, c@example.com",
                              "a@example.com, c@example.com", "a@example.com, c@example.com"])

if __name__ == "__main__":
    unittest.main()
