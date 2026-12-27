"""Re-run the threshold + session logic over the monitor's log.csv, without the model.

    python replay.py                                     # config.yaml settings (per camera)
    python replay.py --camera strzelecki --threshold Paraglider=0.5 --min-hits 3
    python replay.py --threshold Paraglider=0.60 --threshold "Hang glider=0.45"   # what adding hang gliders would do
    python replay.py --sweep                             # per camera: threshold x min_hits -> sessions

Each camera and class is simulated with its own SessionTrigger, exactly as the monitor does, using the frame
times in the log. Lists every session that would have been emailed (with the frame to look at), so you
can check them by eye. Gaps in the log (night, monitor not running) simply end a session.
"""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from paraglider_detector.config import Camera, load_config
from paraglider_detector.stages.decide import is_detected
from paraglider_detector.trigger import SessionTrigger


def read_log(path: Path, classes) -> dict[str, list[dict]]:
    """Evaluated rows grouped by camera, in log order, with max_conf per class and a timestamp."""
    by_cam = defaultdict(list)
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] != "ok":
                continue
            r["max_conf"] = {c: float(r.get(f"max_conf_{c}") or 0) for c in classes}
            r["t"] = datetime.fromisoformat(r["time"]).timestamp()
            by_cam[r.get("camera") or "?"].append(r)
    return dict(by_cam)


def simulate(rows, thresholds: dict[str, float], min_hits: int = 2, window_s: float = 600,
             end_after_s: float = 2700):
    """One camera's rows -> (positive frame count, sessions in the order they were emailed).

    Each session is a dict: cls (the class it is for), started / confirmed / last_seen (times), hits, peak_conf, row (the row that
    confirmed it, i.e. when the 'spotted' email would have gone out), open (still running at end of log).
    """
    trigs = {c: SessionTrigger(min_hits, window_s, end_after_s) for c in thresholds}
    positives, sessions = 0, []
    for r in rows:
        positives += is_detected(r["max_conf"], thresholds)
        for c, trig in trigs.items():
            trig.check(r["t"])
            conf = r["max_conf"].get(c, 0.0)
            s = trig.update(r["t"], conf >= thresholds[c], conf)
            if s:
                sessions.append((c, s, r))
    out = []
    for c, s, r in sessions:
        out.append({"cls": c, "started": s.started, "confirmed": s.confirmed, "last_seen": s.last_seen, "hits": s.hits,
                    "peak_conf": s.peak_conf, "row": r, "open": s is trigs[c].session})
    return positives, out


def _hm(t):
    return datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=str(cfg.path(cfg.data_dir) / "log.csv"))
    ap.add_argument("--camera", action="append", help="only this camera id (repeatable)")
    ap.add_argument("--threshold", action="append", default=[], metavar="CLASS=VALUE")
    ap.add_argument("--min-hits", type=int)
    ap.add_argument("--window", type=float, help="hit window in minutes")
    ap.add_argument("--end-after", type=float, help="minutes without detections that end a session")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    override = None
    if args.threshold:
        override = {}
        for item in args.threshold:
            c, _, v = item.partition("=")
            override[c.strip()] = float(v)
        unlogged = set(override) - set(cfg.log_classes)
        if unlogged:
            raise SystemExit(f"{sorted(unlogged)} not in log_classes, so the log has no confidences for them")

    log_path = Path(args.log)
    if not log_path.exists():
        raise SystemExit(f"no log at {log_path}: run the monitor first")
    by_cam = read_log(log_path, cfg.log_classes)
    cams = {c.id: c for c in cfg.cameras}
    ids = args.camera or sorted(by_cam)
    data_dir = cfg.path(cfg.data_dir)

    for cid in ids:
        rows = by_cam.get(cid, [])
        cam = cams.get(cid, Camera(id=cid, url=""))
        thresholds = override or cfg.thresholds_for(cam)
        sess = cfg.session_for(cam)
        min_hits = args.min_hits or sess["min_hits"]
        window_s = args.window * 60 if args.window else sess["window_s"]
        end_s = args.end_after * 60 if args.end_after else sess["end_after_s"]
        print(f"=== {cid} {cam.name}: {len(rows)} evaluated frames")
        if not rows:
            print()
            continue

        if args.sweep:
            counts = range(1, 5)
            print(f"positive frames / sessions emailed  (same threshold for {sorted(thresholds)}, "
                  f"window {window_s / 60:g} min, end after {end_s / 60:g} min)")
            print(f"{'thresh':>6} " + " ".join(f"{'min_hits=' + str(n):>13}" for n in counts))
            for t in [x / 100 for x in range(20, 95, 5)]:
                th = {c: t for c in thresholds}
                cells = []
                for n in counts:
                    pos, ss = simulate(rows, th, n, window_s, end_s)
                    cells.append(f"{pos:>5} / {len(ss):<4}")
                print(f"{t:>6.2f} " + " ".join(f"{c:>13}" for c in cells))
            print()
            continue

        pos, ss = simulate(rows, thresholds, min_hits, window_s, end_s)
        print(f"thresholds={thresholds} min_hits={min_hits} within {window_s / 60:g} min, "
              f"end after {end_s / 60:g} min: {pos} positive frames, {len(ss)} session(s)")
        for s in ss:
            r = s["row"]
            where = data_dir / r["frame"] if r["frame"] else r["note"]
            mins = round((s["last_seen"] - s["started"]) / 60)
            print(f"  {s['cls']}: emailed {_hm(s['confirmed'])}  first seen {_hm(s['started'])[11:]}  last seen "
                  f"{_hm(s['last_seen'])[11:]} ({mins} min, {s['hits']} frames, best {s['peak_conf']:.2f})"
                  f"{'  [still open at end of log]' if s['open'] else ''}\n      {where}")
        print()


if __name__ == "__main__":
    main()
