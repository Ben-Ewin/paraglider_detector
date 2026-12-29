#!/usr/bin/env python3
"""Get the Pi's stored frames into the annotator (nu-marine-annotate).

Two steps, controlled by one flag:

    python import_usb_frames.py --USB     # 1) pop up a picker for the 'frames'
                                          #    folder on the USB and cut any new
                                          #    frames into data/feed/frames
                                          # 2) then upload to the annotator
    python import_usb_frames.py           # just 2) upload to the annotator
    python import_usb_frames.py --date 2026-12-29 --camera dudley merewether
                                          # just 2), for those folders only

The "upload" adds every date folder under data/feed/frames to the annotator as a
batch, skipping anything already in the app. It talks to the running app over
HTTP, so start the annotator first (in ../nu-marine-annotate: `python app.py`).
The app itself skips images it has already imported, so re-running is harmless -
folders already in the app bring in nothing and create no empty batch.

Needs nothing beyond the standard library. The USB step uses Tk; on
Debian/Ubuntu/Raspberry Pi OS install it once with:  sudo apt install python3-tk
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime
from pathlib import Path

# Where the frames live in this project (next to this script).
DEST_ROOT = Path(__file__).resolve().parent / "data" / "feed" / "frames"

# The annotator (nu-marine-annotate), and which project to import into.
APP_URL = "http://localhost:8000"
PROJECT_SLUG = "paraglider-detector"

# The trained model to auto-label with, and the inference size (config.yaml uses 1024).
WEIGHTS = Path(__file__).resolve().parent / "models" / "best.pt"
IMGSZ = 1024

# Leaf folders are named by date, e.g. 2026-12-18 (also tolerates 26-12-18).
DATE_RE = re.compile(r"^\d{2,4}-\d{2}-\d{2}$")

# Today's folder is still being written until the cameras' active hours end (21:00),
# so by default we hold it back to avoid importing an incomplete day. Override with
# --include-today, or just re-run after 9pm.
COMPLETE_AFTER_HOUR = 21

# Folders never searched for frames (hidden ones, e.g. .Trash-1000, are skipped too).
SKIP_DIRS = {"System Volume Information", "$RECYCLE.BIN"}


# --------------------------------------------------------------------------- shared

def find_date_folders(source: Path) -> list[Path]:
    """Every date-named folder under `source`, sorted.

    Date folders are leaves: we don't look inside one for more (a stray nested
    <date>/<date> copy must not become a batch of its own). Hidden folders such as
    a USB's .Trash-1000, and Windows' System Volume Information, are skipped too -
    a binned copy of 'frames' in the trash would otherwise be imported again.
    """
    found = []
    for dirpath, dirnames, _ in os.walk(source):
        descend = []
        for d in dirnames:
            if d.startswith(".") or d in SKIP_DIRS:
                continue
            if DATE_RE.match(d):
                found.append(Path(dirpath) / d)
            else:
                descend.append(d)
        dirnames[:] = descend
    return sorted(found)


def drop_today(folders: list[Path], include_today: bool) -> tuple[list[Path], list[Path]]:
    """Split off the current date's folders unless --include-today, or it's past 9pm
    (when the day's frames are complete). Returns (kept, held_back)."""
    if include_today or datetime.now().hour >= COMPLETE_AFTER_HOUR:
        return folders, []
    today = date.today().isoformat()
    kept = [f for f in folders if f.name != today]
    held = [f for f in folders if f.name == today]
    return kept, held


def rel_key(date_dir: Path) -> Path:
    """The <kind>/<camera>/<date> tail of a date folder.

    Taking the last three parts means it doesn't matter whether a selected USB
    folder is `frames` itself or something above it - the kind/camera/date
    layout is preserved either way.
    """
    parts = date_dir.parts
    return Path(*parts[-3:]) if len(parts) >= 3 else Path(date_dir.name)


def fmt_size(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} GB"


def fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m {s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m"


def _write_line(line: str, pad: int) -> None:
    # Pad to a fixed width (clears a longer previous line) and truncate to it
    # (a long filename must not wrap, or the next \r won't overwrite cleanly).
    sys.stdout.write("\r" + line.ljust(pad)[:pad])
    sys.stdout.flush()


def render_progress(done: int, total: int, start: float, width: int = 28) -> None:
    """Byte bar for the USB move: [####----] 45%  1.2/2.6 GB  eta 0m 31s."""
    frac = (done / total) if total else 1.0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.monotonic() - start
    eta = f"eta {fmt_time(elapsed * (total - done) / done)}" if done else "eta --"
    _write_line(f"[{bar}] {frac * 100:3.0f}%  {fmt_size(done)}/{fmt_size(total)}  {eta}", 60)


# --------------------------------------------------------------------------- USB move

def move_from_usb(include_today: bool = False) -> list[Path]:
    """Pop up a picker and cut new frames from the USB's date folders into DEST_ROOT.

    Returns the date folders under DEST_ROOT that received at least one frame
    (empty if nothing was picked, moved or confirmed).
    """
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError:
        sys.exit(
            "tkinter is not available (needed for the --USB picker). Install it with:\n"
            "    sudo apt install python3-tk\n"
            "or run without --USB to just upload what's already in data/feed/frames."
        )

    root = tk.Tk()
    root.withdraw()

    # Start where USBs are mounted (/media/<user>), as export_usb_frames.py does.
    media = Path("/media") / Path.home().name
    source_str = filedialog.askdirectory(
        title="Select the 'frames' folder on the USB",
        initialdir=str(media if media.is_dir() else Path.home()))
    if not source_str:
        print("USB step cancelled - no folder picked.")
        return []

    source = Path(source_str)
    date_folders = find_date_folders(source)
    if not date_folders:
        messagebox.showwarning(
            "Nothing to import",
            f"No date folders (e.g. 2026-12-18) were found under:\n\n{source}\n\n"
            "Pick the 'frames' folder from the USB.",
        )
        return []

    date_folders, held = drop_today(date_folders, include_today)
    held_note = ""
    if held:
        held_note = (f"\n\nHolding back today's folder ({date.today().isoformat()}) - "
                     "it's still being written. Re-run after 9pm, or use --include-today.")
    if not date_folders:
        messagebox.showinfo(
            "Only today's folder found",
            f"The only date folder(s) on the USB are today's, which are still being "
            f"written. Nothing moved.{held_note}",
        )
        return []

    # One source per kind/camera/date. Two USB folders with the same tail (e.g. a
    # second copy of 'frames' next to the real one) used to both be "new": the
    # second shutil.move then landed INSIDE the first, as a nested <date>/<date>.
    by_key: dict[Path, Path] = {}
    dupes: list[Path] = []
    for src in date_folders:
        key = rel_key(src)
        if key in by_key:
            dupes.append(src)
        else:
            by_key[key] = src

    # Work file by file, so a folder that is already here (e.g. today imported
    # early with --include-today, then exported again in the evening) gets its
    # new frames merged in, instead of the whole folder being left on the USB.
    plan: list[tuple[Path, Path, list[Path], int]] = []  # src, target, new files, n already here
    up_to_date: list[Path] = []
    for key, src in by_key.items():
        target = DEST_ROOT / key
        files = sorted(p for p in src.iterdir() if p.is_file() and not p.name.endswith(".part"))
        new = [p for p in files if not (target / p.name).exists()]
        if new:
            plan.append((src, target, new, len(files) - len(new)))
        else:
            up_to_date.append(target)

    dupe_note = ""
    if dupes:
        shown = "\n".join(f"  \u2022 {d}" for d in dupes[:5])
        more = f"\n  \u2026 and {len(dupes) - 5} more" if len(dupes) > 5 else ""
        dupe_note = (f"\n\nIgnored {len(dupes)} duplicate folder(s) (same kind/camera/date as "
                     f"another one under the folder you picked):\n{shown}{more}")

    if not plan:
        messagebox.showinfo(
            "Already up to date",
            f"Every frame in the {len(up_to_date)} date folder(s) is already in:\n\n{DEST_ROOT}\n\n"
            f"Nothing was moved.{held_note}{dupe_note}",
        )
        return []

    preview = "\n".join(
        f"  \u2022 {t.relative_to(DEST_ROOT)}  ({len(new)} new"
        + (f", {here} already here" if here else "") + ")"
        for _, t, new, here in plan[:20]
    )
    if len(plan) > 20:
        preview += f"\n  \u2026 and {len(plan) - 20} more"

    n_files = sum(len(new) for _, _, new, _ in plan)
    if not messagebox.askokcancel(
        "Confirm import",
        f"Move {n_files} new frame(s) in {len(plan)} folder(s) from the USB into:\n{DEST_ROOT}\n\n"
        f"{preview}\n\n"
        f"{len(up_to_date)} folder(s) fully here already will be skipped (left on the USB). "
        f"Frames already here are left on the USB too.\n\n"
        f"The frames moved will be removed from the USB (cut & paste). "
        f"Continue?{held_note}{dupe_note}",
    ):
        print("USB step cancelled.")
        return []

    total_bytes = sum(p.stat().st_size for _, _, new, _ in plan for p in new)
    moved_files = 0
    filled: list[Path] = []  # targets that got at least one frame
    failed: list[tuple[Path, Exception]] = []
    done_bytes = 0
    start = last = time.monotonic()
    print(f"Moving {n_files} frame(s) in {len(plan)} folder(s), {fmt_size(total_bytes)} total:")
    render_progress(done_bytes, total_bytes, start)
    for src, target, new, _ in plan:
        target.mkdir(parents=True, exist_ok=True)
        before = moved_files
        for f in new:
            size = f.stat().st_size
            dst = target / f.name
            tmp = dst.with_name(dst.name + ".part")
            try:
                # Copy to .part then rename, so a pulled USB can't leave a truncated
                # frame that later counts as "already here"; only then delete the source.
                shutil.copy2(f, tmp)
                tmp.replace(dst)
                f.unlink()
                moved_files += 1
            except Exception as exc:  # keep going; report at the end
                failed.append((dst, exc))
                tmp.unlink(missing_ok=True)
            done_bytes += size
            if time.monotonic() - last > 0.2:
                render_progress(done_bytes, total_bytes, start)
                last = time.monotonic()
        if moved_files > before:
            filled.append(target)
        try:
            src.rmdir()  # only succeeds once it's empty
        except OSError:
            pass
    render_progress(done_bytes, total_bytes, start)
    print()
    print(f"Moved {moved_files} frame(s) into {len(plan)} folder(s) in "
          f"{fmt_time(time.monotonic() - start)}"
          + (f", skipped {len(up_to_date)} folder(s) already here" if up_to_date else "")
          + (f", ignored {len(dupes)} duplicate folder(s)" if dupes else "") + ".")

    lines = [f"Moved {moved_files} frame(s) into {len(plan)} folder(s) under {DEST_ROOT}."]
    if up_to_date:
        lines.append(f"Skipped {len(up_to_date)} folder(s) already here.")
    if dupes:
        lines.append(f"Ignored {len(dupes)} duplicate folder(s) (left where they were).")
    if failed:
        lines.append("")
        lines.append(f"{len(failed)} frame(s) FAILED:")
        lines += [f"  \u2022 {t.relative_to(DEST_ROOT)}: {exc}" for t, exc in failed[:15]]
        if len(failed) > 15:
            lines.append(f"  \u2026 and {len(failed) - 15} more")
    (messagebox.showerror if failed else messagebox.showinfo)("USB import finished", "\n".join(lines))
    return filled


# --------------------------------------------------------------------------- upload

def http_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> object:
    """GET (payload=None) or POST JSON, returning the parsed JSON response."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def resolve_slug(base: str, preferred: str) -> str | None:
    """Pick the project to import into; None if the app can't be reached."""
    try:
        projects = http_json(f"{base}/api/projects")
    except (urllib.error.URLError, ConnectionError, OSError) as exc:
        print(f"Could not reach the annotator at {base} ({exc}).")
        print("Start it first:  cd ../nu-marine-annotate && python app.py")
        return None

    slugs = [p["slug"] for p in projects]
    if preferred in slugs:
        return preferred
    if len(slugs) == 1:
        print(f"Project '{preferred}' not found; using the only project, '{slugs[0]}'.")
        return slugs[0]
    if not slugs:
        print("The annotator has no projects yet. Create one in the app first "
              "(classes 'Paraglider' / 'Hang glider').")
        return None
    print(f"Project '{preferred}' not found. Available: {', '.join(slugs)}.")
    print("Pass the right one with  --project <slug>.")
    return None


def render_upload(done: int, total: int, imported: int, start: float, msg: str,
                  width: int = 22) -> None:
    frac = (done / total) if total else 1.0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.monotonic() - start
    eta = f"eta {fmt_time(elapsed * (total - done) / done)}" if done else "eta --"
    _write_line(f"[{bar}] {done}/{total} folders  +{imported} imgs  {eta}  {msg}", 118)


def upload_to_annotator(base: str, slug: str, kinds: list[str] | None,
                        include_today: bool = False,
                        only: list[Path] | None = None,
                        dates: list[str] | None = None,
                        cameras: list[str] | None = None) -> list[str]:
    """Add date folders to the annotator as batches; returns the ids of new batches.

    With `only` (the folders the --USB step just filled), just those are uploaded.
    Without it, every date folder under DEST_ROOT is - which also re-adds any frames
    you deleted from the app, since it only remembers what it currently holds.
    `kinds`, `dates` and `cameras` each narrow the folders further.
    """
    folders = sorted(only) if only is not None else find_date_folders(DEST_ROOT)
    new_batches: list[str] = []
    if kinds:
        folders = [f for f in folders if rel_key(f).parts[0] in kinds]
    if dates:
        folders = [f for f in folders if f.name in dates]
    if cameras:
        folders = [f for f in folders if f.parent.name in cameras]
    folders, held = drop_today(folders, include_today)
    if held:
        print(f"Holding back today's folder ({date.today().isoformat()}): still being "
              f"written. Re-run after 9pm, or use --include-today.")
    if not folders:
        limits = "; ".join(f"{label}: {', '.join(vals)}" for label, vals in
                           (("kinds", kinds), ("dates", dates), ("cameras", cameras)) if vals)
        where = f"{DEST_ROOT}" + (f" ({limits})" if limits else "")
        print(f"No complete date folders to upload under {where}.")
        return new_batches

    # Breakdown so you can see what's about to go in (e.g. a big 'negatives' pile).
    by_kind: dict[str, int] = {}
    for f in folders:
        by_kind[rel_key(f).parts[0]] = by_kind.get(rel_key(f).parts[0], 0) + 1
    breakdown = ", ".join(f"{k} {n}" for k, n in sorted(by_kind.items()))
    src = "just moved off the USB" if only is not None else f"under {DEST_ROOT}"
    print(f"Uploading {len(folders)} date folder(s) {src} to '{slug}' ({breakdown}).")
    print("Folders already in the app are skipped automatically.\n")

    added_batches = imported_total = already = 0
    failures: list[tuple[str, str]] = []
    start = time.monotonic()
    render_upload(0, len(folders), 0, start, "")
    for i, folder in enumerate(folders):
        name = " ".join(rel_key(folder).parts)
        body = {"path": str(folder.resolve()), "name": name,
                "every": 1, "recursive": False, "stage": "unassigned"}
        try:
            job = http_json(f"{base}/api/projects/{slug}/import", body)
            jid = job["id"]
            while True:
                j = http_json(f"{base}/api/jobs/{jid}")
                render_upload(i, len(folders), imported_total, start,
                              f"{name}: {j.get('message', '') or j['status']}")
                if j["status"] in ("done", "error", "cancelled"):
                    break
                time.sleep(0.3)
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            failures.append((name, str(exc)))
            render_upload(i + 1, len(folders), imported_total, start, f"{name}: FAILED")
            continue

        if j["status"] == "done":
            result = j.get("result") or {}
            n = int(result.get("imported", 0))
            imported_total += n
            if result.get("batch"):
                added_batches += 1
                new_batches.append(result["batch"])
            else:
                already += 1
        else:
            failures.append((name, j.get("error") or j["status"]))
        render_upload(i + 1, len(folders), imported_total, start, name)

    print()
    print(f"Done in {fmt_time(time.monotonic() - start)}: "
          f"added {added_batches} new batch(es), imported {imported_total} image(s), "
          f"{already} folder(s) already in the app.")
    if failures:
        print(f"{len(failures)} folder(s) FAILED:")
        for name, err in failures:
            print(f"  \u2022 {name}: {err}")
    if added_batches:
        print()  # the auto-label step (if enabled) follows
    return new_batches


def render_label(done: int, total: int, labelled: int, start: float, msg: str,
                 width: int = 22) -> None:
    frac = (done / total) if total else 1.0
    filled = int(width * frac)
    bar = "#" * filled + "-" * (width - filled)
    elapsed = time.monotonic() - start
    eta = f"eta {fmt_time(elapsed * (total - done) / done)}" if done else "eta --"
    _write_line(f"[{bar}] {done}/{total} batches  {labelled} labelled  {eta}  {msg}", 118)


def autolabel_batches(base: str, slug: str, weights: Path, imgsz: int,
                      conf: float | None = None, only: list[str] | None = None) -> None:
    """Auto-label every batch's unassigned images with the trained model and send to Review.

    With `only` (batch ids, e.g. the ones this run just created), just those batches.

    conf (0-1) sets the confidence threshold: only boxes at or above it are kept.
    Left as None, the project's current threshold is used.
    """
    if not weights.exists():
        print(f"\nSkipping auto-label: weights not found at {weights}.")
        print("Train/copy the model there, or pass --weights <path>.")
        return

    # One request gets every not-yet-labelled image; group it by batch so each
    # batch is one job (matching the app's own per-batch Auto-label).
    try:
        unassigned = http_json(f"{base}/api/projects/{slug}/images?stage=unassigned")
        batches_meta = http_json(f"{base}/api/projects/{slug}")["batches"]
    except (urllib.error.URLError, ConnectionError, OSError, KeyError) as exc:
        print(f"\nCould not read the annotator to auto-label ({exc}).")
        return

    by_batch: dict[str, int] = {}
    for im in unassigned:
        if only is None or im["batch"] in only:
            by_batch[im["batch"]] = by_batch.get(im["batch"], 0) + 1
    if not by_batch and only is not None:
        print("\nNo new batches from this run to auto-label. Nothing to do.")
        return
    if not by_batch:
        print("\nNo unlabelled batches to auto-label - every batch is already in Review "
              "(or beyond). Nothing to do.")
        return

    order = sorted(by_batch, key=lambda b: batches_meta.get(b, {}).get("name", b))
    total_imgs = sum(by_batch.values())
    settings = {"model": {"type": "yolo", "weights": str(weights.resolve()), "imgsz": imgsz}}
    if conf is not None:
        settings["conf"] = conf

    thr = f" at {conf * 100:.0f}% threshold" if conf is not None else ""
    print(f"\nAuto-labelling {total_imgs} image(s) across {len(order)} batch(es) "
          f"with {weights.name} (imgsz {imgsz}){thr} \u2192 Review:")
    labelled_total = failed = 0
    failures: list[tuple[str, str]] = []
    start = time.monotonic()
    render_label(0, len(order), 0, start, "")
    for i, bid in enumerate(order):
        name = batches_meta.get(bid, {}).get("name", bid)
        body = {"batch": bid, "stage": "unassigned", "settings": settings,
                "to_stage": "review", "preview": False}
        try:
            job = http_json(f"{base}/api/projects/{slug}/autolabel", body)
            jid = job["id"]
            while True:
                j = http_json(f"{base}/api/jobs/{jid}")
                render_label(i, len(order), labelled_total, start,
                             f"{name}: {j.get('message', '') or j['status']}")
                if j["status"] in ("done", "error", "cancelled"):
                    break
                time.sleep(0.5)
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            failures.append((name, str(exc)))
            failed += 1
            render_label(i + 1, len(order), labelled_total, start, f"{name}: FAILED")
            continue

        if j["status"] == "done":
            labelled_total += int((j.get("result") or {}).get("done", 0))
        else:
            failures.append((name, j.get("error") or j["status"]))
            failed += 1
        render_label(i + 1, len(order), labelled_total, start, name)

    print()
    print(f"Done in {fmt_time(time.monotonic() - start)}: auto-labelled {labelled_total} "
          f"image(s) and moved them to Review.")
    if failures:
        print(f"{failed} batch(es) FAILED:")
        for name, err in failures:
            print(f"  \u2022 {name}: {err}")
    else:
        print("Open the annotator's Review column to approve/reject (A / R).")


# --------------------------------------------------------------------------- cli

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Move Pi frames off a USB and/or upload them to the annotator.")
    ap.add_argument("--USB", dest="usb", action="store_true",
                    help="first pop up a picker for the USB 'frames' folder and cut its "
                         "new frames into data/feed/frames, then upload and auto-label "
                         "only the folders that just came off the USB")
    ap.add_argument("--project", default=PROJECT_SLUG,
                    help=f"annotator project slug (default: {PROJECT_SLUG})")
    ap.add_argument("--app-url", default=APP_URL,
                    help=f"annotator base URL (default: {APP_URL})")
    ap.add_argument("--kind", nargs="+", metavar="KIND",
                    choices=["hits", "near_misses", "negatives"],
                    help="limit the upload to these kinds (default: all)")
    ap.add_argument("--date", nargs="+", metavar="YYYY-MM-DD",
                    help="limit the upload to these dates, and auto-label only the "
                         "batches it creates (default: all)")
    ap.add_argument("--camera", nargs="+", metavar="CAMERA",
                    help="limit the upload to these cameras, e.g. dudley merewether, and "
                         "auto-label only the batches it creates (default: all)")
    ap.add_argument("--no-label", dest="label", action="store_false",
                    help="only upload; don't auto-label or send to Review")
    ap.add_argument("--no-upload", dest="upload", action="store_false",
                    help="skip the upload step; just auto-label the unassigned batches already in the app")
    ap.add_argument("--include-today", dest="include_today", action="store_true",
                    help="also import today's date folders (held back by default until "
                         f"{COMPLETE_AFTER_HOUR}:00, since today is still being recorded)")
    ap.add_argument("--conf", type=float, metavar="FRACTION",
                    help="auto-label confidence threshold 0-1 (e.g. 0.55); default: the project's current value")
    ap.add_argument("--weights", default=str(WEIGHTS), type=Path,
                    help=f"model to auto-label with (default: {WEIGHTS})")
    ap.add_argument("--imgsz", default=IMGSZ, type=int,
                    help=f"inference image size for auto-label (default: {IMGSZ})")
    args = ap.parse_args()
    for d in args.date or []:
        if not DATE_RE.match(d):
            ap.error(f"--date: '{d}' is not a date like 2026-12-29")
    targeted = bool(args.date or args.camera)
    if targeted and not args.upload:
        ap.error("--date/--camera choose what to upload, so they can't be used with --no-upload")

    base = args.app_url.rstrip("/")
    filled = None  # without --USB: work from everything in data/feed/frames
    if args.usb:
        filled = move_from_usb(args.include_today)
        if not filled and args.upload:
            # Don't fall back to uploading all of data/feed/frames: that would
            # re-add every frame deliberately removed from the annotator.
            print("Nothing new came off the USB, so there is nothing to upload or auto-label.")
            return

    slug = resolve_slug(base, args.project)
    if slug is None:
        return
    new_batches = None
    if args.upload:
        new_batches = upload_to_annotator(base, slug, args.kind, args.include_today, only=filled,
                                          dates=args.date, cameras=args.camera)
    if args.label:
        # After a --USB or --date/--camera upload, label only the batches it created; otherwise every
        # unlabelled batch in the app (the --no-upload / plain-upload behaviour).
        only = new_batches if ((args.usb or targeted) and new_batches is not None) else None
        autolabel_batches(base, slug, args.weights, args.imgsz, args.conf, only=only)


if __name__ == "__main__":
    main()
