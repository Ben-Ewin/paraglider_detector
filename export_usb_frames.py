#!/usr/bin/env python3
"""Copy the Pi's stored frames out to a USB (or any folder), for a date or date range.

The sister of import_usb_frames.py: run this on the Pi, then plug the USB into the
annotator machine and run  `python import_usb_frames.py --USB`  there.

    python export_usb_frames.py                         # popup: pick dates, kinds, destination
    python export_usb_frames.py --date 2026-12-21       # one day (popup still asks where to)
    python export_usb_frames.py --date 2026-12-21 --camera dudley --dest /media/$USER/USB
    python export_usb_frames.py --from 2026-12-20 --to 2026-12-22 --kind hits near_misses \\
                                --dest /media/$USER/USB  # no popup at all

Frames are COPIED, never moved: the monitor's keep_days clean-up still owns the
originals. The destination gets  frames/<kind>/<camera>/<date>/  (if you pick a
folder that is itself called 'frames', it is used directly), which is the layout
import_usb_frames.py --USB expects. Files already at the destination are skipped,
so exporting today again later only adds the new frames.

Needs nothing beyond the standard library. The popup uses Tk; on Raspberry Pi OS
install it once with:  sudo apt install python3-tk
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import sys
import time
from pathlib import Path

from import_usb_frames import (DATE_RE, DEST_ROOT, find_date_folders, fmt_size,
                               fmt_time, rel_key, render_progress)

# This device's frames (data/feed/frames: hits / near_misses / negatives / collected).
SOURCE_ROOT = DEST_ROOT
KINDS = ["hits", "near_misses", "negatives", "collected"]


# --------------------------------------------------------------------------- dates

def parse_date(text: str) -> dt.date:
    """YYYY-MM-DD (or YY-MM-DD, as the folders may be named) -> date."""
    text = text.strip()
    if not DATE_RE.match(text):
        raise ValueError(f"'{text}' is not a date like 2026-12-21")
    y, m, d = (int(p) for p in text.split("-"))
    if y < 100:
        y += 2000
    return dt.date(y, m, d)


def folder_date(folder: Path) -> dt.date | None:
    try:
        return parse_date(folder.name)
    except ValueError:
        return None


def available(kinds: list[str], cameras: list[str] | None = None) -> dict[dt.date, list[Path]]:
    """Date -> its date folders (one per kind/camera) for the chosen kinds and cameras
    (cameras=None: every camera)."""
    out: dict[dt.date, list[Path]] = {}
    for f in find_date_folders(SOURCE_ROOT):
        d = folder_date(f)
        key = rel_key(f).parts
        if d is None or len(key) < 3 or key[0] not in kinds:
            continue
        if cameras is not None and key[1] not in cameras:
            continue
        out.setdefault(d, []).append(f)
    return dict(sorted(out.items()))


def cameras_on_device() -> list[str]:
    """Every camera (location) with frames on this device, e.g. dudley, merewether."""
    return sorted({rel_key(f).parts[1] for f in find_date_folders(SOURCE_ROOT)
                   if len(rel_key(f).parts) >= 3})


def dest_frames_root(dest: Path) -> Path:
    return dest if dest.name == "frames" else dest / "frames"


# --------------------------------------------------------------------------- copy

def plan(folders: list[Path], dest_root: Path) -> list[tuple[Path, Path, int]]:
    """(src file, target file, size) for every file not already at the destination."""
    todo = []
    for folder in folders:
        target_dir = dest_root / rel_key(folder)
        for src in sorted(folder.rglob("*")):
            if not src.is_file():
                continue
            target = target_dir / src.relative_to(folder)
            if target.exists():
                continue
            try:
                todo.append((src, target, src.stat().st_size))
            except OSError:  # deleted under us by keep_days
                pass
    return todo


def copy_files(todo: list[tuple[Path, Path, int]]) -> tuple[int, list[tuple[Path, Exception]]]:
    total = sum(s for _, _, s in todo)
    done_bytes = copied = 0
    failed: list[tuple[Path, Exception]] = []
    start = last = time.monotonic()
    print(f"Copying {len(todo)} file(s), {fmt_size(total)} total:")
    render_progress(0, total, start)
    for src, target, size in todo:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            shutil.copy2(src, tmp)   # a pulled USB leaves a .part, not a truncated frame
            tmp.replace(target)
            copied += 1
        except Exception as exc:  # keep going; report at the end
            failed.append((src, exc))
            if isinstance(exc, OSError) and exc.errno == 28:  # ENOSPC: no point carrying on
                print("\nDestination is full - stopping.")
                break
        done_bytes += size
        if time.monotonic() - last > 0.2:
            render_progress(done_bytes, total, start)
            last = time.monotonic()
    render_progress(done_bytes, total, start)
    print()
    print("Flushing to disk (safe to unplug once this finishes)...")
    if hasattr(os, "sync"):
        os.sync()
    print(f"Copied {copied} file(s) in {fmt_time(time.monotonic() - start)}.")
    return copied, failed


# --------------------------------------------------------------------------- popup

def popup(kind: str, title: str, msg: str):
    """A messagebox (showinfo / showwarning / showerror / askokcancel) with no stray root window."""
    import tkinter as tk
    from tkinter import messagebox
    root = tk.Tk()
    root.withdraw()
    try:
        return getattr(messagebox, kind)(title, msg, parent=root)
    finally:
        root.destroy()

def ask(start: dt.date | None, end: dt.date | None, kinds: list[str], cameras: list[str] | None,
        dest: Path | None) -> tuple[dt.date, dt.date, list[str], list[str], Path] | None:
    """One window: date range (with the dates on hand listed), kinds, cameras, destination."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    have = available(KINDS)
    if not have:
        popup("showwarning", "Nothing to export", f"No date folders found under:\n\n{SOURCE_ROOT}")
        return None
    dates = list(have)
    start = start or dates[-1]
    end = end or start

    root = tk.Tk()
    root.title("Export frames")
    root.resizable(False, False)
    frm = ttk.Frame(root, padding=12)
    frm.grid()
    result: list = []

    ttk.Label(frm, text="Dates on this device (click, or shift-click a range):").grid(
        row=0, column=0, columnspan=3, sticky="w")
    lb = tk.Listbox(frm, selectmode="extended", height=min(12, len(dates)), width=44,
                    exportselection=False, font="TkFixedFont")
    lb.grid(row=1, column=0, columnspan=3, sticky="we", pady=(2, 8))
    for d in dates:
        by_kind: dict[str, int] = {}
        for f in have[d]:
            by_kind[rel_key(f).parts[0]] = by_kind.get(rel_key(f).parts[0], 0) + 1
        summary = ", ".join(f"{k} {n}" for k, n in sorted(by_kind.items()))
        lb.insert("end", f"{d.isoformat()}  {d:%a}   {summary} cam-days")

    from_var = tk.StringVar(value=start.isoformat())
    to_var = tk.StringVar(value=end.isoformat())
    ttk.Label(frm, text="From").grid(row=2, column=0, sticky="w")
    ttk.Entry(frm, textvariable=from_var, width=12).grid(row=2, column=1, sticky="w")
    ttk.Label(frm, text="To").grid(row=3, column=0, sticky="w")
    ttk.Entry(frm, textvariable=to_var, width=12).grid(row=3, column=1, sticky="w")
    ttk.Label(frm, text="(YYYY-MM-DD; same date twice = one day)").grid(row=3, column=2, sticky="w")

    def on_select(_evt=None):
        sel = [dates[i] for i in lb.curselection()]
        if sel:
            from_var.set(min(sel).isoformat())
            to_var.set(max(sel).isoformat())
    lb.bind("<<ListboxSelect>>", on_select)

    def sync_list(*_):  # typing dates highlights them in the list
        try:
            a, b = sorted((parse_date(from_var.get()), parse_date(to_var.get())))
        except ValueError:
            return
        lb.selection_clear(0, "end")
        for i, d in enumerate(dates):
            if a <= d <= b:
                lb.selection_set(i)
    from_var.trace_add("write", sync_list)
    to_var.trace_add("write", sync_list)
    sync_list()

    ttk.Label(frm, text="Kinds").grid(row=4, column=0, sticky="nw", pady=(8, 0))
    kind_frm = ttk.Frame(frm)
    kind_frm.grid(row=4, column=1, columnspan=2, sticky="w", pady=(8, 0))
    kind_vars = {k: tk.BooleanVar(value=k in kinds) for k in KINDS}
    for i, k in enumerate(KINDS):
        ttk.Checkbutton(kind_frm, text=k, variable=kind_vars[k]).grid(row=0, column=i, padx=(0, 8))

    # Cameras (locations): whichever have frames on this device, so a new site shows up by itself.
    all_cams = cameras_on_device()
    ttk.Label(frm, text="Cameras").grid(row=5, column=0, sticky="nw", pady=(8, 0))
    cam_frm = ttk.Frame(frm)
    cam_frm.grid(row=5, column=1, columnspan=2, sticky="w", pady=(8, 0))
    cam_vars = {c: tk.BooleanVar(value=cameras is None or c in cameras) for c in all_cams}
    for i, c in enumerate(all_cams):
        ttk.Checkbutton(cam_frm, text=c, variable=cam_vars[c]).grid(row=0, column=i, padx=(0, 8))

    dest_var = tk.StringVar(value=str(dest) if dest else "")
    ttk.Label(frm, text="Copy to").grid(row=6, column=0, sticky="w", pady=(8, 0))
    ttk.Entry(frm, textvariable=dest_var, width=34).grid(row=6, column=1, columnspan=2,
                                                         sticky="w", pady=(8, 0))

    def browse():
        media = Path("/media") / (Path.home().name)
        p = filedialog.askdirectory(parent=root, title="Where to export the frames to (e.g. the USB)",
                                    initialdir=str(media if media.is_dir() else Path.home()))
        if p:
            dest_var.set(p)
    ttk.Button(frm, text="Browse...", command=browse).grid(row=6, column=2, sticky="e", pady=(8, 0))

    def on_export():
        try:
            a, b = sorted((parse_date(from_var.get()), parse_date(to_var.get())))
        except ValueError as exc:
            messagebox.showerror("Bad date", str(exc), parent=root)
            return
        ks = [k for k, v in kind_vars.items() if v.get()]
        if not ks:
            messagebox.showerror("No kinds", "Tick at least one kind.", parent=root)
            return
        cs = [c for c, v in cam_vars.items() if v.get()]
        if not cs:
            messagebox.showerror("No cameras", "Tick at least one camera.", parent=root)
            return
        if not dest_var.get().strip():
            browse()
            if not dest_var.get().strip():
                return
        d = Path(dest_var.get().strip()).expanduser()
        if not d.is_dir():
            messagebox.showerror("No such folder", f"{d} is not a folder.", parent=root)
            return
        result.append((a, b, ks, cs, d))
        root.destroy()

    btns = ttk.Frame(frm)
    btns.grid(row=7, column=0, columnspan=3, sticky="e", pady=(12, 0))
    ttk.Button(btns, text="Cancel", command=root.destroy).grid(row=0, column=0, padx=(0, 6))
    ttk.Button(btns, text="Export", command=on_export).grid(row=0, column=1)
    root.bind("<Return>", lambda _e: on_export())
    root.bind("<Escape>", lambda _e: root.destroy())

    root.mainloop()
    return result[0] if result else None


# --------------------------------------------------------------------------- cli

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Copy this device's frames for a date / date range to a USB or folder.")
    ap.add_argument("--date", help="a single day, YYYY-MM-DD")
    ap.add_argument("--from", dest="start", help="first day of a range, YYYY-MM-DD")
    ap.add_argument("--to", dest="end", help="last day of a range, YYYY-MM-DD (default: --from)")
    ap.add_argument("--kind", nargs="+", metavar="KIND", choices=KINDS, default=KINDS,
                    help="limit to these kinds (default: all)")
    ap.add_argument("--camera", nargs="+", metavar="CAMERA",
                    help="limit to these cameras / locations, e.g. dudley strzelecki (default: all)")
    ap.add_argument("--dest", type=Path,
                    help="where to copy to; with a date given as well, no popup is shown")
    ap.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    args = ap.parse_args()

    try:
        start = parse_date(args.date or args.start) if (args.date or args.start) else None
        end = parse_date(args.date or args.end) if (args.date or args.end) else start
    except ValueError as exc:
        ap.error(str(exc))
    if end and not start:
        start = end
    if args.camera:
        known = cameras_on_device()
        unknown = [c for c in args.camera if c not in known]
        if unknown:
            ap.error(f"no frames for camera(s) {', '.join(unknown)} on this device; "
                     f"cameras here: {', '.join(known) or 'none'}")

    gui = not (start and args.dest)
    if gui:
        try:
            import tkinter  # noqa: F401
        except ImportError:
            sys.exit("tkinter is not available (needed for the popup). Install it with:\n"
                     "    sudo apt install python3-tk\n"
                     "or give both a date and --dest to run without it.")
        picked = ask(start, end, args.kind, args.camera, args.dest)
        if picked is None:
            print("Export cancelled.")
            return
        start, end, kinds, cameras, dest = picked
    else:
        kinds, cameras, dest = args.kind, args.camera, args.dest
        if not dest.is_dir():
            sys.exit(f"--dest {dest} is not a folder.")
    start, end = sorted((start, end))

    folders = [f for d, fs in available(kinds, cameras).items() if start <= d <= end for f in fs]
    span = start.isoformat() if start == end else f"{start} to {end}"
    cams = ", ".join(cameras) if cameras else "all cameras"
    if not folders:
        msg = f"No frames for {span} ({', '.join(kinds)}; {cams}) under {SOURCE_ROOT}."
        print(msg)
        if gui:
            popup("showwarning", "Nothing to export", msg)
        return

    dest_root = dest_frames_root(dest)
    todo = plan(folders, dest_root)
    total = sum(s for _, _, s in todo)
    if not todo:
        msg = f"All frames for {span} are already in {dest_root}. Nothing to copy."
        print(msg)
        if gui:
            popup("showinfo", "Already up to date", msg)
        return

    free = shutil.disk_usage(dest).free
    lines = [f"Copy {len(todo)} file(s), {fmt_size(total)}, for {span}",
             f"({len(folders)} camera-day folder(s): {', '.join(kinds)}; {cams})",
             f"into {dest_root}", "",
             f"Free space there: {fmt_size(free)}."]
    if total > free:
        lines.append("WARNING: that is not enough - the copy will stop when it fills up.")
    if gui:
        if not popup("askokcancel", "Confirm export", "\n".join(lines) + "\n\nContinue?"):
            print("Export cancelled.")
            return
    elif not args.yes:
        print("\n".join(lines))
        if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Export cancelled.")
            return

    copied, failed = copy_files(todo)
    lines = [f"Copied {copied} file(s) for {span} into {dest_root}."]
    if failed:
        lines += ["", f"{len(failed)} file(s) FAILED:"]
        lines += [f"  \u2022 {p.relative_to(SOURCE_ROOT)}: {e}" for p, e in failed[:15]]
        if len(failed) > 15:
            lines.append(f"  \u2026 and {len(failed) - 15} more")
        print("\n".join(lines[1:]))
    if gui:
        popup("showerror" if failed else "showinfo", "Export finished", "\n".join(lines))


if __name__ == "__main__":
    main()
