# Paraglider detector

A YOLO model wrapped in a modular chain: image in → `{"detected": true/false, ...}` out.
It detects two classes, `Paraglider` and `Hang glider`. These must match the class names in nu-marine-annotate exactly, including case and the space.

```
Fetch → Load → SkipIfUnchanged → Detect (YOLO, every box ≥ floor) → Decide (per-class thresholds)
                                                                          │
                     monitor.py:  SessionTrigger (per camera) → email on session start / end + log.csv + frames
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision ...    # see "Installing PyTorch" below - do this BEFORE requirements.txt
pip install -r requirements.txt      # ultralytics, pyyaml, pillow, numpy
python -m unittest discover -s tests # runs without a model
```

`models/best.pt` (the deployed model) is tracked in git, so a fresh clone can run the monitor straight away.
`runs/` (training output), `data/` (frames, logs) and pretrained weights such as `yolo11s.pt` are not.

### Installing PyTorch

Install `torch` and `torchvision` yourself first: if `pip install -r requirements.txt` pulls them in via
Ultralytics, you may get the wrong build (e.g. CPU-only on a PC with an NVIDIA GPU).

| Machine | Command |
|---|---|
| PC with an NVIDIA GPU (training, fast monitoring) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` |
| PC without a GPU | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| Raspberry Pi (64-bit OS) | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` (a Pi can only use the CPU. Plain `pip install torch` now pulls in CUDA packages on ARM64: gigabytes that are no use on a Pi and can fill its RAM-backed `/tmp`, failing with "No space left on device") |

For the GPU line, `cu124` must be a CUDA version your NVIDIA driver supports: `nvidia-smi` shows the highest one
(top right). Newer drivers can use newer builds (`cu126`, `cu128`...); the selector on
https://pytorch.org/get-started/locally/ gives the exact command. Check it worked:

```bash
python -c "import torch; print(torch.__version__, 'GPU' if torch.cuda.is_available() else 'CPU only')"
```

The monitor picks the GPU automatically when there is one (`device: null` in config.yaml) and otherwise uses the
CPU, so the same config.yaml works on both.

### Timezone

`active_hours`, the times in emails, `log.csv` and the frame folder dates all use the machine's **local time**.
Make sure it is set to the cameras' timezone (a fresh Raspberry Pi is often on UTC, which would shift the
05:00-21:00 window by 10-11 hours):

```bash
timedatectl                                          # "Time zone:" line, and "System clock synchronized: yes"
sudo timedatectl set-timezone Australia/Sydney       # NSW, daylight saving handled automatically
```

Restart the monitor after changing it.

## 1. Annotate (in ../nu-marine-annotate)

`python app.py` → create a project with classes `Paraglider` / `Hang glider` → upload images →
Auto-label (Grounding DINO) → Review → add to Dataset (70/20/10) → **Versions → Generate** (task `detect`).
Recommended version settings: resize *Fit (black edges) in 1024×1024* (not Stretch 640), no 90° rotate.
Add hard negatives (birds, kites, skydivers, balloons, empty sky) and mark them Null (**N**).

## 2. Train

```bash
python train.py ../nu-marine-annotate/versions/<project>-v1/data.yaml --install   # → models/best.pt
```

## 3. Pick thresholds

```bash
python evaluate.py ../nu-marine-annotate/versions/<project>-v1/data.yaml --split test
```

It prints precision / recall per threshold for the yes/no answer. Put the chosen values in `config.yaml → thresholds`.

## 4. Run

```bash
python -m paraglider_detector photo.jpg folder/           # one JSON line per image
```

```python
from paraglider_detector import build_detector
detector = build_detector()
detector.run("photo.jpg").result
# {"detected": True, "count": 1, "max_conf": {"Paraglider": 0.83, "Hang glider": 0.0}, "detections": [...]}
```

## 5. Live feed (4 cameras)

The cameras are listed in `config.yaml → cameras`. They come from
http://220.233.64.34/window/cameras.html, which serves one JPEG per camera that updates about once a minute.

| id | Site page name | Notes |
|---|---|---|
| `merewether` | Dudley view North (⇒ Merewether) | |
| `dudley` | Dudley view East | |
| `strzelecki` | Strzelecki Lookout | Pole-mounted and often knocked by wind; usually has a pink hue |
| `dudley_west` | Dudley view North West | Unlikely ever to see gliders. `enabled: false`, so it is not monitored, but `--collect-only` still saves its frames to use as negatives |

Gliders appear at a different but consistent distance from each of the three monitored cameras. The model still
uses **one class per object type** (`Paraglider`, `Hang glider`), not one per camera. Per-camera differences go in
per-camera settings (`thresholds`, `min_hits`, `hit_window_minutes`, and later perhaps tiling or `imgsz`). When building the dataset:
- include gliders from every camera, so the model sees every apparent size;
- label plenty of empty frames (**Null**) from every camera, especially pink Strzelecki frames, so the model
  can't learn "pink = paraglider";
- import each camera's frames as separate batches, so results can be checked per camera.

```bash
python -m paraglider_detector.monitor                          # all enabled cameras (not dudley_west)
python -m paraglider_detector.monitor --camera strzelecki       # just one (repeatable)
python -m paraglider_detector.monitor --collect-only            # no model needed: save new frames from ALL cameras
python -m paraglider_detector.monitor --source folder:some/frames --interval 0   # dry run on saved images
python -m paraglider_detector.monitor --test-email              # send a sample email to each list and exit
python -m paraglider_detector.monitor --ignore-hours            # run around the clock
```

- **Each camera is independent.** It has its own fetcher, stale check, session and (optionally) its own
  `thresholds` / `min_hits` / `hit_window_minutes`, so a hit on one camera never counts toward another. All
  cameras share one loaded model.
- **Fetching:** uses a conditional GET (ETag / Last-Modified). An unchanged image costs a 304 with no download,
  so the default 30 s poll never misses a new frame. A truncated JPEG (camera mid-upload), a network error or a
  non-image response is logged as `error` and skipped.
- **Which classes count:** only the classes listed under `thresholds` (`Paraglider: 0.60`, `Hang glider: 0.60`)
  can start a session and send emails. Both are logged every frame (`log_classes`), so to try other values first,
  see what they would have done: `python replay.py --threshold Paraglider=0.60 --threshold "Hang glider=0.70"`.
- **Sessions:** paragliders and hang gliders have separate sessions on each camera. A session *starts* when
  `min_hits` (2) frames with that class arrive within `hit_window_minutes` (10) from the same camera. They need not be consecutive: gliders drift in and out of view, while a bird or plane
  rarely shows up twice that close together. While it lasts, nothing more is sent. It *ends* after
  `session_end_minutes` (45) with no positive frame, or when the active hours end. Unchanged images and errors
  don't count as hits or misses, but a session still ends if a camera goes quiet. A warning is logged if a
  camera serves nothing new for `stale_warn_after` polls.
- **Active hours:** `active_hours: "05:00-21:00"` (local time). Outside them nothing is fetched or run; an open
  session gets its "session over" email at 21:00. `null` or `--ignore-hours` runs around the clock.
- **Email:** one "Paragliders spotted at <camera>" email when a session starts (with the frame attached, boxes
  drawn) and one "Paraglider session over" email when it ends (the same for hang gliders). `recipients:` has one
  list per class, `Paraglider: [...]` and `Hang glider: [...]`; someone on both gets an email for each, and `[]`
  sends none for that class. Fill in `config.yaml → email`, put the SMTP password in the
  environment (`export PARAGLIDER_SMTP_PASSWORD=...`; for Gmail an App Password), set `enabled: true` and check
  with `--test-email`. With email off, events are only logged. The `email:` section is re-read before every email,
  so recipients etc. can be changed without restarting (a broken edit is ignored, with a warning in the log).
  Change what happens in `paraglider_detector/notify.py`.
- **Log:** `data/feed/log.csv` gets one row per new frame, with a `camera` column and each class's max confidence,
  plus a `session_start` / `session_end` row per event. The log is small (well under 1 MB a day) and is kept.
- **Saved frames** (`config.yaml → frames:`). Every new frame is one of three kinds, each with its own switch and
  retention, saved under `data/feed/frames/<kind>/<camera>/<date>/`:

  | kind | what | default |
  |---|---|---|
  | `hits` | counted toward a session (a class over its `thresholds` value) | saved, kept 30 days |
  | `near_misses` | not a hit, but some logged class scored ≥ `near_miss_conf` (0.20): birds, boats, hang gliders, faint gliders | saved, kept 14 days |
  | `negatives` | everything else (empty sky, about 130 MB per camera per day) | not saved, kept 3 days |

  `save` decides whether new frames of that kind are written; `keep_days` deletes that kind's day folders older
  than that (checked hourly, whether or not the kind is still being saved; `null` = keep forever). The whole
  section is **re-read on every poll**, so it needs no restart: e.g. set `negatives: {save: true, ...}` for a
  few days to collect empty frames for training, then back to `false`. Lowering `keep_days` deletes the older
  folders within a minute, so copy out anything you want to keep first. A broken edit is ignored (with a warning)
  and the previous settings stay. Only the cameras the monitor is watching are cleaned up; `--collect-only`
  saves every frame to `frames/collected/` and never deletes anything.
- **Daily review videos** (`config.yaml → videos:`): one MP4 per camera per day,
  `data/feed/videos/<camera>/<date>.mp4`, to see at a glance how the detector behaved. Each saved frame is shown
  scaled down to 1280×720 with every box the model found, coloured by class (green Paraglider, orange Hang
  glider), thick and labelled `1:0.84` when over its threshold, thin when below. On the right are insets of the
  top three boxes, cut from the full-resolution frame at 1:1. A header shows the time, `HIT`, and
  `IN SESSION hits n`. 8 frames per second, so a full day (about 500 frames per camera) plays in about a minute.
  Built from `log.csv` and the saved frames (no model re-run), so only saved frames appear: with negatives off,
  the video jumps from one hit or near miss to the next. The monitor builds each day's videos in the background
  once the active hours end, and catches up on any missed day within the hour. `enabled` and `keep_days` are
  re-read on every poll like `frames:`. Make one by hand at any time (e.g. today so far):

  ```bash
  python -m paraglider_detector.video                                   # today, every enabled camera
  python -m paraglider_detector.video --date 2026-12-19 --camera merewether
  ```

  Uses `ffmpeg` (H.264, plays anywhere) when it's installed, otherwise OpenCV's MP4 encoder (plays in VLC).
- **Re-tune without re-running the model** (simulated per camera, using the frame times in the log):

  ```bash
  python replay.py                                  # every session that would have been emailed
  python replay.py --sweep                          # threshold x min_hits -> number of sessions
  python replay.py --camera merewether --threshold Paraglider=0.55 --min-hits 3 --window 15 --end-after 60
  ```

- **Improve the model** (from a Pi, see [Getting frames off the Pi](#running-on-a-raspberry-pi)): import
  `data/feed/frames/<kind>/<camera>/<date>/` into nu-marine-annotate, one folder per
  camera and day (`near_misses` first: they are what the model gets wrong), with "Every Nth image" to thin out
  negatives. Label with Label Assist using `models/best.pt`, then retrain. `import_usb_frames.py` (below) does all
  of this in one command.

## Getting footage into the annotator (`import_usb_frames.py`)

`import_usb_frames.py` is the one-command bridge from the Pi's saved frames to nu-marine-annotate's **Review**
column. It does three things, the last two by default:

1. **Move** (only with `--USB`) — pops up a folder picker for the `frames` folder on a USB stick and *cuts* each
   `<kind>/<camera>/<date>` folder's new frames into this repo's `data/feed/frames/`. A date folder already here
   gets only the frames it is missing (so a day imported early with `--include-today` can be topped up later);
   frames already here are left on the USB and nothing is overwritten. Hidden folders (e.g. the USB's
   `.Trash-1000`) are ignored, and if two folders under the pick share a kind/camera/date only the first is used.
   Byte-based progress bar with an ETA.
2. **Upload** — adds date folders to the annotator as batches, by driving the app's own import API. With `--USB`,
   only the folders that just received frames from the USB are uploaded; if nothing came off the USB, the script
   stops there. Without `--USB`, every date folder under `data/feed/frames/` is uploaded. The app dedupes by source
   path, so a folder already imported brings in nothing and creates no empty batch. But it only knows the images
   it currently holds: frames you **deleted** from the app come back on a full (non-`--USB`) upload.
3. **Auto-label → Review** — runs `models/best.pt` over unassigned images and moves them to **Review**, ready to
   approve/reject (**A** / **R**). With `--USB`, only the batches this run created; otherwise every batch's
   unassigned images. One batch at a time (the app serialises model runs on the GPU anyway).

   A folder topped up from the USB is uploaded as a whole folder (the app's import works per folder), so frames
   you deleted from *that* folder in the app would come back with the new ones.

It uses the standard library only (`urllib` for the API, `tkinter` for the picker — `sudo apt install python3-tk`
if the picker is missing).

### Before you run it

- **Start the annotator** on this machine: `cd ../nu-marine-annotate && python app.py`. The script talks to it over
  HTTP (default `http://localhost:8000`); if it can't connect it tells you to start the app.
- The annotator must already have a project (default slug `paraglider-detector`) whose classes are exactly
  `Paraglider` / `Hang glider`, so the model's class names line up.

### Usage

```bash
python import_usb_frames.py --USB                      # USB → move → upload → auto-label → Review (the full run)
python import_usb_frames.py                            # upload + auto-label what's already in data/feed/frames
python import_usb_frames.py --kind hits near_misses    # skip the big negatives pile (review only what matters)
python import_usb_frames.py --date 2026-12-29 --camera dudley merewether   # only those days/cameras (either flag works alone)
python import_usb_frames.py --no-label                 # just upload; label later in the app
python import_usb_frames.py --no-upload --conf 0.55    # only (re-)label the current Unassigned batches, at 55%
python import_usb_frames.py --include-today            # also import today's folder (see below)
```

### Today's folder is held back by default

The Pi is still writing **today's** date folder while the cameras are active (05:00–21:00), so importing it mid-day
would grab an incomplete day. The script therefore **skips the current date** in both the move and the upload until
it is **after 21:00** (local time), or you pass `--include-today`. Older days always import normally. Re-run in the
evening to pick the day up.

### What each run is safe to repeat

Every step is idempotent: already-moved folders are skipped, already-imported frames bring in nothing, and
auto-label only touches images still in **Unassigned** (it won't re-review a batch you've already worked). So the
normal routine — plug in the USB and run `--USB` each evening — just adds the new, complete days, and never touches
older folders you removed from the app.

### Flags

| Flag | Effect |
|---|---|
| `--USB` | Start with the USB folder picker and cut new frames into `data/feed/frames/` (merging into date folders already there; hidden folders such as the USB trash are ignored), then upload and auto-label only those folders. Without it, the script works from everything already in `data/feed/frames/` (re-adding frames deleted from the app). |
| `--kind hits near_misses negatives` | Limit the upload to these kinds (default: all). `negatives` is large (empty sky), so for a review pass use `--kind hits near_misses`. |
| `--no-upload` | Skip the upload step; only auto-label the Unassigned batches already in the app. |
| `--no-label` | Only upload; don't auto-label or move anything to Review. |
| `--include-today` | Import today's date folder too, instead of holding it back until 21:00. |
| `--conf <0–1>` | Auto-label confidence threshold, e.g. `0.55`. Persisted as the project's threshold. Default: the project's current value. |
| `--weights <path>` | Model to auto-label with (default `models/best.pt`). If missing, the upload still runs and only the label step is skipped. |
| `--imgsz <px>` | Inference size for auto-label (default `1024`, matching `config.yaml`). |
| `--project <slug>` / `--app-url <url>` | Point at a different annotator project or address. |

### Removing a bad import

Deleting a batch in the annotator (board → batch card → delete) removes those images from the app but **not** the
local folder they came from. Because the upload dedupes by source path and the move skips folders already present,
that local folder would block a clean re-import — so if a day imported incomplete, delete its folder under
`data/feed/frames/<kind>/<camera>/<date>/` as well before re-importing the complete day from the Pi.

## Running on a Raspberry Pi

The same code runs on a Pi; only the setup differs. It uses the CPU: about 0.2 s per 4K frame on a laptop CPU,
so expect roughly 1-2 s on a Pi 5 and 3-5 s on a Pi 4. That is plenty, since each camera only updates about once
a minute.

**Hardware:** Raspberry Pi 5 (4 GB or more) recommended, a Pi 4 (4 GB+) also works. Use a heatsink/fan (it runs
the model all day) and a good power supply. With the default `frames:` settings (negatives not saved) the frames stay
small, so an SD card is fine; if you save negatives for long, use a USB SSD.

1. **Flash** *Raspberry Pi OS Lite (64-bit)* with Raspberry Pi Imager. In its settings set the hostname, your
   username, Wi-Fi, and enable SSH. The 32-bit OS will not work (no PyTorch for it).
2. **Timezone and updates** (see [Timezone](#timezone)):

   ```bash
   sudo timedatectl set-timezone Australia/Sydney
   sudo apt update && sudo apt full-upgrade -y
   sudo apt install -y git python3-venv libgl1 libglib2.0-0 ffmpeg   # libgl1/libglib: OpenCV; ffmpeg: review videos
   ```

   On Pi OS based on Debian 13 (trixie), `libglib2.0-0` is called `libglib2.0-0t64`: use that name if apt can't
   find it.

3. **Clone the private repo.** The Pi needs its own key to read it: create one and add it to the GitHub repo
   under *Settings → Deploy keys* (read-only):

   ```bash
   ssh-keygen -t ed25519 -C "paraglider-pi" -N "" -f ~/.ssh/id_ed25519
   cat ~/.ssh/id_ed25519.pub                       # paste into GitHub → repo → Settings → Deploy keys
   git clone git@github.com:<you>/<repo>.git ~/paraglider-detector
   cd ~/paraglider-detector
   ```

4. **Python environment** (see [Installing PyTorch](#installing-pytorch); the torch download is large):

   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install --upgrade pip
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU-only build
   pip install -r requirements.txt
   python -m unittest discover -s tests
   ```

5. **Try it by hand** before installing the service. `--max-ticks 2` polls every camera twice and exits;
   `--ignore-hours` lets it run outside 05:00-21:00:

   ```bash
   read -rsp "App password: " PARAGLIDER_SMTP_PASSWORD && export PARAGLIDER_SMTP_PASSWORD; echo
   python -m paraglider_detector.monitor --test-email
   python -m paraglider_detector.monitor --max-ticks 2 --ignore-hours
   ```

6. **Install the service**, so it starts at boot and restarts if it crashes. The script asks for the SMTP password
   once and stores it in `/etc/paraglider-detector.env`, readable only by root:

   ```bash
   bash deploy/install-service.sh
   ```

**Day to day** (the log goes to the systemd journal instead of `data/monitor.out`):

```bash
sudo systemctl status paraglider-detector         # is it running?
journalctl -u paraglider-detector -f              # follow the log (Ctrl-C to stop following)
journalctl -u paraglider-detector --since today   # today's log
git pull && sudo systemctl restart paraglider-detector    # update code / model
sudo systemctl restart paraglider-detector        # after editing config.yaml (except email:, frames: and videos:, which apply live)
sudo systemctl stop paraglider-detector           # stop; `disable` too to stop it starting at boot
sudoedit /etc/paraglider-detector.env             # change the SMTP password, then restart
```

Edits to `config.yaml` on the Pi make `git pull` complain if the same file changed in the repo. Either make
config changes on your PC and push them, or `git stash && git pull && git stash pop` on the Pi.

Restarting during a flying session forgets that session (no "session over" email, and a second "spotted" email
if gliders are still up), so restart when nothing is flying or after 21:00.

**Getting frames off the Pi** (to retrain on them): plug in a USB and run `export_usb_frames.py` on the Pi. It
copies `data/feed/frames/<kind>/<camera>/<date>/` for a date or date range (optionally only some kinds and
cameras) to the USB, under `frames/`; then on the
annotator machine run `python import_usb_frames.py --USB`, pick that `frames` folder, and it moves the new folders into
the annotator, uploads them and auto-labels them. Exporting needs the desktop (it uses Tk: `sudo apt install python3-tk`)
unless you give both a date and `--dest`:

```bash
python export_usb_frames.py                             # popup: tick dates, kinds, cameras, and where to copy to
python export_usb_frames.py --date 2026-12-21 --dest /media/$USER/USB      # one day, no popup (asks y/N)
python export_usb_frames.py --from 2026-12-20 --to 2026-12-22 --kind hits near_misses --dest /media/$USER/USB --yes
python export_usb_frames.py --date 2026-12-21 --camera dudley strzelecki --dest /media/$USER/USB   # only these sites
```

| Option | What it does |
|---|---|
| `--date D` / `--from D --to D` | One day, or a range (`YYYY-MM-DD`). Without one, the popup opens on the latest day. |
| `--kind hits near_misses negatives collected` | Limit to these kinds (default: all). |
| `--camera dudley merewether strzelecki` | Limit to these cameras / locations (default: all). Names are the camera folders on the Pi; an unknown name is refused with the list of cameras that have frames. |
| `--dest PATH` | Where to copy to (a `frames/` folder is made inside it, unless it is already called `frames`). With a date as well, no popup is shown. |
| `--yes` | Don't ask for confirmation (no-popup mode only). |

The popup has the same choices: the dates on the Pi, a checkbox per kind, a checkbox per camera (built from the
camera folders present, so a new site appears by itself; ticked by default, or only the `--camera` ones if given),
and the destination.

Frames are copied, not moved (the `keep_days` clean-up still owns the originals), and files already on the USB are
skipped, so re-running only adds what is new. It flushes everything to disk before saying it has finished, so it is then
safe to unplug. `import_usb_frames.py --USB` merges a re-exported day into the folder it already has, adding only the
frames it is missing, but it uploads that whole folder to the annotator, so frames you deleted there from that day
come back. Exporting finished days avoids that.

**Optional, faster:** export the model to NCNN (an ARM-optimised format) on the Pi and point `weights:` at the
folder it creates. No code change, roughly 2-3× faster, but check its detections against `best.pt` with
`python -m paraglider_detector <some frames>` first:

```bash
yolo export model=models/best.pt format=ncnn imgsz=1024      # -> models/best_ncnn_model/
```

## Open decisions

### Next model version (v8): hang gliders at `merewether`

**Deployed: v7** (`models/best.pt`), with both thresholds at 0.60. Earlier versions:

| Version | Outcome |
|---|---|
| v4 | Deployed, then replaced by v6 |
| v5 | Shelved: 164 extra Strzelecki defocus negatives raised precision but cost recall, and v4 already had no false hits on that event |
| v6 | Deployed: 111 more hang glider instances took hang recall from about 0.4 to 0.8 on v6's own valid/test |
| v7 | Deployed: added 185 annotated Pi frames from Dec 23–26, trained with the same settings as v6 |

v7 against v6, each at the thresholds it was deployed with. Cells are images found, then false hits:

| | v6 paraglider (0.60) | v7 paraglider (0.60) | v6 hang glider (0.65) | v7 hang glider (0.60) |
|---|---|---|---|---|
| Valid (1,340 images) | 220/242, 2 | 226/242, 1 | 25/41, 2 | 31/41, 1 |
| Older test (649) | 109/120, 0 | 108/120, 0 | 22/32, 0 | 25/32, 0 |
| New Pi test frames (92) | 13/14, 3 | 12/14, 2 | 12/17, 0 | 12/17, 0 |

v7 scores hang gliders lower than v6 did, so check the threshold again with each new version: at 0.70, v7 finds only
6 of the 17 in the new Pi test frames.

**Hang glider** is still the weak class. The v7 dataset:

| | Images | Paraglider inst | Hang glider inst | Hang imgs |
|---|---|---|---|---|
| train | 5195 | 1459 | **156** | 144 |
| valid | 1340 | 346 | 42 | 41 |
| test | 741 | 201 | 49 | 49 |

**Not yet known:** whether v7 is better at `merewether`. v6 missed some large, clear hang gliders there, having
trained on only 11 instances from that camera. All the new Merewether hang glider frames went into v7's train split,
so no unseen ones are left to measure it with. The same goes for the red light at the left edge of that view, which
caused v6's false hang glider hits after 20:00.

Plan for v8:

1. **More real hang glider frames, mainly from `merewether`.** Mine the feed, especially frames where `Hang glider`
   scored ≥ 0.2, and include the clear ones the model missed.
2. **Split by whole camera and day**, never by whether the model got a frame right: sending every miss to train makes
   the test results look better than the field. Put at least one full Merewether flying day into test.
3. **If recall is still short,** try one of these at a time (none tried yet): oversample the hang glider train
   images, train with `copy_paste` on a segmentation export, or raise the classification loss gain (`cls` 0.5 → ~1.0).

Compare v8 with v7 on the same images. **Caveat:** with 41 valid and 49 test hang glider images, each one moves
recall by 2–2.5%, so small differences are noise.

### Tiled (overlapping-crop) training and inference: decide after looking at the data

The camera frames are large (3840×2160 for `merewether` / `dudley`, 3279×1845 for `dudley_west` /
`strzelecki`). A wing about 11 m across, roughly 1 km away, is probably only 20–50 px wide. At `imgsz: 1024` the
model shrinks each frame by about 3.5×, which leaves the wing at about 5–15 px. That is at or below what YOLO
detects reliably.

**To decide:** collect frames with `--collect-only`, find some with gliders in them, and measure how many pixels
wide the gliders are in the full-resolution image.

| Typical glider width in the full frame | What to do |
|---|---|
| ≳ 60 px | Probably fine as is. Train and run at `imgsz` 1024–1280 |
| ~30–60 px | Try `imgsz: 1920` (slower, more GPU memory) before tiling |
| ≲ 30 px | Tile: split each frame into overlapping crops (e.g. 1280 px, ~20% overlap), run the model on each crop, and merge the boxes (NMS) |

If tiling is needed, both sides must match:

- **Inference:** a `TiledDetect` stage replaces `Detect` in `build_detector()`. Nothing else in the chain changes.
- **Training:** a script that cuts the exported dataset version into the same crop size, splitting or dropping
  boxes that cross crop edges and keeping some empty crops as negatives. Train with `imgsz` equal to the crop size.

### Per-camera settings for `strzelecki`: not yet

`strzelecki` is mounted on a pole and is often knocked out of position by wind (it was when this was written), so
its view and framing change. Don't set a fixed ignore region, crop or per-camera threshold for it yet. Revisit
once it's back in position and there are enough frames to see how it usually looks. Until then, review its
detections in `log.csv` / `replay.py --camera strzelecki` separately from the other cameras.

## Adding a stage

A stage is any callable `stage(ctx) -> ctx` (see `paraglider_detector/chain.py`). Call `ctx.halt("reason")` to
stop the chain early. Add it in `build_detector()`. Ideas: an ignore-region mask over a launch site, or SAHI
tiling for very small gliders.
