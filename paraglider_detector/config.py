"""Load config.yaml into plain dataclasses."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from datetime import datetime, time as dtime, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_HOURS_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")


@dataclass
class Camera:
    id: str                                   # short, used for folder names and the log's camera column
    url: str
    name: str = ""
    enabled: bool = True
    thresholds: dict[str, float] | None = None    # replaces the global thresholds for this camera
    min_hits: int | None = None                   # overrides the global min_hits for this camera
    hit_window_minutes: float | None = None       # overrides the global hit_window_minutes for this camera


@dataclass
class EmailConfig:
    enabled: bool = False
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = 587                       # 587 = STARTTLS, 465 = SSL
    username: str = ""
    password_env: str = "PARAGLIDER_SMTP_PASSWORD"   # the password is read from this environment variable
    sender: str = ""                           # defaults to username
    recipients: dict[str, list[str]] = field(default_factory=dict)   # class name -> who hears about it
    attach_frame: bool = True                  # attach the frame (with boxes drawn) to "session started"


@dataclass
class FrameRule:
    save: bool
    keep_days: int | None              # delete day folders older than this; None = keep forever


FRAME_KINDS = ("hits", "near_misses", "negatives")


@dataclass
class FramesConfig:
    """Which frames the monitor saves, and for how long. Re-read from config.yaml on every poll."""
    near_miss_conf: float = 0.20       # not a hit, but some log_classes class scored at least this
    hits: FrameRule = field(default_factory=lambda: FrameRule(True, 30))        # counted toward a session
    near_misses: FrameRule = field(default_factory=lambda: FrameRule(True, 14))
    negatives: FrameRule = field(default_factory=lambda: FrameRule(False, 3))  # everything else

    def rule(self, kind: str) -> FrameRule:
        return getattr(self, kind)


@dataclass
class VideosConfig:
    """Daily review video per camera (boxes, scores, insets). Re-read from config.yaml on every poll."""
    enabled: bool = True
    keep_days: int | None = 14         # delete videos older than this; None = keep forever


@dataclass
class Config:
    weights: str = "models/best.pt"
    imgsz: int = 1024
    floor: float = 0.10
    device: str | None = None
    thresholds: dict[str, float] = field(default_factory=lambda: {"Paraglider": 0.45})
    log_classes: list[str] = field(default_factory=lambda: ["Paraglider", "Hang glider"])
    min_hits: int = 2                 # positive frames needed to start a session ...
    hit_window_minutes: float = 10    # ... within this many minutes
    session_end_minutes: float = 45   # a session ends after this long with no positive frame
    active_hours: str | None = "05:00-21:00"   # local time; null = run around the clock
    cameras: list[Camera] = field(default_factory=list)
    interval: float = 30.0
    fetch_timeout: float = 20.0
    stale_warn_after: int = 10        # warn when a camera has served no new image for this many polls
    data_dir: str = "data/feed"       # frames + log.csv are written here
    frames: FramesConfig = field(default_factory=FramesConfig)   # what to save + how long; re-read live
    videos: VideosConfig = field(default_factory=VideosConfig)   # daily review videos; re-read live
    email: EmailConfig = field(default_factory=EmailConfig)
    source: Path | None = field(default=None, repr=False)   # the file this was loaded from (not a yaml key)

    def path(self, p: str) -> Path:
        """Resolve a config path relative to the project root."""
        q = Path(p)
        return q if q.is_absolute() else ROOT / q

    def thresholds_for(self, cam: Camera) -> dict[str, float]:
        return dict(cam.thresholds) if cam.thresholds is not None else dict(self.thresholds)

    def session_for(self, cam: Camera) -> dict:
        """SessionTrigger keyword arguments for this camera."""
        hits = cam.min_hits if cam.min_hits is not None else self.min_hits
        window = cam.hit_window_minutes if cam.hit_window_minutes is not None else self.hit_window_minutes
        return {"min_hits": hits, "window_s": window * 60, "end_after_s": self.session_end_minutes * 60}

    def hours(self) -> tuple[dtime, dtime] | None:
        return parse_hours(self.active_hours) if self.active_hours else None


def parse_hours(text: str) -> tuple[dtime, dtime]:
    m = _HOURS_RE.match(text or "")
    if not m:
        raise ValueError(f"active_hours {text!r} must look like '05:00-21:00'")
    h1, m1, h2, m2 = map(int, m.groups())
    start, end = dtime(h1, m1), dtime(h2, m2)
    if start == end:
        raise ValueError(f"active_hours {text!r}: start and end are the same")
    return start, end


def in_hours(now: datetime, hours: tuple[dtime, dtime] | None) -> bool:
    if hours is None:
        return True
    start, end = hours
    t = now.time()
    return start <= t < end if start < end else (t >= start or t < end)   # second form spans midnight


def next_start(now: datetime, hours: tuple[dtime, dtime]) -> datetime:
    """The next time the active hours begin (today or tomorrow)."""
    s = now.replace(hour=hours[0].hour, minute=hours[0].minute, second=0, microsecond=0)
    return s if s > now else s + timedelta(days=1)


def _check_keys(raw: dict, cls, where: str) -> None:
    unknown = set(raw) - ({f.name for f in fields(cls)} - {"source"})   # Config.source is set by load_config
    if unknown:
        hint = ""
        if "consecutive" in unknown:
            hint = " ('consecutive' was replaced by min_hits + hit_window_minutes)"
        if unknown & {"save_frames", "interesting_conf", "keep_frames_days"}:
            hint = " (save_frames / interesting_conf / keep_frames_days were replaced by the `frames:` section)"
        raise ValueError(f"unknown keys in {where}: {sorted(unknown)}{hint}")


def parse_cameras(items) -> list[Camera]:
    cams = []
    for i, item in enumerate(items or []):
        _check_keys(item, Camera, f"cameras[{i}]")
        cam = Camera(**item)
        if not _ID_RE.match(cam.id):
            raise ValueError(f"camera id {cam.id!r} must be letters, digits, _ or -")
        cams.append(cam)
    ids = [c.id for c in cams]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate camera ids: {sorted(dupes)}")
    return cams


def parse_email(raw, where: str, classes=None) -> EmailConfig:
    """``classes``: the valid recipient list names (log_classes), so a typo can't silently mute a list."""
    raw = dict(raw or {})
    _check_keys(raw, EmailConfig, f"{where}: email")
    lists = raw.get("recipients") or {}
    if not isinstance(lists, dict):
        raise ValueError(f"{where}: email.recipients needs one list per class, e.g. "
                         "{Paraglider: [a@example.com], Hang glider: [b@example.com]}")
    lists = {c: people or [] for c, people in lists.items()}
    for c, people in lists.items():
        if classes is not None and c not in classes:
            raise ValueError(f"{where}: email.recipients has unknown class {c!r}; known: {list(classes)}")
        if not isinstance(people, list) or not all(isinstance(p, str) for p in people):
            raise ValueError(f"{where}: email.recipients.{c} must be a list of addresses, e.g. [a@example.com]")
    raw["recipients"] = lists
    return EmailConfig(**raw)


def load_email(path: str | Path) -> EmailConfig:
    """Just the email section of a config file (the monitor re-reads it before every email)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    return parse_email(raw.get("email"), str(path), raw.get("log_classes") or Config().log_classes)


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else ROOT / "config.yaml"
    raw = (yaml.safe_load(path.read_text()) or {}) if path.exists() else {}
    _check_keys(raw, Config, str(path))
    raw["cameras"] = parse_cameras(raw.get("cameras"))
    raw["email"] = parse_email(raw.get("email"), str(path), raw.get("log_classes") or Config().log_classes)
    raw["frames"] = parse_frames(raw.get("frames"), str(path))
    raw["videos"] = parse_videos(raw.get("videos"), str(path))
    cfg = Config(**raw, source=path.resolve() if path.exists() else None)
    cfg.hours()                      # validate active_hours early
    return cfg


def _keep_days(v, where: str) -> int | None:
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
        raise ValueError(f"{where}: keep_days {v!r} must be a whole number of days >= 1, or null (keep forever)")
    return v


def parse_frames(raw, where: str) -> FramesConfig:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: frames must be a section, not {raw!r}")
    _check_keys(raw, FramesConfig, f"{where}: frames")
    out = FramesConfig()
    if "near_miss_conf" in raw:
        c = raw["near_miss_conf"]
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 < c < 1:
            raise ValueError(f"{where}: frames.near_miss_conf {c!r} must be between 0 and 1")
        out.near_miss_conf = float(c)
    for kind in FRAME_KINDS:
        if kind not in raw:
            continue
        r = raw[kind] or {}
        here = f"{where}: frames.{kind}"
        if not isinstance(r, dict):
            raise ValueError(f"{here} must look like {{save: true, keep_days: 7}}")
        _check_keys(r, FrameRule, here)
        default = out.rule(kind)
        save = r.get("save", default.save)
        if not isinstance(save, bool):
            raise ValueError(f"{here}: save {save!r} must be true or false")
        setattr(out, kind, FrameRule(save, _keep_days(r.get("keep_days", default.keep_days), here)))
    return out


def parse_videos(raw, where: str) -> VideosConfig:
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: videos must look like {{enabled: true, keep_days: 14}}")
    _check_keys(raw, VideosConfig, f"{where}: videos")
    out = VideosConfig()
    if "enabled" in raw:
        if not isinstance(raw["enabled"], bool):
            raise ValueError(f"{where}: videos.enabled {raw['enabled']!r} must be true or false")
        out.enabled = raw["enabled"]
    if "keep_days" in raw:
        out.keep_days = _keep_days(raw["keep_days"], f"{where}: videos")
    return out


def load_live(path: str | Path) -> tuple[FramesConfig, VideosConfig]:
    """The frames and videos sections of a config file, read fresh (the monitor re-reads them every poll)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    return parse_frames(raw.get("frames"), str(path)), parse_videos(raw.get("videos"), str(path))


def load_frames(path: str | Path) -> FramesConfig:
    """Just the frames section of a config file, read fresh (the monitor re-reads it on every poll)."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    return parse_frames(raw.get("frames"), str(path))
