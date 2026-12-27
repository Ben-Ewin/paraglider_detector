"""What happens when a camera's session starts or ends: always logged, and emailed if `email.enabled`.

The SMTP password is never stored in config.yaml: it is read from the environment variable named by
`email.password_env` (default PARAGLIDER_SMTP_PASSWORD). For Gmail use an App Password
(Google account -> Security -> 2-Step Verification -> App passwords), not your normal password.
"""
from __future__ import annotations

import io
import logging
import os
import re
import smtplib
import ssl
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from typing import Any

from .config import Camera, Config, EmailConfig, load_email
from .trigger import Session

log = logging.getLogger("paraglider_detector")


@dataclass
class SessionEvent:
    kind: str                       # "start" | "end"
    camera: Camera
    session: Session
    cls: str                        # the class this session is for, e.g. "Paraglider": picks the recipient list
    image: Any = None               # start only: PIL image of the frame that confirmed the session
    detections: list[dict] = field(default_factory=list)   # start only: this class's boxes above threshold in that frame
    frame: str = ""                 # start only: saved frame path (relative to data_dir), if saved


def _hm(t: float | None) -> str:
    return datetime.fromtimestamp(t).strftime("%H:%M") if t else "?"


def subject(ev: SessionEvent) -> str:
    cam = ev.camera.name or ev.camera.id
    if ev.kind == "start":
        return f"{ev.cls}s spotted at {cam} ({_hm(ev.session.confirmed)})"
    return f"{ev.cls} session over at {cam} ({_hm(ev.session.started)}-{_hm(ev.session.last_seen)})"


def body(ev: SessionEvent) -> str:
    s, cam = ev.session, ev.camera
    if ev.kind == "start":
        lines = [f"{ev.cls}s detected on the {cam.name or cam.id} camera.",
                 "",
                 f"First seen:       {_hm(s.started)}",
                 f"Confirmed:        {_hm(s.confirmed)} ({s.hits} frames with detections)",
                 f"Best confidence:  {s.peak_conf:.2f}"]
        if ev.detections:
            lines.append("In this frame:    " + ", ".join(f"{d['cls']} {d['conf']:.2f}" for d in ev.detections))
    else:
        mins = max(0, round((s.last_seen - s.started) / 60))
        lines = [f"The {ev.cls.lower()} session on the {cam.name or cam.id} camera is over: {s.end_reason}.",
                 "",
                 f"First seen:       {_hm(s.started)}",
                 f"Last seen:        {_hm(s.last_seen)} (about {mins} min)",
                 f"Frames with detections: {s.hits}",
                 f"Best confidence:  {s.peak_conf:.2f}"]
    if cam.url:
        lines += ["", f"Live camera: {cam.url}"]
    if ev.frame:
        lines.append(f"Saved frame: {ev.frame}")
    return "\n".join(lines) + "\n"


def annotated_jpeg(image, detections: list[dict]) -> bytes:
    """The frame with a red box around each detection, as JPEG bytes."""
    from PIL import ImageDraw
    img = image.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    w = max(2, img.width // 600)
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        pad = max(8, img.width // 150)
        d.rectangle([x1 - pad, y1 - pad, x2 + pad, y2 + pad], outline=(255, 0, 0), width=w)
        d.text((x1 - pad, y2 + pad + 2), f"{det['cls']} {det['conf']:.2f}", fill=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def build_message(ev: SessionEvent, email: EmailConfig) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject(ev)
    msg["From"] = email.sender or email.username
    msg["To"] = ", ".join(email.recipients[ev.cls])
    msg.set_content(body(ev))
    if ev.kind == "start" and email.attach_frame and ev.image is not None:
        name = f"{ev.camera.id}_{datetime.fromtimestamp(ev.session.confirmed):%Y%m%d_%H%M}.jpg"
        msg.add_attachment(annotated_jpeg(ev.image, ev.detections), maintype="image", subtype="jpeg",
                           filename=name)
    return msg


def describe_recipients(email: EmailConfig) -> str:
    return "; ".join(f"{c}: {', '.join(p) or 'nobody'}" for c, p in email.recipients.items()) or "nobody"


def check_email_config(email: EmailConfig) -> None:
    """Raise ValueError if email is enabled but can't work. Called at monitor start-up."""
    if not email.enabled:
        return
    missing = [k for k in ("smtp_host", "username") if not getattr(email, k)]
    if not any(email.recipients.values()):
        missing.append("recipients")
    if missing:
        raise ValueError(f"email is enabled but {missing} not set in config.yaml")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", email.password_env or ""):
        raise ValueError("email.password_env must be the NAME of an environment variable (e.g. "
                         "PARAGLIDER_SMTP_PASSWORD), not the password itself. Put the password in that "
                         "variable instead:  export PARAGLIDER_SMTP_PASSWORD='...'")
    if not os.environ.get(email.password_env):
        raise ValueError(f"email is enabled but the environment variable {email.password_env} "
                         f"(the SMTP password) is not set")


def send(msg: EmailMessage, email: EmailConfig, smtp_factory=None) -> None:
    password = os.environ.get(email.password_env, "")
    ctx = ssl.create_default_context()
    if smtp_factory is None:
        smtp_factory = smtplib.SMTP_SSL if email.smtp_port == 465 else smtplib.SMTP
    kwargs = {"context": ctx} if smtp_factory is smtplib.SMTP_SSL else {}
    with smtp_factory(email.smtp_host, email.smtp_port, timeout=30, **kwargs) as s:
        if smtp_factory is smtplib.SMTP:
            s.starttls(context=ctx)
        s.login(email.username, password)
        s.send_message(msg)


class Notifier:
    """Default notify callback for the monitor: log every event, email it if configured.

    The email section of config.yaml is re-read before every event, so recipients (or anything else
    under `email:`) can be changed while the monitor runs. If the edited section is broken, the last
    good settings are kept and a warning is logged.
    """

    def __init__(self, cfg: Config, smtp_factory=None):
        self.email = cfg.email
        self.source = cfg.source
        self.smtp_factory = smtp_factory

    def reload(self) -> EmailConfig:
        if self.source is None:
            return self.email
        try:
            email = load_email(self.source)
            check_email_config(email)
        except Exception as e:                      # bad yaml mid-edit, missing env var, ...
            log.warning("email settings in %s not reloaded (%s); keeping the previous ones", self.source, e)
            return self.email
        if email != self.email:
            log.info("email settings reloaded: %s -> %s", "on" if email.enabled else "off",
                     describe_recipients(email))
        self.email = email
        return email

    def __call__(self, ev: SessionEvent) -> None:
        log.warning("SESSION %s [%s] %s", ev.kind.upper(), ev.camera.id, subject(ev))
        email = self.reload()
        if not email.enabled:
            return
        people = email.recipients.get(ev.cls)
        if not people:
            log.info("[%s] nobody on the %s email list: not emailed", ev.camera.id, ev.cls)
            return
        send(build_message(ev, email), email, self.smtp_factory)
        log.info("[%s] emailed %s", ev.camera.id, ", ".join(people))
