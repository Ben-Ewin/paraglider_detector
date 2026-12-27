"""Stateful session trigger that sits outside the (stateless) chain. One per camera and class."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass
class Session:
    started: float            # time of the first detection that counted toward confirming it
    confirmed: float          # time the session was confirmed (the "session started" notification)
    last_seen: float          # time of the most recent positive frame
    hits: int = 0             # positive frames during the session
    peak_conf: float = 0.0
    ended: float | None = None
    end_reason: str = ""


class SessionTrigger:
    """Turns per-frame yes/no answers into flying sessions.

    * A session **starts** once ``min_hits`` positive frames arrive within ``window_s`` seconds of each
      other (they need not be consecutive: a glider often drifts out of view for a frame or two, while a
      bird or plane almost never shows up twice within a few minutes).
    * During a session every positive frame extends it.
    * It **ends** once ``end_after_s`` seconds pass with no positive frame (see ``check``), or when
      ``close`` is called (e.g. at the end of the monitoring hours).

    Times are seconds (e.g. ``time.time()``). Only call ``update`` for frames that were actually
    evaluated; stale or failed fetches neither count as hits nor as misses. ``check`` may be called at
    any time, including when no new frame arrived, so a session still ends if the camera goes quiet.
    """

    def __init__(self, min_hits: int = 2, window_s: float = 600.0, end_after_s: float = 2700.0):
        if min_hits < 1:
            raise ValueError("min_hits must be >= 1")
        if window_s <= 0 or end_after_s <= 0:
            raise ValueError("window_s and end_after_s must be > 0")
        self.min_hits = min_hits
        self.window_s = float(window_s)
        self.end_after_s = float(end_after_s)
        self.recent: deque[tuple[float, float]] = deque()   # (time, conf) of hits not yet in a session
        self.session: Session | None = None

    @property
    def active(self) -> bool:
        return self.session is not None

    @property
    def hits(self) -> int:
        """Positive frames in the current session, or recent hits counting toward starting one."""
        return self.session.hits if self.session else len(self.recent)

    def _prune(self, t: float) -> None:
        while self.recent and t - self.recent[0][0] > self.window_s:
            self.recent.popleft()

    def update(self, t: float, detected: bool, conf: float = 0.0) -> Session | None:
        """Record one evaluated frame. Returns the new Session if this frame started one."""
        self._prune(t)
        if not detected:
            return None
        if self.session:
            self.session.last_seen = t
            self.session.hits += 1
            self.session.peak_conf = max(self.session.peak_conf, conf)
            return None
        self.recent.append((t, conf))
        if len(self.recent) < self.min_hits:
            return None
        self.session = Session(started=self.recent[0][0], confirmed=t, last_seen=t, hits=len(self.recent),
                               peak_conf=max(c for _, c in self.recent))
        self.recent.clear()
        return self.session

    def check(self, t: float) -> Session | None:
        """Call regularly. Returns the Session if it has just ended because nothing was seen for end_after_s."""
        self._prune(t)
        if self.session and t - self.session.last_seen >= self.end_after_s:
            mins = round(self.end_after_s / 60)
            return self.close(t, f"no detections for {mins} min")
        return None

    def close(self, t: float, reason: str) -> Session | None:
        """End the current session now (if any) and forget pending hits. Returns the ended Session."""
        self.recent.clear()
        s, self.session = self.session, None
        if s:
            s.ended, s.end_reason = t, reason
        return s
