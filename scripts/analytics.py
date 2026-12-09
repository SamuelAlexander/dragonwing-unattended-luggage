"""Reusable video-analytics primitives on top of tracked boxes.

Nothing here knows about luggage. The unattended-luggage monitor is built from these,
and so can queue length, occupancy or passenger counting: zones, dwell timers with a
grace period, line crossings, and per-track history with a static test.

All times are video time in seconds (from buffer timestamps), so a file processed at
170 FPS behaves exactly like the same scene live at 30 FPS. All coordinates are
normalized to the frame (0-1), as IMSDK delivers them; pass `aspect` (width/height)
wherever a real distance matters.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from imsdk_meta import Box


# --------------------------------------------------------------------------- geometry
def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = ix * iy
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def overlap_of(a: Box, b: Box) -> float:
    """Fraction of a's area that lies inside b."""
    ix = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    iy = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    area = a.w * a.h
    return ix * iy / area if area > 0 else 0.0


def foot(b: Box) -> tuple[float, float]:
    """Bottom-centre: where a person stands or a bag rests."""
    return b.cx, b.bottom


def dist(p: tuple[float, float], q: tuple[float, float], aspect: float = 16 / 9) -> float:
    """Distance in frame-height units (x is scaled by the aspect ratio)."""
    return math.hypot((p[0] - q[0]) * aspect, p[1] - q[1])


def point_in_polygon(pt: tuple[float, float], poly: list[tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


# --------------------------------------------------------------------------- history
@dataclass
class Sample:
    t: float
    box: Box


class History:
    """Recent positions of one object, for static / moving tests."""

    def __init__(self, window_s: float = 3.0):
        self.window_s = window_s
        self.samples: deque[Sample] = deque()

    def add(self, t: float, box: Box) -> None:
        self.samples.append(Sample(t, box))
        while self.samples and t - self.samples[0].t > self.window_s:
            self.samples.popleft()

    @property
    def last(self) -> Box | None:
        return self.samples[-1].box if self.samples else None

    def span(self) -> float:
        return self.samples[-1].t - self.samples[0].t if len(self.samples) > 1 else 0.0

    def is_static(self, over_s: float, tol: float, aspect: float = 16 / 9,
                  inlier_frac: float = 0.8) -> bool:
        """True if, over the last `over_s` seconds, at least `inlier_frac` of the box
        centres sit within `tol` x the box size of their median. Median and inlier
        fraction make it robust to detector jitter (a box that briefly grows to take in
        the table under the bag must not count as movement)."""
        if not self.samples or self.span() < over_s * 0.9:
            return False
        now = self.samples[-1].t
        recent = [s for s in self.samples if now - s.t <= over_s]
        # The evidence itself must span the time: one detection after a long gap (a bag
        # carried out of view, then seen once elsewhere) says nothing about standing still.
        if len(recent) < 3 or now - recent[0].t < over_s * 0.75:
            return False
        win = [s.box for s in recent]
        mx = sorted(b.cx for b in win)[len(win) // 2]
        my = sorted(b.cy for b in win)[len(win) // 2]
        size = sorted(max(b.w * aspect, b.h) for b in win)[len(win) // 2]
        def near(b):
            return dist((b.cx, b.cy), (mx, my), aspect) <= tol * size
        # ...and the latest box must be where it stands (it becomes the resting spot)
        return near(win[-1]) and sum(map(near, win)) >= inlier_frac * len(win)


# --------------------------------------------------------------------------- timers
class DwellTimer:
    """Time a condition has held, tolerating short dropouts.

    `update(t, cond)` each frame. The timer starts the first time `cond` is true and
    keeps running through gaps shorter than `grace_s` (a missed detection, someone
    briefly blocking the view); a gap longer than that resets it.
    """

    def __init__(self, grace_s: float = 1.0):
        self.grace_s = grace_s
        self.start: float | None = None
        self.last_true: float | None = None

    def update(self, t: float, cond: bool) -> float:
        if cond:
            if self.start is None or (self.last_true is not None
                                      and t - self.last_true > self.grace_s):
                self.start = t
            self.last_true = t
        elif self.last_true is not None and t - self.last_true > self.grace_s:
            self.start = None
            self.last_true = None
        return self.elapsed(t)

    def elapsed(self, t: float) -> float:
        return t - self.start if self.start is not None else 0.0

    def reset(self) -> None:
        self.start = self.last_true = None


# --------------------------------------------------------------------------- zones
@dataclass
class Zone:
    """Polygon region with per-track dwell times (occupancy, queue, loitering)."""

    name: str
    polygon: list[tuple[float, float]]
    grace_s: float = 1.0
    timers: dict[int, DwellTimer] = field(default_factory=dict)

    def update(self, t: float, boxes: list[Box]) -> dict[int, float]:
        """Returns {track_id: seconds inside} for tracks currently inside."""
        seen = {}
        for b in boxes:
            if b.track_id is None:
                continue
            inside = point_in_polygon(foot(b), self.polygon)
            timer = self.timers.setdefault(b.track_id, DwellTimer(self.grace_s))
            d = timer.update(t, inside)
            if inside:
                seen[b.track_id] = d
        for tid in list(self.timers):
            if tid not in seen:
                self.timers[tid].update(t, False)
                if self.timers[tid].start is None:
                    del self.timers[tid]
        return seen


@dataclass
class Line:
    """Tripwire: counts tracks whose foot point crosses from one side to the other."""

    name: str
    a: tuple[float, float]
    b: tuple[float, float]
    counts: dict[str, int] = field(default_factory=lambda: {"in": 0, "out": 0})
    _side: dict[int, float] = field(default_factory=dict)

    def _s(self, p: tuple[float, float]) -> float:
        (x1, y1), (x2, y2) = self.a, self.b
        return (x2 - x1) * (p[1] - y1) - (y2 - y1) * (p[0] - x1)

    def update(self, boxes: list[Box]) -> list[tuple[int, str]]:
        crossed = []
        for b in boxes:
            if b.track_id is None:
                continue
            s = self._s(foot(b))
            prev = self._side.get(b.track_id)
            if prev is not None and prev * s < 0:
                d = "in" if s > 0 else "out"
                self.counts[d] += 1
                crossed.append((b.track_id, d))
            if s != 0:
                self._side[b.track_id] = s
        return crossed
