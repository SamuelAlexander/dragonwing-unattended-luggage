"""Tests for the reusable pieces in analytics.py: dwell timers, zones, tripwire lines.

    python3 -m pytest scripts/tests -q      (or: python3 scripts/tests/test_analytics.py)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from analytics import DwellTimer, Line, Zone  # noqa: E402
from imsdk_meta import Box  # noqa: E402


def person(tid, x, y=0.3, h=0.4):
    """A person whose feet (bottom centre) are at (x + 0.05, y + h)."""
    return Box("person", 90, x, y, 0.1, h, track_id=tid)


def test_dwell_timer_rides_out_short_gaps():
    timer = DwellTimer(grace_s=1.0)
    for t in (0.0, 1.0, 2.0):
        timer.update(t, True)
    assert timer.update(2.5, False) == 2.5       # a short dropout keeps the clock running
    assert timer.update(3.0, True) == 3.0
    assert timer.update(4.5, False) == 0.0       # 1.5 s gone: longer than the grace, reset
    assert timer.update(5.0, True) == 0.0        # and it starts again from here


def test_zone_times_each_track_inside():
    queue = Zone("queue", [(0, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)])   # lower-left quarter
    for t in (0.0, 1.0, 2.0, 3.0):
        inside = queue.update(t, [person(1, 0.1), person(2, 0.7)])  # feet (0.15, 0.7), (0.75, 0.7)
    assert inside == {1: 3.0}


def test_zone_forgets_a_track_that_left():
    queue = Zone("queue", [(0, 0.5), (0.5, 0.5), (0.5, 1), (0, 1)], grace_s=1.0)
    queue.update(0.0, [person(1, 0.1)])
    queue.update(1.0, [person(1, 0.1)])
    queue.update(3.0, [person(1, 0.7)])                  # walked out of the zone
    assert queue.update(4.0, [person(1, 0.1)]) == {1: 0.0}   # back in: a new visit


def test_line_counts_each_crossing_once():
    door = Line("door", (0.5, 0.0), (0.5, 1.0))          # vertical line down the middle
    for x in (0.2, 0.3, 0.25, 0.3):                      # milling about on the left: no count
        door.update([person(7, x)])
    assert door.counts == {"in": 0, "out": 0}
    door.update([person(7, 0.6)])                        # left to right
    assert door.counts == {"in": 0, "out": 1}
    door.update([person(7, 0.7)])
    door.update([person(7, 0.2)])                        # and back
    assert door.counts == {"in": 1, "out": 1}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
