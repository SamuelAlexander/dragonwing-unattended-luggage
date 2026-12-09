"""Scenario tests for the luggage logic on synthetic tracks (no board needed).

    python3 -m pytest scripts/tests -q      (or: python3 scripts/tests/test_luggage.py)
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from imsdk_meta import Box, Frame  # noqa: E402
from luggage import Config, LuggageMonitor  # noqa: E402

FPS = 30


def person(tid, x, y=0.3, h=0.5):
    return Box("person", 90, x, y, 0.12, h, track_id=tid)


def bag(tid, x, y=0.7, label="suitcase"):
    return Box(label, 70, x, y, 0.06, 0.1, track_id=tid)


def run(script, seconds, cfg=None):
    """script(t) -> list of boxes. Returns (events, monitor)."""
    m = LuggageMonitor(cfg or Config())
    events = []
    for i in range(int(seconds * FPS)):
        t = i / FPS
        events += m.update(t, Frame(int(t * 1e9), script(t)))
    return events, m


def kinds(events):
    """Event names, minus the informational owner_away / owner_back."""
    return [e["event"] for e in events if e["event"] not in ("owner_away", "owner_back")]


def lerp(a, b, t0, t1, t):
    f = min(1.0, max(0.0, (t - t0) / (t1 - t0)))
    return a + (b - a) * f


def test_abandon_alerts_after_owner_leaves():
    # Walk in carrying the bag (0-3 s), set it down at x=0.45, walk off frame (5-8 s).
    def s(t):
        px = lerp(0.05, 0.40, 0, 3, t) if t < 5 else lerp(0.40, 1.1, 5, 8, t)
        boxes = []
        if px < 1.0:
            boxes.append(person(1, px))
        bx = px + 0.05 if t < 3 else 0.45
        boxes.append(bag(10 if t < 2 else 11, bx))      # tracker ID switch mid-carry
        return boxes
    ev, _ = run(s, 25)
    k = kinds(ev)
    assert k[0] == "bag_set_down" and ev[0]["owner_rule"] == "carrier"
    assert ev[0]["owner_track"] == 1
    alert = next(e for e in ev if e["event"] == "alert")
    # away from ~6.4 s (2x height = 1.0 frame heights away) or out of frame at ~7.7 s
    assert 15 < alert["t"] < 19, alert
    assert k.count("alert") == 1


def test_owner_stays_seated_no_alert():
    def s(t):
        return [person(1, 0.40, y=0.45, h=0.35), bag(10, 0.53)]
    ev, _ = run(s, 40)
    assert "alert" not in kinds(ev)
    assert kinds(ev) == ["bag_set_down"]


def test_owner_steps_away_briefly_no_alert():
    # Owner walks 3 heights away for 6 s, then comes back: pending but no alert.
    def s(t):
        px = 0.40 if t < 5 or t > 14 else lerp(0.40, 0.95, 5, 7, t) if t < 10 \
            else lerp(0.95, 0.40, 10, 12, t)
        return [person(1, px), bag(10, 0.53)]
    ev, _ = run(s, 30)
    assert "alert" not in kinds(ev)


def test_owner_returns_with_new_id_clears_alert():
    def s(t):
        boxes = [bag(10, 0.53)]
        if t < 4:
            boxes.append(person(1, 0.40))
        elif t > 20:                                    # comes back, new tracker ID
            boxes.append(person(7, 0.45))
        return boxes
    ev, _ = run(s, 35)
    k = kinds(ev)
    assert "alert" in k
    assert k.index("cleared") > k.index("alert")
    reassigned = next(e for e in ev if e["event"] == "owner_reassigned")
    assert reassigned["owner_track"] == 7 and 25 < reassigned["t"] < 27


def test_someone_else_takes_the_bag():
    def s(t):
        boxes = []
        if t < 4:
            boxes.append(person(1, 0.40))
        if t >= 18:                                     # stranger walks up, grabs, leaves
            px = lerp(0.9, 0.48, 18, 20, t) if t < 21 else lerp(0.48, 1.1, 21, 23, t)
            if px < 1.0:
                boxes.append(person(9, px))
        bx = 0.53 if t < 21 else min(1.2, 0.53 + (t - 21) * 0.3)
        if t < 21.5 or bx < 0.95:
            boxes.append(bag(10, bx))
        return boxes
    ev, _ = run(s, 30)
    k = kinds(ev)
    assert "alert" in k
    rem = next(e for e in ev if e["event"] == "removed_by_other")
    assert rem["by_track"] == 9 and rem["was_alert"] is True


def test_partly_hidden_bag_keeps_alert():
    # Bag detected only every other second after the owner leaves.
    def s(t):
        boxes = [person(1, 0.40)] if t < 4 else []
        if t < 6 or int(t) % 2 == 0:
            boxes.append(bag(10, 0.53))
        return boxes
    ev, m = run(s, 25)
    assert kinds(ev).count("alert") == 1
    assert "bag_lost" not in kinds(ev)


def test_detector_label_flicker_is_one_bag():
    def s(t):
        lab = ["suitcase", "handbag", "backpack"][int(t * 3) % 3]
        return [person(1, 0.40), bag(10 + int(t), 0.53, label=lab)]
    ev, m = run(s, 10)
    assert len(m.bags) == 1


def test_one_object_three_labels_is_one_bag():
    # Same backpack reported as three classes in one frame (per-class NMS).
    def s(t):
        return [person(1, 0.40),
                Box("backpack", 60, 0.53, 0.70, 0.06, 0.10, track_id=9),
                Box("handbag", 55, 0.535, 0.705, 0.055, 0.095, track_id=9),
                Box("suitcase", 50, 0.528, 0.69, 0.065, 0.12, track_id=10)]
    ev, m = run(s, 6)
    assert len(m.bags) == 1
    assert kinds(ev) == ["bag_set_down"]


def test_weak_detections_keep_a_confirmed_bag_only():
    # Carried in at high confidence, then lies flat at 20%: stays a bag and alerts.
    def s(t):
        boxes = [person(1, 0.40)] if t < 4 else []
        b = bag(10, 0.53)
        b.confidence = 70 if t < 3 else 20
        return boxes + [b]
    ev, _ = run(s, 20)
    assert "alert" in kinds(ev)
    # A static object that never scores above 20% never becomes a bag.
    def s2(t):
        b = bag(10, 0.53)
        b.confidence = 20
        return [b]
    ev, m = run(s2, 20)
    assert ev == [] and not m.bags


def test_box_jitter_on_a_table_is_not_a_pickup():
    # Owner leaves; the bag's box keeps jumping in size and position (detector
    # includes part of the table, then not); nobody touches it: still one alert.
    def s(t):
        boxes = [person(1, 0.40)] if t < 4 else []
        if int(t * 3) % 2:
            boxes.append(Box("handbag", 50, 0.50, 0.66, 0.14, 0.22, track_id=10))
        else:
            boxes.append(bag(10, 0.53))
        return boxes
    ev, _ = run(s, 25)
    assert kinds(ev) == ["bag_set_down", "alert"], kinds(ev)


def test_two_boxes_on_one_bag_stay_one_bag():
    # Two boxes that overlap too little to merge per frame (bag, bag + table edge),
    # each with its own tracker ID: still one bag, one alert.
    def s(t):
        boxes = [person(1, 0.40)] if t < 4 else []
        boxes.append(Box("handbag", 60, 0.53, 0.70, 0.06, 0.10, track_id=10))
        if t > 6:
            boxes.append(Box("suitcase", 45, 0.50, 0.69, 0.16, 0.12, track_id=11))
        return boxes
    ev, m = run(s, 25)
    assert kinds(ev) == ["bag_set_down", "alert"], kinds(ev)
    assert len(m.bags) == 1


def test_tracker_id_jumping_to_another_object_is_ignored():
    # Crowd: after the owner leaves, the tracker hands the bag's ID to a passer-by's
    # handbag at the bottom of the frame. The set-down bag stays on its spot.
    def s(t):
        boxes = [bag(10, 0.53)]
        if t < 4:
            boxes.append(person(1, 0.40))
        if 8 <= t < 9:                                  # passer-by, carried bag, same ID 10
            boxes.append(person(5, 0.80, y=0.45, h=0.5))
            boxes[0] = Box("handbag", 40, 0.82, 0.80, 0.06, 0.1, track_id=10)
        return boxes
    ev, m = run(s, 20)
    assert kinds(ev) == ["bag_set_down", "alert"], kinds(ev)
    assert abs(m.bags[1].anchor.cx - 0.56) < 0.01


def test_someone_standing_with_the_bag_holds_the_countdown():
    # Owner leaves at 4 s. A stranger (weakly detected, 30%) stands next to the bag
    # twice, never long enough to take it over; the countdown holds meanwhile.
    def s(t):
        boxes = [bag(10, 0.53)]
        if t < 4:
            boxes.append(person(1, 0.40))
        if 6 <= t < 9.5 or 10.5 <= t < 14:
            p = person(7, 0.45)
            p.confidence = 30
            boxes.append(p)
        return boxes
    ev, _ = run(s, 30)
    alert = next(e for e in ev if e["event"] == "alert")
    assert "owner_reassigned" not in kinds(ev)
    assert alert["t"] > 19, alert            # ~4 + 10 s + 6.5 s held


def test_one_sighting_after_a_gap_is_not_standing_still():
    # A carried bag disappears for 2.5 s, then shows up once somewhere else: not set down.
    def s(t):
        if t < 2:
            return [person(1, 0.2 + 0.1 * t), bag(10, 0.25 + 0.1 * t)]
        if t < 4.5:
            return [person(1, 0.9)]
        return [person(1, 0.9), bag(10, 0.90)] if t < 4.55 else [person(1, 0.9)]
    ev, _ = run(s, 6)
    assert ev == [], ev


def test_zone_ignores_bags_outside_it():
    # Same abandonment as the first test, but the zone covers only the right half.
    def s(t):
        boxes = [bag(10, 0.30)]
        if t < 4:
            boxes.append(person(1, 0.20))
        return boxes
    ev, m = run(s, 25, Config(zone=[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]))
    assert ev == [] and not m.bags
    ev, _ = run(s, 25, Config(zone=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]))
    assert "alert" in kinds(ev)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
