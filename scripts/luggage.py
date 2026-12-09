"""Unattended-luggage logic: bag identity, ownership, separation and alert lifecycle.

Feed it one frame of tracked boxes at a time (`LuggageMonitor.update`). It returns
events and rewrites the boxes' labels/colours for the overlay.

Per bag, the lifecycle is:

    moving --(static for static_s)--> attended --(owner away)--> unattended
       ^                                 ^                            |
       |                                 +--(owner back / adopted)----+--(away for
       |                                                              |  alert_after_s)
       +--(picked up: owner -> picked_up_by_owner,                    v
           anyone else -> removed_by_other)  <------------------  ALERT

* Confidence has two levels: a bag starts only from a confident detection, then weak
  detections at its spot keep it (a backpack lying flat on the floor scores far lower
  than the same backpack in a hand).
* Bags get their own identity on top of the tracker's: bag tracks fragment (one carried
  handbag took 12 tracker IDs in Qualcomm's sample clip), so a detection near a known
  bag is the same bag even under a new tracker ID.
* Owner = the person who carried the bag in (most frames overlapping it while it moved);
  if nobody was seen carrying it, the nearest person when it came to rest.
* Away = owner's feet farther than `away_factor` x their own height from the bag, or the
  owner unseen for `person_lost_s` (left the frame). Coming back needs `back_factor`
  (hysteresis, so a person standing on the boundary doesn't flicker).
* The tracker has no re-identification, so an owner who leaves the frame comes back with
  a new ID. Anyone who stays within `attend_factor` heights of an unattended bag for
  `adopt_after_s` becomes its owner (event `owner_reassigned`) and the alert clears.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from analytics import History, DwellTimer, dist, foot, iou, overlap_of, point_in_polygon
from imsdk_meta import Box, Frame

PEOPLE = {"person"}
BAGS = {"backpack", "handbag", "suitcase"}

# Overlay colours, 0xRRGGBBAA
C_PERSON = 0x8FA3B8FF
C_OWNER = 0x3FA9F5FF
C_BAG_OK = 0x7ED957FF
C_PENDING = 0xFFB000FF
C_ALERT = 0xFF3B30FF


@dataclass
class Config:
    alert_after_s: float = 10.0   # owner away this long -> ALERT
    away_factor: float = 2.0      # away beyond this many owner-heights from the bag
    back_factor: float = 1.5      # back within this many (hysteresis)
    static_s: float = 2.0         # bag must hold still this long to count as set down
    static_tol: float = 0.15      # allowed centre wobble, fraction of bag size
    move_hold_s: float = 0.5      # picked up = off its spot, touched, for this long
    touch_window_s: float = 1.0   # "touched" = a person overlapped it within this window
    person_lost_s: float = 1.0    # owner unseen this long = left the frame
    bag_missing_s: float = 1.5    # bag gone this long right after a person touched it = taken
    bag_forget_s: float = 20.0    # bag unseen this long otherwise = lost (occlusion budget)
    adopt_after_s: float = 5.0    # someone staying next to an unattended bag takes it over
    attend_factor: float = 1.0    # "next to the bag", in person heights
    carry_overlap: float = 0.3    # bag area inside a person box to count as carried/touched
    match_dist: float = 0.75      # re-match a detection to a known bag within this many bag sizes
    jump_sizes: float = 1.5       # a tracker-ID match farther than this from where the bag
    carry_speed: float = 4.0      # could be (its spot, or last box + this many sizes/s while
                                  # carried) is another object that inherited the ID
    min_carry_frames: int = 5     # carrier needs this many overlapping frames to be owner
    person_min_conf: float = 40.0 # people below this confidence cannot carry or own a bag...
    person_near_conf: float = 25.0  # ...but still count as someone standing with one (in a
                                  # crowd, a family beside its pushchair scores 25-35%)
    bag_confirm_conf: float = 25.0  # a new bag needs one detection this confident...
    bag_keep_conf: float = 12.0   # ...after that, weaker detections at its spot keep it
    aspect: float = 16 / 9        # frame width / height
    zone: list | None = None      # watch only bags whose resting point is inside this polygon
                                  # [(x, y), ...] in frame fractions; None = whole frame


@dataclass
class Bag:
    id: int
    first_seen: float
    hist: History
    labels: Counter = field(default_factory=Counter)
    tids: set = field(default_factory=set)
    last_seen: float = 0.0
    box: Box | None = None
    state: str = "moving"
    anchor: Box | None = None          # where it was set down
    static_since: float | None = None
    owner: int | None = None
    owner_last_seen: float | None = None
    owner_away: bool = False
    away_since: float | None = None
    alerted: bool = False
    carriers: Counter = field(default_factory=Counter)
    toucher: int | None = None         # last person overlapping the bag
    touched_at: float = -1e9
    move_since: float | None = None   # when it started looking picked up
    adopt: dict = field(default_factory=dict)

    @property
    def cls(self) -> str:
        return self.labels.most_common(1)[0][0] if self.labels else "bag"

    def size(self, aspect: float) -> float:
        return max(self.box.w * aspect, self.box.h)


class LuggageMonitor:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.bags: dict[int, Bag] = {}
        self.next_id = 1
        self.person_seen: dict[int, float] = {}
        self.person_first: dict[int, float] = {}
        self.person_box: dict[int, Box] = {}
        self._last: tuple = (0.0, {}, {})
        self._nearby: dict[int, Box] = {}  # people >= person_near_conf, this frame
        self._dt = 0.0                     # time since the previous frame

    # ------------------------------------------------------------------ helpers
    def _event(self, kind: str, t: float, bag: Bag, **extra) -> dict:
        e = {"event": kind, "t": round(t, 3), "bag_id": bag.id, "bag_class": bag.cls,
             "owner_track": bag.owner,
             "bag_box": [round(v, 4) for v in (bag.box.x, bag.box.y, bag.box.w, bag.box.h)]}
        if bag.away_since is not None:
            e["away_s"] = round(t - bag.away_since, 2)
        e.update(extra)
        return e

    @staticmethod
    def _merge_classes(dets: list[Box]) -> list[Box]:
        """One object, several bag labels: YOLOX often reports the same backpack as
        backpack, handbag and suitcase at once (its NMS works per class). Keep the most
        confident box of any overlapping group."""
        kept: list[Box] = []
        for d in sorted(dets, key=lambda d: -d.confidence):
            if all(iou(d, k) < 0.4 and overlap_of(d, k) < 0.7 and overlap_of(k, d) < 0.7
                   for k in kept):
                kept.append(d)
        return kept

    def _match_bags(self, t: float, dets: list[Box]) -> dict[int, Box]:
        """Assign bag detections to Bag objects: tracker ID first, then position."""
        c = self.cfg
        matched: dict[int, Box] = {}
        rest = []
        by_tid: dict[int, list[int]] = {}
        for bid, b in self.bags.items():           # oldest first
            for tid in b.tids:
                by_tid.setdefault(tid, []).append(bid)
        for d in dets:
            bid = next((b for b in by_tid.get(d.track_id, ())
                        if b not in matched and self._could_be(t, self.bags[b], d)), None)
            if bid is not None:
                matched[bid] = d
            else:
                rest.append(d)
        for d in sorted(rest, key=lambda d: -d.confidence):
            best, best_d = None, None
            for bid, b in self.bags.items():
                if bid in matched or t - b.last_seen > c.bag_forget_s:
                    continue
                dd = dist((d.cx, d.cy), (b.box.cx, b.box.cy), c.aspect) / b.size(c.aspect)
                if dd < c.match_dist and (best_d is None or dd < best_d):
                    best, best_d = bid, dd
            if best is None:
                # Two-level confidence (the idea ByteTrack uses for tracks): only a
                # confident detection starts a bag; once it exists, weak detections
                # at its spot keep it alive (a backpack lying flat scores low).
                if d.confidence < c.bag_confirm_conf:
                    continue
                best = self.next_id
                self.next_id += 1
                self.bags[best] = Bag(best, t, History(max(3.0, c.static_s * 1.5)))
            matched[best] = d
            if d.track_id is not None:
                self.bags[best].tids.add(d.track_id)
        return matched

    def _could_be(self, t: float, bag: Bag, d: Box) -> bool:
        """Could detection d physically be this bag? A tracker ID alone is no proof: in
        a crowd the tracker hands an ID to another object, even across the frame and of
        another class (ABODA video 11). A set-down bag stays on its spot unless it is
        being lifted, and then it moves a little from frame to frame; a carried bag
        moves at walking pace."""
        c = self.cfg
        if bag.box is None:
            return True
        size = bag.size(c.aspect)
        dt = max(0.0, t - bag.last_seen)
        step = dist((d.cx, d.cy), (bag.box.cx, bag.box.cy), c.aspect) / size
        if bag.state == "moving":
            return step <= c.jump_sizes + c.carry_speed * dt
        home = dist((d.cx, d.cy), (bag.anchor.cx, bag.anchor.cy), c.aspect) / size
        return home <= c.jump_sizes or (dt <= 0.2 and step <= c.jump_sizes)

    def _dedupe_bags(self, t: float, matched: dict[int, Box]) -> None:
        """Two bag objects on one physical bag: two unmerged boxes once created a second
        one, or a stale object keeps winning detections by tracker ID while the real
        set-down bag goes unseen. Fold them together; a set-down bag outranks a moving
        one (it holds the owner and the timer), otherwise the older one wins."""
        c = self.cfg
        bags = [b for b in self.bags.values() if b.box is not None
                and t - b.last_seen <= c.bag_forget_s]
        for i, a in enumerate(bags):
            for b in bags[i + 1:]:
                if a.id not in self.bags or b.id not in self.bags:
                    continue
                if min(t - a.last_seen, t - b.last_seen) > 0.5:
                    continue                      # neither is in view right now
                ab = a.anchor if a.anchor is not None and a.id not in matched else a.box
                bb = b.anchor if b.anchor is not None and b.id not in matched else b.box
                small, big = (ab, bb) if ab.w * ab.h < bb.w * bb.h else (bb, ab)
                if iou(ab, bb) < 0.3 and overlap_of(small, big) < 0.6:
                    continue
                a_down, b_down = a.state != "moving", b.state != "moving"
                if a_down != b_down:
                    keep, drop = (a, b) if a_down else (b, a)
                else:
                    keep, drop = (a, b) if a.first_seen <= b.first_seen else (b, a)
                keep.tids |= drop.tids
                keep.labels.update(drop.labels)
                keep.carriers.update(drop.carriers)
                if drop.touched_at > keep.touched_at:
                    keep.toucher, keep.touched_at = drop.toucher, drop.touched_at
                if drop.id in matched and keep.id not in matched:
                    matched[keep.id] = matched[drop.id]
                matched.pop(drop.id, None)
                del self.bags[drop.id]

    def _nearest_person(self, bag: Bag, persons: dict[int, Box], within: float):
        best, best_r = None, None
        for pid, p in persons.items():
            r = dist(foot(p), foot(bag.box), self.cfg.aspect) / max(p.h, 1e-3)
            if r <= within and (best_r is None or r < best_r):
                best, best_r = pid, r
        return best

    # ------------------------------------------------------------------ main step
    def update(self, t: float, frame: Frame) -> list[dict]:
        c = self.cfg
        events: list[dict] = []
        self._nearby = {b.track_id: b for b in frame.boxes
                        if b.label in PEOPLE and b.track_id is not None
                        and b.confidence >= c.person_near_conf}
        persons = {pid: b for pid, b in self._nearby.items()
                   if b.confidence >= c.person_min_conf}
        self._dt = max(0.0, t - self._last[0]) if self._last[0] else 0.0
        for pid, p in persons.items():
            self.person_seen[pid] = t
            self.person_first.setdefault(pid, t)
            self.person_box[pid] = p
        dets = self._merge_classes([b for b in frame.boxes if b.label in BAGS
                                    and b.confidence >= c.bag_keep_conf
                                    and (c.zone is None or point_in_polygon(foot(b), c.zone))])
        matched = self._match_bags(t, dets)
        self._dedupe_bags(t, matched)

        for bid, bag in list(self.bags.items()):
            d = matched.get(bid)
            if d is not None:
                bag.box, bag.last_seen = d, t
                bag.labels[d.label] += 1
                bag.hist.add(t, d)
                # who is touching / carrying it right now
                toucher = max(persons, default=None,
                              key=lambda p: overlap_of(d, persons[p]))
                if toucher is not None and overlap_of(d, persons[toucher]) >= c.carry_overlap:
                    bag.toucher, bag.touched_at = toucher, t
                    if bag.state == "moving":
                        bag.carriers[toucher] += 1

            if bag.state == "moving":
                events += self._step_moving(t, bag, persons, seen=d is not None)
            else:
                events += self._step_down(t, bag, persons, seen=d is not None)

        self._last = (t, dict(persons), dict(matched))
        self._relabel(t, frame, matched, persons)
        return events

    def _step_moving(self, t, bag, persons, seen) -> list[dict]:
        c = self.cfg
        if not seen:
            if t - bag.last_seen > c.bag_forget_s:
                del self.bags[bag.id]
            return []
        if not bag.hist.is_static(c.static_s, c.static_tol, c.aspect):
            return []
        # Set down: decide the owner.
        bag.state, bag.anchor, bag.static_since = "attended", bag.box, t
        carrier = None
        if bag.carriers:
            pid, n = bag.carriers.most_common(1)[0]
            if n >= c.min_carry_frames:
                carrier = pid
        bag.owner = carrier if carrier is not None else \
            self._nearest_person(bag, persons, c.away_factor)
        bag.owner_last_seen = self.person_seen.get(bag.owner) if bag.owner is not None else None
        how = "carrier" if carrier is not None else ("nearest" if bag.owner is not None else "none")
        bag.owner_away = False
        bag.away_since = None
        return [self._event("bag_set_down", t, bag, owner_rule=how)]

    def _step_down(self, t, bag, persons, seen) -> list[dict]:
        c = self.cfg
        ev: list[dict] = []
        # A set-down bag cannot move by itself. Picked up = its box has left the spot
        # where it was set down, someone is touching it, and both hold for
        # move_hold_s. Movement with nobody touching it is detector jitter (a box that
        # grows to include the table, then shrinks again) and is ignored.
        a = bag.anchor
        off_spot = seen and iou(bag.box, a) < 0.3 and not (
            a.x - a.w / 2 <= bag.box.cx <= a.x + a.w * 1.5
            and a.y - a.h / 2 <= bag.box.cy <= a.y + a.h * 1.5)
        touched = t - bag.touched_at <= c.touch_window_s
        if off_spot and touched:
            bag.move_since = bag.move_since if bag.move_since is not None else t
        elif seen:
            bag.move_since = None
        moved = bag.move_since is not None and t - bag.move_since >= c.move_hold_s
        gone = (not seen and t - bag.last_seen > c.bag_missing_s
                and bag.touched_at >= bag.last_seen - 0.5)
        if moved or gone:
            # Picked up. By whom: whoever touched it last.
            who = bag.toucher if t - bag.touched_at < c.bag_missing_s + 0.5 else None
            if who is not None and who == bag.owner:
                ev.append(self._event("picked_up_by_owner", t, bag, by_track=who))
            else:
                ev.append(self._event("removed_by_other", t, bag, by_track=who,
                                      was_alert=bag.alerted))
            bag.state, bag.anchor, bag.alerted, bag.move_since = "moving", None, False, None
            bag.owner, bag.away_since, bag.owner_away = None, None, False
            bag.carriers = Counter({who: c.min_carry_frames} if who is not None else {})
            bag.adopt.clear()
            if gone:
                del self.bags[bag.id]
            return ev
        if not seen and t - bag.last_seen > c.bag_forget_s:
            ev.append(self._event("bag_lost", t, bag))
            del self.bags[bag.id]
            return ev

        # --- separation test (a weak detection of the owner still places them)
        owner_box = self._nearby.get(bag.owner) if bag.owner is not None else None
        if owner_box is not None:
            bag.owner_last_seen = t
            r = dist(foot(owner_box), foot(bag.box), c.aspect) / max(owner_box.h, 1e-3)
            away = r > (c.back_factor if bag.owner_away else c.away_factor)
            left_at = t
        elif bag.owner is not None and t - (bag.owner_last_seen or t) <= c.person_lost_s:
            away, left_at = bag.owner_away, t      # brief dropout: keep previous state
        else:
            away = True                            # out of frame, or nobody owns it
            left_at = bag.owner_last_seen if bag.owner_last_seen is not None else bag.static_since

        if away and not bag.owner_away:
            bag.away_since = min(left_at, t)
            ev.append(self._event("owner_away", t, bag))
        if not away and bag.owner_away:
            if bag.alerted:
                ev.append(self._event("cleared", t, bag, reason="owner_returned"))
            else:
                ev.append(self._event("owner_back", t, bag))
            bag.away_since, bag.alerted = None, False
        bag.owner_away = away

        # --- someone else with an unattended bag: the countdown holds while they are
        # next to it, and whoever stays adopt_after_s takes it over
        if away:
            with_bag = False
            for pid, p in self._nearby.items():
                if pid == bag.owner:
                    continue
                near = dist(foot(p), foot(bag.box), c.aspect) / max(p.h, 1e-3) <= c.attend_factor
                with_bag |= near
                timer = bag.adopt.setdefault(pid, DwellTimer(0.5))
                if timer.update(t, near) >= c.adopt_after_s:
                    prev = bag.owner
                    if bag.alerted:
                        ev.append(self._event("cleared", t, bag, reason="attended",
                                              by_track=pid))
                    bag.owner, bag.owner_last_seen = pid, t
                    ev.append(self._event("owner_reassigned", t, bag, previous_owner=prev))
                    bag.owner_away, bag.away_since, bag.alerted = False, None, False
                    bag.adopt.clear()
                    away = False
                    break
            for pid in [p for p in bag.adopt if p not in self._nearby]:
                bag.adopt[pid].update(t, False)
            if away and with_bag and not bag.alerted:
                bag.away_since = min(t, bag.away_since + self._dt)
        else:
            bag.adopt.clear()

        # --- state
        if not away:
            bag.state = "attended"
        elif bag.alerted or t - bag.away_since >= c.alert_after_s:
            if not bag.alerted:
                bag.alerted = True
                ev.append(self._event("alert", t, bag))
            bag.state = "alert"
        else:
            bag.state = "unattended"
        return ev

    # ------------------------------------------------------------------ overlay
    def _relabel(self, t, frame: Frame, matched: dict[int, Box], persons) -> None:
        owners = {b.owner for b in self.bags.values() if b.owner is not None}
        out = []
        for p in persons.values():
            p.color = C_OWNER if p.track_id in owners else C_PERSON
            p.label = "owner" if p.track_id in owners else "person"
            out.append(p)
        for bid, bag in self.bags.items():
            box = matched.get(bid)
            if box is None:
                # Keep a set-down bag on screen while it is hidden (occlusion).
                if bag.state in ("moving", "attended"):
                    continue
                box = Box(bag.box.label, 0.0, bag.box.x, bag.box.y, bag.box.w, bag.box.h)
            box.track_id = bid
            # "bag", not the class: YOLOX flips one bag between backpack, handbag and
            # suitcase from frame to frame. The events keep the majority class.
            if bag.state == "alert":
                box.label, box.color = f"bag:ALERT:{t - bag.away_since:.0f}s", C_ALERT
            elif bag.state == "unattended":
                box.label, box.color = f"bag:unattended:{t - bag.away_since:.0f}s", C_PENDING
            else:
                box.label, box.color = "bag", C_BAG_OK
            out.append(box)
        frame.boxes = out


    # ------------------------------------------------------------------ drawing
    def scene(self) -> dict:
        """What the overlay should show for the frame just processed (for hud.py).

        people: [{box, role}] with role "owner" or "person"
        bags:   [{id, box, state, secs, limit, owner}] state in moving / attended /
                unattended / alert; secs = time the owner has been away
        links:  [{bag, owner_box, bag_box, state}] owner-to-bag lines while both visible
        """
        t, persons, matched = self._last
        owners = {b.owner for b in self.bags.values() if b.owner is not None}
        people = [{"box": p, "role": "owner" if pid in owners else "person", "id": pid}
                  for pid, p in persons.items()]
        bags, links = [], []
        for bid, bag in self.bags.items():
            box = matched.get(bid)
            if box is None and bag.state in ("moving", "attended"):
                continue                      # not in view and nothing to warn about
            box = box or bag.box
            secs = t - bag.away_since if bag.away_since is not None else 0.0
            bags.append({"id": bid, "box": box, "state": bag.state, "secs": secs,
                         "limit": self.cfg.alert_after_s, "owner": bag.owner})
            if bag.owner is not None and bag.owner in persons and bag.state != "moving":
                links.append({"bag": bid, "owner_box": persons[bag.owner], "bag_box": box,
                              "state": bag.state})
        return {"t": t, "people": people, "bags": bags, "links": links}
