#!/usr/bin/env python3
"""Owner-to-bag distance over time from a CAVIAR ground-truth XML, in owner heights.

Applies the app's own separation rule to the dataset's hand-drawn boxes (perfect
detection), which is how test-data/caviar/labels.csv got its owner_leaves / owner_back
times: away = owner's feet farther than 2 of their heights from the bag's feet, back =
within 1.5. Prints each change of state.

    python3 caviar_gt.py LeftBag.xml --bag 4 --owner 3,5

--owner takes several IDs: CAVIAR gives a person a new ID when they re-enter the frame,
and which IDs are the same person was decided by eye.
"""

import argparse
import math
import xml.etree.ElementTree as ET


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xml")
    ap.add_argument("--bag", type=int, required=True, help="object ID of the bag")
    ap.add_argument("--owner", required=True, help="owner's object ID(s), comma-separated")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--away", type=float, default=2.0)
    ap.add_argument("--back", type=float, default=1.5)
    a = ap.parse_args()
    owners = [int(x) for x in a.owner.split(",")]

    prev = None
    for fr in ET.parse(a.xml).getroot().iter("frame"):
        n = int(fr.get("number"))
        boxes = {}
        for ob in fr.iter("object"):
            b = ob.find("box")
            boxes[int(ob.get("id"))] = [int(b.get(k)) for k in ("xc", "yc", "w", "h")]
        r = None
        if a.bag not in boxes:
            state = "no bag"
        elif not any(o in boxes for o in owners):
            state = "owner out of frame"
        else:
            bx, by, _, bh = boxes[a.bag]
            x, y, _, h = boxes[next(o for o in owners if o in boxes)]
            r = math.hypot(x - bx, (y + h / 2) - (by + bh / 2)) / max(h, 1)
            state = "away" if r > a.away else "back" if r <= a.back else "between"
        if state != prev:
            print(f"frame {n:5d}  {n / a.fps:6.2f} s  {state}"
                  + (f"  ({r:.1f} heights)" if r is not None else ""))
            prev = state


if __name__ == "__main__":
    main()
