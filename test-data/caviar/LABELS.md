# CAVIAR event labels

CAVIAR ships hand-drawn ground truth (a box and a role per person and object, every
frame). `labels.csv` takes its times from that ground truth (25 FPS, time = frame / 25),
with two decisions made by eye:

- **Who the owner is.** CAVIAR gives a person a new ID when they re-enter the frame. In
  `LeftBag` and `LeftBag_AtChair` the person who comes back for the bag wears the same
  clothes as the one who left it, so both IDs are the owner.
- **When the owner counts as away.** Unlike the ABODA labels (owner steps out of frame,
  read by eye), `owner_leaves` and `owner_back` here apply the app's own rule to the
  ground-truth boxes: away = the owner's feet farther than 2 of their heights from the
  bag's feet, back = within 1.5. `scripts/caviar_gt.py` prints these transitions, for
  example `python3 scripts/caviar_gt.py LeftBag.xml --bag 4 --owner 3,5`.

| Take | Clip | What happens | Ground truth used |
|---|---|---|---|
| `caviar_leftbag` | `LeftBag` | Owner sets a backpack down beside a tall case (37.8 s), walks off and leaves the frame (43.8 s), comes back and picks it up (54.2 s). Away 12.4 s: an alert is due. | bag 4, owner 3 then 5 |
| `caviar_atchair` | `LeftBag_AtChair` | Owner leaves a small bag at the lobby chairs (18.2 s), leaves the frame (25.6 s), comes back and picks it up (37.0 s). Away 12.4 s: an alert is due. | bag 6, owner 4 then 5 |
| `caviar_pickedup` | `LeftBag_PickedUp` | Owner sets a bag down by the notice boards (20.1 s), walks around the lobby without leaving the frame, returns and picks it up (40.6 s). Away 9.4 s: no alert. | bag 4, owner 2 |
| `caviar_leftbox` | `LeftBox` | Owner puts a box down (22.8 s), walks off (29.4 s) and leaves the frame at 34.3 s; the clip ends at 34.5 s, before any alert is due. A box is not a COCO class either. | box 3, owner 4 |

`LeftBag_BehindChair` is run but not scored: its ground truth has no left object (the bag
is behind a chair, out of the camera's view).

All five clips are seen through a wide-angle lens looking straight down; bags are 9 to 22
pixels across in the 384x288 originals.
