# ABODA event labels (ours, not the dataset's)

ABODA ships no annotations. These times were read by eye from frame strips at 0.5-1 s
resolution (2026-11-05), so treat them as +/- 1 s. `owner_leaves` = the owner steps out
of frame. Left out of scoring: v6 (night IR with several lighting changes; the drop-off
is ambiguous) and v11 (crowded station hall; the only candidate object, a small red item,
is already on the floor at 0:00, so there is no drop-off or owner to label). v11 is used
for crowd false alerts and small-object recall instead.

Notes per video:
- v1 indoor corridor: backpack set down after a chat at ~0:42; both people walk out of
  frame toward the camera at ~0:48; a passer-by walks past right after.
- v2 sidewalk: bag left at the far top-right at ~1:08.5 (very small); later a scooter
  rider stands near it, which the adoption rule may treat as attending the bag.
- v3 sidewalk: bag set down ~0:55.5; owner stands by it, then walks out the top at ~1:10.5.
- v4 sidewalk: bag tucked beside a utility box (partly hidden) ~0:13.5; owner exits the
  bottom at ~0:23.0; a man walks back up the frame at ~0:28 without going to the bag.
- v5 night IR lobby: the object is a white box (no COCO class), set down ~0:37; the owner
  hovers near it and finally leaves ~1:06 (approximate).
- v7 classroom: purple bag on a table ~1:59; owner exits left ~2:09.5. Lights change
  earlier in the clip.
- v8 classroom, IR: long instrument case on a table ~1:58; owner exits left ~2:04.5.
- v9 classroom: purple bag on a table, hand off it ~0:33.5; owner exits left ~0:39.5.
- v10 classroom: black bag on a table ~0:40; owner exits left ~0:48.0.
