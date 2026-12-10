# Test data sources and terms

Video files are not committed (see `.gitignore`); this file records where each set comes
from and what we may do with it.

## ABODA (Abandoned Objects Dataset)

- Source: https://github.com/kevinlin311tw/ABODA (11 sequences, `video1.avi` to
  `video11.avi`, MPEG-4 Part 2, 640x480 / 720x480, ~30 FPS).
- Paper to credit: K. Lin, S.-C. Chen, C.-S. Chen, D.-T. Lin and Y.-P. Hung, "Abandoned
  Object Detection via Temporal Consistency Modeling and Back-Tracing Verification for
  Visual Surveillance," IEEE Transactions on Information Forensics and Security, vol. 10,
  no. 7, pp. 1359-1370, July 2015, doi:10.1109/TIFS.2015.2408263.
- Terms: the repository states no licence. The dataset owner gave Samuel Alexander
  permission to use the footage, on condition that the documentation credits the dataset
  (granted 2026-11-05). We use it for evaluation and demo
  footage and credit it in the README. We do not redistribute the original videos; the
  README links to the repository for download.
- 2026-12-09: Sam confirmed that the permission covers ABODA frames anywhere in the
  project's media, including the README images and the hero GIF.
- H.264 transcodes for the pipeline in `test-data/aboda/aboda_v<N>.mp4`, made on the board with
  `ffmpeg -i video<N>.avi -an -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -profile:v high`.

## Qualcomm IMSDK sample media

- `~/Downloads/qimsdk_samples/media/video.mp4` on the board, from Qualcomm's
  `download_artifacts_2.x.sh`. Used for smoke tests and benchmarks only; no frames from it
  are published.

## CAVIAR (EC Funded CAVIAR project/IST 2001 37540)

- Source: https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/ , INRIA entrance lobby, the five
  "leaving bags behind" clips (`LeftBag`, `LeftBag_AtChair`, `LeftBag_BehindChair`,
  `LeftBag_PickedUp`, `LeftBox`): MPEG-1, 384x288, 25 FPS, wide-angle lens looking down,
  each with hand-labelled ground-truth XML (boxes, roles such as "leaving object").
- Credit requested by the data owners: "EC Funded CAVIAR project/IST 2001 37540",
  http://homepages.inf.ed.ac.uk/rbf/CAVIAR/ . Used with that credit. We do not
  redistribute the clips; the README links to the page.
- Downloaded 2026-12-07 (.mpg and .xml). H.264 transcodes in `test-data/caviar/caviar_<name>.mp4`, made on the board
  with `ffmpeg -i <clip>.mpg -an -vf scale=768:576:flags=lanczos -c:v libx264 -preset
  veryfast -crf 16 -pix_fmt yuv420p -r 25` (2x, so the overlay text stays legible; the
  detector resizes every frame to its 640-pixel input either way).

## Enlarged crops (the zoom test in Results)

- Made on the board from the clips above, then run with
  `scripts/run_batch.sh test-data/<set>_zoom results/<set>_zoom --no-snapshots`.
- ABODA, 3x: `ffmpeg -i aboda/aboda_v2.mp4 -an -vf "crop=240:160:345:18,scale=720:480:flags=lanczos"
  -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p aboda_zoom/aboda_v2.mp4`, and the
  same for `aboda_v3` with `crop=240:160:116:150`. That crop's top edge cuts the owner at the
  chest while he stands by the bag (geometry review, 2026-12-10); `crop=240:160:116:95` keeps
  him whole and the bag inside. Use it for any re-run; `results/aboda_zoom/aboda_v3` came
  from the 116:150 crop and was not re-run.
- CAVIAR, 4x, from the original 384x288 files:
  `ffmpeg -i <clip>.mpg -an -vf "crop=192:144:<x>:<y>,scale=768:576:flags=lanczos" -c:v libx264
  -preset veryfast -crf 16 -pix_fmt yuv420p -r 25 caviar_zoom/<name>.mp4` with x:y =
  192:40 (`LeftBag`), 0:49 (`LeftBag_AtChair`), 123:0 (`LeftBag_PickedUp`) and 50:89
  (`LeftBox`).

## Board photo (hero clip only)

- `assets/iq9075_evk.png`: Qualcomm's product image of the IQ-9075 EVK
  (https://s7d1.scene7.com/is/image/dmqualcommprod/9075-evk-desktop-1, from
  https://www.qualcomm.com/developer/hardware/qualcomm-iq-9075-evaluation-kit-evk), cut out
  from its background with OpenCV's GrabCut on 2026-12-07. Credited in the README. Not test
  data; recorded here so its origin is in one place with the rest.
