# Spot unattended luggage with Qualcomm IMSDK

Pair every bag with its owner and raise an alert when the owner leaves it behind, on six 1080p video streams at once.

**Author:** Samuel Alexander  
**Hardware:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04  
**Software:** Qualcomm IMSDK 2.1, the Docker image with its Python App Builder  
**Model:** YOLOX w8a8 from Qualcomm's IMSDK samples, no training  
**Difficulty:** Intermediate  
**Time:** About 2 hours, most of it downloads (1 GB for the IMSDK container)  
**No board yet?** Step 6 replays my board runs on any computer with Python 3, in about a second  
**Repository:** https://github.com/SamuelAlexander/dragonwing-unattended-luggage

![A corridor camera pairs a backpack with its owner and starts a timer when the owner walks away. The view zooms out to six cameras whose alerts arrive on a security desk panel. The clip ends on a diagram of the IMSDK pipeline on the IQ-9075: each element, what it does, and whether it runs on the video codec, the GPU, the NPU or the CPU](images/hero.gif)

## The problem

"Please keep your belongings with you at all times." Every station and airport plays some version of that announcement, because staff have to treat an unattended bag as a possible threat until someone has checked it. Spotting one usually falls to people in a control room, in front of a wall of camera feeds.

A camera can help, but "find the suitcases" is the wrong question. Bags stand next to their owners all day. The bag that matters is the one whose owner has walked away and not come back. So the camera has to work out three things: which bags are in view, who brought each one, and how long that person has been gone.

That decision is best made next to the camera: the video stays on site, an alert doesn't wait on a network round trip, and one board can serve several cameras. Qualcomm's Intelligent Multimedia SDK (IMSDK) already does the heavy work on the IQ-9075's dedicated hardware: decoding the video, finding people and bags, tracking them, laying an overlay onto the video and publishing messages. What it leaves to you is the decision. This project adds that part, in Python, and shows how the pieces fit together.

What you'll learn:

- What IMSDK is: GStreamer plugins that each run one job on the right part of the chip (video codec, GPU, NPU or CPU)
- Running IMSDK on Ubuntu in Qualcomm's Docker image, and checking the NPU with Qualcomm's own sample
- Getting each frame's detections into Python, and drawing an overlay without touching the video's pixels
- Turning tracked boxes into an alert: pairing a bag with its owner, timing the gap, and why a track ID is not an identity
- Sending tracks and alerts to a control room over MQTT and Redis with IMSDK's own plugins

## See it in action

![Two frames of ABODA video 1 replayed through the app. Left, at 0:45: the owner tagged Owner and the bag tagged Bag in blue, a second person beside the owner left unmarked. Right, at 0:59: the bag in a red box under a solid red label, Unattended 0:11, and a passer-by marked by white corners](images/overlay.png)

The app's overlay, `scripts/hud.py`, puts a white box round every person. When someone sets a bag down, the app tags them "Owner" and the bag "Bag" in blue, joined by a line. If the owner walks off, the bag turns amber and reads "Owner away", counting the seconds. At 10 seconds the app sends the alert to the security desk: the bag's box turns red under a solid red label, "Unattended", with the time since the owner left, and the panel at the top left changes from "All clear" to "Unattended bag".

The pictures in this guide are the app's own replays, with its tags, states and timers, drawn in the lighter style I use for publication: white corners instead of a box for people without a bag, left out where they overlap an owner's box, and no panel.

The footage comes from two public research datasets of left-luggage scenes, ABODA and CAVIAR (credits at the end). The clip at the top is built from ABODA videos with `scripts/render_hero.py`: each video's tracker output was recorded on the board and replayed through the app's logic, so the boxes and states are the app's own. Detections that would only distract were tidied away; nothing was added.

## Why this stack

**Dragonwing IQ-9075.** One board with a hardware video codec, an Adreno GPU, a Hexagon NPU and eight CPU cores, running Ubuntu 24.04. A camera stream needs all four: decoding, image processing, the neural network and the decision.

**IMSDK.** Qualcomm's Intelligent Multimedia SDK is a set of GStreamer plugins, one per job, each running on the hardware built for it. You chain them into a pipeline, and the video frames stay in hardware memory from the decoder to the encoder. An app becomes a pipeline plus a little of your own code.

**Docker and the Python App Builder.** Qualcomm ships IMSDK 2.1 for Ubuntu as a ready-made container image, with a Python package for building pipelines. There is nothing to compile, and the SDK's libraries stay out of the board's own system.

**YOLOX.** The detector Qualcomm's own IMSDK sample uses: quantized for the NPU (w8a8), Apache-2.0 licensed, and trained on COCO, whose 80 classes include person, backpack, handbag and suitcase. No training needed.

If the NPU, the QNN delegate or w8a8 are new to you, [the first guide of this series](https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu) explains them.

## How this works

![The system at a glance, in three panels of one card per step with where it runs. Left, six cameras; the three whose alert reached the desk are framed in red. Middle, the Dragonwing IQ-9075 in Qualcomm IMSDK: Decode (v4l2h264dec, on the video codec), then beside the video's own path Resize (qtimlvconverter, GPU), Detect (qtimltflite runs YOLOX on the NPU), Parse (qtimlpostprocess, CPU) and Track (qtiobjtracker, CPU). luggage.py, tagged as your code, ties each bag to its owner and times the owner's absence, its rule written in amber and red: owner away, the timer runs, then 10 s: alert. Publish (qtimsgpub and qtiredissink, CPU) sends the alerts over MQTT and Redis along a red arrow; the video rejoins at Overlay (qtivcomposer, GPU) and Encode (v4l2h264enc, video codec). Right, the security desk: three solid red cards, newest first, each a crop of the bag, Unattended, the camera, and how long its owner has been away: 0:11 on CAM 05 Corridor, 0:14 on CAM 03 Room A, 0:16 on CAM 01 Room B. Under it the screen shows CAM 02 Sidewalk with its overlay, framed in green: All clear](images/how-it-works.png)

On a phone: [the same diagram for a narrow screen](images/how-it-works-phone.png).

Each camera's video goes through one IMSDK pipeline, and every frame takes two paths through it. The full frame goes straight from the decoder to the composer and on to the encoder, without leaving hardware memory. A copy goes down the ML path: the GPU shrinks it to the model's input, YOLOX finds people and bags on the NPU, and the CPU turns the model's output into boxes and gives each box a track ID. Python reads those tracked boxes, from a few hundred bytes to a few kilobytes a frame, and not the pixels, apart from one frame per alert for its snapshot. It decides who owns which bag and how long they have been apart, draws a transparent overlay layer that the composer blends onto the video, and hands each alert to IMSDK's MQTT and Redis plugins for the security desk.

### The pipeline, element by element

In GStreamer, a pipeline is a chain of elements that pass buffers along, and a `tee` splits one stream into two. IMSDK adds elements that run on the chip's accelerators. These are the ones this app uses:

| Element | Runs on | Job |
|---|---|---|
| `v4l2h264dec` | video codec | Decodes H.264 straight into hardware buffers |
| `qtimlvconverter` | GPU | Resizes each frame to the model's 640 x 640 input |
| `qtimltflite` | NPU | Runs YOLOX through the QNN delegate: 4.9 ms per frame |
| `qtimlpostprocess` | CPU | Turns the model's output into labelled boxes |
| `qtiobjtracker` | CPU | Gives every box a track ID that follows it from frame to frame |
| `appsink`, `appsrc` | CPU | Hand the boxes to Python, and take its overlay layer back |
| `qtivcomposer` | GPU | Blends the overlay layer onto the video |
| `v4l2h264enc` | video codec | Compresses the result for the MP4 file |
| `qtimlmetaparser`, `qtimsgpub`, `qtiredissink` | CPU | Turn the tracks into JSON and publish them, with Python's events, to MQTT and Redis |

With IMSDK's Python App Builder, the ML path reads almost like the table (simplified from `scripts/luggage_app.py`):

```python
(p.add("qtimlvconverter", "pre")
  .add("qtimltflite", "infer", "model", model, "delegate", "external",
       "external-delegate-path", "libQnnTFLiteDelegate.so",
       "external-delegate-options", "QNNExternalDelegate,backend_type=htp;")
  .add("qtimlpostprocess", "post", "module", "yolov8", "labels", labels, "results", 50)
  .add("qtiobjtracker", "tracker", "algo", "bytetrack"))
```

The `yolov8` module is the right one for YOLOX too; Qualcomm's sample uses it.

**Gotcha:** set `results`. By default `qtimlpostprocess` passes on only the 5 most confident detections per frame, and in a crowded station those 5 were always people, so no bag ever reached the tracker.

### What reaches Python

Each frame, the tracker hands over one short text record. Unescaped, it looks like this:

```
ObjectDetection, timestamp=(guint64)50966666666, bounding-boxes=(structure)<
  "person, confidence=(double)92.48, color=(uint)16711935, id=(uint)256,
   rectangle=(float)< 0.116, 0.170, 0.288, 0.813 >, tracking-id=(uint)29;" >;
```

Every box has a label, a confidence, a rectangle (x, y, width and height as fractions of the frame) and a track ID. An `appsink` delivers the record to Python, where `scripts/imsdk_meta.py` parses it, and an `appsrc` takes Python's overlay layer back into the pipeline. A second branch from the tracker runs through `qtimlmetaparser`, which turns the same records into JSON for the MQTT and Redis publishers without going through Python.

### The decision

`scripts/luggage.py` moves each bag through four states:

```mermaid
stateDiagram-v2
  state "Owner away" as Away
  [*] --> Moving: bag detected
  Moving --> Attended: still for 2 s, owner assigned
  Attended --> Away: owner leaves
  Away --> Attended: owner back
  Away --> Alert: gone for 10 s
  Alert --> Attended: owner back
  Attended --> Moving: picked up
  Away --> Moving: picked up
  Alert --> Moving: picked up
```

The rules, in plain words:

- A bag is set down once it has stayed put for 2 seconds. Its owner is whoever carried it in, or else the nearest person when it came to rest.
- The owner is away when their feet are more than 2 of their own body heights from the bag, or when they have been out of view for a second. Body heights work near the camera and far from it. Coming back takes 1.5 heights, so someone standing on the line doesn't flicker between states.
- After 10 seconds away comes the alert. While anyone stands right next to the bag, the countdown waits.
- Anyone who stays with an unattended bag for 5 seconds takes it over. That is how a returning owner is recognised, since the tracker gives them a new ID. The trade-off: a stranger who waits by the bag clears the alert too.
- A pickup by the owner ends it quietly. A pickup by anyone else is logged as `removed_by_other`.

The rules were the easy part; the input took the work. A track ID is not an identity: in ABODA's crowded station clip, 25 of the tracker's 52 IDs were a person at one moment and a bag at another. So the app gives each bag an identity of its own, tied to where it rests rather than to a track ID or even a label (YOLOX flips one bag between backpack, handbag and suitcase), and accepts a track ID only where the bag could physically be. Confidence needs two levels as well: in the corridor clip, the backpack scored up to 65% in its owner's hand but never more than 42% once it lay flat on the floor. A new bag needs one detection at 25% or more, and after that 12% keeps it alive.

### The overlay

Python draws boxes and labels onto a transparent layer the size of the video, and `qtivcomposer` blends it onto each frame on the GPU. Most of the layer is empty, so each frame the renderer clears only the regions it drew last time, not the whole layer: about 4 ms per 1080p frame. One 1080p video runs at 172 FPS end to end, overlay included.

**Gotcha:** `qtivcomposer` only accepts frames in hardware memory, and a layer made in Python lives in ordinary memory. A `videoconvert` between the `appsrc` and the composer copies it across; without it, the composer fails with "Failed to submit request to converter".

## What you need

- A Dragonwing IQ-9075 EVK running Ubuntu 24.04, set up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device)
- SSH access to the board
- About 6 GB of free disk on the board, for 5.3 GB of files plus room to record: the container image takes 4.0 GB, Qualcomm's samples 0.78 GB, and ABODA 0.3 GB plus 0.2 GB once converted
- Test video: the [ABODA dataset](https://github.com/kevinlin311tw/ABODA), or your own H.264 footage
- A USB webcam that gives 1920x1080 MJPEG at 30 FPS, and a monitor, for the live view in Step 5 (a 720p webcam works too, see Step 5)

## Step 1: run IMSDK on Ubuntu in Docker

IMSDK comes for Ubuntu in two forms: plugins from Qualcomm's Ubuntu PPA, and the QIM SDK 2.1 container. This guide uses the container, which brings the Python App Builder. On the board:

1. Install Docker, git and curl, and the MQTT broker and Redis server for Step 4. Install them now: the container picks up the MQTT library they bring when it starts.

   ```bash
   sudo apt update && sudo apt install docker.io qcom-fastrpc1 mosquitto mosquitto-clients redis-server git curl
   sudo usermod -aG docker $USER    # lets the desktop icon in Step 5 run Docker; log in again to apply
   ```

2. Add Qualcomm's device and environment files for the IQ-9075, which tell Docker what the container may use (NPU, GPU, video codec). They come from [Qualcomm's Docker page for image 2.1.0](https://imsdkdocs.qualcomm.com/archives/2.0.0/advanced/docker). The server limits how fast you can download (HTTP 429): `--retry` keeps trying, and `-f` stops curl from saving the error page as the file. If curl still gives up with error 22, wait a few minutes and run it again.

   ```bash
   sudo mkdir -p /etc/cdi /etc/docker/env
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
   sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
   ```

3. Pull the image, a 1 GB download that takes about 4 GB on disk, and Qualcomm's sample models, labels and video, which land in `~/Downloads/qimsdk_samples`:

   ```bash
   sudo docker pull artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:2.1.0
   curl -L -O https://raw.githubusercontent.com/qualcomm/sample-apps-for-qualcomm-linux/refs/heads/main/qualcomm-linux/scripts/download_artifacts_2.x.sh
   chmod +x download_artifacts_2.x.sh && ./download_artifacts_2.x.sh
   mkdir -p ~/Downloads/qimsdk_samples/out    # Step 2's sample writes its video here
   ```

   I tested with the image built on 2026-10-16; its digest is in `results/bench/README.md`, in case a later one behaves differently.

   **Gotcha:** run the download script as yourself, not with `sudo` as Qualcomm's docs say. With `sudo` the files land in `/root/Downloads`, where nothing looks for them.

4. Clone this repository and start the container:

   ```bash
   git clone https://github.com/SamuelAlexander/dragonwing-unattended-luggage.git ~/luggage
   cd ~/luggage
   ./scripts/start_container.sh
   ```

   The script runs Qualcomm's documented `docker run` and adds what this project needs: any USB webcam, this folder at `/home/qimsdk/luggage`, keyboard access for the live mode, and the host's MQTT library, which the image lacks.

Check that the container sees IMSDK and the App Builder:

```bash
sudo docker exec qimsdk21 bash -c "gst-inspect-1.0 | grep -c qti; python3 -c 'import qimsdk; print(qimsdk.__file__)'"
```

You should see the number of IMSDK elements (43 on the image I tested) and the path of the `qimsdk` package. Ignore the warnings printed first, and the error `QMMF Recorder Connect failed!`: it comes from the plugin for cameras on the board's own camera connectors, which this guide doesn't use.

## Step 2: check the NPU with Qualcomm's sample

Qualcomm's own detection sample, `gst-ai-object-detection`, is the quickest proof that the NPU path works. This repository's config points it at YOLOX on the NPU and Qualcomm's sample video:

```bash
sudo docker exec qimsdk21 gst-ai-object-detection \
  --config-file=/home/qimsdk/luggage/configs/gst-ai-object-detection.json
```

The annotated video lands in `~/Downloads/qimsdk_samples/out/yolox_sample.mp4`. On my board, the sample's 102-second 1080p clip went through decode, detection, overlay and encode in 18 to 20 seconds.

## Step 3: run the luggage app on a video

ABODA's clips are MPEG-4 Part 2 AVI files and the board's decoder wants H.264, so download them to the board and convert them once:

```bash
sudo apt install ffmpeg
curl -L https://github.com/kevinlin311tw/ABODA/archive/refs/heads/master.tar.gz | tar xz -C ~
mkdir -p ~/luggage/test-data/aboda
for i in $(seq 1 11); do
  ffmpeg -i ~/ABODA-master/video$i.avi -an -c:v libx264 -preset veryfast -crf 18 \
    -pix_fmt yuv420p -profile:v high \
    ~/luggage/test-data/aboda/aboda_v$i.mp4
done
```

Then run the app on one clip, inside the container:

```bash
sudo docker exec qimsdk21 python3 /home/qimsdk/luggage/scripts/luggage_app.py \
  --input /home/qimsdk/luggage/test-data/aboda/aboda_v1.mp4 \
  --output /home/qimsdk/luggage/results/aboda_v1.mp4 \
  --events /home/qimsdk/luggage/results/aboda_v1_events
```

You get the annotated MP4, an `events.jsonl` with every change of state, and for each alert a JSON file and a JPEG snapshot of the frame. The alert from video 1, the corridor:

```json
{"event": "alert", "t": 58.325, "bag_id": 2, "bag_class": "handbag", "owner_track": 7,
 "bag_box": [0.2085, 0.6773, 0.0853, 0.0753], "away_s": 10.01,
 "source": "aboda_v1.mp4", "frame": 1747}
```

The rules from [The decision](https://github.com/SamuelAlexander/dragonwing-unattended-luggage#the-decision) take flags, so you can fit them to your site:

| Flag | Default | What it changes |
|---|---|---|
| `--alert-after` | 10 | seconds the owner must be away |
| `--away-factor` | 2.0 | how far is "away", in the owner's body heights |
| `--adopt-after` | 5 | seconds someone must stay with an unattended bag to take it over |
| `--zone` | whole frame | watch only bags inside this polygon, in frame fractions: `0,0.5,1,0.5,1,1,0,1` is the lower half |

`--zone` comes from `scripts/analytics.py`, which holds the parts that know nothing about luggage: zones with dwell timers, tripwire lines that count crossings, and timers that ride out short dropouts. Queue length, occupancy or passenger counting can be built from the same pieces.

## Step 4: send alerts to the security desk

An alert on a screen in an empty room helps nobody. MQTT and Redis are two common ways to pass messages between programs: a publisher sends to a named topic, and every subscriber to that topic gets a copy. Add one flag or both:

```bash
sudo docker exec qimsdk21 python3 /home/qimsdk/luggage/scripts/luggage_app.py \
  --input /home/qimsdk/luggage/test-data/aboda/aboda_v1.mp4 \
  --output /home/qimsdk/luggage/results/aboda_v1.mp4 \
  --camera-name "CAM 05" --mqtt 127.0.0.1 --redis 127.0.0.1
```

Every frame's tracked boxes go out on `luggage/cam-05/tracks`, straight from the pipeline. Python adds the events on `luggage/cam-05/events`, and on MQTT a status line once a second on `luggage/cam-05/status`. Redis gets the tracks and events on channels with the same names, written with colons (`luggage:cam-05:events`). Watch from another shell on the board:

```bash
mosquitto_sub -h 127.0.0.1 -t 'luggage/#' -v
```

**Gotcha:** `qtimsgpub` has its own JSON option, but it drops the class label of every box, so a subscriber can't tell a person from a bag. The JSON from `qtimlmetaparser` keeps it, so the app uses that.

Both servers listen only on the board itself by default. Before a control-room machine subscribes over the network, add a listener and authentication to the mosquitto configuration, and a password to Redis.

## Step 5: go live with a webcam

With a USB webcam and a monitor on the board:

```bash
cd ~/luggage
./install.sh
```

This puts an **Unattended Luggage** icon on the desktop. Double-click it and the camera view fills the screen. **Q** or **Esc** quits, **H** hides the overlay, and **P** saves a snapshot to `results/live/`. With a Logitech MX Brio at 1080p the live view runs at 29 to 30 FPS, the camera's full rate, so the pipeline behind it keeps up.

The icon asks the camera for 1920x1080 MJPEG at 30 FPS; `v4l2-ctl --list-formats-ext` (from `v4l-utils`) shows whether yours offers it. For a 720p webcam, run `./scripts/start_container.sh`, then start the app from a terminal on the board, since 1280x720 is its default:

```bash
sudo docker exec qimsdk21 python3 /home/qimsdk/luggage/scripts/luggage_app.py --input camera --display \
  --events /home/qimsdk/luggage/results/live
```

## Step 6 (optional): tune the rules on your computer

Add `--log /home/qimsdk/luggage/results/my_tracks.jsonl` to the command from Step 3 and the app records the tracker's raw output there. `scripts/replay.py` runs the logic over that file on any computer with Python 3, in about a second, and `scripts/evaluate.py` scores the result against hand-labelled event times. The logs from my board runs are in `results/`, so both work straight after cloning:

```bash
git clone https://github.com/SamuelAlexander/dragonwing-unattended-luggage.git
cd dragonwing-unattended-luggage
python3 scripts/replay.py results/aboda/aboda_v1_tracks.jsonl --aspect 1.3333
```

```bash
python3 scripts/evaluate.py test-data/aboda/labels.csv results/aboda
```

`--aspect` is the video's width over its height (ABODA's video 1 is 640x480). That is how the rules above were tested: a change runs against every recorded clip in seconds, without the board.

## Results

![The results as cards. Measured on the board: YOLOX inference takes 4.9 ms per frame on the NPU against 35.0 ms on 8 CPU threads; a 1080p video runs at 172 FPS end to end, overlay included; six 1080p videos at once run at 36.8 FPS each. Tested on public footage: 4 of 9 left bags caught in the ABODA clips, and 0 false alerts in 11 clips. It ends on the repo link](images/numbers.gif)

| What | Measured on the board |
|---|---|
| YOLOX on the NPU, inference only | 4.9 ms per frame |
| The same model on the CPU, 8 threads, inference only | 35.0 ms per frame |
| A 1080p video, end to end, overlay included | 172 FPS |
| Six 1080p videos at once | 36.8 FPS each |
| Live from a USB webcam at 1080p | 29 to 30 FPS, the camera's full rate |

Six at once is the number that matters on a real site. Each copy of the app decoded, detected, tracked, drew and encoded its own 1080p video, and with all six running each stayed above the 30 FPS of a typical camera, so one board has room for six. I tested with video files, not six live cameras. `scripts/six_streams.sh` repeats the test, and `results/bench/README.md` says how each number was measured.

In 9 of ABODA's clips I could time by eye when an owner left a bag behind, and the app caught 4 of them: the corridor and three classrooms. Three alerts came about 10 seconds after the owner walked out of view; one came early, when an owner half hidden by furniture dropped out of tracking. It raised no false alert in any of the 11 clips, including two and a half minutes of a crowded station concourse. Most misses were bags the detector never saw: lying on the ground far from the camera, or not a COCO class at all, like a white box. In CAVIAR's overhead lobby, YOLOX found the people but none of the bags, even in crops enlarged 4 times. COCO's bags are mostly carried and seen from the side, so for bags on floors at your camera's angle, train the detector on exactly that (see Going further).

## Project structure

```
dragonwing-unattended-luggage/
├── scripts/
│   ├── luggage_app.py      the app: the IMSDK pipeline, file or camera in, MP4 or screen out
│   ├── luggage.py          the decision: bag identity, owner, timer, events
│   ├── analytics.py        zones, dwell timers and tripwire lines, reusable
│   ├── hud.py              the overlay
│   ├── imsdk_meta.py       reads and writes IMSDK's detection records
│   ├── replay.py           re-runs the logic on a recorded track log
│   ├── evaluate.py         scores a run against labelled event times
│   ├── start_container.sh  starts the IMSDK container for this project
│   ├── six_streams.sh      six copies of the app at once
│   ├── render_hero.py      the clip at the top of this guide
│   ├── hero_gif.py         the clip as images/hero.gif, with the state colours kept
│   ├── brand_photos.py     the overlay still, the diagram's photos and the covers, from the app's replay
│   └── media_numbers.py    the video's numbers, read from the board logs in results/
├── configs/                Qualcomm's detection sample, pointed at YOLOX on the NPU
├── device/, install.sh     the desktop icon for the live mode
├── test-data/              where the test videos come from, and their event labels
├── results/                the board runs behind this guide's numbers
├── verify                  re-runs the tests and the recorded board runs, no board needed
└── assets/                 the font and the board photo used in the clip
```

## Troubleshooting

**The pipeline stops after a frame or two, with no error.** An exception inside an `appsink` callback stops the flow silently. The app catches and prints it, so look for a `Traceback` above the summary line.

**`qtimsgpub` aborts with an assertion in `gst_mosquitto_handler_init`.** The image has no `libmosquitto.so.1`. Install the packages from Step 1 on the board, then restart the container with `./scripts/start_container.sh`, which mounts the board's copy.

**No webcam found.** It was plugged in after the container started. Run `./scripts/start_container.sh` again, or use the desktop icon, which does it for you.

**The live view crawls at single-digit FPS.** Display sync is on (`--sync`). Leave it off: with it on, most frames counted as late and were dropped.

## Going further

- **Train for your own scene.** A detector fine-tuned on bags lying on floors, from your camera's angle (for example with Edge Impulse), can replace YOLOX in the same pipeline.
- **Count people instead of bags.** `scripts/analytics.py` already has zones, dwell timers and tripwire lines for queues, occupancy and passenger counts.
- **Build the camera wall live.** `qtivcomposer` can tile several streams on the board, like the wall in the clip at the top.
- **Reach a phone.** Forward the MQTT events to a messaging service or a ticketing system.

## Credits

- **ABODA**: K. Lin et al., "Abandoned Object Detection via Temporal Consistency Modeling and Back-Tracing Verification for Visual Surveillance," IEEE TIFS, 2015, [doi:10.1109/TIFS.2015.2408263](https://doi.org/10.1109/TIFS.2015.2408263). Frames shown with the authors' permission; get the videos from https://github.com/kevinlin311tw/ABODA.
- **CAVIAR**: EC Funded CAVIAR project/IST 2001 37540, INRIA lobby clips, http://homepages.inf.ed.ac.uk/rbf/CAVIAR/.
- **YOLOX** and sample media: Qualcomm's IMSDK samples.
- **IQ-9075 EVK photo**: Qualcomm's [product image](https://www.qualcomm.com/developer/hardware/qualcomm-iq-9075-evaluation-kit-evk), cut out from its background (`assets/iq9075_evk.png`), and a copy with its violet toned down for the clip (`assets/iq9075_evk_quiet.png`).
- **Montserrat**: Julieta Ulanovsky and contributors, SIL Open Font License (`assets/fonts/OFL.txt`).
