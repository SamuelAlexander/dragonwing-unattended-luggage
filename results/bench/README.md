# Benchmarks, 2026-11-05 (IQ-9075, Ubuntu 24.04, governor pinned to performance, reset after)

Model: Qualcomm's sample `yolox_quantized.tflite` (w8a8, input 1x640x640x3 uint8).

| What | Where | Result | Command |
|---|---|---|---|
| CPU inference only, XNNPACK 8 threads | host, LiteRT | 34.97 ms mean, p50 34.69, p90 35.55 (28.6 FPS) | `bench_cpu.py --threads 8 --runs 100` |
| CPU inference only, 1 thread | host, LiteRT | 215.8 ms mean (4.6 FPS) | `bench_cpu.py --threads 1 --runs 100` |
| NPU inference only (qtimltflite's own per-frame timing) | QIM SDK 2.1 container, QNN delegate HTP | p50 4.88 / 4.93 / 4.90 ms over 3 runs x 3,056 frames | `luggage_app.py --no-snapshots --events ""` on `video.mp4`, `Performance time` lines (the app now prints them only with `--verbose`) |
| End to end, 1080p30 file: decode, NPU detect, track, Python logic, overlay, encode | container | 185.2 / 180.5 / 181.6 FPS (wall clock incl. startup) | same |

Raw output: `cpu_xnnpack.jsonl`, `npu_pipeline.txt`. The end-to-end figures above predate the
final overlay; the current one, 172 FPS, is in the next section.

## Six streams at once, 2026-12-07

Can one board watch six cameras? `scripts/six_streams.sh` starts six copies of the app at
the same time, inside the container, each decoding, detecting, tracking, running the
logic, drawing the overlay and encoding its own MP4, as fast as it can. A stream that
stays above 30 FPS while all six run could have been a live 30 FPS camera.

| Run | Input | Each stream | All six together | Overlay per frame |
|---|---|---|---|---|
| one stream alone | `video.mp4`, 1920x1080, 3,056 frames | 172.0 FPS | | 3.7 ms |
| six streams at once | the same file, six times | 36.8 to 36.9 FPS | about 221 FPS (84.3 s wall) | 4.8 to 4.9 ms |
| six streams at once | ABODA video 11, 720x480, 4,501 frames | 36.5 FPS | about 219 FPS (124.7 s wall) | 4.1 to 4.2 ms |

All six reach the same total, about 220 frames a second, at 1080p and at 480p, so video
size is not the limit. That points at the detector, the one stage whose work does not
shrink with the video: every frame becomes one 640x640 YOLOX run on the NPU, whatever the
camera resolution. The CPUs were 52 to 56% idle in three `top` snapshots during a 1080p re-run
on 2026-12-15, which made 36.7 FPS per stream (`top_six_1080p.txt`).
The app leaves the choice of NPU core to the QNN delegate (`backend_type=htp`, no device
set); the chip has two.

Command (inside the container, from `/home/qimsdk/luggage`):
`scripts/six_streams.sh /home/qimsdk/Downloads/qimsdk_samples/media/video.mp4 results/six_1080p`.
Logs: `six_streams/`.

## Live webcam and Qualcomm's sample, 2026-12-09

| What | Result | Command |
|---|---|---|
| Live view, Logitech MX Brio at 1920x1080 (MJPEG, 30 FPS), on the board's monitor | 2,163 frames in 74.7 s: 29.0 FPS end to end, startup included; overlay 5.4 ms per frame | `luggage_app.py --input camera --display --width 1920 --height 1080 --no-snapshots`, stopped after 75 s with `timeout -s INT 75` |
| The same, from the desktop icon (`device/launch.sh`), 2026-12-07 | 39,605 frames in 1,322.6 s: 29.9 FPS; overlay 6.1 ms per frame | the icon's own command (`device/launch.sh`); its log is `live/icon_session_2026-12-07.log` |
| Qualcomm's `gst-ai-object-detection` on `video.mp4` (1920x1080, 3,056 frames), YOLOX on the NPU, annotated MP4 out | 20.1, 18.3 and 18.1 s wall clock over three runs, `docker exec` and startup included | `docker exec qimsdk21 gst-ai-object-detection --config-file=/home/qimsdk/luggage/configs/gst-ai-object-detection.json`, timed as in `sample_app/times.txt` |

The camera delivers 30 FPS at 1080p (`v4l2-ctl --get-parm`, and 30.00 FPS over a 300-frame
capture; `v4l2_parm.txt`, 2026-12-15), so the live view runs at the
camera's full rate. Logs: `live/mxbrio_1080p.log`, `live/icon_session_2026-12-07.log`, `sample_app/run_*.log`, `sample_app/times.txt`.

## Disk and image, 2026-12-09

| What | Size | Command |
|---|---|---|
| The QIM SDK 2.1 image, `qimsdk-python:latest`, built 2026-10-16 | 3.99 GB | `docker image ls` |
| Qualcomm's samples (`~/Downloads/qimsdk_samples`, with the sample's output MP4) | 691 MB | `du -sh` |
| ABODA's 11 AVI videos as downloaded (GitHub's tarball unpacks them to `~/ABODA-master`) | 270 MB (270,330,488 bytes) | `gh api repos/kevinlin311tw/ABODA/contents --jq '[.[] \| select(.name\|endswith(".avi")) \| .size] \| add'` |
| ABODA's 11 videos converted to H.264 (`test-data/aboda`) | 172 MB | `du -sh` |
| IMSDK elements in the image | 43 | `gst-inspect-1.0 \| grep -c qti` in the container, 2026-12-09 |

The image and both `du -sh` sizes were re-run on 2026-12-15 with the same results: `disk.log`.

The image on the board on 2026-12-09, by digest:
`artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python@sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e`.
