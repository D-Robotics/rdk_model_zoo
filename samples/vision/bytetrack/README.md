English | [简体中文](README_cn.md)

# ByteTrack

<a id="overview"></a>
## Algorithm and source

ByteTrack tracks objects across video frames by associating both high- and low-confidence detections. Recovering low-score detections helps maintain identities when pedestrians are partly occluded. This sample combines a YOLOv5 person detector with the CPU BYTETracker.

References: [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864).

<a id="directory"></a>
## Directory structure

```text
bytetrack/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation commands and metrics
├── model/  # Model files and download scripts
├── runtime/  # Python and native inference implementations
├── test_data/  # Example inputs
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── requirements-host.txt  # Python dependencies
```

<a id="support-matrix"></a>
## Support matrix

| target | variant | Python | C++ | note |
|---|---|---|---|---|
| S100 | YOLOv5x 672 | supported | supported | Target-specific HBM |
| S100P | YOLOv5x 672 | supported | supported | No published HBM; convert locally (nash-m) |
| S600 | YOLOv5x 672 | supported | supported | Target-specific HBM |
| X5 | YOLOv5 640, default n-v7.0 | supported | supported | Uses X5 YOLOv5 `.bin` models |

Use one `ByteTrackTask` instance per video and process frames in order. When switching videos, call `reset()` to clear existing tracks and restart the frame count. New track IDs continue to increase.

<a id="prerequisites"></a>
## Prerequisites

Use Python 3, NumPy, SciPy, OpenCV, `lap==0.5.12`, and `cython-bbox==0.1.5`. X5 uses the image-provided `hbm_runtime` and 640×640 packed-NV12 `.bin` models. S targets use `hbm_runtime` and 672×672 split-NV12 `.hbm` models. Install the CPU dependencies:

```bash
python3 -m pip install -r samples/vision/bytetrack/requirements-host.txt
```

<a id="quickstart"></a>
## Quick start

From the repository root, prepare the X5 model and input video, then run:

```bash
python3 -m samples.vision.bytetrack.model.download --target x5 --variant n-v7.0
curl -fL 'https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ByteTrack/track_test.mp4' \
  -o samples/vision/bytetrack/test_data/track_test.mp4
python3 -m samples.vision.bytetrack.runtime.python.main \
  --target x5 --variant n-v7.0 \
  --input samples/vision/bytetrack/test_data/track_test.mp4 \
  --output samples/vision/bytetrack/test_data/result_x5.mp4 \
  --records samples/vision/bytetrack/test_data/result_x5.jsonl
```

`--variant` supports `n-v7.0`, `s-v7.0`, `m-v7.0`, `l-v7.0`, `x-v7.0`, and `s-v2.0`, `m-v2.0`, `l-v2.0`, `x-v2.0`. Use the same variant for download and inference.

For S100:

```bash
python3 -m samples.vision.bytetrack.model.download --target s100 \
  --output-dir samples/vision/bytetrack/model
curl -L 'https://archive.d-robotics.cc/downloads/rdk_model_zoo/rdk_s100/ByteTrack/track_test.mp4' \
  -o samples/vision/bytetrack/test_data/track_test.mp4
python3 -m samples.vision.bytetrack.runtime.python.main \
  --target s100 --asset-id s:bytetrack:s100/yolov5x_672x672_nv12.hbm \
  --model-path samples/vision/bytetrack/model/s100/yolov5x_672x672_nv12.hbm \
  --input samples/vision/bytetrack/test_data/track_test.mp4 \
  --output samples/vision/bytetrack/test_data/result_unified.mp4 \
  --records samples/vision/bytetrack/test_data/result_unified.jsonl
```

The recorded SHA-256 of the published `track_test.mp4` is `4bbe5bf11fe8967b28a900fd2add4949aba89b62076eaa03d0c55cdf7dd41397`; verify the download with `sha256sum track_test.mp4` (macOS: `shasum -a 256 track_test.mp4`) when integrity matters. Successful inference writes a decodable MP4 and optional per-frame JSONL, prints the frame count, and exits `0`.

<a id="expected-results"></a>
## Expected results

The output video shows person boxes and track IDs. Each frame record contains the track ID (`track_id`), original-image coordinates (`tlbr`), confidence (`score`), and frame number. The tracker updates existing tracks even when no people are detected.

Lower `--score-thres` if people are missed. Increase `--track-buffer` to retain tracks through longer occlusions. See the [Python parameters](runtime/python/README.md#parameters) for the full option list.

The detector keeps COCO `person` class `0`. BYTETracker first matches high-score boxes, then associates remaining tracks with low-score boxes using IoU; only unmatched high-score detections initialize new tracks.

![ByteTrack detection example strip](test_data/readme_img/image1.png)
![Three-row (a)/(b)/(c) association illustration](test_data/readme_img/image.png)

<a id="entry-points"></a>
## Entry points

- [`model/README.md`](./model/README.md): X5 BIN and S-target HBM preparation.
- [`runtime/python/README.md`](./runtime/python/README.md): Python API and command-line options.
- [`runtime/cpp/README.md`](./runtime/cpp/README.md): C++ video tracking on X5/S100/S100P/S600, host detections replay, CPU tracking API and thread configuration.
- [`conversion/README.md`](./conversion/README.md): YOLOv5 export and compilation.
- [`evaluator/README.md`](./evaluator/README.md): evaluation commands, outputs, and comparison notes.

<a id="historical-performance"></a>
## Performance and resource use

For crowded scenes on X5, the [C++ runtime](runtime/cpp/README.md#x5-cpu-performance) averages about 1.91 ms per frame with one thread at the 100-person tier, using about 5.7% of one CPU core at 30 FPS. Keep the default single thread and parallelize independent video streams first. Detection runs on the BPU; track prediction and association run on the CPU.

See [Python tracking and video timings on X5 and S100](evaluator/README.md#python-performance) for latency, CPU use and memory by person count.

### CPU and BPU responsibilities

This sample runs YOLOv5 detection on the BPU and track prediction and association on the CPU.

Use the [C++ runtime](runtime/cpp/README.md) for crowded scenes or multiple video streams. Create one tracker per stream and start with `--threads 1`. If you only need track records, omit `--output` from the C++ command to skip drawing and video encoding.

<a id="license"></a>
## License

Repository scripts use Apache-2.0. ByteTrack source and model weights retain their upstream licenses. The `runtime/python/tracker_backend/` tracker source originates from the upstream [ByteTrack project](https://github.com/ifzhang/ByteTrack); original source copyright notices are retained.
