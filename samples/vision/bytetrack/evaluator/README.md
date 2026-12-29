English | [简体中文](README_cn.md)

# ByteTrack evaluator

<a id="dataset"></a>
## Dataset

This tool compares detection and tracking outputs from two implementations using the same model and video. Download the example video from the [quickstart](../README.md#quickstart), or use your own video.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── source_reference.py  # Load the pinned reference detector
├── capture.py  # Record per-frame inference and tracks
└── compare.py  # Compare two runs
```

<a id="environment"></a>
## Environment

Use an S-series board with a prepared HBM model and video, plus `hbm_runtime`, OpenCV, NumPy, SciPy, `lap==0.5.12`, and `cython-bbox==0.1.5`.

<a id="command"></a>
## Evaluation command

After preparing the model and video, run from the repository root. Choose a new directory for `--output-dir`:

```bash
python3 samples/vision/bytetrack/evaluator/compare.py \
  --target s100 \
  --asset-id s:bytetrack:s100/yolov5x_672x672_nv12.hbm \
  --model-path samples/vision/bytetrack/model/s100/yolov5x_672x672_nv12.hbm \
  --input samples/vision/bytetrack/test_data/track_test.mp4 \
  --output-dir /tmp/bytetrack-comparison \
  --max-frames 30
```

The tool runs the current implementation (`unified`) and the original S-series implementation (`legacy`). It reads the original implementation from Git history. For a shallow clone, fetch the required commit first:

```bash
git fetch origin d2d2a4e0a898697bdfe5f68a9740a8c7d7cad57d
```

Results are saved under `unified/` and `legacy/`, with the comparison in `comparison.json`. The exit code is `0` when all comparisons pass.

<a id="metrics"></a>
## Metrics

Comparison criteria:

| Item | Requirement |
|---|---|
| Input frames, model inputs, track IDs | Exact match |
| Model outputs | Matching shape and dtype, `rtol=0, atol=1e-5` |
| Track coordinates | `atol=1e-4` |
| Track confidence | `atol=1e-5` |

Frames without detections are included. NaN or infinite values are reported as errors.

<a id="outputs"></a>
## Outputs

Each run saves frame images, model inputs, and outputs as `.npy` files. `capture.json` contains tracks and model/video information. `comparison.json` summarizes the comparison; failed runs retain error logs.

<a id="reference-results"></a>
## Reference results

| Reference | Condition | Value | Source |
|---|---|---:|---|
| ByteTrack paper MOTA | MOT17 test / V100 | 80.3 | paper |
| ByteTrack paper IDF1 | MOT17 test / V100 | 77.3 | paper |
| ByteTrack paper throughput | V100 GPU | about 30 FPS | paper |

<a id="python-performance"></a>
### Tracking computation

The following board measurements, recorded on 2026-10-12, cover only `BYTETracker.update`. Both boards use the same synthetic motion sequences, including low-score detections, occlusion and empty frames. Each tier has 100 warmup frames followed by 1200 recorded frames, repeated twice. The person count is the generated maximum; active tracks are the mean output count. Latency statistics combine both repeats.

| Board | Maximum people | Mean active tracks | Mean / P95 latency (ms) | CPU time (ms/frame) | Single-core budget at 30 FPS | Single-core budget at 60 FPS |
|---|---:|---:|---:|---:|---:|---:|
| X5 | 5 | 4.6 | 4.46 / 5.29 | 4.43 | 13.3% | 26.6% |
| X5 | 20 | 18.2 | 12.91 / 14.50 | 12.86 | 38.6% | 77.2% |
| X5 | 50 | 44.6 | 30.12 / 33.93 | 30.02 | 90.1% | 180.1% |
| X5 | 100 | 90.7 | 60.51 / 68.04 | 60.34 | 181.0% | 362.0% |
| S100 | 5 | 4.6 | 1.47 / 1.72 | 1.46 | 4.4% | 8.7% |
| S100 | 20 | 18.2 | 3.60 / 4.00 | 3.57 | 10.7% | 21.4% |
| S100 | 50 | 44.6 | 7.63 / 8.64 | 7.58 | 22.7% | 45.5% |
| S100 | 100 | 90.7 | 14.71 / 16.45 | 14.63 | 43.9% | 87.8% |

Single-core budget = CPU milliseconds/frame × FPS ÷ 10. A value of 100% uses one full CPU core; values above 100% exceed the frame rate this configuration can sustain. Divide by 8 on X5 or 6 on S100 to express use as a share of all CPU cores.

Environment: Ubuntu 22.04, Python 3.10.12, NumPy 1.26.4, lap 0.5.13, cython-bbox 0.1.5, and one BLAS/OpenMP thread. X5 uses SciPy 1.10.1; S100 uses 1.15.3. Both CPUs have a 1.5 GHz frequency limit and use system frequency scaling. Some S100 samples ran at 1.125 GHz, with background load present.

Tracking-process memory (RSS) is about 49–63 MiB on X5 and 69–85 MiB on S100. This includes the Python interpreter, libraries, input sequences, and timing records. Initial use after loading these items is 46.8 MiB and 68.9 MiB, respectively. Person-count tiers run sequentially in the same process.

### Video pipeline

The input is this Sample's `track_test.mp4`, at 1280×720 and 30 FPS. Each of two repeats processes 300 recorded frames after 30 warmup frames. The table averages both repeats, using default detection and tracking thresholds and OpenCV `mp4v` output.

| Stage | X5: YOLOv5n v7.0 640 (ms/frame) | S100: YOLOv5x 672 (ms/frame) |
|---|---:|---:|
| Video decode | 7.99 | 2.92 |
| Detection preprocessing | 2.52 | 2.59 |
| Model Runtime call | 22.28 | 24.05 |
| Detection postprocessing | 19.55 | 36.78 |
| Person filtering and tracker update | 6.60 | 3.01 |
| Drawing | 2.50 | 1.36 |
| Video encoding and writing | 70.56 | 21.31 |
| Total | 132.02 | 92.03 |

X5 and S100 average 5.72 and 10.94 active tracks, using the detectors named in the table. Processing speed including video output is about 7.5 FPS and 10.8 FPS. Process CPU use is about 125% and 104% of one core, or 15.7% and 17.4% across all cores. CPU use includes encoder shutdown; stage timings cover frame processing. Peak RSS during frame processing is 146.9 MiB and 163.9 MiB; whole-process peaks are 146.9 MiB and 191.6 MiB. Memory figures include detection, tracking, and video I/O.

X5 uses HBRT 3.15.55.0 with a model built for 3.15.54.0. S100 uses UCP 3.13.6. Model and SDK versions affect runtime behavior.

### Reference tracking effects

These animations show ByteTrack on two MOT17 sequences:

![MOT17-01-SDP](../test_data/readme_img/MOT17-01-SDP.gif)

MOT17-01-SDP.

![MOT17-07-SDP](../test_data/readme_img/MOT17-07-SDP.gif)

MOT17-07-SDP.

### Tracking parameters

- `--score-thres` (default `0.25`): detector confidence threshold. Lower it when people are missed.
- `--track-thresh` (default `0.3`): high-score detection threshold. High-score boxes are matched first; boxes with scores between `0.1` and this threshold enter a second matching step. An unmatched box can start a track when its score reaches `track_thresh + 0.1`.
- `--match-thresh` (default `0.8`): maximum cost for the first matching step. Larger values accept less overlap; smaller values require closer boxes. Matching combines IoU and confidence by default; `--mot20` uses IoU alone. The second matching step uses a cost limit of `0.5`.
- `--track-buffer` (default `60`): how long to retain a lost track, expressed in frames at 30 FPS. The actual frame count scales with `--frame-rate` (default `30`).

This sample tracks COCO persons (class `0`). To track multiple classes, create a separate tracker for each class.

<a id="boundaries"></a>
## Scope

Both runs use the same model file and video on the same board. The tool compares outputs; it does not calculate dataset accuracy metrics such as MOTA or IDF1.
