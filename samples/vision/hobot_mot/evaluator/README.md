English | [简体中文](README_cn.md)

# HobotMot Evaluation

<a id="dataset"></a>
## Dataset

- **Built-in replay sequence**: `../test_data/detections.jsonl` (72 frames, 40 ms timestamp step, 960×544). Covers multi-class tracking, empty frames, below-threshold decoys, and track disappearance.
- **Custom or MOTChallenge sequences**: Convert per-frame detector boxes into JSONL records with strictly increasing `timestamp_ms` and pass via `--input`.

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md        # English evaluation guide
├── README_cn.md     # Chinese evaluation guide
└── benchmark.py     # CPU latency and throughput benchmark over JSONL sequences
```

<a id="environment"></a>
## Environment

- **Runs on**: RDK X5, S100, S100P, or S600 after building `runtime/cpp/build/libhobot_mot_capi.so` (`--dry-run` works on any host).
- **Extra dependencies**: None beyond the standard library and the built HobotMot shared library.
- **Reuses**: `runtime/python/track.py` (`HobotMotTracker`) and `runtime/python/cli.py` (`load_frame_records`).

<a id="command"></a>
## Evaluation command

Run from `samples/vision/hobot_mot` on a target board after building `runtime/cpp`:

```bash
# Measure CPU tracking latency on the bundled 72-frame sequence
python3 evaluator/benchmark.py --rounds 20 --warmup 2 --output mot_bench.json

# Verify Python vs C++ output parity on the same sequence
./runtime/cpp/run.sh --output cpp_results.json
./runtime/python/run.sh --output py_results.json
python3 tests/compare_results.py cpp_results.json py_results.json
```

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--input` | path | `test_data/detections.jsonl` | Input detection JSONL sequence |
| `--config` | path | `model/configs/iou2.json` | Tracker configuration JSON (`iou2.json` or `iou2_kalman.json`) |
| `--rounds` | int | `20` | Number of timed full-sequence passes |
| `--warmup` | int | `2` | Untimed warmup passes before timing |
| `--native-lib` | path | `null` | Explicit path to `libhobot_mot_capi.so` |
| `--output` | path | `null` | Optional output JSON file for timing summary |
| `--dry-run` | flag | `false` | Validate inputs without loading the native library |

<a id="metrics"></a>
## Metrics

| Metric | Definition | Conditions |
| --- | --- | --- |
| `mean_ms` / `p95_ms` | Mean and 95th-percentile per-frame CPU tracking time (ms) | Full 72-frame sequence over `--rounds` passes after `--warmup` |
| `throughput_fps` | `1000 / mean_ms` aggregate tracking rate | Single-stream synchronous `HobotMotTracker.predict()` |
| Python/C++ parity | Exact match on `track_id`, `bbox`, `score`, `state`, and `disappeared` | Same JSONL sequence and config via `tests/compare_results.py` |

<a id="outputs"></a>
## Outputs

`benchmark.py` prints a JSON summary to stdout and optionally saves it to `--output`:

```json
{"frames_per_round": 72, "rounds": 20, "total_frames": 1440, "mean_ms": 0.0, "p95_ms": 0.0, "throughput_fps": 0.0}
```

<a id="reference-results"></a>
## Reference results

HobotMot runs purely on ARM64 CPU cores and depends on board CPU frequency and per-frame detection density. Run `python3 evaluator/benchmark.py` on your target RDK board (X5, S100, S100P, or S600) to record on-device `mean_ms`, `p95_ms`, and `throughput_fps`, and run `tests/compare_results.py` to confirm zero Python/C++ drift.

<a id="boundaries"></a>
## Supported evaluation scope

- Supports CPU latency benchmarking and Python/C++ output parity on any valid detection JSONL sequence.
- Full MOTA / IDF1 / HOTA benchmark scoring on external datasets (such as MOT17 or MOT20) requires exporting the JSON results to MOTChallenge text format and scoring with `TrackEval` or `py-motmetrics`.
