English | [简体中文](README_cn.md)

# Faster R-CNN person tracking latency

<a id="dataset"></a>
## Input video

Use one ordered clip of people walking. The reference workload contains 30 consecutive 1280×720 frames with about 7–9 active tracks. Prepare a similar clip from your own 1280×720 video with FFmpeg. Run all commands from `samples/vision/fasterrcnn/`.

```bash
ffmpeg -i /path/to/people.mp4 -frames:v 30 -an test_data/people.mp4
```

<a id="directory"></a>
## Directory structure

- `benchmark.py` runs the selected runtime with video encoding disabled.
- `README.md` and `README_cn.md` describe the timing method and reference results.
- `../test_data/people.mp4` is the clip you supply.

<a id="environment"></a>
## Environment

Preview commands on a host with Python 3.10 or newer. For measurements, copy the clip and [published model pair](../model/README.md#preparation) to the target board.

- Install the [Python tracking dependencies](../runtime/python/README.md#environment) for the Python run.
- For C++, install [OpenCV and the board SDK](../runtime/cpp/README.md#dependencies). Use CMake 3.16 or newer and a C++17 compiler.
- The reference SDKs are DNN 1.24.5 on X5 and DNN/UCP 3.13.6 with HBRT 4.7.5 on S100, S100P and S600.

<a id="command"></a>
## Benchmark commands

Preview the invocation without loading models or opening the video.

```bash
python3 evaluator/benchmark.py --dry-run --target x5
```

Run both implementations on X5. Substitute `s100`, `s100p` or `s600` for every `x5` on other boards. The model download needs network access and PyYAML 6.0.3. Skip it if the pair is already installed.

```bash
python3 model/download.py --target x5
python3 evaluator/benchmark.py --target x5 --video test_data/people.mp4
cmake -S runtime/cpp -B runtime/cpp/build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/cpp/build/x5 -j2
python3 evaluator/benchmark.py --target x5 --runtime cpp --video test_data/people.mp4
```

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--target` | string | All in preview | Required for measurement. Choose `x5`, `s100`, `s100p` or `s600`. |
| `--runtime` | string | `python` | Use `python` or the `cpp` binary in `runtime/cpp/build/<target>/`. |
| `--video` | path | `test_data/people.mp4` | Ordered input clip. |
| `--threads` | int | 1 | OpenCV thread count for conversion and resize. Choose 1, 2 or 4. |
| `--dry-run` | flag | off | Print command arrays as JSON and exit. |

For 30 frames, allow roughly 8–65 seconds of Python prediction or 1–7 seconds of C++ prediction, plus initialization and video decoding.

<a id="metrics"></a>
## Metrics

Each runtime processes the full clip once with `--no-encode`. Both means use wall time in milliseconds per decoded frame and exclude video decoding and encoding.

- `predict_ms_mean` covers preprocessing, PartA, CPU proposal selection and RoIAlign, PartB, box decoding, NMS and person tracking.
- `tracker_ms_mean` measures CPU association inside `predict`. It is already included in the prediction time.

<a id="outputs"></a>
## Outputs

Read the JSON report on standard output. Check `frames` against the clip length and divide `tracks_total` by `frames` for the mean active track count. The report includes the two model hashes and both timing fields. `result_path` is null because encoding is disabled.

<a id="reference-results"></a>
## Reference results

The [published Faster R-CNN benchmark](https://github.com/D-Robotics/rdk_model_zoo/blob/d7531c43ae710c28915d0d3af47ff27486b9399c/samples/vision/fasterrcnn/README.md#expected-results) uses the [MobileNetV3-Large-320-FPN pair](../model/frcnn_mbv3_320.json), a 320×320 canvas and up to 150 proposals. The 30-frame workload above used `--threads 1 --no-encode`. The same clip produced similar prediction times with 2 and 4 OpenCV threads.

| Board | Python predict (ms/frame) | C++ predict (ms/frame) | Python tracker (ms/frame) | C++ tracker (ms/frame) |
| --- | ---: | ---: | ---: | ---: |
| X5 8 GB | 2168.65 | 218.74 | 6.57 | 0.157 |
| S100 | 483.81 | 44.71 | 2.10 | 0.041 |
| S100P | 387.14 | 33.79 | 1.67 | 0.034 |
| S600 64 GB | 259.27 | 32.56 | 1.51 | 0.033 |

<a id="boundaries"></a>
## Comparison scope

Compare runs with the same clip, model hashes, SDK and thread count. Keep the detector and tracker defaults. These measurements cover single-stream person tracking latency. Detection accuracy and track identity metrics require labeled datasets.
