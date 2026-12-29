English | [简体中文](README_cn.md)

# LiteAvatar audio-driven talking avatar

Offline rendering of an audio-driven talking avatar on the RDK S100, S100P
and S600: speech audio in, a composited avatar video out.

Sources: [HumanAIGC/lite-avatar](https://github.com/HumanAIGC/lite-avatar) (MIT)

[中文说明](README_cn.md)

<a id="overview"></a>
## Overview

The Python runtime processes one speech clip per `LiteAvatarPipeline.predict`
call. Each of the four HBM models follows `preprocess → infer → postprocess`.

- The frontend extracts Paraformer features using Kaldi fbank, 7/6 low-frame-rate
  stacking and CMVN. The audio encoder produces 50 hidden-state streams.
- Audio2mouth predicts mouth parameters in sliding 30-frame windows. The
  runtime crossfades overlapping fragments and applies a Butterworth filter.
- The face encoder builds a feature pyramid for each reference frame. The
  decoder uses it and the mouth parameters to generate the mouth image,
  which the renderer blends into the looping background with a feathered mask.
- The board VPU encodes H.264 video. FFmpeg muxes it with AAC audio in an
  MP4 file, then `ffprobe` checks that both tracks are present.

See the [runtime guide](runtime/python/README.md) for the CLI and Python API.

### Algorithm background

- HumanAIGC's LiteAvatar uses articulation information in the Paraformer
  hidden states to predict 32 mouth parameters per frame. The decoder uses
  InstanceNorm blocks and 2× upsampling to match the mouth to the current pose.
- All four models request INT16 quantization for every node. The compiler
  assigns other precisions to a few operations. The decoder's 21-node
  `run_on_cpu` list keeps normalization in FP32. See the
  [conversion guide](conversion/README.md).

<a id="directory"></a>
## Directory structure

```text
lite_avatar/
├── conversion/  # Export, transforms, calibration and compile configs
├── evaluator/  # Frame-level output quality comparison
├── model/  # Published artifact identities, preparation and verification
├── runtime/  # Python inference (main.py, cli.py, spec.py, avatar.py, frontend.py, media_worker.py)
├── test_data/  # Bundled example audio; avatar data preparation
├── tests/  # Host tests (SDK doubles, no board needed)
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── requirements-host.txt  # Host-side Python dependencies
```

<a id="support-matrix"></a>
## Support matrix

The Python runtime supports S100, S100P and S600. All three use the VPU for
H.264 background decoding and video encoding. X5 is unsupported. See the
[per-target model and video settings](evaluator/README.md#runtime-configurations).

Place the matching `encoder`, `audio2mouth`, `net_encode` and `net_decode`
files under `model/<target>/`. Follow [model preparation](model/README.md)
to use a local bundle or compile the four models yourself.

<a id="prerequisites"></a>
## Prerequisites

- The four HBM artifacts prepared under `model/<target>/` — from a local
  bundle or self-compilation, verified per
  [model preparation](model/README.md) (`verify.py --target <t>`).
- The avatar data directory extracted from the pinned upstream
  `sample_data.zip` per [test data](test_data/README.md) (default location:
  `test_data/preload`), plus the **one-time host background preparation**:
  the bundled `bg_video.mp4` is MPEG-4 Part 2 and must be transcoded once
  on a host into `bg_video.h264` + its `bg_video.json` sidecar
  ([runtime background preparation](runtime/python/README.md#background-prep)).
- The board stack in [runtime/python/README.md](runtime/python/README.md)
  (`hbm_runtime`, `hobot_vio`, Torch 2.3.1/torchaudio, NumPy, SciPy,
  Pillow, soundfile), the system `liblz4`, and `ffmpeg` (with `ffprobe`)
  on PATH — required for video output; only `--no-encode` runs without it.

<a id="quickstart"></a>
## Quick start

Commands run from the repository root. Steps 1–2 prepare the data on a
host with FFmpeg; steps 3–4 run on the board with the prepared data copied
over.

On the host:

```bash
# 1. Download and verify the avatar data (one-time, ~5 MB)
#    success: shasum prints "sample_data.zip: OK"
cd <anywhere>
wget https://github.com/HumanAIGC/lite-avatar/raw/5b7ec850945e03d56fb290b05fb68440c359fa86/data/sample_data.zip
echo "d1c77b2df48b7fd7f19e6eef52bc5107e3131dd9777162faf2576f9451f69d7b  sample_data.zip" | shasum -a 256 -c -
unzip sample_data.zip -d <repo>/samples/vision/lite_avatar/test_data/
cd <repo>

# 2. Prepare the background once (the script only reads the original .mp4)
#    success: bg_video.h264 + bg_video.json sit in test_data/preload/
python3 samples/vision/lite_avatar/test_data/prepare_background.py \
    --data samples/vision/lite_avatar/test_data/preload
```

Copy the prepared avatar data (including `bg_video.h264` and
`bg_video.json`) and the model artifacts to the board, then on the board:

```bash
# 3. Verify the artifact set (add --target s100p / s600 as needed)
#    success: verify.py exits 0 and prints each digest match
python3 samples/vision/lite_avatar/model/verify.py --target s100

# 4. Render the bundled example utterance
#    output: outputs/lite_avatar/avatar.mp4 (166 frames @ 30 fps, audio muxed)
#    success: exit code 0 and the "Video written" summary line
bash samples/vision/lite_avatar/runtime/python/run.sh --target s100 \
    --audio samples/vision/lite_avatar/test_data/asr_example.wav
```

`--target` selects the artifact set and must match the board (`s100p` /
`s600` on the other boards); `--encoder auto` (the default) resolves to
the VPU H.264 encoder on every supported target, and `--no-encode`
renders without writing.

<a id="expected-results"></a>
## Expected results

The run prints the audio/renderer phase timings, the render rate
(`Rendered 166 frames ... in ...s (... fps)`) and `Video written:
outputs/lite_avatar/avatar.mp4 (encoder: hardware)`, then exits 0. The
output is a decodable H.264 MP4 of the avatar's geometry (background loop
with the animated mouth ROI) at 30 fps with the input audio muxed. Missing
artifacts fail with exit code 2 and the preparation pointers; a
self-compiled set runs through `--models-manifest` as described in
[model preparation](model/README.md).

Output quality is measured against a reference render with
[evaluator/evaluate_frames.py](evaluator/evaluate_frames.py); artifact-level
validation of a self-compiled set is described in
[conversion](conversion/README.md#validation).

See [performance results](evaluator/README.md#performance) for render rates,
end-to-end times and timing boundaries on the bundled 166-frame clip.

<a id="entry-points"></a>
## Entry points

- Model preparation: [model/README.md](model/README.md)
- Python runtime: [runtime/python/README.md](runtime/python/README.md)
- Conversion: [conversion/README.md](conversion/README.md)
- Evaluation: [evaluator/README.md](evaluator/README.md)
- Test data: [test_data/README.md](test_data/README.md)

<a id="license"></a>
## License

- Sample code follows the repository's top-level Apache-2.0 license.
- The upstream [lite-avatar](https://github.com/HumanAIGC/lite-avatar) revision
  `5b7ec850945e03d56fb290b05fb68440c359fa86` uses the MIT license. See
  [LICENSE-LiteAvatar](LICENSE-LiteAvatar) for the full text.
- The conversion scripts use the vendored FunASR frontend for CMVN (`am.mvn`).
  Its MIT terms appear in [conversion/LICENSE-FunASR](conversion/LICENSE-FunASR).
- The ModelScope Paraformer package distributes `test_data/asr_example.wav`
  under Apache-2.0. See [test_data/README.md](test_data/README.md).
- The ModelScope [HumanAIGC-Engineering/LiteAvatarGallery](https://modelscope.cn/models/HumanAIGC-Engineering/LiteAvatarGallery)
  model card lists no license for the weights. Download and prepare them
  separately as described in the [conversion guide](conversion/README.md).
