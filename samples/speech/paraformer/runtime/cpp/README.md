English | [简体中文](README_cn.md)

# Paraformer native inference

[Sample overview](../../README.md)

This directory provides the native S100 executable and launcher, CPU CIF/text
kernels, three-model application composition, UCP SDK adapter, production preflight
and prepared-manifest/NPY reader. Build and run it on S100 with the matching
board SDK as described below. The Python frontend can prepare feature files for
the native pipeline; C++ runs the three published stages, CPU CIF and source
text decoding.

<a id="overview"></a>
## C++ inference

Transcribe 16 kHz audio on S100 with the encoder, predictor and decoder HBMs. CPU CIF joins the predictor output to the decoder input; the native program writes text and per-stage timings.

<a id="directory"></a>
## Directory structure

```text
cpp/
├── inc/  # cif.hpp (CIF contract), pipeline.hpp (stages/preflight/decode/Pipeline/SdkRunner), cli.hpp (arguments, vocabulary, manifest/NPY reader, run workspace)
├── src/  # cif.cpp, pipeline.cpp (preflight + UCP adapter + three-stage model), cli.cpp (arguments/vocabulary/features/report), main.cpp
├── tests/  # Automated tests
├── CMakeLists.txt  # Build options
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── launcher.py  # Python script
├── native_report.py  # Python script
└── run.sh  # Run the sample
```

<a id="supported-boards"></a>
## Supported boards

| Target | Status | Reason |
| --- | --- | --- |
| S100 | supported | Three published HBM models; native pipeline and launcher |

<a id="dependencies"></a>

<a id="environment"></a>
## Environment

The numerical library requires CMake 3.18 or newer and a C++17 compiler. It does
not include vendor SDK, JSON, NumPy, Torch or audio-library headers. Host builds
run on macOS arm64 with Apple Clang. Real frontend generation
uses the separately documented [Python environment](../python/README.md#environment).

<a id="build"></a>
## Build the numerical library

From repository root, using a new build directory:

```bash
cmake -S samples/speech/paraformer/runtime/cpp -B /tmp/rdk-paraformer-core -DRDK_TARGET=s100 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/rdk-paraformer-core -j 2
```

The build produces the `paraformer_pipeline` static library for application integration.

<a id="run"></a>

<a id="quickstart"></a>
## Run the native sample

Run from the repository root. The launcher needs Python, NumPy and PyYAML. Prepare the S100 models and matching UCP SDK before launching. Generate features in the [FunASR environment](../python/README.md#environment).

Preview the declared model set and native command on any host:

```bash
PYTHON=python bash samples/speech/paraformer/runtime/cpp/run.sh --list-models
PYTHON=python bash samples/speech/paraformer/runtime/cpp/run.sh --target s100 --dry-run
```

With the FunASR interpreter active, prepare the two bundled WAVs. This CPU step
works without a board or downloaded stage models; audio preprocessing reads the
pinned CMVN file `model/am.mvn`, which is bundled with the checkout and checked
against its recorded SHA-256. The output directory must be new:

```bash
python samples/speech/paraformer/runtime/python/main.py --target s100 --preprocess-only --output-dir outputs/paraformer_features
```

On S100, explicitly prepare the published package and run the real native backend.
The following commands require the model download/board environment:

```bash
bash samples/speech/paraformer/model/download_model.sh --target s100
PYTHON=python bash samples/speech/paraformer/runtime/cpp/run.sh --target s100 --build --manifest outputs/paraformer_features/prepared-manifest.json
```

`--build` configures Release with real SDK, I/O and CLI enabled,
then builds `runtime/cpp/build/s100/paraformer_demo`. Provide SDK/JSON dependencies
as described below; CMake errors are retained. On later runs omit `--build` to use
that binary, or provide `--binary /absolute/path/to/paraformer_demo`. Choose a new
output directory per run. Prefix selection uses `--max-utts 1`; zero means all.

<a id="parameters"></a>
### Launcher options

| Option | Default / behavior |
| --- | --- |
| `--target` | `auto` reads actual local identity; choices auto/x5/s100/s100p/s600, only S100 has published assets |
| `--list-models` | List model artifacts; auto lists the declared S100 set, all listed S100 artifacts |
| `--dry-run` | Preview only; requires explicit target; mutually exclusive with list |
| `--manifest` | `outputs/paraformer_features/prepared-manifest.json` |
| `--vocab-file` | `samples/speech/paraformer/model/s100/tokens.json` |
| `--max-utts` | 0 = all; positive prefix count, negative values rejected |
| `--output-dir` | `outputs/paraformer_cpp`; must not already exist |
| `--build` | Explicit configure/build; mutually exclusive with binary override |
| `--binary` | Otherwise the sample's `build/s100/paraformer_demo` |
| `--encoder-model-path`, `--predictor-model-path`, `--decoder-model-path` | Published model paths by default; overrides require all three paths and all three matching asset IDs |
| `--encoder-asset-id`, `--predictor-asset-id`, `--decoder-asset-id` | Exact IDs in the preflight table; supply all three or none |
| `--help` | Show parser help; no SDK/model loading |

Relative launcher arguments resolve from invocation cwd; child commands run at
repository root with absolute paths. `PYTHON` selects the launcher's interpreter.
Preprocessing is explicit: this launcher consumes prepared features and never
silently recomputes them or modifies the manifest.

The direct executable accepts `--help`; otherwise `--target s100`, `--manifest`,
`--vocab-file`, `--output-dir`, and each stage's `--<stage>-model-path`,
`--<stage>-asset-id`, `--<stage>-sha256` are required. Only `--max-utts` defaults to
0. The launcher derives those hashes from actual selected files and forwards the
complete arguments; manual direct invocation must supply all of them. Duplicate,
unknown or missing options fail with rc=2. There is no direct auto/list/dry-run.

### Results, logs and failures

A successful launcher run returns rc=0 and creates:

- `launch-report.json`: selected publication IDs, publisher versus observed
  digests, binary digest, exact child argv/cwd/UTC times, status and result digest.
- `configure.*.log`, `build.*.log` when building, `binary-help.*.log` and
  `native.*.log`: complete stdout/stderr per launched process.
- `result/result.json`: target/backend, three model digests and full physical
  tensor metadata, manifest/vocabulary identity and per-utterance results.

Per-utterance records retain input annotations/reference text, feature digest,
valid/original frames, truncation, recognized text, token IDs/count, decoder
execution and stage timings.
Stage timing excludes frontend, file I/O and other work outside the runner/CIF
calls. Exact-empty CIF skips decoder with zero IDs/text and null decoder timing.

Construct `paraformer::Pipeline` with the verified model group and preflight callback, then call `pipeline.predict(features, item.valid_frames)` per utterance. `RunWorkspace` (`inc/cli.hpp`) manages the output directory and writes `result.json` or `failed.json`.

Use a new output directory for each run. Argument and preflight errors before directory creation return code 2 and print to stderr. Later native failures write partial records, the current utterance and the error to `result/failed.json`. The launcher keeps logs for failed builds and runs. Report write errors appear on stderr.

`inference_attempted` becomes true before the pipeline call. Read `inference_executed` as follows.

- `false` before the first call
- `null` if the first call failed partway through
- `true` once at least one utterance completed

The launcher checks the exit code, result files, model tensor metadata and input/model/vocabulary digests before reporting success.

## Build options and current entry points

| Option | Default | Effect |
| --- | --- | --- |
| `RDK_TARGET` | `s100` | Only S100 is supported. The launcher passes this target explicitly. |
| `PARAFORMER_BUILD_CLI` | `OFF` | Build `paraformer_demo`; requires both SDK and I/O options enabled |
| `PARAFORMER_BUILD_IO` | `OFF` | Enable the manifest/NPY reader and CLI (nlohmann JSON) |
| `PARAFORMER_BUILD_SDK` | `OFF` | Compile the UCP adapter into `paraformer_pipeline` using actual vendor headers/libraries |
| `CMAKE_BUILD_TYPE` | CMake default | Examples use `Release` |

The complete CLI and launcher flags are described below. In an embedding CMake project, add this directory
with `add_subdirectory` and link `paraformer_pipeline`; its public include path
contains `pipeline.hpp` and `cif.hpp`. Do not compile this numerical library with
fast-math: float32 operation order is part of source parity. Clang/GNU builds
explicitly disable floating-point contraction for the library.

<a id="interface-lifecycle"></a>

<a id="stage-io"></a>
## Numerical and stage contracts

All vectors represent contiguous flattened batch-one tensors. Float arrays are
owned; inputs are not modified. Shapes and finite values are checked before use.

| Interface | Inputs | Result |
| --- | --- | --- |
| `cif` | weights 401, hidden 401×512, explicit valid frames 0–400 | acoustic 100×512, int32 count capped at 100 |
| `decode` | logits 100×8404, count 0–100, 8,404 unique nonempty ordered strings | text and selected IDs |
| encoder callback | features 400×560 | context 400×512 |
| predictor callback | context 400×512 | weights 401 and hidden 401×512 |
| decoder callback | context, acoustic, int32 count, zero bias 512 | logits 100×8404 |

CIF masks weights at/after valid_frames before accumulation. No-fire input returns
zero acoustic values/count; the first 100 emissions are retained. It preserves
source float64 cumulative sums rounded to float32 and one fire per time step.
It is not a general multi-fire integrator for weights above one. Native CIF has
no implicit unmasked calibration mode.

Greedy text decoding uses the valid token prefix and first ID on equal scores,
filters tokens enclosed by `<...>`, removes every `@@` and concatenates without
separators. Repeated tokens remain repeated; it is not CTC. Returned IDs retain
special tokens that text rendering filters out. All logit rows are required to be
finite, even if the valid count uses only a prefix.

`Pipeline(encoder, predictor, decoder, vocabulary).predict(features, valid_frames)`
composes the model stages with CPU CIF.
It requires valid_frames 1–400, executes encoder → predictor → CIF → decoder, and
bypasses decoder when CIF count is zero. Callables must return owned raw arrays
synchronously. DecoderInput references are only valid during the callback; do not
retain them. The caller must keep any captured SDK resources alive and coordinate
access if they are not thread-safe. The supplied callbacks manage SDK resources and model execution.

A second native construction `Pipeline(models, preflight, vocabulary)` owns all
three stage `SdkRunner`s itself: it selects one artifact per stage from the verified
`ModelGroup`, wires the stage callables to those runners and exposes their observed
tensor metadata through `metadata(stage)`. It is the construction `main.cpp` uses;
application code passes the verified group plus the `make_preflight` gate and calls
`predict` per utterance. Runner construction, board selection and SDK setup stay
inside the model, not at the call site. In SDK-free library builds the native
construction rejects at runtime with an explicit transport error.

<a id="results-interpretation"></a>

<a id="results"></a>
## Results and timings

`Prediction` contains text, token IDs/count, `decoder_executed` and `Timings`.
Encoder/predictor/CIF milliseconds are numeric; decoder milliseconds are an
`std::optional<double>` and remain absent on bypass. A failed stage throws and
does not return a successful prediction. Wrong frontend geometry/frame count
fails before model callbacks; wrong encoder output fails before predictor.

Stage timings cover runner calls and CPU CIF. Measure frontend work, file I/O, external validation and text rendering separately. See the [evaluation guide](../../evaluator/README.md#reference-results) for S100 latency and CER.

<a id="integration-example"></a>
## Runnable numerical API example

After the build above, still from repository root:

```bash
cat > /tmp/rdk-paraformer-core/example.cc <<'CPP'
#include "pipeline.hpp"
#include <iostream>
int main() {
    std::vector<float> weights(401, 0.f), hidden(401 * 512, 0.f);
    weights[0] = .75f; weights[1] = .75f; weights[2] = .5f;
    for (int h = 0; h < 512; ++h) {
        hidden[h] = 2.f; hidden[512+h] = 6.f; hidden[1024+h] = 10.f;
    }
    const auto result = paraformer::cif(weights, hidden, 3);
    std::cout << result.token_count << " " << result.acoustic[0] << " "
              << result.acoustic[512] << "\n";
}
CPP
c++ -std=c++17 -Isamples/speech/paraformer/runtime/cpp/inc /tmp/rdk-paraformer-core/example.cc /tmp/rdk-paraformer-core/libparaformer_pipeline.a -o /tmp/rdk-paraformer-core/example
/tmp/rdk-paraformer-core/example
```

Expected output is `2 3 8`. The default two WAVs can already be converted to features through the Python
`--preprocess-only` command; the optional feature I/O library below reads that prepared manifest in C++.

<a id="troubleshooting"></a>
## Troubleshooting


If loading reports a tensor mismatch, check the model names, shapes, types and strides against the tables below. For a board or artifact mismatch, follow [preflight](#preflight).

<a id="sdk-adapter"></a>
## S100 SDK adapter

For board inference, enable `PARAFORMER_BUILD_SDK=ON`. This sets `PARAFORMER_ENABLE_UCP=1` and selects the UCP stack for `paraformer_pipeline`. Install the S-series headers `dnn/hb_dnn.h`, `hb_ucp.h`, `hb_ucp_sys.h` and libraries `dnn` and `hbucp` before configuration.

From the repository root, configure a separate SDK build directory.

```bash
cmake -S samples/speech/paraformer/runtime/cpp -B /tmp/rdk-paraformer-sdk -DRDK_TARGET=s100 -DPARAFORMER_BUILD_SDK=ON
cmake --build /tmp/rdk-paraformer-sdk -j 2
```

For a nonstandard SDK prefix, set `CMAKE_PREFIX_PATH` or specify the cache entries `PARAFORMER_DNN_INCLUDE`, `PARAFORMER_UCP_INCLUDE`, `PARAFORMER_UCP_SYS_INCLUDE`, `PARAFORMER_DNN_LIBRARY` and `PARAFORMER_UCP_LIBRARY`.

Construct `SdkRunner(SdkModel{path, "s100", Stage::Encoder}, preflight)` separately
for each stage. The callback is mandatory and runs before any SDK call; it must
reject wrong local board identity and a mismatched stage/publication/model digest.
Use the `make_preflight` factory below to create this callback. The launcher below wires this into the complete native CLI. Each artifact must contain
exactly one named model. The runner binds physical names independently of order:

| Stage | Input roles → physical names | Output roles → physical names |
| --- | --- | --- |
| encoder | features → `speech` | context → `/encoder/after_norm/Add_1_output_0` |
| predictor | context → `/encoder/after_norm/Add_1_output_0` | alphas → `/predictor/Add_output_0`; hidden → `/predictor/Concat_5_output_0` |
| decoder | context → encoder context name; count → `token_num`; bias → `bias_embed`; acoustic → `onnx::Shape_8609` or `shape_8609` | logits → `logits`; optional count → `token_num` |

Shapes are those in the stage table above. The count uses int32; all other tensors
use float32. Physical quantization, unknown/duplicate roles, both acoustic aliases
at once, extra tensors, wrong dimensions, overlapping/misaligned byte strides or
insufficient allocation are rejected. The optional decoder count output is
validated and returned when present. No manual dequantization is added.

`RawTensors` maps semantic roles to `variant<vector<float>, vector<int32_t>>`. Float inputs must be finite and the count must be in 0–100.

1. `infer` validates all inputs, clears padding, copies values using physical byte strides and cleans input caches.
2. It runs one synchronous model call with default priority on any BPU core, invalidates output caches and returns owned compact arrays.
3. The pipeline checks raw outputs for finite values before numerical use. Later calls preserve earlier results. Use one runner serially or guard it with a lock.

This complete embedding function compiles against the public header. It requires
caller-provided model group/vocabulary and validated features; it constructs the
real preflight callback itself. Call it from your board application:

```cpp
#include "pipeline.hpp"
#include <algorithm>
#include <utility>
std::vector<float> encode_features(const paraformer::ModelGroup &models,
                                  const std::string &vocabulary,
                                  const std::vector<float> &features) {
    auto verify = paraformer::make_preflight(models, vocabulary);
    const auto encoder_model = std::find_if(models.begin(), models.end(),
        [](const auto &a) { return a.model.stage == paraformer::Stage::Encoder; });
    paraformer::SdkRunner encoder(encoder_model->model, std::move(verify));
    auto outputs = encoder.infer({{"features", features}});
    return std::move(std::get<std::vector<float>>(outputs.at("context")));
}
```

The adapter uses `utils/c_utils/inc/dnn_raii.hpp` to manage the packed model, cached tensors and synchronous UCP tasks. Each decoder invocation binds all four input descriptors.

<a id="preflight"></a>
## Three-model preflight

The preflight checks are part of `paraformer_pipeline` (`src/pipeline.cpp`);
linking the model library provides them. `ModelGroup` is an array of three `ModelArtifact`
records. Each record contains `SdkModel{path, "s100", stage}`, `asset_id`, and a
64-digit expected SHA-256. Order is arbitrary; exactly one encoder, predictor and
decoder is required. `expected_asset_id(stage)` returns the fixed publication ID:

| Stage | Asset ID |
| --- | --- |
| Encoder | `s:paraformer:s100/paraformer_large_encoder_400x560_s100.hbm` |
| Predictor | `s:paraformer:s100/paraformer_large_predictor_400x512_s100.hbm` |
| Decoder | `s:paraformer:s100/paraformer_large_decoder_400x512_s100.hbm` |

Pass the vocabulary path separately. Its required SHA-256 is
`2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127`.
Use observed model digests captured during package preparation for reproducible
file identity. The publisher does not record model digests, so a local expected
digest binds the local bytes; shape/type/name validation still runs at load.
Replace the expected digest only after re-preparing the package, never to
silence a mismatch.

`make_preflight(group, vocabulary)` reads actual local identity through the shared
platform reader and immediately verifies the entire group before any runner is
constructed. S100P board aliases override a generic S100 SoC identity. Unknown
identity, other targets, wrong stage/asset IDs, duplicate stages, missing/empty or
non-regular files, symbolic/hard-link aliases between stages, changed model bytes
and a different vocabulary fail. Hex model digests are case-insensitive.

The returned callback validates the runner's stage/target/path and rechecks local
identity plus all three model digests and vocabulary before each model load.
Thus a bad decoder file is caught before encoder is loaded. Rechecking incurs
three-file hashing at factory creation and at each runner construction, not at
every inference. Keep artifacts unchanged throughout loading and execution;
preflight does not lock files against concurrent replacement.

`verify_group(group, vocabulary, actual)` checks a group against an explicit board identity. Use `make_preflight` for deployment so the board identity is read from the local system.

<a id="prepared-features"></a>
## Read Python-prepared features

The prepared-manifest/NPY reader lives in `src/cli.cpp` (declared in `cli.hpp`)
and reads the actual `prepared-manifest.json` and `.npy`
files produced by the [Python `--preprocess-only` flow](../python/README.md).
It does not recompute or approximate FunASR features, resample audio, load models
or modify the original manifest. Install/provide the nlohmann JSON header library
first (version 3.11.3); NumPy is needed for feature generation, not by this C++
reader. No dependency is installed by CMake. For a nonstandard header location,
set `CMAKE_PREFIX_PATH` or `-DPARAFORMER_JSON_INCLUDE=/path/to/include`.

To read prepared features in your application, use:

```cpp
#include "cli.hpp"
std::vector<float> first_features(const std::string &manifest) {
    const auto items = paraformer::load_prepared_manifest(manifest, 1);
    return paraformer::load_features(items.front());
}
```

Compile `src/cli.cpp` with the `paraformer_pipeline` model library and the nlohmann
JSON include in your CMake application . For full inference pass the
selected item's `valid_frames` alongside its loaded values to `Pipeline::predict`;
never substitute 400 for a short utterance. The example returns only values to
illustrate reading and does not execute a model.

`load_prepared_manifest(path, max_utts=0)` returns `FeatureItem` records. Zero means
all records; a positive value selects the first N. The entire manifest is checked
structurally before prefix selection. Only selected feature files need exist when
loaded. `feature_file` resolves relative to the manifest directory (absolute paths
are also accepted), independently of later cwd changes. Records require:

| Field | Contract |
| --- | --- |
| `utt_id` | Unique nonempty filename stem; no slash, backslash, NUL, dot/dot-dot or surrounding ASCII whitespace |
| `feat_length` | Required integer 1–400 |
| `original_frames` | Positive integer, at most the C++ signed-int limit |
| `truncated` | Boolean equal to `original_frames > 400` |
| `feature_file` | Nonempty path to a regular NPY file |
| `feature_sha256` | 64 hex digits; must match bytes read, case-insensitive |
| `text` | Optional reference string, not recognized output |

`feat_length` must equal `min(original_frames, 400)`. Unknown annotation fields are
preserved in `original_record_json`, a semantic JSON serialization (not the
original whitespace). `reference_text` is an optional string. FeatureItem also
provides the resolved path, normalized digest and explicit frame/truncation fields.
A user-supplied digest identifies the local bytes; record the frontend version
alongside the digest when comparing runs.

`load_features(item)` hashes and parses the same bytes and returns a compact vector of 224,000 floats. A malformed or changed file raises an exception.

- Supply NPY 1.0, 2.0 or 3.0, C-order `[1,400,560]` and float32 with explicit byte order (`<f4` or `>f4`). Conversion preserves values. Padding must also be finite.
- Headers up to 64 KiB accept either quote style and any key order. The parser treats headers as data and rejects duplicate or unknown keys, trailing syntax or bytes and truncated payloads.
