# DataComp B32 image-to-text retrieval

<a id="overview"></a>
## Image retrieval

Build on the target board. The image model is the 224×224 float featuremap input
from the DataComp recipe. The caption index uses all 25,014 COCO captions in
ascending annotation-ID order. Verify the text encoder and gallery digests
against the Python evaluation receipt before use.

<a id="directory"></a>
## Files

main.cpp runs inference and timing. retrieval.hpp prepares images and ranks captions. test.cpp checks the CPU contract.

<a id="supported-boards"></a>
## Target boards

Use the matching X5, S100, S100P or S600 model. Check the release status of each artifact before deployment.

<a id="dependencies"></a>
## Dependencies

Use CMake 3.16+, C++17, OpenCV and the board DNN SDK. Gallery conversion requires NumPy.

<a id="build"></a>
## Build on S100

```bash
cmake -S . -B build -DYOLO_TARGET=s100 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure
```

<a id="run"></a>
## Run

```bash
python3 -c "import numpy as np; np.load('texts.npy', allow_pickle=False).astype('<f4').tofile('texts.f32')"
build/clip_rank "$MODEL" "$IMAGE" texts.f32
build/clip_rank "$MODEL" "$IMAGE" texts.f32 1 stream1.json "$SOURCE_SHA" "$EXE_SHA"
build/clip_rank "$MODEL" "$IMAGE" texts.f32 2 stream2.json "$SOURCE_SHA" "$EXE_SHA"
```

<a id="parameters"></a>
## Parameters

Set MODEL to the compiled model and IMAGE to a readable image. For timing, append the stream count (1 or 2), JSON path, source SHA-256 and executable SHA-256.

<a id="interface-lifecycle"></a>
## Resource lifecycle

Load the gallery once. Each stream owns a pipeline and releases its model and buffers when the process exits.

<a id="results-interpretation"></a>
## Interpreting results

The output lists ten zero-based caption rows in descending cosine similarity,
with ties broken by row index. Timing starts at an in-memory BGR image and
includes resizing, center crop, RGB conversion, the board image encoder, L2
normalization and ranking the entire precomputed gallery. Text encoding and
file loading are offline steps. Measure text encoding separately if the gallery
changes online. The gallery is shared read-only. Each stream owns a model handle
and its input and output buffers.
