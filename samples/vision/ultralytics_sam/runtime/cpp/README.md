# Native single-box masks

Run from the repository root with OpenCV development files, the RDK SDK and matching ONNX Runtime headers and shared library. Set ORT_INCLUDE_DIR to the directory containing onnxruntime_cxx_api.h and ORT_LIBRARY to the library file. Select x5, s100, s100p or s600 with YOLO_TARGET. Use -DSAM_HOST_ONLY=ON for the OpenCV contract test alone.

```bash
src=samples/vision/ultralytics_sam/runtime/cpp
cmake -S "$src" -B build-sam -DCMAKE_BUILD_TYPE=Release -DYOLO_TARGET=s600 \
  -DORT_INCLUDE_DIR="$ORT_INCLUDE_DIR" -DORT_LIBRARY="$ORT_LIBRARY"
cmake --build build-sam -j1
(cd build-sam && ctest --output-on-failure)
img="$COCO/val2017/000000000139.jpg"
build-sam/sam_box export/encoder.onnx export/decoder.onnx "$img" 7.03 167.76 156.35 262.63 cpu.png
build-sam/sam_box "$ENCODER" export/decoder.onnx "$img" 7.03 167.76 156.35 262.63 board.png
for n in 1 2; do
  build-sam/sam_box "$ENCODER" export/decoder.onnx "$img" 7.03 167.76 156.35 262.63 "mask-$n.png" \
    "$n" "benchmark-$n.json" "$SOURCE_SHA256" "$(sha256sum build-sam/sam_box | cut -d' ' -f1)"
done
```

Use a new output path for each mask. Point ENCODER to the compiled encoder paired with the decoder. Check the export manifest and compiler input digests first. The CPU example runs both graphs on CPU for parity. Benchmarks require the compiled model and the SHA-256 of the source manifest in SOURCE_SHA256. Each stream owns a model, buffers and a single-threaded CPU decoder. Three rounds of 20 warmup and 200 timed frames per stream measure in-memory BGR plus XYXY box through the original-size binary mask. The runtime stage here includes the decoder. Report encoder-only hrt_model_exec measurements separately.
