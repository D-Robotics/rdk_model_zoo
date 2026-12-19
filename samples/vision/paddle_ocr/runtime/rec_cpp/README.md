# Standalone PP-OCRv6 medium recognition

From the repository root, compile on the target board. Set YOLO_TARGET to
x5, s100, s100p or s600. This executable shares the native DNN backend and
benchmark harness with the consolidated Ultralytics sample.

```sh
cmake -S samples/vision/paddle_ocr/runtime/rec_cpp -B build-rec -DYOLO_TARGET=s600 -DCMAKE_BUILD_TYPE=Release
cmake --build build-rec -j1
(cd build-rec && ctest --output-on-failure)
build-rec/ppocrv6_rec "$MODEL" "$CROP" "$DICTIONARY"
build-rec/ppocrv6_rec "$MODEL" "$CROP" "$DICTIONARY" 2 result.json "$SOURCE_SHA" "$EXE_SHA"
```

Use one decoded word crop and the same ppocrv6_dict.txt verified by
eval_v6_rec.py. The input must be unquantized FP32 BGR, NCHW 1×3×48×320.
The output must be FP32 1×40×18710. The executable resizes with preserved
aspect ratio up to 320 pixels, normalizes to [-1, 1], zero pads on the
right and uses greedy CTC with blank index zero. A separate model context
runs each stream. The example measures two streams. Use 1 for single-stream
timing. Pass the SHA256 of the source manifest including shared dependencies
and the executable SHA256. File I/O and dictionary loading are excluded.

Set REC_HOST_ONLY=ON in CMake to test preprocessing and decoding on a host
with OpenCV. This test does not validate an accelerator artifact.

For PP-OCRv5 Mobile, pass `--v5=path/to/characters.txt` as the third argument.
Use the dictionary from the same verified export, preserving duplicate entries.
For PP-LCNet x0.25 pass `--orientation` in place of a dictionary. This mode
resizes to 160 × 80 and uses RGB channel normalization. It returns 0 or 180 degrees.
The optional stream count, JSON and digest arguments are unchanged.
