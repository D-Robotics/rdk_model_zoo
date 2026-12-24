# MediaPipe hands cover

ImageGen produced the original 1672 × 941 input using the saved prompt.
The X5 sample produced both 21-point predictions. The four boards share
one WebP rendered from that output. No evaluation images are included.

To reproduce, check out the Sample commit in `receipt.json`. From that
repository root on X5, set `COVER` to this folder and `O` to a fresh output
directory. Verify the downloaded hashes against the receipt.

```bash
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O"
python3 "$S/runtime/python/main.py" --target x5 --image "$COVER/input.png" \
  --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" \
  --output-dir "$O/prediction"
```

In Chromium, evaluate the function in `render.js` with an object containing
`input` (the PNG as a data URL) and `hands` (the parsed prediction array).
Decode the returned WebP data URL. The overlay preserves the pixel coordinates.
The test in `scripts/tests/test_hand_landmark_preview.py` verifies all five
file hashes and the two model hashes against the Web catalog.
