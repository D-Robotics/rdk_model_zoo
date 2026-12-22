# YOLOv9 instance segmentation

The export adapter uses the [Ultralytics package](https://github.com/ultralytics/ultralytics) and the original [YOLOv9 segmentation checkpoints](https://github.com/ultralytics/assets/releases/tag/v8.4.0). Keep the upstream [AGPL-3.0 license](licenses/Ultralytics-AGPL-3.0.txt) with the conversion instructions. The license text is from the Ultralytics 8.4.249 distribution.

The repository contains no checkpoints. The exporter verifies the complete SHA-256 before loading each local file.

| File | SHA-256 |
|---|---|
| `yolov9c-seg.pt` | `73c2ac85148fa6fa560ef9933f8931e40d0dbc8f8c7c0a6d165145b6e5713565` |
| `yolov9e-seg.pt` | `d7803f5946df2897c1746658bdc46c61c2de1a740ce740804f7099c8abbe660e` |
