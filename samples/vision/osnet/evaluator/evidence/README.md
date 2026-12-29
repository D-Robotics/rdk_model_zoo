# OSNet measurement files / OSNet 测量文件

See the [reference results](../README.md#reference-results) or [中文参考结果](../README_cn.md#reference-results) for the tables, metric definitions and timing conditions.

## X5 · 2026-10-29

- [Conversion report](2026-10-29-report.zh-CN.md) and [normalized retrieval](normalized-retrieval.json) cover the three X5 BINs and 19,281 Market1501 images.
- [Artifact and fixture checksums](2026-10-29-readback.json) identify the model and input files in [the X5 bundle](../../model/artifacts.json).
- [X5 measurements](x5-readback/) include 32 fixed crops per variant, maximum raw feature error 0, 12 additional crop sizes and 32/32 matching Python reference inputs.
- [Export metadata](export.json) identifies the initial `[1,512]` ONNX graph. The spatial-head export uses a different graph. See [conversion](../../conversion/README.md) for the checkpoint, source hashes and toolchain.

原始转换环境为 X5 OE v1.2.8-py310、hb_mapper 1.24.3、HBDK 3.49.15。校准集包含 128 张 Market1501 训练图，seed=20261029。

原始板端环境为 RDK X5 V1.0、libdnn 1.24.5、HBRT 3.15.55.0。BPU 频率为 996 MHz，CPU 策略为 `schedutil`。

## X5 and S-series · 2026-10-30

- [X5 late8](2026-10-30-acceptance.json) includes single- and two-stream measurements.
- [S100, S100P and S600](2026-10-30-s-series-acceptance.json) records separate HBM results per board.
- [Archive model identities](2026-11-02-archive-upload.json) map the research downloads to their file hashes.
