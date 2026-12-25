English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Test Data

<a id="overview"></a>
## Example input

- `bus.jpg`: single RGB street scene (copied unchanged from [YOLO26 Depth](../../yolo26_depth/test_data/bus.jpg)), used as the default `--test-img` input for Python and C++ single-image verification.

Run from `samples/vision/yolo26_semseg` after placing a compiled artifact under `model/<target>/`:

```bash
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```
