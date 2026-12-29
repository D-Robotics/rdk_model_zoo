English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Test Data

<a id="overview"></a>
## Example input

`bus.jpg` is an RGB street scene copied from [YOLO26 Depth](../../yolo26_depth/test_data/bus.jpg). Both Python and C++ use it as the default `--test-img` input.

```text
test_data/
└── bus.jpg                 # Default street scene for both runtimes
```

After [downloading the model](../model/README.md#preparation) into `model/<target>/`, run the following command from `samples/vision/yolo26_semseg`.

```bash
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```
