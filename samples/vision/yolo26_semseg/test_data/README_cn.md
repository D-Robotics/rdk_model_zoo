[English](README.md) | 简体中文

# YOLO26 SemSeg · 测试数据

<a id="overview"></a>
## 示例输入

`bus.jpg` 是一张来自 [YOLO26 Depth](../../yolo26_depth/test_data/bus.jpg) 的 RGB 街景照片。Python 与 C++ 均默认使用它作为 `--test-img` 输入。

```text
test_data/
└── bus.jpg                 # Python 与 C++ 默认使用的街景图
```

将[下载的模型](../model/README_cn.md#preparation)放到 `model/<target>/` 后，在 `samples/vision/yolo26_semseg` 目录执行以下命令。

```bash
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```
