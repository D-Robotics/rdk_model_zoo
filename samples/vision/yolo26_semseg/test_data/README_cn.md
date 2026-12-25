[English](README.md) | 简体中文

# YOLO26 SemSeg · 测试数据

<a id="overview"></a>
## 示例输入

- `bus.jpg`：单张 RGB 街景示例图（原样复用自 [YOLO26 Depth](../../yolo26_depth/test_data/bus.jpg)），作为 Python 与 C++ 单图验证的默认 `--test-img` 输入。

将编译产物放到 `model/<target>/` 后，在 `samples/vision/yolo26_semseg` 目录执行：

```bash
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```
