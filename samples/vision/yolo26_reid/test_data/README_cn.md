[English](README.md) | 简体中文

# YOLO26 ReID · 测试数据

<a id="overview"></a>
## 示例输入

- `person.jpg`：单人 BGR 裁剪图，作为 Python 与 C++ 推理快速验证的默认 `--test-img` 输入。

为目标板卡准备好模型后，在样例目录（`samples/vision/yolo26_reid`）下执行：

```bash
bash model/download.sh --target x5
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/person.jpg --no-save
```
