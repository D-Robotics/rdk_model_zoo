# DataComp B32 图搜文

<a id="overview"></a>
## 图搜文

在板端使用 DataComp 配置生成的 224×224 浮点输入图像模型。文本库包含按标注 ID 升序排列的 25,014 条 COCO 描述。运行前核对文本编码器和向量库摘要，确保与 Python 评测记录一致。

<a id="directory"></a>
## 目录

main.cpp 执行推理与测速，retrieval.hpp 负责图像预处理和文本排序，test.cpp 校验 CPU 端处理逻辑。

<a id="supported-boards"></a>
## 目标板卡

按 X5、S100、S100P 或 S600 选择对应的模型。部署前请确认该制品的发布状态。

<a id="dependencies"></a>
## 依赖

需要 CMake 3.16 及以上版本、C++17、OpenCV 和板端 DNN SDK。转换文本向量库需要 NumPy。

<a id="build"></a>
## 在 S100 上编译

```bash
cmake -S . -B build -DYOLO_TARGET=s100 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure
```

<a id="run"></a>
## 运行

```bash
python3 -c "import numpy as np; np.load('texts.npy', allow_pickle=False).astype('<f4').tofile('texts.f32')"
build/clip_rank "$MODEL" "$IMAGE" texts.f32
build/clip_rank "$MODEL" "$IMAGE" texts.f32 1 stream1.json "$SOURCE_SHA" "$EXE_SHA"
build/clip_rank "$MODEL" "$IMAGE" texts.f32 2 stream2.json "$SOURCE_SHA" "$EXE_SHA"
```

<a id="parameters"></a>
## 参数

MODEL 指向编译产物，IMAGE 指向可读取的图片。测速时依次追加路数（1 或 2）、JSON 路径、源码和可执行文件的 SHA-256。

<a id="interface-lifecycle"></a>
## 资源生命周期

启动时读取一次向量库。每路独立创建推理管线，程序退出时释放模型和缓冲区。

<a id="results-interpretation"></a>
## 结果解读

程序输出余弦相似度最高的十条描述的行号，从零开始，相同分数按行号排序。计时从内存中的 BGR 图像开始，包含缩放、中心裁剪、RGB 转换、板端图像编码、L2 归一化和全库排序。文件读取和预计算文本向量的耗时单独统计。两路共享只读向量库，各自持有模型句柄和输入输出缓冲区。
