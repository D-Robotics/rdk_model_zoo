# C++ 单框掩码

在仓库根目录运行。依赖 OpenCV 开发包、RDK SDK 和匹配的 ONNX Runtime 头文件及动态库。ORT_INCLUDE_DIR 指向含 onnxruntime_cxx_api.h 的目录，ORT_LIBRARY 指向动态库文件。用 YOLO_TARGET 指定 x5、s100、s100p 或 s600。仅构建 OpenCV 测试时可用 -DSAM_HOST_ONLY=ON。

```bash
src=samples/vision/ultralytics_sam/runtime/cpp
cmake -S "$src" -B build-sam -DCMAKE_BUILD_TYPE=Release -DYOLO_TARGET=s600 \
  -DORT_INCLUDE_DIR="$ORT_INCLUDE_DIR" -DORT_LIBRARY="$ORT_LIBRARY"
cmake --build build-sam -j1
(cd build-sam && ctest --output-on-failure)
img="$COCO/val2017/000000000139.jpg"
build-sam/sam_box export/encoder.onnx export/decoder.onnx "$img" 7.03 167.76 156.35 262.63 cpu.png
build-sam/sam_box "$ENCODER" export/decoder.onnx "$img" 7.03 167.76 156.35 262.63 board.png
for n in 1 2; do
  build-sam/sam_box "$ENCODER" export/decoder.onnx "$img" 7.03 167.76 156.35 262.63 "mask-$n.png" \
    "$n" "benchmark-$n.json" "$SOURCE_SHA256" "$(sha256sum build-sam/sam_box | cut -d' ' -f1)"
done
```

每个掩码使用新路径。ENCODER 指向与解码器配套的编译产物，运行前核对导出清单和编译输入摘要。CPU 示例用两张浮点图核对掩码。性能测试需使用编译产物，并将源码清单的 SHA-256 赋给 SOURCE_SHA256。每路独立持有模型、缓冲区和单线程 CPU 解码器。每轮每路预热 20 帧、计时 200 帧，共三轮。从内存中的 BGR 图像和 XYXY 框开始，直到输出原图大小的二值掩码。此处 runtime 阶段含 CPU 解码，编码器单独使用 hrt_model_exec 测速并分别报告。
