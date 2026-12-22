# COCO val2017 框提示评测

COCO 下需有 annotations/instances_val2017.json 和 val2017。按图像 ID 排序遍历 5,000 张，每个非 crowd 实例用一个标注框，共 36,335 个。报告逐实例 IoU 均值及 IoU 达到 0.50 的比例。该协议依赖真值框，不能与自动分割 AP 横比。evaluate 可用 --start 和 --count 分片，完整后再计分。板端两步均追加相同的 --target 和 --compiled 参数。各产物分目录记录。

```bash
script=samples/vision/ultralytics_sam/evaluator/evaluate.py
python "$script" evaluate --model export --root "$COCO" --output results
python "$script" score --model export --root "$COCO" --output results
```

用导出清单及编译后的编码器核对主机与板端全量评测。该命令仅生成精度字段，提交前还需校验编译来源。

```bash
python samples/vision/ultralytics_sam/evaluator/compare.py --reference results/metrics.json --board board-results/metrics.json --model export --compiled "$HBM" --target s100 --output accuracy.json
```
