# COCO val2017 框提示评测

COCO 下需有 annotations/instances_val2017.json 和 val2017。按图像 ID 排序遍历 5,000 张，每个非 crowd 实例用一个标注框，共 36,335 个。报告逐实例 IoU 均值及 IoU 达到 0.50 的比例。该协议依赖真值框，不能与自动分割 AP 横比。evaluate 可用 --start 和 --count 分片，完整后再计分。板端两步均追加相同的 --target 和 --compiled 参数。各产物分目录记录。

```bash
script=samples/vision/ultralytics_sam/evaluator/evaluate.py
python "$script" evaluate --model export --root "$COCO" --output results
python "$script" score --model export --root "$COCO" --output results
```
