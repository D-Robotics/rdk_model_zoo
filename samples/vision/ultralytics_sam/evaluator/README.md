# COCO val2017 box prompts

Use annotations/instances_val2017.json and val2017 under COCO. Process 5,000 images in sorted ID order. Each of 36,335 non-crowd annotations supplies one ground-truth box. Report the mean instance IoU and fraction reaching 0.50. These metrics depend on oracle boxes and cannot be compared with automatic mask AP. For shards supply --start and --count on evaluate. Score only complete runs. On boards pass identical --target and --compiled arguments to both commands. Use a separate output per artifact.

```bash
script=samples/vision/ultralytics_sam/evaluator/evaluate.py
python "$script" evaluate --model export --root "$COCO" --output results
python "$script" score --model export --root "$COCO" --output results
```

Pair the full CPU and board scores against the export and compiled encoder. Verify compiler provenance separately. This writes the accuracy section only.

```bash
python samples/vision/ultralytics_sam/evaluator/compare.py --reference results/metrics.json --board board-results/metrics.json --model export --compiled "$HBM" --target s100 --output accuracy.json
```
