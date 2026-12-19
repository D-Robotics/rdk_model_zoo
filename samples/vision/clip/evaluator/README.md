English | [简体中文](README_cn.md)

# Evaluator — CLIP image-text matching

This directory documents the validation path for the CLIP model pair. No published benchmark table exists, so no latency or accuracy values are given.

<a id="dataset"></a>
## Dataset

The default validation input is `samples/vision/clip/test_data/dog.jpg` with prompts `a diagram` and `a dog`. The BPE vocabulary ships with the runtime at `samples/vision/clip/runtime/python/bpe_simple_vocab_16e6.txt.gz`. No larger evaluation dataset or preparation script is published.

```text
# cwd: repository root
samples/vision/clip/test_data/dog.jpg
samples/vision/clip/runtime/python/bpe_simple_vocab_16e6.txt.gz
# prompts: a diagram,a dog
```

<a id="directory"></a>
## Directory structure

```text
evaluator/
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="environment"></a>
## Environment

Use board `hbm_runtime` on RDK X5 for the image encoder and CPU `onnxruntime` for the text encoder. Python dependencies are NumPy, OpenCV, `ftfy==6.3.1` and `regex==2026.9.10`; the vocabulary ships with the runtime.

<a id="command"></a>
## Evaluation Command

The validation entrypoints are `runtime/python/main.py` and `run.sh`. The explicit command below runs the sample and writes a user-selected image:

```bash
# cwd: repository root; prerequisites: both model assets prepared for X5
python3 samples/vision/clip/runtime/python/main.py \
  --target x5 \
  --test-img samples/vision/clip/test_data/dog.jpg \
  --texts "a diagram,a dog" \
  --img-save-path /tmp/clip-eval/inference.png
# expect: JSON scores/order and /tmp/clip-eval/inference.png; no published numeric benchmark
```

<a id="metrics"></a>
## Metrics

| Metric | Definition | Conditions |
| --- | --- | --- |
| Cosine similarity | Dot product of each text feature with the image feature divided by both L2 norms plus `1e-12`. | One image, N prompts, float32 features; scores remain in prompt order. |
| Rank order | Descending `argsort` of cosine scores. | NumPy argsort ordering; no cross-version tie-order guarantee. |

No latency, top-k, retrieval, or classification metric is published for this sample.

<a id="outputs"></a>
## Outputs

The runtime writes the annotated image exactly at `--img-save-path` and prints JSON `scores`/`order`.

<a id="reference-results"></a>
## Reference Results

CLIP validation is qualitative; for `dog.jpg`, the score for `a dog` should exceed the score for `a diagram`.

| Reference | Value | Conditions | Source |
| --- | --- | --- | --- |
| Dog prompt ranking | `a dog` ranks above `a diagram` | X5 pair, bundled BPE, `dog.jpg`, cosine ranking | X5 platform source evaluator README |

<a id="boundaries"></a>
## Scope

- No standalone dataset evaluator or published benchmark is provided.
- The text encoder is CPU ONNX and requires ONNX Runtime on the board.
- This sample covers image-text similarity only; no C++ path, training, or text-generation task is included.

## License

Evaluator documentation follows the repository [LICENSE](../../../../LICENSE), Apache-2.0.

### COCO captions retrieval

Use the [COCO validation images and captions](https://cocodataset.org/#download) from 2017. Run at the repository root with a verified DataComp export.

```bash
python -m samples.vision.clip.evaluator.retrieval --annotation captions_val2017.json \
  --images val2017 --image-model datacomp-s/image.onnx --text-model datacomp-s/text.onnx \
  --output retrieval-float
```

All 5,000 images and 25,014 caption records are ordered by ID. Ties preserve gallery order. Recall at 1, 5 and 10 counts any matching caption for an image and the owning image for a caption. Tokenization truncates to context length 77 with the end token retained. Reuse the CPU text features via `--cache retrieval-float` with the same caption file and text model. Select the target backend and image binary for board execution. This cache applies to retrieval scoring only.

### MobileCLIP2-B text encoder parity

The pinned Ultralytics `mobileclip2_b.ts` exposes a text encoder. Run the reference command on a host with PyTorch and the CLIP tokenizer dependencies. Use the exported opset 17 text model for the second command. Run from the repository root with a fresh output directory for each invocation.

```bash
python -m samples.vision.clip.evaluator.text_parity reference \
  --source mobileclip2_b.ts --annotation captions_val2017.json --output text-ref
python -m samples.vision.clip.evaluator.text_parity check \
  --model mobileclip2-b/text.onnx --reference text-ref --output text-ort
```

For a board CPU check, copy the reference directory and ONNX file to the board and run the second command with ONNX Runtime. Both paths use the same 25,014 caption IDs in ascending order and 77 tokens per input. The checker validates the reference hashes and finite unit vectors of width 512. It writes the actual vectors and a metrics file, then exits with an error if any component exceeds the absolute plus relative tolerance (both 1e-4). This compares text embeddings only. Report image retrieval and accelerator performance separately.

For a board with limited RAM, run the first command below on a host with ONNX installed. It moves large constants into a separate file and verifies byte-exact reconstruction of the original ONNX. Copy the entire packed directory, original model and reference directory to the board. Run the second command from the repository root. This CPU mode disables ONNX Runtime graph optimizations and weight prepacking. It checks the three model file hashes and uses the same inputs and tolerances.

```bash
python -m samples.vision.clip.evaluator.text_parity pack --model mobileclip2-b/text.onnx --output text-packed
python -m samples.vision.clip.evaluator.text_parity check --model mobileclip2-b/text.onnx --reference text-ref --external text-packed --output text-ort-packed
```
