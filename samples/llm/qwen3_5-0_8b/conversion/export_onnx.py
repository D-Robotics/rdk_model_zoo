"""Export the fixed-size vision encoder to ONNX (opset 11) and check it against Hugging Face."""
import argparse, os
import numpy as np, torch
from vit_bpu import build, preprocess

ap = argparse.ArgumentParser()
ap.add_argument("--hf", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--size", type=int, nargs=2, default=[448, 448], metavar=("H", "W"))
ap.add_argument("--image", required=True)
a = ap.parse_args()
H, W = a.size
cos = lambda x, y: torch.nn.functional.cosine_similarity(x, y, dim=-1)

m = build(a.hf, H, W)
x = torch.from_numpy(preprocess(a.image, H, W))
with torch.no_grad():
    ours = m(x)[0].flatten(1).T  # [tokens, 1024]

# reference: the real HF module on the real HF patch layout
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from vit_bpu import load_vision_state
vc = AutoConfig.from_pretrained(a.hf).vision_config
vc._attn_implementation = "eager"
ref_m = Qwen3_5VisionModel(vc).float().eval()
miss = ref_m.load_state_dict(load_vision_state(a.hf), strict=False)
assert not miss.missing_keys and not miss.unexpected_keys, miss
p, g, gh, gw = 16, 2, H // 16, W // 16
t = x.repeat(2, 1, 1, 1).reshape(1, 2, 3, gh // g, g, p, gw // g, g, p).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
with torch.no_grad():
    ref = ref_m(t.reshape(gh * gw, -1), torch.tensor([[1, gh, gw]])).pooler_output
c = cos(ours, ref)
print(f"rewrite vs HF: tokens={len(ref)} cos min={c.min():.6f} mean={c.mean():.6f} "
      f"rel_err={(ours-ref).norm()/ref.norm():.2e}")

os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
torch.onnx.export(m, x, a.out, opset_version=11, input_names=["pixel_values"], output_names=["image_embeds"],
                  do_constant_folding=True, dynamo=False)
import onnx, onnxruntime as ort
from collections import Counter
om = onnx.load(a.out)
print("onnx ops:", dict(Counter(n.op_type for n in om.graph.node)), f"{os.path.getsize(a.out)/1e6:.0f} MB")
o = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"]).run(None, {"pixel_values": x.numpy()})[0]
c = cos(torch.from_numpy(o[0]).flatten(1).T, ref)
print(f"onnx vs HF: cos min={c.min():.6f} mean={c.mean():.6f}")
np.save(os.path.splitext(a.out)[0] + "_ref.npy", ref.numpy())
