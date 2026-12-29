"""Does the quantised vision encoder change what the model says? Uses the float HF language model.
For each held-out image: caption it with float embeddings, then score that caption with (a) float, (b) quantised and
(c) blank-image embeddings. The gap (b)-(a) relative to (c)-(a) is the share of visual information that was lost."""
import argparse, glob, os
import numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.modeling_outputs import BaseModelOutputWithPooling
ap = argparse.ArgumentParser()
ap.add_argument("--hf", required=True); ap.add_argument("--eval", required=True); ap.add_argument("--emb", nargs="+", required=True)
ap.add_argument("--prompt", default="Describe this image in detail."); ap.add_argument("--tokens", type=int, default=80)
a = ap.parse_args()
proc = AutoProcessor.from_pretrained(a.hf)
m = AutoModelForImageTextToText.from_pretrained(a.hf, dtype=torch.float32).eval()
cur = {}
def fake(hidden_states, grid_thw, **kw):
    e = torch.from_numpy(cur["e"]).float(); return BaseModelOutputWithPooling(last_hidden_state=e, pooler_output=e)
m.model.visual.forward = fake
def inputs(npy):
    x = np.load(npy)[0].transpose(1, 2, 0); im = Image.fromarray(np.clip((x + 1) * 127.5 + .5, 0, 255).astype(np.uint8))
    msg = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": a.prompt}]}]
    return proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
@torch.no_grad()
def gen(i, e): cur["e"] = e; return m.generate(**i, max_new_tokens=a.tokens, do_sample=False)[0, i["input_ids"].shape[1]:]
@torch.no_grad()
def nll(i, e, out):
    cur["e"] = e; j = dict(i); n = i["input_ids"].shape[1]
    j["input_ids"] = torch.cat((i["input_ids"], out[None]), 1); j["attention_mask"] = torch.ones_like(j["input_ids"])
    for k in ("mm_token_type_ids",):
        if k in j: j[k] = torch.cat((j[k], torch.zeros_like(out[None])), 1)
    lg = m(**j).logits[0, n - 1:-1].log_softmax(-1); return -lg.gather(1, out[:, None]).mean().item()
tot = {}
files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(a.emb[0], "*.npy")))
for f in files:
    i = inputs(os.path.join(a.eval, f)); ref = np.load(os.path.join(a.eval, f[:-4] + "_ref.npy")); cap = gen(i, ref)
    base, blank = nll(i, ref, cap), nll(i, np.zeros_like(ref) + ref.mean(0), cap)
    print(f"\n== {f}  nll float {base:.3f}  no-image {blank:.3f}\n  FLOAT: {proc.decode(cap, skip_special_tokens=True)[:330]!r}")
    for d in a.emb:
        q = np.load(os.path.join(d, f)); v = nll(i, q, cap); tot.setdefault(d, []).append((v - base) / (blank - base))
        print(f"  {os.path.basename(d):8s} nll {v:.3f} lost {100*tot[d][-1]:.0f}%: {proc.decode(gen(i, q), skip_special_tokens=True)[:330]!r}")
for d, v in tot.items(): print(f"LOST {os.path.basename(d)}: {100*np.mean(v):.1f}% of visual information over {len(v)} images")
