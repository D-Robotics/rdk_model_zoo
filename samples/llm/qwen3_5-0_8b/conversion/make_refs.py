"""Reference embeddings (float model that matches Hugging Face to 1e-6) for the evaluation images."""
import glob, sys, numpy as np, torch, torch.nn.functional as F
import vit_bpu as v
hf, d, h, w = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
m = v.build(hf, h, w)
for b in m.blocks:  # exact HF activation in the blocks
    b.act = lambda x: F.gelu(x, approximate="tanh")
for f in sorted(glob.glob(d + "/*.npy")):
    if f.endswith("_ref.npy"): continue
    with torch.no_grad(): np.save(f[:-4] + "_ref.npy", m(torch.from_numpy(np.load(f)))[0].flatten(1).T.numpy())
print("refs done")
