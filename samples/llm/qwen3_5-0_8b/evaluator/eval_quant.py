"""Compare a toolchain-quantised ONNX (bit-exact simulation of the BPU model) with the Hugging Face output
on held-out images. Run with the mapper venv; references come from make_refs.py."""
import argparse, glob, os, time
import numpy as np
from horizon_tc_ui import HB_ONNXRuntime
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--eval", required=True); ap.add_argument("--n", type=int, default=12)
ap.add_argument("--save", help="directory to store the embeddings of each image")
a = ap.parse_args()
s = HB_ONNXRuntime(model_file=a.model)
files = sorted(glob.glob(os.path.join(a.eval, "*.npy")))
files = [f for f in files if not f.endswith("_ref.npy")]
files = files[:: max(1, len(files) // a.n)][: a.n]
rows = []
for f in files:
    x = np.load(f); t = time.time()
    o = s.run(None, {s.input_names[0]: x})[0] if not hasattr(s, "run_feature") else s.run_feature(s.output_names, {s.input_names[0]: x}, input_offset=0)[0]
    if o.shape[1] != 1024: o = o.transpose(0, 3, 1, 2)
    o = o[0].reshape(1024, -1).T
    r = np.load(f[:-4] + "_ref.npy")
    c = (o * r).sum(1) / np.linalg.norm(o, axis=1) / np.linalg.norm(r, axis=1)
    rows.append((c.mean(), c.min(), np.linalg.norm(o - r) / np.linalg.norm(r)))
    print(f"{os.path.basename(f):28s} cos mean={c.mean():.4f} min={c.min():.4f} rel_err={rows[-1][2]:.3f}  {time.time()-t:.1f}s", flush=True)
    if a.save:
        os.makedirs(a.save, exist_ok=True); np.save(os.path.join(a.save, os.path.basename(f)), o.astype(np.float32))
m = np.array(rows).mean(0); print(f"AVG cos mean={m[0]:.4f} min={m[1]:.4f} rel_err={m[2]:.3f}")
