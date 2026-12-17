"""Build calibration and held-out evaluation inputs (float32 NCHW, already normalised).
COCO val2017 photos plus rendered text pages, since a VLM is also asked to read text."""
import argparse, os, random, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from vit_bpu import preprocess

IDS = """139 285 632 724 776 785 802 872 885 1000 1268 1296 1353 1425 1490 1503 1532 1584 1675 1761 1818 1993 2006
2149 2153 2157 2261 2299 2431 2473 2532 2587 2592 2685 2923 3156 3255 3501 3553 3661 3845 3934 4134 4395 4495 4765
4795 5001 5037 5060 5193 5477 5503 5529 5586 5600 5992 6012 6040 6213 6460 6471 6614 6723 6763 6771 6818 6894 6954
7088 7108 7278 7281 7386 7511 7574 7784 7795 7816 7818 7888 7977 7991 8021 8211 8277 8532 8629 8690 8762""".split()

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True); ap.add_argument("--size", type=int, nargs=2, default=[448, 448])
ap.add_argument("--n-eval", type=int, default=20); ap.add_argument("--n-text", type=int, default=10)
a = ap.parse_args()
img = os.path.join(a.dir, "images"); os.makedirs(img, exist_ok=True)

def fetch(i):
    p = os.path.join(img, f"coco_{int(i):012d}.jpg")
    if not os.path.exists(p):
        try: urllib.request.urlretrieve(f"http://images.cocodataset.org/val2017/{int(i):012d}.jpg", p)
        except Exception as e: print("skip", i, e); return None
    return p
photos = [p for p in ThreadPoolExecutor(8).map(fetch, IDS) if p]

rng = random.Random(0)
words = ("the quick robot reads every sign near exit door 42 speed limit battery voltage 12.6V total price sensor "
         "camera depth module warning keep clear open hours 9:00 18:00 invoice number date name temperature").split()
texts = []
for i in range(a.n_text):
    p = os.path.join(img, f"text_{i:02d}.png"); texts.append(p)
    dark = i % 3 == 2
    im = Image.new("RGB", (640, 640), (25, 28, 35) if dark else (rng.randint(225, 255),) * 3); d = ImageDraw.Draw(im)
    y = 20
    while y < 600:
        s = rng.choice([18, 24, 32, 48])
        d.text((24, y), " ".join(rng.choices(words, k=max(2, 220 // s))), fill=(235, 235, 235) if dark else (20, 20, 20),
               font=ImageFont.load_default(size=s)); y += int(s * 1.5)
    im.save(p)

ev, cal = photos[-a.n_eval:] + texts[-2:], photos[:-a.n_eval] + texts[:-2]
tag = f"{a.size[0]}x{a.size[1]}"
for name, files in (("calib", cal), ("eval", ev)):
    out = os.path.join(a.dir, f"{name}_{tag}"); os.makedirs(out, exist_ok=True)
    for f in files:
        x = preprocess(f, *a.size); b = os.path.splitext(os.path.basename(f))[0]
        x.tofile(os.path.join(out, b + ".bin")) if name == "calib" else np.save(os.path.join(out, b + ".npy"), x)
    print(name, len(files), out)
