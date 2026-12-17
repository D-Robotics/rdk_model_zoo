#!/usr/bin/env python3
"""Ask the running server (run.sh serve) about a picture, streaming the answer. No extra packages needed.
   ask_image.py photo.jpg "What is this?" [http://127.0.0.1:8080]"""
import base64, json, mimetypes, sys, time, urllib.request
img, q = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "描述一下这张图片。"
url = (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8080") + "/v1/chat/completions"
data = f"data:{mimetypes.guess_type(img)[0] or 'image/jpeg'};base64," + base64.b64encode(open(img, "rb").read()).decode()
body = {"stream": True, "max_tokens": 200, "temperature": 0.2, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": data}}, {"type": "text", "text": q}]}]}
t0, first, n = time.time(), None, 0
with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})) as r:
    for line in r:
        if not line.startswith(b"data: {"): continue
        d = json.loads(line[6:]); c = d["choices"][0]["delta"].get("content") if d.get("choices") else None
        if c:
            first = first or time.time(); n += 1; print(c, end="", flush=True)
if first is None: sys.exit("no answer")
print(f"\n\n[first word after {first - t0:.1f} s, then {(n - 1) / max(time.time() - first, 1e-3):.1f} tokens per second]")
