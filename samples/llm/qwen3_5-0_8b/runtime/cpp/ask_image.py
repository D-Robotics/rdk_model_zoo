#!/usr/bin/env python3
"""Ask the running server (run.sh serve) about a picture, streaming the answer.

Uses only the Python standard library.
Usage:
    ask_image.py photo.jpg "What is this?" [http://127.0.0.1:8080]
"""

import base64
import json
import mimetypes
import sys
import time
import urllib.request

img = sys.argv[1]
q = sys.argv[2] if len(sys.argv) > 2 else "描述一下这张图片。"
url = (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8080") + "/v1/chat/completions"

# Encode local image into an inline data URI expected by llama-server's OpenAI API.
with open(img, "rb") as image_file:
    raw_bytes = image_file.read()
mime_type = mimetypes.guess_type(img)[0] or "image/jpeg"
data = f"data:{mime_type};base64," + base64.b64encode(raw_bytes).decode()

body = {
    "stream": True,
    "max_tokens": 200,
    "temperature": 0.2,
    "messages": [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data}},
                {"type": "text", "text": q},
            ],
        }
    ],
}

# Stream Server-Sent Events and track time-to-first-token plus decode throughput.
t0 = time.time()
first = None
n = 0
req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req) as resp:
    for line in resp:
        if not line.startswith(b"data: {"):
            continue
        payload = json.loads(line[6:])
        token = payload["choices"][0]["delta"].get("content") if payload.get("choices") else None
        if token:
            first = first or time.time()
            n += 1
            print(token, end="", flush=True)

if first is None:
    sys.exit("no answer")
elapsed = max(time.time() - first, 1e-3)
print(f"\n\n[first word after {first - t0:.1f} s, then {(n - 1) / elapsed:.1f} tokens per second]")
