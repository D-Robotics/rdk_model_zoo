#!/usr/bin/env python3
"""Lets any Ollama app talk to the model on this board. Speaks Ollama's API and passes requests on to llama-server, so
pictures still go through the BPU. Standard library only. Started by run.sh web.
Environment: HOST (127.0.0.1), PORT (11434), LLAMA (http://127.0.0.1:8080), NAME (qwen3.5:0.8b), ORIGINS (extra web origins, comma-separated, * for all)"""
import base64, http.server, json, os, re, time, urllib.error, urllib.request
HOST, PORT, LLAMA, NAME = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", 11434)), os.environ.get("LLAMA", "http://127.0.0.1:8080"), os.environ.get("NAME", "qwen3.5:0.8b")
ORIGINS = [o for o in os.environ.get("ORIGINS", "").split(",") if o]
DETAILS = {"parent_model": "", "format": "gguf", "family": "qwen35", "families": ["qwen35"], "parameter_size": "0.8B", "quantization_level": "Q4_0"}
now = lambda: time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime())
mime = lambda b: "image/png" if b[:4] == b"\x89PNG" else "image/webp" if b[8:12] == b"WEBP" else "image/jpeg"


def entry():
    return {"name": NAME, "model": NAME, "modified_at": now(), "size": 466293504, "digest": "3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd", "details": DETAILS}


def to_openai(messages, q):
    """Ollama keeps pictures beside the text as bare base64; OpenAI's format puts them inside the content"""
    out = []
    for m in messages:
        c = m.get("content") or ""
        if m.get("images"):
            c = [{"type": "image_url", "image_url": {"url": f"data:{mime(base64.b64decode(i[:64]))};base64,{i}"}} for i in m["images"]] + [{"type": "text", "text": c or "Describe this picture."}]
        out.append({"role": m.get("role", "user"), "content": c})
    o, body = q.get("options") or {}, {"messages": out, "stream": True, "stream_options": {"include_usage": True}}
    for a, b in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k"), ("seed", "seed"), ("stop", "stop"), ("repeat_penalty", "repeat_penalty")):
        if o.get(a) is not None: body[b] = o[a]
    if (o.get("num_predict") or -1) > 0: body["max_tokens"] = o["num_predict"]
    if q.get("format"): body["response_format"] = {"type": "json_object"} if q["format"] == "json" else {"type": "json_schema", "json_schema": {"name": "reply", "schema": q["format"]}}
    return body


class Api(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def cors(self):  # like Ollama: pages from this computer and desktop apps or browser extensions; other web sites only if listed
        o = self.headers.get("Origin")
        if o and ("*" in ORIGINS or o in ORIGINS or re.match(r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$|(app|file|tauri|chrome-extension|moz-extension|safari-web-extension)://", o)):
            self.send_header("Access-Control-Allow-Origin", o); self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "*, Authorization, Content-Type"); self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS, DELETE")

    def reply(self, x, code=200, kind="application/json; charset=utf-8"):
        b = x.encode() if isinstance(x, str) else json.dumps(x).encode()
        self.send_response(code); self.cors(); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b))); self.end_headers()
        if self.command != "HEAD": self.wfile.write(b)

    def start(self, kind):
        self.send_response(200); self.cors(); self.send_header("Content-Type", kind); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()

    def chunk(self, b):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b)); self.wfile.flush()

    def do_OPTIONS(self):
        self.send_response(204); self.cors(); self.send_header("Content-Length", "0"); self.end_headers()

    def do_GET(self):
        p = self.path.split("?")[0].rstrip("/")
        if p == "": self.reply("Ollama is running", kind="text/plain; charset=utf-8")
        elif p == "/api/version": self.reply({"version": "0.9.0"})
        elif p == "/api/tags": self.reply({"models": [entry()]})
        elif p == "/api/ps": self.reply({"models": [{**entry(), "expires_at": "2099-01-01T00:00:00Z", "size_vram": 0}]})
        elif p.startswith("/v1/"): self.forward(None)
        else: self.reply({"error": "not found"}, 404)
    do_HEAD = do_GET

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)); p = self.path.split("?")[0].rstrip("/")
        if p.startswith("/v1/"): return self.forward(raw)
        try: q = json.loads(raw or b"{}")
        except ValueError: return self.reply({"error": "invalid JSON"}, 400)
        if p == "/api/show":
            return self.reply({"modelfile": "", "parameters": "", "template": "{{ .Prompt }}", "details": DETAILS, "capabilities": ["completion", "vision"], "modified_at": now(),
                               "model_info": {"general.architecture": "qwen35", "general.parameter_count": 772845888, "qwen35.context_length": 4096, "qwen35.embedding_length": 1024}})
        if p == "/api/chat": return self.run(q, q.get("messages") or [], lambda t: {"message": {"role": "assistant", "content": t}})
        if p == "/api/generate":
            m = ([{"role": "system", "content": q["system"]}] if q.get("system") else []) + ([{"role": "user", "content": q.get("prompt") or "", "images": q.get("images")}] if q.get("prompt") or q.get("images") else [])
            return self.run(q, m, lambda t: {"response": t})
        self.reply({"error": "this board serves one fixed model; pulling and deleting models is not supported"}, 501)

    def run(self, q, messages, part):
        base, t0 = {"model": q.get("model") or NAME}, time.time_ns()
        if not any(m.get("role") != "system" for m in messages): return self.reply({**base, "created_at": now(), **part(""), "done": True, "done_reason": "load"})  # apps "load" a model with an empty request
        try: up = urllib.request.urlopen(urllib.request.Request(LLAMA + "/v1/chat/completions", json.dumps(to_openai(messages, q)).encode(), {"Content-Type": "application/json"}))
        except urllib.error.HTTPError as e: return self.reply({"error": e.read().decode(errors="ignore")[:500]}, e.code)
        except OSError as e: return self.reply({"error": f"model server not reachable: {e}"}, 503)
        stream, text, why, use, tm = q.get("stream", True), "", "stop", {}, {}
        if stream: self.start("application/x-ndjson")
        with up:
            for line in up:
                if not line.startswith(b"data: {"): continue
                d = json.loads(line[6:]); use, tm = d.get("usage") or use, d.get("timings") or tm
                for c in d.get("choices") or []:
                    why = c.get("finish_reason") or why; t = (c.get("delta") or {}).get("content")
                    if not t: continue
                    text += t
                    if stream: self.chunk(json.dumps({**base, "created_at": now(), **part(t), "done": False}).encode() + b"\n")
        ns = lambda k: int(tm.get(k, 0) * 1e6)
        end = {**base, "created_at": now(), **part("" if stream else text), "done": True, "done_reason": why, "total_duration": time.time_ns() - t0, "load_duration": 0, "prompt_eval_count": use.get("prompt_tokens", 0), "prompt_eval_duration": ns("prompt_ms"), "eval_count": use.get("completion_tokens", 0), "eval_duration": ns("predicted_ms")}
        if stream: self.chunk(json.dumps(end).encode() + b"\n"); self.wfile.write(b"0\r\n\r\n")
        else: self.reply(end)

    def forward(self, raw):  # apps that use Ollama's OpenAI-compatible side
        try: up = urllib.request.urlopen(urllib.request.Request(LLAMA + self.path, raw, {"Content-Type": "application/json"}))
        except urllib.error.HTTPError as e: return self.reply(e.read().decode(errors="ignore"), e.code)
        except OSError as e: return self.reply({"error": {"message": f"model server not reachable: {e}"}}, 503)
        with up:
            self.start(up.headers.get("Content-Type", "application/json"))
            while b := up.read1(65536): self.chunk(b)
        self.wfile.write(b"0\r\n\r\n")

    def handle_one_request(self):
        try: super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError): self.close_connection = True  # the app pressed stop; closing `up` stops llama-server too

    def log_message(self, f, *a): print(time.strftime("%H:%M:%S"), self.client_address[0], f % a, flush=True)


if __name__ == "__main__":
    s = http.server.ThreadingHTTPServer((HOST, PORT), Api); print(f"Ollama API on http://{HOST}:{PORT}, model {NAME}", flush=True)
    try: s.serve_forever()
    except KeyboardInterrupt: pass
