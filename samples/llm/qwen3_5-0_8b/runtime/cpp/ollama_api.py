#!/usr/bin/env python3
"""Ollama-compatible HTTP bridge forwarding chat/vision requests to llama-server.

Uses only the Python standard library. Started by ``run.sh web``.
Environment variables:
    HOST: Bind address (default ``127.0.0.1``).
    PORT: Listen port (default ``11434``).
    LLAMA: Upstream llama-server base URL (default ``http://127.0.0.1:8080``).
    NAME: Advertised Ollama model name (default ``qwen3.5:0.8b``).
    ORIGINS: Comma-separated extra CORS origins, or ``*`` for all.
"""

import base64
import http.server
import json
import os
import re
import time
import urllib.error
import urllib.request

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "11434"))
LLAMA = os.environ.get("LLAMA", "http://127.0.0.1:8080")
NAME = os.environ.get("NAME", "qwen3.5:0.8b")
ORIGINS = [o for o in os.environ.get("ORIGINS", "").split(",") if o]
DETAILS = {
    "parent_model": "",
    "format": "gguf",
    "family": "qwen35",
    "families": ["qwen35"],
    "parameter_size": "0.8B",
    "quantization_level": "Q4_0",
}


def now():
    """Return the current UTC timestamp in Ollama's ISO-8601 format."""
    return time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime())


def mime(header_bytes):
    """Detect PNG/WebP/JPEG MIME type from decoded image header bytes."""
    if header_bytes[:4] == b"\x89PNG":
        return "image/png"
    if header_bytes[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def entry():
    """Build the advertised single-model metadata record for /api/tags."""
    return {
        "name": NAME,
        "model": NAME,
        "modified_at": now(),
        "size": 466293504,
        "digest": "3fbfbeeffccd616be9038d2eb4a66817246caecf45536977537b8b17b6d2f1bd",
        "details": DETAILS,
    }


def to_openai(messages, q):
    """Translate Ollama chat messages and options into llama-server's OpenAI payload."""
    out = []
    for m in messages:
        content = m.get("content") or ""
        if m.get("images"):
            # Ollama puts bare base64 images beside text; OpenAI wraps them as image_url parts.
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime(base64.b64decode(img[:64]))};base64,{img}"},
                }
                for img in m["images"]
            ] + [{"type": "text", "text": content or "Describe this picture."}]
        out.append({"role": m.get("role", "user"), "content": content})

    opts = q.get("options") or {}
    body = {
        "messages": out,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    # Map Ollama sampling options onto llama-server's OpenAI chat schema.
    for src_key, dst_key in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("seed", "seed"),
        ("stop", "stop"),
        ("repeat_penalty", "repeat_penalty"),
    ):
        if opts.get(src_key) is not None:
            body[dst_key] = opts[src_key]
    if (opts.get("num_predict") or -1) > 0:
        body["max_tokens"] = opts["num_predict"]
    if q.get("format"):
        body["response_format"] = (
            {"type": "json_object"}
            if q["format"] == "json"
            else {"type": "json_schema", "json_schema": {"name": "reply", "schema": q["format"]}}
        )
    return body


class Api(http.server.BaseHTTPRequestHandler):
    """HTTP request handler exposing Ollama and OpenAI-compatible endpoints."""

    protocol_version = "HTTP/1.1"

    def cors(self):
        """Allow localhost, desktop app schemes, browser extensions, and listed ORIGINS."""
        origin = self.headers.get("Origin")
        local_pattern = (
            r"https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
            r"|(app|file|tauri|chrome-extension|moz-extension|safari-web-extension)://"
        )
        if origin and ("*" in ORIGINS or origin in ORIGINS or re.match(local_pattern, origin)):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "*, Authorization, Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS, DELETE")

    def reply(self, payload, code=200, kind="application/json; charset=utf-8"):
        """Send a fixed-length JSON or plain-text response."""
        body = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(code)
        self.cors()
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def start(self, kind):
        """Begin a chunked HTTP/1.1 streaming response."""
        self.send_response(200)
        self.cors()
        self.send_header("Content-Type", kind)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def chunk(self, data):
        """Write and flush one HTTP/1.1 chunk frame."""
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def do_OPTIONS(self):
        """Respond to CORS preflight requests."""
        self.send_response(204)
        self.cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        """Serve health, version, model listing, and /v1/* passthrough endpoints."""
        path = self.path.split("?")[0].rstrip("/")
        if path == "":
            self.reply("Ollama is running", kind="text/plain; charset=utf-8")
        elif path == "/api/version":
            self.reply({"version": "0.9.0"})
        elif path == "/api/tags":
            self.reply({"models": [entry()]})
        elif path == "/api/ps":
            self.reply(
                {"models": [{**entry(), "expires_at": "2099-01-01T00:00:00Z", "size_vram": 0}]}
            )
        elif path.startswith("/v1/"):
            self.forward(None)
        else:
            self.reply({"error": "not found"}, 404)

    do_HEAD = do_GET

    def do_POST(self):
        """Handle /api/show, /api/chat, /api/generate, and /v1/* passthrough."""
        content_length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(content_length)
        path = self.path.split("?")[0].rstrip("/")
        if path.startswith("/v1/"):
            return self.forward(raw)
        try:
            query = json.loads(raw or b"{}")
        except ValueError:
            return self.reply({"error": "invalid JSON"}, 400)
        if path == "/api/show":
            return self.reply(
                {
                    "modelfile": "",
                    "parameters": "",
                    "template": "{{ .Prompt }}",
                    "details": DETAILS,
                    "capabilities": ["completion", "vision"],
                    "modified_at": now(),
                    "model_info": {
                        "general.architecture": "qwen35",
                        "general.parameter_count": 772845888,
                        "qwen35.context_length": 4096,
                        "qwen35.embedding_length": 1024,
                    },
                }
            )
        if path == "/api/chat":
            return self.run(
                query,
                query.get("messages") or [],
                lambda text: {"message": {"role": "assistant", "content": text}},
            )
        if path == "/api/generate":
            messages = []
            if query.get("system"):
                messages.append({"role": "system", "content": query["system"]})
            if query.get("prompt") or query.get("images"):
                messages.append(
                    {
                        "role": "user",
                        "content": query.get("prompt") or "",
                        "images": query.get("images"),
                    }
                )
            return self.run(query, messages, lambda text: {"response": text})
        self.reply(
            {"error": "this board serves one fixed model; pulling and deleting models is not supported"},
            501,
        )

    def run(self, query, messages, part):
        """Relay a translated chat/generate request to llama-server and stream NDJSON back."""
        base = {"model": query.get("model") or NAME}
        t0 = time.time_ns()
        # Ollama clients preload models by sending an empty message list.
        if not any(m.get("role") != "system" for m in messages):
            return self.reply({**base, "created_at": now(), **part(""), "done": True, "done_reason": "load"})

        req = urllib.request.Request(
            LLAMA + "/v1/chat/completions",
            json.dumps(to_openai(messages, query)).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            upstream = urllib.request.urlopen(req)
        except urllib.error.HTTPError as exc:
            return self.reply({"error": exc.read().decode(errors="ignore")[:500]}, exc.code)
        except OSError as exc:
            return self.reply({"error": f"model server not reachable: {exc}"}, 503)

        stream = query.get("stream", True)
        text = ""
        finish_reason = "stop"
        usage = {}
        timings = {}
        if stream:
            self.start("application/x-ndjson")
        # Stream Server-Sent Events from llama-server and translate into Ollama NDJSON lines.
        with upstream:
            for line in upstream:
                if not line.startswith(b"data: {"):
                    continue
                payload = json.loads(line[6:])
                usage = payload.get("usage") or usage
                timings = payload.get("timings") or timings
                for choice in payload.get("choices") or []:
                    finish_reason = choice.get("finish_reason") or finish_reason
                    token = (choice.get("delta") or {}).get("content")
                    if not token:
                        continue
                    text += token
                    if stream:
                        event = {**base, "created_at": now(), **part(token), "done": False}
                        self.chunk(json.dumps(event).encode() + b"\n")

        def ms_to_ns(key):
            return int(timings.get(key, 0) * 1e6)

        final_event = {
            **base,
            "created_at": now(),
            **part("" if stream else text),
            "done": True,
            "done_reason": finish_reason,
            "total_duration": time.time_ns() - t0,
            "load_duration": 0,
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "prompt_eval_duration": ms_to_ns("prompt_ms"),
            "eval_count": usage.get("completion_tokens", 0),
            "eval_duration": ms_to_ns("predicted_ms"),
        }
        if stream:
            self.chunk(json.dumps(final_event).encode() + b"\n")
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.reply(final_event)

    def forward(self, raw):
        """Pass /v1/* requests directly through to llama-server."""
        req = urllib.request.Request(LLAMA + self.path, raw, {"Content-Type": "application/json"})
        try:
            upstream = urllib.request.urlopen(req)
        except urllib.error.HTTPError as exc:
            return self.reply(exc.read().decode(errors="ignore"), exc.code)
        except OSError as exc:
            return self.reply({"error": {"message": f"model server not reachable: {exc}"}}, 503)
        # Stream Server-Sent Events from llama-server and translate into Ollama NDJSON lines.
        with upstream:
            self.start(upstream.headers.get("Content-Type", "application/json"))
            while buf := upstream.read1(65536):
                self.chunk(buf)
        self.wfile.write(b"0\r\n\r\n")

    def handle_one_request(self):
        """Close cleanly when the client cancels a stream mid-generation."""
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, fmt, *args):
        """Print concise timestamped request logs."""
        print(time.strftime("%H:%M:%S"), self.client_address[0], fmt % args, flush=True)


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer((HOST, PORT), Api)
    print(f"Ollama API on http://{HOST}:{PORT}, model {NAME}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
