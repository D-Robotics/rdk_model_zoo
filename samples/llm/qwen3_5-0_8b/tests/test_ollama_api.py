"""Host checks for the Ollama-compatible adapter; a fake llama-server stands in for the board."""

import base64
import http.server
import importlib.util
import json
from pathlib import Path
import threading
import unittest
import urllib.error
import urllib.request

RUNTIME = Path(__file__).resolve().parents[1] / "runtime" / "cpp"
spec = importlib.util.spec_from_file_location("qwen35_ollama_api", RUNTIME / "ollama_api.py")
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + bytes(64)).decode()


class FakeLlama(http.server.BaseHTTPRequestHandler):
    """Answers /v1/chat/completions with two streamed pieces, usage and timings."""

    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLlama.requests.append(body)
        events = [
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2},
             "timings": {"prompt_ms": 20.0, "predicted_ms": 135.0}},
        ]
        data = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def serve(handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class OllamaApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.llama, api.LLAMA = serve(FakeLlama)
        api.Api.log_message = lambda *args: None
        cls.adapter, cls.url = serve(api.Api)

    @classmethod
    def tearDownClass(cls):
        cls.adapter.shutdown()
        cls.llama.shutdown()

    def setUp(self):
        FakeLlama.requests.clear()

    def call(self, path, body=None, origin=None):
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        data = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(urllib.request.Request(self.url + path, data, headers)) as r:
            return r.status, dict(r.headers), r.read()

    def test_root_and_model_list(self):
        self.assertEqual(self.call("/")[2], b"Ollama is running")
        models = json.loads(self.call("/api/tags")[2])["models"]
        self.assertEqual([m["name"] for m in models], ["qwen3.5:0.8b"])
        shown = json.loads(self.call("/api/show", {"model": "qwen3.5:0.8b"})[2])
        self.assertIn("vision", shown["capabilities"])

    def test_streamed_chat_with_picture(self):
        body = {"model": "qwen3.5:0.8b", "options": {"temperature": 0.2, "num_predict": 9},
                "messages": [{"role": "user", "content": "What is this?", "images": [PNG]}]}
        _, headers, raw = self.call("/api/chat", body)
        self.assertEqual(headers["Content-Type"], "application/x-ndjson")
        lines = [json.loads(x) for x in raw.decode().splitlines() if x]
        self.assertEqual("".join(x["message"]["content"] for x in lines), "Hello")
        last = lines[-1]
        self.assertTrue(last["done"])
        self.assertEqual((last["prompt_eval_count"], last["eval_count"], last["done_reason"]), (7, 2, "stop"))
        self.assertEqual(last["eval_duration"], 135_000_000)
        sent = FakeLlama.requests[-1]
        self.assertEqual((sent["temperature"], sent["max_tokens"]), (0.2, 9))
        parts = sent["messages"][0]["content"]
        self.assertTrue(parts[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertEqual(parts[1], {"type": "text", "text": "What is this?"})

    def test_generate_without_streaming(self):
        reply = json.loads(self.call("/api/generate", {"prompt": "hi", "stream": False, "system": "Be brief."})[2])
        self.assertEqual((reply["response"], reply["done"]), ("Hello", True))
        self.assertEqual(FakeLlama.requests[-1]["messages"][0], {"role": "system", "content": "Be brief."})

    def test_empty_request_only_loads(self):
        reply = json.loads(self.call("/api/generate", {"model": "qwen3.5:0.8b"})[2])
        self.assertEqual(reply["done_reason"], "load")
        self.assertEqual(FakeLlama.requests, [])

    def test_model_management_is_refused(self):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.call("/api/pull", {"model": "other"})
        self.assertEqual(e.exception.code, 501)

    def test_web_origins(self):
        self.assertEqual(self.call("/api/tags", origin="chrome-extension://abc")[1].get("Access-Control-Allow-Origin"), "chrome-extension://abc")
        self.assertIsNone(self.call("/api/tags", origin="https://example.com")[1].get("Access-Control-Allow-Origin"))


if __name__ == "__main__":
    unittest.main()
