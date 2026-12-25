"""Evaluate both corpora without downloading text or running a real model."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "evaluator/perplexity.sh"


class PerplexityTests(unittest.TestCase):
    def test_exit_status_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data/ppl"
            data.mkdir(parents=True)
            for corpus in ("wiki", "zh"):
                (data / f"{corpus}.txt").touch()
            binary = root / "build/host/bin/llama-perplexity"
            binary.parent.mkdir(parents=True)
            binary.write_text("""#!/bin/sh
echo "evaluated $4"
case "$4" in
  */wiki.txt) [ "$MODE" != missing ] || exit 0 ;;
esac
echo 'Final estimate: PPL = 12.3 +/- 0.1' >&2
case "$4" in
  */wiki.txt) [ "$MODE" != failed ] || exit 3 ;;
esac
""")
            binary.chmod(0o755)
            for mode in ("ok", "failed", "missing"):
                with self.subTest(mode=mode):
                    result = subprocess.run(
                        ["bash", SCRIPT, "tiny.gguf"], text=True, capture_output=True,
                        env=dict(os.environ, W=tmp, MODE=mode),
                    )
                    self.assertEqual(result.returncode, 0 if mode == "ok" else 1)
                    self.assertIn("tiny.gguf zh Final estimate", result.stdout)
                    self.assertEqual("tiny.gguf wiki Final estimate" in result.stdout, mode == "ok")
                    if mode != "ok":
                        self.assertIn("tiny.wiki.log", result.stderr)
                    for corpus in ("wiki", "zh"):
                        self.assertIn("evaluated", (data / f"tiny.{corpus}.log").read_text())
