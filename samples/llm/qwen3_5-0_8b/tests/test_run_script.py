"""Host checks for runtime/cpp/run.sh with stand-in programs: the arguments that reach llama.cpp."""

import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest

RUN = Path(__file__).resolve().parents[1] / "runtime" / "cpp" / "run.sh"
ECHO = '#!/bin/sh\necho "BPU=$MTMD_BPU_VIT"\nfor a in "$@"; do echo "$a"; done\n'


class RunScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bin, self.models = root / "bin", root / "model"
        self.bin.mkdir()
        self.models.mkdir()
        for name in ("llama-cli", "llama-mtmd-cli", "llama-server", "llama-bench"):
            p = self.bin / name
            p.write_text(ECHO)
            p.chmod(p.stat().st_mode | stat.S_IEXEC)
        for name in ("qwen3.5-0.8b-x5-s8.gguf", "mmproj-F16.gguf", "qwen35_vit_x5_448x448.bin", "qwen35_vit_x5_576x352.bin"):
            (self.models / name).write_bytes(b"")

    def tearDown(self):
        self.tmp.cleanup()

    def run_sh(self, *args, **env):
        e = {**os.environ, "BIN_DIR": str(self.bin), "MODEL_DIR": str(self.models), **env}
        return subprocess.run(["bash", str(RUN), *args], env=e, capture_output=True, text=True)

    def test_help_and_unknown_command(self):
        r = subprocess.run(["bash", str(RUN), "help"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)
        self.assertIn("run.sh web", r.stdout)
        self.assertEqual(self.run_sh("nonsense").returncode, 1)

    def test_missing_build_is_explained(self):
        r = self.run_sh("chat", BIN_DIR=str(Path(self.tmp.name) / "none"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("run ./build.sh first", r.stderr)

    def test_ask_uses_the_s8_model_and_every_bpu_size(self):
        r = self.run_sh("ask", "hi")
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.splitlines()
        self.assertEqual(out[out.index("-m") + 1], str(self.models / "qwen3.5-0.8b-x5-s8.gguf"))
        self.assertIn("off", out[out.index("--reasoning") + 1])
        self.assertEqual(out[0], "BPU=" + ",".join(str(self.models / f) for f in ("qwen35_vit_x5_448x448.bin", "qwen35_vit_x5_576x352.bin")))

    def test_cpu_vision_and_text_only(self):
        self.assertEqual(self.run_sh("ask", "hi", CPU_VISION="1").stdout.splitlines()[0], "BPU=")
        for f in self.models.glob("*.bin"):
            f.unlink()
        r = self.run_sh("ask", "hi")
        self.assertEqual((r.returncode, r.stdout.splitlines()[0]), (0, "BPU="))

    def test_server_listens_on_this_board_only_by_default(self):
        out = self.run_sh("serve").stdout.splitlines()
        self.assertEqual(out[out.index("--host") + 1], "127.0.0.1")
        self.assertIn('{"customJson":"{\\"tools\\":[]}"}', out)

    def test_missing_arguments_and_mmproj_fail_cleanly(self):
        r_ask = self.run_sh("ask")
        self.assertEqual(r_ask.returncode, 2)
        self.assertIn("usage:", r_ask.stderr)
        r_see = self.run_sh("see")
        self.assertEqual(r_see.returncode, 2)
        self.assertIn("usage:", r_see.stderr)
        (self.models / "mmproj-F16.gguf").unlink()
        r_mmproj = self.run_sh("serve")
        self.assertEqual(r_mmproj.returncode, 1)
        self.assertIn("vision projector not found", r_mmproj.stderr)
        (self.bin / "llama-bench").unlink()
        r_bench = self.run_sh("bench")
        self.assertEqual(r_bench.returncode, 1)
        self.assertIn("llama-bench missing", r_bench.stderr)


if __name__ == "__main__":
    unittest.main()
