"""Host checks for model/download_model.sh: one file list, and wrong downloads never land."""

import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import unittest

SAMPLE = Path(__file__).resolve().parents[1]
SCRIPT = SAMPLE / "model" / "download_model.sh"


def manifest():
    block = re.search(r'FILES="(.*?)"', SCRIPT.read_text(), re.S).group(1)
    return [tuple(line.split()) for line in block.strip().splitlines()]


class ModelPreparationTests(unittest.TestCase):
    def test_file_list(self):
        rows = manifest()
        self.assertEqual([r[0] for r in rows], ["qwen3.5-0.8b-x5-s8.gguf", "mmproj-F16.gguf", "qwen35_vit_x5_448x448.bin",
                                                "qwen35_vit_x5_576x352.bin", "qwen35_vit_x5_352x576.bin"])
        for name, sha, role in rows:
            self.assertRegex(sha, r"^[0-9a-f]{64}$", name)
            self.assertIn(role, ("text", "vision"))

    def test_readmes_list_the_same_checksums(self):
        for readme in ("README.md", "README_cn.md"):
            text = (SAMPLE / "model" / readme).read_text()
            for name, sha, _ in manifest():
                self.assertIn(f"`{name}` | GGUF" if name.endswith(".gguf") else f"`{name}` | BPU", text, readme)
                self.assertIn(sha, text, f"{readme}: {name}")

    @unittest.skipUnless(shutil.which("bash") and shutil.which("sha256sum"), "needs bash and sha256sum")
    def test_wrong_download_is_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "bin"
            fake.mkdir()
            curl = fake / "curl"  # writes bytes that cannot match any checksum
            curl.write_text('#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = -o ] && { echo wrong > "$2"; exit 0; }; shift; done\n')
            curl.chmod(curl.stat().st_mode | stat.S_IEXEC)
            env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", MODEL_DIR=str(Path(tmp) / "m"), HF_ENDPOINT="http://127.0.0.1:9")
            r = subprocess.run(["bash", str(SCRIPT), "text"], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("SHA-256 mismatch", r.stderr)
            self.assertEqual(list((Path(tmp) / "m").iterdir()), [])

    def test_unknown_argument(self):
        r = subprocess.run(["bash", str(SCRIPT), "everything"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
