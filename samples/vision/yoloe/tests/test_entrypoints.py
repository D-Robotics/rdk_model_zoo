"""Exercise model-free command paths outside the repository root."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SAMPLE = Path(__file__).resolve().parents[1]


class EntrypointTests(unittest.TestCase):
    def _run(self, script, *args):
        result = subprocess.run(
            [sys.executable, str(SAMPLE / script), *args], cwd=tempfile.gettempdir(),
            text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_help_without_sdk(self):
        for script in ("runtime/python/main.py", "conversion/prepare.py",
                       "conversion/export.py", "evaluator/evaluate.py"):
            with self.subTest(script=script):
                self.assertIn("--variant", self._run(script, "--help"))

    def test_list_and_dry_run_resolve_same_asset(self):
        script = "runtime/python/main.py"
        rows = json.loads(self._run(script, "--target", "x5", "--list-models"))
        selected = json.loads(self._run(script, "--target", "x5", "--variant", "11s", "--dry-run"))
        self.assertEqual((selected["target"], selected["variant"]), ("x5", "11s"))
        self.assertIn(selected["source_asset_id"], [row["asset_id"] for row in rows if row["variant"] == "11s"])
