"""Verify the host-only interface and output policy."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from samples.vision.hand_landmark.runtime.python import cli, main


class CLI(unittest.TestCase):
    def test_previews_are_sdk_free(self):
        with patch("utils.py_utils.runtime._default_runtime_factory") as sdk:
            for target in cli.TARGETS:
                with redirect_stdout(StringIO()) as output:
                    main.main(["--target", target, "--dry-run", "--skip-palm"])
                self.assertEqual(json.loads(output.getvalue())["target"], target)
            with redirect_stdout(StringIO()) as output:
                main.main(["--list-models"])
            self.assertEqual(len(output.getvalue().splitlines()), 4)
            with self.assertRaises(ValueError):
                main.main(["--target", "s100", "--dry-run", "--score-thres", "nan"])
            sdk.assert_not_called()

    def test_save(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            args = cli.build_parser().parse_args(["--output-dir", tmp, "--no-save"])
            cli.deliver(args, [])
            path = Path(tmp) / "hands.json"
            self.assertFalse(path.exists())
            args.no_save = False
            cli.deliver(args, [])
            self.assertEqual(json.loads(path.read_text()), [])
