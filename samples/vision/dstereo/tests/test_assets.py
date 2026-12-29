# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""DStereo variant matrix, manifest selection and download verification tests."""

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import io
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from samples.vision.dstereo.model import download

EXPECTED_PAIRS = {
    ("x5", "v2.7"): ("DStereoV2.7_int16.bin", "bin", "nv12", (640, 352), (640, 352)),
    ("s100", "v2.4"): (
        "S100_DStereoV2.4_416x640.hbm",
        "hbm",
        "nv12",
        (640, 416),
        (640, 416),
    ),
    ("s100", "v3.1"): (
        "S100_DStereoV3.1.0_320x576_mix.hbm",
        "hbm",
        "nv12",
        (504, 280),
        (576, 320),
    ),
    ("s600", "v2.4"): (
        "S600_DStereoV2.4_640x416.hbm",
        "hbm",
        "nv12",
        (640, 416),
        (640, 416),
    ),
    ("s600", "v3.1"): (
        "S600_DStereoV3.1.0_352x640.hbm",
        "hbm",
        "nv12",
        (560, 308),
        (640, 352),
    ),
}


class _Handler(BaseHTTPRequestHandler):
    payload = b""

    def do_GET(self):
        body = type(self).payload
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


@contextlib.contextmanager
def local_http(payload: bytes):
    """Serve one payload on a loopback port for offline download tests."""
    handler = type("PayloadHandler", (_Handler,), {"payload": payload})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/model"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def run_main(argv):
    """Run the downloader entry point with captured stdout and stderr."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = download.main(argv)
    return code, out.getvalue(), err.getvalue()


class Matrix(unittest.TestCase):
    """Validate the static matrix and target/variant selection rules."""

    def test_variants_structure_and_five_pairs(self):
        rows = download.load_variants()
        self.assertEqual(len(rows), 5)
        pairs = {(row["target"], row["variant"]) for row in rows}
        self.assertEqual(pairs, set(EXPECTED_PAIRS))
        for row in rows:
            filename, fmt, input_format, input_size, output_size = EXPECTED_PAIRS[
                (row["target"], row["variant"])
            ]
            self.assertEqual(row["filename"], filename)
            self.assertEqual(row["format"], fmt)
            self.assertTrue(filename.endswith("." + fmt))
            self.assertEqual(row["input_format"], input_format)
            self.assertEqual(tuple(row["input_size"]), input_size)
            self.assertEqual(tuple(row["output_size"]), output_size)
            self.assertRegex(row["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(row["size_bytes"], 0)
            self.assertEqual(
                row["url"],
                "https://model-zoo-web.oss-cn-beijing.aliyuncs.com/"
                f"rdk_{row['target']}/dstereo/{filename}",
            )

    def test_selection_counts_and_filters(self):
        rows = download.load_variants()
        self.assertEqual(len(download.select_variants("all", "all", rows=rows)), 5)
        self.assertEqual(len(download.select_variants("all", "v2.7", rows=rows)), 1)
        self.assertEqual(len(download.select_variants("all", "v3.1", rows=rows)), 2)
        self.assertEqual(len(download.select_variants("s100", "all", rows=rows)), 2)
        self.assertEqual(len(download.select_variants("s600", "all", rows=rows)), 2)
        self.assertEqual(
            download.select_variants("x5", "all", rows=rows)[0]["variant"], "v2.7"
        )
        auto = download.select_variants(
            "auto", "auto", rows=rows, detect=lambda _request: "s600"
        )
        self.assertEqual(auto[0]["target"], "s600")

    def test_rejections_are_explicit(self):
        rows = download.load_variants()
        cases = [
            ("s100p", "v2.7", "s100p"),
            ("x5", "v3.1", "x5 + v3.1"),
            ("x5", "v2.4", "x5 + v2.4"),
            ("s100", "v2.7", "s100 + v2.7"),
            ("s600", "v2.7", "s600 + v2.7"),
            ("x5", "v3.2", "Unknown variant"),
            ("xyz", "v2.7", "Unknown target"),
        ]
        for target, variant, message in cases:
            with self.subTest(target=target, variant=variant):
                with self.assertRaises(ValueError) as caught:
                    download.select_variants(target, variant, rows=rows)
                self.assertIn(message, str(caught.exception))
        with self.assertRaises(ValueError):
            download.select_variants(
                "auto", "v2.7", rows=rows, detect=lambda _request: "s100p"
            )

    def test_defaults(self):
        for target in download.SUPPORTED_TARGETS:
            (row,) = download.select_variants(target)
            self.assertEqual(row["variant"], "v2.7" if target == "x5" else "v3.1")

    def test_shell_wrappers_are_executable(self):
        for name in ("download.sh", "download_model.sh"):
            path = download.HERE / name
            self.assertTrue(path.is_file())
            self.assertTrue(os.access(path, os.X_OK))


class CliAndDownload(unittest.TestCase):
    """Exercise --list, local download verification."""

    def test_list_prints_complete_matrix_and_status(self):
        code, out, err = run_main(["--list"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 5)
        for row in download.load_variants():
            self.assertIn(row["filename"], out)
        self.assertEqual(out.count("downloadable"), 5)

    def test_cli_rejections_return_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            cases = [
                (["--target", "s100p"], "s100p"),
                (["--target", "x5", "--variant", "v3.1"], "x5 + v3.1"),
                (["--target", "x5", "--variant", "v9.9"], "Unknown variant"),
                (["--target", "x3"], "Unknown target"),
            ]
            for argv, message in cases:
                with self.subTest(argv=argv):
                    code, out, err = run_main(argv + ["--output-dir", tmp])
                    self.assertEqual(code, 2)
                    self.assertEqual(out, "")
                    self.assertIn(message, err)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_list_rejects_invalid_explicit_selection(self):
        cases = [
            (["--list", "--target", "s100p", "--variant", "v3.2"], "s100p"),
            (["--list", "--target", "x5", "--variant", "v3.1"], "x5 + v3.1"),
        ]
        for argv, message in cases:
            with self.subTest(argv=argv):
                code, out, err = run_main(argv)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn(message, err)

    def test_list_filters_supported_selection(self):
        code, out, err = run_main(["--list", "--target", "x5"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        lines = out.strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("x5\tv2.7\tDStereoV2.7_int16.bin"))
        code, out, err = run_main(["--list", "--target", "all", "--variant", "all"])
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(len(out.strip().splitlines()), 5)

    def _row(self):
        return next(
            row
            for row in download.load_variants()
            if (row["target"], row["variant"]) == ("x5", "v2.7")
        )

    def test_local_download_sha256_success(self):
        row = self._row()
        payload = b"DStereo offline test artifact"
        digest = hashlib.sha256(payload).hexdigest()
        with local_http(payload) as url, tempfile.TemporaryDirectory() as tmp:
            row.update(url=url, sha256=digest, size_bytes=len(payload))
            with patch.object(download, "load_variants", return_value=[row]):
                code, out, err = run_main(
                    ["--target", "x5", "--variant", "v2.7", "--output-dir", tmp]
                )
            destination = Path(tmp) / row["filename"]
            self.assertEqual(code, 0)
            self.assertEqual(err, "")
            self.assertEqual(destination.read_bytes(), payload)
            self.assertIn("Observed SHA-256: " + digest, out)

    def test_wrong_size_preserves_destination(self):
        row = self._row()
        payload = b"verified but unexpected length"
        with local_http(payload) as url, tempfile.TemporaryDirectory() as tmp:
            row.update(url=url, sha256=hashlib.sha256(payload).hexdigest())
            destination = Path(tmp) / row["filename"]
            destination.write_bytes(b"original")
            with self.assertRaisesRegex(ValueError, "Size mismatch"):
                download.download_variant(row, Path(tmp), force=True)
            self.assertEqual(destination.read_bytes(), b"original")
            self.assertEqual(list(Path(tmp).iterdir()), [destination])

    def test_local_download_sha256_mismatch_leaves_no_file(self):
        row = self._row()
        payload = b"DStereo tampered artifact"
        wrong = "0" * 64
        with local_http(payload) as url, tempfile.TemporaryDirectory() as tmp:
            row.update(url=url, sha256=wrong, size_bytes=len(payload))
            with patch.object(download, "load_variants", return_value=[row]):
                code, out, err = run_main(
                    ["--target", "x5", "--variant", "v2.7", "--output-dir", tmp]
                )
            destination = Path(tmp) / row["filename"]
            self.assertEqual(code, 2)
            self.assertEqual(out, "")
            self.assertIn("SHA-256 mismatch", err)
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_existing_file_mismatch_needs_force_to_replace(self):
        row = self._row()
        payload = b"DStereo replacement artifact"
        digest = hashlib.sha256(payload).hexdigest()
        with local_http(payload) as url, tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / row["filename"]
            destination.write_bytes(b"corrupt local bytes")
            row.update(url=url, sha256=digest, size_bytes=len(payload))
            with patch.object(download, "load_variants", return_value=[row]):
                code, _, err = run_main(
                    ["--target", "x5", "--variant", "v2.7", "--output-dir", tmp]
                )
                self.assertEqual(code, 2)
                self.assertIn("SHA-256 mismatch", err)
                self.assertEqual(destination.read_bytes(), b"corrupt local bytes")
                code, _, _ = run_main(
                    [
                        "--target",
                        "x5",
                        "--variant",
                        "v2.7",
                        "--output-dir",
                        tmp,
                        "--force",
                    ]
                )
            self.assertEqual(code, 0)
            self.assertEqual(destination.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
