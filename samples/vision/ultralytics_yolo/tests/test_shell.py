"""Execute real shell entry points using this test's Python interpreter.

The historical platforms/ shell trees live in git history; the pinned
commits are recorded in utils/py_utils/legacy_platforms.py.
"""
from pathlib import Path
import os, re, shlex, shutil, subprocess, sys, tempfile, unittest

S = Path(__file__).resolve().parents[1]
BASH = 'C:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else shutil.which('bash')


@unittest.skipUnless(BASH and Path(BASH).exists(), 'Bash required')
class ShellEntrypoints(unittest.TestCase):
    def test_syntax_and_public_downloads(self):
        with tempfile.TemporaryDirectory() as directory:
            launcher = Path(directory) / 'python3'
            launcher.write_text('#!/bin/sh\nexec ' + shlex.quote(Path(sys.executable).as_posix()) + ' "$@"\n', encoding='utf-8')
            launcher.chmod(0o755)
            env = dict(os.environ, PATH=directory + os.pathsep + os.environ['PATH'])
            def run(path, *args):
                result = subprocess.run([BASH, str(path), *args], env=env, cwd=directory,
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                return result.stdout
            for script in S.rglob('*.sh'):
                result = subprocess.run([BASH, '-n', str(script)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            result = run(S / 'runtime/python/run.sh', 'cls', '--platform', 's100', '--dry-run')
            self.assertIn('[dry-run]', result)
            bundle_dir = Path(directory) / 'yolo26n_seg_rdk_model'
            bundle_dir.mkdir()
            (bundle_dir / 'yolo26n_seg_bayese_640x640_nv12.bin').write_bytes(b'bin')
            (bundle_dir / 'tail.onnx').write_bytes(b'onnx')
            (bundle_dir / 'metadata.yaml').write_text(
                'task: segment\nimgsz: [640, 640]\nnames:\n  0: person\nargs:\n  format: rdk\n',
                encoding='utf-8',
            )
            bundle_out = run(
                S / 'runtime/python/run.sh',
                '--platform', 'x5',
                '--model-path', str(bundle_dir),
                '--dry-run',
            )
            self.assertIn('[dry-run]', bundle_out)
            self.assertIn('task=seg', bundle_out)


if __name__ == '__main__':
    unittest.main()
