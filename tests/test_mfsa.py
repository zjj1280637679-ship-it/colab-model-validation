"""Check the MFSA data release offline. No Colab, weights, NumPy or training needed."""
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1] / "mfsa"


class MFSAReleaseTests(unittest.TestCase):
    def test_archived_evidence(self):
        manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf-8")
        files = {p for p in ROOT.glob("*/*") if p.suffix in {".csv", ".txt", ".pdf"}}
        entries = [line.split("  ", 1) for line in manifest.splitlines()]
        self.assertEqual(files, {ROOT / path for _, path in entries})
        for expected, path in entries:
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), expected, path)

    def test_sources(self):
        for path in [*ROOT.glob("*.py"), *ROOT.glob("*/*.py")]:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_math_and_csv(self):
        for name in ("audit.py", "verify_results.py"):
            with self.subTest(name=name):
                result = subprocess.run([sys.executable, "-I", "-S", str(ROOT / name)],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
