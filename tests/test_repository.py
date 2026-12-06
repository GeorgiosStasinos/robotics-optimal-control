"""Static repository integrity checks; not numerical validation."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class RepositoryTests(unittest.TestCase):
    def test_python_syntax(self):
        scripts = sorted(ROOT.glob("0*/*.py"))
        self.assertEqual(len(scripts), 12)
        for script in scripts:
            with self.subTest(script=script.name):
                ast.parse(script.read_bytes(), filename=str(script))

    def test_assignment_pages_and_results(self):
        folders = sorted(p for p in ROOT.glob("0*") if p.is_dir())
        self.assertEqual(len(folders), 4)
        for folder in folders:
            with self.subTest(folder=folder.name):
                self.assertTrue((folder / "README.md").is_file())
                self.assertTrue(list((folder / "results").glob("*.png")))

if __name__ == "__main__":
    unittest.main()
