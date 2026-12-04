"""Runs the examples in `bindings/python/examples/` and checks the user guide shows them.

Every Python or Rust block in `docs/guide/*.md` and `README.md` must be a verbatim
copy of an example file, and every output shown must be what the example prints
(the rules are in `tools/sync_guide.py`, which also rewrites the blocks). The Rust
examples run in the crates' `tests/examples.rs`.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]


def load_sync_guide():
    spec = importlib.util.spec_from_file_location("sync_guide", ROOT / "tools" / "sync_guide.py")
    if spec is None or spec.loader is None:
        raise ImportError("tools/sync_guide.py not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sync_guide = load_sync_guide()


class GuideExamplesTest(unittest.TestCase):
    def test_every_python_example_shows_its_output(self):
        shown = set()
        for page in sync_guide.pages():
            _, blocks = sync_guide.parse(page)
            shown.update(b["source"] for b in blocks if b.get("kind") == "output")
        for path in sorted(sync_guide.PYTHON_EXAMPLES.glob("*.py")):
            with self.subTest(example=path.name):
                self.assertIn(str(path.relative_to(ROOT)), shown)

    def test_guide_matches_examples(self):
        # Runs each Python example once and compares the pages with files and outputs.
        problems = sync_guide.problems()
        self.assertEqual(problems, [], "run tools/sync_guide.py after `maturin develop`")

    def test_check_catches_stale_and_unmarked_blocks(self):
        source = "bindings/python/examples/quickstart.py"
        good = (ROOT / source).read_text(encoding="utf-8").rstrip("\n")
        outputs = {source: "{'00': 493, '11': 507}\n"}
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.md"
            with mock.patch.object(sync_guide, "pages", lambda: [page]):
                cases = {
                    "fresh": (f"<!-- example: {source} -->\n```python\n{good}\n```\n", 0),
                    "stale": (f"<!-- example: {source} -->\n```python\n{good}  # edited\n```\n", 1),
                    "unmarked": ("```python\nprint(1)\n```\n", 1),
                    "wrong output": (f"<!-- output: {source} -->\n```text\n{{}}\n```\n", 1),
                }
                for name, (text, expected) in cases.items():
                    with self.subTest(case=name):
                        page.write_text(text, encoding="utf-8")
                        found = [
                            p for p in sync_guide.problems(dict(outputs)) if "page.md" in p
                        ]
                        self.assertEqual(len(found), expected, found)


if __name__ == "__main__":
    unittest.main()
