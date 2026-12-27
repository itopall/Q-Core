"""Runs the examples in `bindings/python/examples/` and checks the user guide shows them.

Every Python, Rust, C or JavaScript block in `docs/guide/*.md`, `README.md` and
`bindings/c/README.md` must be a verbatim copy of an example file, and every output
shown must be what the example prints (the rules are in `tools/sync_guide.py`, which
also rewrites the blocks). The Rust examples run in the crates' `tests/examples.rs`.
The C ones run in `bindings/c/tests/c_program.rs`, the JavaScript one in
`bindings/wasm/tests/node.rs` and the GDScript one in
`examples/godot-puzzle/tests/headless_check.gd`; here their output is only compared with their
`.expected.txt` files.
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

    def test_check_catches_stale_gdscript_blocks(self):
        source = "examples/godot-puzzle/guide/two_guards.gd"
        good = (ROOT / source).read_text(encoding="utf-8").rstrip("\n")
        printed = (ROOT / source).with_suffix(".expected.txt").read_text(encoding="utf-8")
        printed = printed.rstrip("\n")
        cases = {
            "fresh": (f"<!-- example: {source} -->\n```gdscript\n{good}\n```\n", 0),
            "stale": (f"<!-- example: {source} -->\n```gdscript\n{good} # edited\n```\n", 1),
            "unmarked snippet": ("```gdscript\nvar x := 1\n```\n", 0),
            "fresh output": (f"<!-- output: {source} -->\n```text\n{printed}\n```\n", 0),
            "wrong output": (f"<!-- output: {source} -->\n```text\n{printed}!\n```\n", 1),
        }
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.md"
            with mock.patch.object(sync_guide, "pages", lambda: [page]):
                for name, (text, expected) in cases.items():
                    with self.subTest(case=name):
                        page.write_text(text, encoding="utf-8")
                        found = [p for p in sync_guide.problems() if "page.md" in p]
                        self.assertEqual(len(found), expected, found)

    def test_check_catches_stale_and_unmarked_c_blocks(self):
        source = "examples/c-director/director.c"
        good = (ROOT / source).read_text(encoding="utf-8").rstrip("\n")
        printed = (ROOT / source).with_suffix(".expected.txt").read_text(encoding="utf-8")
        printed = printed.rstrip("\n")
        shown_nowhere = f"{source} is shown on no guide page"
        cases = {
            "fresh": (f"<!-- example: {source} -->\n```c\n{good}\n```\n", None),
            "stale": (
                f"<!-- example: {source} -->\n```c\n{good} /* edited */\n```\n",
                f"differs from example of {source}",
            ),
            "unmarked": ("```c\nint x;\n```\n", "c block without an example marker"),
            "missing file": (
                "<!-- example: examples/none.c -->\n```c\nint x;\n```\n",
                "examples/none.c does not exist",
            ),
            "fresh output": (f"<!-- output: {source} -->\n```text\n{printed}\n```\n", None),
            "wrong output": (
                f"<!-- output: {source} -->\n```text\n{printed}!\n```\n",
                f"differs from output of {source}",
            ),
            "output without its file": (
                "<!-- output: bindings/c/tests/parity.c -->\n```text\n```\n",
                "bindings/c/tests/parity.expected.txt does not exist",
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / "page.md"
            with mock.patch.object(sync_guide, "pages", lambda: [page]):
                for name, (text, message) in cases.items():
                    with self.subTest(case=name):
                        page.write_text(text, encoding="utf-8")
                        problems = sync_guide.problems()
                        found = [p for p in problems if "page.md" in p]
                        self.assertEqual(len(found), 0 if message is None else 1, found)
                        if message is not None:
                            self.assertIn(message, found[0])
                        shown = f"<!-- example: {source} -->" in text
                        self.assertEqual(shown_nowhere in problems, not shown)


if __name__ == "__main__":
    unittest.main()
