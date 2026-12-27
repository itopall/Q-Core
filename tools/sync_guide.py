"""Keeps the code in the user guide identical to the example files it shows.

Guide pages (`docs/guide/*.md`, `README.md` and `bindings/c/README.md`) never hold
hand-typed Python, Rust, C or JavaScript. Each such code block follows a marker naming its source,
and each shown output follows a marker naming the example that prints it:

    <!-- example: bindings/python/examples/first_circuit.py -->
    ```python
    ...the file, verbatim...
    ```

    <!-- output: bindings/python/examples/first_circuit.py -->
    ```text
    ...what the example prints...
    ```

The output of a C, JavaScript or GDScript example is read from the `.expected.txt` file
beside it, because running it needs the C library, the WebAssembly package or Godot;
`bindings/c/tests/c_program.rs`, `bindings/wasm/tests/node.rs` and
`examples/godot-puzzle/tests/headless_check.gd` check that the program prints that text.
A GDScript block needs no marker, because short snippets are common there.

`bindings/python/tests/test_examples.py` fails when a block differs from its file or
output, when a page holds an unmarked Python, Rust, C or JavaScript block, or when an example is
shown on no page. To rewrite the blocks after changing an example (after
`maturin develop`, see README.md):

    .venv-fixtures/bin/python -I tools/sync_guide.py
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXAMPLES = ROOT / "bindings" / "python" / "examples"
RUST_EXAMPLES = [
    ROOT / "crates" / name / "examples"
    for name in ("qcore-rt", "qcore-qasm", "qcore-director")
]
C_EXAMPLES = [ROOT / "examples" / "c-director", ROOT / "bindings" / "c" / "examples"]
JS_EXAMPLES = ROOT / "bindings" / "wasm" / "examples"
GD_EXAMPLES = ROOT / "examples" / "godot-puzzle" / "guide"
# Examples whose output is read from the `.expected.txt` file beside them.
STORED_OUTPUT = (".c", ".mjs", ".gd")
MARKER = re.compile(r"^<!-- (example|output): (\S+) -->$")
FENCE = re.compile(r"^```(\w*)$")
CHECKED_LANGUAGES = ("python", "rust", "c", "js")


def pages():
    """The files whose code blocks are checked."""
    guide = sorted((ROOT / "docs" / "guide").glob("*.md"))
    return guide + [ROOT / "README.md", ROOT / "bindings" / "c" / "README.md"]


def examples():
    """Every example the guide must show."""
    rust = [path for folder in RUST_EXAMPLES for path in sorted(folder.glob("*.rs"))]
    c = [path for folder in C_EXAMPLES for path in sorted(folder.glob("*.c"))]
    js = sorted(JS_EXAMPLES.glob("*.mjs"))
    gd = sorted(GD_EXAMPLES.glob("*.gd"))
    return sorted(PYTHON_EXAMPLES.glob("*.py")) + rust + c + js + gd


def display(path):
    """`path` relative to the repository root when it is inside it."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def expected_output(path):
    """The file with the output of the C, JavaScript or GDScript example `path`."""
    return path.with_suffix(".expected.txt")


def run_example(path):
    """Runs a Python or Rust example as a user would and returns its standard output.

    For a C, JavaScript or GDScript example, returns its `.expected.txt` file instead.
    """
    if path.suffix in STORED_OUTPUT:
        return expected_output(path).read_text(encoding="utf-8")
    if path.suffix == ".py":
        cmd = [sys.executable, "-I", "-W", "error::DeprecationWarning", str(path)]
    elif path.suffix == ".rs":
        crate = path.parents[1].name
        cmd = ["cargo", "run", "--quiet", "-p", crate, "--example", path.stem]
    else:
        raise RuntimeError(f"unsupported example type: {display(path)}")
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{display(path)} failed:\n{result.stderr}")
    return result.stdout


def parse(page):
    """Splits a page into lines and its fenced blocks.

    Returns `(lines, blocks)`; each block is a dict with `lang`, `start` and `end`
    (line indices of the body, end exclusive) and, when the nearest preceding
    non-blank line is a marker, `kind` (`"example"` or `"output"`) and `source`.
    """
    lines = page.read_text(encoding="utf-8").split("\n")
    blocks = []
    i = 0
    while i < len(lines):
        fence = FENCE.match(lines[i])
        if not fence:
            i += 1
            continue
        end = i + 1
        while end < len(lines) and lines[end] != "```":
            end += 1
        if end == len(lines):
            raise ValueError(f"{display(page)}:{i + 1}: unclosed code block")
        block = {"lang": fence.group(1), "start": i + 1, "end": end, "line": i + 1}
        j = i - 1
        while j >= 0 and not lines[j].strip():
            j -= 1
        marker = MARKER.match(lines[j]) if j >= 0 else None
        if marker:
            block["kind"], block["source"] = marker.group(1), marker.group(2)
        blocks.append(block)
        i = end + 1
    return lines, blocks


def expected_body(block, outputs):
    """The text a marked block must hold, without its trailing newline."""
    path = ROOT / block["source"]
    if block["kind"] == "example":
        text = path.read_text(encoding="utf-8")
    else:
        if block["source"] not in outputs:
            outputs[block["source"]] = run_example(path)
        text = outputs[block["source"]]
    return text[:-1] if text.endswith("\n") else text


def problems(outputs=None):
    """Every mismatch between the pages and the examples, as readable strings."""
    outputs = {} if outputs is None else outputs
    found = []
    shown = set()
    for page in pages():
        name = display(page)
        lines, blocks = parse(page)
        for block in blocks:
            where = f"{name}:{block['line']}"
            if "kind" not in block:
                if block["lang"] in CHECKED_LANGUAGES:
                    found.append(f"{where}: {block['lang']} block without an example marker")
                continue
            path = ROOT / block["source"]
            if not path.is_file():
                found.append(f"{where}: {block['source']} does not exist")
                continue
            if block["kind"] == "example":
                shown.add(path)
            elif path.suffix not in (".py", ".rs", *STORED_OUTPUT):
                found.append(f"{where}: no checked output for {path.suffix or path.name} examples")
                continue
            elif path.suffix in STORED_OUTPUT and not expected_output(path).is_file():
                found.append(f"{where}: {display(expected_output(path))} does not exist")
                continue
            body = "\n".join(lines[block["start"] : block["end"]])
            if body != expected_body(block, outputs):
                found.append(f"{where}: differs from {block['kind']} of {block['source']}")
    for path in examples():
        if path not in shown:
            found.append(f"{display(path)} is shown on no guide page")
    return found


def sync():
    """Rewrites every marked block from its file or output; returns the pages changed."""
    outputs = {}
    changed = []
    for page in pages():
        lines, blocks = parse(page)
        for block in reversed(blocks):
            if "kind" in block and (ROOT / block["source"]).is_file():
                body = expected_body(block, outputs).split("\n")
                lines[block["start"] : block["end"]] = body
        text = "\n".join(lines)
        if text != page.read_text(encoding="utf-8"):
            page.write_text(text, encoding="utf-8")
            changed.append(display(page))
    return changed


def main():
    for page in sync():
        print(f"updated {page}")
    remaining = problems()
    for problem in remaining:
        print(problem, file=sys.stderr)
    return 1 if remaining else 0


if __name__ == "__main__":
    sys.exit(main())
