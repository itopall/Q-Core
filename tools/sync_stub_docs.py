"""Writes the docstrings of the Python type stub from the compiled module.

`bindings/python/src/lib.rs` is the single source of every public Python docstring
(`///` comments, what `help()` shows). The stub `bindings/python/python/qcore/__init__.pyi`
repeats them for IDEs; this tool rewrites each public class, function, method and
property docstring in the stub with the runtime `__doc__`, verbatim, and touches nothing
else (signatures, private aliases and their docstrings stay hand-written).

`bindings/python/tests/test_qcore.py` (`StubDocstringSyncTests`) fails when the stub is
stale. To rewrite it after editing a docstring in `lib.rs` (after `maturin develop`,
see README.md):

    .venv-fixtures/bin/python -I tools/sync_stub_docs.py

`--check` only reports (exit status 1 when the stub is stale).
"""

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUB = ROOT / "bindings" / "python" / "python" / "qcore" / "__init__.pyi"


def public(node):
    return not node.name.startswith("_")


def docstring_targets(tree, module):
    """Yields `(qualified name, docstring statement, runtime docstring)` for each public item."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and public(node):
            yield node.name, node, getattr(module, node.name).__doc__
        elif isinstance(node, ast.ClassDef) and public(node):
            runtime_cls = getattr(module, node.name)
            yield node.name, node, runtime_cls.__doc__
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and public(fn):
                    yield f"{node.name}.{fn.name}", fn, getattr(runtime_cls, fn.name).__doc__


def literal(doc, indent):
    """The stub source lines of a docstring statement: `\"\"\"` hugging the text, blank lines empty."""
    lines = [line.rstrip() for line in doc.strip().split("\n")]
    lines[0] = f'{indent}"""{lines[0]}'
    lines[1:] = [f"{indent}{line}" if line else "" for line in lines[1:]]
    lines[-1] += '"""'
    return lines


def render(stub_text, module):
    """The stub with every public docstring replaced by the runtime one."""
    tree = ast.parse(stub_text)
    lines = stub_text.split("\n")
    edits = []  # (first line index, end line index, new lines)
    for name, node, doc in docstring_targets(tree, module):
        if not (doc and doc.strip()):
            raise SystemExit(f"{name}: no runtime docstring (add `///` in src/lib.rs)")
        if '"""' in doc or "\\" in doc or doc.strip().endswith('"'):
            raise SystemExit(f"{name}: the docstring holds a backslash or a double quote at an edge")
        first = node.body[0]
        if not (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)):
            raise SystemExit(f"{name}: the stub has no docstring statement")
        edits.append((first.lineno - 1, first.end_lineno, literal(doc, " " * first.col_offset)))
    for start, end, new in sorted(edits, reverse=True):
        lines[start:end] = new
    return "\n".join(lines)


def main(argv):
    if len(argv) > 1 and argv[1] != "--check":
        raise SystemExit(__doc__)
    import qcore

    current = STUB.read_text(encoding="utf-8")
    wanted = render(current, qcore)
    if wanted == current:
        print(f"{STUB.relative_to(ROOT)}: docstrings up to date")
        return 0
    if len(argv) > 1:
        print(f"{STUB.relative_to(ROOT)}: stale, run tools/sync_stub_docs.py", file=sys.stderr)
        return 1
    STUB.write_text(wanted, encoding="utf-8")
    print(f"{STUB.relative_to(ROOT)}: docstrings rewritten")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
