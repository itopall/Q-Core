"""Load the packed Godot addon in a project and run the puzzle's headless check on it.

Copies examples/godot-puzzle to a temporary folder, replaces its extension by the archive's
and runs tests/headless_check.gd there. Works on Linux and Windows.

    python3 tools/check_godot_addon.py --godot /path/to/Godot qcore-godot-0.22.0.zip
"""

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PUZZLE = Path(__file__).resolve().parent.parent / "examples" / "godot-puzzle"


def run_godot(godot, project, *arguments):
    command = [godot, "--headless", "--path", project, *arguments]
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    sys.stdout.buffer.write(result.stdout)
    sys.stdout.flush()
    if result.returncode != 0:
        sys.exit(f"error: Godot ended with exit code {result.returncode}")
    return result.stdout.decode("utf-8", "replace").splitlines()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--godot", required=True, type=Path, help="the Godot 4.8 editor binary")
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        project = Path(folder) / "project"
        shutil.copytree(PUZZLE, project, ignore=shutil.ignore_patterns(".godot", "qcore.gdextension*"))
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(project)
        # Godot 4.8 aborts when the first import of a project discovers a new extension.
        (project / ".godot").mkdir()
        (project / ".godot" / "extension_list.cfg").write_text("res://addons/qcore/qcore.gdextension\n")
        godot = args.godot.resolve()
        run_godot(godot, project, "--import")
        lines = run_godot(godot, project, "--script", "res://tests/headless_check.gd")
    if not any(line.startswith("SUMMARY: PASSED") for line in lines):
        sys.exit("error: the headless check did not pass")


if __name__ == "__main__":
    main()
