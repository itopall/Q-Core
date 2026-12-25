"""Export examples/dungeon for the web (docs/webassembly.md D3 and D6).

Builds the desktop extension (Godot loads it to compile the scripts) and the WebAssembly
one, fetches the one export template needed, and writes the page to
bindings/godot-web/target/dungeon-web and, with a guide for players and the licences, the
release archive beside it. Setup: bindings/godot-web/README.md.

    python3 tools/export_dungeon_web.py --godot /path/to/Godot_v4.8-stable_linux.x86_64
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT / "examples" / "dungeon"
WEB_CRATE = ROOT / "bindings" / "godot-web"
TARGET = WEB_CRATE / "target"
OUT = TARGET / "dungeon-web"

WEB_TARGET = "wasm32-unknown-emscripten"
GDEXT_LICENSE = """\
gdext, the Rust bindings for Godot, is under the Mozilla Public License 2.0:
https://www.mozilla.org/MPL/2.0/
Its source, unmodified and in the version used here:
"""

GODOT_VERSION = "4.8.stable"
EMSCRIPTEN_VERSION = "6.0.12"  # The version that built Godot's own templates.
TEMPLATE = "web_dlink_nothreads_release.zip"
TEMPLATE_SHA256 = "24dd29952a65a6d5f10991d51f097b66fe6712de2f8078baae234437cf81b745"
TEMPLATES_URL = (
    "https://github.com/godotengine/godot/releases/download/4.8-stable/"
    "Godot_v4.8-stable_export_templates.tpz"
)
PAGE_FILES = ("index.html", "index.js", "index.wasm", "index.side.wasm", "index.pck", "qcore_godot.wasm")


class RemoteFile(io.RawIOBase):
    """A file on a server, read by byte ranges: the archive has 1.35 GB, the template 11 MB."""

    def __init__(self, url):
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=60) as reply:
            self.url = reply.geturl()
            self.size = int(reply.headers["Content-Length"])
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence] + offset
        return self.position

    def read(self, count=-1):
        end = self.size if count < 0 else min(self.size, self.position + count)
        if self.position >= end:
            return b""
        headers = {"Range": f"bytes={self.position}-{end - 1}"}
        with urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=60) as reply:
            if reply.status != 206:
                raise OSError(f"{self.url}: the server ignores byte ranges")
            data = reply.read()
        self.position += len(data)
        return data


def fail(message):
    sys.exit(f"error: {message}")


def run(command, cwd=ROOT, env=None):
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def run_godot(command, env):
    """Godot reports a script that does not compile and still exits with 0."""
    print("+", " ".join(str(part) for part in command), flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout, flush=True)
    if result.returncode != 0 or "SCRIPT ERROR" in result.stdout:
        fail(f"Godot failed (exit code {result.returncode})")


def output_of(command, cwd=ROOT):
    try:
        return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as error:
        fail(f"cannot run {command[0]}: {error}")


def install_template(data_home):
    """Puts the template where Godot looks for it, under a data directory of our own."""
    path = data_home / "godot" / "export_templates" / GODOT_VERSION / TEMPLATE
    if not path.exists():
        print(f"fetching {TEMPLATE}", flush=True)
        with zipfile.ZipFile(RemoteFile(TEMPLATES_URL)) as archive:
            data = archive.read(f"templates/{TEMPLATE}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TEMPLATE_SHA256:
        path.unlink()
        fail(f"{TEMPLATE} has SHA-256 {digest}, expected {TEMPLATE_SHA256}")


def path_remaps():
    """Rust flags that keep this machine's directories out of the panic messages."""
    sysroot = output_of(["rustc", "--print", "sysroot"], cwd=WEB_CRATE)
    cargo_home = os.environ.get("CARGO_HOME", Path.home() / ".cargo")
    flags = [f"--remap-path-prefix={old}={new}" for old, new in ((cargo_home, "cargo"), (sysroot, "rust"), (ROOT, "qcore"))]
    # Cargo adds this list to the flags in .cargo/config.toml; RUSTFLAGS would replace them.
    return ["--config", f"target.{WEB_TARGET}.rustflags={json.dumps(flags)}"]


def write_licenses(folder, godot, godot_env):
    """The licences of everything in the page, from the sources that it was built from."""
    folder.mkdir()
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        shutil.copyfile(ROOT / name, folder / f"Q-Core-{name}.txt")
    run_godot([godot, "--headless", "--script", ROOT / "tools" / "godot_licenses.gd", "--", folder / "Godot.txt"], godot_env)
    sysroot = Path(output_of(["rustc", "--print", "sysroot"], cwd=WEB_CRATE))
    shutil.copyfile(sysroot / "share" / "doc" / "rust" / "COPYRIGHT-library.html", folder / "Rust-standard-library.html")

    tree = ["cargo", "tree", "--locked", "--target", WEB_TARGET, "--edges", "normal,no-proc-macro"]
    linked = {tuple(line.split()[:2]) for line in output_of([*tree, "--prefix", "none"], cwd=WEB_CRATE).splitlines()}
    metadata = json.loads(output_of(["cargo", "metadata", "--locked", "--format-version", "1"], cwd=WEB_CRATE))
    texts, gdext = [], set()
    for package in metadata["packages"]:
        source = package["source"]
        if source is None or (package["name"], f"v{package['version']}") not in linked:
            continue
        if source.startswith("git+https://github.com/godot-rust/gdext"):
            gdext.add(source.rsplit("#", 1)[1])
            continue
        files = sorted(Path(package["manifest_path"]).parent.glob("LICENSE*"))
        if not files:
            fail(f"{package['name']} {package['version']} has no licence file")
        texts.append(f"===== {package['name']} {package['version']}: {package['license']} =====\n")
        texts.extend(path.read_text(encoding="utf-8") for path in files)
    if not texts or len(gdext) != 1:
        fail(f"unexpected dependencies: {len(texts)} licence texts, gdext commits {sorted(gdext)}")
    (folder / "Rust-crates.txt").write_text("\n".join(texts), encoding="utf-8")
    (folder / "gdext.txt").write_text(f"{GDEXT_LICENSE}https://github.com/godot-rust/gdext/tree/{gdext.pop()}\n", encoding="utf-8")


def write_archive(version, godot, godot_env):
    """The page as a release asset; the same files give the same archive."""
    name = f"qcore-dungeon-web-{version}"
    folder = TARGET / name
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(OUT, folder / "game")
    shutil.copyfile(PROJECT / "web-readme.txt", folder / "README.txt")
    write_licenses(folder / "licenses", godot, godot_env)
    archive = TARGET / f"{name}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
        for path in sorted(path for path in folder.rglob("*") if path.is_file()):
            entry = zipfile.ZipInfo(path.relative_to(TARGET).as_posix())  # Dated 1980.
            entry.external_attr = 0o644 << 16
            out.writestr(entry, path.read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=9)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_name(f"{archive.name}.sha256").write_text(f"{digest}  {archive.name}\n")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--godot", required=True, type=Path, help="the Godot 4.8 editor binary")
    godot = parser.parse_args().godot.resolve()

    version = output_of([godot, "--version"])
    if not version.startswith(GODOT_VERSION + "."):
        fail(f"{godot} is Godot {version}, expected {GODOT_VERSION}")
    emcc = output_of(["emcc", "--version"]).splitlines()[0]
    if f" {EMSCRIPTEN_VERSION} " not in emcc:
        fail(f"expected Emscripten {EMSCRIPTEN_VERSION}, found: {emcc}")

    run(["cargo", "build", "--locked", "--manifest-path", ROOT / "bindings" / "godot" / "Cargo.toml"])
    # Cargo and rustup read the crate's settings from the directory they run in. An inherited
    # toolchain or RUSTFLAGS would override them.
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTUP_TOOLCHAIN", "RUSTFLAGS", "CARGO_TARGET_DIR")}
    env["GODOT4_BIN"] = str(godot)
    run(["cargo", "build", "--release", "--locked", *path_remaps()], cwd=WEB_CRATE, env=env)
    release = TARGET / WEB_TARGET / "release"
    # gdext looks for the module under the name of the crate that defines the classes.
    shutil.copyfile(release / "qcore_godot_web.wasm", release / "qcore_godot.wasm")

    homes = {f"XDG_{kind}_HOME": TARGET / "godot-home" / kind.lower() for kind in ("DATA", "CONFIG", "CACHE")}
    install_template(homes["XDG_DATA_HOME"])
    godot_env = {**os.environ, **{key: str(path) for key, path in homes.items()}}
    # Godot 4.8 aborts when the first import of a project discovers a new extension.
    extensions = PROJECT / ".godot" / "extension_list.cfg"
    extensions.parent.mkdir(exist_ok=True)
    extensions.write_text("res://qcore.gdextension\n")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    run_godot([godot, "--headless", "--path", PROJECT, "--import"], godot_env)
    run_godot([godot, "--headless", "--path", PROJECT, "--export-release", "Web", OUT / "index.html"], godot_env)

    missing = [name for name in PAGE_FILES if not (OUT / name).is_file()]
    if missing:
        fail(f"the export left out {', '.join(missing)}")
    for name in ("qcore_godot.wasm", "index.pck"):
        if str(Path.home()).encode() in (OUT / name).read_bytes():
            fail(f"{name} holds paths of this machine")
    version = output_of(["cargo", "pkgid", "--locked"], cwd=WEB_CRATE).rsplit("#", 1)[1].rsplit("@", 1)[-1]
    archive = write_archive(version, godot, godot_env)
    print(f"wrote {archive}\nwrote {OUT}\nserve it with: python3 -m http.server --bind 127.0.0.1 --directory {OUT} 8000")


if __name__ == "__main__":
    main()
