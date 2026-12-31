"""Pack the Godot extension's release libraries as an addon (docs/game-session.md D7).

Writes bindings/godot/target/qcore-godot-<version>.zip with addons/qcore: the libraries, the
.gdextension file, a readme, the Godot pages of the user guide and the licences. The release
workflow builds the libraries;
tools/check_godot_addon.py loads the result in Godot.

    python3 tools/package_godot_addon.py --linux libqcore_godot.so --windows qcore_godot.dll \\
        --android-arm64 libqcore_godot.android.arm64.so --android-x86-64 libqcore_godot.android.x86_64.so
"""

import argparse
import json
import re
import shutil
import struct
import zipfile
from pathlib import Path

from export_dungeon_web import ROOT, fail, output_of

CRATE = ROOT / "bindings" / "godot"
TARGETS = ("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-linux-android", "x86_64-linux-android")
MAX_GLIBC = (2, 28)  # The manylinux_2_28 image of the release workflow, as for the wheels.
ELF_X86_64, ELF_AARCH64 = 62, 183
# Phones with Android 15 or newer may use memory pages of 16 KiB and refuse a smaller alignment.
ANDROID_PAGE = 16 * 1024
# The guide pages the addon carries, since the repository is private (#534).
GUIDE_PAGES = ("godot.md", "godot-games.md", "director.md")
LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]*)\)")
GDEXT_LICENSE = """\
godot-rust (gdext), the Rust bindings for Godot, is under the Mozilla Public License 2.0:
https://www.mozilla.org/MPL/2.0/
Its source, unmodified and in the versions used here:

"""


def check_libraries(linux, windows):
    """Refuses a library that would not load on a player's machine."""
    data = linux.read_bytes()
    if not data.startswith(b"\x7fELF"):
        fail(f"{linux} is not a Linux library")
    needed = max((int(a), int(b)) for a, b in re.findall(rb"GLIBC_(\d+)\.(\d+)", data))
    if needed > MAX_GLIBC:
        fail(f"{linux} needs glibc {needed[0]}.{needed[1]}, newer than {MAX_GLIBC[0]}.{MAX_GLIBC[1]}")
    data = windows.read_bytes()
    if not data.startswith(b"MZ"):
        fail(f"{windows} is not a Windows library")
    runtime = re.search(rb"(?i)(vcruntime|msvcp)\d+\w*\.dll", data)
    if runtime:
        fail(f"{windows} needs {runtime[0].decode()}: build it with -C target-feature=+crt-static")


def check_android(path, machine):
    """Refuses an Android library for another processor, or one that a phone would not load."""
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", data, 18)[0] != machine:
        fail(f"{path} is not a 64-bit library for ELF machine {machine}")
    if b"GLIBC_" in data:
        fail(f"{path} is linked against glibc, not Android's C library")
    start, size, count = struct.unpack_from("<Q", data, 32)[0], *struct.unpack_from("<HH", data, 54)
    segments = [struct.unpack_from("<I44xQ", data, start + size * k) for k in range(count)]
    # Type 1 is a part that is loaded into memory.
    if not all(align >= ANDROID_PAGE for kind, align in segments if kind == 1):
        fail(f"{path} is not aligned for memory pages of 16 KiB")
    if b"gdext_rust_init" not in data:
        fail(f"{path} has no entry point for Godot")


def guide_text(text, pages=GUIDE_PAGES):
    """A guide page for the addon: links to the other carried pages and to https addresses stay,
    any other link becomes its text, since its target is not in the archive."""

    def keep_or_unlink(match):
        words, target = match[1], match[2]
        if target.startswith("https://") or target.split("#", 1)[0] in pages:
            return match[0]
        return words

    return LINK.sub(keep_or_unlink, text)


def write_guide(folder):
    """The Godot pages of the user guide."""
    folder.mkdir()
    for page in GUIDE_PAGES:
        text = (ROOT / "docs" / "guide" / page).read_text(encoding="utf-8")
        (folder / page).write_text(guide_text(text), encoding="utf-8", newline="\n")


def write_licenses(folder):
    """The licences of everything in the libraries."""
    folder.mkdir()
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        shutil.copyfile(ROOT / name, folder / f"Q-Core-{name}.txt")
    sysroot = Path(output_of(["rustc", "--print", "sysroot"]))
    shutil.copyfile(sysroot / "share" / "doc" / "rust" / "COPYRIGHT-library.html", folder / "Rust-standard-library.html")

    manifest = ["--locked", "--manifest-path", CRATE / "Cargo.toml"]
    linked = set()
    for target in TARGETS:
        tree = ["cargo", "tree", *manifest, "--target", target, "--edges", "normal,no-proc-macro", "--prefix", "none"]
        linked |= {tuple(line.split()[:2]) for line in output_of(tree).splitlines()}
    metadata = json.loads(output_of(["cargo", "metadata", *manifest, "--format-version", "1"]))
    texts, gdext = [], []
    for package in metadata["packages"]:
        name, version = package["name"], package["version"]
        if package["source"] is None or (name, f"v{version}") not in linked:
            continue
        if package["license"] == "MPL-2.0":
            gdext.append(f"https://crates.io/crates/{name}/{version}")
            continue
        files = sorted(Path(package["manifest_path"]).parent.glob("LICENSE*"))
        if not files:
            fail(f"{name} {version} has no licence file")
        texts.append(f"===== {name} {version}: {package['license']} =====\n")
        texts.extend(path.read_text(encoding="utf-8") for path in files)
    if not texts or not any("/godot/" in line for line in gdext):
        fail(f"unexpected dependencies: {len(texts)} licence texts, godot-rust crates {gdext}")
    (folder / "Rust-crates.txt").write_text("\n".join(texts), encoding="utf-8")
    (folder / "godot-rust.txt").write_text(GDEXT_LICENSE + "\n".join(gdext) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--linux", required=True, type=Path, help="the release libqcore_godot.so")
    parser.add_argument("--windows", required=True, type=Path, help="the release qcore_godot.dll")
    parser.add_argument("--android-arm64", required=True, type=Path, help="the release library for phones")
    parser.add_argument("--android-x86-64", required=True, type=Path, help="the release library for emulators")
    args = parser.parse_args()
    check_libraries(args.linux, args.windows)
    check_android(args.android_arm64, ELF_AARCH64)
    check_android(args.android_x86_64, ELF_X86_64)

    pkgid = output_of(["cargo", "pkgid", "--locked", "--manifest-path", CRATE / "Cargo.toml"])
    name = f"qcore-godot-{pkgid.rsplit('#', 1)[1].rsplit('@', 1)[-1]}"
    root = CRATE / "target" / name
    if root.exists():
        shutil.rmtree(root)
    addon = root / "addons" / "qcore"
    shutil.copytree(CRATE / "addon", addon)
    (addon / "bin").mkdir()
    shutil.copyfile(args.linux, addon / "bin" / "libqcore_godot.so")
    shutil.copyfile(args.windows, addon / "bin" / "qcore_godot.dll")
    shutil.copyfile(args.android_arm64, addon / "bin" / "libqcore_godot.android.arm64.so")
    shutil.copyfile(args.android_x86_64, addon / "bin" / "libqcore_godot.android.x86_64.so")
    write_guide(addon / "guide")
    write_licenses(addon / "licenses")

    archive = root.with_name(f"{name}.zip")
    with zipfile.ZipFile(archive, "w") as out:
        for path in sorted(path for path in root.rglob("*") if path.is_file()):
            entry = zipfile.ZipInfo(path.relative_to(root).as_posix())  # Dated 1980.
            entry.external_attr = 0o644 << 16
            out.writestr(entry, path.read_bytes(), zipfile.ZIP_DEFLATED, compresslevel=9)
    print(f"wrote {archive}")


if __name__ == "__main__":
    main()
