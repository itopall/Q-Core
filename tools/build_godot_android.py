"""Build the Godot extension for Android with the NDK (docs/game-session.md, #552).

Writes libqcore_godot.android.arm64.so for phones and libqcore_godot.android.x86_64.so for emulators.
Needs the Rust targets aarch64-linux-android and x86_64-linux-android. With --test it also runs the
binding's tests in the arm64 build, on Android's C library, through qemu-aarch64-static.

    python3 tools/build_godot_android.py --ndk ~/Android/Sdk/ndk/29.0.14206865 --out libraries
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from export_dungeon_web import ROOT, fail

CRATE = ROOT / "bindings" / "godot"
API = 24  # Android 7, the oldest version Godot 4.8 exports to.
TARGETS = {"arm64": "aarch64-linux-android", "x86_64": "x86_64-linux-android"}
EMULATOR = "qemu-aarch64-static"


def cargo(ndk, target, arguments, extra=()):
    """Runs cargo with the NDK's linker for `target`."""
    host = "windows-x86_64" if os.name == "nt" else "darwin-x86_64" if sys.platform == "darwin" else "linux-x86_64"
    linker = ndk / "toolchains" / "llvm" / "prebuilt" / host / "bin" / f"{target}{API}-clang"
    if os.name == "nt":
        linker = linker.with_name(linker.name + ".cmd")
    if not linker.is_file():
        fail(f"no NDK at {ndk}: {linker} is missing")
    prefix = "CARGO_TARGET_" + target.upper().replace("-", "_")
    # Memory pages of 16 KiB: the default only from NDK r28 on.
    flags = ["-C", "link-arg=-Wl,-z,max-page-size=16384", *extra]
    environment = os.environ | {
        f"{prefix}_LINKER": str(linker),
        f"{prefix}_RUSTFLAGS": " ".join(flags),
        f"{prefix}_RUNNER": EMULATOR,
        "CARGO_PROFILE_RELEASE_STRIP": "symbols",
    }
    environment.pop("RUSTFLAGS", None)  # It would take the place of the flags above.
    command = ["cargo", *arguments, "--release", "--locked", "--target", target]
    command += ["--manifest-path", str(CRATE / "Cargo.toml")]
    if subprocess.run(command, env=environment, check=False).returncode != 0:
        fail(f"cargo {arguments[0]} failed for {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ndk", required=True, type=Path, help="the folder of the Android NDK")
    parser.add_argument("--out", required=True, type=Path, help="where the libraries go")
    parser.add_argument("--test", action="store_true", help=f"also run the arm64 tests, needs {EMULATOR}")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name, target in TARGETS.items():
        cargo(args.ndk, target, ["build"])
        library = args.out / f"libqcore_godot.android.{name}.so"
        shutil.copyfile(CRATE / "target" / target / "release" / "libqcore_godot.so", library)
        print(f"wrote {library}")
    if args.test:
        if shutil.which(EMULATOR) is None:
            fail(f"{EMULATOR} is missing")
        # The emulator has no Android to load shared libraries from, so the tests are linked statically.
        static = ["-C", "target-feature=+crt-static", "-C", "link-arg=-static"]
        cargo(args.ndk, TARGETS["arm64"], ["test", "--target-dir", str(CRATE / "target" / "static")], static)


if __name__ == "__main__":
    main()
