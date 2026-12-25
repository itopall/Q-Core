# The Godot extension for the web (`bindings/godot-web`)

This crate builds [`bindings/godot`](../godot) as a WebAssembly side module, so that a Godot
project that uses Q-Core can be exported for the web. It adds no code of its own. The
decision behind it is in [`docs/webassembly.md`](../../docs/webassembly.md) D3.

It is a crate apart because a web build needs what the desktop build should not depend on:

- a Rust nightly, pinned in `rust-toolchain.toml`: the target needs `-Z` flags and its own
  build of the standard library;
- a commit of `gdext`'s main branch, pinned in `Cargo.toml`. Release 0.5.6 does not compile
  for WebAssembly ([#1731](https://github.com/godot-rust/gdext/issues/1731)). Remove the
  `[patch.crates-io]` section once a release has the fix.

`gdext` calls its WebAssembly support experimental.

## Setup

- **Godot 4.8**, the editor binary.
- **Emscripten 6.0.12**, the version Godot 4.8 builds its web templates with:

  ```bash
  git clone --depth 1 https://github.com/emscripten-core/emsdk.git
  ./emsdk/emsdk install 6.0.12
  ./emsdk/emsdk activate 6.0.12
  source ./emsdk/emsdk_env.sh
  ```

- **libclang**, which `gdext` uses to read Godot's header. Set `LIBCLANG_PATH` to its
  directory if it is not found.
- `rustup` installs the pinned nightly on the first build.

Emscripten takes about 2 GB of disk space and the nightly about 800 MB.

## Export the dungeon

From the repository root:

```bash
python3 tools/export_dungeon_web.py --godot /path/to/Godot_v4.8-stable_linux.x86_64
python3 -m http.server --bind 127.0.0.1 --directory bindings/godot-web/target/dungeon-web 8000
```

The script also writes the release archive, `qcore-dungeon-web-<version>.zip`, and its SHA-256
sum to `bindings/godot-web/target/`: the page, a `README.txt` for players and the licences of
everything in the page.

Then open <http://localhost:8000>. The script downloads one export template (11 MB) out of
Godot's archive and checks its SHA-256 sum. It keeps the template and Godot's settings under
`target/`, so the editor's own are not touched.

The page has 41 MB, 11 MB with `gzip`. It needs a web server: browsers do not load
WebAssembly from a page opened from disk. The export is single-threaded, so the server needs
no special headers.
