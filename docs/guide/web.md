# In a web browser

Q-Core reaches the browser in two forms: the [dungeon](dungeon.md) as a page to play, and a
JavaScript module for pages of your own. Both run entirely in the browser, on one thread.
The design record is [`docs/webassembly.md`](../webassembly.md).

## Play the dungeon

Releases after 0.22.0 carry the game as `qcore-dungeon-web-<version>.zip`. It needs a desktop
browser and a keyboard, but no Rust and no Godot.

1. Download the archive from the
   [releases page](https://github.com/itopall/Q-Core/releases) and unpack it.
2. Open a terminal in the unpacked folder and start a local web server. Browsers do not run
   the game from a page opened from disk. With Python 3:

   ```bash
   python3 -m http.server --bind 127.0.0.1 --directory game 8000
   ```

3. Open <http://localhost:8000>. The page has 41 MB.

The archive's `README.txt` lists the keys. The rules are those of the
[desktop game](dungeon.md), and the same seed and inputs give the same run file. **F8** saves
a run in the browser's storage for this address, so another port or a private window does not
see it.

To build the page or the archive yourself, or to export your own Godot project that uses
Q-Core, see [`bindings/godot-web`](../../bindings/godot-web/README.md).

## Use the JavaScript module

[`bindings/wasm`](../../bindings/wasm) wraps the interactive [session](sessions.md) and the
[quantum director](director.md) with its replay log, with TypeScript types. It is 1.3 MB, and
its [README](../../bindings/wasm/README.md) has the build commands. There is no npm package.

This example runs in Node. In a page, `init()` takes no argument, and the browser fetches the
module from beside the script.

<!-- example: bindings/wasm/examples/director.mjs -->
```js
// A Bell pair, then one dungeon floor run by the quantum director, in Node. The package is
// expected in ../pkg; bindings/wasm/README.md has the build commands.
import { readFile } from "node:fs/promises";
import init, { Director, Session } from "../pkg/qcore_wasm.js";

// A web page calls init() without an argument, and the browser fetches the module.
await init({ module_or_path: await readFile(new URL("../pkg/qcore_wasm_bg.wasm", import.meta.url)) });

const session = new Session(2, 7n);
session.applyGate("H", [0]);
session.applyGate("CX", [0, 1]);
console.log("bell pair:", session.measure(0) === session.measure(1) ? "equal" : "different");
session.free();

const director = new Director(5n);

// What the floor is like: each factor has a prior, and fog makes riches likelier.
const factors = [
    { name: "storm", prior: 0.5 },
    { name: "fog", prior: 0.3 },
    { name: "riches", prior: 0.2 },
];
const world = director.generateWorld("world:f1", factors, [{ from: 1, to: 2, strength: 0.6 }]);
for (const [name, present] of world) console.log(`${name}:`, present);

// What a rat does, before and after it sees the player.
director.setDisposition("rat", [0.6, 0.2, 0.15, 0.05]); // Patrol, Chase, Flee, Ambush
const chase = () => director.intentDistribution("rat")[1].toFixed(2);
console.log("chance to chase:", chase());
director.pushEvent("rat", "PlayerNear", 0.9);
console.log("after seeing the player:", chase());
console.log("the rat's intent:", director.decide("rat"));

// The log replays the run, and a changed log is refused at its line.
const log = director.log();
director.free();
Director.replay(log);
console.log("replay: ok");
try {
    const changed = log.replace(/(Patrol|Chase|Flee|Ambush)$/m, (was) => (was === "Flee" ? "Chase" : "Flee"));
    Director.replay(changed);
    console.log("changed log: accepted");
} catch (error) {
    console.log("changed log:", error.code, "at line", error.line);
}
```

It prints

<!-- output: bindings/wasm/examples/director.mjs -->
```text
bell pair: equal
storm: true
fog: false
riches: false
chance to chase: 0.20
after seeing the player: 0.58
the rat's intent: Chase
replay: ok
changed log: QCORE_REPLAY_MISMATCH at line 7
```

A session does what [the Godot class](godot-games.md) does, under the same names in
JavaScript's style: odds, links, waves, turns under a condition (`rotateIf`), how entangled qubits are (`entanglement`,
`entanglementWithRest`), a copy to look ahead with, saves, and `Session.mixed`
for states that `fade`.

<!-- example: bindings/wasm/examples/session.mjs -->
```js
// Odds, a link and a wave, in Node: a thief takes two corridors at once, and a camera
// notes which one. The package is expected in ../pkg, as for director.mjs.
import { readFile } from "node:fs/promises";
import init, { Session } from "../pkg/qcore_wasm.js";

await init({ module_or_path: await readFile(new URL("../pkg/qcore_wasm_bg.wasm", import.meta.url)) });

const percent = (p) => `${(100 * p).toFixed(0)}%`;
const [LEFT_OR_RIGHT, CAMERA] = [0, 1];

for (const right of [0.5, 0.8, 1]) { // how often the camera is right: 0.5 is a guess
    const session = new Session(2, 7n);
    session.applyGate("H", [LEFT_OR_RIGHT]);
    session.link(LEFT_OR_RIGHT, CAMERA, right);

    // The corridors meet: the odds are known before it happens.
    const { x, y } = session.wave([LEFT_OR_RIGHT]);
    const copy = session.fork(1n);
    copy.applyGate("H", [LEFT_OR_RIGHT]);
    console.log(
        `camera ${percent(right)}: wave ${Math.hypot(x, y).toFixed(2)},`,
        `left ${percent((1 + x) / 2)}, tried on a copy ${percent(copy.odds([LEFT_OR_RIGHT])[0])}`,
    );
    copy.free();
    session.free();
}

// Three rooms at 50, 30 and 20 %. A save holds the generator, so a load repeats the look.
const rooms = new Session(2, 7n);
rooms.prepare([0, 1], [5, 3, 2]);
console.log("rooms:", [...rooms.odds([0, 1])].map(percent).join(" "));
const look = (session) => session.measure(0) + 2 * session.measure(1);
const loaded = Session.restore(rooms.save());
console.log("the same room after a load:", look(rooms) === look(loaded));
for (const session of [rooms, loaded]) session.free();
```

It prints

<!-- output: bindings/wasm/examples/session.mjs -->
```text
camera 50%: wave 1.00, left 100%, tried on a copy 100%
camera 80%: wave 0.80, left 90%, tried on a copy 90%
camera 100%: wave 0.00, left 50%, tried on a copy 50%
rooms: 50% 30% 20% 0%
the same room after a load: true
```

`save()` returns a `Uint8Array` that also loads in later Q-Core versions, in the Godot
extension and through C. `Director.fromLog(text)` continues a director from its log, but only
from a log of the same Q-Core version.

- **Seeds are `BigInt`s** (`5n`): a JavaScript number cannot hold every 64-bit seed.
- **Nothing is converted.** An argument of the wrong type is refused with an `Error` that has
  a `code`, and the object stays as it was.
- **Call `free()`** on an object you no longer need; JavaScript does not see the module's
  memory.
- **After a `RuntimeError`**, reload the module. It means a bug in Q-Core, and the objects in
  the module are lost, so keep the seed or the log outside it.

## Limits

- At most 20 qubits in a session, and 10 in a mixed one.
- The dungeon has been played in Chromium and Firefox on Linux, not in Safari or on phones.
  It has no touch controls.
- One build gives the same bits in every browser. Against the native library, decisions are
  equal in the tests, while amplitudes may differ in the last bits.
- The web build of the Godot extension uses a Rust nightly and WebAssembly support that
  `gdext` calls experimental.

Next: [Rust](rust.md).
