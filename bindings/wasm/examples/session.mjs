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
