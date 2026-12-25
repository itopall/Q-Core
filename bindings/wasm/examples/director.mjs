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
