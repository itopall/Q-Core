// The script of `expected` in node.rs, on the JavaScript classes. Prints one result per
// line; a line that starts with "f " ends with the bits of a double in hex.
// Usage: node parity.mjs <package directory> <native log> <where to write this log>
//        <native save> <where to write this save>
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [directory, nativeLog, ownLog, nativeSave, ownSave] = process.argv.slice(2);
const qcore = await import(pathToFileURL(join(directory, "qcore_wasm.js")).href);
qcore.initSync({ module: readFileSync(join(directory, "qcore_wasm_bg.wasm")) });
const { Director, Session } = qcore;

const lines = [];
const say = (line) => lines.push(line);
const view = new DataView(new ArrayBuffer(8));
const float = (name, value) => {
    view.setFloat64(0, value);
    say(`f ${name} ${view.getBigUint64(0).toString(16).padStart(16, "0")}`);
};
const floats = (name, values) => values.forEach((value, i) => float(`${name}${i}`, value));

const GATES = ["H", "X", "Z", "S", "T", "CX", "CZ"];
const KINDS = ["NoiseHeard", "PlayerNear", "Damaged", "AllyDown", "PlayerGone"];

function sessions() {
    for (const n of [1, 3, 17]) {
        const session = new Session(n, 0xf23456789abcdef1n);
        say(`qubits ${session.numQubits}`);
        for (let i = 0; i < 90; i++) {
            const a = (5 * i + 1) % n;
            const gate = i % 3 === 0 ? 0 : i % 7;
            if (gate < 5) session.applyGate(GATES[gate], [a]);
            else if (n > 1) session.applyGate(GATES[gate], [a, (a + 1 + (i % (n - 1))) % n]);
            if (i % 11 === 10) float("p", session.probability(a));
            if (i % 29 === 28) say(`measured ${session.measure(a)}`);
            if (i % 31 === 30) session.reset(a);
        }
        if (n < 10) {
            floats("probability", session.probabilities());
            floats("amplitude", session.amplitudes());
        }
        for (let q = 0; q < n; q++) say(`measured ${session.measure(q)}`);
        session.free();
    }
    for (let seed = 0n; seed < 64n; seed++) {
        const session = new Session(2, seed);
        session.applyGate("H", [0]);
        session.applyGate("CX", [0, 1]);
        say(`bell ${session.measure(0)}${session.measure(1)}`);
        session.free();
    }
}

const reads = (session) => {
    floats("odds", session.odds([2, 0]));
    float("correlation", session.correlation(0, 3));
    for (const a of [0, 1]) float("entanglement", session.entanglement(a, 3 - a));
    for (let k = 1; k <= 3; k++) {
        const { x, y } = session.wave([0, 3, 1].slice(0, k));
        float("x", x);
        float("y", y);
    }
};

// What a game does with a session: odds, links, waves, a look ahead, a save, a fade.
function games() {
    for (const mixed of [false, true]) {
        for (let seed = 0n; seed < 16n; seed++) {
            const session = mixed ? Session.mixed(4, seed) : new Session(4, seed);
            session.prepare([2, 0], seed % 2n === 0n ? [5, 3, 2] : new Float64Array([5, 3, 2]));
            session.link(0, 3, 0.85);
            session.link(0, 1, 1);
            ["RX", "RY", "RZ", "P"].forEach((name, q) => session.rotate(name, q, 0.3 * (q + 1)));
            for (const gate of ["Y", "SDG", "TDG"]) session.applyGate(gate, [1]);
            session.applyGate("SWAP", [1, 2]);
            session.rotateIf("RY", [0], 2, 0.7);
            session.rotateIf("RX", [1, 3], 2, 1.9);
            if (mixed) session.fade(3, 0.25);
            else {
                floats("amplitude", session.amplitudes());
                float("rest", session.entanglementWithRest(2));
            }
            reads(session);
            const fork = session.fork(seed + 100n);
            const bytes = session.save();
            const restored = Session.restore(bytes);
            say(`save ${bytes.length}`);
            reads(restored);
            for (let q = 0; q < 4; q++) {
                say(`measured ${fork.measure(q)} ${session.measure(q)} ${restored.measure(q)}`);
            }
            for (const s of [session, fork, restored]) s.free();
        }
    }
}

// A save crosses between the native library and the module, both ways.
function saves() {
    const session = Session.restore(new Uint8Array(readFileSync(nativeSave)));
    writeFileSync(ownSave, session.save());
    for (let i = 0; i < 24; i++) {
        session.applyGate("H", [i % 3]);
        say(`native save ${session.measure(i % 3)}`);
    }
    session.free();
}

function director() {
    // Not a value a JavaScript number can hold.
    const d = new Director(2n ** 53n + 1n);
    say(`seed ${d.runSeed} ${d.streamSeed("map:f0")} ${d.streamSeed("map:ğ")}`);
    const factors = [
        { name: "dark", prior: 0.3 },
        { name: "alarm", prior: 0.25 },
        { name: "crowded", prior: 0.35 },
        { name: "__proto__", prior: 0.5 },
    ];
    const links = [
        { from: 1, to: 2, strength: 0.6 },
        { from: 0, to: 3, strength: -0.4 },
    ];
    for (let floor = 0; floor < 12; floor++) {
        for (const [key, world] of [
            [`linked:f${floor}`, d.generateWorld(`linked:f${floor}`, factors, links)],
            [`free:f${floor}`, d.generateWorld(`free:f${floor}`, factors)],
        ]) {
            say(`${key} ${[...world].map(([name, on]) => `${name}=${on}`).join(" ")}`);
        }
        const members = [0, 1, 2, 3].map((i) => `f${floor}:e${i}`);
        members.forEach((key, i) => {
            d.setDisposition(key, i % 2 === 0 ? [0.55, 0.25, 0.05, 0.15] : new Float64Array([1, 2, 3, 4]));
            if (i === 3) d.setDecoherence(key, 0.4);
            float("decoherence", d.decoherence(key));
            for (let turn = 0; turn < 5; turn++) {
                d.pushEvent(key, KINDS[(turn + i) % 5], 0.3 + 0.25 * turn);
                floats("intent", d.intentDistribution(key));
                say(`${key} ${d.decide(key)}`);
            }
            d.pushEvent(key, KINDS[(floor + i) % 5], 0.9);
        });
        for (let size = 1; size <= 4; size++) {
            say(`pack ${d.decidePack(`f${floor}:pack`, members.slice(0, size), 0.7).join(" ")}`);
        }
        for (const size of [2, 4, 8, 16]) {
            const weights = Array.from({ length: size }, (_, i) => size - i);
            say(`loot ${d.rollLoot(`loot:f${floor}`, weights, 0.1 * (floor - 5))}`);
        }
    }
    return d.log();
}

say(`version ${qcore.version()}`);
sessions();
games();
saves();
const log = director();
writeFileSync(ownLog, log);
const report = Director.replay(readFileSync(nativeLog, "utf8"));
say(`replay ${report.lines} ${report.decisions}`);
const continued = Director.fromLog(log);
say(`continued ${continued.log() === log} ${continued.decide("f0:e0")}`);
process.stdout.write(lines.join("\n") + "\n");
