// Calls that must be refused, each with its code, and proof that they change nothing: two
// objects run the same script, one of them with every refused call before every step.
// Usage: node refusals.mjs <package directory>
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const directory = process.argv[2];
const qcore = await import(pathToFileURL(join(directory, "qcore_wasm.js")).href);
qcore.initSync({ module: readFileSync(join(directory, "qcore_wasm_bg.wasm")) });
const { Director, Session } = qcore;

const ARGUMENT = "QCORE_INVALID_ARGUMENT";

function refused(call, code = ARGUMENT, line = undefined) {
    let error;
    try {
        call();
    } catch (e) {
        error = e;
    }
    assert.ok(error instanceof Error, `not refused: ${call}`);
    assert.equal(error.code, code, `${call}: ${error}`);
    assert.equal(error.line, line, `${call}: ${error}`);
    assert.notEqual(error.message, "");
}

const NOT_AN_INDEX = [-1, 0.5, NaN, Infinity, 2 ** 53, "0", 0n, null, undefined, [0], {}];
const NOT_A_NUMBER = ["1", 1n, null, undefined, [1], {}];
const NOT_A_SEED = [7, "7", null, undefined, -1n, 2n ** 64n, 7.5];
const NOT_TEXT = [1, null, undefined, ["k"], {}];

for (const seed of NOT_A_SEED) {
    refused(() => new Session(1, seed));
    refused(() => new Director(seed));
}
for (const n of NOT_AN_INDEX) refused(() => new Session(n, 1n));
for (const n of [21, 30, 31, 32, 2 ** 32, 2 ** 32 + 1]) {
    refused(() => new Session(n, 1n), "QCORE_TOO_MANY_QUBITS");
}
assert.equal(new Session(20, 2n ** 64n - 1n).numQubits, 20);
assert.equal(new Session(0, 0n).numQubits, 0);
assert.equal(new Director(2n ** 64n - 1n).runSeed, 2n ** 64n - 1n);

function sessionRefusals(s) {
    for (const q of [...NOT_AN_INDEX, 3, 2 ** 32, 2 ** 32 + 1]) {
        refused(() => s.measure(q));
        refused(() => s.reset(q));
        refused(() => s.probability(q));
        refused(() => s.applyGate("H", [q]));
        refused(() => s.applyGate("CX", [0, q]));
    }
    for (const gate of ["h", "RX", "", ...NOT_TEXT]) refused(() => s.applyGate(gate, [0]));
    for (const qubits of [[], [0, 1], 0, null, undefined, "0"]) {
        refused(() => s.applyGate("H", qubits));
    }
    for (const qubits of [[0], [0, 1, 2], [1, 1]]) {
        refused(() => s.applyGate("CX", qubits));
        refused(() => s.applyGate("SWAP", qubits));
    }
    for (const q of [...NOT_AN_INDEX, 3, 2 ** 32]) {
        refused(() => s.rotate("RY", q, 1));
        refused(() => s.rotateIf("RY", [0], q, 1));
        refused(() => s.rotateIf("RY", [q], 0, 1));
        refused(() => s.prepare([q], [1, 1]));
        refused(() => s.link(0, q, 1));
        refused(() => s.link(q, 0, 1));
        refused(() => s.odds([q]));
        refused(() => s.correlation(0, q));
        refused(() => s.correlation(q, 0));
        refused(() => s.entanglement(0, q));
        refused(() => s.entanglement(q, 0));
        refused(() => s.entanglementWithRest(q));
        refused(() => s.wave([q]));
        refused(() => s.fade(q, 0.5));
    }
    for (const x of [...NOT_A_NUMBER, NaN, Infinity]) refused(() => s.rotate("RY", 0, x));
    for (const name of ["ry", "H", "", ...NOT_TEXT]) refused(() => s.rotate(name, 0, 1));
    for (const name of ["ry", "H", "", ...NOT_TEXT]) refused(() => s.rotateIf(name, [1], 0, 1));
    for (const x of [...NOT_A_NUMBER, NaN, Infinity]) refused(() => s.rotateIf("RY", [1], 0, x));
    for (const controls of [[], [0], [1, 1], 1, null, undefined, "1"]) {
        refused(() => s.rotateIf("RY", controls, 0, 1));
    }
    for (const x of [...NOT_A_NUMBER, NaN, Infinity, -0.1, 1.1]) refused(() => s.link(0, 1, x));
    for (const x of NOT_A_NUMBER) refused(() => s.fade(0, x));
    for (const qubits of [[], [0, 0], 0, null, undefined, "0"]) {
        refused(() => s.odds(qubits));
        refused(() => s.wave(qubits));
    }
    for (const weights of [[], [0, 0], [1, -1], [1, 1, 1], Array(17).fill(1), 1, null, "11"]) {
        refused(() => s.prepare([0], weights));
    }
    refused(() => s.prepare([0, 0], [1, 1]));
    refused(() => s.link(0, 0, 1));
    refused(() => s.correlation(0, 0));
    refused(() => s.entanglement(1, 1));
    for (const seed of NOT_A_SEED) refused(() => s.fork(seed));
}

function directorRefusals(d) {
    const ok = [{ name: "a", prior: 0.5 }, { name: "b", prior: 0.5 }];
    for (const key of ["", "a b", "a,b", "a#b", ...NOT_TEXT]) {
        refused(() => d.setDisposition(key, [1, 1, 1, 1]));
        refused(() => d.setDecoherence(key, 0.5));
        refused(() => d.pushEvent(key, "Damaged", 1));
        refused(() => d.intentDistribution(key));
        refused(() => d.decide(key));
        refused(() => d.decidePack(key, ["k"], 0.5));
        refused(() => d.decidePack("p", ["k", key], 0.5));
        refused(() => d.generateWorld(key, ok));
        refused(() => d.rollLoot(key, [1, 1], 0));
    }
    for (const key of NOT_TEXT) {
        refused(() => d.streamSeed(key));
        refused(() => d.decoherence(key));
    }
    for (const x of [...NOT_A_NUMBER, NaN, Infinity, -2, 5]) {
        refused(() => d.setDecoherence("k", x));
        refused(() => d.pushEvent("k", "Damaged", x));
        refused(() => d.decidePack("p", ["k"], x));
        refused(() => d.generateWorld("w", [{ name: "a", prior: x }]));
        refused(() => d.generateWorld("w", ok, [{ from: 0, to: 1, strength: x }]));
        refused(() => d.rollLoot("k", [1, 1], x));
    }
    for (const x of [...NOT_A_NUMBER, NaN, Infinity, -2]) {
        refused(() => d.setDisposition("k", [1, 1, 1, x]));
        refused(() => d.rollLoot("k", [1, x], 0));
    }
    for (const w of [[1, 1, 1], [1, 1, 1, 1, 1], [0, 0, 0, 0], "1111", 1, null, undefined]) {
        refused(() => d.setDisposition("k", w));
    }
    for (const w of [[], [1], [1, 1, 1], [0, 0], Array(32).fill(1), null, "11"]) {
        refused(() => d.rollLoot("k", w, 0));
    }
    for (const kind of ["damaged", "", ...NOT_TEXT]) refused(() => d.pushEvent("k", kind, 1));
    for (const keys of [[], ["a", "b", "c", "d", "e"], "k", null, undefined]) {
        refused(() => d.decidePack("p", keys, 0.5));
    }
    for (const factors of [
        [], null, undefined, "a", [null], [1], [{}], [{ name: "a" }], [{ prior: 0.5 }],
        [ok[0], ok[0]], [{ name: "a b", prior: 0.5 }],
        Array.from({ length: 17 }, (_, i) => ({ name: `f${i}`, prior: 0.5 })),
    ]) {
        refused(() => d.generateWorld("w", factors));
    }
    for (const links of [null, 1, "a", [null], [{}], [{ from: 0, to: 0, strength: 0.5 }]]) {
        refused(() => d.generateWorld("w", ok, links));
    }
    for (const i of [...NOT_AN_INDEX, 2, 2 ** 32, 2 ** 32 + 1]) {
        refused(() => d.generateWorld("w", ok, [{ from: i, to: 1, strength: 0.5 }]));
        refused(() => d.generateWorld("w", ok, [{ from: 0, to: i, strength: 0.5 }]));
    }
}

function same(create, steps, refusals) {
    const [plain, tested] = [create(), create()];
    for (const step of steps) {
        refusals(tested);
        assert.deepEqual(step(tested), step(plain), String(step));
    }
    return tested;
}

same(() => new Session(3, 11n), [
    (s) => s.applyGate("H", [0]),
    (s) => s.applyGate("T", [0]),
    (s) => s.applyGate("CX", [0, 1]),
    (s) => s.amplitudes(),
    (s) => s.measure(1),
    (s) => s.applyGate("H", [2]),
    (s) => s.reset(2),
    (s) => s.applyGate("H", [2]),
    (s) => s.measure(2),
    (s) => s.probabilities(),
], sessionRefusals);

const director = same(() => new Director(12n), [
    (d) => d.setDisposition("k", [4, 3, 2, 1]),
    (d) => d.setDecoherence("k", 0.25),
    (d) => d.pushEvent("k", "Damaged", 0.5),
    (d) => d.intentDistribution("k"),
    (d) => d.decide("k"),
    (d) => d.pushEvent("k", "PlayerNear", 0.5),
    (d) => d.decidePack("p", ["k", "l"], 0.5),
    (d) => d.generateWorld("w", [{ name: "a", prior: 0.5 }]),
    (d) => d.rollLoot("k", [2, 1], 0.5),
    (d) => d.log(),
], directorRefusals);

same(() => Session.mixed(3, 11n), [
    (s) => s.prepare([0, 1], [5, 3, 2]),
    (s) => s.link(0, 2, 0.8),
    (s) => s.fade(2, 0.3),
    (s) => s.odds([2, 0]),
    (s) => s.wave([0]),
    (s) => s.save(),
    (s) => s.measure(2),
], (s) => {
    sessionRefusals(s);
    for (const x of [NaN, -0.1, 1.1]) refused(() => s.fade(0, x));
});

// Qubits in use, and sessions of the wrong kind.
{
    const s = new Session(2, 1n);
    s.applyGate("H", [1]);
    refused(() => s.prepare([1], [1, 1]));
    refused(() => s.link(0, 1, 0.5));
    assert.ok(Math.abs(s.probability(1) - 0.5) < 1e-12);
    refused(() => s.fade(0, 0.5), "QCORE_ENGINE_ERROR");
    refused(() => Session.mixed(2, 1n).amplitudes(), "QCORE_ENGINE_ERROR");
    refused(() => Session.mixed(2, 1n).entanglementWithRest(0), "QCORE_ENGINE_ERROR");
}
for (const seed of NOT_A_SEED) refused(() => Session.mixed(1, seed));
for (const n of NOT_AN_INDEX) refused(() => Session.mixed(n, 1n));
for (const n of [11, 20, 2 ** 32 + 1]) refused(() => Session.mixed(n, 1n), "QCORE_TOO_MANY_QUBITS");
assert.equal(Session.mixed(10, 1n).numQubits, 10);

// Saves: every damaged byte and length, and sizes this module does not make.
const save = new Session(1, 5n).save();
assert.equal(Session.restore(save).numQubits, 1);
for (let i = 0; i < save.length; i++) {
    refused(() => Session.restore(save.with(i, save[i] ^ 1)), "QCORE_SAVE_FORMAT");
    refused(() => Session.restore(save.subarray(0, i)), "QCORE_SAVE_FORMAT");
}
for (const bytes of [null, undefined, "QCORESES", [...save], save.buffer, {}]) {
    refused(() => Session.restore(bytes));
}
const largest = new Session(20, 1n).save();
assert.equal(Session.restore(largest).numQubits, 20);
refused(() => Session.restore(new Uint8Array(largest.length + 1)), "QCORE_TOO_MANY_QUBITS");

// Replay logs. The first decision line is changed to each other intent.
const log = director.log();
const lines = log.split("\n");
assert.equal(Director.replay(log).decisions, 4);
const at = lines.findIndex((line) => line.startsWith("decide "));
const intent = ["Patrol", "Chase", "Flee", "Ambush"].find((name) => lines[at].includes(name));
for (const other of ["Patrol", "Chase", "Flee", "Ambush"].filter((name) => name !== intent)) {
    const changed = lines.with(at, lines[at].replace(intent, other)).join("\n");
    refused(() => Director.replay(changed), "QCORE_REPLAY_MISMATCH", at + 1);
}
const garbled = lines.with(at, "decide").join("\n");
refused(() => Director.replay(garbled), "QCORE_REPLAY_FORMAT", at + 1);
refused(() => Director.replay(""), "QCORE_REPLAY_FORMAT");
refused(() => Director.replay(lines[0]), "QCORE_REPLAY_FORMAT");
refused(() => Director.replay(log.replace(qcore.version(), "0.0.1")), "QCORE_REPLAY_VERSION");
for (const text of NOT_TEXT) {
    refused(() => Director.replay(text));
    refused(() => Director.fromLog(text));
}
refused(() => Director.fromLog(garbled), "QCORE_REPLAY_FORMAT", at + 1);
refused(() => Director.fromLog(log.replace(qcore.version(), "0.0.1")), "QCORE_REPLAY_VERSION");
assert.equal(Director.fromLog(log).log(), log);

console.log("refusals ok");
