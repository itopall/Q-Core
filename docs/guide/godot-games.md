# Making a game with QCoreSession

This page is for a Godot game of your own that keeps something undecided until the player
looks: which door opens, where a guard stands, what is in a chest. It shows how to add the
extension to a project and which call does what. [Games in Godot](godot.md) lists the whole
surface and has the circuit puzzle; for enemies, floors and loot decided for you, use the
[quantum director](director.md) instead.

Q-Core simulates quantum circuits on an ordinary processor. What a game gains is one state
that holds the odds, the links between things and the draws, so that they cannot disagree.
For independent dice, Godot's `RandomNumberGenerator` is enough.

## Add the extension

Releases after 0.22.0 carry `qcore-godot-<version>.zip`, with ready libraries for Linux and
Windows. It needs Godot 4.6 or newer and no Rust. Its `guide` folder holds this page, the
[Godot page](godot.md) and the [director's](director.md), from the next release on.

1. Download it from the [releases page](https://github.com/itopall/Q-Core/releases) and
   copy its `addons/qcore` folder into the project, so that
   `res://addons/qcore/qcore.gdextension` exists.
2. Godot 4.8 can abort when it first imports a project with a new extension. To avoid that,
   create the text file `.godot/extension_list.cfg` in the project with this line before you
   open it:

   ```text
   res://addons/qcore/qcore.gdextension
   ```

Git usually ignores the `.godot` folder, so a fresh clone needs step 2 again.

## An example: two guards

Two guards walk through four rooms together. While nobody looks they drift apart, and
seeing one tells less and less about the other. This is the whole rule file; it has no
scene nodes, so a test can run it without a window.

<!-- example: examples/godot-puzzle/guide/two_guards.gd -->
```gdscript
extends RefCounted
## Two guards who walk through four rooms together and slowly lose each other.
## Guard g holds qubits 2g and 2g + 1; read as a number, they are its room.

const ROOMS: Array[String] = ["hall", "vault", "cellar", "roof"]
## How much guard 1 drifts from guard 0 with every turn that nobody looks.
const DRIFT: float = 0.2

var _session: QCoreSession


func _init(run_seed: int) -> void:
	_session = QCoreSession.create_mixed(4, run_seed)  # mixed, so that states can fade
	_session.prepare(_qubits(0), PackedFloat64Array([4, 3, 2, 1]))
	# Copy guard 0's room to guard 1, qubit by qubit: now they are always together.
	_session.apply_gate("CX", PackedInt64Array([0, 2]))
	_session.apply_gate("CX", PackedInt64Array([1, 3]))


## The odds to draw on the screen. `look` draws from exactly these.
func odds(guard: int) -> PackedFloat64Array:
	return _session.odds(_qubits(guard))


## How far seeing one guard tells where the other is: 1 fully, 0 not at all.
func link() -> float:
	return _session.correlation(0, 2)


## A turn passes and nobody looks.
func wait() -> void:
	_drift(_session)


## The link after one more turn, tried on a copy.
func link_after_waiting() -> float:
	var copy := _session.fork(0)
	_drift(copy)
	return copy.correlation(0, 2)


## Sees a guard: settles its room and changes the odds of the other one.
func look(guard: int) -> String:
	var room: int = 0
	for bit in range(2):
		room += int(_session.measure(2 * guard + bit)) << bit
	return ROOMS[room]


func save() -> PackedByteArray:
	return _session.save()


## Goes back to a save. False, and nothing changes, if the bytes are damaged.
func restore(bytes: PackedByteArray) -> bool:
	var restored := QCoreSession.restore(bytes)
	if restored == null:
		return false
	_session = restored
	return true


static func _drift(session: QCoreSession) -> void:
	for qubit in [2, 3]:
		session.fade(qubit, DRIFT)


static func _qubits(guard: int) -> PackedInt64Array:
	return PackedInt64Array([2 * guard, 2 * guard + 1])


## Plays a few turns and returns what a player would see.
static func play(run_seed: int) -> PackedStringArray:
	var lines := PackedStringArray()
	var guards = new(run_seed)
	lines.append("guard 1: %s" % _percent(guards.odds(1)))
	lines.append("link %.2f, after a turn %.2f" % [guards.link(), guards.link_after_waiting()])
	guards.wait()
	guards.wait()
	lines.append("two turns later, guard 1: %s" % _percent(guards.odds(1)))
	lines.append("link %.2f" % guards.link())
	var bytes: PackedByteArray = guards.save()
	var seen: String = guards.look(0)
	lines.append("guard 0 is in the %s" % seen)
	lines.append("so guard 1: %s" % _percent(guards.odds(1)))
	guards.restore(bytes)
	lines.append("loaded, and looked again: the %s" % guards.look(0))
	return lines


static func _percent(values: PackedFloat64Array) -> String:
	var parts := PackedStringArray()
	for room in range(ROOMS.size()):
		parts.append("%s %.0f%%" % [ROOMS[room], 100.0 * values[room]])
	return ", ".join(parts)
```

`play(7)` returns these lines:

<!-- output: examples/godot-puzzle/guide/two_guards.gd -->
```text
guard 1: hall 40%, vault 30%, cellar 20%, roof 10%
link 1.00, after a turn 0.79
two turns later, guard 1: hall 35%, vault 28%, cellar 22%, roof 15%
link 0.63
guard 0 is in the cellar
so guard 1: hall 15%, vault 3%, cellar 67%, roof 15%
loaded, and looked again: the cellar
```

Guard 1's odds move towards 25 % each while the link weakens. After guard 0 is seen, guard 1
is probably near it, but no longer surely. The save holds the generator too, so looking
again after a load finds guard 0 in the same room.

## Which call for what

One qubit is a thing with two possibilities. `k` qubits together have `2^k`: two qubits for
four rooms, three for eight doors.

| The game wants | Call |
|---|---|
| Any odds: 50 %, 30 % and 20 % | `prepare(qubits, [5, 3, 2])` |
| The odds to show for one thing | `odds(qubits)`, in the order of `prepare`; `probability(qubit)` for a single qubit |
| The player looks | `measure(qubit)` on each of its qubits |
| Undecided again after a look | `reset(qubit)`, then `prepare` |
| Two things that always agree | `apply_gate("CX", [a, b])` on a fresh `b` |
| Two things that always differ | the same, then `apply_gate("X", [b])` |
| Two things that agree in a share `s` of cases | the same `CX`, then `rotate("RY", b, 2 * acos(sqrt(s)))` |
| How strongly two things are linked | `correlation(a, b)`, from −1 to 1 |
| Odds that swing back and forth in steps | `rotate("RY", qubit, angle)` per step |
| Certainty that fades with time | `create_mixed`, then `fade(qubit, amount)` |
| "If you do this, the odds become …" | act on `fork(seed)` and read the copy |
| Save and load | `save()` and `QCoreSession.restore(bytes)` |

**Swinging odds.** From |0⟩, `n` steps of `rotate("RY", q, angle)` give a 1 with probability
sin²(n · angle / 2). With `PI / 4` the fourth step is certain and the eighth is back at the
start: a player who counts can look at the right moment. A look in between settles the qubit
and the count starts again. This is interference, and a chain of dice cannot do it.

**Fading is one-way.** `fade` moves odds towards 50 % and never back; only a look or a
`reset` makes the thing certain again.

## Habits that prevent bugs

- **Draw what you measure.** Read the odds on the screen from the session each time instead of
  keeping your own copy.
- **Compare with a tolerance.** A settled qubit's `probability` can be 0.9999999999999998.
  Test `p < 1e-6` or `p > 1.0 - 1e-6`, not `p == 1.0`.
- **Give a fork a seed of its own**, and never one the player's session uses: a copy that
  drew the same numbers would give the next outcomes away.
- **One session per linked group.** Things that never touch each other do not need to share a
  state, and small sessions are cheap. For seeds, `QCoreDirector.stream_seed("guards:3")` turns
  one run seed into a separate seed per name.
- **Check results.** `apply_gate`, `rotate`, `prepare`, `reset` and `fade` return `{}`, or a
  dictionary with `error`. `create`, `create_mixed` and `restore` return `null` on failure.
- **`restore` returns a new session.** Put it in place of the old one, as the example does.

## Size and limits

| Session | Memory and size of a save | At 10 qubits | Limit |
|---|---|---|---|
| `create` | 16 · 2ⁿ bytes | 16 KiB | 30 qubits, if 16 GiB are free |
| `create_mixed` | 16 · 4ⁿ bytes | 16 MiB | 10 qubits |

- The extension runs on Linux and Windows, both x86-64. On Windows only automated checks have
  run it; no person has played there yet. There is no macOS or console build.
- The same calls with the same seed give the same outcomes in Q-Core's checks on Linux and
  Windows. The last digits of odds may differ between the two.
- A session's save loads in later Q-Core versions. A director's log does not.
- Ship the folder `addons/qcore/licenses` with the game: the library contains godot-rust,
  which is under the Mozilla Public License 2.0.

Next: [Quantum director](director.md).
