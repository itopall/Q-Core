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
