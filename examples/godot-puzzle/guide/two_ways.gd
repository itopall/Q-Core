extends RefCounted
## A thief who takes two corridors at once and meets herself at the far end.
## Qubit 0 is her corridor, 0 left and 1 right. Qubit 1 is what a camera noted of it.

var _session: QCoreSession


## `camera` is the share of cases in which the camera is right: 0.5 is a guess, 1 is sure.
func _init(run_seed: int, camera: float) -> void:
	_session = QCoreSession.create(2, run_seed)
	_session.apply_gate("H", PackedInt64Array([0]))
	_session.link(0, 1, camera)


## Turns the wave of the right corridor. The odds of the corridors stay as they are.
func turn(angle: float) -> void:
	_session.rotate("P", 0, angle)


## How strongly the corridors can add up or cancel: 1 fully, 0 not at all.
func strength() -> float:
	return _session.wave(PackedInt64Array([0])).length()


## The odds that she comes out on the left, before the corridors meet.
func left_after_meeting() -> float:
	return (1.0 + _session.wave(PackedInt64Array([0])).x) / 2.0


## The corridors meet. Returns the odds of the left, now read from the state.
func meet() -> float:
	_session.apply_gate("H", PackedInt64Array([0]))
	return _session.odds(PackedInt64Array([0]))[0]


## Plays five thieves and returns what a player would see.
static func play(run_seed: int) -> PackedStringArray:
	var lines := PackedStringArray()
	for plan in [[0.5, 0.0], [0.5, PI / 2.0], [0.5, PI], [0.8, 0.0], [1.0, 0.0]]:
		var thief = new(run_seed, plan[0])
		thief.turn(plan[1])
		lines.append("camera %.0f%%, turned %.0f degrees: strength %.2f, left %.0f%%, met %.0f%%" % [
			100.0 * plan[0], rad_to_deg(plan[1]), thief.strength(),
			100.0 * thief.left_after_meeting(), 100.0 * thief.meet(),
		])
	return lines
