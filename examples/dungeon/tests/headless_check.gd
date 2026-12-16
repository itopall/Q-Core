extends SceneTree

# Headless verification script for the Q-Core dungeon example.
# Run with:
#   Godot --headless --path examples/dungeon --script res://tests/headless_check.gd

const RunState = preload("res://scripts/game/run_state.gd")
const DungeonMap = preload("res://scripts/game/dungeon_map.gd")

# md5 of the floor-1 map text for run seed 42. Pinned so a second process (or a
# change to the generator or the seed derivation) that gives another map fails.
const MAP_42_F1_MD5: String = "7b3102ec15b668aea15057fe3a2858a1"

const SCRIPTED_INPUTS: String = "m:N m:N m:E m:E a:S w m:W m:S m:S m:E m:E m:E w a:N m:N m:W"

var _failures: int = 0
var _state_check_finished: bool = false
var _scene_check_finished: bool = false


func _initialize() -> void:
	_run_all.call_deferred()


func _run_all() -> void:
	_check_state()
	_assert_cond(
		_state_check_finished,
		"state checks ran to the end (no script error)",
		"the state checks stopped early: see the SCRIPT ERROR above"
	)
	await _check_main_scene_headless()
	_assert_cond(
		_scene_check_finished,
		"scenes/main.tscn check ran to the end (no script error)",
		"the scene check stopped early: see the SCRIPT ERROR above"
	)

	if _failures > 0:
		print("SUMMARY: FAILED (%d failure(s))" % _failures)
		quit(1)
	else:
		print("SUMMARY: PASSED (all checks)")
		quit(0)


func _pass(label: String) -> void:
	print("PASS: %s" % label)


func _fail(label: String, detail: String) -> void:
	_failures += 1
	print("FAIL: %s — %s" % [label, detail])


func _assert_cond(cond: bool, label: String, detail: String) -> void:
	if cond:
		_pass(label)
	else:
		_fail(label, detail)


func _check_state() -> void:
	var a = RunState.create(42)
	var b = RunState.create(42)
	if a == null or b == null:
		_fail("RunState.create(42)", "returned null (is the extension built?)")
		return

	_check_maps(a, b)
	_check_inputs()
	_state_check_finished = true


func _check_maps(a, b) -> void:
	var a1: String = a.build_map(1).to_text()
	var a1_again: String = a.build_map(1).to_text()
	var b1: String = b.build_map(1).to_text()
	_assert_cond(
		a1 == a1_again and a1 == b1,
		"same run seed and floor give the same map",
		"maps differ"
	)
	print("INFO: map seed 42 floor 1 md5 = %s" % a1.md5_text())
	_assert_cond(
		a1.md5_text() == MAP_42_F1_MD5,
		"floor-1 map of seed 42 matches the pinned md5 (same map across processes)",
		"got %s" % a1.md5_text()
	)
	_assert_cond(
		a.build_map(2).to_text() != a1 and a.build_map(3).to_text() != a1,
		"floors 2 and 3 differ from floor 1 (the map seed depends on the floor)",
		"a floor repeats floor 1"
	)
	var other = RunState.create(43)
	_assert_cond(
		other != null and other.build_map(1).to_text() != a1,
		"a different run seed gives a different floor-1 map",
		"seed 43 repeats seed 42"
	)

	# Every generated floor is well formed: enough rooms, all walkable tiles connected,
	# stairs reachable and away from the start, the start on a floor tile.
	var bad: PackedStringArray = PackedStringArray()
	for seed_value in range(1, 31):
		var s = RunState.create(seed_value)
		for f in range(1, 4):
			var m: DungeonMap = s.build_map(f)
			var dist: Dictionary = m.distances_from(m.start)
			var ok: bool = (
				m.rooms.size() >= DungeonMap.MIN_ROOMS
				and m.is_fully_connected()
				and dist.has(m.stairs)
				and m.stairs != m.start
				and m.tile(m.stairs) == DungeonMap.STAIRS
				and m.tile(m.start) == DungeonMap.FLOOR
			)
			if not ok:
				bad.append("seed %d floor %d" % [seed_value, f])
	_assert_cond(
		bad.is_empty(),
		"90 floors (seeds 1-30, floors 1-3) are connected with reachable stairs",
		", ".join(bad)
	)


func _check_inputs() -> void:
	var r1 = RunState.create(42)
	var r2 = RunState.create(42)
	var ok1: bool = r1.apply_inputs(SCRIPTED_INPUTS)
	var ok2: bool = r2.apply_inputs(SCRIPTED_INPUTS)
	_assert_cond(
		ok1 and ok2 and r1.turn == SCRIPTED_INPUTS.split(" ").size(),
		"scripted inputs are accepted, one turn each",
		"ok=%s/%s turn=%d" % [str(ok1), str(ok2), r1.turn]
	)
	_assert_cond(
		r1.event_log_text() == r2.event_log_text() and r1.player_pos == r2.player_pos,
		"same seed and inputs give the same event log and position",
		"logs differ"
	)

	# Replaying the recorded input list from the seed rebuilds the same run.
	var replay = RunState.create(r1.run_seed)
	replay.apply_inputs(r1.inputs_text())
	_assert_cond(
		replay.event_log_text() == r1.event_log_text(),
		"replaying the recorded inputs rebuilds the event log",
		"replay differs"
	)

	# Walking into a wall bumps and keeps the position; an unknown token changes nothing.
	var w = RunState.create(42)
	var steps: int = 0
	while w.map.is_walkable(w.player_pos + Vector2i.UP) and steps < 50:
		w.move("N")
		steps += 1
	var before: Vector2i = w.player_pos
	var turn_before: int = w.turn
	var bump: Array[String] = w.move("N")
	_assert_cond(
		bump == ["bump"] and w.player_pos == before and w.turn == turn_before + 1,
		"moving into a wall bumps, keeps the position and spends the turn",
		"events=%s" % str(bump)
	)
	var bad: Array[String] = w.apply_input("x:Q")
	_assert_cond(
		bad == ["error:x:Q"] and w.turn == turn_before + 1 and not w.inputs_text().contains("x:Q"),
		"an unknown input is rejected and not recorded",
		"events=%s" % str(bad)
	)

	# The director log is untouched by map seeding: only the header lines.
	_assert_cond(
		r1.director.log().split("\n", false).size() == 3,
		"map seeding writes nothing to the director log",
		"log=%s" % r1.director.log()
	)


func _check_main_scene_headless() -> void:
	var packed: Resource = load("res://scenes/main.tscn")
	if packed == null or not (packed is PackedScene):
		_fail("load scenes/main.tscn headless", "failed to load PackedScene")
		return
	var instance: Node = (packed as PackedScene).instantiate()
	root.add_child(instance)
	await process_frame
	instance.call("new_run", 42)
	var key := InputEventKey.new()
	key.keycode = KEY_SPACE
	key.pressed = true
	instance.call("_unhandled_key_input", key)
	await process_frame
	var turned: bool = instance.get("state").turn == 1
	instance.queue_free()
	await process_frame
	_assert_cond(
		turned,
		"load and run scenes/main.tscn headless (frame + a key)",
		"the Space key did not spend a turn"
	)
	_scene_check_finished = true
