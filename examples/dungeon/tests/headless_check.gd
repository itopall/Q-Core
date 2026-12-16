extends SceneTree

# Headless verification script for the Q-Core dungeon example.
# Run with:
#   Godot --headless --path examples/dungeon --script res://tests/headless_check.gd

const RunState = preload("res://scripts/game/run_state.gd")
const DungeonMap = preload("res://scripts/game/dungeon_map.gd")

# md5 of the floor-1 map text for run seed 42. Pinned so a second process (or a
# change to the generator or the seed derivation) that gives another map fails.
const MAP_42_F1_MD5: String = "7b3102ec15b668aea15057fe3a2858a1"

# md5 of the bot run's event log and director log for seed 42 (see _bot_run).
# Pinned so a change to enemy order, spawns, events or decisions fails.
const BOT_42_EVENTS_MD5: String = "a0728ad91b21f364a4cba0bd64dbaf8b"
const BOT_42_DIRECTOR_MD5: String = "f99af05b9bd4f308484fccfe74bc625a"
const BOT_MAX_TURNS: int = 400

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
	_check_enemies()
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
		bump.size() >= 1 and bump[0] == "bump" and w.player_pos == before and w.turn == turn_before + 1,
		"moving into a wall bumps, keeps the position and spends the turn",
		"events=%s" % str(bump)
	)
	var bad: Array[String] = w.apply_input("x:Q")
	_assert_cond(
		bad == ["error:x:Q"] and w.turn == turn_before + 1 and not w.inputs_text().contains("x:Q"),
		"an unknown input is rejected and not recorded",
		"events=%s" % str(bad)
	)

	# Map seeding (stream_seed) writes nothing to the director log.
	var log_before: String = r1.director.log()
	r1.build_map(2)
	r1.build_map(3)
	_assert_cond(
		r1.director.log() == log_before,
		"map seeding writes nothing to the director log",
		"the log changed"
	)


# A deterministic bot: when an enemy is next to the player it waits (so chasing and
# ambushing enemies hit it), otherwise it walks toward the nearest living enemy by
# walking distance. It stops when the run is over or after BOT_MAX_TURNS turns.
func _bot_run(seed_value: int):
	var r = RunState.create(seed_value)
	while r.outcome == "" and r.turn < BOT_MAX_TURNS:
		var dist: Dictionary = r.map.distances_from(r.player_pos)
		var target = null
		var best: int = 1 << 30
		for e in r.alive_enemies():
			var d: int = int(dist.get(e.pos, 1 << 30))
			if d < best:
				best = d
				target = e
		if target == null or best <= 1:
			r.wait()
			continue
		var back: Dictionary = r.map.distances_from(target.pos)
		var moved: bool = false
		for dir in ["N", "E", "S", "W"]:
			var q: Vector2i = r.player_pos + RunState.DIRECTIONS[dir]
			if back.has(q) and int(back[q]) < int(back[r.player_pos]) and r.enemy_at(q) == null:
				r.move(dir)
				moved = true
				break
		if not moved:
			r.wait()
	return r


func _check_enemies() -> void:
	var r = RunState.create(42)
	var kinds: Dictionary = {}
	var packs: Dictionary = {}
	for e in r.enemies:
		kinds[e.kind] = true
		if e.pack_key != "":
			packs[e.pack_key] = int(packs.get(e.pack_key, 0)) + 1
	print("INFO: seed 42 floor 1 enemies = %d, kinds = %s, packs = %s" % [
		r.enemies.size(), str(kinds.keys()), str(packs)
	])
	_assert_cond(
		r.enemies.size() > 0 and r.enemy_at(r.player_pos) == null,
		"enemies spawn away from the player",
		"enemies=%d" % r.enemies.size()
	)

	# Spawn statistics over many seeds: every kind and packs of two appear.
	var seen: Dictionary = {}
	var pack_sizes_ok: bool = true
	for seed_value in range(1, 31):
		var s = RunState.create(seed_value)
		var sizes: Dictionary = {}
		for e in s.enemies:
			seen[e.kind] = true
			if e.pack_key != "":
				sizes[e.pack_key] = int(sizes.get(e.pack_key, 0)) + 1
		for k in sizes:
			if int(sizes[k]) != 2:
				pack_sizes_ok = false
	_assert_cond(
		seen.has("rat") and seen.has("guard") and seen.has("brute") and pack_sizes_ok,
		"seeds 1-30 spawn rats, guard packs of two and brutes",
		"seen=%s packs_ok=%s" % [str(seen.keys()), str(pack_sizes_ok)]
	)

	var b1 = _bot_run(42)
	var b2 = _bot_run(42)
	var events_md5: String = b1.event_log_text().md5_text()
	var director_md5: String = b1.director.log().md5_text()
	print("INFO: bot seed 42: outcome=%s turns=%d hp=%d events md5=%s director md5=%s" % [
		b1.outcome, b1.turn, b1.player_hp, events_md5, director_md5
	])
	_assert_cond(
		b1.event_log_text() == b2.event_log_text() and b1.director.log() == b2.director.log(),
		"same seed and inputs give the same event log and director log",
		"runs differ"
	)
	_assert_cond(
		events_md5 == BOT_42_EVENTS_MD5 and director_md5 == BOT_42_DIRECTOR_MD5,
		"the seed-42 bot run matches the pinned event and director logs",
		"events=%s director=%s" % [events_md5, director_md5]
	)
	_assert_cond(
		b1.outcome == "lost" and b1.player_hp == 0,
		"the scripted bot run reaches a loss",
		"outcome=%s turns=%d hp=%d" % [b1.outcome, b1.turn, b1.player_hp]
	)
	var log_text: String = b1.event_log_text()
	var intents_ok: bool = log_text.contains(":intent:") and log_text.contains(":sees")
	_assert_cond(
		intents_ok and log_text.contains(":attack:"),
		"enemies see the player, decide intents through the director and attack",
		"missing intent, sight or attack events"
	)

	var replay: Dictionary = QCoreDirector.replay(b1.director.log())
	_assert_cond(
		not replay.has("error") and int(replay.get("decisions", 0)) > 0,
		"QCoreDirector.replay accepts the bot run's director log",
		str(replay)
	)

	# Replaying the recorded inputs from the seed rebuilds both logs.
	var again = RunState.create(42)
	var accepted: bool = again.apply_inputs(b1.inputs_text())
	_assert_cond(
		accepted and again.event_log_text() == log_text and again.director.log() == b1.director.log(),
		"replaying the bot's inputs rebuilds the event and director logs",
		"accepted=%s" % str(accepted)
	)
	_assert_cond(
		again.apply_input("w") == ["error:w"],
		"no input is accepted after the run is lost",
		"an input was accepted"
	)

	var other = _bot_run(7)
	_assert_cond(
		other.director.log() != b1.director.log(),
		"a different seed gives a different director log",
		"seed 7 repeats seed 42"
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
