extends SceneTree

# Headless verification script for the Q-Core dungeon example.
# Run with:
#   Godot --headless --path examples/dungeon --script res://tests/headless_check.gd

const RunState = preload("res://scripts/game/run_state.gd")
const DungeonMap = preload("res://scripts/game/dungeon_map.gd")
const RunFile = preload("res://scripts/game/run_file.gd")

# md5 of the floor-1 map text for run seed 42. Pinned so a second process (or a
# change to the generator or the seed derivation) that gives another map fails.
const MAP_42_F1_MD5: String = "7b3102ec15b668aea15057fe3a2858a1"

# md5 of the bot run's event log and director log for seed 42 (see _bot_run).
# Pinned so a change to enemy order, spawns, events or decisions fails.
const BOT_42_EVENTS_MD5: String = "0fc7d6d7e763e71fd8f4fbf8fd4a5ad6"
const BOT_42_DIRECTOR_MD5: String = "61393d5943964f77d4489fb16a5b45ac"
const BOT_MAX_TURNS: int = 400

# A seed on which the stairs bot (_stairs_bot_run) wins, and the md5 of its event log.
const WIN_SEED: int = 12
const WIN_EVENTS_MD5: String = "ef79612fcfa3700bd0804dde1804f089"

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
	_check_sight_memory()
	_check_floors()
	_check_win()
	_check_run_file()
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
		var want: int = 3 if s.world.get("alarm", false) else 2
		for k in sizes:
			if int(sizes[k]) != want:
				pack_sizes_ok = false
	_assert_cond(
		seen.has("rat") and seen.has("guard") and seen.has("brute") and pack_sizes_ok,
		"seeds 1-30 spawn rats, guard packs (two, three on alarm) and brutes",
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


# An enemy that loses sight keeps hunting for LOSE_SIGHT_TURNS turns: PlayerGone
# (and the "lost" event) comes on the third turn out of sight, not the first.
func _check_sight_memory() -> void:
	var r = RunState.create(42)
	r.player_hp = 1000
	var e = null
	for cand in r.enemies:
		if cand.pack_key == "":
			e = cand
			break
	# Put the player one tile from the enemy, in plain sight.
	var near_tile = null
	for s in RunState.STEPS:
		var q: Vector2i = e.pos + s
		if r.map.is_walkable(q) and r.enemy_at(q) == null:
			near_tile = q
			break
	r.player_pos = near_tile
	r.wait()
	var saw: bool = e.sees_player and r.event_log_text().contains("e%d:sees" % e.index)
	# Then hide the player far away (beyond any sight radius) each turn.
	var far_tile = null
	for p in r.map.distances_from(near_tile):
		var d: Vector2i = (p - e.pos).abs()
		if maxi(d.x, d.y) > 12 and r.enemy_at(p) == null:
			far_tile = p
			break
	var lost_after: int = -1
	for i in range(1, 6):
		r.player_pos = far_tile
		r.wait()
		if not e.sees_player:
			lost_after = i
			break
	var lost_logged: bool = r.event_log_text().contains("e%d:lost" % e.index)
	print("INFO: sight memory: enemy e%d saw=%s lost after %d turns out of sight" % [e.index, saw, lost_after])
	_assert_cond(
		saw and lost_after == RunState.LOSE_SIGHT_TURNS and lost_after == 3 and lost_logged,
		"an enemy keeps the player in mind for three turns after losing sight",
		"saw=%s lost_after=%d logged=%s" % [saw, lost_after, lost_logged]
	)


# Every floor's world factors change the floor as docs/dungeon.md D4 lists.
func _check_floors() -> void:
	var bad: PackedStringArray = PackedStringArray()
	var seen_true: Dictionary = {}
	var seen_false: Dictionary = {}
	for seed_value in range(1, 31):
		var s = RunState.create(seed_value)
		for f in range(1, 4):
			if f > 1:
				s._enter_floor(f)
			var w: Dictionary = s.world
			for factor in RunState.WORLD_FACTORS:
				var n: String = factor["name"]
				if w.get(n, false):
					seen_true[n] = true
				else:
					seen_false[n] = true
			var dark: bool = w.get("dark", false)
			var alarm: bool = w.get("alarm", false)
			var rich: bool = w.get("rich", false)
			var sizes: Dictionary = {}
			var extras: int = 0
			for e in s.enemies:
				if e.extra:
					extras += 1
				if e.pack_key != "":
					sizes[e.pack_key] = int(sizes.get(e.pack_key, 0)) + 1
			var packs_ok: bool = true
			for k in sizes:
				if int(sizes[k]) != (3 if alarm else 2):
					packs_ok = false
			var want_luck: float = clampf(0.1 * (f - 1) + (0.3 if rich else 0.0), -1.0, 1.0)
			var ok: bool = (
				s.sight_radius() == (3 if dark else 5)
				and is_equal_approx(s.pack_strength(), 0.5)
				and packs_ok
				and extras == (2 if w.get("crowded", false) else 0)
				and s.chest_count() == (3 if rich else 2)
				and s.traps.size() == (3 if w.get("traps", false) else 0)
				and is_equal_approx(s.luck(), want_luck)
			)
			if not ok:
				bad.append("seed %d floor %d world %s" % [seed_value, f, str(w)])
	_assert_cond(
		bad.is_empty(),
		"world factors change each floor as designed (sight, packs, extras, chests, traps, luck)",
		"; ".join(bad)
	)
	_assert_cond(
		seen_true.size() == 5 and seen_false.size() == 5,
		"each world factor is both on and off somewhere in seeds 1-30, floors 1-3",
		"on=%s off=%s" % [str(seen_true.keys()), str(seen_false.keys())]
	)

	# Chests and kill drops roll through the director: same stream, same item.
	var a = RunState.create(42)
	var b = RunState.create(42)
	var ea: Array[String] = []
	var eb: Array[String] = []
	a._open_chest(0, ea)
	b._open_chest(0, eb)
	var item: String = ea[0].get_slice(":", 2)
	_assert_cond(
		ea == eb and RunState.LOOT_NAMES.has(item) and a.director.log().contains("loot"),
		"a chest rolls a table item through roll_loot, the same for the same seed",
		"events=%s" % str(ea)
	)


# Walks to the stairs on every floor: attacks an enemy in the way, drinks a potion at
# 4 HP or less, waits when the way is blocked.
func _stairs_bot_run(seed_value: int):
	var r = RunState.create(seed_value)
	while r.outcome == "" and r.turn < 600:
		if r.player_hp <= 4 and r.potions > 0:
			r.apply_input("p")
			continue
		var back: Dictionary = r.map.distances_from(r.map.stairs)
		var moved: bool = false
		for dir in ["N", "E", "S", "W"]:
			var q: Vector2i = r.player_pos + RunState.DIRECTIONS[dir]
			if back.has(q) and int(back[q]) < int(back.get(r.player_pos, 1 << 30)):
				r.move(dir)
				moved = true
				break
		if not moved:
			r.wait()
	return r


func _check_win() -> void:
	var wins: PackedStringArray = PackedStringArray()
	for seed_value in range(1, 21):
		if _stairs_bot_run(seed_value).outcome == "won":
			wins.append(str(seed_value))
	print("INFO: stairs bot wins on seeds %s (of 1-20)" % ", ".join(wins))
	var r = _stairs_bot_run(WIN_SEED)
	var log_text: String = r.event_log_text()
	print("INFO: stairs bot seed %d: outcome=%s turns=%d hp=%d events md5=%s" % [
		WIN_SEED, r.outcome, r.turn, r.player_hp, log_text.md5_text()
	])
	_assert_cond(
		r.outcome == "won" and log_text.contains("floor:2") and log_text.contains("floor:3"),
		"the scripted stairs run wins through floors 1-3",
		"outcome=%s" % r.outcome
	)
	_assert_cond(
		log_text.md5_text() == WIN_EVENTS_MD5,
		"the winning run matches its pinned event log",
		"got %s" % log_text.md5_text()
	)
	var again = RunState.create(WIN_SEED)
	var accepted: bool = again.apply_inputs(r.inputs_text())
	var replay: Dictionary = QCoreDirector.replay(r.director.log())
	_assert_cond(
		accepted and again.event_log_text() == log_text and not replay.has("error"),
		"replaying the winning inputs rebuilds the run and its director log replays",
		"accepted=%s replay=%s" % [str(accepted), str(replay)]
	)
	_assert_cond(
		again.apply_input("w") == ["error:w"],
		"no input is accepted after the run is won",
		"an input was accepted"
	)


func _check_run_file() -> void:
	var won = _stairs_bot_run(WIN_SEED)
	var lost = _bot_run(42)
	for r in [won, lost]:
		var res: Dictionary = RunFile.verify(RunFile.to_text(r))
		_assert_cond(
			res.get("ok", false) and int(res["decisions"]) > 0 and int(res["turns"]) == r.turn
				and res["outcome"] == r.outcome and not res.has("warning"),
			"the run file of seed %d (%s) passes the director and full-run replay" % [r.run_seed, r.outcome],
			str(res)
		)

	var text: String = RunFile.to_text(won)
	var path: String = RunFile.save(won)
	var loaded: String = RunFile.load_text(path)
	DirAccess.remove_absolute(path)
	_assert_cond(
		path != "" and loaded == text and RunFile.verify(loaded).get("ok", false),
		"a saved run file reads back unchanged and passes the check",
		"path=%s" % path
	)

	# A changed decision is rejected at exactly the changed line.
	var tampered: Dictionary = RunFile.tamper(text)
	var bad: Dictionary = RunFile.verify(tampered["text"])
	print("INFO: tampered line %d, rejected at line %s: %s" % [tampered["line"], str(bad.get("line")), str(bad.get("error"))])
	_assert_cond(
		bad.has("error") and int(bad["line"]) == int(tampered["line"]) and tampered["line"] > RunFile.DIRECTOR_FIRST_LINE,
		"a tampered decision is rejected at the changed line",
		"changed %d, rejected %s" % [tampered["line"], str(bad)]
	)

	# A changed input keeps the director log valid on its own but fails the full-run
	# replay, which re-plays the inputs and compares the rebuilt log.
	var lines: PackedStringArray = text.split("\n")
	var inputs_at: int = RunFile.INPUTS_LINE - 1
	var tokens: PackedStringArray = lines[inputs_at].substr(7).split(" ")
	var mid: int = tokens.size() / 2
	tokens[mid] = "w" if tokens[mid] != "w" else "m:N"
	lines[inputs_at] = "inputs " + " ".join(tokens)
	var changed_input: Dictionary = RunFile.verify("\n".join(lines))
	_assert_cond(
		(
			str(changed_input.get("error", "")).begins_with("full-run replay")
			or str(changed_input.get("error", "")).contains("rejected")
		),
		"a changed input fails the full-run replay",
		str(changed_input)
	)
	_assert_cond(
		RunFile.verify("not a run").get("line", 0) == 1,
		"a file without the header is rejected at line 1",
		"accepted"
	)
	_check_rules_version(text)


# The rules version (docs/dungeon.md D6): the file records the build's version, and a
# file saved under other rules, or before the rules line existed, is rejected with
# that cause at the right line before any replay runs.
func _check_rules_version(text: String) -> void:
	var lines: PackedStringArray = text.split("\n")
	var rules_at: int = RunFile.RULES_LINE - 1
	_assert_cond(
		lines[rules_at] == "rules %d" % RunState.RULES_VERSION,
		"the run file records the rules version %d" % RunState.RULES_VERSION,
		"line %d is '%s'" % [RunFile.RULES_LINE, lines[rules_at]]
	)

	for other in [RunState.RULES_VERSION - 1, RunState.RULES_VERSION + 1]:
		var changed: PackedStringArray = lines.duplicate()
		changed[rules_at] = "rules %d" % other
		var res: Dictionary = RunFile.verify("\n".join(changed))
		var want: String = "run file was saved with rules version %d, this build uses %d" % [other, RunState.RULES_VERSION]
		_assert_cond(
			str(res.get("error", "")) == want and int(res.get("line", 0)) == RunFile.RULES_LINE,
			"a run file saved with rules version %d is rejected by name at line %d" % [other, RunFile.RULES_LINE],
			str(res)
		)

	# The format before the rules line: header "dungeon-run 1", no rules line.
	var old: PackedStringArray = lines.duplicate()
	old.remove_at(rules_at)
	old[0] = RunFile.HEADER_V1
	var missing: Dictionary = RunFile.verify("\n".join(old))
	print("INFO: old-format file: %s" % str(missing))
	_assert_cond(
		str(missing.get("error", "")).begins_with("run file has no rules version")
			and str(missing.get("error", "")).ends_with("this build uses %d" % RunState.RULES_VERSION)
			and int(missing.get("line", 0)) == 1,
		"a run file without a rules version is rejected by name at line 1",
		str(missing)
	)

	var garbled: PackedStringArray = lines.duplicate()
	garbled[rules_at] = "rules x"
	_assert_cond(
		int(RunFile.verify("\n".join(garbled)).get("line", 0)) == RunFile.RULES_LINE,
		"a rules line without an integer is rejected at line %d" % RunFile.RULES_LINE,
		"accepted"
	)


func _check_main_scene_headless() -> void:
	var packed: Resource = load("res://scenes/main.tscn")
	if packed == null or not (packed is PackedScene):
		_fail("load scenes/main.tscn headless", "failed to load PackedScene")
		return
	var instance: Node = (packed as PackedScene).instantiate()
	root.add_child(instance)
	await process_frame
	var start_shown: bool = instance.get("_start").visible
	_assert_cond(start_shown, "the new-run screen shows on start", "it is hidden")

	instance.call("new_run", 42)
	var start_hidden: bool = not instance.get("_start").visible
	_press(instance, KEY_SPACE)
	await process_frame
	var turned: bool = instance.get("state").turn == 1
	_assert_cond(
		start_hidden and turned,
		"starting seed 42 hides the screen and Space spends a turn",
		"hidden=%s turned=%s" % [str(start_hidden), str(turned)]
	)

	_press(instance, KEY_F3)
	_press(instance, KEY_F4)
	await process_frame
	var panel_text: String = instance.get("_panel").text
	_assert_cond(
		instance.get("show_intents") and instance.get("show_world") and panel_text.contains("World:"),
		"F3 and F4 turn on the intent and world overlays",
		"panel=%s" % panel_text
	)
	_press(instance, KEY_P)
	var log_text: String = instance.get("_log").text
	_assert_cond(
		log_text.contains("no potion") and instance.get("state").turn == 1,
		"P without a potion says so and spends no turn",
		"log=%s" % log_text
	)

	_press(instance, KEY_F9)
	var after_f9: String = instance.get("_log").text
	_press(instance, KEY_F10)
	var after_f10: String = instance.get("_log").text
	var changed: RegExMatch = RegEx.create_from_string("changed line (\\d+)").search(after_f10)
	var rejected: RegExMatch = RegEx.create_from_string("REJECTED at line (\\d+)").search(after_f10)
	_assert_cond(
		after_f9.contains("Replay OK") and changed != null and rejected != null
			and changed.get_string(1) == rejected.get_string(1),
		"F9 reports the replay OK and F10 shows the rejection at the changed line",
		after_f10
	)

	# Drive the winning stairs run through the scene's state and check the end screen.
	var won = _stairs_bot_run(WIN_SEED)
	instance.set("state", won)
	instance.call("_refresh")
	_press(instance, KEY_ENTER)
	await process_frame
	var title: String = instance.get("_title").text
	var reopened: bool = instance.get("_start").visible
	var note: String = instance.get("_start_note").text
	_assert_cond(
		title.contains("ESCAPED") and reopened and note.contains("escaped"),
		"a won run shows the escape title and Enter reopens the new-run screen",
		"title=%s note=%s" % [title, note]
	)

	instance.queue_free()
	await process_frame
	_scene_check_finished = true


func _press(instance: Node, keycode: Key) -> void:
	var key := InputEventKey.new()
	key.keycode = keycode
	key.pressed = true
	instance.call("_unhandled_key_input", key)
