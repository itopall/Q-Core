extends SceneTree

# Headless verification script for the Q-Core Godot puzzle project.
# Run with:
#   Godot --headless --path examples/godot-puzzle --script res://tests/headless_check.gd

const PROB_TOL: float = 1e-12

var _failures: int = 0
# Set at the very end of each guarded check. A script error inside a function or coroutine
# aborts it before the flag is set, so the flag proves the check ran to the end.
var _director_check_finished: bool = false
var _scene_check_finished: bool = false


func _initialize() -> void:
	_run_all.call_deferred()


func _run_all() -> void:
	_check_levels_and_solutions()
	_check_bad_placements()
	_check_interference_trap()
	_check_session_hadamard()
	_check_measure_determinism()
	_check_director()
	_assert_cond(
		_director_check_finished,
		"QCoreDirector check ran to the end (no script error)",
		"the director check stopped early: see the SCRIPT ERROR above"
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


func _check_levels_and_solutions() -> void:
	var puzzle := QCorePuzzle.new()
	var count: int = puzzle.level_count()
	_assert_cond(count == 12, "level_count == 12", "got %d" % count)

	# Reference solutions: [column, qubit, gate_name, partner_qubit]
	var specs: Array = [
		{
			"index": 0,
			"id": "flip",
			"moves": [[0, 0, "X", -1]],
		},
		{
			"index": 1,
			"id": "coin",
			"moves": [[0, 0, "H", -1]],
		},
		{
			"index": 2,
			"id": "bell",
			"moves": [[0, 0, "H", -1], [1, 0, "CX", 1]],
		},
		{
			"index": 3,
			"id": "interference",
			"moves": [[0, 0, "H", -1], [1, 0, "Z", -1], [2, 0, "H", -1]],
		},
	]

	for spec in specs:
		var idx: int = int(spec["index"])
		var expected_id: String = str(spec["id"])

		var load_res: Dictionary = puzzle.load_level(idx)
		_assert_cond(
			not load_res.has("error"),
			"load level %d (%s)" % [idx, expected_id],
			"load_level returned %s" % str(load_res)
		)

		var info: Dictionary = puzzle.level_info()
		var actual_id: String = str(info.get("id", ""))
		_assert_cond(
			actual_id == expected_id,
			"level %d id == %s" % [idx, expected_id],
			"got %s" % actual_id
		)

		var empty_eval: Dictionary = puzzle.evaluate()
		_assert_cond(
			not empty_eval.has("error") and not bool(empty_eval.get("solved", true)),
			"level %d (%s) empty board not solved" % [idx, expected_id],
			"evaluate returned %s" % str(empty_eval)
		)

		var placed_ok := true
		var place_err := ""
		for move in spec["moves"]:
			var res: Dictionary = puzzle.place(int(move[0]), int(move[1]), str(move[2]), int(move[3]))
			if res.has("error"):
				placed_ok = false
				place_err = str(res["error"])
				break
		_assert_cond(
			placed_ok,
			"level %d (%s) place reference solution" % [idx, expected_id],
			place_err
		)

		var solved_eval: Dictionary = puzzle.evaluate()
		_assert_cond(
			not solved_eval.has("error") and bool(solved_eval.get("solved", false)),
			"level %d (%s) reference solution solves level" % [idx, expected_id],
			"evaluate returned %s" % str(solved_eval)
		)


func _check_bad_placements() -> void:
	var puzzle := QCorePuzzle.new()
	puzzle.load_level(0)

	var oob_res: Dictionary = puzzle.place(0, 5, "X", -1)
	_assert_cond(
		oob_res.has("error"),
		"bad placement: qubit out of range returns error",
		"got %s" % str(oob_res)
	)

	var disallowed_res: Dictionary = puzzle.place(0, 0, "H", -1)
	_assert_cond(
		disallowed_res.has("error"),
		"bad placement: disallowed gate returns error",
		"got %s" % str(disallowed_res)
	)


func _check_interference_trap() -> void:
	var puzzle := QCorePuzzle.new()
	puzzle.load_level(3)
	var r1: Dictionary = puzzle.place(0, 0, "H", -1)
	var r2: Dictionary = puzzle.place(1, 0, "H", -1)
	var eval: Dictionary = puzzle.evaluate()
	_assert_cond(
		not r1.has("error") and not r2.has("error") and not bool(eval.get("solved", true)),
		"interference trap: H H does not solve interference",
		"r1=%s r2=%s eval=%s" % [str(r1), str(r2), str(eval)]
	)


func _check_session_hadamard() -> void:
	var session := QCoreSession.create(1, 1)
	if session == null:
		_fail("QCoreSession.create(1, 1) + H probabilities", "create returned null")
		return

	var apply_res: Dictionary = session.apply_gate("H", PackedInt64Array([0]))
	if apply_res.has("error"):
		_fail("QCoreSession.create(1, 1) + H probabilities", "apply_gate error: %s" % str(apply_res))
		return

	var probs: PackedFloat64Array = session.probabilities()
	var ok: bool = (
		probs.size() == 2
		and absf(probs[0] - 0.5) <= PROB_TOL
		and absf(probs[1] - 0.5) <= PROB_TOL
	)
	_assert_cond(
		ok,
		"QCoreSession.create(1, 1) + H gives [0.5, 0.5] within 1e-12",
		"got %s" % str(probs)
	)


func _check_measure_determinism() -> void:
	var puzzle := QCorePuzzle.new()
	puzzle.load_level(2)
	puzzle.place(0, 0, "H", -1)
	puzzle.place(1, 0, "CX", 1)

	var first: int = puzzle.measure(42)
	var second: int = puzzle.measure(42)
	_assert_cond(
		first >= 0 and first == second,
		"measure deterministic with same seed (42)",
		"first=%d second=%d" % [first, second]
	)


func _run_director_sequence() -> Dictionary:
	var dir := QCoreDirector.create(42)
	if dir == null:
		return {"error": "QCoreDirector.create(42) returned null"}

	var disp_res: Dictionary = dir.set_disposition("goblin", PackedFloat64Array([0.1, 0.5, 0.2, 0.2]))
	var ev_res: Dictionary = dir.push_event("goblin", "PlayerNear", 0.8)
	var dist: PackedFloat64Array = dir.intent_distribution("goblin")
	var intent: String = dir.decide("goblin")
	var pack: PackedStringArray = dir.decide_pack("pack_1", PackedStringArray(["goblin", "scout"]), 0.7)
	var factors: Array = [
		{"name": "storm", "prior": 0.8},
		{"name": "richness", "prior": 0.25},
	]
	var links: Array = [
		{"from": 0, "to": 1, "strength": 0.35},
	]
	var world: Dictionary = dir.generate_world("world_1", factors, links)
	var loot_names := PackedStringArray(["common", "uncommon", "rare", "legendary"])
	var loot_weights := PackedFloat64Array([0.55, 0.25, 0.15, 0.05])
	var loot: Dictionary = dir.roll_loot("chest_1", loot_names, loot_weights, 0.5)
	var log_before_seed: String = dir.log()
	var map_seed_f1: int = dir.stream_seed("map:f1")
	var map_seed_f2: int = dir.stream_seed("map:f2")
	return {
		"seed": dir.run_seed(),
		"map_seed_f1": map_seed_f1,
		"map_seed_f2": map_seed_f2,
		"stream_seed_no_log": dir.log() == log_before_seed,
		"disp_res": disp_res,
		"ev_res": ev_res,
		"dist": dist,
		"intent": intent,
		"pack": pack,
		"world": world,
		"loot": loot,
		"log": dir.log(),
	}


func _check_director() -> void:
	var run1: Dictionary = _run_director_sequence()
	if run1.has("error"):
		_fail("QCoreDirector.create(42)", str(run1["error"]))
		return

	_assert_cond(
		int(run1["seed"]) == 42,
		"QCoreDirector.run_seed() == 42",
		"got %s" % str(run1["seed"])
	)

	# Expected value from qcore_director::stream_seed(42, "map:f1") (core_parity.rs).
	_assert_cond(
		int(run1["map_seed_f1"]) == 3264469961220370510,
		"QCoreDirector.stream_seed('map:f1') matches Rust",
		"got %s" % str(run1["map_seed_f1"])
	)
	_assert_cond(
		int(run1["map_seed_f1"]) != int(run1["map_seed_f2"]) and bool(run1["stream_seed_no_log"]),
		"QCoreDirector.stream_seed differs per key and writes no log line",
		"f1=%s f2=%s no_log=%s" % [str(run1["map_seed_f1"]), str(run1["map_seed_f2"]), str(run1["stream_seed_no_log"])]
	)

	var disp_res: Dictionary = run1["disp_res"]
	var ev_res: Dictionary = run1["ev_res"]
	_assert_cond(
		not disp_res.has("error") and not ev_res.has("error"),
		"QCoreDirector set_disposition and push_event succeed",
		"disp=%s ev=%s" % [str(disp_res), str(ev_res)]
	)

	# Expected values from the matching seed-42 Rust parity test in core_parity.rs.
	var expected_dist := PackedFloat64Array([
		0.006859794912375664,
		0.7157196689140436,
		0.06345922988018932,
		0.2139613062933913,
	])
	var dist: PackedFloat64Array = run1["dist"]
	var dist_ok: bool = dist.size() == 4
	if dist_ok:
		for i in range(4):
			if absf(dist[i] - expected_dist[i]) > PROB_TOL:
				dist_ok = false
				break
	_assert_cond(
		dist_ok,
		"QCoreDirector.intent_distribution matches Rust within 1e-12",
		"got %s" % str(dist)
	)

	var intent: String = str(run1["intent"])
	_assert_cond(
		intent == "Chase",
		"QCoreDirector.decide('goblin') == 'Chase'",
		"got %s" % intent
	)

	var pack: PackedStringArray = run1["pack"]
	_assert_cond(
		pack.size() == 2 and pack[0] == "Chase" and pack[1] == "Chase",
		"QCoreDirector.decide_pack matches Rust ['Chase', 'Chase']",
		"got %s" % str(pack)
	)

	var world: Dictionary = run1["world"]
	var world_ok: bool = (
		not world.has("error")
		and world.size() == 2
		and world.get("storm") == true
		and world.get("richness") == false
	)
	_assert_cond(
		world_ok,
		"QCoreDirector.generate_world matches Rust {storm: true, richness: false}",
		"got %s" % str(world)
	)

	var loot: Dictionary = run1["loot"]
	var loot_ok: bool = (
		not loot.has("error")
		and int(loot.get("index", -1)) == 2
		and str(loot.get("name", "")) == "rare"
	)
	_assert_cond(
		loot_ok,
		"QCoreDirector.roll_loot matches Rust {index: 2, name: 'rare'}",
		"got %s" % str(loot)
	)

	var log_text: String = str(run1["log"])
	var replay_res: Dictionary = QCoreDirector.replay(log_text)
	var replay_ok: bool = (
		not replay_res.has("error")
		and int(replay_res.get("lines", -1)) == 9
		and int(replay_res.get("decisions", -1)) == 4
	)
	_assert_cond(
		replay_ok,
		"QCoreDirector.replay succeeds with lines=9 decisions=4",
		"got %s" % str(replay_res)
	)

	# Tamper with line 6 (`decide goblin 0 Chase` -> `decide goblin 0 Patrol`).
	var tampered_log: String = log_text.replace("decide goblin 0 Chase", "decide goblin 0 Patrol")
	var tampered_res: Dictionary = QCoreDirector.replay(tampered_log)
	var tampered_ok: bool = (
		tampered_log != log_text
		and tampered_res.has("error")
		and int(tampered_res.get("line", -1)) == 6
	)
	_assert_cond(
		tampered_ok,
		"QCoreDirector.replay catches tampered line 6 with error and line=6",
		"got %s" % str(tampered_res)
	)

	# Running the exact same sequence again must produce a byte-equal log.
	var run2: Dictionary = _run_director_sequence()
	var log_text_2: String = str(run2.get("log", ""))
	_assert_cond(
		not run2.has("error") and log_text_2 == log_text,
		"QCoreDirector identical runs produce byte-equal logs",
		"logs differed"
	)

	_director_check_finished = true


func _check_main_scene_headless() -> void:
	var packed: Resource = load("res://scenes/main.tscn")
	if packed == null or not (packed is PackedScene):
		_fail("load scenes/main.tscn headless", "failed to load PackedScene")
		return

	var instance: Node = (packed as PackedScene).instantiate()
	if instance == null:
		_fail("load scenes/main.tscn headless", "instantiate() returned null")
		return

	root.add_child(instance)
	await process_frame
	var in_tree: bool = instance.is_inside_tree()

	# Exercise core UI handlers (level switch, single + two-qubit placement, measure, clear).
	instance.call("_on_level_selected", 2)
	instance.call("_on_slot_pressed", 0, 0)
	instance.call("_on_gate_selected", "CX")
	instance.call("_on_slot_pressed", 1, 0)
	instance.call("_on_slot_pressed", 1, 1)
	instance.call("_on_measure_pressed")
	var eval_text: String = str(instance.get("_eval_label").text)
	var solved_ui: bool = eval_text.begins_with("SOLVED")
	instance.call("_on_slot_pressed", 1, 1)
	await process_frame

	instance.queue_free()
	await process_frame
	_assert_cond(
		in_tree and solved_ui,
		"load and run scenes/main.tscn headless (frame + UI handlers)",
		"in_tree=%s eval_text=%s" % [str(in_tree), eval_text]
	)
	_scene_check_finished = true
