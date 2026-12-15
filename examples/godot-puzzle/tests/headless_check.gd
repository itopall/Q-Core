extends SceneTree

# Headless verification script for the Q-Core Godot puzzle project.
# Run with:
#   Godot --headless --path examples/godot-puzzle --script res://tests/headless_check.gd

const PROB_TOL: float = 1e-12

var _failures: int = 0
# Set at the very end of the scene check. A script error inside that coroutine aborts it
# silently (the caller resumes), so the flag is what proves it ran to the end.
var _scene_check_finished: bool = false


func _initialize() -> void:
	_run_all.call_deferred()


func _run_all() -> void:
	_check_levels_and_solutions()
	_check_bad_placements()
	_check_interference_trap()
	_check_session_hadamard()
	_check_measure_determinism()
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
	_assert_cond(count == 4, "level_count == 4", "got %d" % count)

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
