extends SceneTree

# Headless verification script for the Q-Core Godot puzzle project.
# Run with:
#   Godot --headless --path examples/godot-puzzle --script res://tests/headless_check.gd

const PROB_TOL: float = 1e-12

# Moves are [column, qubit, gate_name, partner_qubit].
const BELL_MOVES: Array = [[0, 0, "H", -1], [1, 0, "CX", 1]]
const GHZ_MOVES: Array = [[0, 0, "H", -1], [1, 0, "CX", 1], [2, 1, "CX", 2]]
# Noisy levels: circuits that are right without noise but two gates longer than the
# reference, so the extra depolarizing errors make them lose (docs/game-noise.md, D3).
const FRAGILE_BELL_LOSER: Array = [[0, 0, "H", -1], [1, 0, "CX", 1], [2, 0, "Z", -1], [3, 0, "Z", -1]]
const FRAGILE_GHZ_LOSER: Array = [
	[0, 0, "H", -1], [0, 1, "H", -1], [1, 0, "CZ", 1], [2, 1, "H", -1], [3, 1, "CX", 2],
]

# What the saves of `_check_linux_saves` give on Linux ("outcomes" in
# bindings/godot/tests/data/platform_parity.expected.txt).
const LINUX_PURE_OUTCOMES: String = "011000000101000010110101"
const LINUX_MIXED_OUTCOMES: String = "111001101101111011011011"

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
	_check_session_odds_and_fork()
	_check_session_wave_and_link()
	_check_session_rotate_if()
	_check_session_entanglement()
	_check_session_panel()
	_check_session_save()
	_check_session_fade()
	_check_guide_examples()
	_check_linux_saves()
	_check_measure_determinism()
	_check_chapters_and_level_info()
	_check_noisy_losers()
	_check_noisy_measure()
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
		{
			"index": 4,
			"id": "two-coins",
			"moves": [[0, 0, "H", -1], [0, 1, "H", -1]],
		},
		{
			"index": 5,
			"id": "anti-bell",
			"moves": [[0, 0, "H", -1], [1, 0, "CX", 1], [2, 1, "X", -1]],
		},
		{
			"index": 6,
			"id": "ghz",
			"moves": GHZ_MOVES,
		},
		{
			"index": 7,
			"id": "half-turns",
			"moves": [[0, 0, "H", -1], [1, 0, "S", -1], [2, 0, "S", -1], [3, 0, "H", -1]],
		},
		{
			"index": 8,
			"id": "eighth-turns",
			"moves": [
				[0, 0, "H", -1], [1, 0, "T", -1], [2, 0, "T", -1],
				[3, 0, "T", -1], [4, 0, "T", -1], [5, 0, "H", -1],
			],
		},
		{
			"index": 9,
			"id": "kickback",
			"moves": [
				[0, 0, "H", -1], [0, 1, "X", -1], [1, 1, "H", -1],
				[2, 0, "CX", 1], [3, 0, "H", -1], [3, 1, "H", -1],
			],
		},
		{
			"index": 10,
			"id": "fragile-bell",
			"moves": BELL_MOVES,
		},
		{
			"index": 11,
			"id": "fragile-ghz",
			"moves": GHZ_MOVES,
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


## Odds, rotations, links and forks reach GDScript with the right types.
func _check_session_odds_and_fork() -> void:
	var session := QCoreSession.create(3, 7)
	var prepared: Dictionary = session.prepare(PackedInt64Array([2, 0]), PackedFloat64Array([5, 3, 2]))
	_assert_cond(
		prepared.is_empty()
		and absf(session.probability(2) - 0.3) < PROB_TOL
		and absf(session.probability(0) - 0.2) < PROB_TOL,
		"QCoreSession.prepare sets 50/30/20 odds",
		"got %s, %s" % [prepared, session.probabilities()]
	)
	session = QCoreSession.create(2, 7)
	session.rotate("RY", 0, 2.0 * asin(sqrt(0.3)))
	session.apply_gate("CX", PackedInt64Array([0, 1]))
	_assert_cond(
		absf(session.probability(1) - 0.3) < PROB_TOL and absf(session.correlation(0, 1) - 1.0) < PROB_TOL,
		"QCoreSession.rotate and correlation on a linked pair",
		"p=%f c=%f" % [session.probability(1), session.correlation(0, 1)]
	)
	var fork := session.fork(8)
	fork.measure(0)
	var settled: float = fork.probability(1)
	_assert_cond(
		(settled == 0.0 or settled == 1.0) and absf(session.probability(1) - 0.3) < PROB_TOL,
		"QCoreSession.fork leaves the original alone",
		"fork %f, original %f" % [settled, session.probability(1)]
	)
	print("Expected engine errors follow: a used qubit, an unknown rotation and one qubit twice.")
	_assert_cond(
		fork.prepare(PackedInt64Array([0]), PackedFloat64Array([1, 1])).has("error") == (settled == 1.0)
		and session.rotate("H", 0, 1.0).has("error")
		and is_nan(session.correlation(1, 1)),
		"QCoreSession refuses bad odds, rotations and pairs",
		"a call was accepted"
	)


## Waves and links of a chosen strength reach GDScript with the right types.
func _check_session_wave_and_link() -> void:
	var session := QCoreSession.create(3, 7)
	session.apply_gate("H", PackedInt64Array([0]))
	session.rotate("P", 0, 1.0)
	var wave: Vector2 = session.wave(PackedInt64Array([0]))
	# A Vector2 is single precision.
	_assert_cond(
		absf(wave.length() - 1.0) < 1e-6 and absf(wave.angle() - 1.0) < 1e-6,
		"QCoreSession.wave gives the strength and the phase",
		"got %s" % wave
	)
	var linked: Dictionary = session.link(0, 2, 0.85)
	var odds: PackedFloat64Array = session.odds(PackedInt64Array([0, 2]))
	_assert_cond(
		linked.is_empty()
		and absf(odds[0] + odds[3] - 0.85) < PROB_TOL
		and absf(session.probability(0) - 0.5) < PROB_TOL,
		"QCoreSession.link agrees in 85 of 100 cases",
		"got %s, %s" % [linked, odds]
	)
	print("Expected engine errors follow: a used qubit, an agreement of 2 and a wave of no qubit.")
	_assert_cond(
		session.link(1, 2, 0.5).has("error")
		and session.link(0, 1, 2.0).has("error")
		and is_nan(session.wave(PackedInt64Array()).x),
		"QCoreSession refuses bad links and waves",
		"a call was accepted"
	)



## A rotation that acts only where the controls are 1.
func _check_session_rotate_if() -> void:
	var session := QCoreSession.create(2, 3)
	session.apply_gate("H", PackedInt64Array([0]))
	var turned: Dictionary = session.rotate_if("RY", PackedInt64Array([0]), 1, PI)
	var odds: PackedFloat64Array = session.odds(PackedInt64Array([0, 1]))
	_assert_cond(
		turned.is_empty() and absf(odds[0] - 0.5) < PROB_TOL and absf(odds[3] - 0.5) < PROB_TOL,
		"QCoreSession.rotate_if turns the second qubit only where the first is 1",
		"got %s, %s" % [turned, odds]
	)
	print("Expected engine errors follow: a rotation with no control and one on its own control.")
	_assert_cond(
		session.rotate_if("RY", PackedInt64Array(), 1, 1.0).has("error")
		and session.rotate_if("RY", PackedInt64Array([1]), 1, 1.0).has("error"),
		"QCoreSession refuses bad controlled rotations",
		"a call was accepted"
	)


## A Bell pair is fully entangled, a pair that only agrees by chance is not.
func _check_session_entanglement() -> void:
	var session := QCoreSession.create(3, 3)
	session.apply_gate("H", PackedInt64Array([0]))
	session.apply_gate("CX", PackedInt64Array([0, 1]))
	var bell: float = session.entanglement(0, 1)
	var rest: float = session.entanglement_with_rest(1)
	var alone: float = session.entanglement(0, 2)
	_assert_cond(
		absf(bell - 1.0) < PROB_TOL and absf(rest - 1.0) < PROB_TOL and absf(alone) < PROB_TOL,
		"QCoreSession.entanglement and entanglement_with_rest on a Bell pair",
		"bell=%f rest=%f alone=%f" % [bell, rest, alone]
	)
	var noisy := QCoreSession.create_mixed(2, 3)
	noisy.apply_gate("H", PackedInt64Array([0]))
	noisy.apply_gate("CX", PackedInt64Array([0, 1]))
	noisy.fade(0, 1.0)
	print("Expected engine errors follow: a pair of one qubit and the rest of a mixed session.")
	_assert_cond(
		absf(noisy.entanglement(0, 1)) < PROB_TOL
		and is_nan(session.entanglement(1, 1))
		and is_nan(noisy.entanglement_with_rest(0)),
		"QCoreSession.entanglement after full noise, and its refusals",
		"got %f" % noisy.entanglement(0, 1)
	)

## The session panel shows what the session reads, never changes it, and F3 hides it. The
## packed addon carries the panel; in this repository it is read from bindings/godot/addon.
func _check_session_panel() -> void:
	var path := "res://addons/qcore/session_panel.gd"
	if not FileAccess.file_exists(path):
		path = ProjectSettings.globalize_path("res://").path_join("../../bindings/godot/addon/session_panel.gd").simplify_path()
	var script: GDScript = load(path)
	var session := QCoreSession.create(4, 9)
	session.prepare(PackedInt64Array([0]), PackedFloat64Array([7, 3]))
	session.rotate_if("RY", PackedInt64Array([0]), 1, PI / 2)
	session.apply_gate("H", PackedInt64Array([2]))
	session.apply_gate("CX", PackedInt64Array([2, 3]))
	var before: PackedFloat64Array = session.amplitudes()
	var panel: PanelContainer = script.new()
	root.add_child(panel)
	panel.watch(session, PackedStringArray(["guard", "door"]))
	var seen: Dictionary = panel.snapshot()
	var same: bool = seen["odds"].size() == 4 and session.amplitudes() == before
	for q in 4:
		same = same and seen["odds"][q] == session.probability(q)
		same = same and seen["waves"][q] == session.wave(PackedInt64Array([q]))
		same = same and seen["rest"][q] == session.entanglement_with_rest(q)
	for a in 4:
		for b in range(a + 1, 4):
			same = same and seen["links"][Vector2i(a, b)] == session.entanglement(a, b)
			same = same and seen["agreement"][Vector2i(a, b)] == session.correlation(a, b)
	_assert_cond(
		same and absf(seen["links"][Vector2i(2, 3)] - 1.0) < 1e-6 and panel._label(1) == "door" and panel._label(3) == "q3",
		"QCoreSessionPanel shows what the session reads and changes nothing",
		"got %s" % seen
	)
	var key := InputEventKey.new()
	key.keycode = KEY_F3
	key.pressed = true
	panel._unhandled_key_input(key)
	var hidden := not panel.visible
	panel._unhandled_key_input(key)
	var mixed := QCoreSession.create_mixed(2, 3)
	panel.watch(mixed)
	var rest: PackedFloat64Array = panel.snapshot()["rest"]
	panel.max_pair_qubits = 1
	panel.refresh()
	_assert_cond(
		hidden and panel.visible and rest.size() == 2 and is_nan(rest[0]) and mixed.is_mixed()
		and not session.is_mixed() and panel.snapshot()["links"].is_empty(),
		"QCoreSessionPanel toggles with F3, skips the rest on a mixed session and caps the pairs",
		"hidden=%s visible=%s rest=%s" % [hidden, panel.visible, rest]
	)
	# Corners and the compact size.
	panel.max_pair_qubits = 10
	panel.watch(session)
	var full: Vector2 = panel.size
	panel.corner = 3  # Corner.BOTTOM_RIGHT
	var screen: Vector2 = panel.get_viewport_rect().size
	var bottom_right: bool = (panel.position + panel.size).distance_to(screen - Vector2(16, 16)) < 1.0
	panel.compact = true
	var small: Vector2 = panel.size
	var still: bool = (panel.position + panel.size).distance_to(screen - Vector2(16, 16)) < 1.0
	panel.corner = 0  # Corner.TOP_LEFT
	var top_left: bool = panel.position.distance_to(Vector2(16, 16)) < 1.0
	_assert_cond(
		bottom_right and still and top_left and small.x < full.x and small.y < full.y,
		"QCoreSessionPanel keeps to its corner and gets smaller when compact",
		"full=%s small=%s position=%s screen=%s" % [full, small, panel.position, screen]
	)
	panel.unwatch()
	panel.queue_free()


## A save goes through a file and continues; a damaged one gives null.
func _check_session_save() -> void:
	var session := QCoreSession.create(2, 7)
	session.prepare(PackedInt64Array([0, 1]), PackedFloat64Array([1, 2, 3, 4]))
	var path := "user://headless_check.save"
	var file := FileAccess.open(path, FileAccess.WRITE)
	file.store_buffer(session.save())
	file.close()
	var bytes := FileAccess.get_file_as_bytes(path)
	DirAccess.remove_absolute(ProjectSettings.globalize_path(path))
	var restored := QCoreSession.restore(bytes)
	_assert_cond(
		restored != null
		and restored.amplitudes() == session.amplitudes()
		and restored.measure(0) == session.measure(0)
		and restored.measure(1) == session.measure(1),
		"QCoreSession.restore continues a session saved to a file",
		"%d bytes" % bytes.size()
	)
	var director := QCoreDirector.create(5)
	director.decide("rat")
	var continued := QCoreDirector.from_log(director.log())
	_assert_cond(
		continued != null and continued.decide("rat") == director.decide("rat")
		and continued.log() == director.log(),
		"QCoreDirector.from_log continues a run",
		"logs differ"
	)
	print("Expected engine errors follow: a damaged save and an empty log.")
	bytes[50] ^= 1
	_assert_cond(
		QCoreSession.restore(bytes) == null and QCoreDirector.from_log("") == null,
		"a damaged save and an empty log give null",
		"one was accepted"
	)


## A faded qubit loses its odds and its link, its partner keeps its odds, and a save holds it.
func _check_session_fade() -> void:
	var session := QCoreSession.create_mixed(2, 7)
	session.prepare(PackedInt64Array([0]), PackedFloat64Array([7, 3]))
	session.apply_gate("CX", PackedInt64Array([0, 1]))
	var faded: Dictionary = session.fade(0, 0.5)
	var link: float = session.correlation(0, 1)
	_assert_cond(
		faded.is_empty()
		and absf(session.probability(0) - 0.4) < PROB_TOL
		and absf(session.probability(1) - 0.3) < PROB_TOL
		and absf(link - 0.105 / sqrt(0.24 * 0.21)) < PROB_TOL,
		"QCoreSession.fade moves one qubit's odds and weakens its link",
		"got %s, %s, link %f" % [faded, session.probabilities(), link]
	)
	var restored := QCoreSession.restore(session.save())
	_assert_cond(
		restored != null
		and restored.probabilities() == session.probabilities()
		and restored.fade(1, 1.0).is_empty()
		and restored.measure(0) == session.measure(0),
		"a mixed session is saved and restored",
		"the restored session differs"
	)
	print("Expected engine errors follow: a fade on a pure session, an amount of 2, 11 qubits and amplitudes.")
	_assert_cond(
		QCoreSession.create(1, 0).fade(0, 0.5).has("error")
		and session.fade(0, 2.0).has("error")
		and QCoreSession.create_mixed(11, 0) == null
		and session.amplitudes().is_empty(),
		"QCoreSession refuses bad fades and mixed amplitudes",
		"a call was accepted"
	)


## The examples of docs/guide/godot-games.md print what the guide shows.
func _check_guide_examples() -> void:
	for example in ["two_guards", "two_ways"]:
		var played: String = "\n".join(load("res://guide/%s.gd" % example).play(7)) + "\n"
		var expected := FileAccess.get_file_as_string("res://guide/%s.expected.txt" % example)
		_assert_cond(
			played == expected.replace("\r\n", "\n") and not expected.is_empty(),
			"the guide's %s prints the expected lines" % example,
			"got\n%s" % played
		)
	var session := QCoreSession.create(3, 7)
	session.prepare(PackedInt64Array([2, 0]), PackedFloat64Array([5, 3, 2]))
	var odds := session.odds(PackedInt64Array([2, 0]))
	print("Expected engine errors follow: odds of no qubit and of one qubit twice.")
	_assert_cond(
		odds.size() == 4
		and absf(odds[0] - 0.5) < PROB_TOL
		and absf(odds[1] - 0.3) < PROB_TOL
		and absf(odds[2] - 0.2) < PROB_TOL
		and session.odds(PackedInt64Array()).is_empty()
		and session.odds(PackedInt64Array([1, 1])).is_empty(),
		"QCoreSession.odds reads what prepare set and refuses bad lists",
		"got %s" % odds
	)


## Saves written on Linux continue with the same outcomes on every platform. The files and
## the outcomes come from bindings/godot/tests/platform_parity.rs, which plays on the same way.
func _check_linux_saves() -> void:
	for spec in [["linux-pure", LINUX_PURE_OUTCOMES], ["linux-mixed", LINUX_MIXED_OUTCOMES]]:
		var session := QCoreSession.restore(FileAccess.get_file_as_bytes("res://tests/%s.save" % spec[0]))
		if session == null:
			_fail("%s.save continues with the pinned outcomes" % spec[0], "restore returned null")
			continue
		var outcomes := ""
		for step in range(8):
			for qubit in range(3):
				session.rotate("RY", qubit, 0.6 + 0.3 * (step + qubit))
				session.apply_gate("CX", PackedInt64Array([qubit, (qubit + 1) % 3]))
			for qubit in range(3):
				outcomes += "1" if session.measure(qubit) else "0"
		_assert_cond(
			outcomes == spec[1],
			"%s.save continues with the pinned outcomes" % spec[0],
			"got %s" % outcomes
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


# Places `moves` on the loaded level; returns "" or the first error message.
func _place_moves(puzzle: QCorePuzzle, moves: Array) -> String:
	for move in moves:
		var res: Dictionary = puzzle.place(int(move[0]), int(move[1]), str(move[2]), int(move[3]))
		if res.has("error"):
			return str(res["error"])
	return ""


func _check_chapters_and_level_info() -> void:
	var puzzle := QCorePuzzle.new()
	var chapters: Array = puzzle.chapters()
	var names: Array = []
	var order: Array = []
	var seen := {}
	var ids_match := true
	var chapter_field_ok := true
	for chapter in chapters:
		names.append(str(chapter.get("name", "")))
		var ids: PackedStringArray = chapter.get("levels", PackedStringArray())
		var indices: PackedInt64Array = chapter.get("indices", PackedInt64Array())
		if ids.size() != indices.size():
			ids_match = false
		for k in range(indices.size()):
			var idx: int = int(indices[k])
			order.append(idx)
			seen[idx] = int(seen.get(idx, 0)) + 1
			puzzle.load_level(idx)
			var info: Dictionary = puzzle.level_info()
			if k < ids.size() and str(info.get("id", "")) != ids[k]:
				ids_match = false
			if str(info.get("chapter", "")) != str(chapter.get("name", "")):
				chapter_field_ok = false
	var once := seen.size() == puzzle.level_count()
	for idx in seen.keys():
		if int(seen[idx]) != 1:
			once = false
	_assert_cond(
		names == ["Basics", "Entanglement", "Interference", "Noise"]
		and order == [0, 1, 4, 2, 5, 6, 3, 7, 8, 9, 10, 11],
		"chapters() names and play order match the campaign",
		"names=%s order=%s" % [str(names), str(order)]
	)
	_assert_cond(
		once and ids_match and chapter_field_ok,
		"chapters() lists every level once; ids and level_info.chapter agree",
		"once=%s ids_match=%s chapter_field_ok=%s" % [str(once), str(ids_match), str(chapter_field_ok)]
	)

	var noisy: Array = []
	var noise_ok := true
	for i in range(puzzle.level_count()):
		puzzle.load_level(i)
		var noise: Dictionary = puzzle.level_info().get("noise", {"missing": true})
		if noise.has("missing"):
			noise_ok = false
		elif not noise.is_empty():
			noisy.append(i)
			if absf(float(noise.get("one_qubit", -1.0)) - 0.1) > PROB_TOL or absf(float(noise.get("two_qubit", -1.0)) - 0.1) > PROB_TOL:
				noise_ok = false
	_assert_cond(
		noise_ok and noisy == [10, 11],
		"level_info.noise is {} on noiseless levels and {one_qubit: 0.1, two_qubit: 0.1} on levels 10, 11",
		"noise_ok=%s noisy=%s" % [str(noise_ok), str(noisy)]
	)


func _check_noisy_losers() -> void:
	for spec in [[10, "fragile-bell", FRAGILE_BELL_LOSER], [11, "fragile-ghz", FRAGILE_GHZ_LOSER]]:
		var puzzle := QCorePuzzle.new()
		puzzle.load_level(int(spec[0]))
		var err: String = _place_moves(puzzle, spec[2])
		var eval: Dictionary = puzzle.evaluate()
		var tolerance: float = float(puzzle.level_info().get("tolerance", 0.0))
		_assert_cond(
			err.is_empty() and not eval.has("error") and not bool(eval.get("solved", true))
			and float(eval.get("distance", 0.0)) > tolerance,
			"%s: the longer circuit that is right without noise does not solve it" % spec[1],
			"err=%s eval=%s tolerance=%s" % [err, str(eval), str(tolerance)]
		)


func _check_noisy_measure() -> void:
	var puzzle := QCorePuzzle.new()
	puzzle.load_level(10)
	var err: String = _place_moves(puzzle, BELL_MOVES)
	var first: int = puzzle.measure(42)
	var second: int = puzzle.measure(42)
	_assert_cond(
		err.is_empty() and first >= 0 and first == second,
		"fragile-bell: noisy measure deterministic with same seed (42)",
		"err=%s first=%d second=%d" % [err, first, second]
	)
	# A noiseless Bell pair never gives 01 or 10; under the level's noise some seed does.
	var odd: int = 0
	for s in range(200):
		var outcome: int = puzzle.measure(s)
		if outcome == 1 or outcome == 2:
			odd += 1
	_assert_cond(
		odd > 0,
		"fragile-bell: noisy measure samples the level's density matrix (01 or 10 on some of 200 seeds)",
		"no 01 or 10 outcome on 200 seeds"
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
	var noise_hidden_on_bell: bool = not instance.get("_noise_label").visible

	# A noisy level shows the noise line and the fidelity floor; H and CX at 10 % each
	# leave at least 0.9 * 0.9 = 81 %.
	instance.call("_on_level_selected", 10)
	instance.call("_on_gate_selected", "H")
	instance.call("_on_slot_pressed", 0, 0)
	instance.call("_on_gate_selected", "CX")
	instance.call("_on_slot_pressed", 1, 0)
	instance.call("_on_slot_pressed", 1, 1)
	var noise_label: Label = instance.get("_noise_label")
	var noise_text: String = noise_label.text
	var fidelity_text: String = str(instance.get("_fidelity_label").text)
	var noisy_eval_text: String = str(instance.get("_eval_label").text)
	var noisy_ui: bool = (
		noise_label.visible
		and noise_text.contains("10%")
		and fidelity_text.contains("at least 81%")
		and noisy_eval_text.begins_with("SOLVED")
	)
	var level_btn: Button = instance.get("_level_buttons")[10]
	var selected_ui: bool = level_btn.button_pressed
	await process_frame

	instance.queue_free()
	await process_frame
	_assert_cond(
		in_tree and solved_ui,
		"load and run scenes/main.tscn headless (frame + UI handlers)",
		"in_tree=%s eval_text=%s" % [str(in_tree), eval_text]
	)
	_assert_cond(
		noise_hidden_on_bell and noisy_ui and selected_ui,
		"scene: noise line hidden on Bell, shown on fragile-bell with the 81% fidelity floor",
		"hidden_on_bell=%s noise=%s fidelity=%s eval=%s selected=%s" % [
			str(noise_hidden_on_bell), noise_text, fidelity_text, noisy_eval_text, str(selected_ui)
		]
	)
	_scene_check_finished = true
