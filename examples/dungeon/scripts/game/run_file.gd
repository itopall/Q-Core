extends RefCounted

# The run file (docs/dungeon.md D6): a small hand-written text file that holds
# everything needed to rebuild and check a run. No new dependency.
#
#   dungeon-run 1
#   godot <Godot version string>
#   seed <run seed>
#   inputs <token token ...>        (or "inputs -" when there are none)
#   director
#   <the director log, verbatim, to the end of the file>
#
# Two checks read it:
#   - QCoreDirector.replay on the director log (the director's own replay and cheat
#     check: each decision is rebuilt from the seed and the logged events);
#   - the full-run replay: the inputs are re-played from the seed in a fresh
#     RunState and the rebuilt director log must equal the stored one, which also
#     catches changes outside the director (map, spawns, turn order).

const RunState = preload("res://scripts/game/run_state.gd")

const HEADER: String = "dungeon-run 1"
# Line number (1-based) of the first director-log line in a run file.
const DIRECTOR_FIRST_LINE: int = 6


static func godot_version() -> String:
	return str(Engine.get_version_info()["string"])


static func to_text(state) -> String:
	var tokens: String = state.inputs_text()
	return "\n".join([
		HEADER,
		"godot " + godot_version(),
		"seed %d" % state.run_seed,
		"inputs " + (tokens if tokens != "" else "-"),
		"director",
	]) + "\n" + state.director.log()


# Returns {seed, inputs, godot, director_log} or {error, line}.
static func parse(text: String) -> Dictionary:
	var lines: PackedStringArray = text.split("\n")
	if lines.size() < DIRECTOR_FIRST_LINE or lines[0] != HEADER:
		return {"error": "not a dungeon run file (expected '%s')" % HEADER, "line": 1}
	if not lines[1].begins_with("godot "):
		return {"error": "expected 'godot <version>'", "line": 2}
	if not lines[2].begins_with("seed ") or not lines[2].substr(5).is_valid_int():
		return {"error": "expected 'seed <integer>'", "line": 3}
	if not lines[3].begins_with("inputs "):
		return {"error": "expected 'inputs <tokens>'", "line": 4}
	if lines[4] != "director":
		return {"error": "expected 'director'", "line": 5}
	var inputs: String = lines[3].substr(7)
	var director_lines: PackedStringArray = lines.slice(DIRECTOR_FIRST_LINE - 1)
	return {
		"godot": lines[1].substr(6),
		"seed": lines[2].substr(5).to_int(),
		"inputs": "" if inputs == "-" else inputs,
		"director_log": "\n".join(director_lines),
	}


# Checks a run file. Returns {ok: true, lines, decisions, turns, outcome} or
# {error, line}, where `line` is a line of the run file. A different Godot version
# adds a "warning" (the map comes from Godot's generator; Q-Core's own version is
# checked by QCoreDirector.replay from the log header).
static func verify(text: String) -> Dictionary:
	var run: Dictionary = parse(text)
	if run.has("error"):
		return run
	var replay: Dictionary = QCoreDirector.replay(run["director_log"])
	if replay.has("error"):
		var line: int = int(replay.get("line", 0))
		return {
			"error": "director replay: " + str(replay["error"]),
			"line": line + DIRECTOR_FIRST_LINE - 1 if line > 0 else 0,
		}
	var state = RunState.create(int(run["seed"]))
	if state == null:
		return {"error": "QCoreDirector unavailable", "line": 0}
	if not state.apply_inputs(run["inputs"]):
		return {"error": "an input was rejected while re-playing", "line": 4}
	var rebuilt: PackedStringArray = state.director.log().split("\n")
	var stored: PackedStringArray = str(run["director_log"]).split("\n")
	for i in range(maxi(rebuilt.size(), stored.size())):
		var a: String = rebuilt[i] if i < rebuilt.size() else "<end>"
		var b: String = stored[i] if i < stored.size() else "<end>"
		if a != b:
			return {
				"error": "full-run replay differs: rebuilt '%s', stored '%s'" % [a, b],
				"line": i + DIRECTOR_FIRST_LINE,
			}
	var result: Dictionary = {
		"ok": true,
		"lines": int(replay["lines"]),
		"decisions": int(replay["decisions"]),
		"turns": state.turn,
		"outcome": state.outcome,
	}
	if run["godot"] != godot_version():
		result["warning"] = "written by Godot %s, checked with %s" % [run["godot"], godot_version()]
	return result


# The F10 demo: flips the intent of the first `decide` line (Patrol <-> Chase,
# Flee <-> Ambush). Returns {text, line} with the run-file line that was changed,
# or {error} when the run has no decide line yet.
static func tamper(text: String) -> Dictionary:
	var lines: PackedStringArray = text.split("\n")
	var swap: Dictionary = {"Patrol": "Chase", "Chase": "Patrol", "Flee": "Ambush", "Ambush": "Flee"}
	for i in range(DIRECTOR_FIRST_LINE - 1, lines.size()):
		var parts: PackedStringArray = lines[i].split(" ")
		if parts.size() == 4 and parts[0] == "decide" and swap.has(parts[3]):
			parts[3] = swap[parts[3]]
			lines[i] = " ".join(parts)
			return {"text": "\n".join(lines), "line": i + 1}
	return {"error": "no decide line to change yet"}


# Writes the run to user://runs/ and returns the path, or "" on failure.
static func save(state) -> String:
	DirAccess.make_dir_recursive_absolute("user://runs")
	var path: String = "user://runs/run-%d-t%d.txt" % [state.run_seed, state.turn]
	var f := FileAccess.open(path, FileAccess.WRITE)
	if f == null:
		push_error("RunFile.save: cannot write %s" % path)
		return ""
	f.store_string(to_text(state))
	f.close()
	return path


static func load_text(path: String) -> String:
	return FileAccess.get_file_as_string(path)
