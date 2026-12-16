extends RefCounted

# The state of one run (docs/dungeon.md D1–D3): the director, the current floor and
# its map, the player and the turn counter, plus the list of player inputs.
#
# A run is a pure function of its seed and its input list: `RunState.create(seed)`
# followed by the same `apply_input` calls always reaches the same state. Nothing
# here reads the clock, the frame time or an unseeded random number.
#
# Inputs, one per turn, as text tokens:
#   m:N | m:E | m:S | m:W   move one tile
#   a:N | a:E | a:S | a:W   attack the neighbouring tile
#   w                       wait

const DungeonMap = preload("res://scripts/game/dungeon_map.gd")
const SELF_PATH: String = "res://scripts/game/run_state.gd"

const PLAYER_MAX_HP: int = 10
const PLAYER_ATTACK: int = 1

const DIRECTIONS: Dictionary = {
	"N": Vector2i.UP,
	"E": Vector2i.RIGHT,
	"S": Vector2i.DOWN,
	"W": Vector2i.LEFT,
}

var director: QCoreDirector
var run_seed: int = 0
var floor_number: int = 1
var map: DungeonMap
var player_pos: Vector2i = Vector2i.ZERO
var player_hp: int = PLAYER_MAX_HP
var player_attack: int = PLAYER_ATTACK
var turn: int = 0
# Accepted input tokens, in order.
var inputs: PackedStringArray = PackedStringArray()
# One line per game event: "t<turn> <event>".
var event_log: PackedStringArray = PackedStringArray()


# Returns a new run for `seed_value`, or null if the director cannot be created.
static func create(seed_value: int):
	var dir := QCoreDirector.create(seed_value)
	if dir == null:
		push_error("RunState.create: QCoreDirector.create(%d) returned null" % seed_value)
		return null
	var state = (load(SELF_PATH) as GDScript).new()
	state.director = dir
	state.run_seed = dir.run_seed()
	state._enter_floor(1)
	return state


# The map seed of floor `f`, derived from the run seed through the director.
func map_seed(f: int) -> int:
	return director.stream_seed("map:f%d" % f)


# Builds the map of floor `f` without changing the run (for checks and previews).
func build_map(f: int) -> DungeonMap:
	var m := DungeonMap.new()
	m.generate(map_seed(f))
	return m


func move(dir: String) -> Array[String]:
	return apply_input("m:" + dir)


func attack(dir: String) -> Array[String]:
	return apply_input("a:" + dir)


func wait() -> Array[String]:
	return apply_input("w")


# Applies one input token and returns the events of that turn. An unknown token
# returns ["error:<token>"] and changes nothing (it is not recorded).
func apply_input(token: String) -> Array[String]:
	var events: Array[String] = []
	var kind: String = token.get_slice(":", 0)
	var arg: String = token.get_slice(":", 1) if token.contains(":") else ""
	match kind:
		"m":
			if not DIRECTIONS.has(arg):
				return ["error:" + token]
			var target: Vector2i = player_pos + DIRECTIONS[arg]
			if map.is_walkable(target):
				player_pos = target
				events.append("move:%d,%d" % [target.x, target.y])
				if map.tile(target) == DungeonMap.STAIRS:
					events.append("stairs")
			else:
				events.append("bump")
		"a":
			if not DIRECTIONS.has(arg):
				return ["error:" + token]
			# No enemies before slice 3: an attack always hits nothing.
			events.append("attack:none")
		"w":
			if token != "w":
				return ["error:" + token]
			events.append("wait")
		_:
			return ["error:" + token]

	turn += 1
	inputs.append(token)
	for e in events:
		event_log.append("t%d %s" % [turn, e])
	return events


# Applies every token of an input list (one per line or separated by spaces).
# Returns false at the first unknown token.
func apply_inputs(text: String) -> bool:
	for token in text.replace("\n", " ").split(" ", false):
		var events: Array[String] = apply_input(token)
		if events.size() == 1 and events[0].begins_with("error:"):
			return false
	return true


func inputs_text() -> String:
	return " ".join(inputs)


func event_log_text() -> String:
	return "\n".join(event_log)


func _enter_floor(f: int) -> void:
	floor_number = f
	map = build_map(f)
	player_pos = map.start
	event_log.append("t%d floor:%d" % [turn, f])
