extends Node2D

# Minimal view of the run (slices 2-3): draws the floor, enemies and the player and maps the
# keyboard to run inputs. It holds no rule; the full view, side panel and debug
# overlays come with slice 5 (docs/dungeon.md D5).
#
# Keys: arrows or WASD move; hold Shift to attack in that direction; Space waits.

const RunState = preload("res://scripts/game/run_state.gd")
const DungeonMap = preload("res://scripts/game/dungeon_map.gd")

const TILE: int = 20
const ORIGIN: Vector2 = Vector2(100, 40)
const KEY_DIRS: Dictionary = {
	KEY_UP: "N", KEY_W: "N",
	KEY_RIGHT: "E", KEY_D: "E",
	KEY_DOWN: "S", KEY_S: "S",
	KEY_LEFT: "W", KEY_A: "W",
}

const ENEMY_COLORS: Dictionary = {
	"rat": Color(0.65, 0.5, 0.35),
	"guard": Color(0.85, 0.35, 0.3),
	"brute": Color(0.7, 0.2, 0.6),
}

var state = null
var _status: Label
var _last_events: Array[String] = []


func _ready() -> void:
	_status = Label.new()
	_status.position = Vector2(ORIGIN.x, 8)
	add_child(_status)
	new_run(int(Time.get_unix_time_from_system()))


func new_run(seed_value: int) -> void:
	state = RunState.create(seed_value)
	_last_events = []
	_refresh()


func _unhandled_key_input(event: InputEvent) -> void:
	var key := event as InputEventKey
	if key == null or not key.pressed or key.echo or state == null:
		return
	if KEY_DIRS.has(key.keycode):
		var dir: String = KEY_DIRS[key.keycode]
		_last_events = state.attack(dir) if key.shift_pressed else state.move(dir)
	elif key.keycode == KEY_ENTER and state.outcome != "":
		new_run(int(Time.get_unix_time_from_system()))
		return
	elif key.keycode == KEY_SPACE:
		_last_events = state.wait()
	else:
		return
	_refresh()


func _refresh() -> void:
	if state == null:
		_status.text = "QCoreDirector unavailable: build bindings/godot first"
		return
	var over: String = "   YOU DIED (Enter: new run)" if state.outcome == "lost" else ""
	_status.text = "Seed %d   Floor %d   HP %d/%d   Turn %d%s\n%s" % [
		state.run_seed, state.floor_number, state.player_hp, RunState.PLAYER_MAX_HP,
		state.turn, over, ", ".join(_last_events)
	]
	queue_redraw()


func _draw() -> void:
	if state == null:
		return
	var m: DungeonMap = state.map
	for y in range(m.height):
		for x in range(m.width):
			var color: Color
			match m.tile(Vector2i(x, y)):
				DungeonMap.FLOOR:
					color = Color(0.22, 0.22, 0.25)
				DungeonMap.STAIRS:
					color = Color(0.85, 0.75, 0.2)
				_:
					color = Color(0.07, 0.07, 0.08)
			draw_rect(Rect2(ORIGIN + Vector2(x, y) * TILE, Vector2(TILE - 1, TILE - 1)), color)
	for e in state.alive_enemies():
		var ep: Vector2 = ORIGIN + Vector2(e.pos) * TILE
		draw_rect(Rect2(ep + Vector2(3, 3), Vector2(TILE - 7, TILE - 7)), ENEMY_COLORS.get(e.kind, Color.RED))
	var p: Vector2 = ORIGIN + Vector2(state.player_pos) * TILE
	draw_rect(Rect2(p + Vector2(3, 3), Vector2(TILE - 7, TILE - 7)), Color(0.3, 0.7, 1.0))
