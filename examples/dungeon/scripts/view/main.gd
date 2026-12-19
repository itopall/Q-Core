extends Node2D

# The view of a run (docs/dungeon.md D1, D5). It draws the state of
# scripts/game/run_state.gd, maps the keyboard to run inputs and holds no rule.
#
# Keys: arrows or WASD move (moving into an enemy attacks it); Shift+direction
# attacks; Space waits; P drinks a potion; F3 shows enemy intents (hover an enemy
# for its intent distribution); F4 shows the floor's world factors; F8 saves the run
# file; F9 checks the run (director replay and full-run replay); F10 tampers with a
# copy of the run and shows where the check rejects it; Enter opens the new-run
# screen once the run is over (the run file is saved then too).

const RunState = preload("res://scripts/game/run_state.gd")
const DungeonMap = preload("res://scripts/game/dungeon_map.gd")
const RunFile = preload("res://scripts/game/run_file.gd")

const TILE: int = 20
const ORIGIN: Vector2 = Vector2(10, 70)
const PANEL_X: float = 820.0
const MESSAGE_LINES: int = 12
const INTENT_NAMES: Array[String] = ["Patrol", "Chase", "Flee", "Ambush"]
const KEY_DIRS: Dictionary = {
	KEY_UP: "N", KEY_W: "N",
	KEY_RIGHT: "E", KEY_D: "E",
	KEY_DOWN: "S", KEY_S: "S",
	KEY_LEFT: "W", KEY_A: "W",
}
const ENEMY_COLORS: Dictionary = {
	"rat": Color(0.7, 0.7, 0.55),
	"guard": Color(0.85, 0.35, 0.3),
	"brute": Color(0.7, 0.2, 0.6),
}
const ITEM_COLORS: Dictionary = {
	"potion": Color(0.9, 0.2, 0.3),
	"gold": Color(1.0, 0.85, 0.2),
	"shield": Color(0.6, 0.7, 0.8),
	"whetstone": Color(0.5, 0.9, 0.6),
}

var state = null
var show_intents: bool = false
var show_world: bool = false
var _messages: PackedStringArray = PackedStringArray()

var _title: Label
var _stats: GridContainer
var _panel: Label
var _log: Label
var _start: PanelContainer
var _seed_edit: LineEdit
var _start_note: Label


func _ready() -> void:
	RenderingServer.set_default_clear_color(Color(0.05, 0.05, 0.06))
	_title = Label.new()
	_title.position = Vector2(ORIGIN.x, 20)
	_title.add_theme_font_size_override("font_size", 22)
	add_child(_title)

	# Side panel: a two-column stat table, the overlay state and world factors, then
	# the message log, stacked so nothing overlaps whatever their length.
	var side := VBoxContainer.new()
	side.position = Vector2(PANEL_X, ORIGIN.y)
	side.custom_minimum_size = Vector2(170, 0)
	side.add_theme_constant_override("separation", 14)
	add_child(side)
	_stats = GridContainer.new()
	_stats.columns = 2
	_stats.add_theme_constant_override("h_separation", 16)
	side.add_child(_stats)
	_panel = Label.new()
	_panel.add_theme_font_size_override("font_size", 13)
	_panel.add_theme_color_override("font_color", Color(0.75, 0.78, 0.82))
	side.add_child(_panel)
	_log = Label.new()
	_log.custom_minimum_size = Vector2(170, 0)
	_log.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_log.add_theme_font_size_override("font_size", 12)
	_log.add_theme_color_override("font_color", Color(0.85, 0.85, 0.8))
	side.add_child(_log)

	_build_start_screen()
	_show_start_screen("")


func _build_start_screen() -> void:
	var layer := CanvasLayer.new()
	add_child(layer)
	_start = PanelContainer.new()
	_start.position = Vector2(300, 190)
	_start.custom_minimum_size = Vector2(400, 0)
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.13, 0.13, 0.15)
	style.border_color = Color(0.85, 0.75, 0.2)
	style.set_border_width_all(1)
	style.set_corner_radius_all(4)
	style.set_content_margin_all(24)
	_start.add_theme_stylebox_override("panel", style)
	layer.add_child(_start)
	var box := VBoxContainer.new()
	box.add_theme_constant_override("separation", 12)
	_start.add_child(box)
	var heading := Label.new()
	heading.text = "Q-Core dungeon"
	heading.add_theme_font_size_override("font_size", 24)
	box.add_child(heading)
	_start_note = Label.new()
	box.add_child(_start_note)
	var help := Label.new()
	help.text = "Reach the stairs of floor 3. Type a seed to replay a run, or leave it empty."
	help.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	box.add_child(help)
	_seed_edit = LineEdit.new()
	_seed_edit.placeholder_text = "seed (empty: random)"
	_seed_edit.text_submitted.connect(func(_t): _on_start_pressed())
	box.add_child(_seed_edit)
	var start_button := Button.new()
	start_button.text = "Start"
	start_button.pressed.connect(_on_start_pressed)
	box.add_child(start_button)


func _show_start_screen(note: String) -> void:
	_start_note.text = note
	_start_note.visible = note != ""
	_start.visible = true
	_seed_edit.text = ""
	_seed_edit.grab_focus.call_deferred()


func _on_start_pressed() -> void:
	var text: String = _seed_edit.text.strip_edges()
	if text != "" and not text.is_valid_int():
		_start_note.text = "The seed must be a whole number."
		_start_note.visible = true
		return
	new_run(text.to_int() if text != "" else int(Time.get_unix_time_from_system()))


func new_run(seed_value: int) -> void:
	state = RunState.create(seed_value)
	_messages = PackedStringArray()
	_start.visible = false
	if state == null:
		_title.text = "QCoreDirector unavailable: build bindings/godot first"
		return
	_add_messages(["You enter the dungeon (seed %d)." % state.run_seed])
	_refresh()


func _unhandled_key_input(event: InputEvent) -> void:
	var key := event as InputEventKey
	if key == null or not key.pressed or key.echo or _start.visible:
		return
	match key.keycode:
		KEY_F3:
			show_intents = not show_intents
			_refresh()
			return
		KEY_F4:
			show_world = not show_world
			_refresh()
			return
	if state == null:
		return
	match key.keycode:
		KEY_F8:
			var path: String = RunFile.save(state)
			_add_messages(["Run saved: %s" % ProjectSettings.globalize_path(path)] if path != "" else ["Saving failed."])
			_refresh()
			return
		KEY_F9:
			_add_messages([_check_message(RunFile.verify(RunFile.to_text(state)))])
			_refresh()
			return
		KEY_F10:
			var tampered: Dictionary = RunFile.tamper(RunFile.to_text(state))
			if tampered.has("error"):
				_add_messages(["Tamper demo: " + str(tampered["error"])])
			else:
				var res: Dictionary = RunFile.verify(tampered["text"])
				_add_messages([
					"Tamper demo: changed line %d." % tampered["line"],
					_check_message(res),
				])
			_refresh()
			return
	if state.outcome != "":
		if key.keycode == KEY_ENTER:
			RunFile.save(state)
			_show_start_screen("Last run: %s on floor %d after %d turns (seed %d)." % [
				"escaped" if state.outcome == "won" else "died",
				state.floor_number, state.turn, state.run_seed
			])
		return
	var events: Array[String] = []
	if KEY_DIRS.has(key.keycode):
		var dir: String = KEY_DIRS[key.keycode]
		events = state.attack(dir) if key.shift_pressed else state.move(dir)
	elif key.keycode == KEY_SPACE:
		events = state.wait()
	elif key.keycode == KEY_P:
		events = state.apply_input("p")
		if events == ["error:p"]:
			events = []
			_add_messages(["You have no potion."])
	else:
		return
	_add_messages(_describe(events))
	_refresh()


func _process(_delta: float) -> void:
	# Hovering an enemy with F3 on shows its distribution; redraw as the mouse moves.
	if show_intents and state != null:
		queue_redraw()


# Turns run events into short messages for the side panel.
func _describe(events: Array[String]) -> PackedStringArray:
	var out: PackedStringArray = PackedStringArray()
	for ev in events:
		var parts: PackedStringArray = ev.split(":")
		match parts[0]:
			"bump":
				out.append("You bump into a wall.")
			"hit":
				out.append("You hit the %s for %s." % [_enemy_name(parts[1]), parts[2]])
			"kill":
				out.append("The %s dies." % _enemy_name(parts[1]))
			"drop":
				out.append("It drops a %s." % parts[2])
			"chest":
				out.append("You open a chest: %s." % parts[2])
			"gain":
				pass
			"potion":
				out.append("You drink a potion (HP %s)." % parts[1])
			"trap":
				out.append("Spikes! You take damage.")
			"block":
				out.append("Your shield blocks the blow.")
			"stairs":
				out.append("You go down the stairs.")
			"heal":
				out.append("You catch your breath (HP %s)." % parts[1])
			"won":
				out.append("You escape the dungeon!")
			"player_dead":
				out.append("You die.")
			_:
				if parts.size() >= 3 and parts[1] == "attack":
					out.append("The %s hits you for %s." % [_enemy_name(parts[0]), parts[2]])
	return out


func _check_message(res: Dictionary) -> String:
	if res.has("error"):
		return "Replay REJECTED at line %d: %s" % [int(res.get("line", 0)), str(res["error"])]
	var text: String = "Replay OK: %d lines, %d decisions, %d turns." % [
		int(res["lines"]), int(res["decisions"]), int(res["turns"])
	]
	if res.has("warning"):
		text += " (" + str(res["warning"]) + ")"
	return text


func _enemy_name(tag: String) -> String:
	var i: int = tag.trim_prefix("e").to_int()
	if state != null and i >= 0 and i < state.enemies.size():
		return state.enemies[i].kind
	return "enemy"


func _add_messages(lines) -> void:
	for line in lines:
		_messages.append(line)
	while _messages.size() > MESSAGE_LINES:
		_messages.remove_at(0)


func _refresh() -> void:
	if state == null:
		return
	var over: String = ""
	if state.outcome == "lost":
		over = "  -  YOU DIED (Enter)"
	elif state.outcome == "won":
		over = "  -  YOU ESCAPED! (Enter)"
	_title.text = "Floor %d of %d%s" % [state.floor_number, RunState.MAX_FLOORS, over]

	_set_stats([
		["HP", "%d / %d" % [state.player_hp, RunState.PLAYER_MAX_HP]],
		["Attack", str(state.player_attack)],
		["Potions", "%d  (P)" % state.potions],
		["Shields", str(state.shields)],
		["Gold", str(state.gold)],
		["Turn", str(state.turn)],
		["Seed", str(state.run_seed)],
	])
	var lines: PackedStringArray = PackedStringArray([
		"F3  intents: %s" % ("on" if show_intents else "off"),
		"F4  world: %s" % ("on" if show_world else "off"),
		"F8 save  F9 check  F10 tamper",
	])
	if state.world.get("storm", false):
		lines.append("")
		lines.append("Storm: enemies heed less of what they see")
	if show_world:
		lines.append("")
		lines.append("World:")
		for factor in RunState.WORLD_FACTORS:
			var n: String = factor["name"]
			lines.append("  %s: %s" % [n, "yes" if state.world.get(n, false) else "no"])
	_panel.text = "\n".join(lines)
	_log.text = "\n".join(_messages)
	queue_redraw()


func _set_stats(rows: Array) -> void:
	for child in _stats.get_children():
		child.queue_free()
	for row in rows:
		var name_label := Label.new()
		name_label.text = row[0]
		name_label.add_theme_color_override("font_color", Color(0.65, 0.68, 0.72))
		_stats.add_child(name_label)
		var value_label := Label.new()
		value_label.text = row[1]
		_stats.add_child(value_label)


func _draw() -> void:
	if state == null:
		return
	var m: DungeonMap = state.map
	draw_rect(Rect2(ORIGIN, Vector2(m.width, m.height) * TILE), Color(0.07, 0.07, 0.08))
	for y in range(m.height):
		for x in range(m.width):
			var color: Color
			match m.tile(Vector2i(x, y)):
				DungeonMap.FLOOR:
					color = Color(0.22, 0.22, 0.25)
				DungeonMap.STAIRS:
					color = Color(0.85, 0.75, 0.2)
				_:
					continue
			draw_rect(Rect2(_tile_pos(Vector2i(x, y)), Vector2(TILE - 1, TILE - 1)), color)
	for t in state.traps:
		var tp: Vector2 = _tile_pos(t)
		draw_line(tp + Vector2(4, 4), tp + Vector2(TILE - 5, TILE - 5), Color(0.6, 0.6, 0.6), 2.0)
		draw_line(tp + Vector2(TILE - 5, 4), tp + Vector2(4, TILE - 5), Color(0.6, 0.6, 0.6), 2.0)
	for ip in state.items:
		var item: String = state.items[ip]
		var pos: Vector2 = _tile_pos(ip)
		if item.begins_with("chest:"):
			# A chest: an outlined box with a lid line, unlike the filled enemy squares.
			var box := Rect2(pos + Vector2(3, 5), Vector2(TILE - 7, TILE - 10))
			draw_rect(box, Color(0.85, 0.6, 0.25), false, 2.0)
			draw_line(box.position + Vector2(0, 4), box.position + Vector2(box.size.x, 4), Color(0.85, 0.6, 0.25), 1.0)
		else:
			draw_circle(pos + Vector2(TILE, TILE) * 0.5, TILE * 0.25, ITEM_COLORS.get(item, Color.WHITE))
	var font: Font = ThemeDB.fallback_font
	for e in state.alive_enemies():
		var ep: Vector2 = _tile_pos(e.pos)
		draw_rect(Rect2(ep + Vector2(2, 2), Vector2(TILE - 5, TILE - 5)), ENEMY_COLORS.get(e.kind, Color.RED))
		draw_string(font, ep + Vector2(6, 15), e.glyph(), HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Color(0.05, 0.05, 0.06))
		if show_intents:
			draw_string(font, ep + Vector2(4, -2), e.intent.substr(0, 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 12)
	var p: Vector2 = _tile_pos(state.player_pos)
	draw_rect(Rect2(p + Vector2(3, 3), Vector2(TILE - 7, TILE - 7)), Color(0.3, 0.7, 1.0))
	if show_intents:
		_draw_hover_distribution(font)


# With F3 on, the enemy under the mouse shows its exact intent distribution
# (QCoreDirector.intent_distribution, which neither logs nor drains events).
func _draw_hover_distribution(font: Font) -> void:
	var cell: Vector2i = Vector2i(((get_local_mouse_position() - ORIGIN) / TILE).floor())
	var e = state.enemy_at(cell)
	if e == null:
		return
	var dist: PackedFloat64Array = state.director.intent_distribution(e.key)
	if dist.size() != 4:
		return
	var box := Rect2(_tile_pos(cell) + Vector2(TILE + 4, 0), Vector2(150, 70))
	draw_rect(box, Color(0, 0, 0, 0.85))
	draw_string(font, box.position + Vector2(4, 12), "%s  (%s)" % [e.kind, e.intent], HORIZONTAL_ALIGNMENT_LEFT, -1, 11)
	for i in range(4):
		var y: float = box.position.y + 18 + i * 12
		draw_string(font, Vector2(box.position.x + 4, y + 9), INTENT_NAMES[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 10)
		draw_rect(Rect2(box.position.x + 50, y + 1, 90.0 * dist[i], 8), Color(0.4, 0.8, 1.0))


func _tile_pos(t: Vector2i) -> Vector2:
	return ORIGIN + Vector2(t) * TILE
