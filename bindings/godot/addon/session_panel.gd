## Shows a QCoreSession while the game runs, for testing and tuning: each qubit's odds of 1,
## its wave (how its two ways stand to each other), how tied it is to all the others, and for
## every pair how entangled and how correlated the two are.
##
## Reading never draws a random number and never collapses the state, so the panel changes
## nothing in the game, and outcomes stay the same with or without it.
##
##     var panel := QCoreSessionPanel.new()
##     add_child(panel)
##     panel.watch(session, PackedStringArray(["guard", "door", "alarm"]))
##
## F3 shows and hides it. Each refresh reads every pair, so the pair grid is left out above
## `max_pair_qubits` qubits.
class_name QCoreSessionPanel
extends PanelContainer

## Seconds between two readings of the session.
@export var refresh_seconds := 0.1
## The key that shows and hides the panel. `KEY_NONE` turns the key off.
@export var toggle_key: Key = KEY_F3
## Above this many qubits the pair grid is left out, since it reads every pair.
@export var max_pair_qubits := 10

const ROW := 22.0
const NAME_WIDTH := 92.0
const BAR_WIDTH := 132.0
const DIAL := 18.0
const REST_WIDTH := 60.0
const CELL := 22.0
const GAP := 10.0
const FONT_SIZE := 13

const TEXT := Color(0.88, 0.9, 0.94)
const MUTED := Color(0.6, 0.64, 0.72)
const TRACK := Color(1, 1, 1, 0.08)
const ODDS := Color(0.32, 0.76, 0.7)
const LINK := Color(0.66, 0.5, 0.98)
const AGREE := Color(0.96, 0.64, 0.28)
const DIFFER := Color(0.38, 0.62, 0.98)

var session: QCoreSession
var names := PackedStringArray()

var _canvas: _Canvas
var _since := 0.0
var _odds := PackedFloat64Array()
var _waves: Array[Vector2] = []
var _rest := PackedFloat64Array()
var _links := {}
var _agreement := {}


func _init() -> void:
	var style := StyleBoxFlat.new()
	style.bg_color = Color(0.07, 0.08, 0.11, 0.9)
	style.set_corner_radius_all(6)
	style.set_content_margin_all(10)
	add_theme_stylebox_override("panel", style)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_canvas = _Canvas.new()
	_canvas.panel = self
	add_child(_canvas)


## Starts showing `watched`. `labels` names the qubits in order; qubits without a label are
## shown as q0, q1 and so on.
func watch(watched: QCoreSession, labels := PackedStringArray()) -> void:
	session = watched
	names = labels
	refresh()


## Stops showing a session.
func unwatch() -> void:
	session = null
	refresh()


## Reads the session now, without waiting for the next refresh.
func refresh() -> void:
	_odds = PackedFloat64Array()
	_waves = []
	_rest = PackedFloat64Array()
	_links = {}
	_agreement = {}
	if session != null:
		var n := session.num_qubits()
		var pure := not session.is_mixed()
		for q in n:
			_odds.append(session.probability(q))
			_waves.append(session.wave(PackedInt64Array([q])))
			_rest.append(session.entanglement_with_rest(q) if pure else NAN)
		if n <= max_pair_qubits:
			for a in n:
				for b in range(a + 1, n):
					_links[Vector2i(a, b)] = session.entanglement(a, b)
					_agreement[Vector2i(a, b)] = session.correlation(a, b)
	_canvas.custom_minimum_size = _canvas.measure()
	_canvas.queue_redraw()


## The values the panel shows, as last read: `odds`, `waves` and `rest` per qubit (`rest` is
## `NAN` on a mixed session), and `links` (entanglement) and `agreement` (correlation) per
## pair, keyed by `Vector2i(a, b)` with `a < b`.
func snapshot() -> Dictionary:
	return {
		"odds": _odds.duplicate(),
		"waves": _waves.duplicate(),
		"rest": _rest.duplicate(),
		"links": _links.duplicate(),
		"agreement": _agreement.duplicate(),
	}


func _process(delta: float) -> void:
	if session == null or not visible:
		return
	_since += delta
	if _since >= refresh_seconds:
		_since = 0.0
		refresh()


func _unhandled_key_input(event: InputEvent) -> void:
	var key := event as InputEventKey
	if key != null and key.pressed and not key.echo and toggle_key != KEY_NONE and key.keycode == toggle_key:
		visible = not visible
		get_viewport().set_input_as_handled()


func _label(q: int) -> String:
	return names[q] if q < names.size() and names[q] != "" else "q%d" % q


func _title() -> String:
	if session == null:
		return "QCoreSession: none"
	var n := session.num_qubits()
	return "QCoreSession · %d qubit%s · %s" % [n, "" if n == 1 else "s", "mixed" if session.is_mixed() else "pure"]


func _grid_origin() -> Vector2:
	return Vector2(NAME_WIDTH, ROW * (2 + _odds.size()) + GAP + ROW)


func _shows_pairs() -> bool:
	return _odds.size() >= 2 and _odds.size() <= max_pair_qubits


func _measure() -> Vector2:
	var width := NAME_WIDTH + BAR_WIDTH + GAP + DIAL + GAP * 2 + REST_WIDTH + 70.0
	var height := ROW * (2 + _odds.size())
	if _shows_pairs():
		width = maxf(width, NAME_WIDTH + CELL * _odds.size() + 4.0)
		height += GAP + ROW + CELL * _odds.size() + ROW
	return Vector2(width, height)


func _draw_on(c: Control) -> void:
	var font := ThemeDB.fallback_font
	c.draw_string(font, Vector2(0, ROW * 0.7), _title(), HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE, TEXT)
	if _odds.is_empty():
		return
	var x_bar := NAME_WIDTH
	var x_dial := x_bar + BAR_WIDTH + GAP
	var x_rest := x_dial + DIAL + GAP * 2
	var head := ROW * 1.7
	c.draw_string(font, Vector2(x_bar, head), "odds of 1", HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 2, MUTED)
	c.draw_string(font, Vector2(x_dial - 4, head), "wave", HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 2, MUTED)
	c.draw_string(font, Vector2(x_rest, head), "tied to the rest", HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 2, MUTED)
	for q in _odds.size():
		var top := ROW * (2 + q)
		var mid := top + ROW * 0.5
		c.draw_string(font, Vector2(0, mid + 5), _label(q), HORIZONTAL_ALIGNMENT_LEFT, NAME_WIDTH - 6, FONT_SIZE, TEXT)
		var bar := Rect2(x_bar, top + 5, BAR_WIDTH - 40, ROW - 10)
		c.draw_rect(bar, TRACK)
		c.draw_rect(Rect2(bar.position, Vector2(bar.size.x * clampf(_odds[q], 0, 1), bar.size.y)), ODDS)
		c.draw_string(font, Vector2(bar.end.x + 6, mid + 5), "%d%%" % roundi(_odds[q] * 100), HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 1, TEXT)
		_draw_dial(c, Vector2(x_dial + DIAL * 0.5, mid), _waves[q])
		var rest := Rect2(x_rest, top + 7, REST_WIDTH, ROW - 14)
		if is_nan(_rest[q]):
			c.draw_string(font, Vector2(x_rest, mid + 5), "n/a", HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 2, MUTED)
		else:
			c.draw_rect(rest, TRACK)
			c.draw_rect(Rect2(rest.position, Vector2(rest.size.x * clampf(_rest[q], 0, 1), rest.size.y)), LINK)
	if _shows_pairs():
		_draw_pairs(c, font)


func _draw_dial(c: Control, center: Vector2, wave: Vector2) -> void:
	var radius := DIAL * 0.5
	c.draw_arc(center, radius, 0, TAU, 24, MUTED, 1.0, true)
	if is_nan(wave.x):
		return
	# Up is 0: the two ways add up. The hand turns clockwise with the phase of the 1 way, and
	# its length is how strongly the ways interfere.
	var angle := atan2(wave.y, wave.x)
	var tip := center + Vector2(sin(angle), -cos(angle)) * radius * clampf(wave.length(), 0, 1)
	c.draw_line(center, tip, ODDS, 2.0, true)
	c.draw_circle(center, 1.5, TEXT)


func _draw_pairs(c: Control, font: Font) -> void:
	var n := _odds.size()
	var origin := _grid_origin()
	var top := origin.y - ROW * 0.35
	c.draw_string(font, Vector2(0, top), "pairs", HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 2, MUTED)
	for q in n:
		var column := Vector2(origin.x + CELL * q + CELL * 0.5 - 4, top)
		c.draw_string(font, column, str(q), HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 2, MUTED)
		c.draw_string(font, Vector2(0, origin.y + CELL * q + CELL * 0.5 + 5), "%d  %s" % [q, _label(q)], HORIZONTAL_ALIGNMENT_LEFT, NAME_WIDTH - 6, FONT_SIZE - 1, TEXT)
	for row in n:
		for column in n:
			var cell := Rect2(origin + Vector2(CELL * column, CELL * row), Vector2(CELL - 2, CELL - 2))
			c.draw_rect(cell, TRACK)
			if row == column:
				continue
			var pair := Vector2i(mini(row, column), maxi(row, column))
			if column > row:
				c.draw_rect(cell, LINK * Color(1, 1, 1, clampf(_links[pair], 0, 1)))
			else:
				var value: float = _agreement[pair]
				c.draw_rect(cell, (AGREE if value > 0 else DIFFER) * Color(1, 1, 1, clampf(absf(value), 0, 1)))
	var legend := origin.y + CELL * n + ROW * 0.7
	c.draw_string(font, Vector2(0, legend), "above: entangled · below: agree / differ", HORIZONTAL_ALIGNMENT_LEFT, -1, FONT_SIZE - 2, MUTED)


func _tooltip_at(at: Vector2) -> String:
	if not _shows_pairs():
		return ""
	var cell := ((at - _grid_origin()) / CELL).floor()
	var row := int(cell.y)
	var column := int(cell.x)
	var n := _odds.size()
	if row < 0 or column < 0 or row >= n or column >= n or row == column:
		return ""
	var pair := Vector2i(mini(row, column), maxi(row, column))
	return "%s and %s\nentangled %.2f\ncorrelation %+.2f" % [_label(pair.x), _label(pair.y), _links[pair], _agreement[pair]]


class _Canvas:
	extends Control

	# Untyped, so that the panel also loads from outside a project's res:// tree.
	var panel

	func _init() -> void:
		mouse_filter = Control.MOUSE_FILTER_PASS

	func measure() -> Vector2:
		return panel._measure()

	func _draw() -> void:
		panel._draw_on(self)

	func _get_tooltip(at_position: Vector2) -> String:
		return panel._tooltip_at(at_position)
