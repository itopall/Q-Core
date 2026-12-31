## Shows a QCoreSession while the game runs, for testing and tuning: each qubit's odds of 1,
## its wave (how its two ways stand to each other), how tied it is to all the others, and for
## every pair how entangled and how correlated the two are.
##
## Reading never draws a random number and never collapses the state, so the panel changes
## nothing in the game, and outcomes stay the same with or without it.
##
##     var panel := QCoreSessionPanel.new()
##     add_child(panel)  # On a CanvasLayer in a 3D scene.
##     panel.watch(session, PackedStringArray(["guard", "door", "alarm"]))
##
## It sits in the top right corner (`corner`), F3 shows and hides it, and `compact` makes it
## smaller. Each refresh reads every pair, so the pair grid is left out above
## `max_pair_qubits` qubits.
class_name QCoreSessionPanel
extends PanelContainer

## Where the panel keeps itself on the screen. `FREE` leaves `position` to you.
enum Corner { TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT, FREE }

## Seconds between two readings of the session.
@export var refresh_seconds := 0.1
## The key that shows and hides the panel. `KEY_NONE` turns the key off.
@export var toggle_key: Key = KEY_F3
## Above this many qubits the pair grid is left out, since it reads every pair.
@export var max_pair_qubits := 10
## The corner the panel keeps to, `margin` pixels from the edges.
@export var corner := Corner.TOP_RIGHT:
	set(value):
		corner = value
		_place()
@export var margin := 16.0:
	set(value):
		margin = value
		_place()
## About three quarters of the size, for a busy screen.
@export var compact := false:
	set(value):
		compact = value
		refresh()

const BACKGROUND := Color(0.055, 0.063, 0.09, 0.84)
const EDGE := Color(1, 1, 1, 0.07)
const TEXT := Color(0.9, 0.92, 0.95)
const MUTED := Color(0.56, 0.6, 0.68)
const TRACK := Color(1, 1, 1, 0.07)
const ODDS := Color(0.29, 0.8, 0.72)
const LINK := Color(0.67, 0.52, 1.0)
const AGREE := Color(1.0, 0.66, 0.3)
const DIFFER := Color(0.37, 0.64, 1.0)
const MIXED := Color(1.0, 0.76, 0.32)

var session: QCoreSession
var names := PackedStringArray()

var _canvas: _Canvas
var _box := StyleBoxFlat.new()
var _since := 0.0
var _odds := PackedFloat64Array()
var _waves: Array[Vector2] = []
var _rest := PackedFloat64Array()
var _links := {}
var _agreement := {}


func _init() -> void:
	var style := StyleBoxFlat.new()
	style.bg_color = BACKGROUND
	style.border_color = EDGE
	style.set_border_width_all(1)
	style.set_corner_radius_all(10)
	style.set_content_margin_all(12)
	style.shadow_color = Color(0, 0, 0, 0.35)
	style.shadow_size = 8
	add_theme_stylebox_override("panel", style)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	_box.anti_aliasing = true
	_canvas = _Canvas.new()
	_canvas.panel = self
	add_child(_canvas)


func _ready() -> void:
	get_viewport().size_changed.connect(_place)
	resized.connect(_place)
	_place()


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
	if _canvas != null:
		_canvas.custom_minimum_size = _measure()
		_canvas.queue_redraw()
		reset_size()
		_place()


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


func _place() -> void:
	if corner == Corner.FREE or not is_inside_tree():
		return
	var screen := get_viewport_rect().size
	var x := margin if corner in [Corner.TOP_LEFT, Corner.BOTTOM_LEFT] else screen.x - size.x - margin
	var y := margin if corner in [Corner.TOP_LEFT, Corner.TOP_RIGHT] else screen.y - size.y - margin
	position = Vector2(x, y)


# Sizes, scaled down when `compact`.
func _s(value: float) -> float:
	return value * (0.76 if compact else 1.0)


func _font_size(value: int) -> int:
	return maxi(9, roundi(_s(value)))


func _label(q: int) -> String:
	return names[q] if q < names.size() and names[q] != "" else "q%d" % q


func _shows_pairs() -> bool:
	return _odds.size() >= 2 and _odds.size() <= max_pair_qubits


# The columns of a qubit row, left to right.
func _columns() -> Dictionary:
	var bar := _s(92)
	var x_bar := _s(84)
	var x_percent := x_bar + bar + _s(8)
	var x_dial := x_percent + _s(40)
	var x_rest := x_dial + _s(18) + _s(16)
	return {"bar": bar, "x_bar": x_bar, "x_percent": x_percent, "x_dial": x_dial, "x_rest": x_rest, "rest": _s(54)}


func _head() -> float:
	return _s(44)


func _row() -> float:
	return _s(22)


func _cell() -> float:
	return _s(20)


func _grid_origin() -> Vector2:
	return Vector2(_s(84), _head() + _row() * _odds.size() + _s(36))


func _measure() -> Vector2:
	var columns := _columns()
	var width: float = columns["x_rest"] + columns["rest"]
	var height := _head() + _row() * _odds.size()
	if _odds.is_empty():
		height = _s(24)
	if _shows_pairs():
		width = maxf(width, _grid_origin().x + _cell() * _odds.size())
		height = _grid_origin().y + _cell() * _odds.size() + _s(18)
		width = maxf(width, _legend_width())
	return Vector2(maxf(width, _s(250)), height)


const LEGEND := [["entangled", LINK], ["agree", AGREE], ["differ", DIFFER]]
const LEGEND_NOTE := "above / below the diagonal"


func _legend_width() -> float:
	var font := ThemeDB.fallback_font
	var tiny := _font_size(9)
	var width := 0.0
	for entry in LEGEND:
		width += _s(13) + font.get_string_size(entry[0], HORIZONTAL_ALIGNMENT_LEFT, -1, tiny).x + _s(14)
	return width + font.get_string_size(LEGEND_NOTE, HORIZONTAL_ALIGNMENT_LEFT, -1, tiny).x


func _round(c: Control, rect: Rect2, color: Color, radius: float) -> void:
	if rect.size.x <= 0.5 or rect.size.y <= 0.5 or color.a <= 0.0:
		return
	_box.bg_color = color
	_box.set_corner_radius_all(int(minf(radius, minf(rect.size.x, rect.size.y) * 0.5)))
	_box.draw(c.get_canvas_item(), rect)


func _draw_on(c: Control) -> void:
	var font := ThemeDB.fallback_font
	var small := _font_size(11)
	var normal := _font_size(13)
	# Header: a dot that says pure or mixed, the class and the size.
	var detail := "none"
	if session != null:
		var n := session.num_qubits()
		detail = "%d qubit%s · %s" % [n, "" if n == 1 else "s", "mixed" if session.is_mixed() else "pure"]
	var dot := MIXED if session != null and session.is_mixed() else ODDS
	c.draw_circle(Vector2(_s(5), _s(10)), _s(4), dot)
	c.draw_string(font, Vector2(_s(16), _s(15)), "QCoreSession", HORIZONTAL_ALIGNMENT_LEFT, -1, _font_size(14), TEXT)
	var width := c.size.x
	c.draw_string(font, Vector2(0, _s(15)), detail, HORIZONTAL_ALIGNMENT_RIGHT, width, small, MUTED)
	if _odds.is_empty():
		return
	c.draw_line(Vector2(0, _s(25)), Vector2(width, _s(25)), EDGE, 1.0)
	var columns := _columns()
	var head := _s(39)
	c.draw_string(font, Vector2(columns["x_bar"], head), "ODDS OF 1", HORIZONTAL_ALIGNMENT_LEFT, -1, _font_size(9), MUTED)
	c.draw_string(font, Vector2(columns["x_dial"] - _s(5), head), "WAVE", HORIZONTAL_ALIGNMENT_LEFT, -1, _font_size(9), MUTED)
	c.draw_string(font, Vector2(columns["x_rest"], head), "TIED", HORIZONTAL_ALIGNMENT_LEFT, -1, _font_size(9), MUTED)
	for q in _odds.size():
		var top := _head() + _row() * q
		var mid := top + _row() * 0.5
		var baseline := mid + normal * 0.36
		c.draw_string(font, Vector2(0, baseline), _label(q), HORIZONTAL_ALIGNMENT_LEFT, columns["x_bar"] - _s(8), normal, TEXT)
		var bar := Rect2(columns["x_bar"], mid - _s(4), columns["bar"], _s(8))
		_round(c, bar, TRACK, _s(4))
		_round(c, Rect2(bar.position, Vector2(bar.size.x * clampf(_odds[q], 0, 1), bar.size.y)), ODDS, _s(4))
		c.draw_string(font, Vector2(columns["x_percent"], baseline), "%d%%" % roundi(_odds[q] * 100), HORIZONTAL_ALIGNMENT_RIGHT, _s(32), _font_size(12), TEXT)
		_draw_dial(c, Vector2(columns["x_dial"] + _s(9), mid), _waves[q])
		if is_nan(_rest[q]):
			c.draw_string(font, Vector2(columns["x_rest"], baseline), "n/a", HORIZONTAL_ALIGNMENT_LEFT, -1, small, MUTED)
		else:
			var rest := Rect2(columns["x_rest"], mid - _s(3), columns["rest"], _s(6))
			_round(c, rest, TRACK, _s(3))
			_round(c, Rect2(rest.position, Vector2(rest.size.x * clampf(_rest[q], 0, 1), rest.size.y)), LINK, _s(3))
	if _shows_pairs():
		_draw_pairs(c, font)


func _draw_dial(c: Control, center: Vector2, wave: Vector2) -> void:
	var radius := _s(8)
	c.draw_circle(center, radius, TRACK)
	c.draw_arc(center, radius, 0, TAU, 32, Color(MUTED, 0.6), 1.0, true)
	if is_nan(wave.x):
		return
	# Up is 0: the two ways add up. The hand turns clockwise with the phase of the 1 way, and
	# its length is how strongly the ways interfere.
	var angle := atan2(wave.y, wave.x)
	var length := clampf(wave.length(), 0, 1)
	var tip := center + Vector2(sin(angle), -cos(angle)) * (radius - _s(1.5)) * length
	if length > 0.02:
		c.draw_line(center, tip, ODDS, _s(2.2), true)
		c.draw_circle(tip, _s(1.6), ODDS)
	c.draw_circle(center, _s(1.4), TEXT)


func _draw_pairs(c: Control, font: Font) -> void:
	var n := _odds.size()
	var origin := _grid_origin()
	var cell := _cell()
	var small := _font_size(11)
	var tiny := _font_size(9)
	c.draw_line(Vector2(0, origin.y - _s(30)), Vector2(c.size.x, origin.y - _s(30)), EDGE, 1.0)
	c.draw_string(font, Vector2(0, origin.y - _s(9)), "PAIRS", HORIZONTAL_ALIGNMENT_LEFT, -1, tiny, MUTED)
	for q in n:
		c.draw_string(font, Vector2(origin.x + cell * q, origin.y - _s(6)), str(q), HORIZONTAL_ALIGNMENT_CENTER, cell - _s(3), tiny, MUTED)
		var baseline := origin.y + cell * q + cell * 0.5 + small * 0.36
		c.draw_string(font, Vector2(0, baseline), _label(q), HORIZONTAL_ALIGNMENT_LEFT, origin.x - _s(26), small, TEXT)
		c.draw_string(font, Vector2(origin.x - _s(22), baseline), str(q), HORIZONTAL_ALIGNMENT_RIGHT, _s(14), tiny, MUTED)
	for row in n:
		for column in n:
			var rect := Rect2(origin + Vector2(cell * column, cell * row), Vector2(cell - _s(3), cell - _s(3)))
			_round(c, rect, TRACK, _s(4))
			if row == column:
				continue
			var pair := Vector2i(mini(row, column), maxi(row, column))
			if column > row:
				_round(c, rect, Color(LINK, clampf(_links[pair], 0, 1)), _s(4))
			else:
				var value: float = _agreement[pair]
				_round(c, rect, Color(AGREE if value > 0 else DIFFER, clampf(absf(value), 0, 1)), _s(4))
	var y := origin.y + cell * n + _s(14)
	var x := 0.0
	for entry in LEGEND:
		_round(c, Rect2(x, y - _s(8), _s(9), _s(9)), entry[1], _s(2))
		c.draw_string(font, Vector2(x + _s(13), y), entry[0], HORIZONTAL_ALIGNMENT_LEFT, -1, tiny, MUTED)
		x += _s(13) + font.get_string_size(entry[0], HORIZONTAL_ALIGNMENT_LEFT, -1, tiny).x + _s(14)
	c.draw_string(font, Vector2(x, y), LEGEND_NOTE, HORIZONTAL_ALIGNMENT_LEFT, -1, tiny, MUTED)


func _tooltip_at(at: Vector2) -> String:
	if not _shows_pairs():
		return ""
	var cell := ((at - _grid_origin()) / _cell()).floor()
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

	func _draw() -> void:
		panel._draw_on(self)

	func _get_tooltip(at_position: Vector2) -> String:
		return panel._tooltip_at(at_position)
