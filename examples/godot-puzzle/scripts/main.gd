extends Control

# Q-Core Circuit Puzzle UI built programmatically on top of QCorePuzzle.
# Outcome bitstrings display the highest qubit first (matching Q-Core Counts).

const TWO_QUBIT_GATES: Array[String] = ["CX", "CZ"]


class ProbabilityChart extends Control:
	var _num_qubits: int = 1
	var _actual: PackedFloat64Array = PackedFloat64Array()
	var _target: PackedFloat64Array = PackedFloat64Array()

	func _init() -> void:
		custom_minimum_size = Vector2(420, 170)
		size_flags_horizontal = Control.SIZE_EXPAND_FILL
		size_flags_vertical = Control.SIZE_EXPAND_FILL

	func set_data(num_qubits: int, actual: PackedFloat64Array, target: PackedFloat64Array) -> void:
		_num_qubits = num_qubits
		_actual = actual
		_target = target
		queue_redraw()

	func _draw() -> void:
		var bg_rect := Rect2(Vector2.ZERO, size)
		draw_rect(bg_rect, Color(0.14, 0.16, 0.20))
		draw_rect(bg_rect, Color(0.28, 0.31, 0.38), false, 1.0)

		var font: Font = get_theme_default_font()
		var font_size: int = 13
		var count: int = _target.size()
		if count == 0:
			return

		var pad_x: float = 12.0
		var legend_h: float = 24.0
		var label_w: float = 64.0
		var value_w: float = 148.0
		var bar_x: float = pad_x + label_w
		var bar_w: float = maxf(40.0, size.x - bar_x - value_w - pad_x)

		# Legend row at top.
		var actual_color := Color(0.28, 0.72, 0.95)
		var target_color := Color(0.95, 0.72, 0.25)
		draw_rect(Rect2(pad_x, 8.0, 12.0, 10.0), actual_color)
		draw_rect(Rect2(pad_x + 92.0, 8.0, 12.0, 10.0), target_color)
		if font != null:
			draw_string(font, Vector2(pad_x + 18.0, 17.0), "Actual", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(0.88, 0.90, 0.94))
			draw_string(font, Vector2(pad_x + 110.0, 17.0), "Target", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(0.88, 0.90, 0.94))
			draw_string(font, Vector2(bar_x, 17.0), "0.0", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(0.65, 0.68, 0.74))
			draw_string(font, Vector2(bar_x + bar_w * 0.5 - 10.0, 17.0), "0.5", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(0.65, 0.68, 0.74))
			draw_string(font, Vector2(bar_x + bar_w - 18.0, 17.0), "1.0", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(0.65, 0.68, 0.74))

		var top_y: float = legend_h + 6.0
		var avail_h: float = maxf(40.0, size.y - top_y - 10.0)
		var row_h: float = avail_h / float(count)

		# Reference grid lines at 0.0, 0.5, 1.0.
		for tick in [0.0, 0.5, 1.0]:
			var gx: float = bar_x + bar_w * tick
			draw_line(Vector2(gx, top_y), Vector2(gx, top_y + avail_h), Color(0.24, 0.27, 0.33), 1.0)

		for idx in range(count):
			var y0: float = top_y + float(idx) * row_h
			var inner_h: float = maxf(10.0, row_h - 6.0)
			var half_h: float = maxf(4.0, (inner_h - 2.0) * 0.5)
			var p_actual: float = clampf(_actual[idx] if idx < _actual.size() else 0.0, 0.0, 1.0)
			var p_target: float = clampf(_target[idx], 0.0, 1.0)

			# Background track.
			draw_rect(Rect2(bar_x, y0 + 2.0, bar_w, inner_h), Color(0.18, 0.20, 0.25))
			# Actual bar (upper) and target bar (lower).
			draw_rect(Rect2(bar_x, y0 + 2.0, bar_w * p_actual, half_h), actual_color)
			draw_rect(Rect2(bar_x, y0 + 4.0 + half_h, bar_w * p_target, half_h), target_color)

			if font != null:
				var bits: String = _format_bitstring(idx, _num_qubits)
				var text_y: float = y0 + row_h * 0.5 + 4.0
				draw_string(font, Vector2(pad_x, text_y), "|%s>" % bits, HORIZONTAL_ALIGNMENT_LEFT, -1, font_size, Color(0.92, 0.94, 0.98))
				var readout := "A:%.3f T:%.3f" % [p_actual, p_target]
				draw_string(font, Vector2(bar_x + bar_w + 10.0, text_y), readout, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color(0.84, 0.87, 0.92))

	static func _format_bitstring(outcome: int, num_qubits: int) -> String:
		var bits := ""
		for q in range(num_qubits - 1, -1, -1):
			bits += "1" if ((outcome >> q) & 1) == 1 else "0"
		return bits


var _puzzle: QCorePuzzle
var _level_names: Array[String] = []
var _current_level: int = 0
var _level_info: Dictionary = {}
var _selected_gate: String = ""
var _pending_control: Vector2i = Vector2i(-1, -1)
var _slots: Array = []
var _gates_used: int = 0

var _summary_label: Label
var _level_list_box: VBoxContainer
var _level_buttons: Array[Button] = []
var _palette_box: GridContainer
var _palette_buttons: Dictionary = {}
var _gate_hint_label: Label
var _budget_label: Label
var _board_grid: GridContainer
var _slot_buttons: Dictionary = {}
var _error_label: Label
var _chart: ProbabilityChart
var _eval_label: Label
var _seed_input: LineEdit
var _measure_label: Label


func _ready() -> void:
	_puzzle = QCorePuzzle.new()
	_collect_level_names()
	_build_ui()
	_load_level(0)


func _collect_level_names() -> void:
	_level_names.clear()
	var count: int = _puzzle.level_count()
	for i in range(count):
		var res: Dictionary = _puzzle.load_level(i)
		if res.has("error"):
			_level_names.append("Level %d" % (i + 1))
		else:
			var info: Dictionary = _puzzle.level_info()
			_level_names.append("%d. %s" % [i + 1, str(info.get("name", "Level"))])


func _build_ui() -> void:
	var bg := ColorRect.new()
	bg.color = Color(0.10, 0.11, 0.14)
	bg.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	add_child(bg)

	var margin := MarginContainer.new()
	margin.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	margin.add_theme_constant_override("margin_left", 16)
	margin.add_theme_constant_override("margin_right", 16)
	margin.add_theme_constant_override("margin_top", 14)
	margin.add_theme_constant_override("margin_bottom", 14)
	add_child(margin)

	var root_vbox := VBoxContainer.new()
	root_vbox.add_theme_constant_override("separation", 12)
	margin.add_child(root_vbox)

	root_vbox.add_child(_build_header())

	var body := HBoxContainer.new()
	body.size_flags_vertical = Control.SIZE_EXPAND_FILL
	body.add_theme_constant_override("separation", 16)
	root_vbox.add_child(body)

	body.add_child(_build_sidebar())
	body.add_child(_build_workspace())


func _build_header() -> HBoxContainer:
	var header := HBoxContainer.new()
	header.add_theme_constant_override("separation", 12)

	var title := Label.new()
	title.text = "Q-Core Circuit Puzzle"
	title.add_theme_font_size_override("font_size", 20)
	header.add_child(title)

	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	header.add_child(spacer)

	_summary_label = Label.new()
	_summary_label.add_theme_color_override("font_color", Color(0.78, 0.82, 0.90))
	header.add_child(_summary_label)

	return header


func _build_sidebar() -> PanelContainer:
	var panel := PanelContainer.new()
	panel.custom_minimum_size = Vector2(210, 0)

	var pad := MarginContainer.new()
	pad.add_theme_constant_override("margin_left", 10)
	pad.add_theme_constant_override("margin_right", 10)
	pad.add_theme_constant_override("margin_top", 10)
	pad.add_theme_constant_override("margin_bottom", 10)
	panel.add_child(pad)

	var vbox := VBoxContainer.new()
	vbox.add_theme_constant_override("separation", 8)
	pad.add_child(vbox)

	var levels_heading := Label.new()
	levels_heading.text = "Levels"
	levels_heading.add_theme_font_size_override("font_size", 15)
	vbox.add_child(levels_heading)

	_level_list_box = VBoxContainer.new()
	_level_list_box.add_theme_constant_override("separation", 4)
	vbox.add_child(_level_list_box)

	_level_buttons.clear()
	for i in range(_level_names.size()):
		var btn := Button.new()
		btn.text = _level_names[i]
		btn.alignment = HORIZONTAL_ALIGNMENT_LEFT
		btn.toggle_mode = true
		btn.pressed.connect(_on_level_selected.bind(i))
		_level_list_box.add_child(btn)
		_level_buttons.append(btn)

	vbox.add_child(HSeparator.new())

	var palette_heading := Label.new()
	palette_heading.text = "Allowed Gates"
	palette_heading.add_theme_font_size_override("font_size", 15)
	vbox.add_child(palette_heading)

	_palette_box = GridContainer.new()
	_palette_box.columns = 2
	_palette_box.add_theme_constant_override("h_separation", 6)
	_palette_box.add_theme_constant_override("v_separation", 6)
	vbox.add_child(_palette_box)

	_gate_hint_label = Label.new()
	_gate_hint_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_gate_hint_label.add_theme_font_size_override("font_size", 12)
	_gate_hint_label.add_theme_color_override("font_color", Color(0.72, 0.76, 0.84))
	vbox.add_child(_gate_hint_label)

	var spacer := Control.new()
	spacer.size_flags_vertical = Control.SIZE_EXPAND_FILL
	vbox.add_child(spacer)

	var reset_btn := Button.new()
	reset_btn.text = "Clear Board"
	reset_btn.pressed.connect(_on_clear_board_pressed)
	vbox.add_child(reset_btn)

	return panel


func _build_workspace() -> VBoxContainer:
	var work := VBoxContainer.new()
	work.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	work.size_flags_vertical = Control.SIZE_EXPAND_FILL
	work.add_theme_constant_override("separation", 10)

	# Board header row.
	var board_header := HBoxContainer.new()
	work.add_child(board_header)

	var board_title := Label.new()
	board_title.text = "Circuit Board (q0 at bottom)"
	board_title.add_theme_font_size_override("font_size", 15)
	board_header.add_child(board_title)

	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	board_header.add_child(spacer)

	_budget_label = Label.new()
	_budget_label.add_theme_color_override("font_color", Color(0.95, 0.82, 0.45))
	board_header.add_child(_budget_label)

	# Board grid inside a framed panel.
	var board_panel := PanelContainer.new()
	work.add_child(board_panel)

	var board_pad := MarginContainer.new()
	board_pad.add_theme_constant_override("margin_left", 10)
	board_pad.add_theme_constant_override("margin_right", 10)
	board_pad.add_theme_constant_override("margin_top", 10)
	board_pad.add_theme_constant_override("margin_bottom", 10)
	board_panel.add_child(board_pad)

	_board_grid = GridContainer.new()
	_board_grid.add_theme_constant_override("h_separation", 8)
	_board_grid.add_theme_constant_override("v_separation", 8)
	board_pad.add_child(_board_grid)

	# Error feedback line.
	_error_label = Label.new()
	_error_label.text = ""
	_error_label.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	_error_label.add_theme_color_override("font_color", Color(1.0, 0.45, 0.45))
	work.add_child(_error_label)

	# Probability chart section.
	var chart_title := Label.new()
	chart_title.text = "Exact Outcome Probabilities vs Target (highest qubit first)"
	chart_title.add_theme_font_size_override("font_size", 14)
	work.add_child(chart_title)

	_chart = ProbabilityChart.new()
	work.add_child(_chart)

	# Evaluate row.
	var eval_row := HBoxContainer.new()
	eval_row.add_theme_constant_override("separation", 10)
	work.add_child(eval_row)

	var eval_btn := Button.new()
	eval_btn.text = "Evaluate"
	eval_btn.pressed.connect(_refresh_evaluation)
	eval_row.add_child(eval_btn)

	_eval_label = Label.new()
	_eval_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	eval_row.add_child(_eval_label)

	# Measure row.
	var measure_row := HBoxContainer.new()
	measure_row.add_theme_constant_override("separation", 8)
	work.add_child(measure_row)

	var seed_lbl := Label.new()
	seed_lbl.text = "Seed:"
	measure_row.add_child(seed_lbl)

	_seed_input = LineEdit.new()
	_seed_input.text = "0"
	_seed_input.custom_minimum_size = Vector2(110, 0)
	measure_row.add_child(_seed_input)

	var measure_btn := Button.new()
	measure_btn.text = "Measure"
	measure_btn.pressed.connect(_on_measure_pressed)
	measure_row.add_child(measure_btn)

	_measure_label = Label.new()
	_measure_label.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_measure_label.text = "Click Measure to sample one outcome."
	_measure_label.add_theme_color_override("font_color", Color(0.80, 0.84, 0.90))
	measure_row.add_child(_measure_label)

	return work


func _load_level(index: int) -> void:
	var res: Dictionary = _puzzle.load_level(index)
	if res.has("error"):
		_show_error(str(res["error"]))
		return

	_current_level = index
	_level_info = _puzzle.level_info()
	_pending_control = Vector2i(-1, -1)
	_gates_used = 0
	_init_empty_slots()
	_clear_error()
	_measure_label.text = "Click Measure to sample one outcome."

	for i in range(_level_buttons.size()):
		_level_buttons[i].button_pressed = (i == index)

	_rebuild_palette()
	_rebuild_board()
	_refresh_summary()
	_refresh_evaluation()


func _init_empty_slots() -> void:
	var num_cols: int = int(_level_info.get("columns", 1))
	var num_qubits: int = int(_level_info.get("qubits", 1))
	_slots.clear()
	for _c in range(num_cols):
		var col: Array = []
		for _q in range(num_qubits):
			col.append({})
		_slots.append(col)


func _rebuild_palette() -> void:
	for child in _palette_box.get_children():
		_palette_box.remove_child(child)
		child.queue_free()
	_palette_buttons.clear()

	var allowed: PackedStringArray = _level_info.get("allowed_gates", PackedStringArray())
	_selected_gate = allowed[0] if allowed.size() > 0 else ""

	for gate_name in allowed:
		var btn := Button.new()
		btn.text = gate_name
		btn.custom_minimum_size = Vector2(78, 34)
		btn.toggle_mode = true
		btn.button_pressed = (gate_name == _selected_gate)
		btn.pressed.connect(_on_gate_selected.bind(gate_name))
		_palette_box.add_child(btn)
		_palette_buttons[gate_name] = btn

	_update_gate_hint()


func _rebuild_board() -> void:
	for child in _board_grid.get_children():
		_board_grid.remove_child(child)
		child.queue_free()
	_slot_buttons.clear()

	var num_cols: int = int(_level_info.get("columns", 1))
	var num_qubits: int = int(_level_info.get("qubits", 1))
	_board_grid.columns = num_cols + 1

	# Column header row.
	var corner := Label.new()
	corner.text = "Qubit"
	corner.custom_minimum_size = Vector2(56, 24)
	corner.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	corner.add_theme_color_override("font_color", Color(0.68, 0.72, 0.80))
	_board_grid.add_child(corner)

	for c in range(num_cols):
		var col_lbl := Label.new()
		col_lbl.text = "Col %d" % c
		col_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		col_lbl.add_theme_color_override("font_color", Color(0.68, 0.72, 0.80))
		_board_grid.add_child(col_lbl)

	# Qubit rows from highest qubit at top down to q0 at bottom.
	for q in range(num_qubits - 1, -1, -1):
		var q_lbl := Label.new()
		q_lbl.text = "q%d" % q
		q_lbl.custom_minimum_size = Vector2(56, 44)
		q_lbl.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
		q_lbl.vertical_alignment = VERTICAL_ALIGNMENT_CENTER
		_board_grid.add_child(q_lbl)

		for c in range(num_cols):
			var btn := Button.new()
			btn.custom_minimum_size = Vector2(96, 44)
			btn.pressed.connect(_on_slot_pressed.bind(c, q))
			_board_grid.add_child(btn)
			_slot_buttons[Vector2i(c, q)] = btn

	_refresh_board_buttons()


func _refresh_board_buttons() -> void:
	var num_cols: int = int(_level_info.get("columns", 1))
	var num_qubits: int = int(_level_info.get("qubits", 1))
	for c in range(num_cols):
		for q in range(num_qubits):
			var key := Vector2i(c, q)
			var btn: Button = _slot_buttons.get(key)
			if btn == null:
				continue
			var slot: Dictionary = _slots[c][q]
			if not slot.is_empty():
				var kind: String = str(slot.get("kind", "single"))
				var gate_name: String = str(slot.get("gate", ""))
				if kind == "control":
					btn.text = "%s ctl->q%d" % [gate_name, int(slot["partner"])]
				elif kind == "target":
					btn.text = "%s tgt<-q%d" % [gate_name, int(slot["primary"])]
				else:
					btn.text = gate_name
			elif _pending_control == key:
				btn.text = "%s ctl?" % _selected_gate
			else:
				btn.text = "."


func _refresh_summary() -> void:
	var level_name: String = str(_level_info.get("name", ""))
	var num_qubits: int = int(_level_info.get("qubits", 0))
	var num_cols: int = int(_level_info.get("columns", 0))
	var budget: int = int(_level_info.get("budget", 0))
	var total: int = _puzzle.level_count()
	_summary_label.text = "Level %d/%d: %s  |  Qubits: %d  |  Columns: %d" % [
		_current_level + 1, total, level_name, num_qubits, num_cols
	]
	_budget_label.text = "Gate budget: %d / %d" % [_gates_used, budget]


func _refresh_evaluation() -> void:
	var eval: Dictionary = _puzzle.evaluate()
	if eval.has("error"):
		_show_error(str(eval["error"]))
		return

	var probs: PackedFloat64Array = eval.get("probabilities", PackedFloat64Array())
	var target: PackedFloat64Array = _level_info.get("target", PackedFloat64Array())
	var distance: float = float(eval.get("distance", 0.0))
	var solved: bool = bool(eval.get("solved", false))
	var tolerance: float = float(_level_info.get("tolerance", 1e-6))
	var num_qubits: int = int(_level_info.get("qubits", 1))

	_chart.set_data(num_qubits, probs, target)

	if solved:
		_eval_label.text = "SOLVED  (distance: %.6f, tolerance: %.6f)" % [distance, tolerance]
		_eval_label.add_theme_color_override("font_color", Color(0.40, 0.92, 0.52))
	else:
		_eval_label.text = "Not solved  (distance: %.6f, tolerance: %.6f)" % [distance, tolerance]
		_eval_label.add_theme_color_override("font_color", Color(0.86, 0.88, 0.92))


func _update_gate_hint() -> void:
	if _selected_gate.is_empty():
		_gate_hint_label.text = "No gates available."
	elif _is_two_qubit_gate(_selected_gate):
		if _pending_control.x >= 0:
			_gate_hint_label.text = "%s control on (col %d, q%d). Click another qubit in col %d for target, or click again to cancel." % [
				_selected_gate, _pending_control.x, _pending_control.y, _pending_control.x
			]
		else:
			_gate_hint_label.text = "Selected %s: click control qubit, then click target qubit in the same column. Click a used slot to clear." % _selected_gate
	else:
		_gate_hint_label.text = "Selected %s: click an empty slot to place, or a used slot to clear." % _selected_gate


func _is_two_qubit_gate(gate_name: String) -> bool:
	return TWO_QUBIT_GATES.has(gate_name)


func _on_level_selected(index: int) -> void:
	_load_level(index)


func _on_gate_selected(gate_name: String) -> void:
	_selected_gate = gate_name
	_pending_control = Vector2i(-1, -1)
	for g in _palette_buttons.keys():
		var btn: Button = _palette_buttons[g]
		btn.button_pressed = (g == gate_name)
	_update_gate_hint()
	_refresh_board_buttons()


func _on_clear_board_pressed() -> void:
	_load_level(_current_level)


func _on_slot_pressed(col: int, qubit: int) -> void:
	var slot: Dictionary = _slots[col][qubit]
	if not slot.is_empty():
		_pending_control = Vector2i(-1, -1)
		_clear_slot(col, qubit)
		return

	if _selected_gate.is_empty():
		_show_error("Select a gate first.")
		return

	if _is_two_qubit_gate(_selected_gate):
		_handle_two_qubit_click(col, qubit)
	else:
		_place_single_gate(col, qubit, _selected_gate)


func _handle_two_qubit_click(col: int, qubit: int) -> void:
	if _pending_control.x < 0:
		_pending_control = Vector2i(col, qubit)
		_clear_error()
		_update_gate_hint()
		_refresh_board_buttons()
		return

	if _pending_control == Vector2i(col, qubit):
		_pending_control = Vector2i(-1, -1)
		_update_gate_hint()
		_refresh_board_buttons()
		return

	if _pending_control.x != col:
		var expected_col: int = _pending_control.x
		_pending_control = Vector2i(-1, -1)
		_show_error("Target qubit for %s must be in column %d; selection cancelled." % [_selected_gate, expected_col])
		_update_gate_hint()
		_refresh_board_buttons()
		return

	var control_q: int = _pending_control.y
	_pending_control = Vector2i(-1, -1)
	var res: Dictionary = _puzzle.place(col, control_q, _selected_gate, qubit)
	if res.has("error"):
		_show_error(str(res["error"]))
		_update_gate_hint()
		_refresh_board_buttons()
		return

	_slots[col][control_q] = {"kind": "control", "gate": _selected_gate, "partner": qubit}
	_slots[col][qubit] = {"kind": "target", "gate": _selected_gate, "primary": control_q}
	_gates_used += 1
	_clear_error()
	_update_gate_hint()
	_refresh_board_buttons()
	_refresh_summary()
	_refresh_evaluation()


func _place_single_gate(col: int, qubit: int, gate_name: String) -> void:
	var res: Dictionary = _puzzle.place(col, qubit, gate_name, -1)
	if res.has("error"):
		_show_error(str(res["error"]))
		return

	_slots[col][qubit] = {"kind": "single", "gate": gate_name}
	_gates_used += 1
	_clear_error()
	_refresh_board_buttons()
	_refresh_summary()
	_refresh_evaluation()


func _clear_slot(col: int, qubit: int) -> void:
	var res: Dictionary = _puzzle.clear(col, qubit)
	if res.has("error"):
		_show_error(str(res["error"]))
		return

	var slot: Dictionary = _slots[col][qubit]
	var kind: String = str(slot.get("kind", "single"))
	if kind == "control":
		var partner: int = int(slot["partner"])
		_slots[col][partner] = {}
	elif kind == "target":
		var primary: int = int(slot["primary"])
		_slots[col][primary] = {}
	_slots[col][qubit] = {}
	_gates_used = maxi(0, _gates_used - 1)

	_clear_error()
	_update_gate_hint()
	_refresh_board_buttons()
	_refresh_summary()
	_refresh_evaluation()


func _on_measure_pressed() -> void:
	var seed_text: String = _seed_input.text.strip_edges()
	if not seed_text.is_valid_int():
		_show_error("Seed must be an integer, got: %s" % seed_text)
		return

	var seed_val: int = seed_text.to_int()
	var outcome: int = _puzzle.measure(seed_val)
	if outcome < 0:
		_show_error("Measurement failed.")
		return

	_clear_error()
	var num_qubits: int = int(_level_info.get("qubits", 1))
	var bits: String = ProbabilityChart._format_bitstring(outcome, num_qubits)
	_measure_label.text = "Measured (seed %d): |%s> (outcome %d)" % [seed_val, bits, outcome]


func _show_error(message: String) -> void:
	_error_label.text = "Error: %s" % message


func _clear_error() -> void:
	_error_label.text = ""
