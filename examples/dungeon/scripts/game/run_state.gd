extends RefCounted

# The state of one run (docs/dungeon.md D1–D4): the director, the current floor and
# its map, the player, the enemies and the turn counter, plus the list of player
# inputs.
#
# A run is a pure function of its seed and its input list: `RunState.create(seed)`
# followed by the same `apply_input` calls always reaches the same state. Nothing
# here reads the clock, the frame time or an unseeded random number, and enemies
# live in an Array, so they always act in spawn order.
#
# Inputs, one per turn, as text tokens:
#   m:N | m:E | m:S | m:W   move one tile (moving into an enemy attacks it)
#   a:N | a:E | a:S | a:W   attack the neighbouring tile
#   w                       wait

const DungeonMap = preload("res://scripts/game/dungeon_map.gd")
const Enemy = preload("res://scripts/game/enemy.gd")
const SELF_PATH: String = "res://scripts/game/run_state.gd"

const PLAYER_MAX_HP: int = 10
const PLAYER_ATTACK: int = 1

# Game events -> director events (docs/dungeon.md D4). Magnitudes stay below 1:
# a single event at magnitude 1 is strong (M19 finding).
const SIGHT_RADIUS: int = 5
const NOISE_RADIUS: int = 6
const PLAYER_NEAR_MAGNITUDE: float = 0.6
const NOISE_MAGNITUDE: float = 0.3
const ALLY_DOWN_MAGNITUDE: float = 0.5
# An enemy decides again after this many turns on the same intent.
const INTENT_TURNS: int = 3
# Pack coupling strength without an alarm (the world sets it from slice 4).
const PACK_STRENGTH: float = 0.3
const AMBUSH_BONUS: int = 1

const DIRECTIONS: Dictionary = {
	"N": Vector2i.UP,
	"E": Vector2i.RIGHT,
	"S": Vector2i.DOWN,
	"W": Vector2i.LEFT,
}
# Fixed neighbour order for every step choice (ties go to the earlier direction).
const STEPS: Array[Vector2i] = [Vector2i.UP, Vector2i.RIGHT, Vector2i.DOWN, Vector2i.LEFT]

var director: QCoreDirector
var run_seed: int = 0
var floor_number: int = 1
var map: DungeonMap
var player_pos: Vector2i = Vector2i.ZERO
var player_hp: int = PLAYER_MAX_HP
var player_attack: int = PLAYER_ATTACK
var turn: int = 0
# Enemies of the current floor, in spawn order.
var enemies: Array = []
# "" while playing, "lost" once the player's HP reaches 0.
var outcome: String = ""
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


# Applies one input token and returns the events of that turn: the player acts,
# then every living enemy acts once in spawn order. An unknown token, or any input
# after the run is over, returns ["error:<token>"] and changes nothing (it is not
# recorded).
func apply_input(token: String) -> Array[String]:
	if outcome != "":
		return ["error:" + token]
	var events: Array[String] = []
	var kind: String = token.get_slice(":", 0)
	var arg: String = token.get_slice(":", 1) if token.contains(":") else ""
	match kind:
		"m":
			if not DIRECTIONS.has(arg):
				return ["error:" + token]
			var target: Vector2i = player_pos + DIRECTIONS[arg]
			var foe = enemy_at(target)
			if foe != null:
				_player_attack(foe, events)
			elif map.is_walkable(target):
				player_pos = target
				events.append("move:%d,%d" % [target.x, target.y])
				if map.tile(target) == DungeonMap.STAIRS:
					events.append("stairs")
			else:
				events.append("bump")
		"a":
			if not DIRECTIONS.has(arg):
				return ["error:" + token]
			var foe = enemy_at(player_pos + DIRECTIONS[arg])
			if foe != null:
				_player_attack(foe, events)
			else:
				events.append("attack:none")
				_make_noise(events)
		"w":
			if token != "w":
				return ["error:" + token]
			events.append("wait")
		_:
			return ["error:" + token]

	_enemy_phase(events)
	turn += 1
	inputs.append(token)
	for e in events:
		event_log.append("t%d %s" % [turn, e])
	return events


# Applies every token of an input list (one per line or separated by spaces).
# Returns false at the first rejected token.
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


func enemy_at(p: Vector2i):
	for e in enemies:
		if e.alive and e.pos == p:
			return e
	return null


func alive_enemies() -> Array:
	return enemies.filter(func(e): return e.alive)


# True when `from` sees the player: within the sight radius (Chebyshev distance)
# and no wall on the straight line between them.
func sees_player_from(from: Vector2i) -> bool:
	var d: Vector2i = (player_pos - from).abs()
	if maxi(d.x, d.y) > SIGHT_RADIUS:
		return false
	return _line_clear(from, player_pos)


func _enter_floor(f: int) -> void:
	floor_number = f
	map = build_map(f)
	player_pos = map.start
	event_log.append("t%d floor:%d" % [turn, f])
	_spawn_enemies(f)


# Spawns are a separate stream ("spawn:f<f>"), so changing them never changes the map.
# Room 0 (the start) stays empty; every other room gets nothing, a rat, a guard pack
# of two or a brute.
func _spawn_enemies(f: int) -> void:
	enemies.clear()
	var rng := RandomNumberGenerator.new()
	rng.seed = director.stream_seed("spawn:f%d" % f)
	var packs: int = 0
	for r in range(1, map.rooms.size()):
		var roll: float = rng.randf()
		var group: Array[String] = []
		if roll < 0.25:
			continue
		elif roll < 0.60:
			group = ["rat"]
		elif roll < 0.85:
			group = ["guard", "guard"]
		else:
			group = ["brute"]
		var pack_key: String = ""
		if group.size() > 1:
			pack_key = "f%d:pack%d" % [f, packs]
			packs += 1
		for enemy_kind in group:
			var spot: Vector2i = _free_tile_in_room(r, rng)
			if spot == Vector2i(-1, -1):
				break
			var e := Enemy.new()
			e.setup(enemies.size(), enemy_kind, f, spot)
			e.room = r
			e.pack_key = pack_key
			e.waypoints.assign([_free_tile_in_room(r, rng), _free_tile_in_room(r, rng)])
			var res: Dictionary = director.set_disposition(e.key, e.weights())
			if res.has("error"):
				push_error("set_disposition(%s): %s" % [e.key, res["error"]])
			enemies.append(e)
			event_log.append("t%d spawn:e%d:%s:%d,%d" % [turn, e.index, enemy_kind, spot.x, spot.y])


func _free_tile_in_room(r: int, rng: RandomNumberGenerator) -> Vector2i:
	var free: Array[Vector2i] = []
	var rect: Rect2i = map.rooms[r]
	for y in range(rect.position.y, rect.end.y):
		for x in range(rect.position.x, rect.end.x):
			var p := Vector2i(x, y)
			if map.tile(p) == DungeonMap.FLOOR and enemy_at(p) == null and p != player_pos:
				free.append(p)
	if free.is_empty():
		return Vector2i(-1, -1)
	return free[rng.randi_range(0, free.size() - 1)]


func _push(e, kind: String, magnitude: float) -> void:
	var res: Dictionary = director.push_event(e.key, kind, magnitude)
	if res.has("error"):
		push_error("push_event(%s, %s): %s" % [e.key, kind, res["error"]])
		return
	e.pending = true


func _player_attack(e, events: Array[String]) -> void:
	e.hp -= player_attack
	events.append("hit:e%d:%d" % [e.index, player_attack])
	if e.hp <= 0:
		e.alive = false
		events.append("kill:e%d" % e.index)
		for other in enemies:
			if other.alive and (
				(e.pack_key != "" and other.pack_key == e.pack_key) or other.room == e.room
			):
				_push(other, "AllyDown", ALLY_DOWN_MAGNITUDE)
	else:
		_push(e, "Damaged", minf(1.0, float(player_attack) / float(e.max_hp)))
	_make_noise(events)


# An attack is loud: every living enemy within the noise radius hears it.
func _make_noise(events: Array[String]) -> void:
	for e in enemies:
		if not e.alive:
			continue
		var d: Vector2i = (e.pos - player_pos).abs()
		if maxi(d.x, d.y) <= NOISE_RADIUS:
			_push(e, "NoiseHeard", NOISE_MAGNITUDE)


func _enemy_phase(events: Array[String]) -> void:
	# Sight first, for every enemy, so a pack leader decides with its members' news.
	for e in enemies:
		if not e.alive:
			continue
		var sees: bool = sees_player_from(e.pos)
		if sees != e.sees_player:
			e.sees_player = sees
			if sees:
				_push(e, "PlayerNear", PLAYER_NEAR_MAGNITUDE)
				events.append("e%d:sees" % e.index)
			else:
				_push(e, "PlayerGone", PLAYER_NEAR_MAGNITUDE)
				events.append("e%d:lost" % e.index)

	var to_player: Dictionary = map.distances_from(player_pos)
	for e in enemies:
		if outcome != "":
			break
		if not e.alive:
			continue
		_maybe_decide(e, events)
		_act(e, to_player, events)
		e.intent_turns += 1


func _qualifies(e) -> bool:
	return e.pending or e.intent_turns >= INTENT_TURNS


func _maybe_decide(e, events: Array[String]) -> void:
	if e.pack_key != "":
		var members: Array = enemies.filter(
			func(m): return m.alive and m.pack_key == e.pack_key
		)
		if members.size() > 1:
			# The first living member decides for the whole pack.
			if members[0] != e or not members.any(_qualifies):
				return
			var keys := PackedStringArray()
			for m in members:
				keys.append(m.key)
			var intents: PackedStringArray = director.decide_pack(e.pack_key, keys, PACK_STRENGTH)
			if intents.size() != members.size():
				push_error("decide_pack(%s) failed" % e.pack_key)
				return
			for i in range(members.size()):
				_set_intent(members[i], intents[i], events)
			return
	if not _qualifies(e):
		return
	var intent: String = director.decide(e.key)
	if intent == "":
		push_error("decide(%s) failed" % e.key)
		return
	_set_intent(e, intent, events)


func _set_intent(e, intent: String, events: Array[String]) -> void:
	e.intent = intent
	e.intent_turns = 0
	e.pending = false
	events.append("e%d:intent:%s" % [e.index, intent])


func _act(e, to_player: Dictionary, events: Array[String]) -> void:
	var adjacent: bool = (e.pos - player_pos).abs().x + (e.pos - player_pos).abs().y == 1
	match e.intent:
		"Chase":
			if adjacent:
				_enemy_attack(e, 0, events)
			else:
				_step(e, to_player, true, events)
		"Ambush":
			if adjacent:
				_enemy_attack(e, AMBUSH_BONUS, events)
		"Flee":
			_step(e, to_player, false, events)
		_:
			# Patrol: walk between the room's waypoints.
			if e.waypoints.is_empty():
				return
			if e.pos == e.waypoints[e.waypoint_index]:
				e.waypoint_index = (e.waypoint_index + 1) % e.waypoints.size()
			_step(e, map.distances_from(e.waypoints[e.waypoint_index]), true, events)


# One step along a distance map: toward lower distance when `closer`, else higher.
# Never onto a wall, the player or another enemy; stays put when no step improves.
func _step(e, dist: Dictionary, closer: bool, events: Array[String]) -> void:
	if not dist.has(e.pos):
		return
	var best: Vector2i = e.pos
	var best_d: int = int(dist[e.pos])
	for s in STEPS:
		var q: Vector2i = e.pos + s
		if not dist.has(q) or q == player_pos or enemy_at(q) != null:
			continue
		var d: int = int(dist[q])
		if (closer and d < best_d) or (not closer and d > best_d):
			best = q
			best_d = d
	if best != e.pos:
		e.pos = best
		events.append("e%d:move:%d,%d" % [e.index, best.x, best.y])


func _enemy_attack(e, bonus: int, events: Array[String]) -> void:
	var dmg: int = e.damage + bonus
	player_hp = maxi(0, player_hp - dmg)
	events.append("e%d:attack:%d" % [e.index, dmg])
	if player_hp == 0:
		outcome = "lost"
		events.append("player_dead")


# True when every tile strictly between `a` and `b` on a Bresenham line is walkable.
func _line_clear(a: Vector2i, b: Vector2i) -> bool:
	var d: Vector2i = (b - a).abs()
	var sx: int = 1 if a.x < b.x else -1
	var sy: int = 1 if a.y < b.y else -1
	var err: int = d.x - d.y
	var p: Vector2i = a
	while p != b:
		var e2: int = 2 * err
		if e2 > -d.y:
			err -= d.y
			p.x += sx
		if e2 < d.x:
			err += d.x
			p.y += sy
		if p != b and not map.is_walkable(p):
			return false
	return true
