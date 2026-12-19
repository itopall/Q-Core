extends RefCounted

# The state of one run (docs/dungeon.md D1–D4): the director, the current floor, its
# world conditions and map, the player, the enemies, items, chests and traps and the
# turn counter, plus the list of player inputs.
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
#   p                       drink a potion (rejected when there is none)

const DungeonMap = preload("res://scripts/game/dungeon_map.gd")
const Enemy = preload("res://scripts/game/enemy.gd")
const SELF_PATH: String = "res://scripts/game/run_state.gd"

# The game-rules version (docs/dungeon.md D6). A run file records it and replays only
# under the same version. Bump it with every change that can make saved inputs replay
# differently: tuning constants, the map or spawn generators, turn order, combat, the
# director calls and their angles or strengths.
const RULES_VERSION: int = 3

const PLAYER_MAX_HP: int = 10
const PLAYER_ATTACK: int = 1
const MAX_FLOORS: int = 3

# Floor conditions (docs/dungeon.md D4, docs/game-noise.md D6): one generate_world per
# floor on "world:f<floor>", before the map. Links: alarm -> crowded, dark -> traps,
# rich -> traps (indices into WORLD_FACTORS). `storm` has no link.
const WORLD_FACTORS: Array = [
	{"name": "dark", "prior": 0.30},
	{"name": "alarm", "prior": 0.25},
	{"name": "crowded", "prior": 0.35},
	{"name": "rich", "prior": 0.30},
	{"name": "traps", "prior": 0.30},
	{"name": "storm", "prior": 0.25},
]
const WORLD_LINKS: Array = [
	{"from": 1, "to": 2, "strength": 0.6},
	{"from": 0, "to": 4, "strength": 0.4},
	{"from": 3, "to": 4, "strength": 0.3},
]
const DARK_SIGHT_RADIUS: int = 3
# Alarm packs have three guards. With the copying coupling (#307) agreement rises with
# strength; 0.7 is the lowest strength at which three guards that see the player all
# agree at least 0.7 of the time (docs/game-noise.md D6, delivery record).
const ALARM_PACK_STRENGTH: float = 0.7
const CROWDED_EXTRA_ENEMIES: int = 2
const BASE_CHESTS: int = 2
const TRAP_COUNT: int = 3
const TRAP_DAMAGE: int = 1

# Loot (D4): most common first, because roll_loot's luck rotation moves probability
# toward the highest indices. Luck is 0.1 per floor below the first, +0.3 when rich.
const LOOT_NAMES: Array = ["potion", "gold", "shield", "whetstone"]
const LOOT_WEIGHTS: Array = [0.45, 0.25, 0.18, 0.12]
const LUCK_PER_FLOOR: float = 0.1
const RICH_LUCK: float = 0.3
const POTION_HEAL: int = 4
# HP the player regains on taking the stairs to the next floor, up to PLAYER_MAX_HP
# (docs/game-noise.md, delivery record, slice 6: later floors were too hard to finish).
const STAIRS_HEAL: int = 3

# Game events -> director events (docs/dungeon.md D4). Magnitudes stay below 1:
# a single event at magnitude 1 is strong (M19 finding).
const SIGHT_RADIUS: int = 5
const NOISE_RADIUS: int = 6
const PLAYER_NEAR_MAGNITUDE: float = 0.9
const NOISE_MAGNITUDE: float = 0.3
const ALLY_DOWN_MAGNITUDE: float = 0.5
# An enemy decides again after this many turns on the same intent.
const INTENT_TURNS: int = 3
# Pack coupling strength without an alarm: the chance that a follower copies the leader's
# intent (#307). Measured from pack_distribution like ALARM_PACK_STRENGTH
# (docs/game-noise.md D6); two guards in sight then agree 0.85 of the time.
const PACK_STRENGTH: float = 0.7
# Decoherence strength set on every enemy of a storm floor when it spawns
# (docs/game-noise.md D6): its intent draws from (1 - d) * P + d / 4.
const STORM_DECOHERENCE: float = 0.4
# An enemy that loses sight of the player keeps its news for this many turns before
# PlayerGone cancels PlayerNear: it keeps hunting instead of forgetting at once.
const LOSE_SIGHT_TURNS: int = 3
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
var potions: int = 0
var gold: int = 0
var shields: int = 0
# Realised world factors of the current floor: name -> bool.
var world: Dictionary = {}
# Enemies of the current floor, in spawn order.
var enemies: Array = []
# Items lying on the floor: tile -> item name, or "chest:<k>" for an unopened chest.
var items: Dictionary = {}
# Spike tiles of the current floor: tile -> true.
var traps: Dictionary = {}
# "" while playing, "lost" once the player's HP reaches 0, "won" after the stairs
# of the last floor.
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
				if _arrive(target, events):
					return _finish_turn(token, events)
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
		"p":
			if token != "p" or potions == 0:
				return ["error:" + token]
			potions -= 1
			player_hp = mini(PLAYER_MAX_HP, player_hp + POTION_HEAL)
			events.append("potion:%d" % player_hp)
		_:
			return ["error:" + token]

	if outcome == "":
		_enemy_phase(events)
	return _finish_turn(token, events)


func _finish_turn(token: String, events: Array[String]) -> Array[String]:
	turn += 1
	inputs.append(token)
	for e in events:
		event_log.append("t%d %s" % [turn, e])
	return events


# Handles what lies on the tile the player just stepped on: a trap, an item or a
# chest, then the stairs. Returns true when the turn ends here (the player took the
# stairs to a new floor, won, or died), so the enemies of the floor do not act.
func _arrive(p: Vector2i, events: Array[String]) -> bool:
	if traps.has(p):
		events.append("trap")
		_hurt_player(TRAP_DAMAGE, events)
		if outcome != "":
			return true
	if items.has(p):
		var item: String = items[p]
		items.erase(p)
		if item.begins_with("chest:"):
			_open_chest(int(item.get_slice(":", 1)), events)
		else:
			_gain(item, events)
	if map.tile(p) == DungeonMap.STAIRS:
		if floor_number >= MAX_FLOORS:
			outcome = "won"
			events.append("won")
		else:
			events.append("stairs")
			var healed: int = mini(PLAYER_MAX_HP, player_hp + STAIRS_HEAL)
			if healed > player_hp:
				player_hp = healed
				events.append("heal:%d" % player_hp)
			_enter_floor(floor_number + 1)
		return true
	return false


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
	if maxi(d.x, d.y) > sight_radius():
		return false
	return _line_clear(from, player_pos)


func sight_radius() -> int:
	return DARK_SIGHT_RADIUS if world.get("dark", false) else SIGHT_RADIUS


func pack_strength() -> float:
	return ALARM_PACK_STRENGTH if world.get("alarm", false) else PACK_STRENGTH


# Loot luck on this floor, clamped to [-1, 1] (the rule of luck_with_world).
func luck() -> float:
	var l: float = LUCK_PER_FLOOR * float(floor_number - 1)
	if world.get("rich", false):
		l += RICH_LUCK
	return clampf(l, -1.0, 1.0)


func chest_count() -> int:
	var n: int = 0
	for p in items:
		if str(items[p]).begins_with("chest:"):
			n += 1
	return n


func _enter_floor(f: int) -> void:
	floor_number = f
	world = director.generate_world("world:f%d" % f, WORLD_FACTORS, WORLD_LINKS)
	if world.has("error"):
		push_error("generate_world(world:f%d): %s" % [f, world["error"]])
		world = {}
	map = build_map(f)
	player_pos = map.start
	items.clear()
	traps.clear()
	var active: PackedStringArray = PackedStringArray()
	for factor in WORLD_FACTORS:
		if world.get(factor["name"], false):
			active.append(factor["name"])
	event_log.append("t%d floor:%d world:%s" % [turn, f, ",".join(active)])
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
			if world.get("alarm", false):
				group.append("guard")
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
			_register(e)
			event_log.append("t%d spawn:e%d:%s:%d,%d" % [turn, e.index, enemy_kind, spot.x, spot.y])

	# Everything below draws from the same generator, after the rooms, in this order.
	if world.get("crowded", false):
		for k in range(CROWDED_EXTRA_ENEMIES):
			var r: int = rng.randi_range(1, map.rooms.size() - 1)
			var enemy_kind: String = "rat" if rng.randf() < 0.6 else "brute"
			var spot: Vector2i = _free_tile_in_room(r, rng)
			if spot == Vector2i(-1, -1):
				continue
			var e := Enemy.new()
			e.setup(enemies.size(), enemy_kind, f, spot)
			e.room = r
			e.extra = true
			e.waypoints.assign([_free_tile_in_room(r, rng), _free_tile_in_room(r, rng)])
			_register(e)
			event_log.append("t%d spawn:e%d:%s:%d,%d:extra" % [turn, e.index, enemy_kind, spot.x, spot.y])

	var chests: int = BASE_CHESTS + (1 if world.get("rich", false) else 0)
	for k in range(chests):
		var spot: Vector2i = _free_tile_in_room(rng.randi_range(1, map.rooms.size() - 1), rng)
		if spot != Vector2i(-1, -1):
			items[spot] = "chest:%d" % k
			event_log.append("t%d chest:c%d:%d,%d" % [turn, k, spot.x, spot.y])

	if world.get("traps", false):
		for k in range(TRAP_COUNT):
			var spot: Vector2i = _free_tile_in_room(rng.randi_range(1, map.rooms.size() - 1), rng)
			if spot != Vector2i(-1, -1):
				traps[spot] = true
				event_log.append("t%d trap:%d,%d" % [turn, spot.x, spot.y])


# Gives a new enemy its disposition (and, on a storm floor, its decoherence) in the
# director, then adds it to the floor.
func _register(e) -> void:
	var res: Dictionary = director.set_disposition(e.key, e.weights())
	if res.has("error"):
		push_error("set_disposition(%s): %s" % [e.key, res["error"]])
	if world.get("storm", false):
		res = director.set_decoherence(e.key, STORM_DECOHERENCE)
		if res.has("error"):
			push_error("set_decoherence(%s): %s" % [e.key, res["error"]])
	enemies.append(e)


func _free_tile_in_room(r: int, rng: RandomNumberGenerator) -> Vector2i:
	var free: Array[Vector2i] = []
	var rect: Rect2i = map.rooms[r]
	for y in range(rect.position.y, rect.end.y):
		for x in range(rect.position.x, rect.end.x):
			var p := Vector2i(x, y)
			if (
				map.tile(p) == DungeonMap.FLOOR
				and enemy_at(p) == null
				and p != player_pos
				and not items.has(p)
				and not traps.has(p)
			):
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
		if e.kind != "rat":
			_drop_loot(e, events)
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
		if sees_player_from(e.pos):
			e.unseen_turns = 0
			if not e.sees_player:
				e.sees_player = true
				_push(e, "PlayerNear", PLAYER_NEAR_MAGNITUDE)
				events.append("e%d:sees" % e.index)
		elif e.sees_player:
			e.unseen_turns += 1
			if e.unseen_turns >= LOSE_SIGHT_TURNS:
				e.sees_player = false
				e.unseen_turns = 0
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
			var intents: PackedStringArray = director.decide_pack(e.pack_key, keys, pack_strength())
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
	events.append("e%d:attack:%d" % [e.index, dmg])
	if shields > 0:
		shields -= 1
		events.append("block")
		return
	_hurt_player(dmg, events)


func _hurt_player(dmg: int, events: Array[String]) -> void:
	player_hp = maxi(0, player_hp - dmg)
	if player_hp == 0:
		outcome = "lost"
		events.append("player_dead")


func _roll(key: String) -> String:
	var res: Dictionary = director.roll_loot(key, PackedStringArray(LOOT_NAMES), PackedFloat64Array(LOOT_WEIGHTS), luck())
	if res.has("error"):
		push_error("roll_loot(%s): %s" % [key, res["error"]])
		return "gold"
	return str(res["name"])


func _open_chest(k: int, events: Array[String]) -> void:
	var item: String = _roll("loot:f%d:c%d" % [floor_number, k])
	events.append("chest:c%d:%s" % [k, item])
	_gain(item, events)
	_make_noise(events)


# Guards and brutes drop one item where they fall (picked up by stepping on it).
func _drop_loot(e, events: Array[String]) -> void:
	var item: String = _roll("loot:f%d:e%d" % [floor_number, e.index])
	events.append("drop:e%d:%s" % [e.index, item])
	if items.has(e.pos):
		_gain(item, events)
	else:
		items[e.pos] = item


func _gain(item: String, events: Array[String]) -> void:
	match item:
		"potion":
			potions += 1
		"gold":
			gold += 1
		"shield":
			shields += 1
		"whetstone":
			player_attack += 1
	events.append("gain:%s" % item)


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
