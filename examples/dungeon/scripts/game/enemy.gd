extends RefCounted

# One enemy (docs/dungeon.md D1, D4): its kind, stats, director stream key and the
# classical bookkeeping the turn loop needs. The intent itself is always decided by
# the director; this record only remembers the last decision.

const KINDS: Dictionary = {
	# Base disposition over [Patrol, Chase, Flee, Ambush], hit points and damage.
	"rat": {"weights": [0.60, 0.20, 0.15, 0.05], "hp": 2, "damage": 1, "glyph": "r"},
	"guard": {"weights": [0.55, 0.25, 0.05, 0.15], "hp": 4, "damage": 2, "glyph": "g"},
	# Brute 5 HP / 2 damage (was 8 / 3): a duel at attack 1 is winnable striking first
	# (docs/game-noise.md D6).
	"brute": {"weights": [0.40, 0.35, 0.05, 0.20], "hp": 5, "damage": 2, "glyph": "B"},
}

# Spawn index on the floor; also the order enemies act in.
var index: int = 0
var kind: String = ""
# Director stream key: "f<floor>:e<index>".
var key: String = ""
# Pack stream key ("f<floor>:pack<j>") or "" for a lone enemy.
var pack_key: String = ""
var room: int = -1
var pos: Vector2i = Vector2i.ZERO
var hp: int = 0
var max_hp: int = 0
var damage: int = 0
var alive: bool = true
# True for the two extra enemies of a crowded floor.
var extra: bool = false

# Last decided intent and how many turns it has been acted on.
var intent: String = "Patrol"
var intent_turns: int = 0
# True when an event was pushed to this enemy since its last decision.
var pending: bool = true
# Whether the enemy counts the player as seen (PlayerNear pushed, PlayerGone not yet).
var sees_player: bool = false
# Turns in a row without sight while `sees_player` holds (RunState.LOSE_SIGHT_TURNS).
var unseen_turns: int = 0
var waypoints: Array[Vector2i] = []
var waypoint_index: int = 0


func setup(i: int, enemy_kind: String, floor_number: int, start: Vector2i) -> void:
	index = i
	kind = enemy_kind
	key = "f%d:e%d" % [floor_number, i]
	pos = start
	var spec: Dictionary = KINDS[enemy_kind]
	max_hp = int(spec["hp"])
	hp = max_hp
	damage = int(spec["damage"])


func weights() -> PackedFloat64Array:
	return PackedFloat64Array(KINDS[kind]["weights"])


func glyph() -> String:
	return str(KINDS[kind]["glyph"])
