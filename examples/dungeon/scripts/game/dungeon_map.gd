extends RefCounted

# One dungeon floor: a grid of wall, floor and stairs tiles with rooms joined by
# corridors (docs/dungeon.md D1, D3). Node-free, so the headless check can build
# maps without a scene.
#
# The layout is a pure function of the seed passed to `generate`: every random
# choice comes from one RandomNumberGenerator seeded with it, in a fixed order.
# The run seeds it with `QCoreDirector.stream_seed("map:f<floor>")`.

const WALL: int = 0
const FLOOR: int = 1
const STAIRS: int = 2

const DEFAULT_WIDTH: int = 40
const DEFAULT_HEIGHT: int = 25
const ROOM_ATTEMPTS: int = 60
const MAX_ROOMS: int = 9
const MIN_ROOMS: int = 4
const HARD_ATTEMPT_CAP: int = 2000

var width: int = 0
var height: int = 0
var tiles: PackedByteArray = PackedByteArray()
# Each room is a Rect2i of its floor tiles, in placement order.
var rooms: Array[Rect2i] = []
var start: Vector2i = Vector2i.ZERO
var stairs: Vector2i = Vector2i.ZERO


func generate(rng_seed: int, w: int = DEFAULT_WIDTH, h: int = DEFAULT_HEIGHT) -> void:
	width = w
	height = h
	tiles = PackedByteArray()
	tiles.resize(width * height)
	tiles.fill(WALL)
	rooms.clear()

	var rng := RandomNumberGenerator.new()
	rng.seed = rng_seed

	# Rooms keep a one-tile wall border to the map edge and a one-tile gap to each other.
	var attempts: int = 0
	# Past ROOM_ATTEMPTS it keeps trying only until MIN_ROOMS exist, with a hard cap so a
	# bad size can never loop forever.
	while (
		rooms.size() < MAX_ROOMS
		and attempts < HARD_ATTEMPT_CAP
		and (attempts < ROOM_ATTEMPTS or rooms.size() < MIN_ROOMS)
	):
		attempts += 1
		var rw: int = rng.randi_range(4, 9)
		var rh: int = rng.randi_range(3, 6)
		var rx: int = rng.randi_range(1, width - rw - 1)
		var ry: int = rng.randi_range(1, height - rh - 1)
		var room := Rect2i(rx, ry, rw, rh)
		var grown := room.grow(1)
		var overlaps: bool = false
		for other in rooms:
			if grown.intersects(other):
				overlaps = true
				break
		if overlaps:
			continue
		rooms.append(room)
		_carve_rect(room)

	# Join each room to the previous one with an L-shaped corridor.
	for i in range(1, rooms.size()):
		var a: Vector2i = _center(rooms[i - 1])
		var b: Vector2i = _center(rooms[i])
		if rng.randi_range(0, 1) == 0:
			_carve_h(a.x, b.x, a.y)
			_carve_v(a.y, b.y, b.x)
		else:
			_carve_v(a.y, b.y, a.x)
			_carve_h(a.x, b.x, b.y)

	# The player starts in the first room; the stairs go in the room centre that is
	# farthest from the start by walking distance (ties: the earlier room).
	start = _center(rooms[0])
	var dist: Dictionary = distances_from(start)
	stairs = start
	var best: int = -1
	for i in range(1, rooms.size()):
		var c: Vector2i = _center(rooms[i])
		var d: int = int(dist.get(c, -1))
		if d > best:
			best = d
			stairs = c
	set_tile(stairs, STAIRS)


func in_bounds(p: Vector2i) -> bool:
	return p.x >= 0 and p.y >= 0 and p.x < width and p.y < height


func tile(p: Vector2i) -> int:
	if not in_bounds(p):
		return WALL
	return tiles[p.y * width + p.x]


func set_tile(p: Vector2i, value: int) -> void:
	tiles[p.y * width + p.x] = value


func is_walkable(p: Vector2i) -> bool:
	return tile(p) != WALL


# Breadth-first walking distances from `from` over walkable tiles (4-neighbour).
func distances_from(from: Vector2i) -> Dictionary:
	var dist: Dictionary = {from: 0}
	var queue: Array[Vector2i] = [from]
	var head: int = 0
	while head < queue.size():
		var p: Vector2i = queue[head]
		head += 1
		for step in [Vector2i.UP, Vector2i.RIGHT, Vector2i.DOWN, Vector2i.LEFT]:
			var q: Vector2i = p + step
			if is_walkable(q) and not dist.has(q):
				dist[q] = int(dist[p]) + 1
				queue.append(q)
	return dist


# True when every walkable tile is reachable from the start.
func is_fully_connected() -> bool:
	var reachable: int = distances_from(start).size()
	var walkable: int = 0
	for t in tiles:
		if t != WALL:
			walkable += 1
	return reachable == walkable


# The map as text, one row per line: '#' wall, '.' floor, '>' stairs. Used for
# hashing in the headless check and for debugging.
func to_text() -> String:
	var lines: PackedStringArray = PackedStringArray()
	for y in range(height):
		var row: String = ""
		for x in range(width):
			match tile(Vector2i(x, y)):
				FLOOR:
					row += "."
				STAIRS:
					row += ">"
				_:
					row += "#"
		lines.append(row)
	return "\n".join(lines)


func _center(r: Rect2i) -> Vector2i:
	return r.position + r.size / 2


func _carve_rect(r: Rect2i) -> void:
	for y in range(r.position.y, r.end.y):
		for x in range(r.position.x, r.end.x):
			set_tile(Vector2i(x, y), FLOOR)


func _carve_h(x0: int, x1: int, y: int) -> void:
	for x in range(mini(x0, x1), maxi(x0, x1) + 1):
		set_tile(Vector2i(x, y), FLOOR)


func _carve_v(y0: int, y1: int, x: int) -> void:
	for y in range(mini(y0, y1), maxi(y0, y1) + 1):
		set_tile(Vector2i(x, y), FLOOR)
