"""Odds, a link, a wave and a save: what a game asks of a session.

A thief takes two corridors at once and a camera notes which one; three rooms hold
treasure at 50, 30 and 20 %.
"""

import qcore

CORRIDOR, CAMERA = 0, 1
for right in (0.5, 0.8, 1.0):  # how often the camera is right: 0.5 is a guess
    s = qcore.Session(2, seed=7)
    corridors = qcore.Circuit(2)
    corridors.h(CORRIDOR)
    s.apply(corridors)
    s.link(CORRIDOR, CAMERA, right)

    # When the corridors meet, the odds of the left one are known in advance...
    x, y = s.wave([CORRIDOR])
    # ...and a copy can try it without touching the session.
    ahead = s.fork(1)
    ahead.apply(corridors)
    print(f"camera {right:.0%}: left {(1 + x) / 2:.0%}, tried on a copy {ahead.odds([CORRIDOR])[0]:.0%}")

rooms = qcore.Session(2, seed=7)
rooms.prepare([0, 1], [5, 3, 2])
print("rooms:", " ".join(f"{p:.0%}" for p in rooms.odds([0, 1])))

# A save holds the generator, so a loaded game opens the same room.
loaded = qcore.Session.restore(rooms.save())
look = lambda s: int(s.measure(0)) + 2 * int(s.measure(1))
print("the same room after a load:", look(rooms) == look(loaded))
