Q-Core dungeon, web version

A small turn-based roguelike. A simulated quantum circuit draws every enemy's intent, each
floor's conditions and all loot. It is a classical simulation; no quantum computer is used.


START

Browsers do not run the game from a page opened from disk, so a small local web server has to
serve it. With Python 3 installed, open a terminal in this folder and run:

    python3 -m http.server --bind 127.0.0.1 --directory game 8000

On Windows, write "py" in place of "python3". Then open this address in a desktop browser:

    http://localhost:8000

Ctrl+C in the terminal stops the server. The game loads nothing from the internet and sends
nothing.


PLAY

Reach the stairs (yellow) on floor 3 to win. Each key press is one turn.

    Arrows or WASD       move; moving into an enemy attacks it
    Shift + direction    attack that tile
    Space                wait a turn
    P                    drink a potion (+4 HP)
    Enter                new run, after a run has ended

    Enemies: rat (brown), guard (red), brute (purple)
    Items: potion (red), gold (yellow), shield (grey, blocks a hit), whetstone (green, +1 attack)
    Brown boxes are chests. Grey crosses are spike traps. Stairs heal 3 HP.

The same seed gives the same floors. An empty seed starts a random run.

    F3 / F4     show the enemies' intents / the floor's conditions
    F8          save the run in the browser's storage
    F9 / F10    replay the run to check it / show that a changed run is refused


LICENCES

Q-Core and the game: MIT or Apache-2.0, https://github.com/itopall/Q-Core
The engine and the libraries in the page: see the folder "licenses".
