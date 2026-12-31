Q-Core for Godot
================

A Godot 4 extension with the classes QCoreSession, QCorePuzzle and QCoreDirector, for
64-bit Linux (glibc 2.28 or newer), Windows and Android (7 or newer). It needs Godot 4.6 or newer and no Rust.

Install
-------

1. Copy the folder addons/qcore into your project, so that res://addons/qcore/qcore.gdextension
   exists. Keep the folder's name and place: the paths in that file depend on them.
2. Godot 4.8 can abort when it first imports a project with a new extension. If it does, close
   the editor and create the text file .godot/extension_list.cfg in your project with this line:

       res://addons/qcore/qcore.gdextension

   Then open the project again.

An export for Linux, Windows or Android takes the right library along by itself. For Android,
export for arm64-v8a, and for x86_64 if you test in an emulator; there is no 32-bit library.

Use
---

    var session := QCoreSession.create(2, 7)
    session.apply_gate("H", PackedInt64Array([0]))
    print(session.probability(0))

To see a session on the screen while you play, add a QCoreSessionPanel (session_panel.gd in
this folder) and call panel.watch(session); it keeps to the top right corner (set corner to move it, or
compact for a smaller panel), and F3 shows and hides it.

Guide: guide/godot.md in this folder, then guide/godot-games.md for a whole game and
guide/director.md for the director.

Licences
--------

Q-Core is under MIT or Apache-2.0, at your choice. The libraries also contain other
components, among them godot-rust under the Mozilla Public License 2.0. The folder licenses
holds the texts and the address of the godot-rust source; ship it with your game.
