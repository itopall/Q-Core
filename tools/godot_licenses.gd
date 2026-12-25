# Writes the licence texts of this Godot build and of its components to the file named on the
# command line. Run by tools/export_dungeon_web.py.
extends SceneTree


func _init() -> void:
	var out := FileAccess.open(OS.get_cmdline_user_args()[0], FileAccess.WRITE)
	out.store_string("Godot Engine\n\n%s\n" % Engine.get_license_text())
	out.store_string("\nComponents of the engine\n\n")
	for component: Dictionary in Engine.get_copyright_info():
		for part: Dictionary in component.parts:
			out.store_string("%s: %s\n" % [component.name, part.license])
			for holder: String in part.copyright:
				out.store_string("    (c) %s\n" % holder)
	var texts := Engine.get_license_info()
	for id: String in texts:
		out.store_string("\n\n===== %s =====\n\n%s\n" % [id, texts[id]])
	out.close()
	quit()
