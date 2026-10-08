"""
Shared display state for the BizHawk emulators.

mk64_interface.lua polls display_mode.txt beside itself about once a second and
turns BizHawk's invisible emulation on or off to match, so the display can be
switched while a run is going (see toggle_display.py).
"""
import os

DISPLAY_FILENAME = "display_mode.txt"


def display_file(lua_script):
    """Path of the display state file, beside the Lua script that reads it."""
    return os.path.join(os.path.dirname(os.path.abspath(lua_script)), DISPLAY_FILENAME)


def write_display(lua_script, on):
    """Set the display state. Replaces the file atomically so Lua never reads a partial write."""
    path = display_file(lua_script)
    temp_path = path + ".tmp"
    with open(temp_path, "w", encoding="ascii") as file:
        file.write("on\n" if on else "off\n")
    os.replace(temp_path, path)


def read_display(lua_script):
    """Return True (on), False (off), or None when the file is missing or unreadable."""
    try:
        with open(display_file(lua_script), encoding="ascii") as file:
            words = file.read().split()
    except (OSError, UnicodeDecodeError):
        return None
    if words and words[0] in ("on", "off"):
        return words[0] == "on"
    return None
