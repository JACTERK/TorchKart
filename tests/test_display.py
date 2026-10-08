import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import toggle_display
from src.display import display_file, read_display, write_display


class DisplayStateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lua_script = os.path.join(directory.name, "mk64_interface.lua")
        self.path = Path(directory.name) / "display_mode.txt"

    def toggle(self, *argv):
        output = io.StringIO()
        with redirect_stdout(output):
            toggle_display.main([*argv, "--lua-script", self.lua_script])
        return output.getvalue()

    def test_file_sits_beside_the_lua_script(self):
        self.assertEqual(display_file(self.lua_script), str(self.path))

    def test_write_and_read_round_trip(self):
        for on in (False, True):
            write_display(self.lua_script, on)
            self.assertIs(read_display(self.lua_script), on)
        # The Lua script reads the first word, so keep the file to one.
        self.assertEqual(self.path.read_text(), "on\n")
        self.assertEqual(os.listdir(self.path.parent), ["display_mode.txt"])

    def test_missing_or_unrecognised_file_reads_as_unset(self):
        self.assertIsNone(read_display(self.lua_script))
        self.path.write_text("maybe\n")
        self.assertIsNone(read_display(self.lua_script))
        self.path.write_bytes(b"\xff\xfe")
        self.assertIsNone(read_display(self.lua_script))

    def test_toggle_command_sets_and_reports_state(self):
        self.assertIn("not set", self.toggle())
        self.assertIn("Display off: running emulators switch within ~1 s.", self.toggle("off"))
        self.assertEqual(self.path.read_text(), "off\n")
        self.assertIn("Display is currently: off", self.toggle())
        self.toggle("on")
        self.assertIn("Display is currently: on", self.toggle())


if __name__ == "__main__":
    unittest.main()
