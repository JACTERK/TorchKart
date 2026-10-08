"""
Turn the emulator display on or off while training, evaluation or the launcher runs.

Usage:
    python toggle_display.py off   # stop drawing frames and playing sound (faster)
    python toggle_display.py on    # show video again
    python toggle_display.py       # print the current state
"""
import argparse

from src.display import display_file, read_display, write_display


def parse_toggle_args(argv=None):
    parser = argparse.ArgumentParser(description="Turn the BizHawk emulator display on or off during a run")
    parser.add_argument("state", nargs="?", choices=("on", "off"),
                        help="New display state. Omit it to print the current state.")
    parser.add_argument("--lua-script", type=str, default="mk64_interface.lua",
                        help="Path to the Lua interface script; the state file sits beside it.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_toggle_args(argv)
    if args.state is None:
        current = read_display(args.lua_script)
        if current is None:
            print(f"Display is not set ({display_file(args.lua_script)}): emulators show video.")
        else:
            print(f"Display is currently: {'on' if current else 'off'}")
        return

    write_display(args.lua_script, args.state == "on")
    print(f"Display {args.state}: running emulators switch within ~1 s.")
    print("The next run starts from its own --no-display flag.")


if __name__ == "__main__":
    main()
