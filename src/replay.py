"""Replay a logged race's recorded inputs in one BizHawk emulator.

Run ``python replay_race.py <race-id>`` with native Windows Python between training
runs: the emulator connects to port 54321, which training also uses. The race is read
from PostgreSQL, replayed from the savestate, and checked against its recorded final
state, then the emulator closes.
"""
import argparse
import math
import os
import socket
import struct
import sys
import time
from uuid import UUID

from src.args import build_parser
from src.database import DatabaseSettings, decode_actions, load_race_replay
from src.environment import MK64Env


HOST, PORT = "127.0.0.1", 54321  # mk64_interface.lua always connects here
WINDOWS = os.name == "nt"
CONNECT_TIMEOUT = 120  # Seconds for BizHawk to start and connect
RESPONSE_TIMEOUT = 60  # Seconds for the emulator to answer one command
POLL_SECONDS = 0.5     # Windows only delivers Ctrl+C between socket waits
DIVERGED = 3
INTERRUPTED = 130


class ReplayError(Exception):
    """The race cannot be replayed. The message is safe to print."""


def parse_replay_args(argv=None):
    defaults = build_parser()
    parser = argparse.ArgumentParser(description="Replay a logged Mario Kart 64 race in BizHawk")
    parser.add_argument("race_id", type=UUID,
                        help="Race id, as printed after 'Race:' during training or stored in the races table.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed: 1 is real time, 0 is as fast as the emulator runs (default: 1).")
    parser.add_argument("--rom-path", type=str, default=defaults.get_default("rom_path"),
                        help="Path to the .n64 ROM file.")
    parser.add_argument("--bizhawk-exe", type=str, default=defaults.get_default("bizhawk_exe"),
                        help="Path to the BizHawk EmuHawk executable.")
    parser.add_argument("--lua-script", type=str, default=defaults.get_default("lua_script"),
                        help="Path to the Lua interface script.")
    args = parser.parse_args(argv)
    if not (math.isfinite(args.speed) and args.speed >= 0):
        parser.error("--speed must be a finite number of at least 0")
    return args


def load_race(race_id):
    """Read the race before anything launches. Database errors never show their text."""
    try:
        settings = DatabaseSettings.from_env()
    except Exception as error:
        raise ReplayError(f"Database configuration unavailable ({type(error).__name__}). "
                          "Check .env and database dependencies.") from None
    if not settings.enabled:
        raise ReplayError("Database logging is disabled. Set TORCHKART_DB_ENABLED=true in .env; "
                          "races are stored only while it is enabled.")
    try:
        with settings.connect() as connection:
            race = load_race_replay(connection, race_id)
    except Exception as error:
        if type(error).__name__ == "UndefinedTable":
            raise ReplayError("This database has no race inputs table. Run `python -m src.database migrate`; "
                              "races logged before then cannot be replayed.") from None
        raise ReplayError(f"Could not read race {race_id} from PostgreSQL ({type(error).__name__}). "
                          "Check .env and that PostgreSQL is running.") from None
    if race is None:
        raise ReplayError(f"Race {race_id} was not found. Races are stored only while database logging "
                          "is enabled and PostgreSQL is reachable.")
    if race["actions"] is None:
        raise ReplayError(f"Race {race_id} has no recorded inputs. It was logged before input recording, "
                          "ended before its first step, or its inputs could not be saved.")
    try:
        race["actions"] = decode_actions(race["actions"], race["episode_steps"])
    except ValueError:
        raise ReplayError(f"Race {race_id} has corrupt recorded inputs.") from None
    if len(race["final_state"]) != MK64Env.STATE_SIZE_BYTES:
        raise ReplayError(f"Race {race_id} has a corrupt recorded final state.")
    return race


def check_files(args):
    for name, path in (("BizHawk", args.bizhawk_exe), ("ROM", args.rom_path), ("Lua script", args.lua_script)):
        if not os.path.isfile(path):
            raise ReplayError(f"{name} not found: {path}")
    # DatabaseSettings.from_env loaded .env, so BizHawk inherits this, as in training.
    if not os.path.isfile(os.environ.get("SAVESTATE_PATH", "")):
        raise ReplayError("SAVESTATE_PATH in .env must name the savestate the race started from.")


def listen():
    """Claim the emulator port, refusing rather than sharing it with another server."""
    # create_server does not set SO_REUSEADDR on Windows, so this bind fails while a
    # training, evaluation or demo server (which all set it) is listening.
    try:
        return socket.create_server((HOST, PORT), backlog=1)
    except OSError as error:
        raise ReplayError(f"Cannot listen on {HOST}:{PORT} ({error}). Stop any training, evaluation, "
                          "demo recording or other replay using it, then try again.") from None


def accept_emulator(server, manager):
    """Wait for the launched emulator in short slices, so Ctrl+C stays responsive."""
    server.settimeout(POLL_SECONDS)
    deadline = time.monotonic() + CONNECT_TIMEOUT
    while True:
        try:
            conn, _ = server.accept()
            break
        except socket.timeout:
            if any(process.poll() is not None for process in manager.processes):
                raise ReplayError("BizHawk exited before connecting.") from None
            if time.monotonic() >= deadline:
                raise ReplayError(f"BizHawk did not connect within {CONNECT_TIMEOUT} s, so the replay closed it. "
                                  "Rerun and watch its Lua console for errors.") from None
    conn.settimeout(POLL_SECONDS)
    return conn


def recv_exact(conn, size):
    """Read one complete reply, like record_demo.recv_exact, with a deadline."""
    data = bytearray()
    deadline = time.monotonic() + RESPONSE_TIMEOUT
    while len(data) < size:
        try:
            chunk = conn.recv(size - len(data))
        except socket.timeout:
            if time.monotonic() >= deadline:
                raise
            continue
        if not chunk:
            raise ConnectionError(f"BizHawk disconnected after {len(data)}/{size} bytes")
        data.extend(chunk)
    return bytes(data)


def state_values(state):
    return dict(zip(MK64Env.STATE_NAMES, struct.unpack(MK64Env.STATE_FORMAT, state)))


def play(conn, race, speed):
    """Load the savestate, send every recorded step, and return the final state."""
    frame_skip = race["frame_skip"]
    actions = race["actions"]
    conn.sendall(b"R")
    try:
        state = recv_exact(conn, MK64Env.STATE_SIZE_BYTES)
    except socket.timeout:
        raise ReplayError(f"BizHawk did not answer the reset within {RESPONSE_TIMEOUT} s, so the replay closed "
                          "it. A dialog was probably open, for example for a savestate made with another N64 "
                          "core or BizHawk version. Rerun and watch the BizHawk window to read it.") from None
    command = b"S" + bytes([frame_skip])
    # Pace by simulated time, since the shared BizHawk config may run unthrottled.
    period = frame_skip / 60 / speed if speed else 0.0
    lap = state_values(state)["lap"]
    next_step_at = time.perf_counter()
    for step, offset in enumerate(range(0, len(actions), 4), 1):
        if period:
            delay = next_step_at - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            elif delay < -period:
                # Fell behind (e.g. while the window was dragged): resume pacing from now
                next_step_at -= delay
            next_step_at += period
        conn.sendall(command + actions[offset:offset + 4])
        state = recv_exact(conn, MK64Env.STATE_SIZE_BYTES)
        new_lap = state_values(state)["lap"]
        if new_lap != lap:
            lap = new_lap
            print(f"  Lap {lap} at step {step} ({step * frame_skip / 60:.2f} s)")
    return state


def describe_divergence(recorded, replayed):
    recorded_values, replayed_values = state_values(recorded), state_values(replayed)
    differences = [f"{name} {recorded_values[name]} -> {replayed_values[name]}"
                   for name in MK64Env.STATE_NAMES if recorded_values[name] != replayed_values[name]]
    return ", ".join(differences) or "only the raw bytes differ"


def main(argv=None):
    args = parse_replay_args(argv)
    if not WINDOWS:
        print("Replays launch BizHawk and require native Windows Python.", file=sys.stderr)
        return 1
    server = conn = manager = None
    try:
        race = load_race(args.race_id)
        check_files(args)
        steps, frame_skip = race["episode_steps"], race["frame_skip"]
        print(f"Race {args.race_id}: {race['outcome']}, {steps} steps at frame skip {frame_skip} "
              f"({steps * frame_skip / 60:.2f} s), run {race['run_id']}, "
              f"environment {race['environment_index']}, attempt {race['attempt_number']}.")
        server = listen()
        from src.emulator_manager import EmulatorManager  # Loads Win32 APIs at import

        print("Launching BizHawk. Don't press keys in its window while the race replays.")
        manager = EmulatorManager(1, args.bizhawk_exe, args.rom_path, args.lua_script,
                                  grid_cols=1, grid_fraction=0.5)
        manager.launch()
        conn = accept_emulator(server, manager)
        # The Lua script never reconnects, so free the port for the next run right away.
        server.close()
        server = None
        final_state = play(conn, race, args.speed)
        if final_state == race["final_state"]:
            print("Replay verified: the final state matches the recording.")
            return 0
        print(f"WARNING: The replay diverged from the recording "
              f"({describe_divergence(race['final_state'], final_state)}). Check that SAVESTATE_PATH, "
              "the ROM, and BizHawk's N64 core and its settings match those used in training, and that "
              "no keys were pressed in the BizHawk window.")
        return DIVERGED
    except ReplayError as error:
        print(error, file=sys.stderr)
        return 1
    except OSError as error:
        # Socket and process errors only: load_race handles database errors.
        print(f"Replay failed ({error}), so the replay closed BizHawk. Rerun and watch its window and "
              "Lua console.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nReplay interrupted.")
        return INTERRUPTED
    finally:
        if conn is not None:
            try:
                conn.sendall(b"C")
            except OSError:
                pass
            conn.close()
        if server is not None:
            server.close()
        if manager is not None:
            manager.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
