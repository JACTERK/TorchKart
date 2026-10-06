"""Replay script tests.

A fake BizHawk peer, database and emulator manager stand in for the Windows-only
pieces. The port tests use real loopback sockets on ephemeral ports.
"""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import numpy as np

from src import database


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Replays only need MK64Env's state layout, so Gymnasium is stubbed.
with patch.dict(sys.modules, {
    "gymnasium": types.SimpleNamespace(vector=types.SimpleNamespace(VectorEnv=object)),
    "gymnasium.spaces": types.SimpleNamespace(Box=Mock(), MultiDiscrete=Mock()),
}):
    environment = load_module("replay_environment_under_test", "src/environment.py")
    replay = load_module("replay_under_test", "src/replay.py")


def state(lap=0, progress=0):
    return struct.pack(environment.MK64Env.STATE_FORMAT, 1, 0, 0, progress, lap, 0, 0, 0, 0, 50, 14 << 16, 0, 0)


def make_race(actions, final_state, frame_skip=4):
    return dict(run_id=uuid4(), environment_index=2, attempt_number=7, outcome="completed",
                episode_steps=len(actions) // 4, frame_skip=frame_skip, actions=actions, final_state=final_state)


def stored(race):
    """The row load_race_replay returns for a race."""
    return {**race, "actions": database.encode_actions(race["actions"])}


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class FakeBizHawk:
    """Answers R and S like mk64_interface.lua, one byte per recv, and records every command."""

    def __init__(self, replies, events=None, interrupt_on=None, stall=False):
        self.replies = list(replies)
        self.events = [] if events is None else events
        self.interrupt_on = interrupt_on  # Number of commands sent when Ctrl+C arrives
        self.stall = stall
        self.pending = b""
        self.sent = []

    def settimeout(self, timeout):
        pass

    def sendall(self, data):
        self.sent.append(bytes(data))
        self.events.append(bytes(data[:1]).decode())
        if data != b"C" and self.replies:
            self.pending += self.replies.pop(0)

    def recv(self, size):
        if len(self.sent) == self.interrupt_on:
            raise KeyboardInterrupt
        if not self.pending and self.stall:
            raise socket.timeout("timed out")
        chunk, self.pending = self.pending[:1], self.pending[1:]
        return chunk

    def close(self):
        self.events.append("closed")


class FakeServer:
    def __init__(self, peer, events, accept_error=None):
        self.peer = peer
        self.events = events
        self.accept_error = accept_error

    def settimeout(self, timeout):
        pass

    def accept(self):
        if self.accept_error:
            raise self.accept_error
        self.events.append("accept")
        return self.peer, ("127.0.0.1", 50000)

    def close(self):
        self.events.append("listener closed")


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        assert seconds > 0, seconds
        self.sleeps.append(seconds)
        self.now += seconds


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.managers = []
        self.on_launch = None
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(patch.object(replay, "WINDOWS", True))
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        paths = [directory / name for name in ("EmuHawk.exe", "marioKart.n64", "mk64_interface.lua", "start.state")]
        for path in paths:
            path.touch()
        self.flags = ["--bizhawk-exe", str(paths[0]), "--rom-path", str(paths[1]), "--lua-script", str(paths[2])]
        self.enterContext(patch.dict(os.environ, {"SAVESTATE_PATH": str(paths[3])}))
        test = self

        class FakeManager:
            def __init__(self, *args, **kwargs):
                self.args, self.kwargs = args, kwargs
                self.processes = [Mock(**{"poll.return_value": None})]
                test.managers.append(self)

            def launch(self):
                test.events.append("launch")
                if test.on_launch:
                    test.on_launch()

            def shutdown(self):
                test.events.append("shutdown")

        # EmulatorManager loads Win32 APIs at import
        self.enterContext(patch.dict(sys.modules, {
            "src.emulator_manager": types.SimpleNamespace(EmulatorManager=FakeManager)}))

    def run_main(self, race, *flags, peer=None, server=None):
        def load_race(race_id):
            self.events.append("load")
            return race

        def listen():
            self.events.append("listen")
            return server or FakeServer(peer, self.events)

        with patch.object(replay, "load_race", load_race), patch.object(replay, "listen", listen):
            return replay.main([str(uuid4()), "--speed", "0", *self.flags, *flags])

    def test_replays_exact_steps_then_closes(self):
        actions = bytes([1, 2, 0, 0, 1, 4, 1, 0, 2, 0, 1, 1])
        replies = [state(), state(progress=5), state(lap=1, progress=9), state(lap=3, progress=12)]
        peer = FakeBizHawk(replies, self.events)
        self.assertEqual(self.run_main(make_race(actions, replies[-1]), peer=peer), 0)
        self.assertEqual(peer.sent, [b"R", b"S\x04" + actions[:4], b"S\x04" + actions[4:8],
                                     b"S\x04" + actions[8:], b"C"])
        # The database is read before anything launches, and the port is freed before the replay starts
        self.assertEqual(self.events, ["load", "listen", "launch", "accept", "listener closed",
                                       "R", "S", "S", "S", "C", "closed", "shutdown"])
        manager, = self.managers
        self.assertEqual(manager.args, (1, *self.flags[1::2]))
        self.assertEqual(manager.kwargs["grid_cols"], 1)
        output = self.stdout.getvalue()
        self.assertIn("Lap 1 at step 2", output)
        self.assertIn("Lap 3 at step 3", output)
        self.assertIn("Replay verified", output)

    def test_divergence_lists_fields_and_exits_3(self):
        peer = FakeBizHawk([state(), state(progress=4)], self.events)
        self.assertEqual(self.run_main(make_race(bytes([1, 2, 0, 0]), state(progress=5)), peer=peer), replay.DIVERGED)
        self.assertIn("diverged", self.stdout.getvalue())
        self.assertIn("path_progress 5 -> 4", self.stdout.getvalue())
        self.assertEqual(self.events[-3:], ["C", "closed", "shutdown"])

    def test_unreplayable_races_never_launch(self):
        good = make_race(bytes(8), state())

        class UndefinedTable(Exception):
            pass

        cases = [
            ("configuration", dict(from_env=ValueError("password=secret")),
             "Database configuration unavailable (ValueError)"),
            ("disabled", dict(enabled=False), "Database logging is disabled"),
            ("connection", dict(connect=OSError("password=secret")), "from PostgreSQL (OSError)"),
            ("migration", dict(query=UndefinedTable("password=secret")), "python -m src.database migrate"),
            ("not found", dict(row=None), "was not found"),
            ("no inputs", dict(row={**stored(good), "actions": None}), "has no recorded inputs"),
            ("corrupt inputs", dict(row={**stored(good), "actions": b"junk"}), "corrupt recorded inputs"),
            ("wrong length", dict(row={**stored(good), "episode_steps": 3}), "corrupt recorded inputs"),
            ("corrupt state", dict(row={**stored(good), "final_state": bytes(3)}), "corrupt recorded final state"),
        ]
        for name, case, message in cases:
            with self.subTest(name):
                self.stderr.seek(0)
                self.stderr.truncate()
                settings = MagicMock(enabled=case.get("enabled", True))
                settings.connect.side_effect = case.get("connect")
                from_env = {"side_effect": case["from_env"]} if "from_env" in case else {"return_value": settings}
                query = {"side_effect": case["query"]} if "query" in case else {"return_value": case.get("row")}
                with patch.object(replay.DatabaseSettings, "from_env", **from_env), \
                        patch.object(replay, "load_race_replay", **query), \
                        patch.object(replay, "listen") as listen:
                    self.assertEqual(replay.main([str(uuid4()), *self.flags]), 1)
                listen.assert_not_called()
                self.assertEqual(self.managers, [])
                self.assertIn(message, self.stderr.getvalue())
                self.assertNotIn("secret", self.stdout.getvalue() + self.stderr.getvalue())

    def test_missing_files_stop_before_launch(self):
        for flags, env, message in (
            (["--rom-path", "missing.n64"], {}, "ROM not found: missing.n64"),
            ([], {"SAVESTATE_PATH": ""}, "SAVESTATE_PATH"),
        ):
            with self.subTest(message=message), patch.dict(os.environ, env), \
                    patch.object(replay, "load_race", return_value=make_race(bytes(4), state())), \
                    patch.object(replay, "listen") as listen:
                self.assertEqual(replay.main([str(uuid4()), *self.flags, *flags]), 1)
                listen.assert_not_called()
                self.assertIn(message, self.stderr.getvalue())
        self.assertEqual(self.managers, [])

    def test_busy_port_refuses_before_launch(self):
        with socket.socket() as training:
            # Like the server socket of a running training session
            training.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            training.bind(("127.0.0.1", 0))
            training.listen(1)
            port = training.getsockname()[1]
            # If the bind ever shared the port, fail fast instead of waiting for an emulator
            with patch.object(replay, "PORT", port), patch.object(replay, "CONNECT_TIMEOUT", 1), \
                    patch.object(replay, "load_race", return_value=make_race(bytes(4), state())):
                self.assertEqual(replay.main([str(uuid4()), *self.flags]), 1)
            self.assertIn(f"Cannot listen on 127.0.0.1:{port}", self.stderr.getvalue())
            self.assertEqual(self.managers, [])
            # The running server still owns its port
            training.settimeout(5)
            with socket.create_connection(("127.0.0.1", port), timeout=5):
                training.accept()[0].close()

    @unittest.skipUnless(os.name == "nt", "Checks Winsock socket options")
    def test_windows_listener_never_shares_the_port(self):
        # With SO_REUSEADDR, Winsock would let the replay bind beside a running training server.
        # create_server sets it on POSIX, where Linux refuses a second listener anyway.
        with patch.object(replay, "PORT", free_port()), replay.listen() as server:
            self.assertEqual(server.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR), 0)

    def test_pacing_follows_simulated_time(self):
        period = 4 / 60
        for speed, expected in ((1, [period] * 3), (2, [period / 2] * 3), (0, [])):
            with self.subTest(speed=speed):
                clock = FakeClock()
                with patch.object(replay.time, "perf_counter", clock.perf_counter), \
                        patch.object(replay.time, "sleep", clock.sleep):
                    replay.play(FakeBizHawk([state()] * 5), make_race(bytes(16), state()), speed)
                self.assertEqual(len(clock.sleeps), len(expected))
                for actual, wanted in zip(clock.sleeps, expected):
                    self.assertAlmostEqual(actual, wanted)

    def test_pacing_resumes_after_a_stall_without_bursting(self):
        clock = FakeClock()
        peer = FakeBizHawk([state()] * 5)
        send = peer.sendall

        def slow_second_step(data):
            send(data)
            if len(peer.sent) == 3:
                clock.now += 1.0  # e.g. while the window is dragged

        peer.sendall = slow_second_step
        with patch.object(replay.time, "perf_counter", clock.perf_counter), \
                patch.object(replay.time, "sleep", clock.sleep):
            replay.play(peer, make_race(bytes(16), state()), 1)
        # The step after the stall goes at once; later steps are paced again
        self.assertEqual(len(clock.sleeps), 2)
        for actual in clock.sleeps:
            self.assertAlmostEqual(actual, 4 / 60)

    def test_interrupt_still_closes_emulator(self):
        # Ctrl+C while waiting for the first step's reply
        peer = FakeBizHawk([state()] * 3, self.events, interrupt_on=2)
        self.assertEqual(self.run_main(make_race(bytes(8), state()), peer=peer), replay.INTERRUPTED)
        self.assertEqual(self.events[-3:], ["C", "closed", "shutdown"])
        self.assertIn("interrupted", self.stdout.getvalue())

    def test_emulator_exit_before_connect_is_reported(self):
        def crash():
            self.managers[0].processes[0].poll.return_value = 1

        self.on_launch = crash
        server = FakeServer(None, self.events, accept_error=socket.timeout("timed out"))
        self.assertEqual(self.run_main(make_race(bytes(4), state()), server=server), 1)
        self.assertIn("BizHawk exited before connecting", self.stderr.getvalue())
        self.assertEqual(self.events[-2:], ["listener closed", "shutdown"])

    def test_reset_timeout_suggests_a_dialog(self):
        peer = FakeBizHawk([], self.events, stall=True)
        with patch.object(replay, "RESPONSE_TIMEOUT", 0):
            self.assertEqual(self.run_main(make_race(bytes(4), state()), peer=peer), 1)
        self.assertIn("did not answer the reset", self.stderr.getvalue())
        self.assertIn("dialog", self.stderr.getvalue())
        self.assertEqual(self.events[-3:], ["C", "closed", "shutdown"])

    def test_requires_windows_before_reading_the_database(self):
        with patch.object(replay, "WINDOWS", False), patch.object(replay, "load_race") as load_race:
            self.assertEqual(replay.main([str(uuid4())]), 1)
        load_race.assert_not_called()
        self.assertIn("native Windows Python", self.stderr.getvalue())

    def test_cli_defaults_and_validation(self):
        race_id = uuid4()
        args = replay.parse_replay_args([str(race_id)])
        self.assertEqual((args.race_id, args.speed, args.rom_path), (race_id, 1.0, "rom/marioKart.n64"))
        for argv in (["not-a-uuid"], [str(race_id), "--speed", "-1"], [str(race_id), "--speed", "nan"],
                     [str(race_id), "--speed", "inf"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as error:
                    replay.parse_replay_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_capture_to_replay_round_trip(self):
        """A replay sends exactly what MK64Env sent while recording the race."""
        client = Mock()
        replies = [state(progress=3), state(progress=7), state(lap=3, progress=11)]
        client.recv.side_effect = [state()] + replies + [state()]
        server = Mock()
        server.accept.return_value = (client, ("127.0.0.1", 1000))
        with patch.object(environment.socket, "socket", return_value=server):
            env = environment.MK64Env(1, "127.0.0.1", 54321, emulator_manager=Mock())
        env.reset()
        for action in ([1, 2, 0, 0], [1, 4, 1, 0], [2, 0, 1, 1]):
            env.step(np.array([action]))
        record, = env.drain_race_records()
        inputs = record["inputs"]
        steps = record["episode"]["l"]
        race = make_race(database.decode_actions(database.encode_actions(inputs["actions"]), steps),
                         inputs["final_state"], frame_skip=inputs["frame_skip"])
        peer = FakeBizHawk([state()] + replies)
        self.assertEqual(replay.play(peer, race, 0), race["final_state"])
        # The recording session also reset after the finish
        self.assertEqual([call.args[0] for call in client.sendall.call_args_list], peer.sent + [b"R"])

    def test_real_tcp_replay_frees_the_port(self):
        port = free_port()
        actions = bytes([1, 2, 0, 0] * 3)
        replies = [state(), state(progress=1), state(progress=2), state(lap=3, progress=3)]
        received, errors = [], []

        def recv_all(peer, size):
            data = b""
            while len(data) < size:
                chunk = peer.recv(size - len(data))
                if not chunk:
                    raise ConnectionError("replay disconnected")
                data += chunk
            return data

        def emulate():
            # The Lua side over real TCP, answering in 3-byte pieces
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=5) as peer:
                    for reply in replies:
                        command = recv_all(peer, 1)
                        received.append(command + (recv_all(peer, 5) if command == b"S" else b""))
                        for offset in range(0, len(reply), 3):
                            peer.sendall(reply[offset:offset + 3])
                    received.append(recv_all(peer, 1))
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=emulate, daemon=True)
        self.on_launch = thread.start
        with patch.object(replay, "PORT", port), \
                patch.object(replay, "load_race", return_value=make_race(actions, replies[-1])):
            self.assertEqual(replay.main([str(uuid4()), "--speed", "0", *self.flags]), 0)
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(received, [b"R", *(b"S\x04" + actions[i:i + 4] for i in range(0, 12, 4)), b"C"])
        # The next training run (SO_REUSEADDR) or replay can take the port straight away
        with socket.socket() as training:
            training.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            training.bind(("127.0.0.1", port))
            training.listen(1)
        with patch.object(replay, "PORT", port):
            replay.listen().close()


if __name__ == "__main__":
    unittest.main()
