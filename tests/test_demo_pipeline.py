"""Demo recording, Lua protocol, and real CPU behavioral-cloning regressions."""
from collections import deque
from contextlib import chdir, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from src import pretrain, record_demo
from src.agent import ActorCriticMLP, ActorCriticTransformer
from src.environment import MK64Env


ROOT = Path(__file__).resolve().parents[1]


def state(frame=0, lap=0):
    return struct.pack(MK64Env.STATE_FORMAT, 1, 2, 0, frame * 10, lap,
                       (65000 + frame * 1000) % 65536, frame, 0, 0.25,
                       50, 14 << 16, 2 if frame else 0, 8192 if frame else 0)


def action(frame):
    return bytes((frame % 3, frame % 5, frame % 2, (frame + 1) % 2))


class FragmentedPeer:
    def __init__(self, responses):
        self.responses = deque(responses)
        self.sent = []
        self.closed = False

    def recv(self, size):
        response = self.responses.popleft() if self.responses else b""
        if isinstance(response, BaseException):
            raise response
        # Deliberately deliver one byte per read, including the initial reset.
        if len(response) > 1:
            self.responses.appendleft(response[1:])
        return response[:1]

    def sendall(self, data):
        self.sent.append(data)

    def settimeout(self, timeout):
        pass

    def close(self):
        self.closed = True


class RecorderTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def record(self, responses, output=None, failure=None):
        self.peer = FragmentedPeer(responses)
        self.server = Mock()
        self.server.accept.return_value = (self.peer, ("127.0.0.1", 1000))
        output = str(output or self.directory / "demo.npz")
        with patch.object(record_demo.socket, "socket", return_value=self.server), \
                patch.object(sys, "argv", ["record_demo", "--output", output]):
            if failure:
                with self.assertRaises(failure):
                    record_demo.main()
            else:
                record_demo.main()
        self.assertTrue(self.peer.closed)
        self.server.close.assert_called_once()
        return Path(output)

    def test_fragmented_race_uses_pre_action_states_and_environment_features(self):
        path = self.record([state(), state(1) + action(1), state(2, lap=3) + action(2)])
        with np.load(path) as demo:
            obs, acts = demo["observations"], demo["actions"]
        self.assertEqual(obs.shape, (2, 14))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(acts.dtype, np.int32)
        np.testing.assert_array_equal(acts, [list(action(1)), list(action(2))])
        np.testing.assert_allclose(obs[:, 7], [0, 10 / 1900])
        np.testing.assert_array_equal(obs[:, 6], [0, 1])  # wall collision
        env = SimpleNamespace(drift_counters=np.zeros(1, dtype=np.float32),
                              last_angles=np.zeros(1, dtype=np.float32))
        expected0, _ = MK64Env._parse_and_preprocess(env, state(), 0)
        env.drift_counters[:] = env.last_angles[:] = 0
        expected1, _ = MK64Env._parse_and_preprocess(env, state(1), 0, (0, 0))
        np.testing.assert_array_equal(obs, [expected0, expected1])
        self.assertEqual(self.peer.sent, [b"R", b"D", b"D", b"C"])

    def test_bare_filename_and_missing_extension(self):
        with chdir(self.directory):
            self.record([state(), state(1, lap=3) + action(1)], output="demo")
            self.assertTrue(Path("demo.npz").is_file())

    def test_interrupted_or_failed_packet_preserves_only_complete_pairs(self):
        for failure in (KeyboardInterrupt(), ConnectionResetError(), socket.timeout(), b"partial"):
            with self.subTest(failure=failure):
                path = self.record([state(), state(1) + action(1), failure],
                                   failure=None if isinstance(failure, KeyboardInterrupt) else OSError)
                with np.load(path) as demo:
                    self.assertEqual(demo["observations"].shape, (1, 14))
                    self.assertEqual(demo["actions"].shape, (1, 4))

    def test_invalid_actions_are_rejected_and_prior_frames_saved(self):
        path = self.record([state(), state(1) + action(1), state(2) + bytes([3, 2, 0, 0])],
                           failure=ValueError)
        with np.load(path) as demo:
            self.assertEqual(len(demo["actions"]), 1)

    def test_incomplete_reset_saves_nothing(self):
        path = self.record([state()[:20]], failure=ConnectionError)
        self.assertFalse(path.exists())

    def test_interrupt_waiting_for_client_closes_listener(self):
        server = Mock()
        server.accept.side_effect = KeyboardInterrupt
        with patch.object(record_demo.socket, "socket", return_value=server), \
                patch.object(sys, "argv", ["record_demo", "--output", str(self.directory / "demo.npz")]):
            record_demo.main()
        server.close.assert_called_once()
        self.assertFalse((self.directory / "demo.npz").exists())

    def test_failed_save_still_closes_sockets(self):
        with patch.object(record_demo.np, "savez", side_effect=OSError("disk full")):
            self.record([state(), state(1, lap=3) + action(1)], failure=OSError)


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def write_demo(self, name, observations, actions=None):
        path = self.directory / name
        if actions is None:
            actions = np.zeros((len(observations), 4), dtype=np.int32)
        np.savez(path, observations=observations, actions=actions)
        return path

    def test_stacks_pad_reset_and_never_cross_demo_boundaries(self):
        paths = [self.write_demo(f"{i}.npz", np.full((2, 14), i, dtype=np.float32))
                 for i in (1, 2)]
        obs, acts = pretrain.load_demos(paths, seq_length=8)
        self.assertEqual(obs.shape, (4, 112))
        np.testing.assert_array_equal(obs[:2], 1)
        np.testing.assert_array_equal(obs[2:], 2)
        self.assertEqual(acts.shape, (4, 4))
        stack, _ = pretrain.create_stacked_dataset(np.array([[1], [2], [3]]), np.arange(3), 2)
        np.testing.assert_array_equal(stack, [[1, 1], [1, 2], [2, 3]])

    def test_malformed_demos_fail_before_training(self):
        cases = [
            (np.zeros((0, 14)), np.zeros((0, 4), dtype=int)),
            (np.zeros((2, 13)), np.zeros((2, 4), dtype=int)),
            (np.zeros((2, 14)), np.zeros((1, 4), dtype=int)),
            (np.full((2, 14), np.nan), np.zeros((2, 4), dtype=int)),
            (np.zeros((2, 14)), np.full((2, 4), 9, dtype=int)),
            (np.zeros((2, 14)), np.full((2, 4), -1, dtype=int)),
            (np.zeros((2, 14)), np.full((2, 4), 0.5)),
        ]
        for obs, acts in cases:
            with self.subTest(shape=obs.shape):
                path = self.write_demo("invalid.npz", obs, acts)
                with self.assertRaises(ValueError):
                    pretrain.load_demos([path], seq_length=8)

    def test_invalid_training_arguments(self):
        for flags in (["--epochs", "0"], ["--seq-length", "4"], ["--batch-size", "0"],
                      ["--val-split", "0"], ["--val-split", "1"]):
            with self.subTest(flags=flags), patch.object(sys, "argv", ["pretrain", *flags]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                pretrain.parse_pretrain_args()

    def test_too_few_samples_fail_without_checkpoint(self):
        demo = self.write_demo("single.npz", np.zeros((1, 14)))
        checkpoint = self.directory / "bc.pth"
        with patch.object(sys, "argv", ["pretrain", "--demo-files", str(demo),
                                       "--output", str(checkpoint)]), self.assertRaises(ValueError):
            pretrain.main()
        self.assertFalse(checkpoint.exists())

    def test_recorded_demo_pretrains_and_checkpoint_supports_ppo_update(self):
        obs, acts = [], []
        record_demo.record_demo(FragmentedPeer([state(), state(1) + action(1),
                                                state(2, lap=3) + action(2)]), obs, acts)
        demo = self.write_demo("race.npz", np.stack(obs), np.stack(acts))
        for transformer in (False, True):
            with self.subTest(transformer=transformer):
                checkpoint_path = self.directory / f"bc_{transformer}.pth"
                flags = ["--use-transformer"] if transformer else []
                with patch.object(sys, "argv", ["pretrain", "--demo-files", str(demo),
                        "--output", str(checkpoint_path), "--epochs", "1", "--batch-size", "2", *flags]), \
                        patch.object(torch.cuda, "is_available", return_value=False):
                    pretrain.main()
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                self.assertEqual(checkpoint["global_step"], 0)
                self.assertEqual(checkpoint["update"], 0)
                spaces = pretrain.DummyEnvSpaces(112, MK64Env.ACTION_DIMS)
                agent = (ActorCriticTransformer(spaces, seq_length=8) if transformer
                         else ActorCriticMLP(spaces))
                agent.load_state_dict(checkpoint["agent_state_dict"])
                optimizer = torch.optim.Adam(agent.parameters())
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                stacks, _ = pretrain.load_demos([demo], seq_length=8)
                _, log_prob, entropy, value, _ = agent.get_action_and_value(torch.from_numpy(stacks))
                loss = -log_prob.mean() + value.square().mean() - 0.01 * entropy.mean()
                self.assertTrue(torch.isfinite(loss))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                self.assertTrue(all(torch.isfinite(p).all() for p in agent.parameters()))


class ProtocolIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("luajit") or shutil.which("lua"), "Lua interpreter unavailable")
    def test_actual_lua_interface_uses_supported_joypad_api_and_wire_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            fixtures = Path(directory) / "states.bin"
            fixtures.write_bytes(b"".join(state(i, lap=3 if i == 9 else 0) for i in range(10)))
            # Run a copy so the display file it reads never touches the repository's own.
            script = Path(directory) / "mk64_interface.lua"
            shutil.copy(ROOT / "mk64_interface.lua", script)
            display = Path(directory) / "display_mode.txt"
            results = {}
            # (initial display file, toggle mid-run) -> invisibleemulation calls in order
            for name, initial, toggle, expected_calls in (
                    ("missing file", None, False, ["invisible false"]),
                    ("off at launch", "off\n", False, ["invisible true"]),
                    ("toggled off then on", "on\n", True, ["invisible false", "invisible true", "invisible false"])):
                display.unlink(missing_ok=True)
                if initial is not None:
                    display.write_text(initial)
                result = subprocess.run([shutil.which("luajit") or shutil.which("lua"),
                    str(ROOT / "tests/lua/demo_protocol.lua"), str(script), str(fixtures)],
                    env={**os.environ, "SAVESTATE_PATH": "test.state", "TOGGLE_DISPLAY": "1" if toggle else "0"},
                    capture_output=True, timeout=10)
                results[name] = (result, expected_calls)
        expected = state()
        for i, steering in enumerate([0, 1, 1, 2, 2, 2, 3, 3, 4], 1):
            expected += state(i, lap=3 if i == 9 else 0)
            expected += bytes((i % 3, steering, i % 2, (i + 1) % 2))
        for name, (result, expected_calls) in results.items():
            with self.subTest(name):
                self.assertEqual(result.returncode, 0, result.stderr.decode())
                self.assertEqual(result.stdout, expected)
                self.assertEqual(result.stderr.decode().splitlines(), expected_calls)

    def test_real_tcp_recorder_cli_creates_npz(self):
        with tempfile.TemporaryDirectory() as directory, socket.socket() as listener:
            # Bind before launching to avoid port races; inject this listener into
            # main while exercising real accept/send/recv and the command parser.
            listener.bind(("127.0.0.1", 0))
            address = listener.getsockname()
            listener.listen(1)
            errors = []
            socket_type = socket.socket

            def emulate():
                try:
                    with socket_type(socket.AF_INET, socket.SOCK_STREAM) as peer:
                        peer.settimeout(5)
                        peer.connect(address)
                        for i in range(10):
                            self.assertEqual(peer.recv(1), b"R" if i == 0 else b"D")
                            response = state(i, lap=3 if i == 9 else 0)
                            if i:
                                response += action(i)
                            for offset in range(0, len(response), 3):
                                peer.sendall(response[offset:offset + 3])
                        self.assertEqual(peer.recv(1), b"C")
                except BaseException as error:
                    errors.append(error)

            thread = threading.Thread(target=emulate, daemon=True)
            thread.start()
            server = Mock(wraps=listener)
            server.bind = Mock()  # already bound above
            # Do not patch the global socket constructor: socket.accept itself
            # needs it to wrap the new connection's file descriptor.
            socket_api = SimpleNamespace(socket=lambda *args: server,
                AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM,
                SOL_SOCKET=socket.SOL_SOCKET, SO_REUSEADDR=socket.SO_REUSEADDR)
            server.settimeout.side_effect = lambda timeout: listener.settimeout(5)
            path = Path(directory) / "tcp.npz"
            with patch.object(record_demo, "socket", socket_api), \
                    patch.object(sys, "argv", ["record_demo", "--output", str(path)]), \
                    redirect_stdout(io.StringIO()):
                record_demo.main()
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            with np.load(path) as demo:
                self.assertEqual(demo["observations"].shape, (9, 14))
                self.assertEqual(demo["actions"].shape, (9, 4))


if __name__ == "__main__":
    unittest.main()
