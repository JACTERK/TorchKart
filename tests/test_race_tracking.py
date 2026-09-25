"""Exercise actual environment race tracking with fake socket peers."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import struct
import sys
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np


with patch.dict(sys.modules, {
    "gymnasium": types.SimpleNamespace(vector=types.SimpleNamespace(VectorEnv=object)),
    "gymnasium.spaces": types.SimpleNamespace(Box=Mock(), MultiDiscrete=Mock()),
}):
    spec = importlib.util.spec_from_file_location("race_environment_under_test", Path(__file__).resolve().parents[1] / "src/environment.py")
    environment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(environment)


def state(lap=0, progress=0, speed=50):
    return struct.pack(">fffiiHiiffiii", 1, 0, 0, progress, lap, 0, 0, 0, 0, speed, 14 << 16, 0, 0)


class RaceTrackingTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def make_env(self, count=2):
        self.clients = [Mock() for _ in range(count)]
        for client in self.clients:
            client.recv.return_value = state()
        self.server = Mock()
        self.server.accept.side_effect = [(client, ("127.0.0.1", 1000 + i)) for i, client in enumerate(self.clients)]
        self.manager = Mock()
        with patch.object(environment.socket, "socket", return_value=self.server):
            env = environment.MK64Env(count, "127.0.0.1", 54321, emulator_manager=self.manager)
        env.reset()
        self.addCleanup(env.close)
        self.env = env
        return env

    def reconnect_peers(self):
        clients = [Mock() for _ in self.clients]
        for client in clients:
            client.recv.return_value = state()
        self.server.accept.side_effect = [(client, ("127.0.0.1", 2000 + i)) for i, client in enumerate(clients)]
        return clients

    def step(self):
        return self.env.step(np.zeros((self.env.num_envs, 4), dtype=np.int64))

    def test_simultaneous_finishes_and_no_empty_shutdown_attempts(self):
        env = self.make_env()
        for client in self.clients:
            client.recv.side_effect = [state(lap=3, progress=10), state()]
        result = self.step()
        self.assertTrue(result[2].all())
        records = env.drain_race_records()
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual(record["outcome"], "completed")
            self.assertEqual(record["attempt_number"], 1)
            self.assertAlmostEqual(record["episode"]["race_time"], 4 / 60)
            self.assertEqual(record["episode"]["avg_speed"], 50)
            self.assertEqual(record["episode"]["l"], 1)
            self.assertIsNotNone(record["started_at"].tzinfo)
            self.assertGreaterEqual(record["wall_duration_seconds"], 0)
        env.finish_active_attempts("run_end")
        self.assertEqual(env.drain_race_records(), [])
        for client in self.clients:
            client.recv.side_effect = [state(lap=3, progress=10), state()]
        self.step()
        self.assertEqual([r["attempt_number"] for r in env.drain_race_records()], [2, 2])

    def test_stuck_attempt_retains_its_metrics(self):
        env = self.make_env(1)
        for _ in range(61):
            self.step()
        records = env.drain_race_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["outcome"], "stuck")
        self.assertEqual(records[0]["episode"]["l"], 61)
        self.assertNotIn("race_time", records[0]["episode"])
        self.assertTrue(records[0]["episode"]["stuck_termination"])
        self.assertEqual(env.episode_lengths[0], 0)

    def test_crash_preserves_finish_and_accounts_for_other_reset(self):
        env = self.make_env(3)
        self.step()
        previous_reward = float(env.episode_rewards[0])
        self.clients[0].sendall.side_effect = BrokenPipeError("emulator disconnected")
        self.clients[1].recv.return_value = state(lap=3, progress=10)
        self.clients[2].recv.return_value = state(progress=10)
        self.reconnect_peers()
        result = self.step()
        self.assertTrue(result[2].all())
        records = {r["environment_index"]: r for r in env.drain_race_records()}
        self.assertEqual([records[i]["outcome"] for i in range(3)], ["emulator_error", "completed", "recovery_reset"])
        self.assertEqual(records[0]["episode"]["l"], 1)
        self.assertEqual(records[0]["episode"]["r"], previous_reward)
        self.assertEqual(records[1]["episode"]["l"], 2)
        self.assertEqual(records[2]["episode"]["l"], 2)
        self.assertEqual([item["final_info"]["episode"]["l"] for item in result[4]], [1, 2, 2])
        self.manager.shutdown.assert_called_once()
        env.finish_active_attempts("interrupted")
        self.assertEqual(env.drain_race_records(), [])

    def test_reset_failure_does_not_erase_later_clients_finish(self):
        env = self.make_env()
        self.clients[0].recv.side_effect = [state(lap=3), ConnectionResetError("reset failed")]
        self.clients[1].recv.return_value = state(lap=3)
        self.reconnect_peers()
        self.step()
        self.assertEqual([r["outcome"] for r in env.drain_race_records()], ["completed", "completed"])

    def test_failed_reconnect_keeps_records_for_runner_cleanup(self):
        env = self.make_env()
        self.clients[0].recv.side_effect = ConnectionResetError("crash")
        self.clients[1].recv.return_value = state(lap=3)
        self.server.accept.side_effect = TimeoutError("no replacement emulator")
        with self.assertRaises(TimeoutError):
            self.step()
        env.finish_active_attempts("error")
        records = env.drain_race_records()
        self.assertEqual([r["outcome"] for r in records], ["emulator_error", "completed"])
        self.assertEqual(records[0]["episode"]["l"], 0)
        self.assertIsNone(records[0]["episode"]["avg_speed"])

    def test_shutdown_only_finalizes_started_attempts_once(self):
        env = self.make_env(1)
        env.finish_active_attempts("run_end")
        self.assertEqual(env.drain_race_records(), [])
        for outcome in ("run_end", "interrupted", "error"):
            self.step()
            env.finish_active_attempts(outcome)
            env.finish_active_attempts(outcome)
            records = env.drain_race_records()
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["outcome"], outcome)
            self.assertEqual(records[0]["episode"]["l"], 1)
            env.reset()


if __name__ == "__main__":
    unittest.main()
