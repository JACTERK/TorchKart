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


MK64Env = environment.MK64Env
STEP_TIME_PENALTY = MK64Env.TIME_PENALTY_PER_SECOND * 4 / 60  # 0.25 at the default frame_skip


def state(lap=0, progress=0, speed=50, wall_1=0, wall_2=0, effects=0,
          mushroom_raw=14 << 16, drift=0, center=0, orientation=0):
    return struct.pack(">fffiiHiiffiii", 1, 0, 0, progress, lap, orientation, wall_1, wall_2,
                       center, speed, mushroom_raw, drift, effects)


class RaceTrackingTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def make_env(self, count=2, frame_skip=4):
        self.clients = [Mock() for _ in range(count)]
        for client in self.clients:
            client.recv.return_value = state()
        self.server = Mock()
        self.server.accept.side_effect = [(client, ("127.0.0.1", 1000 + i)) for i, client in enumerate(self.clients)]
        self.manager = Mock()
        with patch.object(environment.socket, "socket", return_value=self.server):
            env = environment.MK64Env(count, "127.0.0.1", 54321, frame_skip=frame_skip,
                                      emulator_manager=self.manager)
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

    def step_with(self, *states):
        for client, response in zip(self.clients, states):
            client.recv.return_value = response
        return self.step()

    def step_commands(self, client):
        return [call.args[0] for call in client.sendall.call_args_list if call.args[0][:1] == b"S"]

    def assert_reward_components(self, episode):
        components = episode["reward_components"]
        self.assertEqual(set(components), set(MK64Env.REWARD_COMPONENTS))
        self.assertAlmostEqual(sum(components.values()), episode["r"])

    def complete_race(self, progress_steps, frame_skip=4):
        env = self.make_env(1, frame_skip=frame_skip)
        responses = [state(progress=progress, lap=3 if i == len(progress_steps) - 1 else 0)
                     for i, progress in enumerate(progress_steps)]
        # The extra state answers the reset that follows the finish.
        self.clients[0].recv.side_effect = responses + [state()]
        for _ in progress_steps:
            self.step()
        record, = env.drain_race_records()
        self.assertEqual(record["outcome"], "completed")
        self.assert_reward_components(record["episode"])
        return record["episode"]

    def test_speed_alone_earns_nothing(self):
        self.make_env(3)
        for progress in (4, 2, 2):
            rewards = self.step_with(*(state(progress=progress, speed=speed) for speed in (0, 80, 120)))[1]
            self.assertEqual(rewards[0], rewards[1])
            self.assertEqual(rewards[0], rewards[2])

    def test_signed_progress_and_time_penalty(self):
        env = self.make_env(1)
        # The counter is cumulative across laps, so a lap change adds no extra progress.
        for lap, progress, expected, stuck_steps in (
            (0, 4, 1.75, 0), (0, 2, -1.25, 1), (1, 3, 0.25, 0), (1, 3, -0.25, 1),
        ):
            reward = self.step_with(state(lap=lap, progress=progress))[1][0]
            self.assertAlmostEqual(float(reward), expected)
            self.assertEqual(env.stuck_counter[0], stuck_steps)

    def test_first_step_is_measured_against_the_reset_state(self):
        env = self.make_env(1)
        start = dict(progress=100, wall_1=5, wall_2=7, effects=0x100)
        self.clients[0].recv.return_value = state(**start)
        env.reset_at(0)
        reward = self.step_with(state(**{**start, "progress": 102}))[1][0]
        self.assertAlmostEqual(float(reward), 1.0 - STEP_TIME_PENALTY)
        self.assertEqual(env.episode_wall_hits[0], 0)
        self.assertEqual(env.episode_drift_boosts[0], 0)

    def test_faster_finish_has_higher_return_for_equal_progress(self):
        fast = self.complete_race([5, 10])
        slow = self.complete_race([2, 4, 6, 8, 10])
        self.assertAlmostEqual(fast["r"] - slow["r"], 3 * STEP_TIME_PENALTY)
        self.assertLess(fast["race_time"], slow["race_time"])
        for name in ("progress", "finish"):
            self.assertEqual(fast["reward_components"][name], slow["reward_components"][name])

    def test_time_penalty_is_per_simulated_second(self):
        for frame_skip in (1, 4, 8):
            with self.subTest(frame_skip=frame_skip):
                episode = self.complete_race(list(range(frame_skip, 17, frame_skip)), frame_skip=frame_skip)
                self.assertAlmostEqual(episode["race_time"], 16 / 60)
                self.assertAlmostEqual(episode["reward_components"]["time"], -1.0)
                self.assertAlmostEqual(episode["r"], 107.0)

    def test_wall_penalty_is_flat_per_detected_hit(self):
        for speed in (0, 80, 120):
            with self.subTest(speed=speed):
                env = self.make_env(2)
                # A change in either raw value is one hit; unchanged values do not count again.
                for progress, walls, hits in ((2, (1, 0), 1), (4, (1, 0), 0), (6, (1, 1), 1), (8, (2, 2), 1)):
                    rewards = self.step_with(
                        state(progress=progress, speed=speed),
                        state(progress=progress, speed=speed, wall_1=walls[0], wall_2=walls[1]))[1]
                    self.assertAlmostEqual(float(rewards[0] - rewards[1]), hits * MK64Env.WALL_PENALTY)
                env.finish_active_attempts("interrupted")
                episodes = [record["episode"] for record in env.drain_race_records()]
                self.assertEqual(episodes[1]["wall_hits"], 3)
                self.assertEqual(episodes[1]["reward_components"]["wall"], -3 * MK64Env.WALL_PENALTY)
                for episode in episodes:
                    self.assert_reward_components(episode)

    def test_finishing_takes_precedence_over_stuck(self):
        env = self.make_env(1)
        for _ in range(60):
            self.step()
        self.clients[0].recv.side_effect = [state(lap=3), state()]
        self.step()
        record, = env.drain_race_records()
        self.assertEqual(record["outcome"], "completed")
        self.assertEqual(record["episode"]["reward_components"]["stuck"], 0)
        self.assertEqual(record["episode"]["reward_components"]["finish"], MK64Env.FINISH_REWARD)
        self.assert_reward_components(record["episode"])

    def test_mini_turbos_are_counted_without_changing_reward(self):
        env = self.make_env(1)
        # Drift releases and mushroom boosts (0x2000) are not mini-turbos (0x100).
        for effects, drift, mini_turbos in (
            (0, 2, 0), (0x2000, 0, 0), (0x2100, 2, 1), (0x2102, 0, 1), (0x100, 0, 1), (0, 2, 1), (0x100, 0, 2),
        ):
            observations, rewards, *_ = self.step_with(state(effects=effects, drift=drift, speed=80))
            self.assertAlmostEqual(float(rewards[0]), -STEP_TIME_PENALTY)
            self.assertEqual(env.episode_drift_boosts[0], mini_turbos)
            # The mushroom-boost observation is unchanged: it still matches the exact value only.
            self.assertEqual(observations[0].reshape(8, 14)[-1, 12], float(effects == 0x2000))

        # A mini-turbo already active in the reset state is not a new activation.
        self.clients[0].recv.return_value = state(effects=0x100)
        env.reset_at(0)
        self.step()
        self.assertEqual(env.episode_drift_boosts[0], 0)

    def test_mushroom_use_is_tracked_without_changing_reward(self):
        env = self.make_env(2)
        # Both envs turn slowly into a wall; only env 1 uses a mushroom.
        turn = dict(progress=2, speed=30, center=0.8, orientation=10000, wall_1=1)
        rewards = self.step_with(state(**turn), state(**turn, mushroom_raw=13 << 16))[1]
        self.assertEqual(rewards[0], rewards[1])
        self.assertEqual(env.episode_mushrooms_used.tolist(), [0, 1])
        self.assertEqual(env.episode_mushrooms_wasted.tolist(), [0, 2])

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
            self.assertEqual(record["episode"]["reward_components"]["finish"], MK64Env.FINISH_REWARD)
            self.assert_reward_components(record["episode"])
        # The finish reset clears the totals the records were snapshotted from.
        self.assertTrue(all(np.all(totals == 0) for totals in env.episode_reward_components.values()))
        env.finish_active_attempts("run_end")
        self.assertEqual(env.drain_race_records(), [])
        for client in self.clients:
            client.recv.side_effect = [state(lap=3, progress=10), state()]
        self.step()
        self.assertEqual([r["attempt_number"] for r in env.drain_race_records()], [2, 2])

    def test_race_records_carry_replay_inputs(self):
        env = self.make_env(1)
        actions = [[1, 2, 0, 0], [1, 4, 1, 0], [2, 0, 1, 1]]
        replies = [state(progress=2), state(progress=4), state(lap=3, progress=6)]
        # The extra state answers the reset that follows the finish.
        self.clients[0].recv.side_effect = replies + [state()]
        for action in actions:
            result = env.step(np.array([action]))
        record, = env.drain_race_records()
        inputs = record["inputs"]
        self.assertEqual(inputs["actions"], bytes(sum(actions, [])))
        # Exactly the action bytes of each S command, in order
        self.assertEqual(inputs["actions"], b"".join(command[2:] for command in self.step_commands(self.clients[0])))
        self.assertEqual(len(inputs["actions"]), 4 * record["episode"]["l"])
        self.assertEqual(inputs["frame_skip"], 4)
        self.assertEqual(inputs["final_state"], replies[-1])
        # Bulky inputs stay out of the episode summary sent to TensorBoard and info
        self.assertNotIn("inputs", record["episode"])
        self.assertEqual(result[4][0], {"final_info": {"episode": record["episode"]}})

    def test_next_attempt_records_only_its_own_inputs(self):
        env = self.make_env(1)
        # A finish, the reset after it, then two steps of the next attempt
        self.clients[0].recv.side_effect = [state(lap=3, progress=2), state(), state(progress=1), state(progress=3)]
        for action in ([1, 0, 0, 0], [1, 3, 1, 0], [2, 1, 0, 1]):
            env.step(np.array([action]))
        env.finish_active_attempts("run_end")
        first, second = env.drain_race_records()
        self.assertEqual(first["inputs"]["actions"], bytes([1, 0, 0, 0]))
        self.assertEqual(first["inputs"]["final_state"], state(lap=3, progress=2))
        self.assertEqual(second["inputs"]["actions"], bytes([1, 3, 1, 0, 2, 1, 0, 1]))
        self.assertEqual(second["inputs"]["final_state"], state(progress=3))

    def test_unanswered_step_is_not_stored(self):
        env = self.make_env(1)
        self.clients[0].recv.side_effect = [state(progress=2), ConnectionResetError("crash")]
        self.reconnect_peers()
        self.step()
        self.step()  # Sent, but the emulator crashed before replying
        record, = env.drain_race_records()
        self.assertEqual((record["outcome"], record["episode"]["l"]), ("emulator_error", 1))
        self.assertEqual(record["inputs"], {"frame_skip": 4, "actions": bytes(4), "final_state": state(progress=2)})

    def test_desynchronized_inputs_are_dropped(self):
        env = self.make_env(1)
        self.step()
        # A buffer that disagrees with the step count would replay a different race
        env.attempt_actions[0] += bytes(4)
        env.finish_active_attempts("interrupted")
        record, = env.drain_race_records()
        self.assertIsNone(record["inputs"])
        self.assertEqual(record["episode"]["l"], 1)

    def test_stuck_attempt_retains_its_metrics(self):
        env = self.make_env(1)
        for _ in range(61):
            self.step()
        records = env.drain_race_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["outcome"], "stuck")
        self.assertEqual(records[0]["episode"]["l"], 61)
        self.assertEqual(records[0]["inputs"]["actions"], bytes(61 * 4))
        self.assertNotIn("race_time", records[0]["episode"])
        self.assertTrue(records[0]["episode"]["stuck_termination"])
        self.assertEqual(env.episode_lengths[0], 0)
        components = records[0]["episode"]["reward_components"]
        self.assertAlmostEqual(components["time"], -61 * STEP_TIME_PENALTY)
        self.assertEqual(components["stuck"], -MK64Env.STUCK_PENALTY)
        self.assertEqual(components["finish"], 0)
        self.assert_reward_components(records[0]["episode"])
        self.assertTrue(all(totals[0] == 0 for totals in env.episode_reward_components.values()))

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
        for record in records.values():
            self.assert_reward_components(record["episode"])
            # The crashed client's second step was never sent, so it is not stored
            self.assertEqual(len(record["inputs"]["actions"]), 4 * record["episode"]["l"])
        self.assertEqual(records[0]["inputs"]["final_state"], state())
        self.assertEqual(records[1]["inputs"]["final_state"], state(lap=3, progress=10))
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
        # Nothing to replay without an answered step
        self.assertIsNone(records[0]["inputs"])
        self.assertEqual(records[1]["inputs"]["actions"], bytes(4))
        for record in records:
            self.assert_reward_components(record["episode"])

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
            self.assert_reward_components(records[0]["episode"])
            env.reset()


if __name__ == "__main__":
    unittest.main()
