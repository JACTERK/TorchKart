"""Run with: python -m unittest discover -s tests -v

Emulators and sockets are replaced with fakes; policy inference, optimization,
and checkpoint loading use real PyTorch on CPU.
"""

import copy
import importlib.util
import io
import json
from pathlib import Path
import socket
import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone
from uuid import uuid4
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from src.agent import ActorCriticMLP, ActorCriticTransformer
from src.args import parse_args
from src.database import NullRunLogger


ROOT = Path(__file__).resolve().parents[1]
SAVE_CHECKPOINT = torch.save


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Keep tests independent of Gymnasium installation and Windows-only Win32 APIs.
with patch.dict(sys.modules, {
    "src.environment": types.SimpleNamespace(MK64Env=Mock()),
    "src.emulator_manager": types.SimpleNamespace(EmulatorManager=Mock()),
}):
    train = load_module("train_under_test", "src/train.py")


def parse(*flags):
    with patch.object(sys, "argv", ["main.py", *flags]):
        return parse_args()


class FakeEnv:
    ACTION_DIMS = [3, 5, 2, 2]

    def __init__(self, num_envs=2, stack_size=8, max_steps=2):
        self.num_envs = num_envs
        self._single_observation_space = types.SimpleNamespace(shape=(14 * stack_size,))
        self._single_action_space = types.SimpleNamespace(nvec=np.array(self.ACTION_DIMS))
        self.max_steps = max_steps
        self.failure = KeyboardInterrupt()
        self.actions = []
        self.close = Mock()
        self.records = []
        self.finish_active_attempts = Mock()

    def drain_race_records(self):
        records, self.records = self.records, []
        return records

    def reset(self):
        return np.zeros((self.num_envs, *self._single_observation_space.shape), dtype=np.float32), {}

    def step(self, actions):
        if self.max_steps is not None and len(self.actions) >= self.max_steps:
            raise self.failure
        self.actions.append(actions.copy())
        observations, _ = self.reset()
        observations += len(self.actions) / 10
        info = [{"final_info": {"episode": {
            "r": float(i + 1), "l": 4, "final_lap": 3, "race_time": 1.5,
            "wall_hits": 0, "drift_boosts": 0, "mushrooms_used": 0, "mushrooms_wasted": 0,
        }}} for i in range(self.num_envs)]
        for i, item in enumerate(info):
            self.records.append({
                "id": uuid4(), "environment_index": i, "attempt_number": len(self.actions),
                "outcome": "completed", "started_at": datetime.now(timezone.utc),
                "ended_at": datetime.now(timezone.utc), "wall_duration_seconds": 0.1,
                "episode": item["final_info"]["episode"],
            })
        return (
            observations, np.arange(self.num_envs, dtype=np.float32) + 1,
            np.ones(self.num_envs, dtype=bool), np.zeros(self.num_envs, dtype=bool), info,
        )


def setUpModule():
    global previous_threads
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(previous_threads)


class ArgumentTests(unittest.TestCase):
    def test_defaults_and_seed_boundaries(self):
        defaults = parse()
        self.assertEqual(defaults.seed, 0)
        self.assertFalse(defaults.eval)
        self.assertEqual(defaults.batch_size, 8192)
        for seed in (0, 42, 2**32 - 1):
            with self.subTest(seed=seed):
                self.assertEqual(parse("--seed", str(seed)).seed, seed)

    def test_invalid_seeds(self):
        for seed in ("-1", str(2**32), "1.5", "hello"):
            with self.subTest(seed=seed), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse("--seed", seed)
                self.assertEqual(error.exception.code, 2)

    def test_learning_rate_schedule_defaults_and_validation(self):
        defaults = parse()
        self.assertEqual((defaults.lr_schedule, defaults.desired_kl), ("linear", 0.01))
        # The adaptive bounds do not constrain the other schedules.
        self.assertEqual(parse("--learning-rate", "0.01").learning_rate, 0.01)
        adaptive = parse("--lr-schedule", "adaptive", "--desired-kl", "0.02")
        # Without --final-desired-kl the target stays constant.
        self.assertEqual((adaptive.desired_kl, adaptive.final_desired_kl, adaptive.kl_anneal_start), (0.02, 0.02, 0.0))
        annealed = parse("--lr-schedule", "adaptive", "--final-desired-kl", "0.002", "--kl-anneal-start", "0.65")
        self.assertEqual((annealed.final_desired_kl, annealed.kl_anneal_start), (0.002, 0.65))
        for flags in (
            ("--lr-schedule", "cosine"),
            ("--lr-schedule", "adaptive", "--desired-kl", "0"),
            ("--lr-schedule", "adaptive", "--desired-kl", "nan"),
            ("--lr-schedule", "adaptive", "--final-desired-kl", "0.02"),  # Above --desired-kl
            ("--lr-schedule", "adaptive", "--final-desired-kl", "0"),
            ("--lr-schedule", "adaptive", "--final-desired-kl", "nan"),
            ("--lr-schedule", "adaptive", "--kl-anneal-start", "1"),
            ("--lr-schedule", "adaptive", "--kl-anneal-start", "-0.1"),
            ("--lr-schedule", "adaptive", "--kl-anneal-start", "nan"),
            ("--lr-schedule", "adaptive", "--min-lr", "0"),
            ("--lr-schedule", "adaptive", "--learning-rate", "0.01"),
            ("--lr-schedule", "adaptive", "--min-lr", "1e-3", "--max-lr", "1e-4"),
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse(*flags)
                self.assertEqual(error.exception.code, 2)

    def test_eval_requires_checkpoint_file(self):
        with tempfile.TemporaryDirectory() as directory:
            for flags, message in (
                (("--eval",), "--eval requires --load-checkpoint"),
                (("--eval", "--load-checkpoint", str(Path(directory) / "missing.pth")), "Checkpoint file not found"),
                (("--eval", "--load-checkpoint", directory), "Checkpoint file not found"),
            ):
                with self.subTest(flags=flags), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as error:
                        parse(*flags)
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())

    def test_eval_episodes_validation(self):
        self.assertEqual(parse().eval_episodes, 0)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "agent.pth"
            checkpoint.touch()
            self.assertEqual(parse("--eval", "--load-checkpoint", str(checkpoint), "--eval-episodes", "10").eval_episodes, 10)
            for flags, message in (
                (("--eval-episodes", "3"), "--eval-episodes requires --eval"),
                (("--eval", "--load-checkpoint", str(checkpoint), "--eval-episodes", "-1"), "--eval-episodes must be 0 or more"),
            ):
                with self.subTest(flags=flags), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as error:
                        parse(*flags)
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(message, stderr.getvalue())

    def test_eval_accepts_checkpoint_and_ignores_batch_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "agent.pth"
            checkpoint.touch()
            args = parse("--eval", "--load-checkpoint", str(checkpoint), "--num-minibatches", "0",
                         "--lr-schedule", "adaptive", "--desired-kl", "0", "--kl-anneal-start", "2")
            self.assertTrue(args.eval)
            self.assertEqual(args.load_checkpoint, str(checkpoint))


class AdaptiveLearningRateTests(unittest.TestCase):
    def test_learning_rate_follows_smoothed_policy_change(self):
        adapt = train._adapt_learning_rate
        for kl_ema, expected in (
            (0.012, 1e-4 / 1.05),  # Policy moved too far: slow down
            (0.008, 1e-4 * 1.05),  # Policy barely moved: speed up
            (0.01, 1e-4),
            (0.011, 1e-4),         # Band edges hold
            (0.01 / 1.1, 1e-4),
            (None, 1e-4),          # No average yet
        ):
            with self.subTest(kl_ema=kl_ema):
                self.assertEqual(adapt(1e-4, kl_ema, 0.01, 1e-6, 1e-3), expected)
        self.assertEqual(adapt(1.02e-6, 0.03, 0.01, 1e-6, 1e-3), 1e-6)
        self.assertEqual(adapt(9.9e-4, 0.001, 0.01, 1e-6, 1e-3), 1e-3)

    def test_kl_average_ignores_single_spikes(self):
        smooth = train._smooth_kl
        self.assertEqual(smooth(None, 0.012), 0.012)
        for bad in (float("nan"), float("inf")):
            with self.subTest(kl=bad):
                self.assertIsNone(smooth(None, bad))
                self.assertEqual(smooth(0.012, bad), 0.012)
        # A spike moves the average a tenth of the way.
        self.assertAlmostEqual(smooth(0.012, 0.022), 0.013)
        # Run 4's three LR cuts each came from one spike on an average near 0.0117; none moves the rate now.
        for spike in (0.0213, 0.0220, 0.0216):
            with self.subTest(spike=spike):
                kl_ema = smooth(0.0117, spike)
                self.assertEqual(train._adapt_learning_rate(1e-4, kl_ema, 0.0117, 1e-6, 1e-3), 1e-4)

    def test_kl_target_anneals_after_start(self):
        target = train._kl_target
        self.assertEqual([target(update, 5, 0.01, 0.01, 0.0) for update in range(1, 6)], [0.01] * 5)
        annealed = [target(update, 5, 0.01, 0.002, 0.5) for update in range(1, 6)]
        # Holds through half of training, then falls linearly to the final target at the last update.
        for value, expected in zip(annealed, (0.01, 0.01, 0.01, 0.006, 0.002)):
            self.assertAlmostEqual(value, expected)
        self.assertAlmostEqual(target(3, 5, 0.01, 0.002, 0.0), 0.006)
        self.assertEqual(target(1, 1, 0.01, 0.002, 0.0), 0.01)


class PolicyTests(unittest.TestCase):
    def policies(self):
        env = FakeEnv(stack_size=2)
        yield ActorCriticMLP(env)
        yield ActorCriticTransformer(env, seq_length=2, embed_dim=16, num_layers=1)

    def test_deterministic_actions_and_supplied_actions(self):
        observations = torch.randn(3, 28)
        for agent in self.policies():
            with self.subTest(policy=type(agent).__name__), torch.inference_mode():
                agent.eval()
                hidden = agent.network(observations) if isinstance(agent, ActorCriticMLP) else agent._encode(observations)
                logits = [head(hidden) for head in agent.actor_heads]
                expected = torch.stack([head_logits.argmax(-1) for head_logits in logits], dim=-1)
                rng_state = torch.get_rng_state().clone()
                result = agent.get_action_and_value(observations, deterministic=True)
                self.assertTrue(torch.equal(result[0], expected))
                self.assertTrue(torch.equal(torch.get_rng_state(), rng_state))
                self.assertEqual([tuple(item.shape) for item in result], [(3, 4), (3,), (3,), (3, 1), (3, 4)])

                supplied = (expected + 1) % torch.tensor(FakeEnv.ACTION_DIMS)
                supplied_result = agent.get_action_and_value(observations, supplied, deterministic=True)
                ordinary_result = agent.get_action_and_value(observations, supplied)
                self.assertTrue(torch.equal(supplied_result[0], supplied))
                for actual, ordinary in zip(supplied_result, ordinary_result):
                    torch.testing.assert_close(actual, ordinary)

    def test_sampling_remains_seeded_and_stochastic(self):
        observations = torch.zeros(64, 28)
        for agent in self.policies():
            with self.subTest(policy=type(agent).__name__), torch.no_grad():
                torch.manual_seed(7)
                first = agent.get_action_and_value(observations)[0]
                torch.manual_seed(7)
                second = agent.get_action_and_value(observations)[0]
                torch.manual_seed(8)
                third = agent.get_action_and_value(observations)[0]
                self.assertTrue(torch.equal(first, second))
                self.assertFalse(torch.equal(first, third))


class EvalSummaryFileTests(unittest.TestCase):
    def test_summary_file_is_written_as_json(self):
        summary = {"status": "completed", "races": 1, "attempts": [{"race_time_seconds": 112.333}]}
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            run_dir = Path(directory) / "runs" / "MK64_EVAL_1_abcd"  # Created if missing
            written = train._write_eval_summary(str(run_dir), summary)
            self.assertEqual(Path(written), run_dir / "eval_summary.json")
            self.assertEqual(json.loads(Path(written).read_text(encoding="utf-8")), summary)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.writer = Mock()
        self.manager = Mock()
        self.env = FakeEnv()
        self.agents = []
        self.initial_states = []
        self.numpy_samples = []
        self.policy_modes = []
        # Unit tests never read a developer's .env or connect to their database.
        self.logger = NullRunLogger()
        self.logger.record_races = Mock()
        self.logger.record_update = Mock()
        self.logger.finish = Mock()
        self.stack.enter_context(patch.object(train, "create_run_logger", return_value=self.logger))
        self.output = io.StringIO()
        self.stack.enter_context(redirect_stdout(self.output))
        self.stack.enter_context(patch.object(train.torch.cuda, "is_available", return_value=False))
        self.writer_factory = self.stack.enter_context(patch.object(train, "SummaryWriter", return_value=self.writer))
        self.manager_factory = self.stack.enter_context(patch.object(train, "EmulatorManager", return_value=self.manager))
        self.env_factory = self.stack.enter_context(patch.object(train, "MK64Env", side_effect=lambda **kwargs: self.env))
        self.stack.enter_context(patch.object(train, "ActorCriticMLP", side_effect=lambda env: self.create_agent(ActorCriticMLP, env)))
        self.stack.enter_context(patch.object(train, "ActorCriticTransformer", side_effect=lambda env, **kwargs: self.create_agent(ActorCriticTransformer, env, **kwargs)))
        self.save = self.stack.enter_context(patch.object(train.torch, "save"))
        self.write_summary = self.stack.enter_context(patch.object(train, "_write_eval_summary"))
        self.stack.enter_context(patch.object(train.os, "makedirs"))
        self.stack.enter_context(patch.object(train, "tqdm", side_effect=lambda values, **kwargs: values))

    def create_agent(self, factory, env, **kwargs):
        agent = factory(env, **kwargs)
        self.agents.append(agent)
        self.initial_states.append(copy.deepcopy(agent.state_dict()))
        self.numpy_samples.append(np.random.random(4))
        get_action = agent.get_action_and_value

        def record_mode(*args, **kwargs):
            self.policy_modes.append((agent.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled(), kwargs.get("deterministic", False)))
            return get_action(*args, **kwargs)

        agent.get_action_and_value = record_mode
        return agent

    def checkpoint(self, payload):
        path = self.directory / "checkpoint.pth"
        SAVE_CHECKPOINT(payload, path)
        return str(path)

    def run_main(self, *flags):
        defaults = [
            "--num-envs", "2", "--num-steps", "2", "--num-minibatches", "1",
            "--update-epochs", "1", "--total-timesteps", "4", "--save-interval", "1",
        ]
        with patch.object(sys, "argv", ["main.py", *defaults, *flags]):
            train.main()

    def assert_cleaned_up(self):
        self.env.close.assert_called_once_with()
        self.manager.shutdown.assert_called_once_with()
        self.writer.close.assert_called_once_with()

    def test_reward_components_are_logged_separately(self):
        components = {"progress": 5.0, "time": -0.5, "wall": -1.0, "finish": 100.0, "stuck": 0.0}
        train._log_episode(self.writer, {"r": 103.5, "l": 2, "final_lap": 3, "reward_components": components}, 0, 42)
        logged = self.writer.add_scalar.call_args_list
        self.assertIn(call("charts/episodic_return", 103.5, 42), logged)
        for name, value in components.items():
            self.assertIn(call(f"rewards/{name}", value, 42), logged)

        # Episodes without components (e.g. from older code paths) log no reward breakdown.
        self.writer.reset_mock()
        train._log_episode(self.writer, {"r": 1.0, "l": 1}, 0, 43)
        self.assertFalse(any(entry.args[0].startswith("rewards/") for entry in self.writer.add_scalar.call_args_list))
        self.assertNotIn("Race:", self.output.getvalue())

    def test_episode_line_names_the_race_to_replay(self):
        race_id = uuid4()
        train._log_episode(self.writer, {"r": 1.0, "l": 1, "final_lap": 0}, 3, 44, race_id=race_id)
        self.assertIn(f"[Env 3] Episode Finish. Reward: 1.00, Length: 1, Final Lap: 0, Race: {race_id}",
                      self.output.getvalue())

    def test_seed_applied_before_initialization(self):
        for flags in ((), ("--seed", "0"), ("--seed", "42"), ("--seed", "42")):
            self.run_main("--total-timesteps", "0", *flags)
        for left, right in ((0, 1), (2, 3)):
            for name, value in self.initial_states[left].items():
                self.assertTrue(torch.equal(value, self.initial_states[right][name]))
            np.testing.assert_array_equal(self.numpy_samples[left], self.numpy_samples[right])
        self.assertFalse(torch.equal(self.initial_states[0]["network.0.weight"], self.initial_states[2]["network.0.weight"]))
        self.assertFalse(np.array_equal(self.numpy_samples[0], self.numpy_samples[2]))
        self.assertIn("|seed|42|", self.writer.add_text.call_args.args[1])

    def test_eval_both_architectures_without_training(self):
        for transformer in (False, True):
            with self.subTest(transformer=transformer):
                self.env = FakeEnv(stack_size=2 if transformer else 8)
                source = ActorCriticTransformer(self.env, seq_length=2) if transformer else ActorCriticMLP(self.env)
                weights = copy.deepcopy(source.state_dict())
                path = self.checkpoint({"agent_state_dict": weights})
                original_file = Path(path).read_bytes()
                flags = ["--use-transformer", "--seq-length", "2"] if transformer else []
                with patch.object(train.optim, "Adam", side_effect=AssertionError("evaluation created an optimizer")), patch.object(train, "_train", side_effect=AssertionError("evaluation entered training")):
                    self.run_main("--eval", "--load-checkpoint", path, "--total-timesteps", "0", "--num-minibatches", "0", *flags)
                self.assertEqual(len(self.env.actions), 2)
                self.assertTrue(all(mode == (False, False, True, True) for mode in self.policy_modes))
                for name, value in self.agents[-1].state_dict().items():
                    self.assertTrue(torch.equal(value, weights[name]))
                self.assertTrue(all(parameter.grad is None for parameter in self.agents[-1].parameters()))
                self.assertEqual(Path(path).read_bytes(), original_file)
                self.save.assert_not_called()
                self.assertIn("runs/MK64_EVAL_", self.writer_factory.call_args.args[0])
                for step in (2, 4):
                    for reward in (1.0, 2.0):
                        self.assertIn(call("charts/episodic_return", reward, step), self.writer.add_scalar.call_args_list)
                self.assertIn(call("charts/completed_race_time", 1.5, 2), self.writer.add_scalar.call_args_list)
                self.assertFalse(any(entry.args[0].startswith("losses/") for entry in self.writer.add_scalar.call_args_list))
                self.logger.record_update.assert_not_called()
                self.assertEqual(self.logger.finish.call_args, call("interrupted"))
                self.env.finish_active_attempts.assert_called_once_with("interrupted")
                self.assert_cleaned_up()
                self.writer.reset_mock()
                self.manager.reset_mock()

    def eval_checkpoint(self):
        source_run = uuid4()
        path = self.checkpoint({"agent_state_dict": ActorCriticMLP(self.env).state_dict(),
                                "update": 720, "global_step": 23592960, "run_id": str(source_run)})
        return path, source_run

    def summary(self):
        self.write_summary.assert_called_once()
        run_dir, summary = self.write_summary.call_args.args
        self.assertIn("runs/MK64_EVAL_", run_dir)
        return summary

    def test_eval_stops_after_requested_races(self):
        self.env = FakeEnv(max_steps=None)  # Never interrupts by itself
        path, source_run = self.eval_checkpoint()
        self.run_main("--eval", "--load-checkpoint", path, "--eval-episodes", "3", "--seed", "5")
        # Two emulators finish a race each step, so the third race arrives on step 2.
        self.assertEqual(len(self.env.actions), 2)
        self.logger.finish.assert_called_once_with("completed")
        self.env.finish_active_attempts.assert_called_once_with("run_end")
        self.assert_cleaned_up()
        summary = self.summary()
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["checkpoint"], {"path": path, "source_run_id": str(source_run),
                                                 "update": 720, "global_step": 23592960})
        self.assertEqual(summary["config"]["seed"], 5)
        self.assertEqual(summary["config"]["eval_episodes"], 3)
        self.assertEqual(summary["config"]["action_selection"], "most_likely")
        self.assertEqual((summary["races"], summary["completed"], summary["stuck"]), (4, 4, 0))
        self.assertEqual(summary["completion_rate"], 1.0)
        self.assertEqual(summary["race_time_seconds"], {"min": 1.5, "median": 1.5, "mean": 1.5, "max": 1.5})
        self.assertEqual(summary["steps"], 4)
        self.assertEqual(len(summary["attempts"]), 4)
        self.assertEqual(summary["attempts"][0]["episode_steps"], 4)
        self.assertIn("Evaluation race 3/3: completed", self.output.getvalue())
        json.dumps(summary)  # Serializable as written

    def test_eval_counts_only_agent_outcomes(self):
        self.env = FakeEnv(max_steps=None)
        step = self.env.step

        def step_with_outcomes(actions):
            result = step(actions)
            # Emulator 0 gets stuck and emulator 1 crashes on every step.
            self.env.records[-2]["outcome"] = "stuck"
            self.env.records[-2]["episode"] = {"r": -20.0, "l": 61, "final_lap": 1}
            self.env.records[-1]["outcome"] = "emulator_error"
            return result

        self.env.step = step_with_outcomes
        path, _ = self.eval_checkpoint()
        self.run_main("--eval", "--load-checkpoint", path, "--eval-episodes", "2")
        self.assertEqual(len(self.env.actions), 2)
        summary = self.summary()
        self.assertEqual((summary["races"], summary["completed"], summary["stuck"]), (2, 0, 2))
        self.assertEqual(summary["completion_rate"], 0.0)
        self.assertIsNone(summary["race_time_seconds"])
        self.assertEqual(summary["other_outcomes"], {"emulator_error": 2})

    def test_interrupted_eval_still_writes_summary(self):
        path, _ = self.eval_checkpoint()
        self.run_main("--eval", "--load-checkpoint", path)
        self.logger.finish.assert_called_once_with("interrupted")
        summary = self.summary()
        self.assertEqual(summary["status"], "interrupted")
        self.assertEqual(summary["config"]["eval_episodes"], 0)
        self.assertEqual(summary["races"], 4)

    def test_invalid_checkpoint_stops_before_emulators(self):
        for payload in ({"optimizer_state_dict": {}}, [1, 2, 3]):
            with self.subTest(payload=payload):
                path = self.checkpoint(payload)
                with self.assertRaisesRegex(ValueError, "agent_state_dict"):
                    self.run_main("--eval", "--load-checkpoint", path)
                self.manager_factory.assert_not_called()
                self.env_factory.assert_not_called()

    def test_corrupt_checkpoint_stops_before_emulators(self):
        path = self.directory / "corrupt.pth"
        path.write_bytes(b"not a checkpoint")
        with self.assertRaises(Exception):
            self.run_main("--eval", "--load-checkpoint", str(path))
        self.manager_factory.assert_not_called()
        self.assertIn("Evaluation failed:", self.output.getvalue())

    def test_incompatible_checkpoint_cleans_up(self):
        path = self.checkpoint({"agent_state_dict": {}})
        with self.assertRaisesRegex(ValueError, "Match --use-transformer and --seq-length"):
            self.run_main("--eval", "--load-checkpoint", path)
        self.assert_cleaned_up()

    def test_inference_failure_cleans_up(self):
        path = self.checkpoint({"agent_state_dict": ActorCriticMLP(self.env).state_dict()})
        self.env.failure = RuntimeError("lost connection")
        with self.assertRaisesRegex(RuntimeError, "lost connection"):
            self.run_main("--eval", "--load-checkpoint", path)
        self.assert_cleaned_up()
        self.assertIn("Evaluation failed: lost connection", self.output.getvalue())
        self.logger.finish.assert_called_once_with("failed", error=self.env.failure)
        self.env.finish_active_attempts.assert_called_once_with("error")

    def test_setup_failure_cleans_up_acquired_resources(self):
        self.env_factory.side_effect = RuntimeError("could not connect")
        with self.assertRaisesRegex(RuntimeError, "could not connect"):
            self.run_main()
        self.manager.shutdown.assert_called_once_with()
        self.writer.close.assert_called_once_with()

    def test_invalid_checkpoint_is_logged_as_failed(self):
        path = self.checkpoint({"invalid": True})
        with self.assertRaises(ValueError) as error:
            self.run_main("--load-checkpoint", path)
        self.logger.finish.assert_called_once_with("failed", error=error.exception)
        self.manager_factory.assert_not_called()

    def test_run_accepts_assigned_identity_and_reports_interrupt(self):
        run_id = uuid4()
        args = parse("--num-envs", "2", "--num-steps", "2", "--num-minibatches", "1",
                     "--total-timesteps", "8", "--update-epochs", "1")
        self.assertEqual(train.run(args, run_id=run_id, run_dir="runs/assigned"), "interrupted")
        self.assertIn(str(run_id), self.output.getvalue())
        self.assertEqual(self.writer_factory.call_args.args, ("runs/assigned",))
        self.assert_cleaned_up()

    def test_remaining_cleanup_runs_if_environment_close_fails(self):
        self.env.close.side_effect = RuntimeError("close failed")
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            self.run_main("--total-timesteps", "0")
        self.assert_cleaned_up()

    def test_training_updates_and_resumes_checkpoint(self):
        self.run_main("--seed", "42")
        self.assertEqual(len(self.env.actions), 2)
        self.assertTrue(any(not torch.equal(value, self.initial_states[0][name]) for name, value in self.agents[0].state_dict().items()))
        self.assertTrue(any(training and gradients and not deterministic for training, gradients, _, deterministic in self.policy_modes))
        first_checkpoint = copy.deepcopy(self.save.call_args.args[0])
        self.assertEqual(first_checkpoint["update"], 1)
        self.assertEqual(first_checkpoint["global_step"], 4)
        self.assertEqual(first_checkpoint["run_id"], str(self.logger.run_id))
        recorded = [race for entry in self.logger.record_races.call_args_list for race in entry.args[0]]
        self.assertEqual(len(recorded), 4)
        self.assertEqual({race["environment_index"] for race in recorded}, {0, 1})
        for race in recorded:
            self.assertIn(f"Race: {race['id']}", self.output.getvalue())
        self.logger.record_update.assert_called_once()
        self.logger.finish.assert_called_once_with("completed")
        self.assertTrue(first_checkpoint["optimizer_state_dict"]["state"])
        self.assert_cleaned_up()

        self.env = FakeEnv()
        self.save.reset_mock()
        self.writer.reset_mock()
        self.manager.reset_mock()
        path = self.checkpoint(first_checkpoint)
        # A resumed run executes four new steps in two seconds, not eight.
        with patch.object(train, "time", types.SimpleNamespace(
            time=lambda: 100, monotonic=Mock(side_effect=[100, 102]),
        )):
            self.run_main("--load-checkpoint", path, "--total-timesteps", "8")
        self.assertEqual(self.logger.record_update.call_args.args[0]["steps_per_second"], 2)
        self.assertEqual(len(self.env.actions), 2)
        resumed = self.save.call_args.args[0]
        self.assertEqual(resumed["update"], 2)
        self.assertEqual(resumed["global_step"], 8)
        for key, state in resumed["optimizer_state_dict"]["state"].items():
            self.assertEqual(state["step"].item(), first_checkpoint["optimizer_state_dict"]["state"][key]["step"].item() + 1)
        self.assertIn("Resuming from update 2 (global_step 4)", self.output.getvalue())
        self.assert_cleaned_up()

    def logged_learning_rates(self):
        return [entry.args[0]["learning_rate"] for entry in self.logger.record_update.call_args_list]

    def logged_scalars(self, tag):
        return [entry.args[1] for entry in self.writer.add_scalar.call_args_list if entry.args[0] == tag]

    def test_fixed_learning_rate_schedules(self):
        for schedule, expected in (("linear", [0.001, 0.0005]), ("constant", [0.001, 0.001])):
            with self.subTest(schedule=schedule):
                self.env = FakeEnv(max_steps=None)
                self.logger.record_update.reset_mock()
                self.run_main("--total-timesteps", "8", "--learning-rate", "0.001", "--lr-schedule", schedule)
                self.assertEqual(self.logged_learning_rates(), expected)
                self.assertNotIn("adaptive_lr", self.save.call_args.args[0])
                self.assertNotIn("adaptive_kl_ema", self.save.call_args.args[0])

    def test_adaptive_schedule_adjusts_between_updates(self):
        self.env = FakeEnv(max_steps=None)
        with patch.object(train, "_adapt_learning_rate", return_value=4e-4) as adapt:
            self.run_main("--total-timesteps", "8", "--learning-rate", "0.001", "--lr-schedule", "adaptive",
                          "--update-epochs", "2", "--final-desired-kl", "0.002")
        # Each update uses the rate chosen after the previous one.
        self.assertEqual(self.logged_learning_rates(), [0.001, 4e-4])
        update_kls = self.logged_scalars("losses/update_kl")
        first_ema = train._smooth_kl(None, update_kls[0])
        second_ema = train._smooth_kl(first_ema, update_kls[1])
        # Each rate is chosen against the next update's target, which reaches --final-desired-kl at the last update.
        self.assertEqual(adapt.call_args_list, [call(0.001, first_ema, 0.002, 1e-6, 1e-3),
                                                call(4e-4, second_ema, 0.002, 1e-6, 1e-3)])
        # With one minibatch per epoch, the final-epoch mean is the last minibatch's KL, not an all-epoch mean.
        self.assertEqual(update_kls, self.logged_scalars("losses/approx_kl"))
        self.assertTrue(all(kl > 0 for kl in update_kls))
        saved = self.save.call_args.args[0]
        self.assertEqual((saved["adaptive_lr"], saved["adaptive_kl_ema"]), (4e-4, second_ema))

    def test_resumed_learning_rate(self):
        agent = ActorCriticMLP(self.env)
        # Matches a behavioral cloning checkpoint, whose optimizer state carries lr=1e-3.
        pretrained = {"update": 0, "global_step": 0, "agent_state_dict": agent.state_dict(),
                      "optimizer_state_dict": torch.optim.Adam(agent.parameters(), lr=1e-3).state_dict()}
        for schedule, saved, expected in (
            ("adaptive", {"adaptive_lr": 2e-4}, 2e-4),
            ("adaptive", {"adaptive_lr": 1.0}, 1e-3),  # Clamped to --max-lr
            ("adaptive", {}, 5e-4),
            ("constant", {}, 5e-4),
        ):
            with self.subTest(schedule=schedule, saved=saved):
                self.env = FakeEnv()
                self.logger.record_update.reset_mock()
                path = self.checkpoint({**pretrained, **saved})
                self.run_main("--load-checkpoint", path, "--learning-rate", "5e-4", "--lr-schedule", schedule)
                self.assertEqual(self.logged_learning_rates(), [expected])

    def test_resumed_kl_average(self):
        agent = ActorCriticMLP(self.env)
        pretrained = {"update": 0, "global_step": 0, "agent_state_dict": agent.state_dict(),
                      "optimizer_state_dict": torch.optim.Adam(agent.parameters(), lr=5e-4).state_dict(),
                      "adaptive_lr": 2e-4}
        # Run 4's checkpoints have no average, so it restarts from the first update.
        for saved, expected in (({"adaptive_kl_ema": 0.015}, 0.015), ({}, None)):
            with self.subTest(saved=saved):
                self.env = FakeEnv()
                path = self.checkpoint({**pretrained, **saved})
                with patch.object(train, "_smooth_kl", wraps=train._smooth_kl) as smooth:
                    self.run_main("--load-checkpoint", path, "--learning-rate", "5e-4", "--lr-schedule", "adaptive")
                self.assertEqual(smooth.call_args.args[0], expected)


class EnvironmentCleanupTests(unittest.TestCase):
    def test_partial_connection_failure_closes_sockets(self):
        # Only space construction and the base class are needed to exercise
        # connection setup without installing Gymnasium or opening real sockets.
        gym = types.SimpleNamespace(vector=types.SimpleNamespace(VectorEnv=object))
        spaces = types.SimpleNamespace(Box=Mock(), MultiDiscrete=Mock())
        with patch.dict(sys.modules, {"gymnasium": gym, "gymnasium.spaces": spaces}):
            environment = load_module("environment_under_test", "src/environment.py")
        server = Mock()
        client = Mock()
        client.sendall.side_effect = BrokenPipeError("disconnected")
        server.accept.side_effect = [(client, ("127.0.0.1", 1234)), socket.timeout("connection timed out")]
        with patch.object(environment.socket, "socket", return_value=server), redirect_stdout(io.StringIO()):
            with self.assertRaises(socket.timeout):
                environment.MK64Env(2, "127.0.0.1", 54321)
        client.close.assert_called_once_with()
        server.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
