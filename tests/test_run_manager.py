"""Supervisor checks run without Windows, emulators, or an application database."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import signal
import subprocess
import sys
import types
import unittest
from unittest.mock import MagicMock, Mock, call, patch
from uuid import uuid4

from src import run_manager as manager


class ArgumentTests(unittest.TestCase):
    def test_shared_training_flags_and_defaults(self):
        args = manager.parse_manager_args([
            "--num-runs", "3", "--num-envs", "8", "--num-steps", "16",
            "--num-minibatches", "4", "--use-transformer", "--seq-length", "64",
            "--load-checkpoint", "checkpoint with spaces.pth", "--learning-rate", "0.001",
            "--lr-schedule", "adaptive", "--desired-kl", "0.02",
            "--final-desired-kl", "0.002", "--kl-anneal-start", "0.65",
        ])
        self.assertEqual((args.num_runs, args.seed, args.random_seeds), (3, 0, False))
        self.assertEqual((args.batch_size, args.minibatch_size), (128, 32))
        self.assertTrue(args.use_transformer)
        self.assertEqual(args.load_checkpoint, "checkpoint with spaces.pth")
        self.assertEqual(args.learning_rate, 0.001)
        self.assertEqual((args.lr_schedule, args.desired_kl), ("adaptive", 0.02))
        self.assertEqual((args.final_desired_kl, args.kl_anneal_start), (0.002, 0.65))

    def test_invalid_cli_fails_before_starting_workers(self):
        for flags in ([], ["--num-runs", "0"], ["--num-runs", "-1"],
                      ["--num-runs", "1.5"], ["--num-runs", "x"],
                      ["--num-runs", "1", "--seed", "-1"],
                      ["--num-runs", "1", "--seed", str(2**32)],
                      ["--num-runs", "1", "--eval"],
                      ["--num-runs", str(2**32 + 1), "--random-seeds"]):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), \
                    patch.object(manager, "run_batch") as run:
                with self.assertRaises(SystemExit) as error:
                    manager.main(flags)
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.output = self.stack.enter_context(redirect_stdout(io.StringIO()))
        self.finalize = self.stack.enter_context(patch.object(manager, "finalize_managed_run"))
        self.execute = self.stack.enter_context(patch.object(manager, "execute_attempt", return_value=0))

    def run_batch(self, *flags):
        return manager.run_batch(manager.parse_manager_args(["--num-runs", "3", *flags]))

    def test_independent_identities_and_same_seed_and_checkpoint(self):
        with patch.object(manager.secrets, "randbits") as random:
            self.assertEqual(self.run_batch("--seed", "42", "--load-checkpoint", "source.pth"), 0)
        random.assert_not_called()
        payloads = [entry.args[0] for entry in self.execute.call_args_list]
        self.assertEqual(len(payloads), 3)
        self.assertEqual(len({item["run_id"] for item in payloads}), 3)
        self.assertEqual(len({item["run_dir"] for item in payloads}), 3)
        for payload in payloads:
            self.assertEqual(payload["args"]["seed"], 42)
            self.assertEqual(payload["args"]["load_checkpoint"], "source.pth")
            self.assertNotIn("num_runs", payload["args"])
        self.assertEqual(self.finalize.call_count, 3)
        self.assertIn("3 completed, 0 failed, 0 interrupted", self.output.getvalue())

    def test_random_seeds_override_seed_and_retry_collisions(self):
        with patch.object(manager.secrets, "randbits", side_effect=[0, 0, 2**32 - 1, 42]):
            self.assertEqual(self.run_batch("--random-seeds", "--seed", "77"), 0)
        self.assertEqual([entry.args[0]["args"]["seed"] for entry in self.execute.call_args_list], [0, 2**32 - 1, 42])

    def test_failed_attempt_counts_and_next_run_starts_after_finalization(self):
        events = []
        def execute(payload):
            events.append("execute")
            return [1, 0, 9][events.count("execute") - 1]
        self.execute.side_effect = execute
        self.finalize.side_effect = lambda *args, **kwargs: events.append("finalize")
        self.assertEqual(self.run_batch(), 1)
        self.assertEqual(events, ["execute", "finalize"] * 3)
        self.assertEqual([entry.args[4] for entry in self.finalize.call_args_list], ["failed", "completed", "failed"])
        self.assertIn("code 9", self.finalize.call_args.kwargs["error_message"])

    def test_launch_error_continues_but_containment_failure_stops(self):
        self.execute.side_effect = [OSError("could not start Python"), 0, 0]
        self.assertEqual(self.run_batch(), 1)
        self.assertEqual(self.execute.call_count, 3)
        self.execute.reset_mock(side_effect=True)
        self.execute.side_effect = manager.ContainmentError("cleanup failed")
        self.assertEqual(self.run_batch(), 1)
        self.assertEqual(self.execute.call_count, 1)

    def test_interrupt_stops_all_remaining_attempts(self):
        for result in (manager.INTERRUPTED, KeyboardInterrupt()):
            with self.subTest(result=result):
                self.execute.reset_mock()
                self.execute.side_effect = [0, result, 0]
                self.assertEqual(self.run_batch(), 130)
                self.assertEqual(self.execute.call_count, 2)
                self.assertEqual(self.finalize.call_args.args[4], "interrupted")

    def test_interrupt_between_attempts_creates_no_extra_record(self):
        with patch.object(manager, "uuid4", side_effect=[uuid4(), KeyboardInterrupt()]):
            self.assertEqual(self.run_batch(), 130)
        self.assertEqual(self.execute.call_count, 1)
        self.assertEqual(self.finalize.call_count, 1)

    def test_interrupt_during_finalization_is_honored_before_next_attempt(self):
        self.finalize.side_effect = lambda *args, **kwargs: signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        self.assertEqual(self.run_batch(), 130)
        self.assertEqual(self.execute.call_count, 1)
        self.assertEqual(self.finalize.call_count, 1)


class ProcessLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.job = Mock()
        self.job.name = "test-job"
        self.process = Mock()
        self.process.stdin = MagicMock()
        self.process.wait.return_value = 0
        self.process.poll.return_value = 0
        self.job_factory = self.stack.enter_context(patch.object(manager, "WindowsJob", return_value=self.job))
        self.popen = self.stack.enter_context(patch.object(manager.subprocess, "Popen", return_value=self.process))
        self.stack.enter_context(patch.object(manager.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True))
        self.stack.enter_context(patch.object(manager.signal, "CTRL_BREAK_EVENT", 1, create=True))

    def test_worker_uses_current_python_and_cleanup_precedes_return(self):
        events = []
        self.process.wait.side_effect = lambda **kwargs: events.append("wait") or 0
        self.job.terminate_and_wait.side_effect = lambda: events.append("terminate")
        self.job.close.side_effect = lambda: events.append("close")
        payload = {"args": {"seed": 4}, "run_id": str(uuid4())}
        self.assertEqual(manager.execute_attempt(payload), 0)
        command = self.popen.call_args.args[0]
        self.assertEqual(command[0], sys.executable)
        self.assertTrue(command[2].endswith("manage_runs.py"))
        self.assertEqual(command[-1], "--worker")
        actual = json.loads("".join(entry.args[0] for entry in self.process.stdin.write.call_args_list))
        self.assertEqual(actual, {**payload, "job_name": "test-job"})
        self.assertEqual(events, ["wait", "terminate", "wait", "close"])

    def test_ctrl_c_allows_graceful_exit_then_cleans_job(self):
        self.process.wait.side_effect = [KeyboardInterrupt(), 130, 130]
        self.process.poll.side_effect = [None, 130]
        self.assertEqual(manager.execute_attempt({}), 130)
        self.process.send_signal.assert_called_once_with(1)
        self.assertIn(call(timeout=30), self.process.wait.call_args_list)
        self.process.kill.assert_not_called()
        self.job.terminate_and_wait.assert_called_once()
        self.job.close.assert_called_once()

    def test_blocked_worker_is_forced_closed_after_interrupt_grace(self):
        self.process.wait.side_effect = [KeyboardInterrupt(), subprocess.TimeoutExpired("worker", 30), 1]
        self.process.poll.return_value = None
        self.assertEqual(manager.execute_attempt({}), 130)
        self.process.kill.assert_called_once()
        self.job.terminate_and_wait.assert_called_once()
        self.job.close.assert_called_once()

    def test_cleanup_failure_still_reaps_worker_and_closes_job(self):
        self.job.terminate_and_wait.side_effect = TimeoutError("still active")
        with self.assertRaises(manager.ContainmentError):
            manager.execute_attempt({})
        self.assertEqual(self.process.wait.call_count, 2)
        self.job.close.assert_called_once()

    def test_interrupt_during_cleanup_closes_job_before_propagating(self):
        self.job.terminate_and_wait.side_effect = lambda: signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        with self.assertRaises(KeyboardInterrupt):
            manager.execute_attempt({})
        self.job.close.assert_called_once()
        self.assertEqual(self.process.wait.call_count, 2)

    def test_failed_start_and_failed_job_attachment_cleanup(self):
        self.popen.side_effect = OSError("launch failed")
        with self.assertRaises(OSError):
            manager.execute_attempt({})
        self.job.terminate_and_wait.assert_called_once()
        self.job.close.assert_called_once()
        self.popen.side_effect = None
        self.process.wait.return_value = manager.CONTAINMENT_FAILURE
        with self.assertRaises(manager.ContainmentError):
            manager.execute_attempt({})
        self.assertEqual(self.job.close.call_count, 2)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(signal, "SIGBREAK", signal.SIGINT, create=True))
        self.stack.enter_context(patch.object(signal, "signal"))
        self.stack.enter_context(redirect_stderr(io.StringIO()))
        self.run = Mock(return_value="completed")
        self.stack.enter_context(patch.dict(sys.modules, {"src.train": types.SimpleNamespace(run=self.run)}))
        self.join = self.stack.enter_context(patch.object(manager, "join_job"))
        self.finalize = self.stack.enter_context(patch.object(manager, "finalize_managed_run"))
        self.payload = dict(args={"seed": 42}, run_id=str(uuid4()), run_dir="runs/test",
                            started_at=manager.utcnow().isoformat(), job_name="job")

    def worker(self):
        with patch.object(sys, "stdin", io.StringIO(json.dumps(self.payload))):
            return manager.worker_main()

    def test_worker_attaches_before_training(self):
        events = []
        self.join.side_effect = lambda name: events.append("attach")
        self.run.side_effect = lambda *args, **kwargs: events.append("train") or "completed"
        self.assertEqual(self.worker(), 0)
        self.assertEqual(events, ["attach", "train"])
        self.assertEqual(str(self.run.call_args.kwargs["run_id"]), self.payload["run_id"])

    def test_attachment_failure_never_enters_training(self):
        self.join.side_effect = OSError("access denied")
        self.assertEqual(self.worker(), manager.CONTAINMENT_FAILURE)
        self.run.assert_not_called()

    def test_failure_and_interrupt_have_distinct_exit_codes(self):
        self.run.side_effect = RuntimeError("bad checkpoint")
        self.assertEqual(self.worker(), 1)
        self.assertEqual(self.finalize.call_args.kwargs["error_type"], "RuntimeError")
        self.assertEqual(self.finalize.call_args.kwargs["error_message"], "bad checkpoint")
        self.run.side_effect = KeyboardInterrupt()
        self.assertEqual(self.worker(), 130)
        self.run.side_effect = None
        self.run.return_value = "interrupted"
        self.assertEqual(self.worker(), 130)


if __name__ == "__main__":
    unittest.main()
