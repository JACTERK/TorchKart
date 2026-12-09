"""Sequential training supervisor and private subprocess entrypoint."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import traceback
from uuid import UUID, uuid4

from src.args import build_parser, validate_args
from src.database import finalize_managed_run, utcnow
from src.windows_job import WindowsJob, join_job


CONTAINMENT_FAILURE = 125
INTERRUPTED = 130
INTERRUPT_GRACE_SECONDS = 30


class ContainmentError(RuntimeError):
    """The next run cannot safely start because process ownership is uncertain."""


def parse_manager_args(argv=None):
    parser = build_parser(include_eval=False)
    parser.description = "Repeat independent Mario Kart 64 training runs with fresh emulators"
    parser.add_argument("--num-runs", type=int, required=True,
                        help="Number of attempts, including failed runs, before exiting.")
    parser.add_argument("--random-seeds", action="store_true",
                        help="Generate a different random seed per attempt; overrides --seed.")
    args = parser.parse_args(argv)
    if args.num_runs < 1:
        parser.error("--num-runs must be a positive integer")
    if args.random_seeds and args.num_runs > 2**32:
        parser.error("--random-seeds supports at most 4294967296 distinct seeds")
    return validate_args(parser, args)


def next_seed(args, used):
    if not args.random_seeds:
        return args.seed
    while True:
        seed = secrets.randbits(32)
        if seed not in used:
            used.add(seed)
            return seed


@contextmanager
def _ignore_interrupts():
    """A second Ctrl+C must not bypass final process cleanup."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


@contextmanager
def _defer_interrupts():
    """Finish cleanup/logging, then honor Ctrl+C before starting another run."""
    interrupted = False

    def defer(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, defer)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
    if interrupted:
        raise KeyboardInterrupt


def _interrupt_worker(process):
    if process is None or process.poll() is not None:
        return
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
        process.wait(timeout=INTERRUPT_GRACE_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        # The job cleanup below handles a dead worker or a blocked training loop.
        pass


def execute_attempt(payload):
    """Return only after the worker and all owned emulators have exited."""
    try:
        job = WindowsJob()
    except Exception as error:
        raise ContainmentError(f"Could not create emulator job: {error}") from error
    process = None
    try:
        payload = {**payload, "job_name": job.name}
        # An absolute script path preserves the caller's relative ROM/checkpoint
        # paths without requiring PYTHONPATH or changing the working directory.
        process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve().parents[1] / "manage_runs.py"), "--worker"],
            stdin=subprocess.PIPE, text=True, encoding="utf-8",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        try:
            with process.stdin:
                json.dump(payload, process.stdin)
        except BrokenPipeError:
            pass
        result = process.wait()
        if result == CONTAINMENT_FAILURE:
            raise ContainmentError("Worker could not attach to its emulator job.")
        return result
    except KeyboardInterrupt:
        with _ignore_interrupts():
            _interrupt_worker(process)
        return INTERRUPTED
    finally:
        with _defer_interrupts():
            cleanup_errors = []
            try:
                job.terminate_and_wait()
            except Exception as error:
                cleanup_errors.append(error)
            try:
                # Also reap a worker that failed before attaching to the job.
                if process is not None:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=10)
            except Exception as error:
                cleanup_errors.append(error)
            try:
                job.close()
            except Exception as error:
                cleanup_errors.append(error)
            if cleanup_errors:
                raise ContainmentError(f"Could not verify emulator cleanup: {cleanup_errors[0]}") from cleanup_errors[0]


def run_batch(args):
    counts = {"completed": 0, "failed": 0, "interrupted": 0}
    used_seeds = set()
    interrupted = False
    try:
        for index in range(1, args.num_runs + 1):
            config = vars(args).copy()
            config.pop("num_runs")
            config.pop("random_seeds")
            config["seed"] = next_seed(args, used_seeds)
            run_args = argparse.Namespace(**config)
            run_id = uuid4()
            started_at = utcnow()
            run_dir = f"runs/MK64_PPO_{int(time.time())}_{str(run_id)[:8]}"
            payload = dict(args=config, run_id=str(run_id), run_dir=run_dir,
                           started_at=started_at.isoformat())
            print(f"\nRun {index}/{args.num_runs}: {run_id}, seed={run_args.seed}", flush=True)
            status = "failed"
            error_type = error_message = None
            stop = False
            try:
                code = execute_attempt(payload)
                if code == 0:
                    status = "completed"
                elif code == INTERRUPTED:
                    status = "interrupted"
                else:
                    error_type = "WorkerExit"
                    error_message = f"Worker exited with code {code}. See console output for details."
            except KeyboardInterrupt:
                status = "interrupted"
            except Exception as error:
                error_type, error_message = type(error).__name__, str(error)
                stop = isinstance(error, ContainmentError)
                print(f"Run failed: {error_message}", flush=True)
            finally:
                with _defer_interrupts():
                    finalize_managed_run(run_args, run_id, run_dir, started_at, status,
                                         error_type=error_type, error_message=error_message)
                    counts[status] += 1
                    print(f"Run {index}/{args.num_runs}: {status}", flush=True)
            if status == "interrupted":
                interrupted = True
                break
            if stop:
                break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        print("\nBatch finished: " + ", ".join(f"{count} {status}" for status, count in counts.items()), flush=True)
    if interrupted:
        return INTERRUPTED
    return 1 if counts["failed"] else 0


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


def worker_main():
    signal.signal(signal.SIGBREAK, _raise_interrupt)
    payload = None
    try:
        payload = json.load(sys.stdin)
        try:
            join_job(payload["job_name"])
        except Exception:
            traceback.print_exc()
            return CONTAINMENT_FAILURE
        # No training imports or emulator launches before job membership.
        from src.train import run

        status = run(argparse.Namespace(**payload["args"]),
                     run_id=UUID(payload["run_id"]), run_dir=payload["run_dir"])
        return INTERRUPTED if status == "interrupted" else 0
    except KeyboardInterrupt:
        return INTERRUPTED
    except Exception as error:
        traceback.print_exc()
        if payload is not None:
            finalize_managed_run(
                argparse.Namespace(**payload["args"]), UUID(payload["run_id"]),
                payload["run_dir"], datetime.fromisoformat(payload["started_at"]), "failed",
                error_type=type(error).__name__, error_message=str(error),
            )
        return 1


def main(argv=None):
    args = parse_manager_args(argv)
    if os.name != "nt":
        print("Managed emulator runs require native Windows Python.", file=sys.stderr)
        return 1
    return run_batch(args)


if __name__ == "__main__":
    raise SystemExit(worker_main() if sys.argv[1:] == ["--worker"] else main())
