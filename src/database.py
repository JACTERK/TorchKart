"""Optional, best-effort PostgreSQL logging. No emulator dependencies.

Run ``python -m src.database migrate`` to explicitly apply schema migrations.
Runtime writes deliberately discard unavailable records rather than buffering.
"""

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from uuid import UUID, uuid4
import zlib


ROOT = Path(__file__).resolve().parents[1]
RETRY_SECONDS = 30


def utcnow():
    return datetime.now(timezone.utc)


def json_value(value):
    """Convert NumPy scalars and nonfinite diagnostics to valid JSON/SQL values."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def encode_actions(actions):
    """Compress a race's 4-byte actions (throttle, steering, drift, item) for race_inputs."""
    if not actions or len(actions) % 4:
        raise ValueError("Race inputs must be a nonempty sequence of 4-byte actions")
    return zlib.compress(bytes(actions))


def decode_actions(blob, steps):
    """Return the 4 * steps action bytes stored by encode_actions."""
    try:
        actions = zlib.decompress(blob)
    except zlib.error as error:
        raise ValueError("Race inputs are corrupt") from error
    if steps < 1 or len(actions) != 4 * steps:
        raise ValueError(f"Race inputs hold {len(actions)} bytes; expected {4 * steps}")
    return actions


@dataclass(frozen=True)
class DatabaseSettings:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 5432
    dbname: str = "torchkart"
    user: str = "torchkart"
    password: str = field(default="", repr=False)

    @classmethod
    def from_env(cls):
        from dotenv import load_dotenv

        # In particular, do not expand ${...} inside database passwords.
        load_dotenv(ROOT / ".env", override=False, interpolate=False)
        enabled = os.getenv("TORCHKART_DB_ENABLED", "false").lower().strip()
        if enabled not in {"true", "false", "1", "0", "yes", "no"}:
            raise ValueError("TORCHKART_DB_ENABLED must be true or false")
        if enabled in {"false", "0", "no"}:
            return cls()
        port = int(os.getenv("POSTGRES_PORT", "5432"))
        if not 1 <= port <= 65535:
            raise ValueError("POSTGRES_PORT must be between 1 and 65535")
        password = os.getenv("POSTGRES_PASSWORD", "")
        if not password:
            raise ValueError("POSTGRES_PASSWORD is required")
        return cls(True, os.getenv("POSTGRES_HOST", "127.0.0.1"), port,
                   os.getenv("POSTGRES_DB", "torchkart"),
                   os.getenv("POSTGRES_USER", "torchkart"), password)

    def connect(self):
        import psycopg

        return psycopg.connect(
            host=self.host, port=self.port, dbname=self.dbname,
            user=self.user, password=self.password, connect_timeout=3,
            options="-c statement_timeout=3000 -c lock_timeout=3000",
            keepalives_idle=5, keepalives_interval=1, keepalives_count=3,
            tcp_user_timeout=3000,
            autocommit=True,
        )


def migrate(connection):
    """Serialize and atomically apply numbered migrations, including on old volumes."""
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(847251904)")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """)
        applied = {row[0] for row in connection.execute("SELECT version FROM schema_migrations")}
        paths = sorted((ROOT / "migrations").glob("*.sql"))
        if applied - {path.name for path in paths}:
            raise RuntimeError("Database schema is newer than this checkout")
        for path in paths:
            if path.name not in applied:
                connection.execute(path.read_text(encoding="utf-8"))
                connection.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (path.name,))


REPLAY_FIELDS = ("run_id", "environment_index", "attempt_number", "outcome", "episode_steps",
                 "frame_skip", "actions", "final_state")


def load_race_replay(connection, race_id):
    """Return a race and its stored inputs (None when absent), or None for an unknown race."""
    row = connection.execute("""
        SELECT r.run_id, r.environment_index, r.attempt_number, r.outcome, r.episode_steps,
               i.frame_skip, i.actions, i.final_state
        FROM races r LEFT JOIN race_inputs i ON i.race_id = r.id
        WHERE r.id = %s
    """, (race_id,)).fetchone()
    return None if row is None else dict(zip(REPLAY_FIELDS, row))


def runtime_metadata(device):
    metadata = {"python": platform.python_version(), "platform": platform.platform(),
                "hostname": platform.node(), "device": str(device),
                "race_time_basis": "episode_steps * frame_skip / 60",
                "ppo_diagnostics_scope": "last_minibatch; explained_variance uses rollout"}
    for package in ("torch", "numpy", "gymnasium"):
        try:
            metadata[package] = version(package)
        except PackageNotFoundError:
            metadata[package] = None
    try:
        def git(*args):
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, timeout=2, text=True,
            ).strip()
        metadata.update(git_revision=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")))
    except (OSError, subprocess.SubprocessError):
        metadata.update(git_revision=None, git_dirty=None)
    return metadata


class NullRunLogger:
    """Carries checkpoint identity and counters even when database logging is off."""

    def __init__(self, run_id=None):
        self.run_id = run_id or uuid4()
        self.global_step = 0
        self.update_number = 0

    def progress(self, global_step, update_number=0):
        self.global_step = int(global_step)
        self.update_number = int(update_number)

    def record_races(self, records):
        pass

    def record_update(self, metrics):
        pass

    def finish(self, status, error=None, *, error_type=None, error_message=None):
        pass


class PostgresRunLogger(NullRunLogger):
    def __init__(self, settings, args, device, run_dir, checkpoint=None, run_id=None,
                 *, finalize_only=False, started_at=None):
        super().__init__(run_id)
        self.settings = settings
        self.connection = None
        self.retry_at = 0.0
        self.heartbeat_at = 0.0
        self.lost_races = 0
        self.lost_updates = 0
        self.lost_race_inputs = 0
        checkpoint = checkpoint or {}
        self.global_step = int(checkpoint.get("global_step", 0)) if not args.eval else 0
        self.update_number = int(checkpoint.get("update", 0)) if not args.eval else 0
        self.initial_global_step = self.global_step
        self.initial_update = self.update_number
        self.started_at = started_at or utcnow()
        self.ended_at = None
        self.status = "running"
        self.error_type = None
        self.error_message = None
        self.finalize_only = finalize_only
        self.mode = "evaluation" if args.eval else "training"
        self.config = json_value(dict(vars(args)))
        self.config.update(stack_size=args.seq_length if args.use_transformer else 8,
                           observation_features=14, action_dimensions=[3, 5, 2, 2])
        self.architecture = "transformer" if args.use_transformer else "mlp"
        self.run_dir = run_dir
        self.metadata = runtime_metadata(device)
        self.checkpoint = {"path": args.load_checkpoint, "source_run_id": checkpoint.get("run_id"),
                           "global_step": checkpoint.get("global_step"), "update": checkpoint.get("update")}
        try:
            self.source_run_id = UUID(str(checkpoint["run_id"]))
        except (KeyError, ValueError, TypeError):
            self.source_run_id = None
        if not finalize_only:
            self._write()

    def _sync_run(self):
        from psycopg.types.json import Jsonb

        # A supervisor knows the outcome, but never the child's latest counters.
        conflict = """
            ended_at = EXCLUDED.ended_at, last_seen_at = EXCLUDED.last_seen_at,
            status = EXCLUDED.status, error_type = EXCLUDED.error_type,
            error_message = EXCLUDED.error_message
        """
        if self.finalize_only:
            conflict += " WHERE runs.status = 'running'"
        else:
            conflict += """, global_step = EXCLUDED.global_step,
                update_number = EXCLUDED.update_number, lost_races = EXCLUDED.lost_races,
                lost_updates = EXCLUDED.lost_updates
            """
        self.connection.execute("""
            INSERT INTO runs (
                id, mode, config, seed, architecture, started_at, ended_at, last_seen_at,
                status, initial_global_step, global_step, initial_update, update_number,
                run_dir, source_run_id, checkpoint, metadata, lost_races, lost_updates,
                error_type, error_message
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
                (SELECT id FROM runs WHERE id = %s),%s,%s,%s,%s,%s,%s)
            ON CONFLICT (id) DO UPDATE SET
        """ + conflict, (self.run_id, self.mode, Jsonb(self.config), self.config["seed"], self.architecture,
              self.started_at, self.ended_at, utcnow(), self.status, self.initial_global_step,
              self.global_step, self.initial_update, self.update_number, self.run_dir,
              self.source_run_id, Jsonb(json_value(self.checkpoint)), Jsonb(self.metadata),
              self.lost_races, self.lost_updates, self.error_type, self.error_message))

    def _disconnect(self):
        if self.connection is not None:
            try:
                self.connection.close()
            except Exception:
                pass
            self.connection = None

    def _write(self, operation=None, *, races=0, updates=0):
        if time.monotonic() < self.retry_at:
            self.lost_races += races
            self.lost_updates += updates
            return
        try:
            reconnecting = self.retry_at > 0
            if self.connection is None:
                self.connection = self.settings.connect()
                migrate(self.connection)
            with self.connection.transaction():
                self._sync_run()
                if operation is not None:
                    operation()
            if reconnecting:
                print(f"Database logging restored. Lost/unconfirmed records: "
                      f"{self.lost_races} races, {self.lost_updates} updates.")
            self.retry_at = 0
            self.heartbeat_at = time.monotonic() + RETRY_SECONDS
        except Exception as error:
            self.lost_races += races
            self.lost_updates += updates
            self._disconnect()
            self.retry_at = time.monotonic() + RETRY_SECONDS
            # Exception messages can contain connection strings/passwords.
            print(f"WARNING: Database logging unavailable ({type(error).__name__}). "
                  "Continuing without these records; retrying in 30 seconds.")

    def progress(self, global_step, update_number=0):
        super().progress(global_step, update_number)
        if time.monotonic() >= self.heartbeat_at:
            self._write()

    def record_races(self, records):
        if not records:
            return

        def insert():
            rows = []
            for record in records:
                ep = record["episode"]
                rows.append(tuple(json_value(v) for v in (
                    record["id"], self.run_id, record["environment_index"], record["attempt_number"],
                    record["outcome"], record["started_at"], record["ended_at"],
                    record["wall_duration_seconds"], self.global_step,
                    self.update_number if self.mode == "training" else None,
                    ep["r"], ep["l"], ep.get("final_lap"), ep.get("race_time"),
                    ep.get("avg_speed"), ep["wall_hits"], ep.get("avg_progress_per_step"),
                    ep["drift_boosts"], ep["mushrooms_used"], ep["mushrooms_wasted"],
                )))
            with self.connection.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO races (
                        id, run_id, environment_index, attempt_number, outcome, started_at,
                        ended_at, wall_duration_seconds, global_step, update_number, reward,
                        episode_steps, final_lap, estimated_race_time_seconds, avg_speed,
                        wall_hits, avg_progress_per_step, drift_boosts, mushrooms_used, mushrooms_wasted
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                    ON CONFLICT (run_id, environment_index, attempt_number) DO NOTHING
                """, rows)
            self._insert_race_inputs(records)
        self._write(insert, races=len(records))

    def _insert_race_inputs(self, records):
        pending = [record for record in records if record.get("inputs")]
        if not pending:
            return
        try:
            rows = []
            for record in pending:
                inputs = record["inputs"]
                rows.append((record["id"], inputs["frame_skip"], encode_actions(inputs["actions"]),
                             inputs["final_state"]))
            # A savepoint: inputs that cannot be saved must not roll back their races.
            with self.connection.transaction(), self.connection.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO race_inputs (race_id, frame_skip, actions, final_state)
                    VALUES (%s,%s,%s,%s)
                    ON CONFLICT (race_id) DO NOTHING
                """, rows)
        except Exception as error:
            if self.connection.broken:
                raise  # The races cannot commit either, so _write must count them as lost
            if not self.lost_race_inputs:
                print(f"WARNING: Race inputs could not be saved ({type(error).__name__}). "
                      "Race results are still logged, but these races cannot be replayed.")
            self.lost_race_inputs += len(pending)

    def record_update(self, metrics):
        def insert():
            from psycopg.types.json import Jsonb

            fields = ("elapsed_seconds", "steps_per_second", "learning_rate", "policy_loss",
                      "value_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm", "explained_variance")
            self.connection.execute("""
                INSERT INTO training_updates (
                    run_id, update_number, global_step, recorded_at, elapsed_seconds,
                    steps_per_second, learning_rate, policy_loss, value_loss, entropy,
                    approx_kl, clip_fraction, grad_norm, explained_variance, head_entropies, checkpoint_path
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (run_id, update_number) DO NOTHING
            """, (self.run_id, self.update_number, self.global_step, utcnow(),
                  *(json_value(metrics[key]) for key in fields),
                  Jsonb(json_value(metrics["head_entropies"])), metrics.get("checkpoint_path")))
        self._write(insert, updates=1)

    def finish(self, status, error=None, *, error_type=None, error_message=None):
        self.status = status
        if error is not None:
            error_type, error_message = type(error).__name__, str(error)
        self.error_type = error_type
        self.error_message = error_message
        if error_message is not None:
            # Keep the database's credential-redaction policy for stored errors too.
            message = error_message.replace("\x00", "")
            for password in (getattr(self.settings, "password", None), os.getenv("POSTGRES_PASSWORD")):
                if isinstance(password, str) and password:
                    message = message.replace(password, "[redacted]")
            self.error_message = message[:2000]
        self.ended_at = utcnow()
        self._write()
        self._disconnect()
        if self.lost_races or self.lost_updates:
            print(f"Database logging lost/unconfirmed records: {self.lost_races} races, "
                  f"{self.lost_updates} updates. Outage records are not retried.")
        if self.lost_race_inputs:
            print(f"Inputs of {self.lost_race_inputs} logged races were not saved; they cannot be replayed.")


def create_run_logger(args, device, run_dir, checkpoint, run_id):
    try:
        settings = DatabaseSettings.from_env()
    except Exception as error:
        print(f"WARNING: Database configuration unavailable ({type(error).__name__}); "
              "logging disabled. Check .env and database dependencies.")
        return NullRunLogger(run_id)
    if not settings.enabled:
        return NullRunLogger(run_id)
    return PostgresRunLogger(settings, args, device, run_dir, checkpoint, run_id)


def finalize_managed_run(args, run_id, run_dir, started_at, status,
                         *, error_type=None, error_message=None):
    """Best-effort fallback after worker exit; preserve existing terminal records.

    Missing rows get the configuration known by the manager. Runtime device and
    checkpoint counters are unknown if the worker died before registering them.
    """
    logger = None
    try:
        settings = DatabaseSettings.from_env()
        if not settings.enabled:
            return
        logger = PostgresRunLogger(settings, args, "unknown", run_dir, run_id=run_id,
                                   finalize_only=True, started_at=started_at)
        logger.metadata["finalization_source"] = "manager"
        logger.finish(status, error_type=error_type, error_message=error_message)
    except Exception as error:
        print(f"WARNING: Could not finalize managed run ({type(error).__name__}). "
              "Check .env and PostgreSQL.")
    finally:
        if logger is not None:
            logger._disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["migrate"])
    parser.parse_args()
    try:
        settings = DatabaseSettings.from_env()
        if not settings.enabled:
            raise ValueError("Enable database logging in .env first")
        with settings.connect() as connection:
            migrate(connection)
    except Exception as error:
        parser.exit(1, f"Database migration failed ({type(error).__name__}). Check .env and PostgreSQL.\n")
    print("Database migrations applied.")


if __name__ == "__main__":
    main()
