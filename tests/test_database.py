"""Database unit tests; set TORCHKART_TEST_DATABASE_URL for isolated-schema integration tests."""

from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

from src import database


MIGRATION_COUNT = len(list((database.ROOT / "migrations").glob("*.sql")))


def run_args(**overrides):
    args = dict(eval=False, seed=42, use_transformer=False, seq_length=8,
                load_checkpoint=None, num_envs=2, frame_skip=4, learning_rate=0.001)
    args.update(overrides)
    return SimpleNamespace(**args)


def race(index=0, attempt=1, outcome="completed"):
    episode = dict(r=12.5, l=600, final_lap=3, avg_speed=52.0, wall_hits=2,
                   avg_progress_per_step=1.2, drift_boosts=4, mushrooms_used=3, mushrooms_wasted=1)
    if outcome == "completed":
        episode["race_time"] = 40.0
    return dict(id=uuid4(), environment_index=index, attempt_number=attempt, outcome=outcome,
                started_at=datetime.now(timezone.utc), ended_at=datetime.now(timezone.utc),
                wall_duration_seconds=5.0, episode=episode)


def replayable_race(actions=bytes([1, 2, 0, 0, 2, 4, 1, 1]), frame_skip=4, **overrides):
    record = race(**overrides)
    record["episode"]["l"] = len(actions) // 4
    record["inputs"] = dict(frame_skip=frame_skip, actions=actions, final_state=bytes(range(50)))
    return record


def update_metrics():
    return dict(elapsed_seconds=10.0, steps_per_second=400, learning_rate=0.001,
                policy_loss=-0.2, value_loss=0.3, entropy=0.7, approx_kl=0.01,
                clip_fraction=0.1, grad_norm=0.5, explained_variance=0.8,
                head_entropies={"throttle": 0.2, "steering": 0.3, "drift": 0.4, "item": 0.5},
                checkpoint_path="runs/example/checkpoint_update_1.pth")


class SettingsTests(unittest.TestCase):
    def test_root_dotenv_and_environment_precedence(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            (root / ".env").write_text(
                "TORCHKART_DB_ENABLED=true\nPOSTGRES_HOST=localhost\nPOSTGRES_PORT=5544\n"
                "POSTGRES_DB=experiment\nPOSTGRES_USER=runner\nPOSTGRES_PASSWORD='private ${UNSET} # value'\n",
                encoding="utf-8",
            )
            # The current working directory is intentionally not the .env directory.
            with patch.object(database, "ROOT", root):
                settings = database.DatabaseSettings.from_env()
                self.assertTrue(settings.enabled)
                self.assertEqual(settings.port, 5544)
                self.assertEqual(settings.password, "private ${UNSET} # value")
                self.assertNotIn(settings.password, repr(settings))
                os.environ["POSTGRES_PORT"] = "5545"
                self.assertEqual(database.DatabaseSettings.from_env().port, 5545)

    def test_unconfigured_and_explicitly_disabled_never_connect(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(database, "ROOT", Path(directory)), \
                patch.dict(os.environ, {}, clear=True), patch.object(database.DatabaseSettings, "connect") as connect:
            logger = database.create_run_logger(run_args(), "cpu", "runs/test", None, uuid4())
            self.assertIsInstance(logger, database.NullRunLogger)
            logger.progress(10)
            logger.record_races([race()])
            logger.record_update(update_metrics())
            logger.finish("completed")
            os.environ.update(TORCHKART_DB_ENABLED="false", POSTGRES_PORT="invalid")
            self.assertFalse(database.DatabaseSettings.from_env().enabled)
            connect.assert_not_called()

    def test_invalid_config_warns_without_exposing_values(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(database, "ROOT", Path(directory)), \
                patch.dict(os.environ, {"TORCHKART_DB_ENABLED": "true", "POSTGRES_PORT": "secret-value"}, clear=True), \
                redirect_stdout(io.StringIO()) as output:
            logger = database.create_run_logger(run_args(), "cpu", "runs/test", None, uuid4())
            self.assertIsInstance(logger, database.NullRunLogger)
            self.assertIn("WARNING", output.getvalue())
            self.assertNotIn("secret-value", output.getvalue())


class OutageTests(unittest.TestCase):
    def test_parent_finalization_is_optional_and_best_effort(self):
        settings = Mock(enabled=False)
        with patch.object(database.DatabaseSettings, "from_env", return_value=settings):
            database.finalize_managed_run(run_args(), uuid4(), "runs/test", database.utcnow(), "failed")
        settings.connect.assert_not_called()
        settings.enabled = True
        settings.connect.side_effect = OSError("password=private-secret")
        with patch.object(database.DatabaseSettings, "from_env", return_value=settings), \
                patch.object(database, "runtime_metadata", return_value={}), \
                redirect_stdout(io.StringIO()) as output:
            database.finalize_managed_run(run_args(), uuid4(), "runs/test", database.utcnow(), "failed")
        self.assertIn("WARNING", output.getvalue())
        self.assertNotIn("private-secret", output.getvalue())

    def test_cooldown_discards_records_then_reconnects(self):
        settings = Mock()
        connection = MagicMock()
        settings.connect.side_effect = [OSError("password=secret"), connection]
        with patch.object(database, "runtime_metadata", return_value={}), \
                patch.object(database.time, "monotonic", return_value=0) as clock, \
                redirect_stdout(io.StringIO()) as output:
            logger = database.PostgresRunLogger(settings, run_args(), "cpu", "runs/test")
            logger.record_races([race(), race(index=1)])
            logger.record_update(update_metrics())
            clock.return_value = 29
            logger.progress(100, 1)
            self.assertEqual(settings.connect.call_count, 1)
            self.assertEqual((logger.lost_races, logger.lost_updates), (2, 1))
            clock.return_value = 30
            logger.progress(200, 2)
            logger.record_races([race(attempt=2)])
            self.assertEqual(settings.connect.call_count, 2)
            self.assertEqual(connection.cursor.return_value.__enter__.return_value.executemany.call_count, 1)
            self.assertIn("restored", output.getvalue())
            self.assertNotIn("secret", output.getvalue())
            logger.finish("completed")
            connection.close.assert_called_once()


class RaceInputTests(unittest.TestCase):
    def setUp(self):
        # Run writes without psycopg: only race SQL and transactions are under test.
        self.enterContext(patch.object(database.PostgresRunLogger, "_sync_run"))
        self.enterContext(patch.object(database, "runtime_metadata", return_value={}))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.connection = MagicMock(broken=False)
        self.cursor = self.connection.cursor.return_value.__enter__.return_value
        settings = Mock()
        settings.connect.return_value = self.connection
        self.logger = database.PostgresRunLogger(settings, run_args(), "cpu", "runs/test")

    def track_transaction_depth(self):
        """Record each executemany with the number of transaction blocks open around it."""
        depth, statements = [0], []

        def enter():
            depth[0] += 1

        def exit(*exc_info):
            depth[0] -= 1
            return False

        block = self.connection.transaction.return_value
        block.__enter__.side_effect = enter
        block.__exit__.side_effect = exit
        self.cursor.executemany.side_effect = lambda sql, rows: statements.append(
            ("race_inputs" if "race_inputs" in sql else "races", depth[0]))
        return statements

    def test_action_codec_round_trip_and_validation(self):
        for steps in (1, 61, 1400):
            with self.subTest(steps=steps):
                actions = bytes(i % 5 for i in range(4 * steps - 1)) + b"\xff"
                self.assertEqual(database.decode_actions(database.encode_actions(actions), steps), actions)
        blob = database.encode_actions(bytes(8))
        for bad, steps in ((blob, 1), (blob, 3), (blob, 0), (b"not zlib", 2), (blob[:-3], 2)):
            with self.subTest(blob=bad, steps=steps), self.assertRaises(ValueError):
                database.decode_actions(bad, steps)
        for actions in (b"", b"\x01\x02\x03", bytes(6)):
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                database.encode_actions(actions)

    def test_inputs_join_the_race_transaction(self):
        statements = self.track_transaction_depth()
        self.logger.record_races([race()])
        # Races without inputs (older code paths, zero-step attempts) add no statement or savepoint
        self.assertEqual(statements, [("races", 1)])
        record = replayable_race(index=1)
        self.logger.record_races([race(attempt=2), record])
        # A savepoint inside the races' transaction
        self.assertEqual(statements[1:], [("races", 1), ("race_inputs", 2)])
        sql, rows = self.cursor.executemany.call_args.args
        self.assertIn("INSERT INTO race_inputs", sql)
        self.assertIn("ON CONFLICT (race_id) DO NOTHING", sql)
        (race_id, frame_skip, blob, final_state), = rows
        self.assertEqual((race_id, frame_skip, final_state), (record["id"], 4, bytes(range(50))))
        self.assertEqual(database.decode_actions(blob, 2), record["inputs"]["actions"])
        self.assertEqual((self.logger.lost_races, self.logger.lost_race_inputs), (0, 0))

    def test_inputs_failure_keeps_races_and_hides_error_text(self):
        self.cursor.executemany.side_effect = [None, RuntimeError("password=secret")] * 2
        self.logger.record_races([replayable_race()])
        self.logger.record_races([replayable_race(attempt=2)])
        self.assertEqual((self.logger.lost_races, self.logger.lost_race_inputs), (0, 2))
        self.assertEqual(self.logger.retry_at, 0)
        self.connection.close.assert_not_called()
        self.logger.finish("completed")
        output = self.output.getvalue()
        self.assertEqual(output.count("WARNING"), 1)
        self.assertIn("RuntimeError", output)
        self.assertNotIn("secret", output)
        self.assertIn("Inputs of 2 logged races were not saved", output)

    def test_lost_connection_during_inputs_counts_the_races(self):
        def drop_connection(sql, rows):
            if "race_inputs" in sql:
                self.connection.broken = True
                raise RuntimeError("server closed the connection unexpectedly")

        self.cursor.executemany.side_effect = drop_connection
        self.logger.record_races([replayable_race(), replayable_race(index=1)])
        # The races' transaction cannot commit on a broken connection
        self.assertEqual((self.logger.lost_races, self.logger.lost_race_inputs), (2, 0))
        self.assertGreater(self.logger.retry_at, 0)
        self.connection.close.assert_called_once()
        self.assertIn("Database logging unavailable (RuntimeError)", self.output.getvalue())
        self.assertNotIn("still logged", self.output.getvalue())


@unittest.skipUnless(os.getenv("TORCHKART_TEST_DATABASE_URL"), "Set TORCHKART_TEST_DATABASE_URL to run PostgreSQL tests")
class PostgresIntegrationTests(unittest.TestCase):
    def setUp(self):
        import psycopg
        from psycopg import sql

        self.psycopg = psycopg
        self.sql = sql
        self.uri = os.environ["TORCHKART_TEST_DATABASE_URL"]
        self.schema = "torchkart_test_" + uuid4().hex
        self.admin = psycopg.connect(self.uri, autocommit=True)
        self.admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.addCleanup(self.cleanup_schema)
        self.connection = self.connect()
        self.addCleanup(self.connection.close)
        self.settings = SimpleNamespace(connect=self.connect)
        self.metadata_patch = patch.object(database, "runtime_metadata", return_value={"device": "cpu"})
        self.metadata_patch.start()
        self.addCleanup(self.metadata_patch.stop)

    def connect(self):
        connection = self.psycopg.connect(self.uri, autocommit=True)
        connection.execute(self.sql.SQL("SET search_path TO {}").format(self.sql.Identifier(self.schema)))
        return connection

    def cleanup_schema(self):
        self.admin.execute(self.sql.SQL("DROP SCHEMA {} CASCADE").format(self.sql.Identifier(self.schema)))
        self.admin.close()

    def logger(self, args=None, checkpoint=None):
        logger = database.PostgresRunLogger(self.settings, args or run_args(), "cpu", "runs/test", checkpoint)
        self.addCleanup(logger._disconnect)
        self.assertIsNotNone(logger.connection, "Database logger failed to initialize")
        return logger

    def test_migrations_records_constraints_and_lineage(self):
        logger = self.logger()
        database.migrate(self.connection)
        self.assertEqual(self.connection.execute("SELECT count(*) FROM schema_migrations").fetchone()[0], MIGRATION_COUNT)
        logger.progress(4000, 1)
        records = [race(), race(index=1), race(attempt=2, outcome="stuck")]
        logger.record_races(records)
        logger.record_races(records)
        logger.record_update(update_metrics())
        logger.record_update(update_metrics())
        logger.finish("completed")
        self.assertEqual(self.connection.execute("SELECT count(*) FROM races").fetchone()[0], 3)
        self.assertEqual(self.connection.execute("SELECT count(*) FROM training_updates").fetchone()[0], 1)
        completed = self.connection.execute(
            "SELECT estimated_race_time_seconds FROM races WHERE run_id = %s AND outcome = 'completed'",
            (logger.run_id,),
        ).fetchall()
        self.assertEqual(completed, [(40.0,), (40.0,)])
        stored = self.connection.execute("SELECT config, status, ended_at FROM runs WHERE id = %s", (logger.run_id,)).fetchone()
        self.assertEqual(stored[0]["stack_size"], 8)
        self.assertNotIn("POSTGRES_PASSWORD", stored[0])
        self.assertEqual(stored[1], "completed")
        self.assertIsNotNone(stored[2].tzinfo)
        checkpoint = {"run_id": str(logger.run_id), "global_step": 4000, "update": 1}
        child = self.logger(checkpoint=checkpoint)
        evaluation = self.logger(run_args(eval=True), checkpoint)
        legacy = self.logger(checkpoint={"global_step": 4, "update": 1})
        missing = self.logger(checkpoint={**checkpoint, "run_id": str(uuid4())})
        for current, parent, initial in ((child, logger.run_id, 4000), (evaluation, logger.run_id, 0),
                                         (legacy, None, 4), (missing, None, 4000)):
            row = self.connection.execute("SELECT source_run_id, initial_global_step FROM runs WHERE id = %s", (current.run_id,)).fetchone()
            self.assertEqual(row, (parent, initial))
        with self.assertRaises(self.psycopg.errors.ForeignKeyViolation):
            self.connection.execute("UPDATE races SET run_id = %s", (uuid4(),))
        with self.assertRaises(self.psycopg.errors.CheckViolation):
            self.connection.execute("UPDATE races SET estimated_race_time_seconds = NULL WHERE outcome = 'completed'")

    def test_loss_after_disconnect_then_recovery_and_restart_connection(self):
        logger = self.logger()
        logger.progress(10, 1)
        logger.record_races([race()])
        logger.connection.close()  # Simulate a connection lost during a running experiment.
        with redirect_stdout(io.StringIO()):
            logger.record_races([race(attempt=2)])
            self.assertEqual(logger.lost_races, 1)
            logger.retry_at = 0
            logger.record_races([race(attempt=3)])
            logger.finish("interrupted")
        with self.connect() as fresh:
            self.assertEqual(fresh.execute("SELECT attempt_number FROM races ORDER BY attempt_number").fetchall(), [(1,), (3,)])
            self.assertEqual(fresh.execute("SELECT status, lost_races FROM runs").fetchone(), ("interrupted", 1))

    def test_migration_failure_rolls_back(self):
        database.migrate(self.connection)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            migrations = root / "migrations"
            migrations.mkdir()
            for path in (database.ROOT / "migrations").glob("*.sql"):
                (migrations / path.name).write_text("-- already applied", encoding="utf-8")
            (migrations / "999_broken.sql").write_text("CREATE TABLE rollback_probe (id INT); SELECT missing_column;", encoding="utf-8")
            with patch.object(database, "ROOT", root), self.assertRaises(self.psycopg.errors.UndefinedColumn):
                database.migrate(self.connection)
        self.assertIsNone(self.connection.execute("SELECT to_regclass('rollback_probe')").fetchone()[0])
        self.assertEqual(self.connection.execute("SELECT count(*) FROM schema_migrations").fetchone()[0], MIGRATION_COUNT)

    def test_error_columns_upgrade_existing_runs(self):
        # Simulate a database created by the previous checkout.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "migrations").mkdir()
            (root / "migrations" / "001_run_logging.sql").write_text(
                (database.ROOT / "migrations" / "001_run_logging.sql").read_text(), encoding="utf-8",
            )
            with patch.object(database, "ROOT", root):
                database.migrate(self.connection)
        legacy_id = uuid4()
        self.connection.execute("""
            INSERT INTO runs (id, mode, config, seed, architecture, started_at, last_seen_at,
                              status, initial_global_step, global_step, initial_update,
                              update_number, run_dir, checkpoint, metadata)
            VALUES (%s, 'training', '{}', 42, 'mlp', now(), now(), 'completed',
                    0, 100, 0, 1, 'runs/legacy', '{}', '{}')
        """, (legacy_id,))
        database.migrate(self.connection)
        self.assertEqual(self.connection.execute(
            "SELECT status, global_step, error_type, error_message FROM runs WHERE id = %s", (legacy_id,),
        ).fetchone(), ("completed", 100, None, None))
        logger = self.logger()
        logger.finish("failed", error=ValueError("bad checkpoint"))
        self.assertEqual(self.connection.execute(
            "SELECT status, error_type, error_message FROM runs WHERE id = %s", (logger.run_id,),
        ).fetchone(), ("failed", "ValueError", "bad checkpoint"))

    def test_parent_finalization_preserves_counters_lineage_and_terminal_errors(self):
        source = self.logger()
        logger = self.logger(checkpoint={"run_id": str(source.run_id), "global_step": 4000, "update": 1})
        logger.progress(8000, 2)
        logger._write()
        with patch.object(database.DatabaseSettings, "from_env", return_value=SimpleNamespace(enabled=True, connect=self.connect)):
            database.finalize_managed_run(run_args(), logger.run_id, "runs/fallback", database.utcnow(), "failed",
                                         error_type="WorkerExit", error_message="Worker exited with code 1")
        self.assertEqual(self.connection.execute(
            "SELECT status, global_step, update_number, initial_global_step, source_run_id, run_dir FROM runs WHERE id = %s",
            (logger.run_id,),
        ).fetchone(), ("failed", 8000, 2, 4000, source.run_id, "runs/test"))
        # Parent retries cannot replace the worker's more precise terminal error.
        logger.finish("failed", error=RuntimeError("specific failure"))
        with patch.object(database.DatabaseSettings, "from_env", return_value=SimpleNamespace(enabled=True, connect=self.connect)):
            database.finalize_managed_run(run_args(), logger.run_id, "runs/fallback", database.utcnow(), "interrupted")
        self.assertEqual(self.connection.execute(
            "SELECT status, error_type, error_message FROM runs WHERE id = %s", (logger.run_id,),
        ).fetchone(), ("failed", "RuntimeError", "specific failure"))

    def test_parent_creates_missing_record_and_redacts_bounded_error(self):
        run_id = uuid4()
        settings = SimpleNamespace(enabled=True, connect=self.connect, password="private-password")
        with patch.object(database.DatabaseSettings, "from_env", return_value=settings):
            database.finalize_managed_run(run_args(seed=99), run_id, "runs/fallback", database.utcnow(), "failed",
                                         error_type="ImportError", error_message="private-password\x00 " + "x" * 3000)
        row = self.connection.execute(
            "SELECT status, seed, error_type, error_message, metadata FROM runs WHERE id = %s", (run_id,),
        ).fetchone()
        self.assertEqual(row[:3], ("failed", 99, "ImportError"))
        self.assertTrue(row[3].startswith("[redacted] "))
        self.assertEqual(len(row[3]), 2000)
        self.assertEqual(row[4]["finalization_source"], "manager")

    def count(self, table):
        return self.connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]

    def test_race_inputs_round_trip_idempotently_and_cascade(self):
        logger = self.logger()
        logger.progress(10, 1)
        record, plain = replayable_race(), race(index=1)
        logger.record_races([record, plain])
        logger.record_races([record, plain])
        self.assertEqual((self.count("races"), self.count("race_inputs"), logger.lost_race_inputs), (2, 1, 0))
        stored = database.load_race_replay(self.connection, record["id"])
        self.assertEqual({key: value for key, value in stored.items() if key != "actions"}, dict(
            run_id=logger.run_id, environment_index=0, attempt_number=1, outcome="completed",
            episode_steps=2, frame_skip=4, final_state=bytes(range(50))))
        self.assertEqual(database.decode_actions(stored["actions"], stored["episode_steps"]), record["inputs"]["actions"])
        self.assertIsNone(database.load_race_replay(self.connection, plain["id"])["actions"])
        self.assertIsNone(database.load_race_replay(self.connection, uuid4()))
        self.connection.execute("DELETE FROM races WHERE id = %s", (record["id"],))
        self.assertEqual(self.count("race_inputs"), 0)

    def test_rejected_inputs_never_lose_races(self):
        logger = self.logger()
        record = replayable_race(frame_skip=300)  # Violates the frame_skip CHECK on the server
        with redirect_stdout(io.StringIO()):
            logger.record_races([record])
        self.assertEqual((logger.lost_races, logger.lost_race_inputs), (0, 1))
        self.assertEqual((self.count("races"), self.count("race_inputs")), (1, 0))

    def test_lost_connection_during_inputs_counts_the_races(self):
        logger = self.logger()
        encode = database.encode_actions
        terminated = []

        def terminate_then_encode(actions):
            if not terminated:
                # Waits up to 5 s for the logger's backend to exit
                terminated.append(self.admin.execute("SELECT pg_terminate_backend(%s, 5000)",
                                                     (logger.connection.info.backend_pid,)).fetchone()[0])
            return encode(actions)

        with patch.object(database, "encode_actions", terminate_then_encode), \
                redirect_stdout(io.StringIO()) as output:
            logger.record_races([replayable_race(), replayable_race(index=1)])
        self.assertEqual(terminated, [True])
        self.assertEqual((logger.lost_races, logger.lost_race_inputs), (2, 0))
        self.assertGreater(logger.retry_at, 0)
        self.assertNotIn("still logged", output.getvalue())
        self.assertEqual(self.count("races"), 0)

    def test_replay_query_reports_missing_inputs_table(self):
        # A database migrated by an older checkout
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "migrations").mkdir()
            for name in ("001_run_logging.sql", "002_run_errors.sql"):
                (root / "migrations" / name).write_text(
                    (database.ROOT / "migrations" / name).read_text(encoding="utf-8"), encoding="utf-8")
            with patch.object(database, "ROOT", root):
                database.migrate(self.connection)
        with self.assertRaises(self.psycopg.errors.UndefinedTable):
            database.load_race_replay(self.connection, uuid4())


if __name__ == "__main__":
    unittest.main()
