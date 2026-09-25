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
        self.assertEqual(self.connection.execute("SELECT count(*) FROM schema_migrations").fetchone()[0], 1)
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
            (migrations / "001_run_logging.sql").write_text("-- already applied", encoding="utf-8")
            (migrations / "002_broken.sql").write_text("CREATE TABLE rollback_probe (id INT); SELECT missing_column;", encoding="utf-8")
            with patch.object(database, "ROOT", root), self.assertRaises(self.psycopg.errors.UndefinedColumn):
                database.migrate(self.connection)
        self.assertIsNone(self.connection.execute("SELECT to_regclass('rollback_probe')").fetchone()[0])
        self.assertEqual(self.connection.execute("SELECT count(*) FROM schema_migrations").fetchone()[0], 1)


if __name__ == "__main__":
    unittest.main()
