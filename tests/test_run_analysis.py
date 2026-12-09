"""Tests for the run-analysis skill's read-only helper (.claude/skills/run-analysis/scripts/rundb.py).

Set TORCHKART_TEST_DATABASE_URL for the isolated-schema PostgreSQL tests.
"""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID, uuid4

from src import database
from tests.test_database import race, replayable_race, run_args, update_metrics

SKILL = database.ROOT / ".claude" / "skills" / "run-analysis"
spec = importlib.util.spec_from_file_location("rundb", SKILL / "scripts" / "rundb.py")
rundb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rundb)


def run_uuid(prefix):
    return UUID(f"{prefix:08x}-0000-4000-8000-000000000000")


def recipe_queries():
    text = (SKILL / "reference" / "recipes.md").read_text(encoding="utf-8")
    return re.findall(r"```sql\n(.*?)```", text, re.S)


class FormattingTests(unittest.TestCase):
    def test_markdown_table_formats_cells_and_truncates(self):
        run = UUID("5b11a3fd-0000-4000-8000-000000000000")
        rows = [(run, 116.2000001, None, "a|b", 24969216.0, {"k": 1}),
                (run, 0.00025, True, "x", 3, [1])]
        table = rundb.markdown_table(("run", "t", "n", "s", "steps", "j"), rows, limit=1)
        lines = table.splitlines()
        self.assertEqual(lines[0], "| run | t | n | s | steps | j |")
        self.assertEqual(lines[2], '| 5b11a3fd | 116.2 |  | a\\|b | 24969216 | {"k":1} |')
        self.assertEqual(len([line for line in lines if line.startswith("| 5b11")]), 1)
        self.assertIn("_2 rows; showing the first 1._", table)
        self.assertIn("_1 row._", rundb.markdown_table(("a",), [(1,)]))
        self.assertEqual(rundb.format_cell(datetime(2026, 10, 6, 2, 45, 9)), "2026-10-06 02:45")

    def test_effective_status_marks_old_heartbeats_stale(self):
        now = datetime(2026, 10, 6, 12, tzinfo=timezone.utc)
        self.assertEqual(rundb.effective_status("running", now - timedelta(seconds=40), now), "running")
        self.assertEqual(rundb.effective_status("running", now - timedelta(minutes=6), now), "stale")
        self.assertEqual(rundb.effective_status("failed", now - timedelta(days=1), now), "failed")

    def test_runs_table_hides_empty_dead_runs_unless_requested(self):
        now = datetime(2026, 10, 6, 12, tzinfo=timezone.utc)
        columns = ("run", "status", "last_seen_at", "steps", "races")
        rows = [("live", "running", now, 0, 0), ("dead", "running", now - timedelta(hours=1), 0, 0),
                ("failed", "failed", now, 0, 0), ("old", "running", now - timedelta(hours=1), 50, 3)]
        out_columns, kept, hidden = rundb.runs_table(columns, rows, now=now)
        self.assertEqual(out_columns, ["run", "status", "steps", "races"])
        self.assertEqual(kept, [("live", "running", 0, 0), ("old", "stale", 50, 3)])
        self.assertEqual(hidden, 2)
        self.assertEqual(len(rundb.runs_table(columns, rows, show_all=True, now=now)[1]), 4)

    def test_output_paths_are_slugged_under_analysis(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(rundb, "OUTPUT_DIR", Path(directory) / "a"):
            path = rundb.output_path("Race time: 5b11a3fd vs c729!", "png", datetime(2026, 10, 6, 16, 42, 11))
            self.assertEqual(path, Path(directory) / "a" / "20261006-164211-race-time-5b11a3fd-vs-c729.png")
            self.assertTrue(path.parent.is_dir())
        self.assertEqual(rundb.slugify("!!!"), "result")

    def test_number_helpers(self):
        self.assertEqual(rundb.rolling_mean([1, 2, 3, 4], 2), [1, 1.5, 2.5, 3.5])
        self.assertEqual([rundb.human_number(v) for v in (2_500_000, 250_000, 12)], ["2.5M", "250k", "12"])


class GroupingTests(unittest.TestCase):
    columns = ("run_id", "step", "a", "b")

    def test_series_are_sorted_and_nulls_skipped(self):
        first, second = run_uuid(2), run_uuid(1)
        rows = [(first, 1, 10, None), (second, 1, 20, None), (first, 2, None, None), (first, 3, 30, None)]
        groups = rundb.group_points(self.columns, rows, "step", ["a"], "run_id")
        self.assertEqual(list(groups), [rundb.short_id(second), rundb.short_id(first)])
        self.assertEqual(groups[rundb.short_id(first)], ([1, 3], [10, 30]))
        both = rundb.group_points(self.columns, [(first, 1, 1, 2)], "step", ["a", "b"], None)
        self.assertEqual(list(both), ["a", "b"])
        hist = rundb.group_points(self.columns, [(first, None, 5, None)], None, ["a"], None)
        self.assertEqual(hist, {"a": ([None], [5])})

    def test_unknown_columns_and_too_many_series_are_errors(self):
        with self.assertRaisesRegex(rundb.AnalysisError, "'missing' is not in the result"):
            rundb.group_points(self.columns, [], "missing", ["a"], None)
        rows = [(run_uuid(i), 1, 1, 1) for i in range(9)]
        with self.assertRaisesRegex(rundb.AnalysisError, "9 series is too many"):
            rundb.group_points(self.columns, rows, "step", ["a"], "run_id")


class IdAndParameterTests(unittest.TestCase):
    def test_prefix_resolution(self):
        run = uuid4()
        with patch.object(rundb, "fetch", return_value=(["id"], [(run,)])) as fetch:
            self.assertEqual(rundb.resolve_id(None, "runs", " 5B11A3FD "), run)
            self.assertEqual(fetch.call_args.args[2], ("5b11a3fd%",))
        with patch.object(rundb, "fetch", return_value=(["id"], [])):
            with self.assertRaisesRegex(rundb.AnalysisError, "No run id starts with"):
                rundb.resolve_id(None, "runs", "abcd")
        with patch.object(rundb, "fetch", return_value=(["id"], [(uuid4(),), (uuid4(),)])):
            with self.assertRaisesRegex(rundb.AnalysisError, "matches several races"):
                rundb.resolve_id(None, "races", "abcd")
        for bad in ("zz", "abc", "1234'; DROP"):
            with self.assertRaisesRegex(rundb.AnalysisError, "not a UUID"):
                rundb.resolve_id(None, "runs", bad)

    def test_build_params_binds_runs_and_named_values(self):
        first, second = uuid4(), uuid4()
        with patch.object(rundb, "resolve_id", side_effect=[first, second]):
            params = rundb.build_params(None, ["aaaa", "bbbb"], ["bucket=1000000"])
        self.assertEqual(params, {"run": first, "runs": [first, second], "bucket": "1000000"})
        self.assertEqual(rundb.build_params(None), {})
        with self.assertRaisesRegex(rundb.AnalysisError, "name=value"):
            rundb.build_params(None, (), ["bucket"])

    def test_disabled_database_is_a_clear_error(self):
        with patch.object(rundb.DatabaseSettings, "from_env", return_value=database.DatabaseSettings()):
            with self.assertRaisesRegex(rundb.AnalysisError, "TORCHKART_DB_ENABLED=true"):
                rundb.connect()

    def test_action_distribution(self):
        rows = rundb.action_distribution(bytes([1, 0, 1, 0, 1, 4, 0, 1]))
        self.assertIn(("throttle", 1, "forward", 2, 100.0), rows)
        self.assertIn(("steering", 0, "hard left", 1, 50.0), rows)
        self.assertEqual(len(rows), 3 + 5 + 2 + 2)
        with self.assertRaisesRegex(rundb.AnalysisError, "Invalid steering"):
            rundb.action_distribution(bytes([0, 5, 0, 0]))

    def test_every_recipe_uses_only_supported_parameters(self):
        queries = recipe_queries()
        self.assertGreaterEqual(len(queries), 10)
        for query in queries:
            self.assertLessEqual(set(re.findall(r"%\((\w+)\)s", query)), {"run", "runs", "bucket"})


@unittest.skipUnless(os.getenv("TORCHKART_TEST_DATABASE_URL"), "Set TORCHKART_TEST_DATABASE_URL to run PostgreSQL tests")
class PostgresAnalysisTests(unittest.TestCase):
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
        settings = SimpleNamespace(enabled=True, connect=self.connect)
        patches = [patch.object(database, "runtime_metadata", return_value={"device": "cpu"}),
                   patch.object(rundb.DatabaseSettings, "from_env", return_value=settings)]
        for active in patches:
            active.start()
            self.addCleanup(active.stop)
        logger = database.PostgresRunLogger(settings, run_args(), "cpu", "runs/test")
        self.addCleanup(logger._disconnect)
        logger.progress(4000, 1)
        self.replayable = replayable_race(index=1)
        logger.record_races([race(), self.replayable, race(attempt=2, outcome="stuck"),
                             race(attempt=3, outcome="run_end")])
        logger.record_update(update_metrics())
        logger.finish("completed")
        self.run_id = logger.run_id

    def connect(self):
        connection = self.psycopg.connect(self.uri, autocommit=True)
        connection.execute(self.sql.SQL("SET search_path TO {}").format(self.sql.Identifier(self.schema)))
        return connection

    def cleanup_schema(self):
        self.admin.execute(self.sql.SQL("DROP SCHEMA {} CASCADE").format(self.sql.Identifier(self.schema)))
        self.admin.close()

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), patch("sys.stderr", err):
            code = rundb.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def table_exists(self, name):
        return self.admin.execute("SELECT to_regclass(%s)", (f"{self.schema}.{name}",)).fetchone()[0] is not None

    def test_writes_are_rejected_and_rolled_back(self):
        code, _, err = self.main("query", "DELETE FROM races")
        self.assertEqual(code, 1)
        self.assertIn("read-only transaction", err)
        # Even a statement that turns read-only off cannot persist anything.
        code, _, _ = self.main("query", "SET transaction_read_only = off; CREATE TABLE leaked (i int)")
        self.assertEqual(code, 0)
        self.assertFalse(self.table_exists("leaked"))
        self.assertEqual(self.admin.execute(self.sql.SQL("SELECT count(*) FROM {}.races").format(
            self.sql.Identifier(self.schema))).fetchone()[0], 4)

    def test_runs_overview_reports_completion_rate(self):
        code, out, _ = self.main("runs")
        self.assertEqual(code, 0, out)
        row = next(line for line in out.splitlines() if line.startswith(f"| {rundb.short_id(self.run_id)}"))
        self.assertIn("| completed |", row)
        self.assertIn("| 66.7 |", row)  # 2 completed of 3 decided; run_end is excluded.

    def test_every_recipe_runs(self):
        connection = rundb.connect()
        self.addCleanup(connection.close)
        params = rundb.build_params(connection, [str(self.run_id)[:8]], ["bucket=1000"])
        for query in recipe_queries():
            with self.subTest(query=query.splitlines()[0]):
                columns, _ = rundb.fetch(connection, query, params)
                self.assertTrue(columns)

    def test_query_export_plot_and_actions(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(rundb, "OUTPUT_DIR", Path(directory)):
            sql = "SELECT global_step, estimated_race_time_seconds FROM races WHERE run_id = %(run)s"
            code, out, err = self.main("query", sql, "--run", str(self.run_id)[:8], "--csv", "--json")
            self.assertEqual(code, 0, err)
            self.assertEqual(len(list(Path(directory).glob("*.csv"))), 1)
            self.assertEqual(len(list(Path(directory).glob("*.json"))), 1)
            png = Path(directory) / "chart.png"
            code, out, err = self.main("plot", sql, "--run", str(self.run_id), "--x", "global_step",
                                       "--y", "estimated_race_time_seconds", "--out", str(png))
            self.assertEqual(code, 0, err)
            self.assertGreater(png.stat().st_size, 0)
            code, out, err = self.main("actions", str(self.replayable["id"])[:8])
            self.assertEqual(code, 0, err)
            self.assertIn("| throttle | 1 | forward | 1 | 50 |", out)


if __name__ == "__main__":
    unittest.main()
