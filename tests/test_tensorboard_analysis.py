"""Tests for the tensorboard-analysis skill's helper (.claude/skills/tensorboard-analysis/scripts/tblogs.py).

Event files are written with torch's SummaryWriter and train.py's own _log_episode, so the
parser is checked against the real tag order.
"""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
import importlib.util
import io
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".claude" / "skills" / "tensorboard-analysis"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tblogs = load_module("tblogs", SKILL / "scripts" / "tblogs.py")
# Keep tests independent of Gymnasium installation and Windows-only Win32 APIs.
with patch.dict(sys.modules, {
    "src.environment": types.SimpleNamespace(MK64Env=Mock()),
    "src.emulator_manager": types.SimpleNamespace(EmulatorManager=Mock()),
}):
    train = load_module("train_for_tblogs", ROOT / "src" / "train.py")

PARENT = "runs/MK64_PPO_1790000000_aaaaaaaa/checkpoint_update_2.pth"
CONFIG = {"num_envs": 2, "num_steps": 4, "batch_size": 8, "learning_rate": 0.00025,
          "lr_schedule": "adaptive", "desired_kl": 0.01, "eval": False, "use_transformer": True,
          "seq_length": 8, "load_checkpoint": PARENT, "seed": 0, "host": "127.0.0.1"}
# The update block of src/train.py's _train, in write order.
UPDATE_ORDER = ("charts/learning_rate", "charts/SPS", "losses/value_loss", "losses/policy_loss",
                "losses/entropy", "losses/approx_kl", "losses/update_kl", "losses/clipfrac",
                "charts/grad_norm", "losses/explained_variance", "entropy/throttle",
                "entropy/steering", "entropy/drift", "entropy/item")


def episode(reward_components, length, outcome="other", final_lap=0, speed=None):
    """An env._finish_attempt episode dict."""
    info = {"r": sum(reward_components.values()), "l": length, "final_lap": final_lap,
            "avg_speed": speed, "wall_hits": int(-reward_components.get("wall", 0)),
            "avg_progress_per_step": 0.5 if length else None,
            "stuck_termination": outcome == "stuck", "drift_boosts": 2 if outcome == "completed" else 0,
            "mushrooms_used": 3, "mushrooms_wasted": int(outcome == "stuck"),
            "reward_components": reward_components}
    if outcome == "completed":
        info["race_time"] = length * 4 / 60.0
    return info


COMPLETED = episode({"progress": 13.5, "time": -7.5, "wall": -1.0, "finish": 100.0, "stuck": 0.0},
                    30, "completed", final_lap=3, speed=40.0)
STUCK = episode({"progress": 0.0, "time": -10.0, "wall": 0.0, "finish": 0.0, "stuck": -20.0},
                40, "stuck", final_lap=1, speed=10.0)
RUN_END = episode({"progress": 0.0, "time": 0.0, "wall": 0.0, "finish": 0.0, "stuck": 0.0}, 0, final_lap=None)


def write_run(logdir, name, config, events=()):
    """Write a run like train.run: the text summaries, then ("episode", step, info) and
    ("update", step, update_kl) events in order."""
    writer = SummaryWriter(str(logdir / name))
    writer.add_text("run_id", f"{name[-8:]}-0000-4000-8000-000000000000")
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n%s" % (
        "\n".join(f"|{key}|{value}|" for key, value in config.items())))
    with redirect_stdout(io.StringIO()):
        for kind, step, data in events:
            if kind == "episode":
                train._log_episode(writer, data, 0, step)
            else:
                for tag in UPDATE_ORDER:
                    writer.add_scalar(tag, data if tag == "losses/update_kl" else 0.5, step)
    writer.close()
    return logdir / name


def recipe_queries():
    text = (SKILL / "reference" / "recipes.md").read_text(encoding="utf-8")
    return re.findall(r"```sql\n(.*?)```", text, re.S)


class TensorBoardAnalysisTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.temp = Path(directory.name)
        self.logdir = self.temp / "runs"
        patches = [patch.object(tblogs, "LOGDIR", self.logdir),
                   patch.object(tblogs, "CACHE_PATH", self.temp / "analysis" / "tblogs.sqlite"),
                   patch.object(tblogs.rundb, "OUTPUT_DIR", self.temp / "analysis")]
        for active in patches:
            active.start()
            self.addCleanup(active.stop)
        # A resumed training run (checkpoint update 2, batch 8): two races end at the same
        # step, then updates 3 and 4, then the attempt still running when training stopped.
        self.training = write_run(self.logdir, "MK64_PPO_1791000000_bbbbbbbb", CONFIG, [
            ("episode", 20, COMPLETED), ("episode", 20, STUCK), ("update", 24, 0.02),
            ("episode", 32, RUN_END), ("update", 32, 0.004)])
        (self.training / "checkpoint_update_4.pth").write_bytes(b"")
        self.evaluation = write_run(self.logdir, "MK64_EVAL_1791000100_cccccccc", dict(
            CONFIG, eval=True, load_checkpoint=f"runs/{self.training.name}/checkpoint_update_4.pth"),
            [("episode", 5, COMPLETED)])
        self.empty = write_run(self.logdir, "MK64_PPO_1791000200_dddddddd", dict(CONFIG, load_checkpoint=None))

    def connect(self):
        with redirect_stderr(io.StringIO()):
            connection = tblogs.connect()
        self.addCleanup(connection.close)
        return connection

    def main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = tblogs.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_episodes_are_rebuilt_in_write_order(self):
        connection = self.connect()
        rows = connection.execute("""
            SELECT episode, global_step, outcome, reward, episode_steps, final_lap,
                   estimated_race_time_seconds, avg_speed, wall_hits, stuck, drift_boosts, mushrooms_wasted
            FROM episodes WHERE run_id = 'bbbbbbbb' ORDER BY episode""").fetchall()
        self.assertEqual(rows, [(1, 20, "completed", 105.0, 30, 3, 2.0, 40.0, 1, 0, 2, 0),
                                (2, 20, "stuck", -30.0, 40, 1, None, 10.0, 0, 1, 0, 1),
                                (3, 32, "other", 0.0, 0, None, None, None, 0, 0, 0, 0)])
        components = connection.execute("SELECT component, value FROM reward_components "
                                        "WHERE run_id = 'bbbbbbbb' AND episode = 2 ORDER BY component").fetchall()
        self.assertEqual(components, [("finish", 0.0), ("progress", 0.0), ("stuck", -20.0),
                                      ("time", -10.0), ("wall", 0.0)])
        mismatched = connection.execute("""
            SELECT e.run_id, e.episode FROM episodes e JOIN reward_components c USING (run_id, episode)
            GROUP BY e.run_id, e.episode HAVING abs(e.reward - sum(c.value)) > 1e-4""").fetchall()
        self.assertEqual(mismatched, [])
        self.assertEqual(connection.execute("SELECT count(*) FROM scalars").fetchone()[0], 0)

    def test_updates_continue_the_checkpoint_numbering(self):
        connection = self.connect()
        rows = connection.execute("SELECT update_number, global_step, round(update_kl, 6), checkpoint_path "
                                  "FROM updates WHERE run_id = 'bbbbbbbb' ORDER BY update_number").fetchall()
        self.assertEqual([row[:3] for row in rows], [(3, 24, 0.02), (4, 32, 0.004)])
        self.assertIsNone(rows[0][3])
        self.assertTrue(rows[1][3].endswith(f"{self.training.name}/checkpoint_update_4.pth"))

    def test_runs_record_identity_config_and_lineage(self):
        connection = self.connect()
        rows = connection.execute("""
            SELECT id, full_id, mode, architecture, initial_global_step, global_step, updates, episodes,
                   checkpoints, last_checkpoint_update, source_run_id, config ->> 'learning_rate',
                   config ->> 'use_transformer', config ->> 'load_checkpoint'
            FROM runs ORDER BY id""").fetchall()
        self.assertEqual(rows[0][:11], ("bbbbbbbb", "bbbbbbbb-0000-4000-8000-000000000000", "training",
                                        "transformer", 16, 32, 2, 3, 1, 4, "aaaaaaaa"))
        self.assertAlmostEqual(rows[0][11], 0.00025)
        self.assertEqual(rows[0][12:], (1, PARENT))
        self.assertEqual(rows[1][:11], ("cccccccc", "cccccccc-0000-4000-8000-000000000000", "evaluation",
                                        "transformer", 0, 5, 0, 1, 0, None, "bbbbbbbb"))
        self.assertEqual(rows[2][:11], ("dddddddd", "dddddddd-0000-4000-8000-000000000000", "training",
                                        "transformer", None, 0, 0, 0, 0, None, None))

    def test_config_values_and_run_ids(self):
        config = tblogs.parse_config("|param|value|\n|-|-|\n|a|1|\n|b|0.5|\n|c|True|\n|d|None|\n"
                                     "|e|x|y|\n|f|nan|\n|g|-3|\n|h|127.0.0.1|")
        self.assertEqual(config, {"a": 1, "b": 0.5, "c": True, "d": None, "e": "x|y", "f": "nan",
                                  "g": -3, "h": "127.0.0.1"})
        self.assertIsNone(tblogs.parse_config(None))
        ids = tblogs.run_ids([Path("runs/MK64_PPO_1_aaaaaaaa"), Path("runs/MK64_EVAL_2_aaaaaaaa"),
                              Path("runs/MK64_PPO_3_bbbbbbbb"), Path("runs/custom")])
        self.assertEqual(list(ids.values()), ["MK64_PPO_1_aaaaaaaa", "MK64_EVAL_2_aaaaaaaa", "bbbbbbbb", "custom"])

    def test_cache_rereads_only_new_or_changed_runs(self):
        with patch.object(tblogs, "parse_run", wraps=tblogs.parse_run) as parse, redirect_stderr(io.StringIO()):
            tblogs.refresh()
            self.assertEqual(parse.call_count, 3)
            tblogs.refresh()
            self.assertEqual(parse.call_count, 3)
            # A second writer in the same directory adds a file, so only that run is re-read.
            write_run(self.logdir, self.evaluation.name, CONFIG, [("episode", 9, STUCK)])
            tblogs.refresh()
            self.assertEqual(parse.call_count, 4)
            shutil.rmtree(self.empty)
            tblogs.refresh()
            self.assertEqual(parse.call_count, 4)
            # An outdated cache format is rebuilt from scratch.
            with sqlite3.connect(tblogs.CACHE_PATH) as cache:
                cache.execute("UPDATE meta SET value = 'old' WHERE key = 'version'")
            cache.close()
            tblogs.refresh()
            self.assertEqual(parse.call_count, 6)
        connection = self.connect()
        self.assertEqual(connection.execute("SELECT id, episodes FROM runs ORDER BY id").fetchall(),
                         [("bbbbbbbb", 3), ("cccccccc", 2)])

    def test_truncated_and_corrupt_records_end_the_file(self):
        # A writer mid-flush leaves a partial record; a corrupt length or payload ends a file early.
        appends = {self.training: (100).to_bytes(8, "little") + b"\0\0\0\0partial",
                   self.evaluation: (1 << 40).to_bytes(8, "little") + b"\0" * 8,
                   self.empty: (5).to_bytes(8, "little") + b"\0" * 4 + b"\xff" * 5 + b"\0" * 4}
        for directory, data in appends.items():
            with open(next(directory.glob("events.out.tfevents.*")), "ab") as handle:
                handle.write(data)
        err = io.StringIO()
        with redirect_stderr(err):
            tblogs.refresh()
        self.assertEqual(err.getvalue().count("has a corrupt record"), 2)
        self.assertEqual(self.connect().execute("SELECT id, episodes FROM runs ORDER BY id").fetchall(),
                         [("bbbbbbbb", 3), ("cccccccc", 1), ("dddddddd", 0)])

    def test_queries_are_read_only_and_explain_mistakes(self):
        code, _, err = self.main("query", "DELETE FROM episodes")
        self.assertEqual(code, 1)
        self.assertIn("readonly database", err)
        code, _, err = self.main("query", "SELECT * FROM episodes WHERE run_id IN selected")
        self.assertEqual(code, 1)
        self.assertIn("(pass --run)", err)
        code, _, err = self.main("query", "ATTACH DATABASE ':memory:' AS other")
        self.assertEqual(code, 1)
        code, _, err = self.main("query", "SELECT percentile(reward, 2) FROM episodes")
        self.assertIn("0 <= p <= 1", err)
        code, _, err = self.main("query", "SELECT 1", "--run", "ffff")
        self.assertIn("No run matches 'ffff'", err)
        self.assertEqual(self.connect().execute("SELECT count(*) FROM episodes").fetchone()[0], 4)

    def test_aggregates(self):
        row = self.connect().execute("""
            SELECT median(x), percentile(x, 0.25), percentile(x, 1), stddev(x), median(NULL)
            FROM (SELECT 1 AS x UNION ALL SELECT 2 UNION ALL SELECT 3 UNION ALL SELECT 4 UNION ALL SELECT NULL)
        """).fetchone()
        self.assertEqual(row[:3], (2.5, 1.75, 4))
        self.assertAlmostEqual(row[3], 1.2909944, places=6)
        self.assertIsNone(row[4])

    def test_run_selection_and_parameters(self):
        connection = self.connect()
        params = tblogs.build_params(connection, ["bbbb", f"{self.evaluation.name}", "cccccccc-0000"],
                                     ["bucket=16", "tag=charts/x", "scale=1e6"])
        self.assertEqual(params, {"run": "bbbbbbbb", "bucket": 16, "tag": "charts/x", "scale": 1000000.0})
        self.assertEqual(connection.execute("SELECT run_id FROM selected ORDER BY 1").fetchall(),
                         [("bbbbbbbb",), ("cccccccc",)])
        with self.assertRaisesRegex(tblogs.AnalysisError, "name=value"):
            tblogs.build_params(connection, (), ["bucket"])

    def test_every_recipe_runs_with_supported_parameters(self):
        queries = recipe_queries()
        self.assertGreaterEqual(len(queries), 15)
        connection = self.connect()
        params = tblogs.build_params(connection, ["bbbbbbbb", "cccccccc"],
                                     ["bucket=16", "window=16", "tag=charts/x"])
        for query in queries:
            with self.subTest(query=query.splitlines()[0]):
                self.assertLessEqual(set(re.findall(r":(\w+)", query)), {"run", "bucket", "window", "tag"})
                columns, _ = tblogs.fetch(connection, query, params)
                self.assertTrue(columns)

    def test_commands_print_tables_and_write_outputs(self):
        code, out, err = self.main("runs")
        self.assertEqual(code, 0, err)
        row = next(line for line in out.splitlines() if line.startswith("| bbbbbbbb"))
        self.assertIn("| live |", row)
        self.assertIn("| 50 |", row)  # 1 completed of 2 decided; the run_end attempt is excluded.
        with patch.object(tblogs, "LIVE_WITHIN", timedelta(0)):
            code, out, _ = self.main("runs")
            self.assertIn("1 empty runs hidden", out)
            self.assertNotIn("| dddddddd", out)
            self.assertIn("| dddddddd | training | transformer | ended |", self.main("runs", "--all")[1])
        code, out, _ = self.main("tags", "bbbbbbbb")
        self.assertIn("| losses/update_kl | scalar | 2 | 24 | 32 | updates.update_kl |", out)
        code, out, _ = self.main("schema")
        self.assertIn("reward_components:", out)
        self.assertIn("| rewards/progress | scalar | 2 | 4 | reward_components (progress) |", out)
        sql = "SELECT global_step, reward FROM episodes WHERE run_id = :run"
        code, out, err = self.main("query", sql, "--run", "bbbb", "--csv", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(list((self.temp / "analysis").glob("*.csv"))), 1)
        self.assertEqual(len(list((self.temp / "analysis").glob("*.json"))), 1)
        png = self.temp / "chart.png"
        code, out, err = self.main("plot", sql, "--run", "bbbb", "--x", "global_step", "--y", "reward",
                                   "--out", str(png))
        self.assertEqual(code, 0, err)
        self.assertGreater(png.stat().st_size, 0)

    def test_run_status(self):
        now = datetime(2026, 10, 6, 12, tzinfo=timezone.utc)
        recent, old = (tblogs.utc_text((now - timedelta(minutes=m)).timestamp()) for m in (4, 6))
        self.assertEqual(tblogs.run_status(old, recent, now), "live")
        self.assertEqual(tblogs.run_status(old, old, now), "ended")
        self.assertEqual(tblogs.run_status(None, None, now), "ended")

    def test_parser_knows_every_tag_train_py_logs(self):
        source = (ROOT / "src" / "train.py").read_text(encoding="utf-8")
        literal = set(re.findall(r'add_scalar\(\s*"([^"]+)"', source))
        self.assertTrue(literal)
        self.assertLessEqual(literal, set(tblogs.EPISODE_TAGS) | set(tblogs.UPDATE_TAGS))
        self.assertEqual(set(re.findall(r'add_scalar\(\s*f"([^"{]+)\{', source)), {"rewards/", "entropy/"})
        heads = re.search(r"head_names = \[(.*?)\]", source).group(1)
        self.assertLessEqual({f"entropy/{head}" for head in re.findall(r'"(\w+)"', heads)}, set(tblogs.UPDATE_TAGS))
        self.assertEqual(set(re.findall(r'add_text\(\s*"([^"]+)"', source)), set(tblogs.TEXT_TAGS))
        self.assertEqual(set(UPDATE_ORDER), set(tblogs.UPDATE_TAGS))


if __name__ == "__main__":
    unittest.main()
