# /// script
# requires-python = ">=3.11"
# dependencies = ["tensorboard>=2.12", "matplotlib>=3.8"]
# ///
"""Read-only analysis helper for TorchKart's TensorBoard event logs.

Run from the repository root with ``uv run .claude/skills/tensorboard-analysis/scripts/tblogs.py``.
Every command first syncs a SQLite cache (``analysis/tblogs.sqlite``) with the event files
under ``runs/``, re-reading only new or changed runs, then queries the cache through a
read-only connection. Event files are only ever read. Tables, charts and exports come from
the run-analysis skill's ``rundb.py``, so both helpers present results the same way.
"""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import importlib.util
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import struct
import sys
import time

_spec = importlib.util.spec_from_file_location(
    "rundb", Path(__file__).resolve().parents[2] / "run-analysis" / "scripts" / "rundb.py")
rundb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rundb)

AnalysisError = rundb.AnalysisError
LOGDIR = rundb.ROOT / "runs"
CACHE_PATH = rundb.ROOT / "analysis" / "tblogs.sqlite"
CACHE_VERSION = "1"  # Bump when parsing or the schema changes; old caches are rebuilt.
LIVE_WITHIN = timedelta(minutes=5)  # SummaryWriter flushes about every 2 minutes.
MAX_RECORD_BYTES = 64 << 20  # A larger length means a corrupt record header.
RUN_DIR = re.compile(r"MK64_(PPO|EVAL)_\d+_([0-9a-f]{8})")
CHECKPOINT = re.compile(r"checkpoint_update_(\d+)\.pth")

# Tags written by src/train.py, in write order. charts/episodic_return starts each
# episode (_log_episode) and charts/learning_rate starts each update.
EPISODE_START, UPDATE_START, REWARD_PREFIX = "charts/episodic_return", "charts/learning_rate", "rewards/"
EPISODE_TAGS = {
    "charts/episodic_return": "reward",
    "charts/episodic_length": "episode_steps",
    "charts/final_lap": "final_lap",
    "charts/avg_speed": "avg_speed",
    "charts/wall_hits_per_episode": "wall_hits",
    "charts/avg_progress_per_step": "avg_progress_per_step",
    "charts/stuck_termination": "stuck",
    "charts/drift_boosts": "drift_boosts",
    "charts/mushrooms_used": "mushrooms_used",
    "charts/mushrooms_wasted": "mushrooms_wasted",
    "charts/completed_race_time": "estimated_race_time_seconds",
}
INTEGER_COLUMNS = {"episode_steps", "final_lap", "wall_hits", "stuck", "drift_boosts",
                   "mushrooms_used", "mushrooms_wasted"}
UPDATE_TAGS = {
    "charts/learning_rate": "learning_rate",
    "charts/SPS": "steps_per_second",
    "losses/value_loss": "value_loss",
    "losses/policy_loss": "policy_loss",
    "losses/entropy": "entropy",
    "losses/approx_kl": "approx_kl",
    "losses/update_kl": "update_kl",
    "losses/clipfrac": "clip_fraction",
    "charts/grad_norm": "grad_norm",
    "losses/explained_variance": "explained_variance",
    "entropy/throttle": "entropy_throttle",
    "entropy/steering": "entropy_steering",
    "entropy/drift": "entropy_drift",
    "entropy/item": "entropy_item",
}
TEXT_TAGS = {"run_id": "runs.full_id", "hyperparameters": "runs.config"}

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE sources (dir TEXT PRIMARY KEY, run_id TEXT NOT NULL, fingerprint TEXT NOT NULL);
CREATE TABLE runs (
    id TEXT PRIMARY KEY, full_id TEXT, dir TEXT NOT NULL, mode TEXT, architecture TEXT,
    started_at TEXT, last_event_at TEXT, last_write_at TEXT, initial_global_step INTEGER,
    global_step INTEGER, updates INTEGER, episodes INTEGER, checkpoints INTEGER,
    last_checkpoint_update INTEGER, source_run_id TEXT, config TEXT);
CREATE TABLE episodes (
    run_id TEXT NOT NULL, episode INTEGER NOT NULL, global_step INTEGER, wall_time REAL,
    outcome TEXT, reward REAL, episode_steps INTEGER, final_lap INTEGER,
    estimated_race_time_seconds REAL, avg_speed REAL, wall_hits INTEGER,
    avg_progress_per_step REAL, stuck INTEGER, drift_boosts INTEGER, mushrooms_used INTEGER,
    mushrooms_wasted INTEGER, PRIMARY KEY (run_id, episode));
CREATE INDEX episodes_by_outcome ON episodes (run_id, outcome, global_step);
CREATE TABLE reward_components (
    run_id TEXT NOT NULL, episode INTEGER NOT NULL, component TEXT NOT NULL, value REAL,
    PRIMARY KEY (run_id, episode, component));
CREATE TABLE updates (
    run_id TEXT NOT NULL, update_number INTEGER NOT NULL, global_step INTEGER, wall_time REAL,
    learning_rate REAL, steps_per_second REAL, policy_loss REAL, value_loss REAL, entropy REAL,
    approx_kl REAL, update_kl REAL, clip_fraction REAL, grad_norm REAL, explained_variance REAL,
    entropy_throttle REAL, entropy_steering REAL, entropy_drift REAL, entropy_item REAL,
    checkpoint_path TEXT, PRIMARY KEY (run_id, update_number));
CREATE TABLE scalars (
    run_id TEXT NOT NULL, tag TEXT NOT NULL, global_step INTEGER, wall_time REAL, value REAL);
CREATE INDEX scalars_by_tag ON scalars (run_id, tag, global_step);
CREATE TABLE tags (
    run_id TEXT NOT NULL, tag TEXT NOT NULL, kind TEXT, events INTEGER, first_step INTEGER,
    last_step INTEGER, stored_in TEXT, PRIMARY KEY (run_id, tag));
"""
RUN_TABLES = ("episodes", "reward_components", "updates", "scalars", "tags")


def warn(message):
    print(f"warning: {message}", file=sys.stderr)


def utc_text(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def parse_utc(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)


def display_path(path):
    """A path relative to the repository root when inside it, with forward slashes."""
    path = Path(path).resolve()
    try:
        return path.relative_to(rundb.ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def typed(text):
    """Turn a logged str(value) back into a bool, None, int, finite float or text."""
    if text in ("True", "False"):
        return text == "True"
    if text == "None":
        return None
    if re.fullmatch(r"[+-]?\d+", text):
        return int(text)
    try:
        number = float(text)
    except ValueError:
        return text
    return number if math.isfinite(number) else text


def parse_config(text):
    """Parse train.py's `|param|value|` hyperparameters table into typed values."""
    if text is None:
        return None
    config = {}
    for line in text.splitlines()[2:]:
        if len(line) > 2 and line[0] == line[-1] == "|" and "|" in line[1:-1]:
            key, value = line[1:-1].split("|", 1)
            config[key] = typed(value)
    return config


def read_events(path):
    """Yield (wall_time, step, tag, value) for each scalar or text summary in an event file.

    Event files are TFRecord streams: an 8-byte length, a 4-byte CRC of the length, an Event
    protobuf, then a 4-byte CRC of the payload. CRCs aren't checked. A truncated last record
    (a writer mid-flush) ends the file quietly. Events without summaries yield tag None.
    """
    try:
        from google.protobuf.message import DecodeError
        from tensorboard.compat.proto.event_pb2 import Event
    except ImportError:
        raise AnalysisError("The tensorboard package is missing: run this helper with `uv run`, or "
                            "`pip install tensorboard`.") from None
    with open(path, "rb", buffering=1 << 20) as handle:
        while True:
            header = handle.read(12)
            if len(header) < 12:
                return
            (length,) = struct.unpack_from("<Q", header)
            if length > MAX_RECORD_BYTES:
                warn(f"{display_path(path)} has a corrupt record; ignoring the rest of the file.")
                return
            body = handle.read(length + 4)
            if len(body) < length + 4:
                return
            try:
                event = Event.FromString(body[:length])
            except DecodeError:
                warn(f"{display_path(path)} has a corrupt record; ignoring the rest of the file.")
                return
            if not event.summary.value:
                yield event.wall_time, event.step, None, None
            for value in event.summary.value:
                kind = value.WhichOneof("value")
                if kind == "simple_value":
                    yield event.wall_time, event.step, value.tag, value.simple_value
                elif kind == "tensor":
                    tensor = value.tensor
                    if value.metadata.plugin_data.plugin_name == "text" and tensor.string_val:
                        yield event.wall_time, event.step, value.tag, tensor.string_val[0].decode("utf-8", "replace")
                    elif tensor.float_val or tensor.double_val:
                        yield event.wall_time, event.step, value.tag, float((tensor.float_val or tensor.double_val)[0])


def parse_run(directory, files, run_id):
    """Rebuild one run's rows from its event files, following src/train.py's write order.

    Several episodes can share a global_step, so episodes and updates are grouped by the
    position of their start tag, not by step. An event that doesn't fit the open group
    (another step, or a tag the group already has) goes to `scalars` with unknown tags.
    """
    episodes, updates, scalars, texts, inventory = [], [], [], {}, {}
    episode = update = first_time = last_time = None
    max_step = 0
    for path in files:
        for wall_time, step, tag, value in read_events(path):
            first_time = wall_time if first_time is None else min(first_time, wall_time)
            last_time = wall_time if last_time is None else max(last_time, wall_time)
            if tag is None:
                continue
            if isinstance(value, str):
                name = tag.removesuffix("/text_summary")
                texts[name] = value
                kind, stored = "text", TEXT_TAGS.get(name, "not stored")
            else:
                kind, max_step = "scalar", max(max_step, step)
                if tag == EPISODE_START:
                    episode = {"run_id": run_id, "episode": len(episodes) + 1, "global_step": step,
                               "wall_time": wall_time}
                    episodes.append(episode)
                elif tag == UPDATE_START:
                    update = {"run_id": run_id, "global_step": step, "wall_time": wall_time}
                    updates.append(update)
                if tag in UPDATE_TAGS:
                    group, key, stored = update, UPDATE_TAGS[tag], f"updates.{UPDATE_TAGS[tag]}"
                elif tag in EPISODE_TAGS:
                    group, key, stored = episode, EPISODE_TAGS[tag], f"episodes.{EPISODE_TAGS[tag]}"
                elif tag.startswith(REWARD_PREFIX):
                    group, key, stored = episode, tag, f"reward_components ({tag[len(REWARD_PREFIX):]})"
                else:
                    group = None
                if group is not None and group["global_step"] == step and key not in group:
                    group[key] = value
                else:
                    scalars.append({"run_id": run_id, "tag": tag, "global_step": step,
                                    "wall_time": wall_time, "value": value})
                    stored = "scalars"
            entry = inventory.setdefault(tag, {"run_id": run_id, "tag": tag, "kind": kind, "events": 0,
                                               "first_step": step, "last_step": step, "stored_in": []})
            entry["events"] += 1
            entry["first_step"], entry["last_step"] = min(entry["first_step"], step), max(entry["last_step"], step)
            if stored not in entry["stored_in"]:
                entry["stored_in"].append(stored)

    components = []
    for row in episodes:
        for key in [key for key in row if key.startswith(REWARD_PREFIX)]:
            components.append({"run_id": run_id, "episode": row["episode"],
                               "component": key[len(REWARD_PREFIX):], "value": row.pop(key)})
        for column in INTEGER_COLUMNS & row.keys():
            row[column] = round(row[column]) if math.isfinite(row[column]) else None
        row["outcome"] = ("completed" if row.get("estimated_race_time_seconds") is not None
                          else "stuck" if row.get("stuck") else "other")
    for entry in inventory.values():
        entry["stored_in"] = " + ".join(entry["stored_in"])

    config = parse_config(texts.get("hyperparameters"))
    settings = config or {}
    match = RUN_DIR.search(directory.name)
    if isinstance(settings.get("eval"), bool):
        mode = "evaluation" if settings["eval"] else "training"
    else:
        mode = {"PPO": "training", "EVAL": "evaluation"}.get(match.group(1)) if match else None
    architecture = None
    if isinstance(settings.get("use_transformer"), bool):
        architecture = "transformer" if settings["use_transformer"] else "mlp"

    # Checkpoints and logged updates share the PPO update number, global_step / batch_size,
    # when every run in a resume chain used the same batch size. Otherwise count from 1.
    batch = settings.get("batch_size") if isinstance(settings.get("batch_size"), int) else None
    first_step = updates[0]["global_step"] if updates else None
    offset, initial_step = 0, (0 if mode == "evaluation" else None)
    if batch and first_step is not None and first_step >= batch:
        initial_step = first_step - batch
        if first_step % batch == 0:
            offset = first_step // batch - 1
    saved = {int(m.group(1)) for p in directory.glob("checkpoint_update_*.pth")
             if (m := CHECKPOINT.fullmatch(p.name))}
    for number, row in enumerate(updates, start=offset + 1):
        row["update_number"] = number
        row["checkpoint_path"] = (f"{display_path(directory)}/checkpoint_update_{number}.pth"
                                  if number in saved else None)

    # A resumed training run starts past step 0. Evaluation always loads its checkpoint.
    parent = RUN_DIR.search(str(settings.get("load_checkpoint") or ""))
    resumed = mode == "evaluation" or initial_step is None or initial_step > 0
    run = {
        "id": run_id, "full_id": texts.get("run_id"), "dir": display_path(directory), "mode": mode,
        "architecture": architecture,
        "started_at": utc_text(first_time) if first_time is not None else None,
        "last_event_at": utc_text(last_time) if last_time is not None else None,
        "last_write_at": utc_text(max(path.stat().st_mtime for path in files)),
        "initial_global_step": initial_step, "global_step": max_step, "updates": len(updates),
        "episodes": len(episodes), "checkpoints": len(saved),
        "last_checkpoint_update": max(saved, default=None),
        "source_run_id": parent.group(2) if parent and resumed else None,
        "config": json.dumps(config) if config is not None else None,
    }
    return {"runs": [run], "episodes": episodes, "reward_components": components, "updates": updates,
            "scalars": scalars, "tags": list(inventory.values())}


def discover(logdir):
    """Map each run directory under logdir to its event files, sorted by name."""
    runs = {}
    for path in sorted(Path(logdir).glob("*/events.out.tfevents.*")):
        if path.is_file():
            runs.setdefault(path.parent, []).append(path)
    return runs


def run_ids(directories):
    """The 8-character run id ending each directory name, or the whole name when it has
    none or another directory shares it."""
    candidates = {d: (m.group(2) if (m := RUN_DIR.search(d.name)) else d.name) for d in directories}
    counts = Counter(candidates.values())
    return {d: c if counts[c] == 1 else d.name for d, c in candidates.items()}


def fingerprint(directory, files):
    """Changes whenever an event file grows or a checkpoint is saved or deleted."""
    stats = [(path.name, stat.st_size, stat.st_mtime_ns) for path in files for stat in [path.stat()]]
    return json.dumps([stats, sorted(path.name for path in directory.glob("checkpoint_update_*.pth"))])


def open_cache(rebuild=False):
    """Open the cache for writing, recreating it when missing, outdated, corrupt or rebuilt."""
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = None
    if not rebuild and CACHE_PATH.exists():
        connection = sqlite3.connect(CACHE_PATH, timeout=30)
        try:
            row = connection.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
        except sqlite3.DatabaseError:
            row = None
        if row and row[0] == CACHE_VERSION:
            return connection
        connection.close()
    CACHE_PATH.unlink(missing_ok=True)
    connection = sqlite3.connect(CACHE_PATH, timeout=30)
    connection.executescript(SCHEMA)
    connection.execute("INSERT INTO meta VALUES ('version', ?)", (CACHE_VERSION,))
    connection.commit()
    return connection


def insert_rows(connection, table, rows):
    columns = [info[1] for info in connection.execute(f"PRAGMA table_info({table})")]
    connection.executemany(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})",
        [tuple(row.get(column) for column in columns) for row in rows])


def refresh(logdir=None, rebuild=False):
    """Sync the cache with the event files under logdir, re-reading only changed runs."""
    found = discover(logdir or LOGDIR)
    ids = run_ids(found)
    directories = {display_path(d): d for d in found}
    current = {key: (ids[d], fingerprint(d, found[d])) for key, d in directories.items()}
    started = time.monotonic()
    connection = open_cache(rebuild)
    try:
        cached = {key: (run_id, stamp) for key, run_id, stamp in
                  connection.execute("SELECT dir, run_id, fingerprint FROM sources")}
        for key, (run_id, stamp) in cached.items():
            if current.get(key) != (run_id, stamp):
                connection.execute("DELETE FROM runs WHERE id = ?", (run_id,))
                for table in RUN_TABLES:
                    connection.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))
                connection.execute("DELETE FROM sources WHERE dir = ?", (key,))
        changed = [key for key in current if cached.get(key) != current[key]]
        for key in changed:
            run_id, stamp = current[key]
            for table, rows in parse_run(directories[key], found[directories[key]], run_id).items():
                insert_rows(connection, table, rows)
            connection.execute("INSERT INTO sources VALUES (?, ?, ?)", (key, run_id, stamp))
        connection.commit()
    finally:
        connection.close()
    if changed:
        size = sum(path.stat().st_size for key in changed for path in found[directories[key]])
        print(f"Read {len(changed)} changed run{'s' if len(changed) != 1 else ''} "
              f"({size / 1e6:.1f} MB of event files) in {time.monotonic() - started:.1f} s.", file=sys.stderr)


def quantile(values, fraction):
    """Linear interpolation between closest ranks, like PostgreSQL's percentile_cont."""
    position = fraction * (len(values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


class Percentile:
    """SQL aggregate percentile(x, p): the p-quantile (0 <= p <= 1) of the non-NULL x."""

    def __init__(self):
        self.values, self.fraction = [], None

    def step(self, value, fraction):
        if fraction is None or not 0 <= fraction <= 1:
            raise ValueError("percentile fraction must be between 0 and 1")
        self.fraction = fraction
        if value is not None:
            self.values.append(value)

    def finalize(self):
        return quantile(sorted(self.values), self.fraction) if self.values else None


class Median(Percentile):
    def step(self, value):
        super().step(value, 0.5)


class StdDev:
    """SQL aggregate stddev(x): the sample standard deviation, like PostgreSQL's stddev."""

    def __init__(self):
        self.values = []

    def step(self, value):
        if value is not None:
            self.values.append(value)

    def finalize(self):
        return statistics.stdev(self.values) if len(self.values) > 1 else None


def connect(logdir=None, rebuild=False):
    """Refresh the cache, then open it read-only with the median/percentile/stddev aggregates."""
    if sqlite3.sqlite_version_info < (3, 38):
        raise AnalysisError(f"This Python's SQLite is {sqlite3.sqlite_version}; the helper needs 3.38+ "
                            "(JSON ->>). Run it with `uv run` or a newer Python.")
    try:
        refresh(logdir, rebuild)
        connection = sqlite3.connect(f"{CACHE_PATH.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as error:
        raise AnalysisError(f"Cannot update the cache {display_path(CACHE_PATH)} ({error}); "
                            "retry with --rebuild.") from None
    except OSError as error:
        raise AnalysisError(f"Cannot read the event files: {error}") from None
    connection.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    connection.create_aggregate("median", 1, Median)
    connection.create_aggregate("percentile", 2, Percentile)
    connection.create_aggregate("stddev", 1, StdDev)
    return connection


def fetch(connection, query, params=None):
    """Return (columns, rows) for one statement; statements without a result return no columns."""
    try:
        cursor = connection.execute(query, params or {})
        if cursor.description is None:
            return [], []
        return [column[0] for column in cursor.description], cursor.fetchall()
    except sqlite3.Error as error:
        message = str(error)
        if "selected" in message or "parameter :run" in message:
            message += " (pass --run)"
        elif "user-defined aggregate" in message:
            message += " (percentile(x, p) needs 0 <= p <= 1)"
        raise AnalysisError(f"Query failed: {message}") from None


def resolve_run(connection, value):
    """Resolve a run id, a prefix of it or of the full run UUID, or a directory name."""
    text = value.strip()
    runs = connection.execute("SELECT id, full_id, dir FROM runs").fetchall()
    matches = [id_ for id_, _, dir_ in runs if text in (id_, dir_, dir_.rsplit("/", 1)[-1])]
    prefix = text.lower()
    if not matches and re.fullmatch(r"[0-9a-f-]{4,36}", prefix):
        matches = [id_ for id_, full_id, _ in runs if id_.startswith(prefix) or (full_id or "").startswith(prefix)]
    if not matches:
        raise AnalysisError(f"No run matches '{text}'. `tblogs.py runs --all` lists them.")
    if len(matches) > 1:
        raise AnalysisError(f"'{text}' matches several runs; use more characters.")
    return matches[0]


def build_params(connection, runs=(), params=()):
    """Bind --run as :run (the first) and the temp table `selected`, plus --param name=value."""
    bound = {}
    if runs:
        ids = list(dict.fromkeys(resolve_run(connection, run) for run in runs))
        connection.execute("CREATE TEMP TABLE selected (run_id TEXT PRIMARY KEY)")
        connection.executemany("INSERT INTO selected VALUES (?)", [(id_,) for id_ in ids])
        bound["run"] = ids[0]
    for item in params:
        name, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise AnalysisError(f"--param must look like name=value, got '{item}'.")
        bound[name] = typed(value)
    return bound


RUNS_SQL = """
SELECT r.id AS run, r.mode, r.architecture AS arch, r.last_event_at, r.last_write_at,
       substr(r.started_at, 1, 16) AS started_at, r.global_step AS steps, r.updates, r.episodes,
       round(100.0 * count(*) FILTER (WHERE e.outcome = 'completed')
             / NULLIF(count(*) FILTER (WHERE e.outcome IN ('completed', 'stuck')), 0), 1) AS completion_pct,
       min(e.estimated_race_time_seconds) AS best_s, median(e.estimated_race_time_seconds) AS median_s,
       r.config ->> 'lr_schedule' AS lr_schedule,
       CASE WHEN r.architecture = 'transformer' THEN r.config ->> 'seq_length' END AS seq_len,
       r.last_checkpoint_update AS last_ckpt, r.source_run_id AS parent
FROM runs r LEFT JOIN episodes e ON e.run_id = r.id
GROUP BY r.id ORDER BY r.started_at, r.id
"""


def run_status(last_event_at, last_write_at, now=None):
    """'live' while the event file keeps changing; ended runs can't tell completed from crashed."""
    now = now or datetime.now(timezone.utc)
    times = [parse_utc(text) for text in (last_event_at, last_write_at) if text]
    return "live" if times and now - max(times) <= LIVE_WITHIN else "ended"


def runs_table(columns, rows, show_all=False, now=None):
    """Add the live/ended status and hide runs without episodes or updates unless show_all."""
    index = {name: i for i, name in enumerate(columns)}
    out_columns = ["run", "mode", "arch", "status", "started_at", "last_event_at",
                   *columns[index["steps"]:]]
    kept, hidden = [], 0
    for row in rows:
        values = dict(zip(columns, row))
        values["status"] = run_status(values["last_event_at"], values["last_write_at"], now)
        values["last_event_at"] = (values["last_event_at"] or "")[:16]
        if not values["episodes"] and not values["updates"] and values["status"] != "live" and not show_all:
            hidden += 1
            continue
        kept.append(tuple(values[column] for column in out_columns))
    return out_columns, kept, hidden


def cmd_runs(connection, args):
    columns, rows, hidden = runs_table(*fetch(connection, RUNS_SQL), show_all=args.all)
    if not rows and not hidden:
        print(f"No TensorBoard event files under {display_path(args.logdir or LOGDIR)}.")
        return
    print(rundb.markdown_table(columns, rows))
    if hidden:
        print(f"_{hidden} empty runs hidden (no episodes or updates). Use --all to show them._")


def cmd_schema(connection, args):
    _, tables = fetch(connection, "SELECT name FROM sqlite_master WHERE type = 'table' "
                                  "AND name NOT IN ('meta', 'sources') ORDER BY name")
    for (table,) in tables:
        print(f"\n{table}:")
        for _, column, data_type, not_null, _, _ in connection.execute(f"PRAGMA table_info({table})"):
            print(f"  {column} {data_type}{' NOT NULL' if not_null else ''}")
    columns, rows = fetch(connection, """
        SELECT tag, kind, count(*) AS runs, sum(events) AS events, group_concat(DISTINCT stored_in) AS stored_in
        FROM tags GROUP BY tag, kind ORDER BY tag""")
    print("\nTags in all runs:\n\n" + rundb.markdown_table(columns, rows))


def cmd_tags(connection, args):
    run = resolve_run(connection, args.run)
    columns, rows = fetch(connection, "SELECT tag, kind, events, first_step, last_step, stored_in "
                                      "FROM tags WHERE run_id = ? ORDER BY tag", (run,))
    print(rundb.markdown_table(columns, rows))


def cmd_query(connection, args):
    columns, rows = fetch(connection, rundb.read_sql(args), build_params(connection, args.run, args.param))
    if not columns:
        print("The statement returned no result set.")
        return
    print(rundb.markdown_table(columns, rows, args.limit))
    rundb.export(args, columns, rows, args.name or (Path(args.file).stem if args.file else "query"))


def cmd_plot(connection, args):
    columns, rows = fetch(connection, rundb.read_sql(args), build_params(connection, args.run, args.param))
    rundb.render_plot(args, columns, rows)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--logdir", type=Path, help="directory of run folders (default runs/)")
    common.add_argument("--rebuild", action="store_true", help="re-read every event file instead of the cache")
    sub = parser.add_subparsers(dest="command", required=True)

    runs = sub.add_parser("runs", parents=[common], help="overview of runs with status and episode stats")
    runs.add_argument("--all", action="store_true", help="include runs without episodes or updates")

    sub.add_parser("schema", parents=[common], help="cache tables, columns, and where each tag is stored")

    tags = sub.add_parser("tags", parents=[common], help="one run's tags with counts and step ranges")
    tags.add_argument("run", help="run id or prefix")

    def add_query_args(p):
        p.add_argument("sql", nargs="?", help="SQLite SQL text (or use --file)")
        p.add_argument("--file", help="read SQL from a file")
        p.add_argument("--run", action="append", default=[], metavar="ID",
                       help="run id or prefix; binds :run (first) and the temp table `selected`; repeatable")
        p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                       help="bind :NAME (numbers as numbers); repeatable")
        p.add_argument("--csv", nargs="?", const="", metavar="PATH",
                       help="also write all rows to CSV (default path under analysis/)")
        p.add_argument("--json", nargs="?", const="", metavar="PATH",
                       help="also write all rows as JSON records (default path under analysis/)")
        p.add_argument("--name", help="slug for default output file names")

    query = sub.add_parser("query", parents=[common], help="run SQL and print a markdown table")
    add_query_args(query)
    query.add_argument("--limit", type=int, default=50, help="rows to print (default 50)")

    plot = sub.add_parser("plot", parents=[common], help="run SQL and save a PNG chart")
    add_query_args(plot)
    rundb.add_plot_args(plot)
    return parser


COMMANDS = {"runs": cmd_runs, "schema": cmd_schema, "tags": cmd_tags, "query": cmd_query, "plot": cmd_plot}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        connection = connect(args.logdir, args.rebuild)
        try:
            COMMANDS[args.command](connection, args)
        finally:
            connection.close()
    except AnalysisError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
