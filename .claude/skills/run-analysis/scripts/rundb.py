# /// script
# requires-python = ">=3.10"
# dependencies = ["psycopg[binary]>=3.2", "python-dotenv>=1.0", "matplotlib>=3.8"]
# ///
"""Read-only analysis helper for TorchKart's PostgreSQL run logs.

Run from the repository root with ``uv run .claude/skills/run-analysis/scripts/rundb.py``.
Connection settings come from the root ``.env`` through ``src.database.DatabaseSettings``.
Every session is read-only and never commits, so even a statement that turns read-only
off is rolled back. Errors never print exception text that could hold credentials.
"""

import argparse
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
import re
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from src.database import DatabaseSettings, decode_actions, load_race_replay  # noqa: E402

OUTPUT_DIR = ROOT / "analysis"
STALE_AFTER = timedelta(minutes=5)  # Heartbeats are written at most every 30 seconds.
INFRASTRUCTURE_OUTCOMES = ("emulator_error", "recovery_reset", "interrupted", "run_end", "error")
ACTION_LABELS = {
    "throttle": ("none", "forward", "brake"),
    "steering": ("hard left", "slight left", "center", "slight right", "hard right"),
    "drift": ("no drift", "drift"),
    "item": ("no item", "use item"),
}
# Light-mode categorical slots in fixed order, validated for adjacent series.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
SURFACE, INK, SECONDARY_INK, MUTED_INK, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")


class AnalysisError(Exception):
    """A user-facing error whose message is safe to print."""


def connect():
    """Open a read-only, never-committed session with an analysis-sized statement timeout."""
    try:
        settings = DatabaseSettings.from_env()
    except ValueError as error:
        raise AnalysisError(f"Invalid database settings in .env: {error}") from None
    if not settings.enabled:
        raise AnalysisError("Database access is disabled: set TORCHKART_DB_ENABLED=true and the "
                            "POSTGRES_* settings in .env.")
    try:
        connection = settings.connect()
        connection.execute("SET default_transaction_read_only = on")
        connection.execute("SET statement_timeout = '60s'")
        # Run queries in one transaction that main() always rolls back.
        connection.autocommit = False
    except Exception as error:
        # Exception messages can contain connection strings/passwords.
        raise AnalysisError(f"Cannot connect to PostgreSQL ({type(error).__name__}). Is the "
                            "container running (docker compose up -d --wait postgres)?") from None
    return connection


def fetch(connection, query, params=None):
    """Return (columns, rows) for a query; statements without a result return no columns."""
    try:
        cursor = connection.execute(query, params or None)
    except Exception as error:
        diag = getattr(error, "diag", None)
        detail = getattr(diag, "message_primary", None) or type(error).__name__
        raise AnalysisError(f"Query failed: {detail}") from None
    if cursor.description is None:
        return [], []
    return [column.name for column in cursor.description], cursor.fetchall()


def short_id(value):
    return str(value)[:8]


def format_cell(value):
    if value is None:
        return ""
    if isinstance(value, UUID):
        return short_id(value)
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.6g}"
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def markdown_table(columns, rows, limit=None):
    """Render rows as a markdown table, truncated to limit rows with a note."""
    shown = rows if limit is None else rows[:limit]
    escape = lambda text: text.replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(escape(str(c)) for c in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(escape(format_cell(v)) for v in row) + " |" for row in shown]
    if len(shown) < len(rows):
        lines.append(f"\n_{len(rows)} rows; showing the first {len(shown)}._")
    else:
        lines.append(f"\n_{len(rows)} row{'s' if len(rows) != 1 else ''}._")
    return "\n".join(lines)


def effective_status(status, last_seen_at, now=None, stale_after=STALE_AFTER):
    """A 'running' row without a recent heartbeat belongs to a killed or crashed process."""
    now = now or datetime.now(timezone.utc)
    if status == "running" and last_seen_at is not None and now - last_seen_at > stale_after:
        return "stale"
    return status


def slugify(text, fallback="result"):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50].strip("-")
    return slug or fallback


def output_path(name, extension, now=None):
    """Return analysis/<timestamp>-<slug>.<ext>, creating the directory."""
    now = now or datetime.now()
    OUTPUT_DIR.mkdir(exist_ok=True)
    return OUTPUT_DIR / f"{now:%Y%m%d-%H%M%S}-{slugify(name)}.{extension}"


def resolve_id(connection, table, prefix):
    """Resolve a unique UUID prefix (e.g. the 8 characters shown in tables) in runs or races."""
    if table not in ("runs", "races"):
        raise ValueError(table)
    prefix = prefix.strip().lower()
    if not re.fullmatch(r"[0-9a-f-]{4,36}", prefix):
        raise AnalysisError(f"'{prefix}' is not a UUID or UUID prefix (at least 4 hex characters).")
    _, rows = fetch(connection, f"SELECT id FROM {table} WHERE id::text LIKE %s ORDER BY id LIMIT 2",
                    (prefix + "%",))
    noun = table[:-1]
    if not rows:
        raise AnalysisError(f"No {noun} id starts with '{prefix}'.")
    if len(rows) > 1:
        raise AnalysisError(f"'{prefix}' matches several {noun}s; use more characters.")
    return rows[0][0]


def build_params(connection, runs=(), params=()):
    """Bind --run prefixes as %(run)s (the first) and %(runs)s (uuid[]), plus --param name=value."""
    bound = {}
    if runs:
        ids = [resolve_id(connection, "runs", prefix) for prefix in runs]
        bound.update(run=ids[0], runs=ids)
    for item in params:
        name, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise AnalysisError(f"--param must look like name=value, got '{item}'.")
        bound[name] = value
    return bound


def read_sql(args):
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    if args.sql:
        return args.sql
    raise AnalysisError("Pass SQL as an argument or with --file.")


RUNS_SQL = """
SELECT r.id AS run, r.mode, r.architecture AS arch, r.status, r.last_seen_at, r.started_at,
       r.global_step AS steps, r.update_number AS updates, s.races,
       round((100.0 * s.completed / NULLIF(s.completed + s.stuck, 0))::numeric, 1) AS completion_pct,
       s.best_s, s.median_s, r.config->>'lr_schedule' AS lr_schedule,
       CASE WHEN r.architecture = 'transformer' THEN (r.config->>'seq_length')::int END AS seq_len,
       r.source_run_id AS parent, r.error_type
FROM runs r
LEFT JOIN LATERAL (
    SELECT count(*) AS races,
           count(*) FILTER (WHERE outcome = 'completed') AS completed,
           count(*) FILTER (WHERE outcome = 'stuck') AS stuck,
           min(estimated_race_time_seconds) AS best_s,
           percentile_cont(0.5) WITHIN GROUP (ORDER BY estimated_race_time_seconds) AS median_s
    FROM races WHERE run_id = r.id
) s ON true
ORDER BY r.started_at
"""


def runs_table(columns, rows, show_all=False, now=None):
    """Replace status with effective status and hide empty dead runs unless show_all."""
    index = {name: i for i, name in enumerate(columns)}
    out_columns = [c for c in columns if c != "last_seen_at"]
    kept, hidden = [], 0
    for row in rows:
        status = effective_status(row[index["status"]], row[index["last_seen_at"]], now)
        empty = not row[index["steps"]] and not row[index["races"]]
        if empty and status != "running" and not show_all:
            hidden += 1
            continue
        values = dict(zip(columns, row), status=status)
        kept.append(tuple(values[c] for c in out_columns))
    return out_columns, kept, hidden


def cmd_runs(connection, args):
    columns, rows, hidden = runs_table(*fetch(connection, RUNS_SQL), show_all=args.all)
    print(markdown_table(columns, rows))
    if hidden:
        print(f"_{hidden} empty runs hidden (no steps or races; failed or stale). Use --all to show them._")


def cmd_schema(connection, args):
    _, rows = fetch(connection, """
        SELECT table_name, column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_schema = current_schema()
        ORDER BY table_name, ordinal_position
    """)
    current = None
    for table, column, data_type, nullable in rows:
        if table != current:
            print(f"\n{table}:")
            current = table
        print(f"  {column} {data_type}{'' if nullable == 'YES' else ' NOT NULL'}")
    _, migrations = fetch(connection, "SELECT version FROM schema_migrations ORDER BY version")
    print("\nApplied migrations: " + ", ".join(row[0] for row in migrations))


def json_default(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (bytes, memoryview)):
        return None
    return str(value)


def write_csv(path, columns, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(["" if v is None else json_default(v) if not isinstance(v, (int, float, str))
                             else v for v in row])


def write_json(path, columns, rows):
    records = [dict(zip(columns, row)) for row in rows]
    Path(path).write_text(json.dumps(records, default=json_default), encoding="utf-8")


def export(args, columns, rows, name):
    """Write --csv/--json outputs; an empty flag value picks a path under analysis/."""
    for flag, extension, writer in (("csv", "csv", write_csv), ("json", "json", write_json)):
        target = getattr(args, flag)
        if target is None:
            continue
        path = Path(target) if target else output_path(name, extension)
        writer(path, columns, rows)
        print(f"Wrote {len(rows)} rows to {path}")


def cmd_query(connection, args):
    query = read_sql(args)
    columns, rows = fetch(connection, query, build_params(connection, args.run, args.param))
    if not columns:
        print("The statement returned no result set.")
        return
    print(markdown_table(columns, rows, args.limit))
    export(args, columns, rows, args.name or (Path(args.file).stem if args.file else "query"))


def to_number(value):
    if isinstance(value, Decimal):
        return float(value)
    return value


def series_label(value):
    return short_id(value) if isinstance(value, UUID) else format_cell(value)


def rolling_mean(values, window):
    """Trailing mean over the previous `window` values (fewer at the start)."""
    out, total = [], 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        out.append(total / min(i + 1, window))
    return out


def group_points(columns, rows, x, ys, series):
    """Return {label: (xs, ys)} for each series value and y column, skipping NULLs.

    Series are sorted by label so an entity (e.g. a run) keeps its color across charts.
    A missing x (histograms) groups the y values alone.
    """
    for name in ([x] if x else []) + [*ys] + ([series] if series else []):
        if name not in columns:
            raise AnalysisError(f"Column '{name}' is not in the result. Columns: {', '.join(columns)}")
    index = {name: i for i, name in enumerate(columns)}
    groups = {}
    for row in rows:
        prefix = series_label(row[index[series]]) if series else None
        for y in ys:
            value = to_number(row[index[y]])
            x_value = to_number(row[index[x]]) if x else None
            if value is None or (x and x_value is None):
                continue
            label = " · ".join(p for p in (prefix, y if len(ys) > 1 or not series else None) if p) or y
            xs_, ys_ = groups.setdefault(label, ([], []))
            xs_.append(x_value)
            ys_.append(value)
    if len(groups) > len(SERIES_COLORS):
        raise AnalysisError(f"{len(groups)} series is too many for one chart (max {len(SERIES_COLORS)}); "
                            "filter runs or split the chart.")
    return dict(sorted(groups.items()))


def human_number(value, _position=None):
    """Tick label like 250k or 2.5M for step counts."""
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(value) >= scale:
            return f"{value / scale:.4g}{suffix}"
    return f"{value:.4g}"


def style_axes(ax, title, xlabel, ylabel, grid_axis="both"):
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED_INK, labelcolor=SECONDARY_INK)
    ax.set_title(title, color=INK, loc="left", fontsize=13, pad=12)
    ax.set_xlabel(xlabel, color=SECONDARY_INK)
    ax.set_ylabel(ylabel, color=SECONDARY_INK)


def cmd_plot(connection, args):
    query = read_sql(args)
    columns, rows = fetch(connection, query, build_params(connection, args.run, args.param))
    render_plot(args, columns, rows)


def render_plot(args, columns, rows):
    """Save the rows as a PNG chart described by the plot flags (shared with tblogs.py)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not rows:
        raise AnalysisError("The query returned no rows; nothing to plot.")
    ys = [y.strip() for y in args.y.split(",") if y.strip()]
    if not args.x and args.kind != "hist":
        raise AnalysisError(f"--kind {args.kind} needs --x.")
    groups = group_points(columns, rows, args.x, ys, args.series)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    colors = dict(zip(groups, SERIES_COLORS))

    if args.kind in ("line", "scatter"):
        for label, (xs, values) in groups.items():
            pairs = sorted(zip(xs, values), key=lambda p: p[0])
            xs, values = [p[0] for p in pairs], [p[1] for p in pairs]
            color = colors[label]
            if args.rolling and args.rolling > 1:
                ax.scatter(xs, values, s=8, color=color, alpha=0.25, linewidths=0)
                ax.plot(xs, rolling_mean(values, args.rolling), color=color, linewidth=2,
                        label=f"{label} (rolling {args.rolling})")
            elif args.kind == "line":
                ax.plot(xs, values, color=color, linewidth=2, label=label)
            else:
                ax.scatter(xs, values, s=16, color=color, alpha=0.7, linewidths=0, label=label)
    elif args.kind == "bar":
        categories = sorted(dict.fromkeys(x for xs, _ in groups.values() for x in xs), key=str)
        width = 0.8 / len(groups)
        for offset, (label, (xs, values)) in enumerate(groups.items()):
            lookup = dict(zip(xs, values))
            positions = [i + (offset - (len(groups) - 1) / 2) * width for i in range(len(categories))]
            ax.bar(positions, [lookup.get(c, 0) for c in categories], width * 0.92,
                   color=colors[label], label=label)
        ax.set_xticks(range(len(categories)), [series_label(c) for c in categories],
                      rotation=30 if len(categories) > 6 else 0, ha="right" if len(categories) > 6 else "center")
    elif args.kind == "hist":
        for label, (_, values) in groups.items():
            ax.hist(values, bins=args.bins, color=colors[label], alpha=0.55 if len(groups) > 1 else 0.9,
                    label=label, edgecolor=SURFACE, linewidth=0.5, density=args.density)
    elif args.kind == "box":
        if len(ys) != 1 or args.series:
            raise AnalysisError("--kind box takes one --y column and uses --x as the category.")
        _, (xs, values) = next(iter(groups.items()))
        categories = sorted(dict.fromkeys(xs), key=str)
        data = [[v for x, v in zip(xs, values) if x == c] for c in categories]
        box = ax.boxplot(data, patch_artist=True, widths=0.5,
                         medianprops=dict(color=INK, linewidth=1.5),
                         whiskerprops=dict(color=SECONDARY_INK), capprops=dict(color=SECONDARY_INK),
                         flierprops=dict(marker="o", markersize=3, markerfacecolor=MUTED_INK,
                                         markeredgewidth=0, alpha=0.4))
        for patch in box["boxes"]:
            patch.set(facecolor=SERIES_COLORS[0], alpha=0.35, edgecolor=SERIES_COLORS[0])
        ax.set_xticks(range(1, len(categories) + 1), [series_label(c) for c in categories])

    if args.logy:
        ax.set_yscale("log")
    from matplotlib.ticker import FuncFormatter

    for axis, values in ((ax.xaxis, [x for xs, _ in groups.values() for x in xs]),
                         (ax.yaxis, [y for _, ys_ in groups.values() for y in ys_])):
        numeric = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if args.kind in ("line", "scatter", "hist") or axis is ax.yaxis:
            if numeric and max(abs(v) for v in numeric) >= 1e5 and not (axis is ax.yaxis and args.logy):
                axis.set_major_formatter(FuncFormatter(human_number))
    xlabel = args.xlabel or (", ".join(ys) if args.kind == "hist" else args.x)
    ylabel = args.ylabel or (("density" if args.density else "count") if args.kind == "hist"
                             else ", ".join(ys))
    default_title = f"{', '.join(ys)} distribution" if args.kind == "hist" else f"{', '.join(ys)} by {args.x}"
    style_axes(ax, args.title or default_title, xlabel, ylabel,
               grid_axis="y" if args.kind in ("bar", "box") else "both")
    if len(groups) > 1 or args.rolling:
        legend = ax.legend(frameon=False, labelcolor=SECONDARY_INK)
        legend.set_title(args.series or None)
    fig.tight_layout()
    path = Path(args.out) if args.out else output_path(args.title or args.name or "chart", "png")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    print(f"Plotted {len(rows)} rows ({len(groups)} series) to {path}")
    export(args, columns, rows, path.stem)


def action_distribution(actions):
    """Return rows of (head, value, label, count, percent) for decoded 4-byte actions."""
    steps = len(actions) // 4
    rows = []
    for head_index, (head, labels) in enumerate(ACTION_LABELS.items()):
        counts = [0] * len(labels)
        for step in range(steps):
            value = actions[4 * step + head_index]
            if value >= len(labels):
                raise AnalysisError(f"Invalid {head} action value {value} at step {step}.")
            counts[value] += 1
        rows += [(head, value, label, count, round(100 * count / steps, 1))
                 for value, (label, count) in enumerate(zip(labels, counts))]
    return rows


def cmd_actions(connection, args):
    race_id = resolve_id(connection, "races", args.race)
    race = load_race_replay(connection, race_id)
    if race["actions"] is None:
        raise AnalysisError(f"Race {short_id(race_id)} has no stored inputs (no answered steps, or "
                            "the inputs were not saved or were deleted).")
    try:
        actions = decode_actions(race["actions"], race["episode_steps"])
    except ValueError as error:
        raise AnalysisError(str(error)) from None
    _, info = fetch(connection, "SELECT estimated_race_time_seconds, reward, final_lap FROM races "
                                "WHERE id = %s", (race_id,))
    race_time, reward, final_lap = info[0]
    print(f"Race {race_id} — run {short_id(race['run_id'])}, env {race['environment_index']}, "
          f"attempt {race['attempt_number']}, outcome {race['outcome']}, {race['episode_steps']} steps "
          f"at frame_skip {race['frame_skip']}, race time {format_cell(race_time) or 'n/a'} s, "
          f"reward {format_cell(reward)}, final lap {format_cell(final_lap)}\n")
    print(markdown_table(("head", "value", "label", "steps", "percent"), action_distribution(actions)))
    if args.csv is not None:
        path = Path(args.csv) if args.csv else output_path(f"actions-{short_id(race_id)}", "csv")
        steps = [(step, *actions[4 * step:4 * step + 4]) for step in range(race["episode_steps"])]
        write_csv(path, ("step", *ACTION_LABELS), steps)
        print(f"Wrote {len(steps)} steps to {path}")


def add_plot_args(plot):
    """Chart flags read by render_plot (shared with tblogs.py)."""
    plot.add_argument("--x", help="x column (category column for bar/box; unused by hist)")
    plot.add_argument("--y", required=True, help="y column, or several comma-separated")
    plot.add_argument("--series", help="column whose values split the data into series")
    plot.add_argument("--kind", choices=("line", "scatter", "bar", "hist", "box"), default="line")
    plot.add_argument("--rolling", type=int, help="draw a trailing rolling mean over raw points")
    plot.add_argument("--bins", type=int, default=40, help="histogram bins (default 40)")
    plot.add_argument("--density", action="store_true",
                      help="normalize histograms so series of different sizes compare")
    plot.add_argument("--logy", action="store_true", help="log-scale y axis")
    plot.add_argument("--title")
    plot.add_argument("--xlabel")
    plot.add_argument("--ylabel")
    plot.add_argument("--out", help="PNG path (default under analysis/)")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    runs = sub.add_parser("runs", help="overview of runs with effective status and race stats")
    runs.add_argument("--all", action="store_true", help="include empty failed/stale runs")

    sub.add_parser("schema", help="live tables, columns and applied migrations")

    def add_query_args(p):
        p.add_argument("sql", nargs="?", help="SQL text (or use --file)")
        p.add_argument("--file", help="read SQL from a file")
        p.add_argument("--run", action="append", default=[], metavar="ID",
                       help="run id or prefix; binds %%(run)s (first) and %%(runs)s (uuid[]); repeatable")
        p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                       help="bind %%(NAME)s as text; repeatable")
        p.add_argument("--csv", nargs="?", const="", metavar="PATH",
                       help="also write all rows to CSV (default path under analysis/)")
        p.add_argument("--json", nargs="?", const="", metavar="PATH",
                       help="also write all rows as JSON records (default path under analysis/)")
        p.add_argument("--name", help="slug for default output file names")

    query = sub.add_parser("query", help="run SQL and print a markdown table")
    add_query_args(query)
    query.add_argument("--limit", type=int, default=50, help="rows to print (default 50)")

    plot = sub.add_parser("plot", help="run SQL and save a PNG chart")
    add_query_args(plot)
    add_plot_args(plot)

    actions = sub.add_parser("actions", help="decode a race's stored inputs into action distributions")
    actions.add_argument("race", help="race id or prefix")
    actions.add_argument("--csv", nargs="?", const="", metavar="PATH",
                         help="also write per-step actions to CSV (default path under analysis/)")
    return parser


COMMANDS = {"runs": cmd_runs, "schema": cmd_schema, "query": cmd_query, "plot": cmd_plot,
            "actions": cmd_actions}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        connection = connect()
        try:
            COMMANDS[args.command](connection, args)
        finally:
            connection.rollback()
            connection.close()
    except AnalysisError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
