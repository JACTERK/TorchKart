# SQL recipes

Vetted queries for common questions. Each one runs as-is through the helper:

```bash
uv run .claude/skills/run-analysis/scripts/rundb.py query --file q.sql --run 5b11a3fd --run c729ac24
```

- `%(run)s` is the first `--run` id and `%(runs)s` is all of them as `uuid[]`. `--param name=value` binds `%(name)s` as text, so cast it (`%(bucket)s::bigint`).
- Once any `--run`/`--param` is passed, a literal `%` (e.g. in `LIKE`) must be written `%%`.
- Recipes that group by `run_id` work with any number of runs. Keep charts to ≤ 8 series.
- To plot, pass the same SQL to `plot` with `--x`/`--y`/`--series` (columns named below).

## Contents

1. [Run summary](#1-run-summary)
2. [Learning curve by step bucket](#2-learning-curve-by-step-bucket)
3. [Race-time percentiles](#3-race-time-percentiles)
4. [Outcome mix](#4-outcome-mix)
5. [Race-level scatter for rolling curves](#5-race-level-scatter-for-rolling-curves)
6. [PPO diagnostics over updates](#6-ppo-diagnostics-over-updates)
7. [Per-head entropy](#7-per-head-entropy)
8. [Hyperparameter comparison](#8-hyperparameter-comparison)
9. [Per-environment spread](#9-per-environment-spread)
10. [Driving behaviour of completed races](#10-driving-behaviour-of-completed-races)
11. [Run lineage](#11-run-lineage)
12. [Best races (for `actions` / `replay_race.py`)](#12-best-races)
13. [Throughput and wall-clock progress](#13-throughput-and-wall-clock-progress)

## 1. Run summary

Prefer `rundb.py runs`. Use this when you need config columns that `runs` doesn't show.

```sql
SELECT r.id AS run_id, r.status, r.global_step, r.config->>'learning_rate' AS lr,
       r.config->>'lr_schedule' AS schedule, r.config->>'num_envs' AS envs,
       r.metadata->>'git_revision' AS git_revision, (r.metadata->>'git_dirty')::boolean AS dirty
FROM runs r WHERE r.id = ANY(%(runs)s) ORDER BY r.started_at;
```

## 2. Learning curve by step bucket

Completion rate counts only agent-decided outcomes (`completed`, `stuck`). The bucket size is required: `--param bucket=1000000` suits a 25M-step run; use smaller buckets for short runs.
Plot: `--x step --y completion_pct --series run_id` or `--y median_s`.

```sql
SELECT run_id, (global_step / %(bucket)s::bigint) * %(bucket)s::bigint AS step,
       count(*) FILTER (WHERE outcome IN ('completed', 'stuck')) AS decided,
       round((100.0 * count(*) FILTER (WHERE outcome = 'completed')
             / NULLIF(count(*) FILTER (WHERE outcome IN ('completed', 'stuck')), 0))::numeric, 1) AS completion_pct,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY estimated_race_time_seconds) AS median_s,
       min(estimated_race_time_seconds) AS best_s
FROM races WHERE run_id = ANY(%(runs)s)
GROUP BY 1, 2 ORDER BY 1, 2;
```

Report `decided` alongside rates: a bucket with only a handful of races is noise.

## 3. Race-time percentiles

```sql
SELECT run_id, count(*) AS finishes,
       min(estimated_race_time_seconds) AS best_s,
       percentile_cont(0.1) WITHIN GROUP (ORDER BY estimated_race_time_seconds) AS p10_s,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY estimated_race_time_seconds) AS median_s,
       percentile_cont(0.9) WITHIN GROUP (ORDER BY estimated_race_time_seconds) AS p90_s
FROM races WHERE run_id = ANY(%(runs)s) AND outcome = 'completed'
GROUP BY 1 ORDER BY median_s;
```

To describe *final* performance, add `AND global_step >= (SELECT global_step - 1000000 FROM runs WHERE id = run_id)`. That restricts it to each run's last 1M steps. Whole-run percentiles mix in early learning.

## 4. Outcome mix

Plot: `--kind bar --x run_id --y races --series outcome`.

```sql
SELECT run_id, outcome, count(*) AS races,
       round((100.0 * count(*) / sum(count(*)) OVER (PARTITION BY run_id))::numeric, 1) AS pct
FROM races WHERE run_id = ANY(%(runs)s)
GROUP BY 1, 2 ORDER BY 1, races DESC;
```

## 5. Race-level scatter for rolling curves

Every completed race, for `plot --x global_step --y estimated_race_time_seconds --series run_id --rolling 200`.
The rolling window counts races, not steps. Stuck races have no time, so pair this with recipe 2's completion rate.

```sql
SELECT run_id, global_step, estimated_race_time_seconds, reward
FROM races WHERE run_id = ANY(%(runs)s) AND outcome = 'completed'
ORDER BY run_id, global_step;
```

## 6. PPO diagnostics over updates

One row per update; evaluation runs have none. The losses, KL and clip fraction come from the **last minibatch**, and explained variance is over the full rollout.
Plot one measure per chart (they have different scales; never dual-axis), e.g. `--x global_step --y approx_kl --series run_id`.

```sql
SELECT run_id, update_number, global_step, learning_rate, policy_loss, value_loss, entropy,
       approx_kl, clip_fraction, grad_norm, explained_variance, steps_per_second
FROM training_updates WHERE run_id = ANY(%(runs)s)
ORDER BY run_id, update_number;
```

## 7. Per-head entropy

Plot: `--x global_step --y entropy --series head` (one run) or filter to one head for several runs.

```sql
SELECT u.global_step, h.key AS head, h.value::double precision AS entropy
FROM training_updates u, jsonb_each_text(u.head_entropies) h
WHERE u.run_id = %(run)s ORDER BY h.key, u.global_step;
```

## 8. Hyperparameter comparison

Joins config fields to outcome statistics across all non-empty runs. Add any `config` key you need (see `schema.md`).

```sql
SELECT r.id AS run_id, r.architecture, r.config->>'learning_rate' AS lr,
       r.config->>'lr_schedule' AS schedule, r.config->>'ent_coef' AS ent_coef,
       r.config->>'seq_length' AS seq_len, r.config->>'num_envs' AS envs, r.global_step,
       count(*) FILTER (WHERE x.outcome IN ('completed', 'stuck')) AS decided,
       round((100.0 * count(*) FILTER (WHERE x.outcome = 'completed')
             / NULLIF(count(*) FILTER (WHERE x.outcome IN ('completed', 'stuck')), 0))::numeric, 1) AS completion_pct,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY x.estimated_race_time_seconds) AS median_s
FROM runs r JOIN races x ON x.run_id = r.id
WHERE r.mode = 'training'
GROUP BY r.id ORDER BY r.started_at;
```

Runs of different lengths aren't comparable on whole-run statistics. Compare at a matched step range: add `AND x.global_step < 5000000` to the join.

## 9. Per-environment spread

Checks whether one emulator behaves differently (e.g. crashes, or a desynced savestate).

```sql
SELECT environment_index, count(*) AS races,
       count(*) FILTER (WHERE outcome = 'completed') AS finishes,
       count(*) FILTER (WHERE outcome IN ('emulator_error', 'recovery_reset')) AS infra,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY estimated_race_time_seconds) AS median_s
FROM races WHERE run_id = %(run)s
GROUP BY 1 ORDER BY 1;
```

## 10. Driving behaviour of completed races

```sql
SELECT run_id, (global_step / 1000000) * 1000000 AS step, count(*) AS finishes,
       avg(wall_hits) AS wall_hits, avg(drift_boosts) AS drift_boosts,
       avg(mushrooms_used) AS mushrooms_used, avg(mushrooms_wasted) AS mushrooms_wasted,
       avg(avg_speed) AS avg_speed, avg(avg_progress_per_step) AS progress_per_step
FROM races WHERE run_id = ANY(%(runs)s) AND outcome = 'completed'
GROUP BY 1, 2 ORDER BY 1, 2;
```

## 11. Run lineage

Walks a resumed run back to its root, with step ranges.

```sql
WITH RECURSIVE chain AS (
    SELECT id, source_run_id, initial_global_step, global_step, status, started_at, 0 AS depth
    FROM runs WHERE id = %(run)s
    UNION ALL
    SELECT r.id, r.source_run_id, r.initial_global_step, r.global_step, r.status, r.started_at, c.depth + 1
    FROM runs r JOIN chain c ON r.id = c.source_run_id
)
SELECT depth, id AS run_id, initial_global_step, global_step, status, started_at
FROM chain ORDER BY depth DESC;
```

## 12. Best races

Ids to feed to `rundb.py actions <id>` or `python replay_race.py <id>` (Windows).

```sql
SELECT x.id AS race_id, x.run_id, x.global_step, x.environment_index, x.estimated_race_time_seconds,
       x.wall_hits, x.drift_boosts, (i.race_id IS NOT NULL) AS has_inputs
FROM races x LEFT JOIN race_inputs i ON i.race_id = x.id
WHERE x.run_id = ANY(%(runs)s) AND x.outcome = 'completed'
ORDER BY x.estimated_race_time_seconds, x.global_step LIMIT 10;
```

Tables shorten UUIDs to 8 characters. Both `actions` and `--run` accept that prefix. `replay_race.py` needs the full id: select `x.id::text` or use `--json`.

## 13. Throughput and wall-clock progress

```sql
SELECT run_id, update_number, recorded_at, elapsed_seconds / 3600.0 AS hours,
       global_step, steps_per_second
FROM training_updates WHERE run_id = ANY(%(runs)s)
ORDER BY run_id, update_number;
```
