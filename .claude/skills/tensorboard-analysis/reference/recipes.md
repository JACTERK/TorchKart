# SQL recipes (SQLite)

Vetted queries for common questions. Each one runs as-is through the helper:

```bash
uv run .claude/skills/tensorboard-analysis/scripts/tblogs.py query --file q.sql --run 5b11a3fd --run c729ac24
```

- `:run` is the first `--run` id, and `run_id IN selected` matches all of them. `--param name=value` binds `:name`; numbers are bound as numbers, so `:bucket` needs no cast.
- This is SQLite, not PostgreSQL: no `::` casts (use `CAST(x AS REAL)`), integer division truncates, `->>` reads `runs.config`, and the helper adds `median(x)`, `percentile(x, p)` and `stddev(x)`.
- Recipes that group by `run_id` work with any number of runs. Keep charts to ≤ 8 series.
- To plot, pass the same SQL to `plot` with `--x`/`--y`/`--series` (columns named below).

## Contents

1. [Run summary](#1-run-summary)
2. [Learning curve by step bucket](#2-learning-curve-by-step-bucket)
3. [Race-time percentiles](#3-race-time-percentiles)
4. [Outcome mix](#4-outcome-mix)
5. [Episode-level points for rolling curves](#5-episode-level-points-for-rolling-curves)
6. [PPO diagnostics over updates](#6-ppo-diagnostics-over-updates)
7. [Per-head entropy](#7-per-head-entropy)
8. [KL control and the learning rate](#8-kl-control-and-the-learning-rate)
9. [Reward components](#9-reward-components)
10. [Hyperparameter comparison](#10-hyperparameter-comparison)
11. [Driving behaviour of completed races](#11-driving-behaviour-of-completed-races)
12. [Checkpoints and their nearby performance](#12-checkpoints-and-their-nearby-performance)
13. [Run lineage](#13-run-lineage)
14. [Throughput and wall-clock progress](#14-throughput-and-wall-clock-progress)
15. [Any other tag](#15-any-other-tag)

## 1. Run summary

Prefer `tblogs.py runs`. Use this when you need config values that `runs` doesn't show.

```sql
SELECT r.id AS run_id, r.mode, r.global_step, r.config ->> 'learning_rate' AS lr,
       r.config ->> 'lr_schedule' AS schedule, r.config ->> 'num_envs' AS envs,
       r.config ->> 'ent_coef' AS ent_coef, r.config ->> 'seed' AS seed, r.started_at
FROM runs r WHERE r.id IN selected ORDER BY r.started_at;
```

## 2. Learning curve by step bucket

Completion rate counts only agent-decided outcomes (`completed`, `stuck`). The bucket size is required: `--param bucket=1000000` suits a 25M-step run; use smaller buckets for short runs.
Plot: `--x step --y completion_pct --series run_id` or `--y median_s`.

```sql
SELECT run_id, CAST(global_step / :bucket AS INTEGER) * :bucket AS step,
       count(*) FILTER (WHERE outcome IN ('completed', 'stuck')) AS decided,
       round(100.0 * count(*) FILTER (WHERE outcome = 'completed')
             / NULLIF(count(*) FILTER (WHERE outcome IN ('completed', 'stuck')), 0), 1) AS completion_pct,
       median(estimated_race_time_seconds) AS median_s,
       min(estimated_race_time_seconds) AS best_s
FROM episodes WHERE run_id IN selected
GROUP BY 1, 2 ORDER BY 1, 2;
```

Report `decided` alongside rates: a bucket with only a handful of races is noise.

## 3. Race-time percentiles

```sql
SELECT run_id, count(*) AS finishes,
       min(estimated_race_time_seconds) AS best_s,
       percentile(estimated_race_time_seconds, 0.1) AS p10_s,
       median(estimated_race_time_seconds) AS median_s,
       percentile(estimated_race_time_seconds, 0.9) AS p90_s
FROM episodes WHERE run_id IN selected AND outcome = 'completed'
GROUP BY 1 ORDER BY median_s;
```

To describe *final* performance, add `AND global_step >= (SELECT r.global_step - 1000000 FROM runs r WHERE r.id = episodes.run_id)`. That restricts it to each run's last 1M steps. Whole-run percentiles mix in early learning.

## 4. Outcome mix

`other` covers infrastructure and shutdown endings (see `tags.md` pitfall 1). Plot: `--kind bar --x run_id --y episodes --series outcome`.

```sql
SELECT run_id, outcome, count(*) AS episodes,
       round(100.0 * count(*) / sum(count(*)) OVER (PARTITION BY run_id), 1) AS pct
FROM episodes WHERE run_id IN selected
GROUP BY 1, 2 ORDER BY 1, episodes DESC;
```

## 5. Episode-level points for rolling curves

Every completed race, for `plot --x global_step --y estimated_race_time_seconds --series run_id --rolling 200`.
The rolling window counts races, not steps. Stuck races have no time, so pair this with recipe 2's completion rate.

```sql
SELECT run_id, global_step, estimated_race_time_seconds, reward
FROM episodes WHERE run_id IN selected AND outcome = 'completed'
ORDER BY run_id, global_step, episode;
```

## 6. PPO diagnostics over updates

One row per update; evaluation runs have none. The losses, `approx_kl` and clip fraction come from the **last minibatch**. `update_kl` is the mean over the final epoch, and explained variance is over the full rollout.
Plot one measure per chart (they have different scales; never dual-axis), e.g. `--x global_step --y value_loss --series run_id --rolling 20`.

```sql
SELECT run_id, update_number, global_step, learning_rate, policy_loss, value_loss, entropy,
       approx_kl, update_kl, clip_fraction, grad_norm, explained_variance
FROM updates WHERE run_id IN selected
ORDER BY run_id, update_number;
```

## 7. Per-head entropy

`fraction_of_max` divides by each head's maximum (ln 3, ln 5, ln 2, ln 2), so all heads share one scale; near 1 means the head still acts at random.
Plot: `--x global_step --y fraction_of_max --series head` (one run), or filter to one head for several runs.

```sql
SELECT global_step, head, entropy, entropy / max_entropy AS fraction_of_max
FROM (
    SELECT global_step, 'throttle' AS head, entropy_throttle AS entropy, 1.0986123 AS max_entropy FROM updates WHERE run_id = :run
    UNION ALL SELECT global_step, 'steering', entropy_steering, 1.6094379 FROM updates WHERE run_id = :run
    UNION ALL SELECT global_step, 'drift', entropy_drift, 0.6931472 FROM updates WHERE run_id = :run
    UNION ALL SELECT global_step, 'item', entropy_item, 0.6931472 FROM updates WHERE run_id = :run
)
ORDER BY head, global_step;
```

## 8. KL control and the learning rate

`update_kl` is logged for every schedule. With `--lr-schedule adaptive`, the schedule keeps a running average (EMA, α = 0.1) of `update_kl`. It divides the next update's LR by 1.05 while that average is above 1.1 × the KL target, and multiplies it by 1.05 while the average is below target / 1.1, within `min_lr`/`max_lr`. The target is `desired_kl` until `kl_anneal_start` of training, then moves linearly to `final_desired_kl` at the last update.

**Old rule.** Adaptive runs started before this rule (run 4, `3d1e28bc`, whose config has no `final_desired_kl`) divided or multiplied the LR by 1.5 whenever a *single* update's KL was above 2 × or below 0.5 × `desired_kl`.

The queries rebuild each update's target from the config and compare it with `kl_avg10`, a 10-update rolling mean. That mean is SQLite's stand-in for the EMA, so it is approximate. Configs without the newer keys get a constant `desired_kl` target, and runs logged without `desired_kl` get NULL. Plot `kl_avg10` and `target_kl` as series of one chart, and `learning_rate` (with `--logy`) as a second chart.

```sql
WITH u AS (
    SELECT u.run_id, u.update_number, u.global_step, u.update_kl, u.learning_rate,
           avg(u.update_kl) OVER (PARTITION BY u.run_id ORDER BY u.update_number
                                  ROWS BETWEEN 9 PRECEDING AND CURRENT ROW) AS kl_avg10,
           r.config ->> 'lr_schedule' AS schedule,
           CAST(r.config ->> 'desired_kl' AS REAL) AS d0,
           CAST(coalesce(r.config ->> 'final_desired_kl', r.config ->> 'desired_kl') AS REAL) AS d1,
           CAST(coalesce(r.config ->> 'kl_anneal_start', 0) AS REAL) AS anneal_start,
           coalesce(CAST(r.config ->> 'total_timesteps' AS INTEGER) / CAST(r.config ->> 'batch_size' AS INTEGER),
                    max(u.update_number) OVER (PARTITION BY u.run_id)) AS num_updates
    FROM updates u JOIN runs r ON r.id = u.run_id
    WHERE u.run_id IN selected
), t AS (
    SELECT *, CASE WHEN progress <= anneal_start THEN d0
                   ELSE d0 + (d1 - d0) * min(1.0, (progress - anneal_start) / (1 - anneal_start)) END AS target_kl
    FROM (SELECT *, CAST(update_number - 1 AS REAL) / max(1, num_updates - 1) AS progress FROM u)
)
SELECT run_id, update_number, global_step, update_kl, kl_avg10, target_kl,
       kl_avg10 / target_kl AS kl_ratio, learning_rate, schedule
FROM t ORDER BY run_id, update_number;
```

How often the averaged KL stayed in the adaptive band (±10% holds the rate), and how often it was within ±20% of the target:

```sql
WITH u AS (
    SELECT u.run_id, u.update_number, u.global_step, u.update_kl, u.learning_rate,
           avg(u.update_kl) OVER (PARTITION BY u.run_id ORDER BY u.update_number
                                  ROWS BETWEEN 9 PRECEDING AND CURRENT ROW) AS kl_avg10,
           r.config ->> 'lr_schedule' AS schedule,
           CAST(r.config ->> 'desired_kl' AS REAL) AS d0,
           CAST(coalesce(r.config ->> 'final_desired_kl', r.config ->> 'desired_kl') AS REAL) AS d1,
           CAST(coalesce(r.config ->> 'kl_anneal_start', 0) AS REAL) AS anneal_start,
           coalesce(CAST(r.config ->> 'total_timesteps' AS INTEGER) / CAST(r.config ->> 'batch_size' AS INTEGER),
                    max(u.update_number) OVER (PARTITION BY u.run_id)) AS num_updates
    FROM updates u JOIN runs r ON r.id = u.run_id
    WHERE u.run_id IN selected
), t AS (
    SELECT *, CASE WHEN progress <= anneal_start THEN d0
                   ELSE d0 + (d1 - d0) * min(1.0, (progress - anneal_start) / (1 - anneal_start)) END AS target_kl
    FROM (SELECT *, CAST(update_number - 1 AS REAL) / max(1, num_updates - 1) AS progress FROM u)
)
SELECT run_id, count(*) AS updates,
       round(100.0 * avg(kl_avg10 > target_kl * 1.1), 1) AS pct_above,
       round(100.0 * avg(kl_avg10 < target_kl / 1.1), 1) AS pct_below,
       round(100.0 * avg(kl_avg10 BETWEEN target_kl / 1.2 AND target_kl * 1.2), 1) AS pct_within_20,
       median(update_kl) AS median_kl
FROM t GROUP BY 1;
```

## 9. Reward components

Mean of each `rewards/*` component per step bucket. The components sum to the return, so this shows *where* the return comes from. Plot one run: `--x step --y mean_value --series component`.

```sql
SELECT c.run_id, CAST(e.global_step / :bucket AS INTEGER) * :bucket AS step, c.component,
       avg(c.value) AS mean_value, count(*) AS episodes
FROM reward_components c JOIN episodes e USING (run_id, episode)
WHERE c.run_id IN selected
GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;
```

Components by outcome, e.g. how much a stuck race loses to the time penalty vs the stuck penalty. Keep `outcome = 'other'` out of comparisons:

```sql
SELECT c.run_id, e.outcome, c.component, count(*) AS episodes, avg(c.value) AS mean_value
FROM reward_components c JOIN episodes e USING (run_id, episode)
WHERE c.run_id IN selected AND e.outcome IN ('completed', 'stuck')
GROUP BY 1, 2, 3 ORDER BY 1, 2, 3;
```

## 10. Hyperparameter comparison

Joins config values to outcome statistics across all non-empty training runs. Add any `config` key you need (see `tags.md`).

```sql
SELECT r.id AS run_id, r.architecture, r.config ->> 'learning_rate' AS lr,
       r.config ->> 'lr_schedule' AS schedule, r.config ->> 'ent_coef' AS ent_coef,
       r.config ->> 'seq_length' AS seq_len, r.config ->> 'num_envs' AS envs, r.global_step,
       count(*) FILTER (WHERE e.outcome IN ('completed', 'stuck')) AS decided,
       round(100.0 * count(*) FILTER (WHERE e.outcome = 'completed')
             / NULLIF(count(*) FILTER (WHERE e.outcome IN ('completed', 'stuck')), 0), 1) AS completion_pct,
       median(e.estimated_race_time_seconds) AS median_s
FROM runs r JOIN episodes e ON e.run_id = r.id
WHERE r.mode = 'training'
GROUP BY r.id ORDER BY r.started_at;
```

Runs of different lengths aren't comparable on whole-run statistics. Compare at a matched step range: add `AND e.global_step < 5000000` to the join. For seed replicates, aggregate their per-run values with `avg` and `stddev`.

## 11. Driving behaviour of completed races

```sql
SELECT run_id, CAST(global_step / :bucket AS INTEGER) * :bucket AS step, count(*) AS finishes,
       avg(wall_hits) AS wall_hits, avg(drift_boosts) AS drift_boosts,
       avg(mushrooms_used) AS mushrooms_used, avg(mushrooms_wasted) AS mushrooms_wasted,
       avg(avg_speed) AS avg_speed, avg(avg_progress_per_step) AS progress_per_step
FROM episodes WHERE run_id IN selected AND outcome = 'completed'
GROUP BY 1, 2 ORDER BY 1, 2;
```

## 12. Checkpoints and their nearby performance

Each saved checkpoint with the training races in the `:window` steps before it, e.g. `--param window=500000`. Use it to pick a checkpoint for `python main.py --eval --load-checkpoint <checkpoint_path>`. Training races sample actions while evaluation takes the most likely one, so this ranks checkpoints rather than predicting their evaluation times.

```sql
SELECT u.run_id, u.update_number, u.global_step, u.checkpoint_path,
       count(e.episode) FILTER (WHERE e.outcome IN ('completed', 'stuck')) AS decided,
       round(100.0 * count(e.episode) FILTER (WHERE e.outcome = 'completed')
             / NULLIF(count(e.episode) FILTER (WHERE e.outcome IN ('completed', 'stuck')), 0), 1) AS completion_pct,
       median(e.estimated_race_time_seconds) AS median_s
FROM updates u
LEFT JOIN episodes e ON e.run_id = u.run_id
     AND e.global_step > u.global_step - :window AND e.global_step <= u.global_step
WHERE u.run_id IN selected AND u.checkpoint_path IS NOT NULL
GROUP BY u.run_id, u.update_number ORDER BY u.run_id, u.update_number;
```

## 13. Run lineage

Walks a resumed (or evaluation) run back through the checkpoints it loaded, with step ranges. A parent missing from `runs` was deleted from `runs/`.

```sql
WITH RECURSIVE chain(id, source_run_id, mode, initial_global_step, global_step, started_at, depth) AS (
    SELECT id, source_run_id, mode, initial_global_step, global_step, started_at, 0 FROM runs WHERE id = :run
    UNION ALL
    SELECT r.id, r.source_run_id, r.mode, r.initial_global_step, r.global_step, r.started_at, c.depth + 1
    FROM runs r JOIN chain c ON r.id = c.source_run_id WHERE c.depth < 50
)
SELECT depth, id AS run_id, mode, initial_global_step, global_step, started_at
FROM chain ORDER BY depth DESC;
```

## 14. Throughput and wall-clock progress

`steps_per_second` (`charts/SPS`) is the average since the run's process started, not per update. `hours` counts from the run's first update.

```sql
SELECT run_id, update_number, global_step, steps_per_second,
       (wall_time - first_value(wall_time) OVER (PARTITION BY run_id ORDER BY update_number)) / 3600.0 AS hours
FROM updates WHERE run_id IN selected
ORDER BY run_id, update_number;
```

## 15. Any other tag

Tags the parser doesn't know (see `tblogs.py schema`) are in `scalars`, e.g. `--param tag=charts/new_metric`.

```sql
SELECT run_id, global_step, value
FROM scalars WHERE run_id IN selected AND tag = :tag
ORDER BY run_id, global_step;
```
