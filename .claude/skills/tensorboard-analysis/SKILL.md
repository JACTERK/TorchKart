---
name: tensorboard-analysis
description: Interactive analysis of TorchKart's TensorBoard event logs (runs/*/events.out.tfevents.*), producing tables, PNG charts or interactive HTML charts. Use when the user asks about TensorBoard logs, tfevents or scalars; reward-component breakdowns (rewards/progress, time, wall, finish, stuck); update_kl or how the adaptive learning rate behaves; which checkpoint to evaluate; or how training is going when PostgreSQL logging is disabled or unreachable, or for runs that were never logged to the database.
---

# TensorBoard log analysis

Answer questions about training and evaluation runs from their TensorBoard event files with read-only SQL, then present the result as a table, a PNG chart, or an interactive HTML chart. Ask the user when the question is ambiguous. Ground every answer in the data you actually queried.

This is the TensorBoard counterpart of the `run-analysis` skill, which covers the PostgreSQL database.
- **Only here:** reward components, `update_kl`, and runs logged without the database.
- **Only in the database:** race ids, controller inputs and replays, environment indices, specific infrastructure outcomes, and git revisions.
- For other questions, both give the same race and update numbers. Use whichever is available, and prefer the database when the distinction between infrastructure outcomes matters.

## Tools

Run the helper from the repo root (works in WSL and native Windows):

```bash
TB="uv run .claude/skills/tensorboard-analysis/scripts/tblogs.py"
$TB runs [--all]                        # overview: live/ended, steps, updates, episodes, completion %, best/median time, checkpoints
$TB schema                              # cache tables and columns, plus every tag and where it is stored
$TB tags RUN                            # one run's tags with counts and step ranges
$TB query "SQL" | --file q.sql [--run ID ...] [--param k=v ...] [--limit 50] [--csv [PATH]] [--json [PATH]]
$TB plot  "SQL" | --file q.sql --x COL --y COL[,COL] [--series COL] [--kind line|scatter|bar|hist|box]
          [--rolling N] [--density] [--logy] [--title T] [--xlabel L] [--ylabel L] [--out PATH] [--run/--param ...]
```

**Cache.**
- Each command first syncs a SQLite cache, `analysis/tblogs.sqlite`, with the event files and re-reads only new or changed runs. This takes about 1 s per 10 MB, and the helper notes it on stderr.
- Every command takes `--logdir DIR` (default `runs/`) and `--rebuild`, which re-reads everything. The cache is disposable, and event files are only ever read.

**SQL.**
- The SQL is **SQLite**, not PostgreSQL:
  - `config ->> 'key'` reads config values.
  - `count(*) FILTER (WHERE …)` and window functions work.
  - There are no `::` casts; use `CAST(x AS REAL)`. Integer division truncates.
  - The helper adds `median(x)`, `percentile(x, p)` (with p from 0 to 1, interpolated like `percentile_cont`) and `stddev(x)` (sample).
- `--run` takes the 8-character id shown in tables, a longer prefix of the full UUID, or the directory name, and is repeatable. It binds `:run` (the first) and fills a temp table `selected`, so filter with `run_id IN selected`.
- `--param name=value` binds `:name`, with numbers bound as numbers.
- Queries run one statement at a time on a read-only connection.

**Output and dependencies.**
- Output files default to `analysis/<timestamp>-<slug>.*`, which is gitignored.
- Tables, charts and exports come from the run-analysis helper (`.claude/skills/run-analysis/scripts/rundb.py`), so that skill must be installed too. This skill doesn't need the database.
- If `uv` is missing, `python .claude/skills/tensorboard-analysis/scripts/tblogs.py ...` works in the training environment, which has `tensorboard` and `matplotlib`.

## References (load on demand)

- `reference/tags.md`: tables, columns, which tag feeds which column, and the **pitfalls**. Read it before your first analysis in a session; it decides what counts as a failure, what is comparable, and which runs to ignore.
- `reference/recipes.md`: tested SQL for learning curves, percentiles, outcome mix, PPO diagnostics, per-head entropy, KL control, reward components, hyperparameter comparison, driving behaviour, checkpoints, lineage, throughput and unknown tags. Start from a recipe rather than writing SQL from scratch.

## Workflow

### 1. Orient
Run `$TB runs` first, every time. It shows which runs exist, which are live, and their sizes. Your questions and answers must use these real ids and numbers.

### 2. Clarify (interactive)
Check the request against these dimensions:

| Dimension | Typical options |
| --- | --- |
| Runs | latest run · a specific id · all non-empty training runs · runs filtered by a config value · seed replicates |
| Metric | completion rate · race time (best/median/percentiles) · return or a reward component · stuck rate · a PPO diagnostic (incl. `update_kl`) · driving behaviour |
| Window / x-axis | whole run · last N steps · `global_step` (default for learning curves) · update · wall time (throughput only) |
| Granularity | step bucket size · rolling window in races/updates |
| Output | markdown table · PNG chart · interactive HTML chart · several of these |

If any dimension that changes the answer is unresolved, ask **one** `AskUserQuestion` call with at most 4 questions before querying:
- Use real options from step 1 (e.g. "c729ac24 (live, 8.5M steps)"), and put the recommended option first, marked "(Recommended)".
- **Always ask about output format** unless the user already named it. The user chooses per request between a table, a PNG chart and an interactive HTML chart; a combination is allowed.
- Don't ask when the request or an obvious default settles it. For example, "best race time of 5b11a3fd" needs no questions and gets a table. Don't re-ask anything answered earlier in the session.
- Ask again mid-analysis only when the data contradicts the request's premise. Examples: the chosen run has no completed races or no updates, or the runs straddle the reward rework in a return comparison.

### 3. Query
- Adapt a recipe, and use `--limit` to keep chat output short.
- Sanity-check the result before presenting it: row counts, NULLs, sample sizes per bucket, and whether a run is live.
- Apply the pitfalls in `tags.md`:
  - Count only `completed` and `stuck` in rates; `other` is infrastructure or shutdown.
  - Align runs by `global_step`.
  - Don't compare returns or reward components across reward versions.

### 4. Present

**Table.** Paste the helper's markdown table, ≤ 20 rows. For more rows, show the head or an aggregate in chat and write the rest with `--csv`, giving the path.

**PNG chart.** Use `$TB plot`:
- Pick the form by the job:
  - change over training: `line` with x=`global_step`, or `--rolling N` over per-episode points
  - a distribution: `hist --density` for several runs, or `box`
  - a comparison across runs or categories: `bar`
  - a relationship: `scatter`
- One measure per chart, never two y-scales. For several measures, make several charts. Reward components share one scale, so they can share a chart as series.
- At most 8 series; for scatter, keep it to 3. Series colours follow the entity (sorted labels), so the same run gets the same colour in every chart.
- Give it a descriptive `--title` and axis labels with units (e.g. `--ylabel "race time (s)"`).
- **Look at the PNG with the Read tool before reporting it**: check for overlapping labels, empty series, and an axis range dominated by outliers (use `--logy` or filter). Then give the user the path.

**Interactive HTML chart.**
1. Export the data with `$TB query ... --json`.
2. If the Artifact tool is available, follow its instructions for a new page (quickstart first, plus the `artifact-design` and `dataviz` skills). Embed the JSON inline, load the chart library from cdnjs (e.g. Chart.js), add hover tooltips, add a table view of the same data, and publish.
3. Otherwise write a self-contained HTML file to `analysis/` and give its path.
4. Keep the data small (aggregate or sample to roughly 5k points or fewer).

### 5. Interpret
- State the answer in numbers with sample sizes ("median 116.2 s over 12,291 finishes"). Don't only describe the chart.
- Name the caveats that apply:
  - a live run that is still changing
  - small buckets
  - training races that sample actions (vs evaluation)
  - a reward-version boundary
  - `other` episodes
  - seed differences
  - differing run lengths
- Offer one or two concrete follow-ups, for example:
  - "compare at matched steps"
  - "evaluate checkpoint 720 with `python main.py --eval --load-checkpoint <checkpoint_path>` on Windows"
  - "look up the race ids and replay the best race with the run-analysis skill"
- Refer to runs by their 8-character ids in prose.

## Examples

- **"Where does c729ac24's return come from?"** Ask about output format. Run recipe 9 with `--run c729ac24 --param bucket=1000000` and plot `mean_value` by `step` with `--series component`. Then point out the trade-off between the time penalty and progress.
- **"Is KL staying near the target?"** Run recipe 8. Plot `kl_avg10` against `target_kl`, and `learning_rate` with `--logy`, as two charts, and report the in-band percentages from the second query. Under a `linear` schedule the LR doesn't react to KL, so say so. Adaptive runs without `final_desired_kl` in their config used the older, noise-driven rule.
- **"Which checkpoint of 5b11a3fd should I evaluate?"** No questions needed. Run recipe 12 with `--param window=500000` and answer with a table. Recommend the checkpoint with the best median among those with a high completion rate and enough races, and give the eval command.
- **"How is training going?" with database logging off.** Run `runs` and see one live run. Ask which run, which metric (completion and median time recommended) and the output format. Then run recipe 2 with `--param bucket=1000000` and plot `completion_pct` and `median_s` as two charts.
