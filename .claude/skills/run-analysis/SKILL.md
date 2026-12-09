---
name: run-analysis
description: Interactive analysis of TorchKart training and evaluation runs logged to PostgreSQL, producing tables, PNG charts or interactive HTML charts. Use when the user asks how training is going, wants to compare runs or hyperparameters, or asks about race times, completion or stuck rates, learning curves, outcomes, PPO diagnostics (loss, KL, entropy, LR, explained variance), per-environment behaviour, the best races, or a race's actions, or asks to chart or tabulate anything from the runs/races/training_updates database.
---

# Run analysis

Answer questions about logged runs with read-only SQL, then present the result as a table, a PNG chart, or an interactive HTML chart. Ask the user when the question is ambiguous. Ground every answer in the data you actually queried.

## Tools

All database access goes through the helper. Run it from the repo root (works in WSL and native Windows):

```bash
RUNDB="uv run .claude/skills/run-analysis/scripts/rundb.py"
$RUNDB runs [--all]                     # overview: effective status, steps, races, completion %, best/median time
$RUNDB schema                           # live columns + applied migrations
$RUNDB query "SQL" | --file q.sql [--run ID ...] [--param k=v ...] [--limit 50] [--csv [PATH]] [--json [PATH]]
$RUNDB plot  "SQL" | --file q.sql --x COL --y COL[,COL] [--series COL] [--kind line|scatter|bar|hist|box]
             [--rolling N] [--density] [--logy] [--title T] [--xlabel L] [--ylabel L] [--out PATH] [--run/--param ...]
$RUNDB actions RACE_ID [--csv [PATH]]   # decode a race's stored inputs into per-head action distributions
```

- `--run` takes a run id or a unique prefix (the 8 characters shown in tables) and is repeatable. It binds `%(run)s` (the first id) and `%(runs)s` (a `uuid[]`, use it as `run_id = ANY(%(runs)s)`). With any `--run`/`--param`, write a literal `%` as `%%`.
- Output files default to `analysis/<timestamp>-<slug>.*`, which is gitignored.
- The session is read-only and every transaction is rolled back. Writes, migrations and deletes are never part of this skill. If the user wants data changed, point them to the README instead.
- Credentials come from `.env` via `src/database.py`. Never print `.env` or the password.
- If `uv` is missing, `python .claude/skills/run-analysis/scripts/rundb.py ...` works in an environment with `requirements.txt` installed.
- If the connection fails, the PostgreSQL container is probably down. Tell the user to run `docker compose up -d --wait postgres` on Windows. Don't try to start it yourself.
- Use the `tensorboard-analysis` skill instead when the database is disabled or down, or when the question needs reward components or `update_kl`, which only TensorBoard logs. It offers the same commands over the TensorBoard event files.

## References (load on demand)

- `reference/schema.md`: column meanings and **pitfalls**. Read it before your first analysis in a session; it decides what counts as a failure, what is comparable, and which runs to ignore.
- `reference/recipes.md`: tested SQL for learning curves, percentiles, outcome mix, PPO diagnostics, per-head entropy, hyperparameter comparison, per-environment spread, driving behaviour, lineage, best races and throughput. Start from a recipe rather than writing SQL from scratch.

## Workflow

### 1. Orient
Run `$RUNDB runs` first, every time. It shows which runs exist, which are live or stale, and their sizes. Your questions and answers must use these real ids and numbers.

### 2. Clarify (interactive)
Check the request against these dimensions:

| Dimension | Typical options |
| --- | --- |
| Runs | latest run · a specific id · all completed training runs · runs filtered by a config value · seed replicates |
| Metric | completion rate · race time (best/median/percentiles) · reward · stuck rate · a PPO diagnostic · driving behaviour |
| Window / x-axis | whole run · last N steps · `global_step` (default for learning curves) · update · wall time (throughput only) |
| Granularity | step bucket size · rolling window in races/updates |
| Output | markdown table · PNG chart · interactive HTML chart · several of these |

If any dimension that changes the answer is unresolved, ask **one** `AskUserQuestion` call with at most 4 questions before querying:
- Use real options from step 1 (e.g. "c729ac24 (running, 2.8M steps)"), and put the recommended option first, marked "(Recommended)".
- **Always ask about output format** unless the user already named it. The user chooses per request between a table, a PNG chart and an interactive HTML chart; a combination is allowed.
- Don't ask when the request or an obvious default settles it. For example, "best race time of 5b11a3fd" needs no questions and gets a table. Don't re-ask anything answered earlier in the session.
- Ask again mid-analysis only when the data contradicts the request's premise, e.g. the chosen run has no completed races, it is stale, or the runs differ in git revision for a reward comparison.

### 3. Query
- Adapt a recipe, and use `--limit` to keep chat output short.
- Sanity-check the result before presenting it: row counts, NULLs, sample sizes per bucket, and that a "running" run is really live.
- Apply the schema pitfalls: exclude infrastructure outcomes from rates, align runs by `global_step`, don't compare rewards across git revisions, and flag `lost_races`/`lost_updates` > 0.

### 4. Present

**Table.** Paste the helper's markdown table, ≤ 20 rows. For more rows, show the head or an aggregate in chat and write the rest with `--csv`, giving the path.

**PNG chart.** Use `$RUNDB plot`:
- Pick the form by the job:
  - change over training: `line` with x=`global_step`, or `--rolling N` over per-race points
  - a distribution: `hist --density` for several runs, or `box`
  - a comparison across runs or categories: `bar`
  - a relationship: `scatter`
- One measure per chart, never two y-scales. For several measures, make several charts.
- At most 8 series; for scatter, keep it to 3. Series colours follow the entity (sorted labels), so the same run gets the same colour in every chart.
- Give it a descriptive `--title` and axis labels with units (e.g. `--ylabel "race time (s)"`).
- **Look at the PNG with the Read tool before reporting it**: check for overlapping labels, empty series, and an axis range dominated by outliers (use `--logy` or filter). Then give the user the path.

**Interactive HTML chart.**
1. Export the data with `$RUNDB query ... --json`.
2. If the Artifact tool is available, follow its instructions for a new page (quickstart first, plus the `artifact-design` and `dataviz` skills). Embed the JSON inline, load the chart library from cdnjs (e.g. Chart.js), add hover tooltips, add a table view of the same data, and publish.
3. Otherwise write a self-contained HTML file to `analysis/` and give its path.
4. Keep the data small (aggregate or sample to roughly 5k points or fewer).

### 5. Interpret
- State the answer in numbers with sample sizes ("median 110.5 s over the last 606 finishes"). Don't only describe the chart.
- Name the caveats that apply: a live run still changing, stale or interrupted runs, small buckets, a different git revision or dirty tree, logging losses, seed differences, or differing run lengths.
- Offer one or two concrete follow-ups (e.g. "compare at matched steps", "decode the actions of the best race", "replay it with `python replay_race.py <full-id>` on Windows").
- Refer to runs by their 8-character short ids in prose.

## Examples

- "How is training going?" Run `runs`, see one live run. Ask: which run (live c729ac24 vs completed 5b11a3fd vs both), which metric (completion and median time recommended), and output format. Then use recipe 2 with `--param bucket=1000000` and plot `completion_pct` and `median_s` as two charts.
- "What's the best lap time so far?" No questions needed (the database only has whole-race times; say so). Use recipe 3 or 12 and answer with a short table.
- "Does a higher entropy coefficient help?" Use recipe 8. If the runs differ in more than `ent_coef`, or have different lengths, say so, and ask whether to compare at matched steps.
