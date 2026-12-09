# TorchKart

TorchKart is a modern Proximal Policy Optimization (PPO) agent for Mario Kart 64, featuring a modular training pipeline, a causal Transformer policy for long-range temporal reasoning, and an imitation-learning pre-training stage. The codebase has been reorganized from a single monolithic script into a clean `src/` package for easier experimentation.

> **Latest Advancement:** Causal Transformer policy architecture replacing frame stacking with attention-based temporal reasoning, along with a full imitation-learning pipeline and automatic emulator management.

![20 Clients Learning](docs/cover.png)

## Components

### `mk64_interface.lua`

A Lua script that interfaces between the BizHawk emulator and the Python server. It uses TCP sockets to communicate, reading game memory, sending state data to the server, receiving commands, and executing them. It supports multi-discrete actions (`throttle`, `steering`, `drift`, `item`), frame skipping, and a demo recording mode for imitation learning.

See [`docs/mk64_interface.md`](docs/mk64_interface.md) for full details on the protocol and memory map.


### `src/environment.py` / `MK64Env`

A custom [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) vectorized environment for Mario Kart 64. It handles parsing and pre-processing raw memory bytes into 14 normalized observation features, computing a race-time reward (track progress, elapsed time, wall hits, finishing, and getting stuck), frame skipping to reduce network traffic, frame stacking for temporal context, stuck detection, and automatic crash recovery via `EmulatorManager`.

The action space is `MultiDiscrete([3, 5, 2, 2])` for `[throttle, steering, drift, item]`.

#### Reward

The reward is designed so that finishing the race sooner always earns a higher return:

```text
reward = 0.5 * (new_progress - old_progress)   # path points; negative when driving backwards
         - 3.75 * frame_skip / 60              # 3.75 per simulated second (0.25 per step at frame_skip 4)
         - 1.0 * wall_hit                      # each step a wall value changes (contact)
         + 100 * finished                      # crossing the line to end lap 3
         - 20 * stuck                          # 61 consecutive steps without forward progress
```

The progress counter is cumulative across laps, so every completed race earns the
same progress total: 956.5 on Luigi Raceway, where a race from the savestate covers
1,913 cumulative path points (the start is about 20 points behind the line, then three
631-point laps). A completed race therefore returns `1056.5 - 3.75 * race_seconds`,
minus one per wall-contact step, and every second saved adds 3.75.
Finishing takes precedence over the stuck penalty on the same step. The weights are
class constants on `MK64Env`.

Speed, drifting, and items earn no direct reward; they pay off only through the
progress they produce. The previous reward also paid for speed on every step, which
tracked distance driven rather than race time and held completed races near a
return of 1,700 however quickly they finished. Its drift bonus tested the mushroom
bit instead of the mini-turbo bit, so it penalized nearly every drift.

TensorBoard logs each episode's components under `rewards/progress`,
`rewards/time`, `rewards/wall`, `rewards/finish`, and `rewards/stuck`; they sum to
`charts/episodic_return`. `charts/drift_boosts` counts mini-turbo activations
(effects bit `0x100`), and the mushroom charts remain diagnostics.

Returns from different reward versions are not comparable. Compare runs by
completion rate and `charts/completed_race_time` with matched seeds and training
budgets. Start new training runs from scratch rather than resuming checkpoints
trained on the old reward: their value function expects the old return scale, and
the old drift penalty discouraged drifting.


### `src/agent.py` / `ActorCriticMLP` & `ActorCriticTransformer`

Two policy architectures:

- **ActorCriticMLP** (default): A shared-body MLP with separate actor heads per action dimension. Uses frame stacking for temporal context.
- **ActorCriticTransformer**: A causal transformer that attends over a sequence of observation frames, replacing frame stacking with attention-based temporal reasoning. Enabled with `--use-transformer`.

Both architectures use orthogonal weight initialization and per-head action distributions.

## Results

[View the results here](docs/torchkart.pdf).

## Installation

### Setup Environment

To begin, obtain a legal ROM for Mario Kart 64, rename it to `marioKart.n64`, and place it in the `rom` directory.

The version of BizHawk used for this project is `2.11 (x64)` for Microsoft Windows. The emulator can be downloaded
[here](https://github.com/TASEmulators/BizHawk/releases/tag/2.11). Note that the Windows binary is the only version
supported by this program.

- Create a new folder called `bizhawk` that will be used to store the required files for the BizHawk emulator.
- Decompress the contents of `BizHawk-2.11-win-x64.zip` into the `bizhawk` folder.
- Copy the contents of the `Lua` folder into the `bizhawk/Lua` folder. Click yes if it asks to replace any files.

### Create a Save State

Run `python launch_emulators.py --num-envs=1` to open one EmuHawk instance with the ROM loaded. Progress
through the menus and start a new time trial on the course of your choosing (the main one tested on was Luigi's
Circuit).

When the race begins, go to `File`, `Save State`, and `Save Named State...`. Save the state to the project root folder
as `mk64_start.state`. This will be the state that is loaded when the environment tells the client to reset.

Create or edit `.env` in the project root (beside `mk64_interface.lua`) and set the
absolute Windows path of your save state file:

```dotenv
SAVESTATE_PATH="C:/path/to/TorchKart/mk64_start.state"
```

Use forward slashes as shown. The Lua script reads this file when it starts;
restart the script after changing the path. An existing `SAVESTATE_PATH` process
environment variable takes precedence. `.env` is ignored by Git.

### (Optional) Set Up TensorBoard

TensorBoard can be used to visualize agent performance over time.

- Install TensorBoard with `pip install tensorboard`
- Run it with `python -m tensorboard.main --logdir=runs`

TensorBoard will be accessible on localhost at `http://localhost:6006`.

#### Analysing TensorBoard logs with the helper or Claude Code

`.claude/skills/tensorboard-analysis/` is a Claude Code skill for exploring the
TensorBoard logs in `runs/` without the database. It is the counterpart of the
[run-analysis skill](#analysing-runs-with-the-helper-or-claude-code). Ask Claude Code
a question such as "where does my latest run's return come from?" or "which checkpoint
should I evaluate?". It lists the runs, asks clarifying questions where needed, and
answers with a table, a PNG chart, or an interactive HTML chart. Its helper also works
on its own from the repository root, in WSL or Windows, with
[uv](https://docs.astral.sh/uv/), or plain `python` where `tensorboard` and
`matplotlib` are installed:

```bash
uv run .claude/skills/tensorboard-analysis/scripts/tblogs.py runs
uv run .claude/skills/tensorboard-analysis/scripts/tblogs.py query "SELECT outcome, count(*) FROM episodes WHERE run_id = :run GROUP BY 1" --run 5b11a3fd
uv run .claude/skills/tensorboard-analysis/scripts/tblogs.py plot --run 5b11a3fd --x global_step --y estimated_race_time_seconds --rolling 200 \
  "SELECT global_step, estimated_race_time_seconds FROM episodes WHERE run_id = :run AND outcome = 'completed'"
```

The helper reads the event files into SQLite tables:
- `runs`, with the logged hyperparameters as JSON in `config`
- `episodes`, one per race attempt
- `reward_components`, the `rewards/*` tags
- `updates`, PPO diagnostics including `update_kl`, with the matching checkpoint path

The tables are cached in the gitignored `analysis/tblogs.sqlite`, and only new or
changed runs are re-read. `--rebuild` re-reads everything. Queries use SQLite syntax on
a read-only connection, plus `median`, `percentile` and `stddev` aggregates.

TensorBoard does not record why an attempt ended. The helper marks attempts as
`completed`, `stuck`, or `other`, where `other` covers shutdowns, emulator crashes and
recovery resets, so completion rates match the database's. Tested SQL for common
questions is in `.claude/skills/tensorboard-analysis/reference/recipes.md`.

## Start Training

To save run results in PostgreSQL, complete the [database setup](#postgresql-run-logging)
first. The training script connects to an existing database; it does not start
Docker or the PostgreSQL container.

A single command launches the emulators and starts training:

```
python main.py --num-envs=20 --total-timesteps=250000000 --save-interval=60
```

The training script automatically launches the BizHawk emulators, waits for all clients to connect, then begins training. Emulators are arranged in a grid on the left side of your screen — control the layout with `--grid-cols` (default 5) and `--grid-fraction` (default 0.33).

If you prefer to manage emulators manually (e.g., for distributed setups), you can still use `launch_emulators.py` in a separate terminal and run `main.py` without the auto-launch.

### Loading a Checkpoint

To resume from a checkpoint, add the `--load-checkpoint` flag:

```
python main.py --num-envs=20 --load-checkpoint=runs/<experiment>/checkpoint_update_N.pth
```

This restores agent weights, optimizer state, the update counter, and global step.
See [Learning-Rate Schedules](#learning-rate-schedules) for how each schedule sets
the learning rate after resuming.

### Setting the Random Seed

Use `--seed` to set the PyTorch and NumPy random seed before the model is initialized:

```bash
python main.py --seed 42
```

The default is `0`; accepted values range from `0` through `4294967295`. The seed is recorded in TensorBoard's hyperparameters. It controls model initialization, policy sampling, and NumPy shuffling, but does not seed Mario Kart's internal RNG or restore the RNG state of a resumed checkpoint.

### Learning-Rate Schedules

`--lr-schedule` controls how the learning rate changes during training:

| Schedule | Behavior |
| --- | --- |
| `linear` | Default. Decays from `--learning-rate` to 0 over `--total-timesteps`. |
| `constant` | Uses `--learning-rate` for every update. |
| `adaptive` | Adjusts the rate after each update to keep the policy change near `--desired-kl`. |

```bash
python main.py --num-envs=20 --total-timesteps=250000000 --lr-schedule adaptive \
    --desired-kl 0.01 --final-desired-kl 0.002 --kl-anneal-start 0.65
```

The linear rate at a given update depends on the budget, so resuming with a
different `--total-timesteps` changes it. The constant rate replaces any rate
stored in a loaded optimizer state, such as the `1e-3` saved by pretraining.

The adaptive schedule averages the approximate KL divergence over each update's
final epoch (`losses/update_kl`). One update's value is noisy, so the schedule
keeps a running average of it (each new update weighs 10%) and compares that
average with the current KL target. If the average is more than 10% above the
target, the rate is divided by 1.05; if more than 10% below, it is multiplied by
1.05; otherwise it holds. A single noisy update moves the average only a tenth of
the way, so it can't change the rate on its own. The rate stays between `--min-lr`
(default `1e-6`) and `--max-lr` (default `1e-3`), which must bracket
`--learning-rate`. Each new rate applies from the next update, so
`charts/learning_rate` and the database's `learning_rate` show the rate each
update used. The rate changes once per update rather than per minibatch because
the defaults take 1,280 optimizer steps per update (128 minibatches × 10 epochs).

The KL target is `--desired-kl` (default `0.01`) until `--kl-anneal-start` of
training (a fraction, default `0`), then moves linearly to `--final-desired-kl`
at the last update. `--final-desired-kl` defaults to `--desired-kl`, which keeps
the target constant; it must be positive and at most `--desired-kl`. A constant
target holds the rate roughly level to the end, so the policy never settles the
way it does under `linear`. Lowering the target late in training (the example
above starts at 65% and ends at `0.002`, about where linear runs' KL ends) lets
the schedule lower the rate for that phase. The target depends on the update
number and the budget, so, as with `linear`, resuming with a different
`--total-timesteps` changes it.

Adaptive checkpoints store the next update's rate as `adaptive_lr` and the KL
average as `adaptive_kl_ema`. Resuming with `--lr-schedule adaptive` continues
from them, within the current bounds; pretrained, older, and linear or constant
checkpoints start at `--learning-rate`, and checkpoints without an average
restart it from the first update.

TensorBoard logs the averaged KL as `losses/update_kl` for every schedule, while
`losses/approx_kl` and the database's KL column still report the last minibatch.
Set `--desired-kl` near the values of runs that learned well: a much lower target
lowers the rate and slows learning. When fine-tuning a pretrained checkpoint, start
low (for example, `--learning-rate 5e-5`) and let the schedule raise it. If the
rate stays at `--max-lr` while the `entropy/*` charts collapse, lower `--max-lr`.

### Repeating Training Runs

Use native Windows Python to run a batch of independent training attempts:

```powershell
python manage_runs.py --num-runs 10 --random-seeds --num-envs 20 --total-timesteps 250000000 --save-interval 60
```

The manager accepts the same training options as `main.py`, plus:

| Option | Behavior |
| --- | --- |
| `--num-runs N` | Required positive number of attempts. Failed attempts count toward this total. |
| `--random-seeds` | Generate a distinct random seed per attempt, in `0..4294967295`. Overrides `--seed`. Disabled by default. |
| `--seed N` | Reuse this seed for every attempt when random generation is disabled. Default `0`. |

For example, `python manage_runs.py --num-runs 3 --seed 42` repeats the default
training configuration three times with seed 42. Each attempt starts in a fresh
Python process with its own model, optimizer, run UUID, and output directory.
If `--load-checkpoint` is supplied, every attempt reloads that same checkpoint;
the timestep budget retains `main.py`'s resume semantics. The manager supports
training only; use `main.py --eval` for evaluation.

Before starting the next attempt, the manager closes all emulators belonging to
the previous attempt and waits for their processes to exit. This includes
replacement emulators created during crash recovery. Manually opened emulators
are left alone. Recovery from an emulator crash still happens inside the current
run; it does not consume another attempt. An unrecoverable training error marks
the attempt as failed, closes its emulators, and advances to the next attempt.
The batch stops if it cannot establish process ownership or verify cleanup.

Press **Ctrl+C** to stop the entire batch. The worker gets up to 30 seconds to
finish cleanup and logging before its processes are forcibly closed. No further
attempts start. The console prints each UUID, seed, and outcome, then a count of
completed, failed, and interrupted attempts. Exit codes are `0` for all completed,
`1` for failures, `130` for interruption, and `2` for invalid CLI arguments.

With [database logging](#postgresql-run-logging) enabled, each attempt gets its
own `runs` row and effective seed. Statuses are `completed`, `failed`, and
`interrupted`; failed runs also store `error_type` and `error_message` (up to 2,000
characters). Python tracebacks remain in console output. Abrupt worker exits
record an exit-code reason when no more specific error was saved. Logging stays
best effort: disabled logging or database outages do not stop the batch, and
records can be missing. The manager does not start PostgreSQL automatically.

### Evaluating a Checkpoint

Add `--eval` to run a saved policy without training:

```bash
python main.py --eval --load-checkpoint runs/<experiment>/checkpoint_update_N.pth --num-envs 1 --seed 42
```

Evaluation chooses the most likely action for each control and continues across episode resets until you press **Ctrl+C**, or until `--eval-episodes` races have finished (below). It requires an existing checkpoint containing `agent_state_dict`; optimizer state and training counters are not required. No training updates or new checkpoints are produced, and `--total-timesteps` and other training settings are ignored.

For a fixed-length benchmark, add `--eval-episodes N`. Evaluation then stops by itself after N races that ended in a finish or a stuck termination, counted across all emulators. Emulator crashes and recovery resets don't count. With several emulators the last step can finish a few extra races, and they are all kept:

```bash
python main.py --eval --load-checkpoint runs/<experiment>/checkpoint_update_720.pth --use-transformer --seq-length 128 --num-envs 1 --eval-episodes 3
```

Every evaluation, whether it stops by itself or with Ctrl+C, writes `eval_summary.json` to its `runs/MK64_EVAL_<timestamp>_<id>` folder. It has the checkpoint (path, source run, update, global step), the settings, the completion rate, race-time min/median/mean/max, counts of other outcomes, and one entry per race with its id, outcome, time, steps, reward, wall hits, mini-turbos and mushroom use. With database logging on, the same races are also stored as an `evaluation` run.

Because evaluation always picks the most likely action and the race starts from a fixed savestate, repeated races of one checkpoint are identical, so a few races are enough to confirm a checkpoint's time.

Match the checkpoint's architecture: for a Transformer checkpoint, also pass `--use-transformer` and the same `--seq-length` used during training. Environment and emulator flags work as usual. Episode metrics are printed and logged to a separate `runs/MK64_EVAL_<timestamp>_<id>` TensorBoard run.

## PostgreSQL Run Logging

Database logging is optional and configured through `.env` in the project root.
PostgreSQL runs in Docker Compose; training and the Windows BizHawk emulators stay
on the host. Complete the following setup before launching `main.py` or
`manage_runs.py` if you want results recorded from the first run.

### 1. Install the prerequisites

Install and open [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/),
using its WSL 2 backend and Linux containers. Wait until Docker Desktop reports
that its engine is running. PostgreSQL itself runs in the container; a separate
Windows PostgreSQL installation is unnecessary.

Open **Windows PowerShell** in the project root, beside `compose.yaml` and
`main.py`. Use native Windows Python and activate the same Python environment you
will use for training. Check Docker and install the Python dependencies:

```powershell
docker version
docker compose version
python -m pip install -r requirements.txt
python -m pip install tensorboard
```

`docker version` should show both client and server details. The requirements
include `psycopg[binary]` (the PostgreSQL driver) and `python-dotenv` (the `.env`
loader). TensorBoard is also imported by the training entrypoint, even if you do
not open its dashboard. Complete the ROM, BizHawk, and save-state setup above
before starting training.

### 2. Configure the shared environment file

Create `.env` from the template only if it does not already exist:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` and add or update these settings, keeping your existing
`SAVESTATE_PATH`. Replace the example password with a password of your own before
starting the container:

```dotenv
TORCHKART_DB_ENABLED=true
POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5432
POSTGRES_DB=torchkart
POSTGRES_USER=torchkart
POSTGRES_PASSWORD='replace-with-your-own-password'
```

| Setting | Purpose |
| --- | --- |
| `TORCHKART_DB_ENABLED` | Enables Python database logging. If omitted or `false`, training runs without connecting to PostgreSQL. It does not start or stop Docker. |
| `POSTGRES_HOST` | Address Python connects to. Keep `127.0.0.1` for this local Docker setup. |
| `POSTGRES_PORT` | Port on your Windows host. Default `5432`; use another free port such as `5433` if needed. |
| `POSTGRES_DB` | Database created on the container's first initialization and selected by Python. Default `torchkart`. |
| `POSTGRES_USER` | Database role created on first initialization and used by Python. Default `torchkart`. |
| `POSTGRES_PASSWORD` | Password assigned to that role on first initialization and used by Python. Required when logging is enabled. |

Compose and Python read the same `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`,
and `POSTGRES_PORT` values. The container always listens on port `5432` internally;
Compose publishes it at `127.0.0.1:POSTGRES_PORT`. For example, setting
`POSTGRES_PORT=5433` makes Python connect to `127.0.0.1:5433` without editing
`compose.yaml`. The training CLI's `--host` and `--port` configure emulator
communication, not this database connection.

Keep `.env` beside `compose.yaml`, not inside `src/`. Python loads this root file
explicitly; run the commands here from the project root so Compose uses it too.
Existing process environment variables take precedence over `.env`, so remove or
update stale `POSTGRES_*` or `TORCHKART_DB_ENABLED` overrides in your terminal.
Use single quotes around passwords containing `$` or `#`. `.env` is ignored by
Git, and database credentials are excluded from run configuration, TensorBoard,
and database warning messages.

### 3. Start PostgreSQL and wait for readiness

```powershell
docker compose up -d --wait postgres
docker compose ps postgres
```

The first start downloads the `postgres:18` image and initializes the configured
database and role in the persistent `postgres_data` volume. Later starts reuse
that data. The [Compose `--wait` option](https://docs.docker.com/reference/cli/docker/compose/up/)
waits for the service's health check; `docker compose ps postgres` should show
`healthy`. Leave Docker Desktop and the container running while TorchKart runs.

The initialization settings apply only to an empty data directory. Editing the
database name, user, or password in `.env` later does not update an existing
database or role. See the [official PostgreSQL image documentation](https://hub.docker.com/_/postgres)
for initialization behavior. To keep existing results, restore the original
settings or update the database/role through PostgreSQL before changing the
matching client settings.

### 4. Verify Python access and create the schema

In the same Python environment and terminal that will launch training, run:

```powershell
python -m src.database migrate
```

The expected output is:

```text
Database migrations applied.
```

This connects through the configured host port using Python's credentials and
applies pending SQL files in `migrations/`. It creates the `runs`, `races`,
`race_inputs`, and `training_updates` tables and tracks applied files in
`schema_migrations`.
Migrations are transactional and safe to rerun, including after updating the
checkout while keeping an existing Docker volume. This command does not launch
emulators or create a training run.

**The database is ready when the container is healthy and this command exits
successfully.** The container health check alone does not verify Python's
credentials or the application schema. If migration fails, resolve the error
before launching a run whose results you need to save.

### 5. Launch training, and repeat after a restart

After setup, use this PowerShell sequence before starting a training session.
The checks stop the sequence if PostgreSQL cannot start or migration fails:

```powershell
docker compose up -d --wait postgres
if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL did not become ready.' }

python -m src.database migrate
if ($LASTEXITCODE -ne 0) { throw 'Database connectivity or migration check failed.' }

python main.py --num-envs=20 --total-timesteps=250000000 --save-interval=60
```

Start Docker Desktop first after rebooting your computer. Replace the final
command with your evaluation command or `python manage_runs.py` invocation and
its required arguments when using those entrypoints. They use the same database
settings; neither starts PostgreSQL for you.

The console prints a run UUID. Use the [queries below](#querying-results) to
confirm its row appears in `runs`. Run the migration check again after changing
database settings or updating the checkout. Logging also applies migrations when
it connects, but its failures only warn and allow training to continue; the
explicit check above catches setup problems before any results can be missed.

### Troubleshooting setup

| Symptom | What to check |
| --- | --- |
| `docker` is unavailable, or Docker cannot connect to its daemon | Install/start Docker Desktop, reopen PowerShell if needed, and confirm `docker version` shows a server. Use Linux containers. |
| Compose rejects `--wait` | Update Docker Desktop/Compose to a version supporting `docker compose up --wait`. |
| Compose asks for `POSTGRES_PASSWORD` | Set a nonempty password in the root `.env` and run Compose from that directory. |
| Host port is already allocated | Set `POSTGRES_PORT` to a free port such as `5433`, then rerun `docker compose up -d --wait postgres` and migration. |
| The container does not become healthy | Run `docker compose logs --tail=100 postgres` to inspect PostgreSQL's startup error. |
| Migration reports `ModuleNotFoundError` | Install `requirements.txt` with the same `python -m pip` interpreter used to run migration and training. |
| Migration reports `ValueError` | Set `TORCHKART_DB_ENABLED=true`, a nonempty password, and an integer port between `1` and `65535`; check terminal environment overrides. |
| Migration reports `OperationalError` | Check container health, host/port, database name, and credentials. On an existing volume, use the credentials originally initialized or change the role through PostgreSQL. |
| Migration reports another schema error | Use a checkout containing all migrations already applied to this database and a role permitted to apply pending migrations. |
| Training starts but no results appear | Confirm logging is enabled and rerun migration in the launch terminal. Watch for database warnings; a successful training launch alone does not prove logging works. |

Database warnings intentionally omit full exception messages to avoid exposing
credentials. Records missed during an outage are not retried. For shutdown,
persistent storage, and backups, see [Persistence and backups](#persistence-and-backups).

### What is stored

| Table | Records |
| --- | --- |
| `runs` | One UUID per invocation, resolved CLI configuration and effective observation/action sizes, seed, architecture, runtime versions/device, Git revision/dirty flag, lifecycle timestamps/status, optional error type/message, latest counters, checkpoint provenance, and optional source-run FK. |
| `races` | One row per started attempt, with a `run_id` FK, environment/attempt number, outcome, step/update counters, duration, reward, speed, wall hits, progress, drift boosts, and mushroom usage/waste. |
| `race_inputs` | One row per race with at least one answered step, keyed by the race id: the frame skip, the zlib-compressed 4-byte action (throttle, steering, drift, item) of every answered step, and the final 50-byte emulator state. See [Replaying a Race](#replaying-a-race). |
| `training_updates` | One row per PPO update: learning rate, throughput, elapsed time, losses, entropy, KL, clipping, gradient norm, explained variance, head entropies, and checkpoint path when saved. |

`schema_migrations` tracks applied schema versions. All timestamps use timezone-aware
PostgreSQL timestamps. Each new execution gets its own immutable configuration
snapshot; loading a new-format checkpoint links `runs.source_run_id` to its original
run if that row exists. Older checkpoints work without a parent link. Evaluation
starts its own step counter at zero and does not produce training-update rows.
Run directories include an eight-character UUID suffix to avoid timestamp collisions.

Attempt outcomes are `completed`, `stuck`, `emulator_error`, `recovery_reset`,
`interrupted`, `run_end`, and `error`. Every simultaneous finish is logged. An
attempt begins with its first action; an idle environment immediately after reset
does not create an empty shutdown record. Crashes retain metrics collected before
the failure, and resets forced on other emulators receive `recovery_reset` records.
`run_end` denotes an unfinished attempt when the training budget ends normally.
A race's inputs cover exactly its `episode_steps` answered steps: an action whose
reply never arrived (an emulator crash) is not stored, and an attempt that ends
before its first answered step has no `race_inputs` row.

`estimated_race_time_seconds` is populated only for completed races and equals
`episode_steps * frame_skip / 60`. It measures simulated time from the saved state,
not Mario Kart's in-game timer. `wall_duration_seconds` includes elapsed real time
between the first action and the attempt ending, including training pauses.
`avg_progress_per_step` is path points advanced per step; the progress counter is
cumulative across laps. `drift_boosts` counts mini-turbo activations (rows written
before the reward rework counted drift releases during a mushroom boost instead).
Speed and mushroom metrics retain the environment's existing units and heuristics.
The `reward` column stores the episode total; the per-component breakdown is only
logged to TensorBoard. Unknown averages from zero-observation crashes are
NULL. Nonfinite numerical diagnostics are also stored as NULL.

PPO loss/entropy/KL/clip/gradient metrics reflect the **last minibatch**, matching
TensorBoard; explained variance uses the full rollout. Throughput uses steps and
elapsed time from the current invocation, including after a checkpoint resume.
The run/race step counter advances when a vector step is attempted; an interrupted
step may include actions without a received response. Run heartbeats are written
at most every 30 seconds during stepping, as well as on race/update writes.

If PostgreSQL is unavailable, logging warns and training continues. Connection and
statement timeouts are three seconds; reconnection is attempted no more than once
every 30 seconds. Records missed during outages are discarded, not retried.
`lost_races`/`lost_updates` count lost or unconfirmed writes and are persisted on the
next successful write; the console also reports them at shutdown. If only a race's
inputs cannot be saved, its `races` row is still written; the console warns once and
reports how many races cannot be replayed at shutdown. Consequently,
statistics from a run with logging losses are incomplete. A database outage during
shutdown or a forcibly killed process can leave `status='running'`; check
`last_seen_at` against your actual running processes. An idle or blocked emulator
can also delay the heartbeat.

### Querying results

Open a SQL prompt (the inner shell expands the container's configured credentials):

```bash
docker compose exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

List runs and retrieve completed races for a run:

```sql
SELECT id, mode, architecture, seed, started_at, status, error_type, error_message,
       lost_races, lost_updates
FROM runs ORDER BY started_at DESC;

-- In psql, substitute the UUID printed by training:
\set run_id 'replace-with-run-uuid'
SELECT environment_index, global_step, estimated_race_time_seconds, reward, wall_hits
FROM races
WHERE run_id = :'run_id'::uuid AND outcome = 'completed'
ORDER BY global_step, environment_index;
```

Compare completion rates and race-time distributions. Here completion rate uses
completed and stuck attempts as its denominator; infrastructure failures and
interrupted attempts are reported separately:

```sql
SELECT run_id,
       count(*) AS attempts,
       count(*) FILTER (WHERE outcome = 'completed') AS finishes,
       count(*) FILTER (WHERE outcome NOT IN ('completed', 'stuck')) AS aborted,
       count(*) FILTER (WHERE outcome = 'completed')::float /
         NULLIF(count(*) FILTER (WHERE outcome IN ('completed', 'stuck')), 0) AS completion_rate,
       min(estimated_race_time_seconds) AS best_seconds,
       avg(estimated_race_time_seconds) AS mean_seconds,
       percentile_cont(0.5) WITHIN GROUP (ORDER BY estimated_race_time_seconds) AS median_seconds
FROM races GROUP BY run_id;

SELECT update_number, global_step, steps_per_second, policy_loss, value_loss,
       entropy, explained_variance
FROM training_updates WHERE run_id = :'run_id'::uuid ORDER BY update_number;

SELECT config FROM runs WHERE id = :'run_id'::uuid;
```

### Analysing runs with the helper or Claude Code

`.claude/skills/run-analysis/` is a Claude Code skill for exploring this database. Ask
Claude Code a question such as "how is training going?" or "compare the race times of
my last two runs". It lists the runs, asks clarifying questions where needed, and
answers with a table, a PNG chart, or an interactive HTML chart, whichever you choose.
Its helper also works on its own from the repository root, in WSL or Windows, with
[uv](https://docs.astral.sh/uv/) (or plain `python` with `requirements.txt` installed):

```bash
uv run .claude/skills/run-analysis/scripts/rundb.py runs
uv run .claude/skills/run-analysis/scripts/rundb.py query "SELECT outcome, count(*) FROM races WHERE run_id = %(run)s GROUP BY 1" --run 5b11a3fd
uv run .claude/skills/run-analysis/scripts/rundb.py plot --run 5b11a3fd --x global_step --y estimated_race_time_seconds --rolling 200 \
  "SELECT global_step, estimated_race_time_seconds FROM races WHERE run_id = %(run)s AND outcome = 'completed'"
uv run .claude/skills/run-analysis/scripts/rundb.py actions <race-id>
```

It reads the connection settings from `.env` (logging must be enabled) and opens a
read-only session whose transactions are always rolled back. `--run` accepts the
8-character run prefixes it prints. `runs` marks `running` rows without a heartbeat
in the last 5 minutes as `stale`. Charts and `--csv`/`--json` exports go to the
gitignored `analysis/` folder. Tested SQL for common questions is in
`.claude/skills/run-analysis/reference/recipes.md`.

### Persistence and backups

`docker compose down` retains the named data volume. `docker compose down -v`
deletes it. To back up without binary redirection differences between shells:

```bash
docker compose exec postgres sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc -f /tmp/torchkart.dump'
docker compose cp postgres:/tmp/torchkart.dump ./torchkart.dump
```

Restore to an empty database configured through `.env` and started with Compose:

```bash
docker compose cp ./torchkart.dump postgres:/tmp/torchkart.dump
docker compose exec postgres sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --no-owner /tmp/torchkart.dump'
```

`race_inputs` grows about as fast as `races`: roughly 0.1–0.6 GB per 250M-timestep run,
depending on how quickly the policy improves, and up to about 1 GB if most attempts
are short stuck attempts. Check its size with
`SELECT pg_size_pretty(pg_total_relation_size('race_inputs'));`. To keep a run's
results but drop the inputs of its unfinished races:

```sql
\set run_id 'replace-with-run-uuid'
DELETE FROM race_inputs i USING races r
WHERE i.race_id = r.id AND r.run_id = :'run_id'::uuid AND r.outcome <> 'completed';
VACUUM race_inputs;
```

`VACUUM` lets PostgreSQL reuse the space; `VACUUM FULL race_inputs` returns it to the
disk but locks the table while it runs.

### Tests

Run `python -m unittest discover -s tests -v`. Emulator tests use fake sockets and
real CPU policy inference. Manager tests cover attempt counts, seed selection,
error continuation, and interrupt cleanup. On native Windows, the suite also
checks real process-tree cleanup with harmless Python workers and emulators
represented by sleeping processes. PostgreSQL integration tests are opt-in: set
`TORCHKART_TEST_DATABASE_URL` to a test PostgreSQL connection string before running
the suite. Each test creates and drops its own uniquely named schema; the test
account needs permission to create schemas. Tests do not use the application's
`.env` to choose a database. For example, in PowerShell:

```powershell
$env:TORCHKART_TEST_DATABASE_URL = 'postgresql://user:password@127.0.0.1:5432/test_database'
python -m unittest discover -s tests -v
```

Per-step observations, demonstration recording, and pretraining are not stored by
this logger. Per-step actions are stored in `race_inputs` for replays.

## Replaying a Race

`replay_race.py` replays a logged race in BizHawk from its race id. It reads the
race's recorded inputs from PostgreSQL and launches one emulator. It then loads the
savestate, sends the same actions the agent sent, and checks that the race ends in
the same emulator state. Training and evaluation record the inputs of every race
with at least one answered step while [database logging](#postgresql-run-logging)
is enabled. Races logged before migration `003_race_inputs.sql` cannot be replayed.

Use native Windows Python with the same ROM, savestate (`SAVESTATE_PATH`), and
BizHawk settings as the run that recorded the race. **Stop any training,
evaluation, or demo recording first.** The emulator always connects to port 54321,
and the replay refuses to start while one of them listens on `127.0.0.1:54321`.
Also close any other BizHawk window still running `mk64_interface.lua`, for example
from `launch_emulators.py` or an interrupted run: the replay drives whichever
emulator connects first.

### Finding a race id

The console prints each race's id at the end of its "Episode Finish" line:

```text
  [Env 3] Episode Finish. Reward: 868.25, Length: 702, Final Lap: 3, Race: 0b0f7c4e-1d2a-4c3b-9e8f-5a6b7c8d9e0f
```

Or query a run's fastest replayable races (see [Querying results](#querying-results)
to open a SQL prompt):

```sql
\set run_id 'replace-with-run-uuid'
SELECT r.id, r.estimated_race_time_seconds, r.global_step
FROM races r JOIN race_inputs i ON i.race_id = r.id
WHERE r.run_id = :'run_id'::uuid AND r.outcome = 'completed'
ORDER BY r.estimated_race_time_seconds
LIMIT 10;
```

### Running a replay

```powershell
python replay_race.py <race-id>
```

| Option | Behavior |
| --- | --- |
| `--speed X` | Playback speed relative to real time (default `1`). `0` replays as fast as the emulator runs, which is quickest when you only need the verification result. |
| `--rom-path`, `--bizhawk-exe`, `--lua-script` | Same defaults as `main.py`. |

The replay prints the race's outcome and length, launches BizHawk, and reports each
new lap. When the last recorded input has played, it compares the final emulator
state with the recording, prints the result, and closes the emulator.

| Exit code | Meaning |
| --- | --- |
| `0` | Verified: the replay ended in the recorded state. |
| `3` | Diverged: the final state differs. The message lists the differing state values. |
| `1` | The race could not be replayed: for example, it was not found or has no recorded inputs, the database is unavailable, or the port is busy. |
| `2` | Invalid command-line arguments. |
| `130` | Interrupted with Ctrl+C. The emulator still closes. |

A divergence usually means the setup changed since the race was recorded: a
different savestate, ROM, BizHawk version, or N64 core or core settings. Replays
from a savestate are expected to be deterministic, but the replay checks rather
than assumes it. Keep a copy of the savestate a run used to keep its races
replayable. A process environment variable overrides `.env`, so you can replay
with that copy without editing `.env`:

```powershell
$env:SAVESTATE_PATH = 'C:/path/to/TorchKart/old_start.state'
python replay_race.py <race-id>
Remove-Item Env:SAVESTATE_PATH
```

- Don't press keys in the replay window while it plays. BizHawk passes keyboard
  input to the focused window, and buttons the agent doesn't control, such as
  Start, can change the race.
- While BizHawk is set to Unthrottled (as for training), it draws about one frame
  per step, so playback looks like about 15 frames per second. The replay paces
  itself, so the race still plays in real time.
- Don't change settings in the replay window. BizHawk saves `config.ini` when it
  closes normally, and training uses the same file.
- If the reset times out, the replay closes BizHawk. Rerun it and watch the BizHawk
  window during the 60-second wait for a dialog, for example about a savestate made
  with a different N64 core or BizHawk version.
- The busy-port check can't see a server listening on all interfaces, such as
  training started with `--host 0.0.0.0`. Stop it before replaying.

The inputs can also be analyzed in Python. Each step is 4 bytes, in action-space
order: `throttle, steering, drift, item`.

```python
from uuid import UUID

import numpy as np

from src.database import DatabaseSettings, decode_actions, load_race_replay

with DatabaseSettings.from_env().connect() as connection:
    race = load_race_replay(connection, UUID("replace-with-race-uuid"))
actions = np.frombuffer(decode_actions(race["actions"], race["episode_steps"]), np.uint8).reshape(-1, 4)
```

## Imitation Learning Pipeline

You can pre-train the policy on human demonstrations before running PPO:

Use Windows Python and complete the ROM, BizHawk, controller, and `SAVESTATE_PATH`
setup above. Start the recorder in one terminal, then launch **one** emulator in
a second terminal. The recorder waits for the Lua client and loads the configured
savestate before recording; it does not launch BizHawk itself. Keep emulation at
normal speed for human play.

```bash
# 1. First terminal: wait for a demo client
python -m src.record_demo --output demos/my_demo.npz

# Second terminal: launch one client, then drive the kart yourself
python launch_emulators.py --num-envs=1 --rom-path=rom/marioKart.n64

# 2. Pre-train with behavioral cloning (use --use-transformer if fine-tuning a Transformer)
python -m src.pretrain --demo-files demos/my_demo.npz \
    --output demos/bc_pretrained.pth \
    --seq-length=8            # match your training config

# 3. Fine-tune with PPO
python main.py --load-checkpoint demos/bc_pretrained.pth --frame-skip=1
```

Finish three laps or press Ctrl+C in the recorder terminal to save. Completed
samples are also saved if the connection fails. Each `.npz` contains `observations`
with shape `(N, 14)` and `actions` with shape `(N, 4)`. Each action is paired with
the observation **before** that action; the features use the same preprocessing
as PPO. Record new demos if yours were made with the earlier post-action recorder.

Demos sample every emulated frame, so use `--frame-skip=1` when fine-tuning to
preserve that timing. Pretraining pads each race's initial history with its first
observation, as PPO does on reset, and keeps histories within individual files.
At least two recorded samples are needed for the training/validation split.

The MLP uses `--seq-length=8`. For the Transformer, pass `--use-transformer` and
the same explicit `--seq-length` to both pretraining and PPO (their defaults
differ).

Run `python -m unittest discover -s tests -v` for the automated pipeline checks.
These exercise fragmented TCP recording and CPU pretraining/checkpoint loading
for both architectures. If `lua` or `luajit` is installed, they also execute the
Lua interface with simulated BizHawk APIs. Live controller play still requires
BizHawk on Windows.

## Architecture Options

To use the Transformer policy instead of the default MLP:

```
python main.py --use-transformer --seq-length=1024
```

See [`docs/hyperparameters.md`](docs/hyperparameters.md) for the full list of configurable parameters.
