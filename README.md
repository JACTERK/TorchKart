# TorchKart

TorchKart is a modern Proximal Policy Optimization (PPO) agent for Mario Kart 64, featuring a modular training pipeline, a causal Transformer policy for long-range temporal reasoning, and an imitation-learning pre-training stage. The codebase has been reorganized from a single monolithic script into a clean `src/` package for easier experimentation.

> **Latest Advancement:** Causal Transformer policy architecture replacing frame stacking with attention-based temporal reasoning, along with a full imitation-learning pipeline and automatic emulator management.

![20 Clients Learning](docs/cover.png)

## Components

### `mk64_interface.lua`

A Lua script that interfaces between the BizHawk emulator and the Python server. It uses TCP sockets to communicate, reading game memory, sending state data to the server, receiving commands, and executing them. It supports multi-discrete actions (`throttle`, `steering`, `drift`, `item`), frame skipping, and a demo recording mode for imitation learning.

See [`docs/mk64_interface.md`](docs/mk64_interface.md) for full details on the protocol and memory map.


### `src/environment.py` / `MK64Env`

A custom [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) vectorized environment for Mario Kart 64. It handles parsing and pre-processing raw memory bytes into 14 normalized observation features, computing shaped rewards (progress, speed, wall hits, drift boosts, mushroom usage), frame skipping to reduce network traffic, frame stacking for temporal context, stuck detection, and automatic crash recovery via `EmulatorManager`.

The action space is `MultiDiscrete([3, 5, 2, 2])` for `[throttle, steering, drift, item]`.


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

## Start Training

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

### Setting the Random Seed

Use `--seed` to set the PyTorch and NumPy random seed before the model is initialized:

```bash
python main.py --seed 42
```

The default is `0`; accepted values range from `0` through `4294967295`. The seed is recorded in TensorBoard's hyperparameters. It controls model initialization, policy sampling, and NumPy shuffling, but does not seed Mario Kart's internal RNG or restore the RNG state of a resumed checkpoint.

### Evaluating a Checkpoint

Add `--eval` to run a saved policy without training:

```bash
python main.py --eval --load-checkpoint runs/<experiment>/checkpoint_update_N.pth --num-envs 1 --seed 42
```

Evaluation chooses the most likely action for each control and continues across episode resets until you press **Ctrl+C**. It requires an existing checkpoint containing `agent_state_dict`; optimizer state and training counters are not required. No training updates or new checkpoints are produced, and `--total-timesteps` and other training settings are ignored.

Match the checkpoint's architecture: for a Transformer checkpoint, also pass `--use-transformer` and the same `--seq-length` used during training. Environment and emulator flags work as usual. Episode metrics are printed and logged to a separate `runs/MK64_EVAL_<timestamp>_<id>` TensorBoard run.

## PostgreSQL Run Logging

Database logging is optional and configured through `.env` in the project root.
PostgreSQL runs in Docker Compose; training and the Windows BizHawk emulators stay
on the host. Install the Python dependencies with `pip install -r requirements.txt`.

1. Copy `.env.example` to `.env` (`Copy-Item .env.example .env` in PowerShell) if
   `.env` does not exist. Otherwise, add the database settings from the template
   to your existing `.env`, keeping your `SAVESTATE_PATH`.
2. Set `POSTGRES_PASSWORD` to your local database password. The template enables
   logging with `TORCHKART_DB_ENABLED=true`; set it to `false` to disable logging.
3. Run `docker compose up -d --wait` from the project root.
4. Run `python -m src.database migrate` to verify connectivity and create the tables.
5. Start training or evaluation as usual. The console prints the full run UUID.

Python loads the root `.env` regardless of its working directory. Existing process
environment variables take precedence. The same `POSTGRES_USER`, `POSTGRES_PASSWORD`,
`POSTGRES_DB`, and `POSTGRES_PORT` values configure Compose and Python;
`POSTGRES_HOST` is the hostname used by Python (normally `127.0.0.1`). The container
listens on port 5432 internally, and Compose publishes `POSTGRES_PORT` on localhost.
Use single quotes around passwords containing `$` or `#` in `.env`. Credentials are
not included in run configuration, TensorBoard, or database warning messages.

Migrations are also applied automatically when logging connects. They are versioned
and transactional, so existing Docker volumes receive schema updates. Changing
database credentials in `.env` does not change credentials inside an already
initialized volume; use PostgreSQL's role management for that.

### What is stored

| Table | Records |
| --- | --- |
| `runs` | One UUID per invocation, resolved CLI configuration and effective observation/action sizes, seed, architecture, runtime versions/device, Git revision/dirty flag, lifecycle timestamps/status, latest counters, checkpoint provenance, and optional source-run FK. |
| `races` | One row per started attempt, with a `run_id` FK, environment/attempt number, outcome, step/update counters, duration, reward, speed, wall hits, progress, drift boosts, and mushroom usage/waste. |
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

`estimated_race_time_seconds` is populated only for completed races and equals
`episode_steps * frame_skip / 60`. It measures simulated time from the saved state,
not Mario Kart's in-game timer. `wall_duration_seconds` includes elapsed real time
between the first action and the attempt ending, including training pauses.
`avg_progress_per_step` preserves the existing raw path-delta metric and is not
lap-unwrapped distance. Speed, drift, and mushroom metrics retain the environment's
existing units and heuristics. Unknown averages from zero-observation crashes are
NULL. Nonfinite numerical diagnostics are also stored as NULL.

PPO loss/entropy/KL/clip/gradient metrics reflect the **last minibatch**, matching
TensorBoard; explained variance uses the full rollout. Throughput uses steps and
elapsed time from the current invocation, including after a checkpoint resume.
The run/race step counter advances when a vector step is attempted; an interrupted
step may include actions without a received response. Run heartbeats are written
at most every 30 seconds during stepping, as well as on race/update writes.

If PostgreSQL is unavailable, logging warns and training continues. Connection and
statement timeouts are three seconds; reconnection is attempted no more than once
every 30 seconds. Records missed during outages are discarded, not replayed.
`lost_races`/`lost_updates` count lost or unconfirmed writes and are persisted on the
next successful write; the console also reports them at shutdown. Consequently,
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
SELECT id, mode, architecture, seed, started_at, status, lost_races, lost_updates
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

### Tests

Run `python -m unittest discover -s tests -v`. Emulator tests use fake sockets and
real CPU policy inference. PostgreSQL integration tests are opt-in: set
`TORCHKART_TEST_DATABASE_URL` to a test PostgreSQL connection string before running
the suite. Each test creates and drops its own uniquely named schema; the test
account needs permission to create schemas. Tests do not use the application's
`.env` to choose a database. For example, in PowerShell:

```powershell
$env:TORCHKART_TEST_DATABASE_URL = 'postgresql://user:password@127.0.0.1:5432/test_database'
python -m unittest discover -s tests -v
```

Per-step observations/actions, demonstration recording, and pretraining are not
stored by this logger.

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
