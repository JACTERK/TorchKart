# TensorBoard log tables, for analysis

`tblogs.py` rebuilds these tables from `runs/<exp>/events.out.tfevents.*`. The tags come from `src/train.py`: `_log_episode` writes one group per race attempt, and the update block writes one group per PPO update. If `tblogs.py schema` shows a tag stored in `scalars`, the training code logs something this reference doesn't cover yet: query it there (recipe 15).

## Pitfalls (read these first)

1. **Agent outcomes vs everything else.** Every race attempt is logged, including attempts ended by shutdown, emulator crashes and recovery resets. TensorBoard records no outcome, so the cache derives `outcome`:
   - `completed`: a race time was logged.
   - `stuck`: stuck termination.
   - `other`: everything else.

   Only `completed` and `stuck` reflect the policy. Completion rate is `completed / (completed + stuck)`, and stuck rate is its complement. Report `other` separately, never as an agent failure. A run that stops leaves up to `num_envs` `other` episodes at its final step. For 5b11a3fd these counts match the database exactly: 64 `other` = 45 `recovery_reset` + 16 `run_end` + 3 `emulator_error`. Only the database (run-analysis skill) can tell those apart.
2. **Race time is simulated, not wall time.** `estimated_race_time_seconds = episode_steps * frame_skip / 60`, measured from the savestate. It is not Mario Kart's in-game timer. It is non-NULL **exactly** when `outcome = 'completed'`.
3. **Align runs by `global_step`.** Learning curves compare runs at equal environment steps. `wall_time` depends on `num_envs`, the machine and pauses, so use it only for throughput.
4. **Training races sample actions.** Episodes in training runs come from the stochastic policy. Evaluation runs (`mode = 'evaluation'`) take the most likely action, so the two aren't directly comparable.
5. **Live runs.** `runs` reports `live` when the event file changed in the last 5 minutes. SummaryWriter flushes about every 2 minutes, so the newest events aren't on disk yet, the last episode can be missing its final tags, and numbers change between queries. Say so when reporting on a live run. `ended` covers completed, interrupted and crashed runs alike, because TensorBoard can't tell them apart (the database can).
6. **Empty runs.** Runs with no episodes and no updates are launch failures. `runs` hides them unless `--all`. Runs with a few hundred episodes and no updates crashed or were stopped before their first update. Exclude both from comparisons.
7. **Whole-run vs final performance.** Whole-run averages mix early learning with converged behaviour. For "how good is it now", use the last N steps (e.g. 1M) or the last N races.
8. **Rewards are not comparable across reward versions.** The reward was reworked in commit `9dc5527`. Older runs log different `rewards/*` components and returns on another scale, and their `drift_boosts` counted something else. TensorBoard has no git revision, so judge the version from `started_at` and the component names, or check `metadata->>'git_revision'` with the run-analysis skill. Across versions, compare completion rate and race time.
9. **PPO diagnostics** come from the **last minibatch** of each update and are noisy, so smooth them with `--rolling`. There are two exceptions: `update_kl` is the mean over the final epoch, and `explained_variance` covers the full rollout.
10. **Update numbers are inferred.** `update_number = global_step / batch_size`. That matches PPO's update counter and the `checkpoint_update_<N>.pth` names when a run, and any run it resumed, kept the same `num_envs × num_steps`. Otherwise numbering starts at 1 in each run.
11. **Values are float32.** TensorBoard stores scalars as 32-bit floats, so `learning_rate` 0.00025 reads back as 0.000250000012. Round when presenting. The current reward's components are exact binary fractions (multiples of 0.25 at frame skip 4), so they sum exactly to `reward`. Older reward versions can differ by rounding.
12. **Times are UTC.** `runs` times are text (`YYYY-MM-DD HH:MM:SS`). `wall_time` columns are Unix seconds: use `datetime(wall_time, 'unixepoch')`.

## `runs`: one row per run directory

| Column | Meaning |
| --- | --- |
| `id` | The 8-character run id ending the directory name (`MK64_PPO_<unix time>_<id>`), the same as the database's run id prefix. It falls back to the whole directory name when the name has no id or two directories share it. `--run` accepts it. |
| `full_id` | The run's UUID from the `run_id` text summary (the database's `runs.id`). |
| `dir` | Run directory relative to the repository root. Checkpoints live here. |
| `mode` | `training` or `evaluation`, from `config.eval` or else the `MK64_PPO`/`MK64_EVAL` prefix. |
| `architecture` | `transformer` or `mlp`, from `config.use_transformer`. |
| `started_at`, `last_event_at` | First and last event (UTC). |
| `last_write_at` | Event file modification time (UTC). It decides `live`. |
| `initial_global_step` | The step a run started from. It is 0 for a fresh run and the checkpoint's step for a resumed one. Training runs without updates have NULL; evaluation runs have 0. |
| `global_step` | Latest logged step. |
| `updates`, `episodes` | Row counts in `updates` and `episodes`. |
| `checkpoints`, `last_checkpoint_update` | Number of `checkpoint_update_*.pth` files in `dir`, and the newest one's update number. |
| `source_run_id` | The run whose checkpoint this run loaded with `--load-checkpoint` (a path under `runs/`). Use it for lineage (recipe 13). It is NULL for fresh runs, behaviour-cloning starts, and training runs whose checkpoint file was missing (they started from scratch). |
| `config` | JSON of every CLI arg, from the `hyperparameters` text. Read values with `config ->> 'learning_rate'`; booleans read as 1/0. The keys match the database's `runs.config`, except `stack_size`, `observation_features` and `action_dimensions`, which aren't logged here. |

## `episodes`: one row per race attempt (`charts/*` from `_log_episode`)

| Column | Meaning |
| --- | --- |
| `run_id`, `episode` | Run and the attempt's 1-based position in the log. Episodes are grouped by write order because many can share a `global_step`. |
| `global_step` | Run step counter when the attempt was logged. Use it as the x-axis. |
| `wall_time` | When it was logged (Unix seconds). |
| `outcome` | `completed`, `stuck` or `other` (pitfall 1). |
| `reward` | `charts/episodic_return`: the sum of the reward components (pitfall 8). |
| `episode_steps` | `charts/episodic_length`: agent steps of `frame_skip` frames each. |
| `final_lap` | `charts/final_lap`: 3 for every completed race, 0–2 otherwise. It is NULL when no state was received. |
| `estimated_race_time_seconds` | `charts/completed_race_time`, set for completed races only (pitfall 2). Lower is better. |
| `avg_speed` | `charts/avg_speed`, in the environment's internal units. It is NULL for zero-step attempts. |
| `wall_hits` | `charts/wall_hits_per_episode`. |
| `avg_progress_per_step` | `charts/avg_progress_per_step`: path points per step, cumulative across laps. It is NULL for zero-step attempts. |
| `stuck` | `charts/stuck_termination`: 1 when the attempt ended stuck. |
| `drift_boosts` | `charts/drift_boosts`: mini-turbo activations (pitfall 8). |
| `mushrooms_used`, `mushrooms_wasted` | Mushroom usage. The savestate holds 3 mushrooms. `wasted` is a heuristic and can exceed `used`. |

## `reward_components`: one row per episode and `rewards/*` tag

`run_id`, `episode`, `component`, `value`. Join it with `JOIN episodes e USING (run_id, episode)`. The components sum to `episodes.reward`. Under the current reward (README § Reward):
- `progress`: +0.5 per path point, and negative when driving backwards
- `time`: −3.75 per simulated second, which is −0.25 per step at frame skip 4
- `wall`: −1 per wall hit
- `finish`: +100
- `stuck`: −20

## `updates`: one row per PPO update (training runs only)

| Column | Meaning |
| --- | --- |
| `run_id`, `update_number` | Run and PPO update (pitfall 10). |
| `global_step`, `wall_time` | Step after the update's rollout, and when it was logged. |
| `learning_rate` | `charts/learning_rate`: the LR this update used. |
| `steps_per_second` | `charts/SPS`: the average since this run's process started, not per update. |
| `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_fraction`, `grad_norm` | From the last minibatch (`losses/*`, `charts/grad_norm`). |
| `update_kl` | `losses/update_kl`: mean approximate KL over the final epoch. The adaptive schedule steers its running average toward a KL target that may anneal from `desired_kl` to `final_desired_kl` (recipe 8). |
| `explained_variance` | Over the full rollout. Near 1 means a good value function; ≤ 0 means it is useless. |
| `entropy_throttle`, `entropy_steering`, `entropy_drift`, `entropy_item` | `entropy/*`: per action head. The maximums are ln 3 ≈ 1.10, ln 5 ≈ 1.61, ln 2 ≈ 0.69 and ln 2 ≈ 0.69, and a head near its maximum is still acting randomly. |
| `checkpoint_path` | `dir/checkpoint_update_<update_number>.pth` when that file exists. Deleted checkpoints aren't listed. |

## `scalars` and `tags`

- `scalars` (`run_id`, `tag`, `global_step`, `wall_time`, `value`) holds scalar tags the parser doesn't know. It also holds any known-tag event that doesn't fit its episode or update group, which never happens with current logs.
- `tags` is each run's tag inventory: `tag`, `kind` (scalar/text), `events`, `first_step`, `last_step` and `stored_in` (the column a tag lands in). `tblogs.py tags RUN` prints it, and `tblogs.py schema` sums it over all runs.

`episodes` is indexed by `(run_id, outcome, global_step)`. Filter on `run_id` first.
