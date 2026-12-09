# Run database schema, for analysis

These are the semantics an analysis depends on. The DDL lives in `migrations/*.sql`, and logging behaviour is described in README § "PostgreSQL Run Logging".
If `rundb.py schema` shows columns that aren't documented here, a newer migration has landed. Read it before relying on this file.

## Pitfalls (read these first)

1. **Agent outcomes vs infrastructure outcomes.** Only `completed` and `stuck` reflect the policy. `emulator_error`, `recovery_reset`, `interrupted`, `run_end` and `error` are infrastructure or shutdown events. Completion rate is `completed / (completed + stuck)`, and stuck rate is the complement. Report infrastructure outcomes separately, never as failures of the agent.
2. **Race time is simulated, not wall time.** `estimated_race_time_seconds = episode_steps * frame_skip / 60` (see `runs.metadata->>'race_time_basis'`), measured from the savestate. It is not Mario Kart's in-game timer. It is non-NULL **exactly** when `outcome = 'completed'`. `wall_duration_seconds` includes training pauses, so don't use it for performance.
3. **Align runs by `global_step`.** Learning curves compare runs at equal environment steps. Wall-clock time and `started_at` depend on `num_envs`, the machine, and pauses. Use wall time only for throughput questions.
4. **`status` can lie.** A crashed or killed process leaves `status = 'running'`. `rundb.py runs` reports a row as `stale` when `last_seen_at` is more than 5 minutes old (heartbeats are about every 30 s). A truly running run is still changing, so numbers shift between queries; say so when reporting on it.
5. **Empty runs.** `failed` runs with `global_step = 0` are launch failures, so check `error_type`/`error_message`. Exclude them, and stale zero-step rows, from comparisons.
6. **Whole-run vs final performance.** Whole-run averages mix early learning with converged behaviour. For "how good is it now", use the last N steps (e.g. 1M) or the last N races.
7. **Reward is not comparable across code versions.** The reward was reworked (commit `9dc5527`). Compare `reward` only between runs with the same `metadata->>'git_revision'`, and prefer completion rate and race time across revisions. `git_dirty = true` means uncommitted changes, so even equal revisions can differ.
8. **Lossy logging.** `runs.lost_races` / `lost_updates` > 0 means records were dropped during a DB outage, so totals for that run are incomplete. Mention it when non-zero.
9. **Timestamps** are `timestamptz` and printed in the session time zone (UTC in the Docker container).

## `runs`: one row per training/evaluation invocation

| Column | Meaning |
| --- | --- |
| `id` | UUID. Tables show the first 8 characters, and `--run` accepts that prefix. |
| `mode` | `training` or `evaluation`. Evaluation runs have no `training_updates`, and their steps start at 0. |
| `architecture` | `transformer` or `mlp`. |
| `status`, `started_at`, `ended_at`, `last_seen_at` | Lifecycle (`running`, `completed`, `interrupted`, `failed`). See pitfall 4. |
| `error_type`, `error_message` | Why a run failed (may be NULL). |
| `seed` | Random seed. Runs that differ only by seed are replicates, so report their mean and spread. |
| `initial_global_step`, `global_step` | Step counter at start (non-zero when resumed) and latest. |
| `initial_update`, `update_number` | The same for PPO updates. |
| `source_run_id`, `checkpoint` | Resumed-from parent and the checkpoint `{path, source_run_id, global_step, update}`. A resumed run continues the parent's `global_step`, so a chain plots as one curve (recipe 11). |
| `run_dir` | Local `runs/<exp>` directory with TensorBoard logs and checkpoints. |
| `lost_races`, `lost_updates` | Writes dropped during DB outages. |
| `config` | JSONB snapshot of every CLI arg, plus `stack_size`, `observation_features` and `action_dimensions`. Keys: `learning_rate`, `lr_schedule` (`linear`/`constant`/`adaptive`), `desired_kl`, `final_desired_kl` and `kl_anneal_start` (the adaptive KL target schedule; absent from runs before the October 2026 controller fix, including run 4 `3d1e28bc`; adaptive runs store `desired_kl` for an unset `final_desired_kl`, other schedules store null), `min_lr`, `max_lr`, `num_envs`, `num_steps`, `num_minibatches`, `minibatch_size`, `batch_size`, `update_epochs`, `gamma`, `gae_lambda`, `clip_coef`, `ent_coef`, `vf_coef`, `max_grad_norm`, `total_timesteps`, `frame_skip`, `seed`, `use_transformer`, `seq_length`, `stack_size`, `save_interval`, `eval`, `load_checkpoint`, `cuda`, `torch_deterministic`, and paths. A few runs from October 2026 also have `no_display`, from a removed flag that had no effect on N64. Access them as text with `config->>'key'` and cast as needed (`(config->>'learning_rate')::float`). |
| `metadata` | JSONB: `git_revision`, `git_dirty`, `hostname`, `platform`, `device`, `python`, `torch`, `numpy`, `gymnasium`, `race_time_basis`, `ppo_diagnostics_scope`, and `finalization_source` (set when the run manager finalized the row). |

## `races`: one row per attempt (a reset-to-end episode in one emulator)

| Column | Meaning |
| --- | --- |
| `id` | Race UUID, also used by `rundb.py actions` and `replay_race.py`. |
| `run_id` | FK to `runs`. |
| `environment_index`, `attempt_number` | Emulator slot (0-based) and its 1-based attempt counter. Unique per run. |
| `outcome` | `completed`, `stuck`, `emulator_error`, `recovery_reset`, `interrupted`, `run_end`, `error` (see pitfall 1). |
| `started_at`, `ended_at`, `wall_duration_seconds` | Wall-clock span (includes training pauses). |
| `global_step` | Run step counter when the attempt ended. This is the x-axis for learning curves. |
| `update_number` | PPO update at the end. May be NULL. |
| `reward` | Episode return (sum of all reward components; see pitfall 7). The per-component breakdown exists only in TensorBoard (`reward_components` in the tensorboard-analysis skill). |
| `episode_steps` | Agent steps in the attempt (each step is `frame_skip` frames). |
| `final_lap` | Lap counter at the end (3 for every completed race; 0–2 otherwise). It shows how far an unfinished attempt got. |
| `estimated_race_time_seconds` | Completed races only (pitfall 2). Lower is better. |
| `avg_speed` | Mean speed in the environment's internal units. NULL if no observations. |
| `wall_hits` | Wall collisions. |
| `avg_progress_per_step` | Path points advanced per step (cumulative across laps). |
| `drift_boosts` | Mini-turbo activations. Rows written **before the reward rework** counted something else (drift releases during a mushroom boost), so don't compare across that boundary. |
| `mushrooms_used`, `mushrooms_wasted` | Mushroom usage. The savestate holds 3 mushrooms, so `mushrooms_used` is at most 3; the interesting signal is *when* they are used. `wasted` is a heuristic count (+1 for a mid-turn use at low speed or off-center, +1 for a wall hit right after), so it can exceed `used`. |

Index: `(run_id, outcome, global_step)`. Filter on `run_id` first for fast queries.

## `training_updates`: one row per PPO update (training runs only)

| Column | Meaning |
| --- | --- |
| `run_id`, `update_number` | Primary key. |
| `global_step`, `recorded_at`, `elapsed_seconds`, `steps_per_second` | Progress and throughput. `elapsed_seconds` restarts when a run is resumed. |
| `learning_rate` | The LR used for this update (it changes under `linear`/`adaptive` schedules). |
| `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_fraction`, `grad_norm` | From the **last minibatch** of the update (`metadata->>'ppo_diagnostics_scope'`). They are noisy, so smooth them with `--rolling`. |
| `explained_variance` | Over the full rollout. Near 1 means a good value function; ≤ 0 means it is useless. |
| `head_entropies` | JSONB `{throttle, steering, drift, item}`: per-action-head entropy. Maximums are ln 3 ≈ 1.10, ln 5 ≈ 1.61, ln 2 ≈ 0.69 and ln 2 ≈ 0.69. A head near its maximum is still acting randomly. |
| `checkpoint_path` | Set when a checkpoint was saved at this update. |

The mean KL over the final epoch (`losses/update_kl`) is only in TensorBoard, not the database. Query it as `updates.update_kl` with the tensorboard-analysis skill.

## `race_inputs`: stored controller inputs (one row per race with ≥ 1 answered step)

| Column | Meaning |
| --- | --- |
| `race_id` | PK/FK to `races.id`. Missing when the race had no answered steps, or the inputs were lost or deleted. |
| `frame_skip` | Frames per step. |
| `actions` | zlib stream of 4 bytes per step: `throttle` (0 none, 1 forward, 2 brake), `steering` (0 hard left, 1 slight left, 2 center, 3 slight right, 4 hard right), `drift` (0/1), `item` (0/1). Decode with `rundb.py actions <race>` and never in SQL. |
| `final_state` | 50-byte emulator state after the last step (used by replay verification). |

`actions` blobs are large. Never `SELECT` them in bulk. Use `rundb.py actions` for one race at a time.

## `schema_migrations`

Applied migration files (`version`, `applied_at`). `rundb.py schema` lists them.
