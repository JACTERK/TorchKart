# Changelog

## Unreleased

### Changed

- The reward now optimizes race time. It combines signed track progress, a time penalty of 3.75 per simulated second, a flat wall-hit penalty, the finish bonus, and the stuck penalty. Speed, drift-release, and mushroom-timing rewards were removed. Returns are not comparable with runs trained on the previous reward; compare completion rate and race times instead.

### Added

- `--seed` configures the PyTorch and NumPy random seed before model initialization, with a default of `0`.
- `--eval --load-checkpoint <path>` runs a saved policy without training or saving checkpoints. Evaluation chooses the most likely actions and continues until Ctrl+C, or until `--eval-episodes` races have finished.
- `--eval-episodes N` stops evaluation after N finished or stuck races across all emulators. Emulator crashes and recovery resets don't count. The default of `0` keeps running until Ctrl+C.
- Each evaluation writes `eval_summary.json` to its run folder, with the checkpoint details, the completion rate, race-time statistics and a list of every race, including when it is stopped with Ctrl+C.
- Evaluation supports both MLP and Transformer policies, logs every completed episode, and writes metrics to separate `MK64_EVAL` TensorBoard runs.
- CLI validation rejects invalid seeds and missing evaluation checkpoints. Incompatible checkpoints report the architecture settings to check.
- Usage documentation and 16 automated tests covering seeding, action selection, evaluation, cleanup, and training checkpoint resume.
- Per-episode reward components are logged to TensorBoard under `rewards/*` and sum to the episodic return.
- `--lr-schedule` selects a `linear` (default, unchanged), `constant`, or KL-adaptive (`adaptive`) learning rate. The adaptive schedule keeps a running average of each update's KL and steps the rate by 1.05× between updates while that average is more than 10% off the KL target, so a single noisy update can't move it. The target is `--desired-kl` until `--kl-anneal-start` of training, then moves linearly to `--final-desired-kl` (default: `--desired-kl`, a constant target) at the last update. The rate stays within `--min-lr` and `--max-lr`, and checkpoints save it as `adaptive_lr` with the average as `adaptive_kl_ema`, so resumed runs continue from them.
- `losses/update_kl` logs the mean approximate KL over each update's final epoch for every schedule.
- Every logged race with at least one answered step stores its controller inputs in a new `race_inputs` table: the zlib-compressed 4-byte action of each answered step, the frame skip, and the final emulator state. Apply migration `003_race_inputs.sql` with `python -m src.database migrate`. If only a race's inputs cannot be saved, its results are still logged.
- `python replay_race.py <race-id>` replays a logged race in one BizHawk emulator at real-time speed (`--speed` changes it). It checks that the race ends in the recorded state, then closes the emulator. It refuses to start while training, evaluation or demo recording listens on `127.0.0.1:54321` (the default `--host`), so run it between training runs.
- The console's "Episode Finish" line ends with the race id to pass to `replay_race.py`.
- A `run-analysis` Claude Code skill (`.claude/skills/run-analysis/`) answers questions about logged runs with tables, PNG charts, or interactive HTML charts, asking clarifying questions when a request is ambiguous. Its read-only helper, `rundb.py` (`runs`, `schema`, `query`, `plot`, `actions`), also runs on its own with `uv run`. Output goes to the gitignored `analysis/` folder.
- A `tensorboard-analysis` Claude Code skill (`.claude/skills/tensorboard-analysis/`) does the same for the TensorBoard logs in `runs/`, with no database needed. Its helper, `tblogs.py` (`runs`, `schema`, `tags`, `query`, `plot`), rebuilds race attempts, reward components, and PPO updates (including `update_kl` and checkpoint paths) as SQLite tables. It caches them in `analysis/tblogs.sqlite` and re-reads only new or changed runs.

### Fixed

- Environment connections, emulator processes, and TensorBoard writers are cleaned up after interruptions and setup or runtime failures.
- Client sockets close even when sending the emulator shutdown command fails.
- `drift_boosts` counts mini-turbo activations (player-effects bit `0x100`). It previously counted drift releases while the effects value was exactly the mushroom boost, which missed mini-turbos.
