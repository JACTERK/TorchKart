# Changelog

## Unreleased

### Changed

- The reward now optimizes race time. It combines signed track progress, a time penalty of 3.75 per simulated second, a flat wall-hit penalty, the finish bonus, and the stuck penalty. Speed, drift-release, and mushroom-timing rewards were removed. Returns are not comparable with runs trained on the previous reward; compare completion rate and race times instead.

### Added

- `--seed` configures the PyTorch and NumPy random seed before model initialization, with a default of `0`.
- `--eval --load-checkpoint <path>` runs a saved policy without training or saving checkpoints. Evaluation chooses the most likely actions and continues until Ctrl+C.
- Evaluation supports both MLP and Transformer policies, logs every completed episode, and writes metrics to separate `MK64_EVAL` TensorBoard runs.
- CLI validation rejects invalid seeds and missing evaluation checkpoints. Incompatible checkpoints report the architecture settings to check.
- Usage documentation and 16 automated tests covering seeding, action selection, evaluation, cleanup, and training checkpoint resume.
- Per-episode reward components are logged to TensorBoard under `rewards/*` and sum to the episodic return.
- `--lr-schedule` selects a `linear` (default, unchanged), `constant`, or KL-adaptive (`adaptive`) learning rate. The adaptive schedule multiplies or divides the rate by 1.5 between updates to keep the policy change near `--desired-kl`, stays within `--min-lr` and `--max-lr`, and saves its rate in checkpoints as `adaptive_lr` so resumed runs continue from it.
- `losses/update_kl` logs the mean approximate KL over each update's final epoch for every schedule.

### Fixed

- Environment connections, emulator processes, and TensorBoard writers are cleaned up after interruptions and setup or runtime failures.
- Client sockets close even when sending the emulator shutdown command fails.
- `drift_boosts` counts mini-turbo activations (player-effects bit `0x100`). It previously counted drift releases while the effects value was exactly the mushroom boost, which missed mini-turbos.
