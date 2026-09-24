# Changelog

## Unreleased

### Added

- `--seed` configures the PyTorch and NumPy random seed before model initialization, with a default of `0`.
- `--eval --load-checkpoint <path>` runs a saved policy without training or saving checkpoints. Evaluation chooses the most likely actions and continues until Ctrl+C.
- Evaluation supports both MLP and Transformer policies, logs every completed episode, and writes metrics to separate `MK64_EVAL` TensorBoard runs.
- CLI validation rejects invalid seeds and missing evaluation checkpoints. Incompatible checkpoints report the architecture settings to check.
- Usage documentation and 16 automated tests covering seeding, action selection, evaluation, cleanup, and training checkpoint resume.

### Fixed

- Environment connections, emulator processes, and TensorBoard writers are cleaned up after interruptions and setup or runtime failures.
- Client sockets close even when sending the emulator shutdown command fails.
