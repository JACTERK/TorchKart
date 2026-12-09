# Hyperparameters

## Setting Hyperparameters

When calling `main.py`, you can set these values as such:

```
python main.py --num-envs=20 --total-timesteps=250000000 ...
```


## PPO Core Hyperparameters

| Parameter          | Default      | What it does                                                                                           | Impact on Agent                                                                                                    |
|--------------------|--------------|--------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| `learning-rate`    | `2.5e-4`     | The step size for the Adam optimizer (the starting rate for `adaptive`)                                | Agent changes behaviour fast but might have difficulty stabilizing (shows in jittery steering)                     |
| `lr-schedule`      | `linear`     | `linear` decays to 0 over training, `constant` never changes, `adaptive` tracks `desired-kl`           | Linear settles the driving as the budget runs out; adaptive keeps each update's change about the same size         |
| `desired-kl`       | `0.01`       | Adaptive only: starting KL target per update; the rate steps 1.05x while the averaged KL is 10% off it | Higher lets the driving change faster per update; lower is steadier but slower. Calibrate from `losses/update_kl`  |
| `final-desired-kl` | `desired-kl` | Adaptive only: KL target at the last update (at most `desired-kl`)                                     | Lower than `desired-kl` lets the rate fall late in training so the driving settles, like `linear`                  |
| `kl-anneal-start`  | `0`          | Adaptive only: fraction of training after which the target moves linearly to `final-desired-kl`        | Later keeps the rate up through mid-training; `0` lowers the target from the first update                          |
| `min-lr`           | `1e-6`       | Adaptive only: lowest learning rate (at most `learning-rate`)                                          | Floor that keeps the agent learning after a run of large updates                                                   |
| `max-lr`           | `1e-3`       | Adaptive only: highest learning rate (at least `learning-rate`)                                        | The rate tends to climb as driving becomes more certain; lower this if entropy collapses at the cap                |
| `gamma`            | `0.99`       | Discount factor: How much the agent cares about immediate vs future rewards                            | At the default 0.99, the agent heavily cares about long term rewards (finishing lap)                               |
| `gae-lambda`       | `0.95`       | Generalized Advantage Estimation: Balances bias vs variance when calculating advantage                 | Lowering it reduces variance but introduces bias. Leave at 0.95.                                                   |
| `clip-coef`        | `0.2`        | Surrogate clipping: Prevents the new policy from being too different from the old one.                 | Prevents 'catastrophic forgetting', where the policy collapses if a fatal error is made by one of the agents.      |
| `ent-coef`         | `0.01`       | Entropy Coefficient: How much to reward 'randomness' or exploration                                    | This percentage of actions the kart drives erratically to try new things.                                          |
| `vf-coef`          | `0.5`        | Value Function Coefficient: The weight of the critic's loss compared to the actor's loss               | Balances how much the network focuses on predicting the score vs choosing the action.                              |
| `max-grad-norm`    | `0.5`        | Gradient Clipping: Caps the gradient size during backpropagation                                       | Stability safety net. Prevents the 'exploding gradient' problem where a single bad update breaks the whole network |


## Rollout and Training Loop

| Parameter         | Default | What it does                                                            | Impact on Training                                                                                      |
|-------------------|---------|-------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------|
| `num-envs`        | `4`     | Number of BizHawk instances running in parallel                         | More environments = more diverse data per second (Running on a 9800X3d I can manage ~20 clients)        |
| `num-steps`       | `2048`  | How many frames to collect _per environment_ before updating the policy | Total batch size = `num-envs` * `num-steps`                                                             |
| `num-minibatches` | `128`   | Splits the total batch size into smaller chunks for the GPU             | 8192 / 128 = 64 samples at a time to save memory                                                        |
| `update-epochs`   | `10`    | How many times to re-use the collected batch for training               | The agent will look at the same frames 10 times to get as much learning out of them before discarding.  |
| `total-timesteps` | `5M`    | Total duration of training                                              | Ignored during evaluation, which runs until Ctrl+C. For training, increase this to 100M+ as needed.    |
| `frame-skip`      | `4`     | How many emulator frames to repeat each action                          | Reduces network traffic and speeds up training. Each step advances the emulator by `frame-skip` frames. |
| `save-interval`   | `10`    | How often (in updates) to save a `.pth` model file to disk              | Checkpoints are saved to `runs/<experiment>/checkpoint_update_N.pth`                                    |
| `load-checkpoint` | `None`  | Path to a `.pth` checkpoint for training or evaluation                  | Training restores weights, optimizer state, and counters; evaluation loads only agent weights.        |
| `eval`           | `False` | Evaluate a checkpoint without training until Ctrl+C                    | Requires `--load-checkpoint`; chooses the most likely actions, logs episode metrics, and saves no checkpoints. |

Evaluation ignores PPO and training settings. Match `--use-transformer` and `--seq-length` to the checkpoint. Evaluation metrics are stored separately in `runs/MK64_EVAL_<timestamp>`.


## Architecture

| Parameter         | Default | What it does                                                                | Impact on Training                                                                                         |
|-------------------|---------|-----------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| `use-transformer` | `False` | Switch from MLP to Transformer policy architecture                          | Transformer uses causal attention over a sequence of frames instead of frame stacking                      |
| `seq-length`      | `1024`  | Context window length for the Transformer (number of frames to attend over) | Only used when `--use-transformer` is set. Also determines the observation stack size for the Transformer. |


## System and Environment

| Parameter             | Default                 | What it does                                                                                          |
|-----------------------|-------------------------|-------------------------------------------------------------------------------------------------------|
| `host`                | `127.0.0.1`             | The IP address the Python server binds to (localhost)                                                 |
| `port`                | `54321`                 | The TCP port used for the socket connection                                                           |
| `cuda`                | `True`                  | Whether to use NVIDIA GPU if True (`torch.device("cuda")`), or CPU if False                           |
| `seed`                | `0`                     | PyTorch and NumPy seed, from `0` through `4294967295`, set before model initialization in training and evaluation. |
| `torch-deterministic` | `True`                  | Enables cuDNN's deterministic algorithm setting; this does not guarantee full emulator reproducibility. |
| `rom-path`            | `rom/marioKart.n64`     | Path to the Mario Kart 64 ROM file                                                                    |
| `bizhawk-exe`         | `./bizhawk/EmuHawk.exe` | Path to the BizHawk EmuHawk executable                                                                |
| `lua-script`          | `mk64_interface.lua`    | Path to the Lua interface script                                                                      |
| `grid-cols`           | `5`                     | Number of columns for the emulator window grid layout                                                 |
| `grid-fraction`       | `0.33`                  | Fraction of screen width to use for the emulator grid (0.0-1.0)                                       |

The seed does not control Mario Kart's internal RNG. Loading a checkpoint does not restore its previous RNG state. In evaluation, actions are selected by their highest probability rather than sampled.
