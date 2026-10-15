import math
import time
import os
from contextlib import ExitStack, contextmanager
from uuid import uuid4

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.args import parse_args
from src.environment import MK64Env
from src.agent import ActorCriticMLP, ActorCriticTransformer
from src.emulator_manager import EmulatorManager
from src.database import create_run_logger


def main():
    return run(parse_args())


def run(args, *, run_id=None, run_dir=None):
    """Execute one independent invocation, including logging and resource cleanup."""
    mode = "Evaluation" if args.eval else "Training"
    run_id = run_id or uuid4()
    run_prefix = "MK64_EVAL" if args.eval else "MK64_PPO"
    run_dir = run_dir or f"runs/{run_prefix}_{int(time.time())}_{str(run_id)[:8]}"
    logger = None
    device = "unknown"
    checkpoint = None
    status = "failed"
    error = None
    print(f"Run ID: {run_id}")
    try:
        device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
        print(f"Using device: {device}")
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if args.torch_deterministic:
            torch.backends.cudnn.deterministic = True

        # Read the checkpoint before launching emulators. Evaluation never falls
        # back to randomly initialized weights if a checkpoint cannot be loaded.
        checkpoint = None
        if args.load_checkpoint:
            if args.eval or os.path.exists(args.load_checkpoint):
                print(f"Loading checkpoint from {args.load_checkpoint}")
                checkpoint = torch.load(args.load_checkpoint, map_location=device)
                if not isinstance(checkpoint, dict) or "agent_state_dict" not in checkpoint:
                    raise ValueError("Checkpoint must contain agent_state_dict.")
            else:
                print(f"Checkpoint file not found: {args.load_checkpoint}. Starting from scratch.")

        # Close all acquired resources, including when setup or inference fails.
        with ExitStack() as cleanup:
            logger = create_run_logger(args, device, run_dir, checkpoint, run_id)
            writer = SummaryWriter(run_dir)
            cleanup.callback(writer.close)
            writer.add_text("run_id", str(run_id))
            writer.add_text(
                "hyperparameters",
                "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
            )

            print("Preparing emulator manager...")
            emulator_manager = EmulatorManager(
                num_envs=args.num_envs,
                bizhawk_exe=args.bizhawk_exe,
                rom_path=args.rom_path,
                lua_script=args.lua_script,
                grid_cols=args.grid_cols,
                grid_fraction=args.grid_fraction,
            )
            cleanup.callback(emulator_manager.shutdown)

            stack_size = args.seq_length if args.use_transformer else 8
            envs = MK64Env(
                num_envs=args.num_envs,
                host=args.host,
                port=args.port,
                frame_skip=args.frame_skip,
                stack_size=stack_size,
                emulator_manager=emulator_manager,
            )
            cleanup.callback(envs.close)
            cleanup.enter_context(_race_logging(envs, writer, logger))

            if args.use_transformer:
                agent = ActorCriticTransformer(envs, seq_length=args.seq_length).to(device)
                print(f"Using Transformer architecture (seq_length={args.seq_length})")
            else:
                agent = ActorCriticMLP(envs).to(device)
                print("Using MLP architecture")

            if checkpoint is not None:
                try:
                    agent.load_state_dict(checkpoint["agent_state_dict"])
                except RuntimeError as e:
                    raise ValueError(
                        "Checkpoint is incompatible with the selected policy. "
                        "Match --use-transformer and --seq-length to the checkpoint."
                    ) from e

            if args.eval:
                _evaluate(envs, agent, device, writer, logger)
            else:
                _train(args, envs, agent, device, writer, run_dir, checkpoint, logger)
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        print(f"\n{mode} interrupted.")
    except Exception as e:
        error = e
        print(f"\n{mode} failed: {e}")
        raise
    finally:
        if logger is None:
            # Setup/checkpoint failures must also have their own run record.
            valid_checkpoint = checkpoint if isinstance(checkpoint, dict) and "agent_state_dict" in checkpoint else None
            logger = create_run_logger(args, device, run_dir, valid_checkpoint, run_id)
        if error is None:
            logger.finish(status)
        else:
            logger.finish(status, error=error)
        print(f"{mode} finished.")
    return status


def _record_races(envs, writer, logger):
    records = envs.drain_race_records()
    logger.record_races(records)
    for record in records:
        _log_episode(writer, record["episode"], record["environment_index"], logger.global_step,
                     race_id=record.get("id"))


@contextmanager
def _race_logging(envs, writer, logger):
    outcome = "run_end"
    try:
        yield
    except KeyboardInterrupt:
        outcome = "interrupted"
        raise
    except BaseException:
        outcome = "error"
        raise
    finally:
        envs.finish_active_attempts(outcome)
        _record_races(envs, writer, logger)


def _log_episode(writer, ep_info, env_index, global_step, race_id=None):
    ep_reward = ep_info['r']
    ep_len = ep_info['l']
    ep_final_lap = ep_info.get("final_lap", -99)

    # The race id is what replay_race.py takes
    race = f", Race: {race_id}" if race_id is not None else ""
    print(
        f"  [Env {env_index}] Episode Finish. Reward: {ep_reward:.2f}, Length: {ep_len}, Final Lap: {ep_final_lap}{race}")

    writer.add_scalar("charts/episodic_return", ep_reward, global_step)
    writer.add_scalar("charts/episodic_length", ep_len, global_step)
    # Reward components sum to the episodic return
    for name, value in ep_info.get("reward_components", {}).items():
        writer.add_scalar(f"rewards/{name}", value, global_step)
    if ep_final_lap is not None:
        writer.add_scalar("charts/final_lap", ep_final_lap, global_step)

    # Game performance metrics
    if ep_info.get("avg_speed") is not None:
        writer.add_scalar("charts/avg_speed", ep_info["avg_speed"], global_step)
    writer.add_scalar("charts/wall_hits_per_episode", ep_info.get("wall_hits", 0), global_step)
    if ep_info.get("avg_progress_per_step") is not None:
        writer.add_scalar("charts/avg_progress_per_step", ep_info["avg_progress_per_step"], global_step)
    writer.add_scalar("charts/stuck_termination", float(ep_info.get("stuck_termination", False)), global_step)

    # Strategic behavior metrics
    writer.add_scalar("charts/drift_boosts", ep_info.get("drift_boosts", 0), global_step)
    writer.add_scalar("charts/mushrooms_used", ep_info.get("mushrooms_used", 0), global_step)
    writer.add_scalar("charts/mushrooms_wasted", ep_info.get("mushrooms_wasted", 0), global_step)

    if "race_time" in ep_info:
        race_time = ep_info["race_time"]
        print(f"  [Env {env_index}] *** RACE COMPLETED *** Time: {race_time:.2f}s")
        writer.add_scalar("charts/completed_race_time", race_time, global_step)


@torch.inference_mode()
def _evaluate(envs, agent, device, writer, logger):
    agent.eval()
    next_obs, _ = envs.reset()
    global_step = 0
    print("Starting evaluation with the most likely actions. Press Ctrl+C to stop.")

    while True:
        observations = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        action, _, _, _, _ = agent.get_action_and_value(observations, deterministic=True)
        global_step += envs.num_envs
        logger.progress(global_step)
        next_obs, _, _, _, _ = envs.step(action.cpu().numpy())

        _record_races(envs, writer, logger)


# Adaptive schedule. A single update's KL is noisy (about ±20%), so the rate follows
# a running average of it and moves in small steps only while that leaves the band.
KL_EMA_ALPHA = 0.1   # Weight of the newest update_kl in the average (about a 10-update window)
KL_TOLERANCE = 1.1   # Hold the rate while the average is within target / 1.1 .. target * 1.1
LR_STEP = 1.05       # Multiplicative rate change per update outside the band


def _smooth_kl(kl_ema, kl):
    """Running average of update_kl. Starts at the first finite value and skips NaN or inf."""
    if not math.isfinite(kl):
        return kl_ema
    if kl_ema is None:
        return kl
    return (1.0 - KL_EMA_ALPHA) * kl_ema + KL_EMA_ALPHA * kl


def _kl_target(update, num_updates, desired_kl, final_desired_kl, anneal_start):
    """desired_kl until anneal_start (a fraction of training), then linear to final_desired_kl at the last update."""
    progress = (update - 1) / max(1, num_updates - 1)
    if progress <= anneal_start:
        return desired_kl
    fraction = min(1.0, (progress - anneal_start) / (1.0 - anneal_start))
    return desired_kl + (final_desired_kl - desired_kl) * fraction


def _adapt_learning_rate(lr, kl_ema, target, min_lr, max_lr):
    """Step the rate so each update moves the policy by about target, within [min_lr, max_lr]."""
    if kl_ema is None:
        return lr
    if kl_ema > target * KL_TOLERANCE:
        return max(min_lr, lr / LR_STEP)
    if kl_ema < target / KL_TOLERANCE:
        return min(max_lr, lr * LR_STEP)
    return lr


def _train(args, envs, agent, device, writer, run_dir, checkpoint, logger):
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)
    adaptive_lr = args.learning_rate
    adaptive_kl_ema = None

    # --- Setup Storage ---
    # This buffer will store the rollouts
    obs = torch.zeros((args.num_steps, args.num_envs) + envs._single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs, len(envs.ACTION_DIMS))).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)

    # Counters for per-update aggregate metrics
    head_names = ["throttle", "steering", "drift", "item"]

    # --- Start Training ---
    global_step = 0
    start_update = 1

    start_time = time.monotonic()

    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_update = checkpoint['update'] + 1
        global_step = checkpoint['global_step']
        print(f"Resuming from update {start_update} (global_step {global_step})")
        # Continue an adaptive schedule; other checkpoints (including BC) start at --learning-rate
        if args.lr_schedule == "adaptive" and "adaptive_lr" in checkpoint:
            adaptive_lr = min(args.max_lr, max(args.min_lr, checkpoint["adaptive_lr"]))
            # Older adaptive checkpoints have no average; it restarts from the first update
            adaptive_kl_ema = checkpoint.get("adaptive_kl_ema")

    initial_global_step = global_step
    logger.progress(global_step, start_update - 1)

    # Get initial observation
    # Note: `envs.reset()` returns a tuple (obs, info)
    next_obs, _ = envs.reset()
    next_obs = torch.Tensor(next_obs).to(device)
    next_done = torch.zeros(args.num_envs).to(device)

    num_updates = args.total_timesteps // args.batch_size

    print(f"Starting training for {num_updates} updates...")

    for update in range(start_update, num_updates + 1):

        print(f"\n--- Update {update}/{num_updates} ---")

        if args.lr_schedule == "linear":
            # Linear LR annealing: decay from initial LR to 0 over training
            lr_now = (1.0 - (update - 1) / num_updates) * args.learning_rate
        elif args.lr_schedule == "adaptive":
            lr_now = adaptive_lr
        else:
            # Set explicitly: a loaded optimizer state carries the checkpoint's LR
            lr_now = args.learning_rate
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_now

        # --- Collect Rollouts ---
        pbar = tqdm(range(0, args.num_steps), desc="Collecting Rollout")
        for step in pbar:
            global_step += 1 * args.num_envs

            obs[step] = next_obs
            dones[step] = next_done

            # Get action from the agent
            with torch.no_grad():
                action, logprob, _, value, _ = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()

            actions[step] = action
            logprobs[step] = logprob

            # Send action to the environment
            # `step` returns: next_obs, reward, terminated, truncated, info
            logger.progress(global_step, update)
            next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            _record_races(envs, writer, logger)

            # Handle `done`
            done = np.logical_or(terminated, truncated)

            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs = torch.Tensor(next_obs).to(device)
            next_done = torch.Tensor(done).to(device)

        # --- Calculate Advantages (GAE) ---
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # --- Update Policy (PPO Epochs) ---

        # Flatten the batch
        b_obs = obs.reshape((-1,) + envs._single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1, len(envs.ACTION_DIMS)))
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        pbar_update = tqdm(range(args.update_epochs), desc="Updating Policy")
        # Display epoch progress on TQDM
        for epoch in pbar_update:
            # Use a random selection of data to optimize on
            b_inds = np.random.permutation(args.batch_size)
            epoch_kls = []
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                # Evaluate the moves made by the 'old' network against the 'new' one
                _, newlogprob, entropy, newvalue, head_ents = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions.long()[mb_inds]
                )

                # Calculate the ratio between the old and new policy (The proximal part)
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    epoch_kls.append(approx_kl)
                    # Track clip fraction
                    clipfracs = ((ratio - 1.0).abs() > args.clip_coef).float().mean()

                mb_advantages = b_advantages[mb_inds]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss (Actor)
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss (Critic)
                newvalue = newvalue.view(-1)
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds],
                    -args.clip_coef,
                    args.clip_coef,
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()

                # Entropy loss (Exploration)
                entropy_loss = entropy.mean()

                # Per-head entropy (for logging, taken from last minibatch)
                last_head_entropies = head_ents.mean(dim=0)

                # Total loss
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                # Capture grad norm before clipping
                grad_norm = nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

        # Mean KL over the final epoch: how far this update moved the policy from the rollout policy
        update_kl = torch.stack(epoch_kls).mean().item()
        if args.lr_schedule == "adaptive":
            # Takes effect next update, so the logged LR is the one this update used
            adaptive_kl_ema = _smooth_kl(adaptive_kl_ema, update_kl)
            target_kl = _kl_target(min(update + 1, num_updates), num_updates, args.desired_kl,
                                   args.final_desired_kl, args.kl_anneal_start)
            adaptive_lr = _adapt_learning_rate(adaptive_lr, adaptive_kl_ema, target_kl, args.min_lr, args.max_lr)

        # --- Log Metrics ---
        elapsed = max(time.monotonic() - start_time, 1e-9)
        sps = int((global_step - initial_global_step) / elapsed)
        print(f"  SPS: {sps}")

        # Existing metrics
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("charts/SPS", sps, global_step)

        # Loss metrics
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/update_kl", update_kl, global_step)

        # Policy health metrics
        writer.add_scalar("losses/clipfrac", clipfracs.item(), global_step)
        writer.add_scalar("charts/grad_norm", grad_norm.item() if hasattr(grad_norm, 'item') else grad_norm, global_step)

        # Explained variance: how well the critic predicts returns
        # 1.0 = perfect prediction, 0 = no better than mean, negative = worse than mean
        y_pred = b_values.cpu().numpy()
        y_true = b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = 1 - np.var(y_true - y_pred) / (var_y + 1e-8) if var_y > 0 else 0.0
        writer.add_scalar("losses/explained_variance", explained_var, global_step)

        # Per-head entropy
        for h, name in enumerate(head_names):
            writer.add_scalar(f"entropy/{name}", last_head_entropies[h].item(), global_step)

        checkpoint_path = None
        if update % args.save_interval == 0:
            checkpoint_path = f"{run_dir}/checkpoint_update_{update}.pth"
            # Ensure the directory exists (SummaryWriter usually makes it, but good to be safe)
            os.makedirs(run_dir, exist_ok=True)

            checkpoint_data = {
                'update': update,
                'global_step': global_step,
                'agent_state_dict': agent.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'run_id': str(logger.run_id),
            }
            if args.lr_schedule == "adaptive":
                # The LR for the next update and the KL average, so a resumed run continues the schedule
                checkpoint_data['adaptive_lr'] = adaptive_lr
                checkpoint_data['adaptive_kl_ema'] = adaptive_kl_ema
            torch.save(checkpoint_data, checkpoint_path)
            print(f"Checkpoint saved to {checkpoint_path}")

        logger.record_update({
            "elapsed_seconds": elapsed, "steps_per_second": sps,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "policy_loss": pg_loss.item(), "value_loss": v_loss.item(),
            "entropy": entropy_loss.item(), "approx_kl": approx_kl.item(),
            "clip_fraction": clipfracs.item(), "grad_norm": float(grad_norm),
            "explained_variance": float(explained_var),
            "head_entropies": {name: last_head_entropies[h].item() for h, name in enumerate(head_names)},
            "checkpoint_path": checkpoint_path,
        })
