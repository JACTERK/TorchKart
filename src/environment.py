import socket
import struct
import time
from datetime import datetime, timezone
from uuid import uuid4
from typing import Tuple, Dict, Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, MultiDiscrete


# The final state field (mushroom_boost_raw) is the player's effects bitfield.
# Its name and wire layout are kept for checkpoint/demo compatibility.
MINI_TURBO_EFFECT = 0x100


class MK64Env(gym.vector.VectorEnv):
    """
    A Gymnasium Environment that acts as a server
    and manages multiple BizHawk socket clients.
    """
    # Total bytes to read, based on the Lua script's MEMORY_MAP
    # 5 * 4 (float) + 5 * 4 (int) + 1 * 2 (short uint) + 2 * 4 (drift/boost int) = 50
    STATE_SIZE_BYTES = 50

    # The struct format string for parsing the 50 bytes.
    # '>' means big-endian (which N64 is)
    # f = 4-byte float
    # i = 4-byte signed int
    # H = 2-byte unsigned short
    # Fixed-Point 16.16 is read as 'i' (signed int)
    STATE_FORMAT = ">fffiiHiiffiii"

    # The names for each raw value read from the struct
    STATE_NAMES = [
        "x_vel",
        "y_vel",
        "z_vel",
        "path_progress",
        "lap",
        "orientation",
        "wall_1",
        "wall_2",
        "track_center_dist",
        "speed",
        "mushroom_raw",
        "drift_state",
        "mushroom_boost_raw"
    ]

    # The number of processed features sent to the network (some are combined)
    # Original 10 + drift_active, drift_duration, mushroom_boost_active, angular_velocity
    NUM_OBS_FEATURES = 14

    # Action dimensions: [throttle, steering, drift, item]
    ACTION_DIMS = [3, 5, 2, 2]
    NUM_ACTION_BYTES = len(ACTION_DIMS)  # 4 bytes sent to Lua

    # Reward weights (see the README reward section)
    PROGRESS_REWARD = 0.5            # Per path point, signed
    TIME_PENALTY_PER_SECOND = 3.75   # -0.25 per step at frame_skip=4 (60 Hz)
    WALL_PENALTY = 1.0               # Per detected wall hit
    FINISH_REWARD = 100.0
    STUCK_PENALTY = 20.0
    REWARD_COMPONENTS = ("progress", "time", "wall", "finish", "stuck")

    def __init__(self, num_envs, host, port, frame_skip=4, stack_size=8, emulator_manager=None):
        # Define how many frames to "stack" for temporal awareness
        self.stack_size = stack_size
        self.frame_skip = frame_skip
        self.emulator_manager = emulator_manager

        # Observation dimensionality (Number of features * the stack size)
        obs_dim = self.NUM_OBS_FEATURES * self.stack_size

        # Define the observation and action spaces for Gymnasium
        single_observation_space = Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # Multi-discrete action space: [throttle(3), steering(5), drift(2), item(2)]
        single_action_space = MultiDiscrete(self.ACTION_DIMS)

        # Call the base object's __init__
        super().__init__()

        # Set the attributes used by Gymnasium
        self.clients = []
        self.num_envs = num_envs
        self._single_observation_space = single_observation_space
        self._single_action_space = single_action_space

        # Set the attributes used for other parts of the program
        self.stuck_counter = np.zeros(num_envs, dtype=np.int32)
        self.obs_stacks = np.zeros((num_envs, self.stack_size, self.NUM_OBS_FEATURES), dtype=np.float32)

        # Set the attributes used to connect to BizHawk sockets
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((host, port))
            self.server_socket.listen(num_envs)
            self.server_socket.settimeout(300)  # Always use a timeout for accept()

            print(f"Server listening on {host}:{port}...")

            if self.emulator_manager:
                self.emulator_manager.launch()

            print(f"Waiting for {num_envs} BizHawk clients to connect.")

            # Wait for all num_envs clients to connect
            for i in range(self.num_envs):
                conn, addr = self.server_socket.accept()
                self.clients.append(conn)
                conn.settimeout(300)
                print(f"Client {i + 1}/{num_envs} connected from {addr}")
        except (Exception, KeyboardInterrupt):
            # main cannot register cleanup until this constructor returns.
            self.close()
            raise

        print("All clients connected! Environment ready.")

        # Storage for calculating rewards
        self.last_state_dicts = [{} for _ in range(num_envs)]
        self.episode_rewards = np.zeros(num_envs, dtype=np.float64)
        self.episode_reward_components = {
            name: np.zeros(num_envs, dtype=np.float64) for name in self.REWARD_COMPONENTS
        }
        self.episode_lengths = np.zeros(num_envs, dtype=np.int32)

        # Per-episode metric trackers
        self.episode_speed_sum = np.zeros(num_envs, dtype=np.float32)
        self.episode_wall_hits = np.zeros(num_envs, dtype=np.int32)
        self.episode_progress_start = np.zeros(num_envs, dtype=np.float32)

        # Derived feature trackers (per-env, persistent across steps)
        self.drift_counters = np.zeros(num_envs, dtype=np.float32)
        self.last_angles = np.zeros(num_envs, dtype=np.float32)

        # Per-episode strategic metric trackers
        self.episode_drift_boosts = np.zeros(num_envs, dtype=np.int32)
        self.episode_mushrooms_used = np.zeros(num_envs, dtype=np.int32)
        self.episode_mushrooms_wasted = np.zeros(num_envs, dtype=np.int32)

        # An attempt starts with its first action, not an idle reset. Terminal
        # snapshots survive resets and exceptions until the runner drains them.
        self.attempt_numbers = np.zeros(num_envs, dtype=np.int64)
        self.active_attempts = [None for _ in range(num_envs)]
        self.pending_race_records = []

        # Every answered action since the last reset (4 wire bytes per step), and the
        # last state it produced. A reset followed by these actions replays the race.
        self.attempt_actions = [bytearray() for _ in range(num_envs)]
        self.last_state_bytes = [None for _ in range(num_envs)]

    def _begin_attempt(self, index):
        if self.active_attempts[index] is None:
            self.attempt_numbers[index] += 1
            self.active_attempts[index] = {
                "id": uuid4(), "environment_index": index,
                "attempt_number": int(self.attempt_numbers[index]),
                "started_at": datetime.now(timezone.utc), "monotonic_start": time.monotonic(),
            }

    def _finish_attempt(self, index, outcome):
        active = self.active_attempts[index]
        if active is None:
            return None
        state = self.last_state_dicts[index]
        length = int(self.episode_lengths[index])
        episode = {
            "r": float(self.episode_rewards[index]), "l": length,
            "final_lap": state.get("lap"),
            "avg_speed": float(self.episode_speed_sum[index]) / length if length else None,
            "wall_hits": int(self.episode_wall_hits[index]),
            # Path points per step; the progress counter is cumulative across laps.
            "avg_progress_per_step": (state.get("progress", 0) - float(self.episode_progress_start[index])) / length if length else None,
            "stuck_termination": outcome == "stuck",
            "drift_boosts": int(self.episode_drift_boosts[index]),
            "mushrooms_used": int(self.episode_mushrooms_used[index]),
            "mushrooms_wasted": int(self.episode_mushrooms_wasted[index]),
            # Snapshot before reset_at zeroes the totals; these sum to "r".
            "reward_components": {
                name: float(totals[index]) for name, totals in self.episode_reward_components.items()
            },
        }
        if outcome == "completed":
            episode["race_time"] = length * self.frame_skip / 60.0
        record = {key: value for key, value in active.items() if key != "monotonic_start"}
        record.update(outcome=outcome, ended_at=datetime.now(timezone.utc),
                      wall_duration_seconds=max(0.0, time.monotonic() - active["monotonic_start"]),
                      episode=episode, inputs=self._replay_inputs(index, length))
        self.pending_race_records.append(record)
        self.active_attempts[index] = None
        return record

    def _replay_inputs(self, index, length):
        """Copy the attempt's inputs for the race record, or None if there is nothing to replay."""
        actions = self.attempt_actions[index]
        final_state = self.last_state_bytes[index]
        # Defensive: inputs that disagree with the step count would replay a different race.
        if not length or final_state is None or len(actions) != 4 * length:
            return None
        return {"frame_skip": int(self.frame_skip), "actions": bytes(actions), "final_state": final_state}

    def finish_active_attempts(self, outcome):
        for index in range(self.num_envs):
            self._finish_attempt(index, outcome)

    def drain_race_records(self):
        records = self.pending_race_records
        self.pending_race_records = []
        return records


    # Getter for getting stacked observations
    def _get_stacked_obs(self):
        # Flatten the last two dimensions: (Num_Envs, Stack_Size * Features)
        return self.obs_stacks.reshape(self.num_envs, -1)

    def _reconnect_all(self):
        """
        Closes all clients, shuts down and relaunches all emulators, 
        waits for them to reconnect, and resets all their states.
        """
        print(f"\n--- Crash detected! Rebooting ALL emulator instances ---")
        self.finish_active_attempts("recovery_reset")
        
        # 1. Ensure all old sockets are closed
        for i in range(self.num_envs):
            try:
                self.clients[i].close()
            except:
                pass
        self.clients = []

        # 2. Relaunch all emulator processes
        if self.emulator_manager:
            self.emulator_manager.shutdown()
            self.emulator_manager.launch()
        else:
            print("WARNING: Cannot relaunch emulators because no EmulatorManager was provided. Stopping.")
            self.close()
            raise ConnectionError("Emulator crashed, but no EmulatorManager available to restart.")

        # 3. Wait for new connections
        print(f"Waiting for {self.num_envs} BizHawk clients to reconnect...")
        for i in range(self.num_envs):
            conn, addr = self.server_socket.accept()
            conn.settimeout(300)
            self.clients.append(conn)
            print(f"Client {i + 1}/{self.num_envs} reconnected from {addr}")

        # 4. Reset all environment states
        for i in range(self.num_envs):
            self.reset_at(i, recover=False)

    def _parse_and_preprocess(self, state_bytes: bytes, env_index: int, old_wall_values: Tuple[int, int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        return preprocess_state(state_bytes, self.drift_counters, self.last_angles,
                                env_index, old_wall_values)

    def _calculate_reward(self, old_state: Dict, new_state: Dict) -> Tuple[Dict[str, float], bool]:
        """
        Calculates this step's reward components and whether the race is finished.
        The stuck penalty is added by step(), which owns stuck detection.
        """
        # Signed progress. The counter is cumulative across laps, so a finished race always
        # earns the same total; finishing sooner is what the time penalty rewards.
        progress_delta = new_state["progress"] - old_state["progress"] if old_state else 0

        is_finished_race = new_state["lap"] >= 3

        components = {
            "progress": self.PROGRESS_REWARD * progress_delta,
            # Charged per simulated second, so returns are comparable across frame skips
            "time": -self.TIME_PENALTY_PER_SECOND * self.frame_skip / 60.0,
            "wall": -self.WALL_PENALTY if new_state["wall_hit"] > 0.5 else 0.0,
            "finish": self.FINISH_REWARD if is_finished_race else 0.0,
            "stuck": 0.0,
        }
        return components, is_finished_race

    def _track_strategy_metrics(self, env_index: int, old_state: Dict, new_state: Dict):
        """
        Counts mini-turbos and mushroom usage for logging. These do not affect the reward.
        """
        if not old_state:
            return

        # Mini-turbo activations (rising edge of the effect bit). A boost that is
        # already active in the reset state is not counted.
        mini_turbo_now = new_state["mushroom_boost_raw"] & MINI_TURBO_EFFECT
        mini_turbo_before = old_state["mushroom_boost_raw"] & MINI_TURBO_EFFECT
        if mini_turbo_now and not mini_turbo_before:
            self.episode_drift_boosts[env_index] += 1

        old_mushroom_count = old_state.get("mushrooms", 0)
        new_mushroom_count = new_state["mushrooms"]

        if new_mushroom_count < old_mushroom_count:
            # A mushroom was used
            self.episode_mushrooms_used[env_index] += 1

            # Used mid-turn instead of fast on a straight
            good_timing = new_state["speed"] > 50 and abs(new_state["track_center_dist"]) < 0.5
            if not good_timing and abs(new_state.get("angular_velocity", 0)) > 0.15:
                self.episode_mushrooms_wasted[env_index] += 1

            # Hit a wall immediately
            if new_state["wall_hit"] > 0.5:
                self.episode_mushrooms_wasted[env_index] += 1

    def reset_at(self, index: int, *, recover=True) -> Tuple[np.ndarray, Dict]:
        """
        Resets a single environment at the given index.
        This can happen if the agent gets stuck, or if the race is finished.
        """
        self._finish_attempt(index, "recovery_reset")
        try:
            # Send 'R' (Reset) command
            self.clients[index].sendall(b'R')
            # Receive state from emulator
            state_bytes = self.clients[index].recv(self.STATE_SIZE_BYTES)

            if len(state_bytes) < self.STATE_SIZE_BYTES:
                raise ConnectionAbortedError(f"Client {index} sent incomplete state on reset.")

            # Preprocess the state
            obs, state_dict = self._parse_and_preprocess(state_bytes, env_index=index, old_wall_values=None)

            # Flush the observation stack
            for i in range(self.stack_size):
                self.obs_stacks[index, i] = obs

            # Flatten the stack to 1D array
            stacked_obs = self.obs_stacks[index].flatten()

            self.last_state_dicts[index] = state_dict
            self.episode_rewards[index] = 0.0
            for totals in self.episode_reward_components.values():
                totals[index] = 0.0
            self.episode_lengths[index] = 0
            # A replay starts from this savestate load, so its inputs start here too.
            self.attempt_actions[index] = bytearray()
            self.last_state_bytes[index] = None
            self.stuck_counter[index] = 0
            self.episode_speed_sum[index] = 0.0
            self.episode_wall_hits[index] = 0
            self.episode_progress_start[index] = state_dict.get("progress", 0.0)
            self.drift_counters[index] = 0.0
            self.last_angles[index] = 0.0
            self.episode_drift_boosts[index] = 0
            self.episode_mushrooms_used[index] = 0
            self.episode_mushrooms_wasted[index] = 0

            return stacked_obs, {}

        except (socket.timeout, ConnectionAbortedError, ConnectionResetError, BrokenPipeError, ConnectionError) as e:
            if self.emulator_manager and recover:
                print(f"Error resetting client {index}: {e}. Initiating automatic FULL recovery...")
                self._reconnect_all()
                return self.obs_stacks[index].flatten(), {}
            else:
                print(f"Error resetting client {index}: {e}. Stopping.")
                raise

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        Resets all environments.
        """
        for i in range(self.num_envs):
            self.reset_at(i)

        return self._get_stacked_obs().copy(), {}

    def step(self, s_actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
        """
        Steps all environments with the given actions.
        """
        obs_list = []
        rew_list = []
        term_list = []
        trunc_list = []
        info_list = []

        clients_to_reconnect = set()
        clients_to_reset = []
        sent_actions = [None] * self.num_envs

        # Send action command to all clients
        for i in range(self.num_envs):
            self._begin_attempt(i)
            try:
                # Send 'S' (Step) command + 1-byte frame_skip + 4-byte multi-action
                action_bytes = bytes(s_actions[i].astype(np.uint8).tolist())
                cmd = b'S' + bytes([self.frame_skip]) + action_bytes
                self.clients[i].sendall(cmd)
                sent_actions[i] = action_bytes
            except Exception as e:
                print(f"Error sending step to client {i}: {e}")
                clients_to_reconnect.add(i)

        # Receive new state from all clients
        for i in range(self.num_envs):
            if i in clients_to_reconnect:
                # Provide dummy data for this step. The environment will be reconnected and reset 
                # at the end of this function call.
                obs_list.append(np.zeros(self.NUM_OBS_FEATURES * self.stack_size, dtype=np.float32))
                rew_list.append(0.0)
                term_list.append(True)  # Force end of episode for crashing env
                trunc_list.append(False)
                record = self._finish_attempt(i, "emulator_error")
                info_list.append({"final_info": {"episode": record["episode"]}})
                continue

            try:
                state_bytes = self.clients[i].recv(self.STATE_SIZE_BYTES)
                if len(state_bytes) < self.STATE_SIZE_BYTES:
                    raise ConnectionAbortedError(f"Client {i} sent incomplete state on step.")
            except Exception as e:
                print(f"Error receiving state from client {i}: {e}")
                clients_to_reconnect.add(i)
                # Provide dummy data for this step
                obs_list.append(np.zeros(self.NUM_OBS_FEATURES * self.stack_size, dtype=np.float32))
                rew_list.append(0.0)
                term_list.append(True)  # Force end of episode for crashing env
                trunc_list.append(False)
                record = self._finish_attempt(i, "emulator_error")
                info_list.append({"final_info": {"episode": record["episode"]}})
                continue

            # Process state and calculate reward
            old_state = self.last_state_dicts[i]
            old_walls = None
            if old_state:
                old_walls = (old_state["raw_wall_1"], old_state["raw_wall_2"])

            new_frame, new_state = self._parse_and_preprocess(state_bytes, env_index=i, old_wall_values=old_walls)

            # Shift existing frames: [0,1,2,3] -> [1,2,3,0]
            self.obs_stacks[i] = np.roll(self.obs_stacks[i], shift=-1, axis=0)

            # Overwrite the last element with new data
            self.obs_stacks[i, -1] = new_frame

            # Create the flat vector for the network
            stacked_obs = self.obs_stacks[i].flatten()

            reward_components, is_finished_race = self._calculate_reward(old_state, new_state)
            self._track_strategy_metrics(i, old_state, new_state)
            terminated = is_finished_race
            truncated = False # Might add a time limit, for now the stuck check seems to work fine.

            # Check if player is stuck
            if old_state:
                # Progress is cumulative across laps, so a lap change needs no adjustment
                progress_delta = new_state["progress"] - old_state["progress"]

                if progress_delta < 0.1:  # Not making meaningful progress
                    self.stuck_counter[i] += 1
                else:
                    self.stuck_counter[i] = 0  # Reset counter, we're moving

            # End after 61 non-progress steps; simulated duration depends on frame_skip.
            if self.stuck_counter[i] > 60 and not is_finished_race:
                terminated = True  # End the episode
                reward_components["stuck"] = -self.STUCK_PENALTY
                self.stuck_counter[i] = 0  # Reset counter for next episode
                is_finished_race = False

            reward = float(sum(reward_components.values()))
            for name, value in reward_components.items():
                self.episode_reward_components[name][i] += value

            # Update episode trackers
            self.last_state_dicts[i] = new_state
            self.episode_rewards[i] += reward
            # Only answered steps are replayable, matching episode_lengths.
            self.attempt_actions[i] += sent_actions[i]
            self.last_state_bytes[i] = state_bytes
            self.episode_lengths[i] += 1
            self.episode_speed_sum[i] += new_state.get("speed", 0.0)
            if new_state.get("wall_hit", 0.0) > 0.5:
                self.episode_wall_hits[i] += 1

            # Handle "done" state (terminated or truncated)
            info = {}
            if terminated or truncated:
                record = self._finish_attempt(i, "completed" if is_finished_race else "stuck")
                info["final_info"] = {"episode": record["episode"]}
                # Read every client's response before any reset can trigger recovery.
                clients_to_reset.append(i)

            # Append results
            obs_list.append(stacked_obs)
            rew_list.append(reward)
            term_list.append(terminated)
            trunc_list.append(truncated)
            info_list.append(info)

        # A reset can also fail. Defer full recovery until all terminal snapshots
        # are captured, so an earlier reset never erases a later client's finish.
        if not clients_to_reconnect:
            for i in clients_to_reset:
                try:
                    obs_list[i], _ = self.reset_at(i, recover=False)
                except (OSError, ConnectionError):
                    clients_to_reconnect.add(i)
                    break

        if len(clients_to_reconnect) > 0:
            for i in range(self.num_envs):
                record = self._finish_attempt(i, "recovery_reset")
                if record is not None:
                    info_list[i] = {"final_info": {"episode": record["episode"]}}
            if self.emulator_manager:
                self._reconnect_all()
                # Overwrite ALL observations in obs_list with the newly restarted fresh states
                # Make sure we flag them all as terminated so the model knows to reset hidden states (if any)
                for i in range(self.num_envs):
                    obs_list[i] = self.obs_stacks[i].flatten()
                    term_list[i] = True
            else:
                print(f"Error with a client and no EmulatorManager. Stopping.")
                raise ConnectionError("A client crashed.")

        # Convert lists to stacked numpy arrays
        return (
            np.stack(obs_list),
            np.array(rew_list, dtype=np.float32),
            np.array(term_list, dtype=np.bool_),
            np.array(trunc_list, dtype=np.bool_),
            info_list,
        )

    def close(self):
        """
        Sends the 'C' (Close) command to all clients and closes sockets.
        """
        print("Closing connections...")
        for client in self.clients:
            try:
                client.sendall(b'C')
            except Exception as e:
                print(f"Error closing a client: {e}")
            finally:
                client.close()
        self.server_socket.close()
        print("Server shut down.")


def preprocess_state(state_bytes, drift_counters, last_angles, env_index=0, old_wall_values=None):
    """
    Takes the raw state bytes, and preprocesses it for the network. (Network likes when the values are between
    -1 and 1).
    Also turns the raw state bytes into a dictionary for the reward function.
    """
    # Try to unpack the state, error if unsuccessful
    try:
        raw_values = struct.unpack(MK64Env.STATE_FORMAT, state_bytes)
    except struct.error:
        # Return zero state on error
        return np.zeros(MK64Env.NUM_OBS_FEATURES, dtype=np.float32), {}

    state = dict(zip(MK64Env.STATE_NAMES, raw_values))

    # --- Normalize values for network ---

    # Velocities: Range -5 to 5 -> Map to -1.0 to 1.0
    norm_x_vel = state["x_vel"] / 5.0
    norm_y_vel = state["y_vel"] / 5.0

    # Speed: Range 0 to 80 -> Map to 0.0 to 1.0
    norm_speed = state["speed"] / 80.0

    # Orientation: Range 0 to 65536. Convert to Sin/Cos components
    angle_radians = (state["orientation"] / 65536.0) * 2 * np.pi
    norm_sin_angle = np.sin(angle_radians)
    norm_cos_angle = np.cos(angle_radians)

    # Center Distance: Range -1 to 1 (Already within that range)
    norm_center = state["track_center_dist"]

    # Progress: Range 0 to 1890 -> Map to 0.0 to ~1.0
    norm_progress = state["path_progress"] / 1900.0

    # Lap: Range 0 to 3 -> Map to 0.0 to 1.0
    norm_lap = state["lap"] / 3.0

    # --- Wall Hit Logic ---
    # If Mario hits the wall, the current value will differ from the old value.
    wall_hit = 0.0
    if old_wall_values is not None:
        old_w1, old_w2 = old_wall_values
        # Check if raw values changed
        if state["wall_1"] != old_w1 or state["wall_2"] != old_w2:
            wall_hit = 1.0

    # --- Mushroom Count ---
    # Fixed-point 16.16: raw value 14=3, 13=2, 12=1, 0=0
    mushroom_raw = state["mushroom_raw"] >> 16  # Get integer part of fixed-point
    if mushroom_raw >= 14:
        mushroom_count = 3
    elif mushroom_raw >= 13:
        mushroom_count = 2
    elif mushroom_raw >= 12:
        mushroom_count = 1
    else:
        mushroom_count = 0
    norm_mushrooms = mushroom_count / 3.0  # Normalize to 0.0 - 1.0

    # --- Drift State ---
    # 0=not drifting, 2=drifting on road, 4=drifting off-road
    drift_active = 1.0 if state["drift_state"] != 0 else 0.0

    # Drift duration counter: track how long we've been drifting (normalized by 180 frames = 3 sec)
    if drift_active > 0.5:
        drift_counters[env_index] += 1.0
    else:
        drift_counters[env_index] = 0.0
    drift_duration = min(drift_counters[env_index] / 180.0, 1.0)

    # --- Mushroom Boost Status ---
    # 0=inactive, 8192=active
    mushroom_boost_active = 1.0 if state["mushroom_boost_raw"] == 8192 else 0.0

    # --- Angular Velocity ---
    # Difference between current and previous angle, handling wraparound
    prev_angle = last_angles[env_index]
    angular_diff = angle_radians - prev_angle
    # Handle wraparound (if diff > pi, we wrapped around)
    if angular_diff > np.pi:
        angular_diff -= 2 * np.pi
    elif angular_diff < -np.pi:
        angular_diff += 2 * np.pi
    last_angles[env_index] = angle_radians
    # Normalize: max reasonable angular velocity ~0.5 rad/step
    angular_velocity = np.clip(angular_diff / 0.5, -1.0, 1.0)

    # --- Build Observation Vector (14 features) ---
    obs = np.array([
        norm_x_vel,
        norm_y_vel,
        norm_speed,
        norm_sin_angle,
        norm_cos_angle,
        norm_center,
        wall_hit,
        norm_progress,
        norm_lap,
        norm_mushrooms,
        drift_active,
        drift_duration,
        mushroom_boost_active,
        angular_velocity
    ], dtype=np.float32)

    # Return processed state dict for reward calculation later
    processed_state_dict = {
        "progress": state["path_progress"],
        "lap": state["lap"],
        "speed": state["speed"],
        "track_center_dist": state["track_center_dist"],
        "wall_hit": wall_hit,  # Boolean 0.0 or 1.0
        "raw_wall_1": state["wall_1"],
        "raw_wall_2": state["wall_2"],
        "mushrooms": mushroom_count,
        "drift_state": state["drift_state"],
        "mushroom_boost_raw": state["mushroom_boost_raw"],
        "angular_velocity": angular_diff,
    }

    return obs, processed_state_dict
