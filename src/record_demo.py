"""Record human (pre-action observation, action) pairs for behavioral cloning.

Run ``python -m src.record_demo --output demos/my_demo.npz``, then connect
one BizHawk instance running mk64_interface.lua. Finish the race or press Ctrl+C
to save. Each sample represents one emulated frame.
"""
import argparse
from contextlib import closing
import os
import socket
import time

import numpy as np

from src.environment import MK64Env, preprocess_state


def parse_demo_args():
    parser = argparse.ArgumentParser(description="Record a human demonstration for MK64")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=54321)
    parser.add_argument("--output", type=str, default=None,
                        help="Output .npz file path. Defaults to demos/<timestamp>.npz")
    return parser.parse_args()


def recv_exact(conn, size):
    """Read one complete protocol message even when TCP splits it into chunks."""
    data = bytearray()
    while len(data) < size:
        chunk = conn.recv(size - len(data))
        if not chunk:
            raise ConnectionError(f"Client disconnected after {len(data)}/{size} bytes")
        data.extend(chunk)
    return bytes(data)


def record_demo(conn, observations, actions):
    """Append complete samples so an interrupted connection can still be saved."""
    drift_counters = np.zeros(1, dtype=np.float32)
    last_angles = np.zeros(1, dtype=np.float32)
    conn.sendall(b'R')
    obs, state = preprocess_state(
        recv_exact(conn, MK64Env.STATE_SIZE_BYTES), drift_counters, last_angles)
    # Match MK64Env.reset_at's derived-feature tracking after the initial state.
    drift_counters[:] = 0
    last_angles[:] = 0
    print("Save state loaded. Start playing!")
    print("Press Ctrl+C to stop and save the recording.\n")

    while state["lap"] < 3:
        conn.sendall(b'D')
        data = recv_exact(conn, MK64Env.STATE_SIZE_BYTES + MK64Env.NUM_ACTION_BYTES)
        action = np.frombuffer(data[MK64Env.STATE_SIZE_BYTES:], dtype=np.uint8).astype(np.int32)
        if np.any(action >= MK64Env.ACTION_DIMS):
            raise ValueError(f"Invalid demo action: {action.tolist()}")

        # D returns the resulting state and the input used to reach it. The
        # policy must learn that input from the preceding observation.
        next_obs, next_state = preprocess_state(
            data[:MK64Env.STATE_SIZE_BYTES], drift_counters, last_angles,
            old_wall_values=(state["raw_wall_1"], state["raw_wall_2"]))
        observations.append(obs)
        actions.append(action)
        obs, state = next_obs, next_state

        if len(actions) % 60 == 0:
            print(f"  Frame {len(actions)}: Lap {state['lap']}, "
                  f"Progress {state['progress']:.0f}, Speed {state['speed']:.1f}")

    print(f"\nRace finished! Recorded {len(actions)} frames.")


def main():
    args = parse_demo_args()
    output = args.output or f"demos/demo_{time.time_ns()}.npz"
    if not output.endswith(".npz"):
        output += ".npz"
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    observations, actions = [], []

    try:
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as server:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((args.host, args.port))
            server.listen(1)
            server.settimeout(300)
            print(f"Demo recorder listening on {args.host}:{args.port}")
            print("Launch one BizHawk instance with the Lua script and connect...")

            conn, addr = server.accept()
            with closing(conn):
                conn.settimeout(300)
                print(f"Client connected from {addr}")
                try:
                    record_demo(conn, observations, actions)
                finally:
                    try:
                        conn.sendall(b'C')
                    except OSError:
                        pass
    except KeyboardInterrupt:
        print(f"\nRecording stopped by user. Recorded {len(actions)} frames.")
    finally:
        # Save complete pairs even if a later packet or socket operation fails.
        if actions:
            obs_array = np.stack(observations)
            act_array = np.stack(actions)
            np.savez(output, observations=obs_array, actions=act_array)
            print(f"Saved demo to {output}")
            print(f"  Observations shape: {obs_array.shape}")
            print(f"  Actions shape: {act_array.shape}")
        else:
            print("No frames recorded. Nothing saved.")


if __name__ == "__main__":
    main()
