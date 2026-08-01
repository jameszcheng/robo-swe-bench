"""Lift task with Panda robot — buggy version (inverted Z movement)."""

import argparse
import json
import os

import numpy as np
import robosuite as suite
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    env = suite.make(
        "Lift",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        reward_shaping=True,
        control_freq=20,
        horizon=200,
    )

    obs = env.reset()
    total_reward = 0.0
    frame_idx = 0
    num_frames_to_save = 5
    save_interval = 200 // num_frames_to_save

    for step in range(200):
        action = np.zeros(7)

        if "robot0_eef_pos" in obs and "cube_pos" in obs:
            eef_pos = obs["robot0_eef_pos"]
            cube_pos = obs["cube_pos"]
            delta = cube_pos - eef_pos

            action[:3] = delta * 5.0

            # BUG: Negate Z-component — robot moves away from cube vertically
            action[2] = -action[2]

            # Close gripper when near
            dist = np.linalg.norm(delta)
            if dist < 0.03:
                action[6] = 1  # close gripper
                action[2] = 1.0  # lift up
            else:
                action[6] = -1  # open gripper

        obs, reward, done, info = env.step(action)
        total_reward += reward

        if step % save_interval == 0 and frame_idx < num_frames_to_save:
            img = obs.get("agentview_image", None)
            if img is not None:
                img = Image.fromarray(np.flip(img, axis=0))
                img.save(os.path.join(args.output_dir, f"frame_{frame_idx:04d}.png"))
                frame_idx += 1

        if done:
            break

    success = bool(env._check_success())
    env.close()

    results = {
        "success": success,
        "task_success": float(success),
        "completed_without_crash": 1.0,
        "total_reward": float(total_reward),
        "steps": step + 1,
    }

    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"Done. Success: {success}, Reward: {total_reward:.4f}, Steps: {step + 1}")


if __name__ == "__main__":
    main()
