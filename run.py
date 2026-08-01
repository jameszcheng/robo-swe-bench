#!/usr/bin/env python3
"""Run the robo-swe-bench agent on one or all tasks."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import yaml

from benchmark.task import TaskInstance, load_all_tasks
from sandbox.runner import run_simulation


TASKS_DIR = Path(__file__).parent / "benchmark" / "tasks"
CONFIG_PATH = Path(__file__).parent / "configs" / "default.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def run_dry(task: TaskInstance) -> dict:
    """Dry run: set up workspace, run buggy script, report failure (no agent)."""
    workspace = task.setup_workspace()
    script_path = workspace / "script.py"
    output_dir = workspace / "sim_output"

    print(f"\n{'='*60}")
    print(f"Task: {task.instance_id}")
    print(f"Workspace: {workspace}")
    print(f"Problem: {task.problem_statement[:100]}...")
    print(f"Running buggy script (expecting failure)...")

    result = run_simulation(script_path, output_dir)

    print(f"  Success: {result.success}")
    print(f"  Reward: {result.total_reward:.4f}")
    print(f"  Steps: {result.steps}")
    print(f"  Error: {result.error or 'none'}")
    if result.stderr:
        # Show last few lines of stderr
        stderr_lines = result.stderr.strip().split("\n")
        print(f"  Stderr (last 5 lines):")
        for line in stderr_lines[-5:]:
            print(f"    {line}")
    print(f"  Frames: {len(result.frame_paths)}")

    return {
        "instance_id": task.instance_id,
        "buggy_crashes": bool(result.error),
        "buggy_success": result.success,
        "buggy_reward": result.total_reward,
        "error": result.error,
    }


def save_workspace_artifacts(workspace: Path, task_id: str, save_dir: Path | None):
    """Copy frames + results from workspace to a persistent save directory, create GIF."""
    if save_dir is None:
        save_dir = Path("output") / task_id
    else:
        save_dir = Path(save_dir) / task_id
    save_dir.mkdir(parents=True, exist_ok=True)

    # Find the latest sim_output run
    sim_output = workspace / "sim_output"
    if not sim_output.exists():
        return save_dir

    # Find latest run directory
    run_dirs = sorted(sim_output.glob("run_*"), key=lambda p: p.name)
    if not run_dirs:
        return save_dir
    latest_run = run_dirs[-1]

    # Copy frames and results.json
    for f in latest_run.iterdir():
        shutil.copy2(f, save_dir / f.name)

    # Copy the final (fixed) script
    script = workspace / "script.py"
    if script.exists():
        shutil.copy2(script, save_dir / "fixed_script.py")

    # Create GIF from frames
    frames = sorted(save_dir.glob("frame_*.png"))
    if frames:
        from PIL import Image
        imgs = [Image.open(f) for f in frames]
        gif_path = save_dir / "sim.gif"
        imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=500, loop=0)
        print(f"  GIF saved: {gif_path}")

    print(f"  Artifacts saved to: {save_dir}")
    return save_dir


def run_agent_on_task(task: TaskInstance, config: dict) -> tuple[dict, Path]:
    """Run the full agent loop on a task. Returns (result, workspace)."""
    # Import here so missing API key doesn't block dry-run
    from agent.loop import run_agent

    workspace = task.setup_workspace()
    print(f"\n{'='*60}")
    print(f"Task: {task.instance_id}")
    print(f"Workspace: {workspace}")
    print(f"Problem: {task.problem_statement[:100]}...")
    provider = config.get("provider", "anthropic")
    print(f"Running agent (provider={provider}, model={config['model']}, max_turns={config['max_turns']})...")

    result = run_agent(
        task=task,
        workspace=workspace,
        model=config["model"],
        max_turns=config["max_turns"],
        sim_timeout=config["timeout_seconds"],
        provider=provider,
    )

    print(f"\nResult for {task.instance_id}:")
    print(f"  Success: {result['success']}")
    print(f"  Turns: {result['turns']}")
    print(f"  Reward: {result['total_reward']:.4f}")
    print(f"  Sim runs: {result['sim_runs']}")
    if result["error"]:
        print(f"  Error: {result['error']}")

    return result, workspace


def main():
    parser = argparse.ArgumentParser(description="Run robo-swe-bench agent")
    parser.add_argument("--task", type=str, default="all",
                        help="Task instance ID or 'all'")
    parser.add_argument("--config", type=str, default=str(CONFIG_PATH),
                        help="Path to config YAML")
    parser.add_argument("--dry-run", action="store_true",
                        help="Just run buggy scripts to verify they fail (no agent, no API key needed)")
    parser.add_argument("--save-dir", type=str, default=None,
                        help="Directory to save results, frames, and GIFs (default: output/<task_id>/)")
    args = parser.parse_args()

    config = load_config(Path(args.config))

    # Load tasks
    if args.task == "all":
        tasks = load_all_tasks(TASKS_DIR)
    else:
        task_dir = TASKS_DIR / args.task
        if not task_dir.exists():
            print(f"Error: Task '{args.task}' not found in {TASKS_DIR}")
            sys.exit(1)
        tasks = [TaskInstance.from_dir(task_dir)]

    print(f"Loaded {len(tasks)} task(s): {[t.instance_id for t in tasks]}")

    results = []
    for task in tasks:
        if args.dry_run:
            result = run_dry(task)
        else:
            result, workspace = run_agent_on_task(task, config)
            save_workspace_artifacts(workspace, task.instance_id, args.save_dir)
        results.append(result)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        if args.dry_run:
            status = "CRASHES" if r["buggy_crashes"] else ("FAILS" if not r["buggy_success"] else "PASSES")
            print(f"  {r['instance_id']}: buggy script {status}")
        else:
            status = "PASS" if r["success"] else "FAIL"
            print(f"  {r['instance_id']}: {status} (turns={r['turns']}, reward={r['total_reward']:.4f})")


if __name__ == "__main__":
    main()
