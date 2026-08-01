#!/usr/bin/env python3
"""Run all tasks and print a results table."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import yaml

from benchmark.task import load_all_tasks
from agent.loop import run_agent


TASKS_DIR = Path(__file__).parent.parent / "benchmark" / "tasks"
CONFIG_PATH = Path(__file__).parent.parent / "configs" / "default.yaml"


def main():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    tasks = load_all_tasks(TASKS_DIR)
    provider = config.get("provider", "anthropic")
    print(f"Running evaluation on {len(tasks)} tasks...")
    print(f"Provider: {provider}, Model: {config['model']}, Max turns: {config['max_turns']}")
    print()

    results = []
    for task in tasks:
        print(f"{'='*60}")
        print(f"Starting: {task.instance_id}")
        workspace = task.setup_workspace()

        result = run_agent(
            task=task,
            workspace=workspace,
            model=config["model"],
            max_turns=config["max_turns"],
            sim_timeout=config["timeout_seconds"],
            provider=provider,
        )
        results.append(result)

    # Print results table
    print(f"\n{'='*70}")
    print("EVALUATION RESULTS")
    print(f"{'='*70}")
    header = f"{'Instance ID':<30} {'Success':<10} {'Turns':<8} {'Reward':<10} {'Error'}"
    print(header)
    print("-" * 70)

    total_success = 0
    for r in results:
        status = "PASS" if r["success"] else "FAIL"
        error = r["error"][:20] + "..." if r["error"] and len(r["error"]) > 20 else (r["error"] or "")
        print(f"{r['instance_id']:<30} {status:<10} {r['turns']:<8} {r['total_reward']:<10.4f} {error}")
        if r["success"]:
            total_success += 1

    print("-" * 70)
    print(f"Total: {total_success}/{len(results)} tasks solved")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
