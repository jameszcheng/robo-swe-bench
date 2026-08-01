"""Simulation execution via subprocess isolation."""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class SimResult:
    success: bool = False
    total_reward: float = 0.0
    steps: int = 0
    error: str = ""
    stdout: str = ""
    stderr: str = ""
    frame_paths: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def run_simulation(script_path: Path, output_dir: Path, timeout: int = 120) -> SimResult:
    """Run a simulation script as a subprocess.

    The script contract:
    - Accepts --output_dir as argument
    - Writes results.json to output_dir with at least: success, total_reward, steps
    - Optionally writes frame_*.png files to output_dir
    """
    script_path = Path(script_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    # Prefer EGL for headless rendering, fall back to osmesa
    if "MUJOCO_GL" not in env:
        env["MUJOCO_GL"] = "egl"

    try:
        proc = subprocess.run(
            [sys.executable, str(script_path), "--output_dir", str(output_dir)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            cwd=script_path.parent,
        )

        result = SimResult(
            stdout=proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout,
            stderr=proc.stderr[-2000:] if len(proc.stderr) > 2000 else proc.stderr,
        )

        if proc.returncode != 0:
            result.error = f"Process exited with code {proc.returncode}"
            # Still try to read results.json if it was written before crash
        else:
            result.error = ""

        # Read results.json if it exists
        results_file = output_dir / "results.json"
        if results_file.exists():
            with open(results_file) as f:
                metrics = json.load(f)
            result.success = bool(metrics.get("success", False))
            result.total_reward = float(metrics.get("total_reward", 0.0))
            result.steps = int(metrics.get("steps", 0))
            result.metrics = metrics

        # Collect frame paths
        result.frame_paths = sorted(
            str(p) for p in output_dir.glob("frame_*.png")
        )

        return result

    except subprocess.TimeoutExpired:
        return SimResult(error=f"Simulation timed out after {timeout}s")
    except Exception as e:
        return SimResult(error=f"Failed to run simulation: {e}")
