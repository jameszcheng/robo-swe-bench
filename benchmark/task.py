"""Task loading and workspace setup for robo-swe-bench."""

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class TaskInstance:
    instance_id: str
    problem_statement: str
    base_code_path: Path
    sim_config: dict = field(default_factory=dict)
    success_threshold: float = 1.0
    success_metric: str = "task_success"
    task_dir: Optional[Path] = None

    @classmethod
    def from_dir(cls, task_dir: Path) -> "TaskInstance":
        """Load a task instance from a task directory containing task.json and buggy_script.py."""
        task_dir = Path(task_dir)
        task_json = task_dir / "task.json"

        with open(task_json) as f:
            data = json.load(f)

        return cls(
            instance_id=data["instance_id"],
            problem_statement=data["problem_statement"],
            base_code_path=task_dir / "buggy_script.py",
            sim_config=data.get("sim_config", {}),
            success_threshold=data.get("success_threshold", 1.0),
            success_metric=data.get("success_metric", "task_success"),
            task_dir=task_dir,
        )

    def setup_workspace(self) -> Path:
        """Copy buggy script to a temporary workspace directory. Returns workspace path."""
        workspace = Path(tempfile.mkdtemp(prefix=f"robo_swe_bench_{self.instance_id}_"))
        shutil.copy2(self.base_code_path, workspace / "script.py")
        return workspace


def load_all_tasks(tasks_dir: Path) -> list[TaskInstance]:
    """Load all task instances from the tasks directory."""
    tasks_dir = Path(tasks_dir)
    tasks = []
    for task_dir in sorted(tasks_dir.iterdir()):
        if task_dir.is_dir() and (task_dir / "task.json").exists():
            tasks.append(TaskInstance.from_dir(task_dir))
    return tasks
