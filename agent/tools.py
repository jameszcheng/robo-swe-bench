"""Tool definitions for the robo-swe-bench agent."""

import base64
import os
import subprocess
from pathlib import Path

from sandbox.runner import run_simulation, SimResult


# Tool schemas for Claude API
TOOL_SCHEMAS = [
    {
        "name": "read_file",
        "description": "Read the contents of a file in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file within the workspace.",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "edit_file",
        "description": "Replace the entire contents of a file in the workspace. Use this to fix bugs in the script.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file within the workspace.",
                },
                "content": {
                    "type": "string",
                    "description": "The new complete file contents.",
                },
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_sim",
        "description": "Run the simulation script and return results including success status, reward, step count, and any errors. This executes the script.py file in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "view_sim_frames",
        "description": "View rendered frames from the most recent simulation run. Returns images showing what happened during the simulation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "max_frames": {
                    "type": "integer",
                    "description": "Maximum number of frames to return (default: 5).",
                    "default": 5,
                }
            },
            "required": [],
        },
    },
    {
        "name": "run_bash",
        "description": "Run a shell command in the workspace directory. Useful for inspecting the environment, checking Python errors, etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to run.",
                }
            },
            "required": ["command"],
        },
    },
]


class ToolExecutor:
    """Executes agent tools within a workspace context."""

    def __init__(self, workspace: Path, sim_timeout: int = 120):
        self.workspace = Path(workspace)
        self.sim_timeout = sim_timeout
        self.output_dir = self.workspace / "sim_output"
        self.last_sim_result: SimResult | None = None
        self.sim_run_count = 0

    def execute(self, tool_name: str, tool_input: dict) -> list[dict]:
        """Execute a tool and return content blocks for the Claude API."""
        handler = getattr(self, f"_handle_{tool_name}", None)
        if handler is None:
            return [{"type": "text", "text": f"Unknown tool: {tool_name}"}]
        return handler(tool_input)

    def _handle_read_file(self, inputs: dict) -> list[dict]:
        path = self.workspace / inputs["path"]
        if not path.exists():
            return [{"type": "text", "text": f"Error: File not found: {inputs['path']}"}]
        if not path.resolve().is_relative_to(self.workspace.resolve()):
            return [{"type": "text", "text": "Error: Path escapes workspace."}]
        content = path.read_text()
        return [{"type": "text", "text": content}]

    def _handle_edit_file(self, inputs: dict) -> list[dict]:
        path = self.workspace / inputs["path"]
        if not path.resolve().is_relative_to(self.workspace.resolve()):
            return [{"type": "text", "text": "Error: Path escapes workspace."}]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inputs["content"])
        return [{"type": "text", "text": f"File written: {inputs['path']} ({len(inputs['content'])} bytes)"}]

    def _handle_run_sim(self, inputs: dict) -> list[dict]:
        self.sim_run_count += 1
        run_output = self.output_dir / f"run_{self.sim_run_count}"
        script_path = self.workspace / "script.py"

        if not script_path.exists():
            return [{"type": "text", "text": "Error: script.py not found in workspace."}]

        result = run_simulation(script_path, run_output, timeout=self.sim_timeout)
        self.last_sim_result = result

        summary = f"""Simulation Result (run #{self.sim_run_count}):
- Success: {result.success}
- Total Reward: {result.total_reward:.4f}
- Steps: {result.steps}
- Frames captured: {len(result.frame_paths)}"""

        if result.error:
            summary += f"\n- Error: {result.error}"
        if result.stderr:
            summary += f"\n\nStderr:\n{result.stderr}"
        if result.stdout:
            summary += f"\n\nStdout:\n{result.stdout}"
        if result.metrics:
            summary += f"\n\nFull metrics: {result.metrics}"

        return [{"type": "text", "text": summary}]

    def _handle_view_sim_frames(self, inputs: dict) -> list[dict]:
        if self.last_sim_result is None or not self.last_sim_result.frame_paths:
            return [{"type": "text", "text": "No simulation frames available. Run the simulation first."}]

        max_frames = inputs.get("max_frames", 5)
        frame_paths = self.last_sim_result.frame_paths

        # Evenly sample frames if we have more than max_frames
        if len(frame_paths) > max_frames:
            indices = [int(i * (len(frame_paths) - 1) / (max_frames - 1)) for i in range(max_frames)]
            frame_paths = [frame_paths[i] for i in indices]

        content = []
        for i, fp in enumerate(frame_paths):
            try:
                with open(fp, "rb") as f:
                    img_data = base64.standard_b64encode(f.read()).decode("utf-8")
                content.append({
                    "type": "text",
                    "text": f"Frame {i+1}/{len(frame_paths)} ({os.path.basename(fp)}):",
                })
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": img_data,
                    },
                })
            except Exception as e:
                content.append({"type": "text", "text": f"Error loading frame {fp}: {e}"})

        return content

    def _handle_run_bash(self, inputs: dict) -> list[dict]:
        command = inputs["command"]
        # Block dangerous commands
        dangerous = ["rm -rf /", "mkfs", "dd if=", ":(){"]
        if any(d in command for d in dangerous):
            return [{"type": "text", "text": "Error: Command blocked for safety."}]

        try:
            proc = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=30,
                cwd=self.workspace,
            )
            output = ""
            if proc.stdout:
                output += proc.stdout[-2000:]
            if proc.stderr:
                output += f"\nStderr:\n{proc.stderr[-2000:]}"
            if proc.returncode != 0:
                output += f"\n(exit code: {proc.returncode})"
            return [{"type": "text", "text": output or "(no output)"}]
        except subprocess.TimeoutExpired:
            return [{"type": "text", "text": "Command timed out after 30s."}]
