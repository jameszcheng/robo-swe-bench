"""Agent loop: tool-use loop for fixing buggy robotics scripts.

Supports Anthropic and Together AI (OpenAI-compatible) as providers.
"""

import json
import sys
from pathlib import Path

from agent.tools import TOOL_SCHEMAS, ToolExecutor
from benchmark.task import TaskInstance


SYSTEM_PROMPT = """You are an expert robotics engineer debugging a robosuite simulation script.

Your task: Fix the buggy script so that the simulation runs successfully and achieves the desired behavior.

## Problem Description
{problem_statement}

## Success Criteria
The simulation must achieve {success_metric} >= {success_threshold}.

## Available Tools
- read_file: Read files in the workspace
- edit_file: Replace entire file contents (use for fixing bugs)
- run_sim: Run the simulation and get results (success, reward, errors)
- view_sim_frames: View rendered frames from the last simulation run
- run_bash: Run shell commands for debugging

## Approach
1. First, read the script to understand the code
2. Run the simulation to observe the failure
3. Analyze the error or behavior
4. Edit the script to fix the bug
5. Re-run the simulation to verify the fix
6. If needed, view simulation frames to understand robot behavior
7. Iterate until the success criteria is met

The script is at `script.py` in the workspace. Fix only what's broken — keep changes minimal."""


# Convert our tool schemas to OpenAI function-calling format for Together AI
def _to_openai_tools(schemas: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": s["name"],
                "description": s["description"],
                "parameters": s["input_schema"],
            },
        }
        for s in schemas
    ]


class AnthropicBackend:
    """Anthropic Claude API backend."""

    def __init__(self, model: str):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model

    def chat(self, system: str, messages: list[dict]) -> dict:
        """Returns {"content": [...], "stop_reason": "tool_use"|"end_turn"}"""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=system,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        content = []
        for block in response.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })

        return {"content": content, "stop_reason": response.stop_reason}

    def make_assistant_msg(self, content: list[dict]) -> dict:
        return {"role": "assistant", "content": content}

    def make_tool_results_msg(self, tool_results: list[dict]) -> dict:
        return {"role": "user", "content": tool_results}

    def make_tool_result(self, tool_use_id: str, result_content: list[dict]) -> dict:
        return {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": result_content,
        }


class TogetherBackend:
    """Together AI (OpenAI-compatible) backend."""

    def __init__(self, model: str):
        from openai import OpenAI
        import os
        self.client = OpenAI(
            api_key=os.environ["TOGETHER_API_KEY"],
            base_url="https://api.together.xyz/v1",
        )
        self.model = model
        self.tools = _to_openai_tools(TOOL_SCHEMAS)
        self._tool_call_counter = 0

    def chat(self, system: str, messages: list[dict]) -> dict:
        """Returns {"content": [...], "stop_reason": "tool_use"|"end_turn"}"""
        oai_messages = [{"role": "system", "content": system}] + messages

        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=4096,
            messages=oai_messages,
            tools=self.tools,
            tool_choice="auto",
        )

        choice = response.choices[0]
        msg = choice.message
        content = []

        if msg.content:
            content.append({"type": "text", "text": msg.content})

        if msg.tool_calls:
            for tc in msg.tool_calls:
                # Parse arguments — Together sometimes returns string, sometimes dict
                args = tc.function.arguments
                if isinstance(args, str):
                    args = json.loads(args)
                content.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": args,
                })

        stop = "tool_use" if msg.tool_calls else "end_turn"
        return {"content": content, "stop_reason": stop}

    def make_assistant_msg(self, content: list[dict]) -> dict:
        """Convert our unified content format to OpenAI message format."""
        text_parts = [c["text"] for c in content if c["type"] == "text"]
        tool_calls = []
        for c in content:
            if c["type"] == "tool_use":
                tool_calls.append({
                    "id": c["id"],
                    "type": "function",
                    "function": {
                        "name": c["name"],
                        "arguments": json.dumps(c["input"]),
                    },
                })

        msg = {"role": "assistant", "content": "\n".join(text_parts) or None}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        return msg

    def make_tool_results_msg(self, tool_results: list[dict]) -> list[dict]:
        """Together/OpenAI expects one message per tool result."""
        return tool_results

    def make_tool_result(self, tool_use_id: str, result_content: list[dict]) -> dict:
        # Check if there are any images — if so, use multimodal content format
        has_images = any(b["type"] == "image" for b in result_content)

        if not has_images:
            text_parts = [b["text"] for b in result_content if b["type"] == "text"]
            return {
                "role": "tool",
                "tool_call_id": tool_use_id,
                "content": "\n".join(text_parts),
            }

        # Vision-capable: send images as OpenAI image_url content parts
        content_parts = []
        for block in result_content:
            if block["type"] == "text":
                content_parts.append({"type": "text", "text": block["text"]})
            elif block["type"] == "image":
                data = block["source"]["data"]
                media = block["source"]["media_type"]
                content_parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{media};base64,{data}"},
                })
        return {
            "role": "tool",
            "tool_call_id": tool_use_id,
            "content": content_parts,
        }


def _create_backend(provider: str, model: str):
    if provider == "anthropic":
        return AnthropicBackend(model)
    elif provider == "together":
        return TogetherBackend(model)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'anthropic' or 'together'.")


def run_agent(
    task: TaskInstance,
    workspace: Path,
    model: str = "claude-sonnet-4-6",
    max_turns: int = 15,
    sim_timeout: int = 120,
    provider: str = "anthropic",
) -> dict:
    """Run the agent loop on a task instance. Returns result dict."""
    backend = _create_backend(provider, model)
    executor = ToolExecutor(workspace, sim_timeout=sim_timeout)

    system = SYSTEM_PROMPT.format(
        problem_statement=task.problem_statement,
        success_metric=task.success_metric,
        success_threshold=task.success_threshold,
    )

    messages = [
        {"role": "user", "content": "Please fix the buggy simulation script. Start by reading the script and running the simulation to understand the failure."}
    ]

    for turn in range(max_turns):
        print(f"\n--- Turn {turn + 1}/{max_turns} ---", file=sys.stderr)

        response = backend.chat(system, messages)
        content = response["content"]

        # Print assistant text blocks
        for block in content:
            if block["type"] == "text":
                print(f"Agent: {block['text']}", file=sys.stderr)

        messages.append(backend.make_assistant_msg(content))

        # If no tool use, agent is done
        if response["stop_reason"] != "tool_use":
            print("Agent finished (no more tool calls).", file=sys.stderr)
            break

        # Execute all tool calls
        tool_results = []
        for block in content:
            if block["type"] == "tool_use":
                print(f"  Tool: {block['name']}({_summarize_input(block['input'])})", file=sys.stderr)
                result_content = executor.execute(block["name"], block["input"])
                tool_results.append(
                    backend.make_tool_result(block["id"], result_content)
                )

        # Together/OpenAI returns list of messages, Anthropic wraps in single message
        results_msg = backend.make_tool_results_msg(tool_results)
        if isinstance(results_msg, list):
            messages.extend(results_msg)
        else:
            messages.append(results_msg)

        # Check if task-specific success metric is met
        if executor.last_sim_result and executor.last_sim_result.metrics:
            metric_val = executor.last_sim_result.metrics.get(
                task.success_metric, 0
            )
            if metric_val >= task.success_threshold:
                print(f"Success! {task.success_metric}={metric_val} >= {task.success_threshold}", file=sys.stderr)
                break

    # Build result — use task-specific metric, not just script's "success" field
    last_result = executor.last_sim_result
    task_passed = False
    if last_result and last_result.metrics:
        task_passed = last_result.metrics.get(task.success_metric, 0) >= task.success_threshold
    return {
        "instance_id": task.instance_id,
        "success": task_passed,
        "turns": turn + 1,
        "total_reward": last_result.total_reward if last_result else 0.0,
        "metrics": last_result.metrics if last_result else {},
        "error": last_result.error if last_result else "No simulation was run",
        "sim_runs": executor.sim_run_count,
    }


def _summarize_input(inp: dict) -> str:
    """Summarize tool input for logging."""
    parts = []
    for k, v in inp.items():
        if k == "content":
            parts.append(f"{k}=<{len(v)} chars>")
        elif isinstance(v, str) and len(v) > 50:
            parts.append(f"{k}={v[:50]}...")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)
