# Robo-SWE-Bench

A SWE-bench-style benchmark for robotics repositories, with simulation-in-the-loop verification.

## Overview

Robo-SWE-Bench evaluates coding agents on their ability to resolve real issues from robotics repositories. Unlike traditional SWE-bench which relies on unit tests, this benchmark uses **simulation execution** as the primary verification signal — allowing agents to observe sim results and iteratively fix code.

## Architecture

```
┌─────────────────────────────────────┐
│  Agent (LLM)                        │
│  - Reads issue + repo context       │
│  - Generates/edits code             │
│  - Observes sim results             │
│  - Decides next action              │
└──────────┬──────────▲───────────────┘
           │          │
      code edit    feedback (logs, metrics, frames)
           │          │
┌──────────▼──────────┴───────────────┐
│  Sandbox (Docker container per task)│
│  - Repo snapshot + dependencies     │
│  - MuJoCo/PyBullet/Isaac installed  │
│  - Headless rendering               │
│  - Returns metrics + rendered frames│
└─────────────────────────────────────┘
```

## Verification Cascade

Each candidate patch is verified through multiple levels:

1. **Static analysis** — linting, type checks (instant)
2. **Unit tests** — standard test suite (seconds)
3. **LLM-as-static-simulator** — cheap proxy for sim execution (fast)
4. **Simulation execution** — ground truth verification (slow but accurate)

## Project Structure

```
robo-swe-bench/
├── agent/           # Agent loop and tool definitions
├── benchmark/       # Task instances and evaluation harness
├── sandbox/         # Docker environment and sim runner
├── scripts/         # Data collection and task curation
└── configs/         # Model and environment configs
```

## Getting Started

TODO

## Related Work

- [SWE-bench](https://www.swebench.com/) — Software engineering benchmark for LLM agents
- [RoboCritics](https://arxiv.org/html/2603.06842v1) — Expert-informed critics for robot code verification
- [LLM-Driven Corrective Robot Code Generation](https://arxiv.org/abs/2512.02002) — Static text-based simulation for verification
- [OpenHands](https://github.com/All-Hands-AI/OpenHands) — Open-source coding agent platform
