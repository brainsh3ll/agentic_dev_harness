# GenAI as a Development Environment — POC

The subject of this POC is the **agentic development environment**: builder
agents, loadable skills, real MCP tools, and an eval gate that is *tasked on a
spec* and **generates a software capability** as its output.

The generated capability is a **defensive multi-model C2 detector** that fuses a
heuristic rule layer with a calibrated scikit-learn classifier. It scores
pre-extracted connection FEATURES and **never generates, emulates, replays, or
evades traffic**. The review skill hard-rejects any generated code containing
networking or traffic-generation primitives. All data is synthetic.

## AI-first, with active asking
The environment tries the **live AI agent backend first** (Anthropic API). If it
is unavailable it **actively asks** before falling back to the offline
deterministic stub, and every line of output is tagged so it is always clear
whether a live model `[AI]` or the offline stub `[STUB]` produced each artifact.

    python -m devenv.build                 # AI-first; asks before using the stub
    python -m devenv.build --assume-stub   # non-interactive; use stub directly
    python -m devenv.build --ai-only       # fail if no AI backend (no fallback)

To use live AI agents:  `pip install -r requirements.txt` and set
`ANTHROPIC_API_KEY` (requires network access).

## Run (in order)
1. Build the capability:  `python -m devenv.build`
2. Evaluate it:           `python -m eval.harness`

## Skills are loaded into agent system prompts
Each builder agent loads a versioned skill file from `devenv/skills/*.skill.md`
into its system prompt on construction. The build output logs each load, e.g.
`PlannerAgent loaded skill 'plan_build' v1.1.0`.

## Real MCP (not a mock)
The build toolchain (`write_file`, `read_file`, `run_tests`) is exposed by a
**real MCP server** (`devenv/mcp/workspace_server.py`) running as its own OS
process. The **real MCP client** (`devenv/mcp/client.py`) spawns it and talks
the MCP **stdio JSON-RPC** protocol (`initialize` -> `tools/list` -> `tools/call`).
Parallel builder agents each open an isolated MCP connection (own server
process), so concurrency is thread-safe.

The client is structured so the official `mcp` SDK / third-party MCP servers drop
in unchanged (see comments in client.py); the stdio JSON-RPC transport here is
the same wire protocol and runs without the SDK installed.

## Layout
    spec/build_spec.json        TASK: the capability to build
    devenv/                     THE DEVELOPMENT ENVIRONMENT
      skills/*.skill.md           versioned skills loaded into agent system prompts
      skills/loader.py            skill loader
      agents/agents.py            Planner / Author / Review / TestRunner agents
      agents/llm.py               AI-first backend selection + active asking + labels
      mcp/workspace_server.py     REAL MCP server (stdio JSON-RPC)
      mcp/client.py               REAL MCP client (spawns server, speaks protocol)
      build.py                    orchestrator: plan -> parallel author -> review -> test
      _artifacts/                 reviewed source the offline stub emits
    workspace/c2_detector/      GENERATED capability (the output)
    eval/harness.py             independent ML quality grading + CI gate
    reports/                    build_log.json (records backend + is_stub), eval_metrics.json

## Requirements
    numpy, scikit-learn          (capability + eval)
    anthropic                    (live AI backend; optional, needs network)
    mcp                          (optional: official SDK path; stdio JSON-RPC works without it)
