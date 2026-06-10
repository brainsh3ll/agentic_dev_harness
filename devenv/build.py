"""
orchestrator: devenv/build.py

Drives the development environment against a spec to GENERATE the capability,
AI-first.

Flow:
  0. SELECT BACKEND - try the AI agent backend; if unavailable, actively ask
                      before falling back to the offline deterministic stub.
                      The selected backend is announced loudly and tagged on
                      every step so the output is unambiguous.
  1. PLAN           - PlannerAgent decomposes the spec into a build graph.
  2. AUTHOR         - independent components authored IN PARALLEL (each via its
                      own real MCP connection); dependent artifacts after.
  3. REVIEW         - every artifact passes a critical-review gate.
  4. TEST           - the generated suite runs through the real MCP run_tests tool.

Run:
    python -m devenv.build                 # AI-first; asks before using the stub
    python -m devenv.build --assume-stub   # non-interactive; use stub directly
    python -m devenv.build --ai-only       # fail if no AI backend (no fallback)
"""
import dotenv
dotenv.load_dotenv()

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from devenv.agents.agents import (  # noqa: E402
    AuthorAgent, PlannerAgent, ReviewAgent, TestRunnerAgent,
)
from devenv.agents.llm import select_backend  # noqa: E402
from devenv.mcp.client import client_factory  # noqa: E402

SPEC = ROOT / "spec" / "build_spec.json"
WORKSPACE = ROOT / "workspace"
PARALLEL_FIRST = {"synth_data.py", "heuristics.py", "ml_model.py"}


def _banner(backend):
    bar = "=" * 70
    print(bar)
    if backend.is_stub:
        print("  BACKEND: " + backend.label)
        print("  >> OUTPUT IS NOT FROM A LIVE AI MODEL. Deterministic stub in use. <<")
    else:
        print("  BACKEND: " + backend.label + "  (live AI agents)")
    print(bar)


def build(spec, backend, mcp_factory):
    t0 = time.time()
    tag = "[STUB]" if backend.is_stub else "[AI]"
    _banner(backend)

    planner = PlannerAgent(backend)
    reviewer = ReviewAgent(backend)
    print(f"  {planner.loaded()}")
    print(f"  {reviewer.loaded()}")
    # Show the author skill load once (authors are created per-step).
    print(f"  {AuthorAgent(backend, mcp_factory).loaded()}\n")

    log = {"backend": backend.label, "is_stub": backend.is_stub,
           "plan": [], "authored": [], "reviews": [], "tests": None}

    steps = planner.run(spec)
    log["plan"] = steps
    print(f"PLAN {tag}:")
    for s in steps:
        print(f"  {s['agent']:<16} -> {s['target_path']}")

    parallel_steps = [s for s in steps if s["artifact"] in PARALLEL_FIRST]
    serial_steps = [s for s in steps if s["artifact"] not in PARALLEL_FIRST]
    authored = {}

    print(f"\nAUTHOR (parallel) {tag}:")
    with ThreadPoolExecutor(max_workers=max(1, len(parallel_steps))) as pool:
        futs = {pool.submit(AuthorAgent(backend, mcp_factory).run, s, spec): s["artifact"]
                for s in parallel_steps}
        for fut in as_completed(futs):
            a = fut.result()
            authored[a["artifact"]] = a
            print(f"  authored {a['artifact']:<16} ({a['agent']}) {tag}")

    print(f"\nAUTHOR (serial / dependent) {tag}:")
    for s in serial_steps:
        a = AuthorAgent(backend, mcp_factory).run(s, spec)
        authored[a["artifact"]] = a
        print(f"  authored {a['artifact']:<16} ({a['agent']}) {tag}")

    log["authored"] = [{"artifact": k, "path": v["path"]} for k, v in authored.items()]

    print(f"\nREVIEW {tag}:")
    all_ok = True
    for art, a in authored.items():
        r = reviewer.run(a)
        log["reviews"].append(r)
        status = "APPROVE" if r["approve"] else "REJECT"
        print(f"  {status:<8} {art}" + ("" if r["approve"] else f"  -> {r['issues']}"))
        all_ok = all_ok and r["approve"]
    if not all_ok:
        log["tests"] = {"skipped": "review gate failed"}
        print("\nReview gate FAILED - build halted before tests.")
        return log, time.time() - t0

    print(f"\nTEST {tag} (via real MCP run_tests tool):")
    tests = TestRunnerAgent(mcp_factory).run()
    log["tests"] = tests
    print("  " + (tests.get("stdout", "").strip() or tests.get("stderr", "").strip()).replace("\n", "\n  "))

    elapsed = time.time() - t0
    verdict = "BUILD PASSED" if tests.get("returncode") == 0 else "BUILD FAILED (tests)"
    print(f"\n{verdict}  ({elapsed:.1f}s)  backend={backend.label}")
    print(f"capability -> workspace/c2_detector/")
    return log, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assume-stub", action="store_true", help="use offline stub without asking")
    ap.add_argument("--ai-only", action="store_true", help="fail if no AI backend; never fall back")
    args = ap.parse_args()

    backend = select_backend(assume_stub=args.assume_stub, ai_only=args.ai_only)
    mcp_factory = client_factory(WORKSPACE)
    spec = json.loads(SPEC.read_text())
    log, _ = build(spec, backend, mcp_factory)

    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "build_log.json").write_text(json.dumps(log, indent=2, default=str))


if __name__ == "__main__":
    main()
