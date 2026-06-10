"""
devenv/agents/llm.py

Model backend for the development environment, with an AI-FIRST policy:

  1. Try the real AI agent backend (Anthropic API) first.
  2. If it is unavailable, ACTIVELY ASK the operator whether to fall back to the
     offline deterministic stub - never silently downgrade.
  3. Whichever backend is selected exposes a clear `.label` and `.is_stub` flag
     so the build output always states what produced each artifact.

The agent passes its loaded system prompt + a JSON payload to `generate(...)`.
The AI backend uses the system prompt verbatim; the deterministic stub ignores
the prompt text and dispatches on skill name to return reviewed, fixed artifacts
so the pipeline is runnable and reproducible offline.
"""

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parent.parent / "_artifacts"


def _strip_fence(t: str) -> str:
    return re.sub(r"^```(\w+)?|```$", "", t.strip(), flags=re.MULTILINE).strip()


# author_artifact embeds full source files as JSON string values; give it
# significantly more tokens. plan and review are short structured responses.
_MAX_TOKENS = {
    "author_artifact": 16384,
    "plan_build":      1024,
    "review_artifact": 1024,
}
_DEFAULT_MAX_TOKENS = 4096


def _parse_response(text: str, skill_name: str) -> dict:
    """
    Robustly extract JSON from a model response.

    Handles three cases:
      1. Clean JSON (possibly wrapped in a markdown fence) — normal path.
      2. Truncated JSON from a max_tokens cut-off: for author_artifact the
         critical field is 'content' (the source file); we recover it from
         the raw text rather than failing.
      3. Model returned prose with embedded JSON — scan for the first '{'.
    """
    clean = _strip_fence(text)

    # --- Normal path ---
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        pass

    # --- Find the opening brace if the model added prose before the JSON ---
    brace = clean.find("{")
    if brace > 0:
        try:
            return json.loads(clean[brace:])
        except json.JSONDecodeError:
            pass

    # --- Truncation recovery for author_artifact ---
    # The model returned {"path": "...", "content": "<source...  (cut off)
    # We extract path and content via regex rather than the JSON parser.
    if skill_name == "author_artifact":
        path_m  = re.search(r'"path"\s*:\s*"([^"]+)"', clean)
        # content value: everything after the opening quote up to EOF
        # (the closing quote/brace was truncated)
        cont_m  = re.search(r'"content"\s*:\s*"(.*)', clean, re.DOTALL)
        if path_m and cont_m:
            raw_content = cont_m.group(1)
            # Unescape JSON string escapes that were already emitted
            try:
                content = bytes(raw_content, "utf-8").decode("unicode_escape")
            except Exception:
                content = raw_content
            print(f"  [warn] JSON was truncated; recovered {len(content)} chars of content "
                  f"(increase max_tokens if this happens often)", flush=True)
            return {"path": path_m.group(1), "content": content}

    # --- Nothing worked: raise with the raw text for diagnosis ---
    preview = text[:300].replace("\n", "\\n")
    raise ValueError(
        f"Could not parse JSON from model response for skill '{skill_name}'.\n"
        f"stop_reason={None}  preview: {preview!r}\n"
        f"Tip: if this is author_artifact, the response may still be truncated; "
        f"consider splitting the artifact or raising _MAX_TOKENS."
    )


# ---------------------------------------------------------------------------
# AI backend (preferred)
# ---------------------------------------------------------------------------
class AnthropicBackend:
    is_stub = False

    def __init__(self, model="claude-opus-4-7"):
        from anthropic import Anthropic  # raises if package missing
        self.client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.model = model
        self.label = f"AI MODEL ({model})"

    def generate(self, system_prompt: str, payload: dict, skill_name: str = None) -> dict:
        max_tokens = _MAX_TOKENS.get(skill_name, _DEFAULT_MAX_TOKENS)
        resp = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system_prompt,
            messages=[{"role": "user", "content": json.dumps(payload)}],
        )
        raw = resp.content[0].text
        # Warn if the model hit the token limit (likely truncation)
        if resp.stop_reason == "max_tokens":
            print(f"  [warn] model hit max_tokens ({max_tokens}) for skill "
                  f"'{skill_name}' — attempting truncation recovery.", flush=True)
        return _parse_response(raw, skill_name)


# ---------------------------------------------------------------------------
# Deterministic offline stub (fallback, only after the operator agrees)
# ---------------------------------------------------------------------------
class StubBackend:
    is_stub = True
    label = "OFFLINE STUB (deterministic, not a live model)"

    def generate(self, system_prompt: str, payload: dict, skill_name: str = None) -> dict:
        if skill_name == "plan_build":
            return self._plan(payload)
        if skill_name == "author_artifact":
            return self._author(payload)
        if skill_name == "review_artifact":
            return self._review(payload)
        raise ValueError(f"stub has no behavior for skill '{skill_name}'")

    def _plan(self, payload):
        return {"steps": [
            {"agent": "DataAgent", "artifact": "synth_data.py", "target_path": "c2_detector/synth_data.py"},
            {"agent": "ScaffoldAgent", "artifact": "__init__.py", "target_path": "c2_detector/__init__.py"},
            {"agent": "RuleAgent", "artifact": "heuristics.py", "target_path": "c2_detector/heuristics.py"},
            {"agent": "MLAgent", "artifact": "ml_model.py", "target_path": "c2_detector/ml_model.py"},
            {"agent": "IntegratorAgent", "artifact": "engine.py", "target_path": "c2_detector/engine.py"},
            {"agent": "TestAgent", "artifact": "test_engine.py", "target_path": "c2_detector/test_engine.py"},
        ]}

    def _author(self, payload):
        artifact = payload["artifact"]
        content = (ARTIFACTS / artifact).read_text()
        return {"path": payload["target_path"], "content": content}

    def _review(self, payload):
        content, artifact = payload["content"], payload["artifact"]
        issues = []
        for banned in ("socket.connect", "scapy", ".sendto(", "raw_socket", "pcap"):
            if banned in content:
                issues.append(f"{artifact}: runtime networking '{banned}' violates defensive-only posture.")
        if artifact == "engine.py":
            if "explanation" not in content:
                issues.append("engine.py: predictions must return an explanation object.")
            if "hard_high" not in content and "hard_rule_fired" not in content:
                issues.append("engine.py: hard known-bad heuristic not wired into fusion.")
        if artifact == "ml_model.py" and "predict_proba" not in content:
            issues.append("ml_model.py: classifier must emit calibrated probabilities.")
        return {"approve": len(issues) == 0, "issues": issues}


# ---------------------------------------------------------------------------
# AI-first selection with active asking
# ---------------------------------------------------------------------------
def _ai_unavailable_reason():
    if importlib.util.find_spec("anthropic") is None:
        return "the 'anthropic' package is not installed"
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return "ANTHROPIC_API_KEY is not set"
    return None


def select_backend(assume_stub=False, ai_only=False):
    """AI-first. Returns a backend or exits if no acceptable option is chosen."""
    reason = _ai_unavailable_reason()
    if reason is None:
        try:
            backend = AnthropicBackend()
            print(f"[backend] AI agent backend selected: {backend.label}")
            return backend
        except Exception as e:  # construction/auth failure
            reason = f"AI backend initialization failed ({e})"

    print(f"[backend] AI agent backend unavailable: {reason}.")
    if ai_only:
        print("[backend] --ai-only set; refusing to fall back. Aborting.")
        sys.exit(2)
    if assume_stub:
        print("[backend] --assume-stub set; using the offline deterministic stub.")
        return StubBackend()

    # Actively ask the operator.
    try:
        ans = input(
            "[backend] Fall back to the OFFLINE DETERMINISTIC STUB? "
            "Output will NOT be generated by a live AI model. [y/N]: "
        ).strip().lower()
    except EOFError:
        ans = "n"
    if ans in ("y", "yes"):
        print("[backend] Operator approved offline stub.")
        return StubBackend()

    print("[backend] No AI backend and stub declined. Aborting.")
    sys.exit(2)
