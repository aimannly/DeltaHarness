"""Two-session driver for Benchmark Scenario D (cross-session handoff).

Run as a subprocess by ``compare_harnesses.run_harness`` so the benchmark
exercises the real DeltaHarness session lifecycle:

1. Phase 1: create session 1, process the first prompt, then call
   ``process_handoff`` (which uses ``worker_free`` and overwrites
   ``AGENTS_CHECKPOINT.md``), close the session.
2. Phase 2: create a brand-new session in the same workspace/ledger so the
   checkpoint is loaded in Turn 1, process the follow-up prompt, close.

Prompts are passed through environment variables to avoid shell quoting
issues; output is scrubbed by the benchmark runner before persisting artifacts.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from delta_harness.cli import HarnessSession  # noqa: E402
from delta_harness.config import load_config  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    values: dict[str, str] = {}
    index = 0
    while index + 1 < len(args):
        key = args[index]
        if key.startswith("--"):
            values[key[2:].replace("-", "_")] = args[index + 1]
            index += 2
        else:
            index += 1
    config_path = Path(values.get("config", "harness.config.json")).resolve()
    workspace = Path(values.get("workspace", ".")).resolve()
    model = values.get("model") or None
    prompt1 = os.environ.get("DELTA_BENCH_PROMPT1", "")
    prompt2 = os.environ.get("DELTA_BENCH_PROMPT2", "")
    if not prompt1.strip() or not prompt2.strip():
        print("ERROR: scenario D prompts are missing", file=sys.stderr)
        return 2
    cfg = load_config(config_path)
    session1 = HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=workspace,
        model_override=model,
        interactive=False,
        stream=False,
        session_id="S-bench-d-phase1",
    )
    try:
        session1.process_message(prompt1)
        if session1.last_turn_failed:
            return 1
        print(session1.process_handoff())
    finally:
        session1.close()
    session2 = HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=workspace,
        model_override=model,
        interactive=False,
        stream=False,
        session_id="S-bench-d-phase2",
    )
    try:
        response = session2.process_message(prompt2)
        print(response)
        return 1 if session2.last_turn_failed else 0
    finally:
        session2.close()


if __name__ == "__main__":
    raise SystemExit(main())
