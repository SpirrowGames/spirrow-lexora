"""Stand-in for ``codex exec`` that speaks the S0 relay envelope.

Invoked as ``python fake_codex_relay_cli.py <scenario> <codex argv...>``.
It reads the prompt, takes the nonce from the relay instructions, counts
the ``[tool_result`` sections already in the history, and answers:

* ``relay:<N>``   -- a ``tool_call`` envelope (read_file, grep, list in
                     turn) until N results are in the history, then a
                     ``final`` envelope carrying an ObjectionReport-shaped
                     text. Every turn also records the prompt it received
                     in ``$CODEX_HOME/prompts.jsonl`` (for redaction checks).
* ``relay_prose`` -- answers prose, not an envelope.
* ``relay_bad_tool`` -- asks for ``write_file``.
* ``relay_stall`` -- one event, then stays alive and silent.
* ``relay_repeat`` -- the same event forever.
* ``relay_slow``  -- new reasoning events every 0.2s for ~2.5s, then final.
* ``relay_bwrap_fail`` -- a sandbox that fails to start: a ``bwrap:`` line
                     on stderr, exit 1, no event (the process existed).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()


def main() -> int:
    scenario = sys.argv[1]
    argv = sys.argv[2:]
    if scenario == "relay_bwrap_fail":
        sys.stdin.read()
        print("bwrap: setting up uid map: Permission denied", file=sys.stderr)
        return 1
    last_message = argv[argv.index("--output-last-message") + 1] if "--output-last-message" in argv else None
    prompt = sys.stdin.read()
    home = Path(os.environ["CODEX_HOME"])
    with (home / "prompts.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(prompt) + "\n")
    m = re.search(r'"nonce":"([^"]+)"', prompt)
    nonce = m.group(1) if m else "missing"
    emit({"type": "thread.started", "thread_id": "t1"})
    emit({"type": "turn.started"})
    if scenario == "relay_stall":
        time.sleep(3600)
        return 0
    if scenario == "relay_repeat":
        while True:
            emit({"type": "item.updated", "item": {"type": "reasoning", "text": "same"}})
            time.sleep(0.1)
    if scenario == "relay_slow":
        for i in range(12):
            time.sleep(0.2)
            emit({"type": "item.updated", "item": {"type": "reasoning", "text": f"step {i}"}})
    done = prompt.count("[tool_result")
    tools = [("read_file", {"path": "fixtures/a.txt"}), ("grep", {"pattern": "TODO"}), ("list", {"path": "fixtures"})]
    if scenario == "relay_prose":
        text = "I think this PR is fine."
    elif scenario == "relay_bad_tool":
        text = json.dumps({"lexora_envelope": "v1", "nonce": nonce, "kind": "tool_call", "name": "write_file", "input": {"path": "x"}})
    else:
        n = int(scenario.split(":")[1]) if scenario.startswith("relay:") else 0
        if done < n:
            name, inp = tools[done % 3]
            text = json.dumps({"lexora_envelope": "v1", "nonce": nonce, "kind": "tool_call", "name": name, "input": inp})
        else:
            report = json.dumps({"verdict": "go", "objections": [], "tool_results_seen": done})
            text = json.dumps({"lexora_envelope": "v1", "nonce": nonce, "kind": "final", "text": report})
    emit({"type": "item.completed", "item": {"id": "i1", "type": "agent_message", "text": text}})
    emit({"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5}})
    if last_message:
        Path(last_message).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
