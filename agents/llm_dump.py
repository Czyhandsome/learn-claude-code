"""
llm_dump.py - httputil.DumpRequest/DumpResponse for LLM calls.

Dumps every LLM request/response to .dumps/ for debugging and analysis.
Each conversation (process run) gets a timestamped directory; each API call
gets a human-readable + raw JSON dump file.

    dumper = Dumper()
    dumper.next_turn()
    dumper.dump(kwargs, response, latency)

Files land in:
    .dumps/YYYYMMDD_HHMMSS/t01_c01.dump
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

DUMP_ROOT = Path(".dumps")
MAX_CONTENT_DISPLAY = 500


def _format_content_block(block, prefix: str) -> list[str]:
    """Format a single content block (Pydantic object or dict)."""
    btype = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)

    if btype == "text":
        text = block.get("text") if isinstance(block, dict) else block.text
        lines = []
        for line in text.splitlines():
            lines.append(f"{prefix}  {line}")
        return [f"{prefix}  [text]"] + lines

    if btype == "tool_use":
        name = block.get("name") if isinstance(block, dict) else block.name
        bid = block.get("id") if isinstance(block, dict) else block.id
        inp = block.get("input") if isinstance(block, dict) else block.input
        inp_str = json.dumps(inp, ensure_ascii=False) if inp else "{}"
        if len(inp_str) > MAX_CONTENT_DISPLAY:
            inp_str = inp_str[:MAX_CONTENT_DISPLAY] + f"... ({len(inp_str) - MAX_CONTENT_DISPLAY} more chars)"
        return [f"{prefix}  [tool_use] {name} ({bid})", f"{prefix}    {inp_str}"]

    if btype == "tool_result":
        tid = block.get("tool_use_id") if isinstance(block, dict) else getattr(block, "tool_use_id", "?")
        content = block.get("content") if isinstance(block, dict) else getattr(block, "content", "")
        if isinstance(content, list):
            content = "\n".join(
                b.get("text", "") if isinstance(b, dict) else getattr(b, "text", "")
                for b in content
            )
        content = str(content)
        if len(content) > MAX_CONTENT_DISPLAY:
            content = content[:MAX_CONTENT_DISPLAY] + f"\n{prefix}    ... ({len(content) - MAX_CONTENT_DISPLAY} more chars)"
        lines = [f"{prefix}  [tool_result] ({tid})"]
        for line in content.splitlines():
            lines.append(f"{prefix}    {line}")
        return lines

    return [f"{prefix}  [{btype}]"]


def _format_message(msg: dict, prefix: str) -> list[str]:
    """Format a single message with role and content blocks."""
    role = msg.get("role", "?")
    content = msg.get("content", "")

    if isinstance(content, str):
        lines = [f"{prefix} [{role}] {content}"]
        return lines

    lines = [f"{prefix} [{role}]"]
    if isinstance(content, list):
        for block in content:
            lines.extend(_format_content_block(block, prefix))
    return lines


def dump_request(kwargs: dict) -> str:
    """Format request kwargs with >> prefix."""
    lines = []
    p = ">>"

    lines.append(f"{p} MODEL {kwargs.get('model', '?')}")
    lines.append(f"{p} MAX_TOKENS {kwargs.get('max_tokens', '?')}")

    system = kwargs.get("system", "")
    if system:
        if len(system) > MAX_CONTENT_DISPLAY:
            system = system[:MAX_CONTENT_DISPLAY] + f"... ({len(system) - MAX_CONTENT_DISPLAY} more chars)"
        lines.append(f"{p} SYSTEM {system}")

    tools = kwargs.get("tools", [])
    if tools:
        names = []
        for t in tools:
            name = t.get("name") if isinstance(t, dict) else getattr(t, "name", "?")
            names.append(name)
        lines.append(f"{p} TOOLS [{', '.join(names)}]")

    lines.append(f"{p}")

    for msg in kwargs.get("messages", []):
        lines.extend(_format_message(msg, p))
        lines.append(f"{p}")

    return "\n".join(lines)


def dump_response(response, latency: float) -> str:
    """Format response with << prefix."""
    lines = []
    p = "<<"

    lines.append(f"{p} STOP {response.stop_reason}")
    usage = response.usage
    lines.append(f"{p} USAGE in={usage.input_tokens} out={usage.output_tokens}")
    lines.append(f"{p} LATENCY {latency:.3f}s")
    lines.append(f"{p}")

    for block in response.content:
        lines.extend(_format_content_block(block, p))

    return "\n".join(lines)


def _serialize_for_json(obj):
    """Serialize a mix of Pydantic objects and dicts for raw JSON."""
    if isinstance(obj, dict):
        return {k: _serialize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_for_json(item) for item in obj]
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


class Dumper:
    """Manages a conversation dump directory with turn/call counters."""

    def __init__(self, root: Path | str = DUMP_ROOT):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._dir = Path(root) / ts
        self._dir.mkdir(parents=True, exist_ok=True)
        self._turn = 0
        self._call = 0

    def next_turn(self):
        """Advance to the next turn, reset call counter."""
        self._turn += 1
        self._call = 0

    def dump(self, kwargs: dict, response, latency: float):
        """Write a tXX_cXX.dump file. Never raises."""
        try:
            self._call += 1
            tag = f"t{self._turn:02d}_c{self._call:02d}"
            ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")

            req_section = dump_request(kwargs)
            resp_section = dump_response(response, latency)

            sep = "=" * 80
            thin = "-" * 80

            raw = json.dumps({
                "request": _serialize_for_json(kwargs),
                "response": response.model_dump(),
                "latency": round(latency, 3),
            }, ensure_ascii=False, indent=2, default=str)

            content = "\n".join([
                sep,
                f"{tag} | {ts}",
                sep,
                "",
                req_section,
                "",
                thin,
                "",
                resp_section,
                "",
                sep,
                "RAW",
                sep,
                raw,
                "",
            ])

            (self._dir / f"{tag}.dump").write_text(content)
        except Exception:
            pass  # never crash the agent
