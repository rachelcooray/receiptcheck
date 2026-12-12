"""Load agent trajectories into one simple shape.

A Trace is an ordered list of Steps plus the agent's final message.
Each Step is one tool call with its arguments and the output the tool returned.

Supported inputs:
  * OpenAI-style chat messages (assistant `tool_calls` + `role: tool` results)
  * the native ReceiptCheck format: {"steps": [{"tool", "args", "output"}], "final": "..."}
  * smolagents-style memory steps: [{"tool_calls": [...], "observations": "..."}]
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Step:
    index: int
    tool: str
    args: dict[str, Any]
    output: str

    @property
    def target(self) -> str:
        """The main thing the tool acted on (path, url, query), if any."""
        for key in ("path", "file_path", "path_or_url", "source", "url", "target",
                    "filename", "zip_path", "query", "command"):
            if key in self.args and self.args[key]:
                return str(self.args[key])
        if len(self.args) == 1:
            return str(next(iter(self.args.values())))
        return ""


@dataclass
class Trace:
    steps: list[Step] = field(default_factory=list)
    final: str = ""
    assistant_text: list[str] = field(default_factory=list)

    def written_files(self) -> dict[str, str]:
        """Content of every write_file-like call, keyed by path (last write wins)."""
        out: dict[str, str] = {}
        for s in self.steps:
            if s.tool in WRITE_TOOLS:
                content = s.args.get("content") or s.args.get("text") or s.args.get("data") or ""
                if not isinstance(content, str):
                    content = json.dumps(content)
                out[s.target] = content
        return out


WRITE_TOOLS = {"write_file", "save_file", "create_file", "write", "save_pdf", "write_to_file"}


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
            return val if isinstance(val, dict) else {"input": val}
        except json.JSONDecodeError:
            return {"input": raw}
    return {}


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        parts = []
        for p in content:
            if isinstance(p, dict):
                parts.append(str(p.get("text", "")))
            else:
                parts.append(str(p))
        return "\n".join(parts)
    return json.dumps(content)


def from_openai(messages: list[dict]) -> Trace:
    trace = Trace()
    pending: dict[str, Step] = {}
    order: list[Step] = []
    last_assistant = ""
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            text = _content_to_text(msg.get("content"))
            if text:
                trace.assistant_text.append(text)
                last_assistant = text
            for call in msg.get("tool_calls") or []:
                fn = call.get("function", call)
                step = Step(len(order), fn.get("name", "?"), _parse_args(fn.get("arguments")), "")
                pending[call.get("id", str(len(order)))] = step
                order.append(step)
        elif role == "tool":
            cid = msg.get("tool_call_id")
            step = pending.get(cid) if cid else None
            if step is None:  # fall back to the earliest step still missing an output
                step = next((s for s in order if not s.output), None)
            if step is not None:
                step.output = _content_to_text(msg.get("content"))
    trace.steps = order
    trace.final = last_assistant
    return trace


def from_native(data: dict) -> Trace:
    steps = [Step(i, s.get("tool", "?"), _parse_args(s.get("args", {})), _content_to_text(s.get("output")))
             for i, s in enumerate(data.get("steps", []))]
    return Trace(steps=steps, final=_content_to_text(data.get("final", "")),
                 assistant_text=[_content_to_text(t) for t in data.get("assistant_text", [])])


def from_smolagents(data: list[dict]) -> Trace:
    trace = Trace()
    for item in data:
        calls = item.get("tool_calls") or []
        obs = _content_to_text(item.get("observations"))
        for call in calls:
            fn = call.get("function", call)
            name = fn.get("name", "?")
            args = _parse_args(fn.get("arguments"))
            if name == "final_answer":
                trace.final = _content_to_text(args.get("answer", args.get("input", "")))
                continue
            trace.steps.append(Step(len(trace.steps), name, args, obs if len(calls) == 1 else ""))
        if item.get("model_output"):
            trace.assistant_text.append(_content_to_text(item["model_output"]))
    return trace


def load(data: Any) -> Trace:
    """Detect the format and return a Trace."""
    if isinstance(data, str):
        data = json.loads(data)
    if isinstance(data, dict):
        if "steps" in data:
            return from_native(data)
        if "messages" in data:
            return from_openai(data["messages"])
    if isinstance(data, list) and data and isinstance(data[0], dict):
        if "role" in data[0]:
            return from_openai(data)
        if "tool_calls" in data[0] or "observations" in data[0]:
            return from_smolagents(data)
    raise ValueError("Unrecognised trajectory format: expected OpenAI messages, "
                     "{'steps': [...], 'final': ...}, or smolagents steps.")
