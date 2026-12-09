"""What the adapter reads of Freehand's own files: where they are, a session's usage, its settings, its history.

Everything here is read-only and tolerant: a missing or changed file means less detail in the client (no usage
display, a shorter replay), never a failed prompt. The run itself only depends on `freehand -p --json`.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from freehand_acp import events
from freehand_acp.events import AgentMessageChunk, AgentThoughtChunk, text

_SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
# Every level `--effort` takes (Freehand 0.1.4 added "none": thinking off). Which of them a model takes is decided by
# Freehand per model and service; it refuses a new session's run with one the model does not take, and says which.
EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
EFFORT_NAMES = {"none": "none (thinking off)"}
LEVELS = EFFORTS                                             # in order; "none" turns thinking off


def command() -> list[str]:
    """How to run Freehand: $FREEHAND_ACP_FREEHAND (a command line), else `freehand` on PATH or next to us."""
    configured = os.environ.get("FREEHAND_ACP_FREEHAND")
    if configured:
        return shlex.split(configured)
    found = shutil.which("freehand")
    if found:
        return [found]
    for folder in (Path(sys.argv[0]).resolve().parent, Path.home() / ".local" / "bin"):
        candidate = folder / "freehand"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return [str(candidate)]
    return ["freehand"]


def home() -> Path:
    return Path(os.environ.get("FREEHAND_HOME") or (Path.home() / ".freehand"))


def session_dir(freehand_id: str) -> Path | None:
    if not _SESSION_ID.match(freehand_id or ""):
        return None
    d = home() / "sessions" / freehand_id
    return d if d.is_dir() else None


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def defaults() -> dict[str, Any]:
    """The model and effort new sessions get from ~/.freehand/config.json (either may be absent)."""
    cfg = read_json(home() / "config.json")
    return cfg if isinstance(cfg, dict) else {}


def service(cfg: dict[str, Any]) -> str:
    """The API host new sessions talk to: the gateway's when one is set, since that is what serves them."""
    gw = cfg.get("gateway")
    base = gw.get("api_base") if isinstance(gw, dict) else None
    return (urllib.parse.urlparse(str(base or cfg.get("api_base") or "")).hostname or "").lower()


def efforts(cfg: dict[str, Any], model: str | None = None) -> list[str]:
    """The reasoning efforts Freehand offers for *model* at that service, as `--effort` does: the levels its
    `models.json` publishes, else EFFORTS. Run together: a level the model does not take fails the run."""
    cache = read_json(home() / "models.json")
    table = cache.get("efforts") if isinstance(cache, dict) else None
    host = service(cfg)
    name = str(model or cfg.get("model") or "")
    plain = name.split("@", 1)[0]
    names = dict.fromkeys((name, plain, plain.rsplit("/", 1)[-1], plain + "@default"))
    published = table.get(host) if isinstance(table, dict) and host else None
    if isinstance(published, dict):
        for known in names:
            levels = published.get(known)
            if isinstance(levels, str):
                return levels.split()
    return list(EFFORTS)


def fit_effort(effort: str | None, offered: list[str]) -> str | None:
    """*effort* when *offered* takes it, else the nearest level (a higher one on a tie), never "none" in its place."""
    if not effort or not offered or effort in offered:
        return effort
    at = LEVELS.index(effort) if effort in LEVELS else LEVELS.index("high")
    choices = [e for e in offered if e != "none"] or offered
    return min(choices, key=lambda e: (abs(LEVELS.index(e) - at), -LEVELS.index(e)))


def usage(d: Path) -> tuple[int, int, float | None] | None:
    """(context tokens, context window, cost in USD or None) of a session, when Freehand has recorded them."""
    meta = read_json(d / ".state" / "meta.json")
    cfg = read_json(d / "config.json")
    if not isinstance(meta, dict) or not isinstance(cfg, dict):
        return None
    used, size = meta.get("last_context_tokens"), cfg.get("context_window")
    if not isinstance(used, int) or not isinstance(size, int) or size <= 0:
        return None
    cost = meta.get("cost_usd")
    known = meta.get("cost_known", True) and meta.get("auth") != "chatgpt"   # a plan, not a bill
    return used, size, float(cost) if known and isinstance(cost, (int, float)) else None


def info(d: Path) -> dict[str, Any]:
    data = read_json(d / "session.json")
    return data if isinstance(data, dict) else {}


def updated_at(d: Path) -> float:
    for p in (d / ".state" / "meta.json", d / "transcript.json", d):
        try:
            return p.stat().st_mtime
        except OSError:
            continue
    return 0.0


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat().replace("+00:00", "Z")


def sessions_in(cwd: str) -> list[dict[str, Any]]:
    """Freehand's sessions whose working directory is *cwd*: id, title, updated."""
    root = home() / "sessions"
    out = []
    try:
        entries = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return []
    want = os.path.normpath(cwd)
    for d in entries:
        data = info(d)
        where = data.get("cwd")
        if isinstance(where, str) and os.path.normpath(where) == want:
            out.append({"id": d.name, "title": data.get("title"), "updated": updated_at(d)})
    return out


def first_message(d: Path) -> str | None:
    """A headless session's first message: task.md without the <context> block Freehand puts in front."""
    try:
        task = (d / "task.md").read_text(encoding="utf-8")
    except OSError:
        return None
    if task.startswith("<context>"):
        end = task.find("</context>")
        if end >= 0:
            task = task[end + len("</context>"):]
    return task.strip() or None


def replay(d: Path, first_prompt: str | None, *, terminal: bool = False) -> list[Any]:
    """The conversation so far as updates, from the session's journal."""
    out: list[Any] = []
    first = first_prompt or first_message(d)
    if first:
        out.append(events.user_text(first))
    pending: list[tuple[str, str, dict[str, Any]]] = []
    n = 0

    def unfinished() -> None:
        """Commands a turn started and never finished (it was interrupted): shown as failed where they happened."""
        while pending:
            tool_id, name, args = pending.pop(0)
            out.append(events.tool_start_update(tool_id, name, args, terminal=terminal))
            out.append(events.ToolCallProgress(tool_call_id=tool_id, status="failed"))

    try:
        lines = (d / "log" / "journal.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        kind = e.get("kind")
        if kind == "user" and not e.get("context_only"):
            unfinished()
            out.append(events.user_text(str(e.get("text") or "")))
        elif kind == "interrupt":
            unfinished()
        elif kind == "assistant" and e.get("text"):
            out.append(AgentMessageChunk(content=text(str(e["text"]))))
        elif kind == "reasoning" and e.get("text"):
            out.append(AgentThoughtChunk(content=text(str(e["text"]))))
        elif kind == "tool_call":
            n += 1
            args = e.get("args")
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except ValueError:
                args = {"command": args}
            if not isinstance(args, dict):
                args = {}
            pending.append((f"history-tool{n}", str(e.get("tool") or "bash"), args))
        elif kind == "tool_result" and pending:
            tool_id, name, args = pending.pop(0)
            output = recorded_output(d, e, str(args.get("command") or ""))
            failed = e.get("killed") or (isinstance(e.get("exit_code"), int) and e["exit_code"] != 0)
            if isinstance(e.get("exit_code"), int) and not e.get("killed"):
                output = output.rstrip("\n") + f"\n[exit {e['exit_code']}]"
            out.append(events.tool_start_update(tool_id, name, args, terminal=terminal))
            out.append(events.tool_end_update(tool_id, name, args, output, "failed" if failed else "completed",
                                              terminal=terminal))
        elif kind == "transcript_edit":
            n += 1
            out.append(events.ToolCallStart(tool_call_id=f"history-context{n}", kind="think", status="completed",
                                            title=events.context_edit_text(e)))
    unfinished()
    return out


def recorded_output(d: Path, entry: dict[str, Any], command: str) -> str:
    """A command's output as the journal keeps it: the path of a file under the session's log/outputs, which starts
    with `$ <command>`. Anything else in the field is shown as it is."""
    value = str(entry.get("output") or "")
    if not value.startswith("/") or "\n" in value:
        return value
    try:
        path = Path(value).resolve()
        if not path.is_relative_to(d.resolve()) or not path.is_file():
            return value
        content = path.read_text(encoding="utf-8", errors="replace")[:200000]
    except OSError:
        return value
    prefix = f"$ {command}\n"
    return content[len(prefix):] if command and content.startswith(prefix) else content
