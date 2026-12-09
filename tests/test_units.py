from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from freehand_acp import events, freehand, paths
from freehand_acp.events import Translator
from freehand_acp.prompt import build_prompt


# ---- paths ------------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("value, expected", [
    ("/home/me/app", "/home/me/app"),
    ("file:///home/me/app/main.py", "/home/me/app/main.py"),
    ("file:///home/me/my%20app", "/home/me/my app"),
    ("file://wsl.localhost/Ubuntu/home/me/app", "/home/me/app"),
    ("\\\\wsl.localhost\\Ubuntu\\home\\me\\app", "/home/me/app"),
    ("\\\\wsl$\\Ubuntu-24.04\\home\\me", "/home/me"),
    ("https://example.com/x", "https://example.com/x"),
])
def test_paths(value: str, expected: str) -> None:
    assert paths.to_local_path(value) == expected


@pytest.mark.parametrize("value, expected", [
    ("D:\\work\\app", "/mnt/d/work/app"),
    ("C:/Users/me/x.py", "/mnt/c/Users/me/x.py"),
    ("file:///D:/work/app", "/mnt/d/work/app"),
    ("D:\\", "/mnt/d"),
])
def test_windows_paths_without_wslpath(value: str, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths.shutil, "which", lambda name: None)
    assert paths.to_local_path(value) == expected


# ---- prompt ------------------------------------------------------------------------------------------------------ #
def test_prompt_text_mentions_and_files(tmp_path: Path) -> None:
    blocks = [
        {"type": "text", "text": "Explain"},
        {"type": "resource_link", "uri": "file:///home/me/app/main.py", "name": "main.py"},
        {"type": "text", "text": "and fix it."},
        {"type": "resource", "resource": {"uri": "file:///home/me/app/notes.md", "text": "a ``` fence"}},
    ]
    out = build_prompt(blocks, tmp_path)
    assert out.startswith("Explain @/home/me/app/main.py and fix it.")
    assert '<file path="/home/me/app/notes.md">\n````\na ``` fence\n````\n</file>' in out


def test_prompt_image_is_saved(tmp_path: Path) -> None:
    data = base64.b64encode(b"\x89PNG fake").decode()
    out = build_prompt([{"type": "text", "text": "What is this?"},
                        {"type": "image", "data": data, "mime_type": "image/png"}], tmp_path / "att")
    saved = tmp_path / "att" / "attachment-1.png"
    assert saved.read_bytes() == b"\x89PNG fake"
    assert f"[Image attached by the person: {saved}]" in out


def test_prompt_bad_image(tmp_path: Path) -> None:
    out = build_prompt([{"type": "image", "data": "%%%", "mime_type": "image/png"}], tmp_path)
    assert "could not be read" in out


# ---- efforts ----------------------------------------------------------------------------------------------------- #
def test_efforts_follow_the_model_and_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FREEHAND_HOME", str(tmp_path))
    (tmp_path / "models.json").write_text(json.dumps({"efforts": {
        "api.example": {"m1": "low high", "m2": "none medium"},
    }}))
    cfg = {"api_base": "https://api.example/v1"}
    assert freehand.efforts(cfg, "m1") == ["low", "high"]
    assert freehand.efforts(cfg, "m2") == ["none", "medium"]
    assert freehand.efforts(cfg, "m3") == list(freehand.EFFORTS)
    assert freehand.fit_effort("low", ["none", "medium"]) == "medium"
    assert freehand.fit_effort("none", ["low", "high"]) == "low"
    assert freehand.fit_effort("max", ["medium", "xhigh"]) == "xhigh"


# ---- events ------------------------------------------------------------------------------------------------------ #
def test_tool_status() -> None:
    assert events.tool_status("ok\n[exit 0, 0.1s]") == "completed"
    assert events.tool_status("nope\n[exit 127, 0.2s]") == "failed"
    assert events.tool_status("progress 30/300\n[killed after 60s timeout]") == "failed"
    assert events.tool_status("no trailer") == "completed"


def test_clip_keeps_the_end() -> None:
    out = events.clip("a" * 100 + "END", limit=50)
    assert out.endswith("END") and "characters not shown" in out


def test_fence_outgrows_backticks() -> None:
    assert events.fenced("x ```` y").startswith("`````\n")


def test_translator_run() -> None:
    t = Translator("r1", compaction=False)
    out = []
    for e in [{"type": "session", "schema": 1, "id": "s", "path": "/p"},
              {"type": "text", "delta": ""},
              {"type": "text", "delta": "Hi"},
              {"type": "reasoning", "delta": "hmm"},
              {"type": "tool_start", "name": "bash", "args": {"command": "ls -la", "description": "List files"}},
              {"type": "tool_end", "name": "bash", "result": "a\n[exit 0, 0.0s]"},
              {"type": "context_edit", "before": 10, "after": 4, "tokens_before": 5000, "tokens_after_est": 900}]:
        out += t.translate(e)
    kinds = [u.session_update for u in out]
    assert kinds == ["agent_message_chunk", "agent_thought_chunk", "tool_call", "tool_call_update", "tool_call"]
    start, end, note = out[2], out[3], out[4]
    assert start.title == "ls -la" and start.kind == "execute" and start.status == "in_progress"
    assert start.content[0].content.text == "List files"
    assert end.tool_call_id == start.tool_call_id and end.status == "completed"
    assert end.content[0].content.text == "List files"
    assert "```console\na\n[exit 0, 0.0s]\n```" in end.content[1].content.text
    assert note.kind == "think" and "~5.0K → ~900 tokens" in note.title and "10 → 4 items" in note.title


def test_translator_terminal_extension() -> None:
    t = Translator("r1", compaction=False, terminal=True)
    [start] = t.translate({"type": "tool_start", "name": "bash", "args": {"command": "false", "description": "Fail"}})
    [end] = t.translate({"type": "tool_end", "name": "bash", "result": "oops\n[exit 1, 0.0s]"})
    started = start.model_dump(by_alias=True, exclude_none=True)
    assert started["title"] == "false"
    assert started["content"] == [{"type": "terminal", "terminalId": start.tool_call_id}]
    assert started["_meta"] == {"terminal_info": {"terminal_id": start.tool_call_id}}
    meta = end.model_dump(by_alias=True, exclude_none=True)["_meta"]
    assert meta["terminal_output"] == {"terminal_id": start.tool_call_id, "data": "oops\n"}
    assert meta["terminal_exit"] == {"terminal_id": start.tool_call_id, "exit_code": 1, "signal": None}
    assert end.status == "failed"


def test_split_exit() -> None:
    assert events.split_exit("a\nb\n[exit 0, 1.2s]\n") == ("a\nb\n", 0)
    assert events.split_exit("progress\n[killed after 60s timeout]") == ("progress\n[killed after 60s timeout]", None)


def test_translator_compaction_capable_client() -> None:
    t = Translator("r1", compaction=True)
    [update] = t.translate({"type": "context_edit", "before": 3, "after": 2})
    assert update.session_update == "compaction_update" and update.status == "completed"


def test_result_closes_open_tools() -> None:
    t = Translator("r1", compaction=False)
    t.translate({"type": "tool_start", "name": "bash", "args": {"command": "sleep 9"}})
    [closed] = t.translate({"type": "result", "status": "error", "summary": "x"})
    assert closed.status == "failed" and t.result["status"] == "error"


def test_newer_schema_is_noted() -> None:
    t = Translator("r1", compaction=False)
    t.translate({"type": "session", "schema": 2})
    assert t.notes and "schema 2" in t.notes[0]
