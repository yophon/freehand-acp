"""The agent against the fake `freehand` (tests/fake_freehand.py), called directly without a transport."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from acp import RequestError

from freehand_acp.agent import SESSIONS_PAGE, FreehandAgent
from freehand_acp.store import SessionRecord, Store


def run(coro):
    return asyncio.run(coro)


def make(env, conn, **caps) -> FreehandAgent:
    agent = FreehandAgent(Store(env["acp_home"]))
    agent.on_connect(conn)
    session = SimpleNamespace(compaction={} if caps.get("compaction") else None,
                              notices={} if caps.get("notices") else None)
    client = SimpleNamespace(session=session, auth=SimpleNamespace(terminal=caps.get("terminal", False)),
                             field_meta={"terminal_output": True} if caps.get("terminal_output") else None)
    run(agent.initialize(protocol_version=1, client_capabilities=client))
    return agent


def calls(env) -> list[dict]:
    try:
        return [json.loads(line) for line in env["log"].read_text().splitlines()]
    except FileNotFoundError:
        return []


def prompts(env) -> list[dict]:
    return [c for c in calls(env) if "-p" in c["argv"]]


def text(t: str) -> list[dict]:
    return [{"type": "text", "text": t}]


def test_initialize_advertises_capabilities(env, conn) -> None:
    agent = FreehandAgent(Store(env["acp_home"]))
    client = SimpleNamespace(session=None, auth=SimpleNamespace(terminal=True))
    resp = run(agent.initialize(protocol_version=1, client_capabilities=client))
    caps = resp.agent_capabilities
    assert resp.protocol_version == 1 and caps.load_session
    assert caps.prompt_capabilities.image and caps.prompt_capabilities.embedded_context
    assert caps.session_capabilities.list is not None and caps.session_capabilities.resume is not None
    assert resp.auth_methods[0].type == "terminal" and resp.auth_methods[0].args == ["--login"]
    resp = run(agent.initialize(protocol_version=1, client_capabilities=None))
    assert resp.auth_methods[0].id == "freehand-login" and not hasattr(resp.auth_methods[0], "args")


def test_new_session_rejects_missing_folder(env, conn) -> None:
    agent = make(env, conn)
    with pytest.raises(RequestError):
        run(agent.new_session(cwd=str(env["work"] / "nope")))


def test_prompt_then_resume(env, conn) -> None:
    agent = make(env, conn)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]), mcp_servers=[])
        first = await agent.prompt(session_id=s.session_id, prompt=text("Say hello"))
        second = await agent.prompt(session_id=s.session_id, prompt=text("Again"))
        return s, first, second

    s, first, second = run(go())
    assert first.stop_reason == "end_turn" and second.stop_reason == "end_turn"
    p = prompts(env)
    assert p[0]["argv"][:3] == ["-p", "-", "--json"] and "--resume" not in p[0]["argv"]
    assert p[0]["task"] == "Say hello" and p[0]["cwd"] == str(env["work"])
    record = Store(env["acp_home"]).get(s.session_id)
    assert record.freehand_id and p[1]["argv"][p[1]["argv"].index("--resume") + 1] == record.freehand_id
    assert record.title == "Say hello" and record.first_prompt == "Say hello"
    kinds = conn.kinds()
    assert kinds.count("tool_call") == 2 and kinds.count("tool_call_update") == 2
    assert "session_info_update" in kinds and "usage_update" in kinds
    assert conn.message_text() == "Hello. Done.Hello. Done."
    usage = conn.of("usage_update")[-1]
    assert usage.used == 120 and usage.size == 1000 and usage.cost.amount == 0.0123


def test_model_and_effort_options(env, conn) -> None:
    agent = make(env, conn)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        ids = [o.id for o in s.config_options]
        resp = await agent.set_config_option(config_id="model", session_id=s.session_id, value="fake-model-b")
        none = await agent.set_config_option(config_id="effort", session_id=s.session_id, value="none")
        await agent.set_config_option(config_id="effort", session_id=s.session_id, value="low")
        with pytest.raises(RequestError):
            await agent.set_config_option(config_id="effort", session_id=s.session_id, value="extreme")
        await agent.prompt(session_id=s.session_id, prompt=text("hi"))
        await asyncio.sleep(0.5)                       # the background `freehand models`
        return ids, resp, none

    ids, resp, none = run(go())
    assert ids == ["model", "effort"]
    effort = next(o for o in none.config_options if o.id == "effort")
    assert effort.current_value == "none" and "none" in [x.value for x in effort.options]
    assert next(o for o in resp.config_options if o.id == "model").current_value == "fake-model-b"
    argv = prompts(env)[0]["argv"]
    assert argv[argv.index("--model") + 1] == "fake-model-b" and argv[argv.index("--effort") + 1] == "low"
    assert any(c["argv"] == ["models"] for c in calls(env))


def test_cancel_interrupts_the_run(env, conn) -> None:
    agent = make(env, conn)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        task = asyncio.create_task(agent.prompt(session_id=s.session_id, prompt=text("SLOW please")))
        for _ in range(100):
            await asyncio.sleep(0.05)
            if "tool_call" in conn.kinds():
                break
        started = time.monotonic()
        await agent.cancel(session_id=s.session_id)
        resp = await task
        return resp, time.monotonic() - started

    resp, took = run(go())
    assert resp.stop_reason == "cancelled" and took < 10
    assert conn.of("tool_call_update")[-1].status == "failed"


def test_errors(env, conn) -> None:
    agent = make(env, conn)

    async def go(message):
        s = await agent.new_session(cwd=str(env["work"]))
        return await agent.prompt(session_id=s.session_id, prompt=text(message))

    with pytest.raises(RequestError) as e:
        run(go("FAIL now"))
    assert "boom" in str(e.value)
    with pytest.raises(RequestError) as e:
        run(go("NOAUTH"))
    assert e.value.code == -32000
    with pytest.raises(RequestError) as e:
        run(go("CRASH"))
    assert "code 3" in str(e.value) and "fake crash" in str(e.value)
    assert run(go("MAXTURNS")).stop_reason == "max_turn_requests"


@pytest.mark.parametrize("form", ["BUSYTRACE", "BUSYRESULT"])
def test_a_session_another_freehand_is_running(env, conn, form) -> None:
    agent = make(env, conn)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        await agent.prompt(session_id=s.session_id, prompt=text("hello"))
        with pytest.raises(RequestError) as e:
            await agent.prompt(session_id=s.session_id, prompt=text(f"{form} again"))
        return s.session_id, e.value

    sid, error = run(go())
    assert error.code == -32000 and str(error).startswith("Session is running in another Freehand process")
    assert "Traceback" not in str(error) and error.data == {"sessionId": sid}


def test_notes_for_untrusted_folder_and_mcp(env, conn) -> None:
    agent = make(env, conn, notices=True)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]), mcp_servers=[{"name": "x"}])
        await agent.prompt(session_id=s.session_id, prompt=text("UNTRUSTED"))

    run(go())
    titles = [n.title for n in conn.of("notice")]
    assert "MCP servers from the editor are not passed to Freehand" in titles
    assert "Project instructions not loaded" in titles


def test_list_and_load(env, conn) -> None:
    agent = make(env, conn)
    replayed = type(conn)()
    other = make(env, replayed)                      # a second connection, as after restarting the editor

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        await agent.prompt(session_id=s.session_id, prompt=text("First question EDIT"))
        await agent.prompt(session_id=s.session_id, prompt=text("Second"))
        listed = await agent.list_sessions(cwd=str(env["work"]))
        await other.load_session(cwd=str(env["work"]), session_id=s.session_id)
        return s, listed

    s, listed = run(go())
    assert [x.session_id for x in listed.sessions] == [s.session_id]
    assert listed.sessions[0].title == "First question EDIT"
    users = [u.content.text for u in replayed.of("user_message_chunk")]
    assert users == ["First question EDIT", "Second"]
    assert replayed.of("tool_call")[0].title == "echo hi"
    shown = replayed.of("tool_call_update")[0].content[-1].content.text
    assert "hi" in shown and "outputs" not in shown and "$ echo hi" not in shown
    assert any("edited its own context" in u.title for u in replayed.of("tool_call"))
    assert "usage_update" in replayed.kinds()


def test_load_session_started_in_freehand(env, conn) -> None:
    """A Freehand session that the adapter never saw is listed under its own ID and can be loaded."""
    d = env["fh_home"] / "sessions" / "20261204-101010-abcdef"
    (d / "log").mkdir(parents=True)
    (d / "session.json").write_text(json.dumps({"id": d.name, "cwd": str(env["work"])}))
    (d / "task.md").write_text("<context>\nx\n</context>\n\nFix the build\n")
    (d / "log" / "journal.jsonl").write_text(json.dumps({"kind": "assistant", "text": "Fixed."}) + "\n")
    agent = make(env, conn)
    listed = run(agent.list_sessions(cwd=str(env["work"])))
    assert [(x.session_id, x.title) for x in listed.sessions] == [(d.name, "Fix the build")]
    run(agent.load_session(cwd=str(env["work"]), session_id=d.name))
    assert conn.of("user_message_chunk")[0].content.text == "Fix the build"
    assert conn.message_text() == "Fixed."
    run(agent.prompt(session_id=d.name, prompt=text("More")))
    argv = prompts(env)[0]["argv"]
    assert argv[argv.index("--resume") + 1] == d.name


def test_session_list_is_paged(env, conn) -> None:
    store = Store(env["acp_home"])
    for i in range(51):
        sid = f"acp-page{i:02d}"
        d = env["fh_home"] / "sessions" / sid
        d.mkdir(parents=True)
        store.save(SessionRecord(id=sid, cwd=str(env["work"]), client_cwd=str(env["work"]), freehand_id=sid))
    agent = make(env, conn)
    first = run(agent.list_sessions(cwd=str(env["work"])))
    assert len(first.sessions) == SESSIONS_PAGE and first.next_cursor == str(SESSIONS_PAGE)
    second = run(agent.list_sessions(cwd=str(env["work"]), cursor=first.next_cursor))
    assert len(second.sessions) == 1 and second.next_cursor is None
    with pytest.raises(RequestError):
        run(agent.list_sessions(cwd=str(env["work"]), cursor="not-a-cursor"))


def test_unknown_session(env, conn) -> None:
    agent = make(env, conn)
    with pytest.raises(RequestError):
        run(agent.prompt(session_id="acp-missing", prompt=text("hi")))
    with pytest.raises(RequestError):
        run(agent.load_session(cwd=str(env["work"]), session_id="../etc"))


def test_attachments_go_to_the_adapter_home(env, conn) -> None:
    agent = make(env, conn)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        import base64
        await agent.prompt(session_id=s.session_id, prompt=[
            {"type": "text", "text": "Look"},
            {"type": "image", "data": base64.b64encode(b"img").decode(), "mime_type": "image/png"}])
        return s

    s = run(go())
    saved = Path(env["acp_home"]) / "attachments" / s.session_id / "attachment-1.png"
    assert saved.read_bytes() == b"img" and str(saved) in prompts(env)[0]["task"]


def test_replay_puts_an_interrupted_command_in_its_turn(env, conn) -> None:
    agent = make(env, conn)
    replayed = type(conn)()
    other = make(env, replayed)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        await agent.prompt(session_id=s.session_id, prompt=text("First"))
        task = asyncio.create_task(agent.prompt(session_id=s.session_id, prompt=text("SLOW one")))
        for _ in range(100):
            await asyncio.sleep(0.05)
            if conn.of("tool_call") and conn.of("tool_call")[-1].title == "sleep 30":
                break
        await agent.cancel(session_id=s.session_id)
        assert (await task).stop_reason == "cancelled"
        await agent.prompt(session_id=s.session_id, prompt=text("Third"))
        await other.load_session(cwd=str(env["work"]), session_id=s.session_id)

    run(go())
    order = [(u.session_update, getattr(u, "title", None) or getattr(getattr(u, "content", None), "text", None))
             for _, u in replayed.updates if u.session_update in ("user_message_chunk", "tool_call")]
    assert order == [("user_message_chunk", "First"), ("tool_call", "echo hi"),
                     ("user_message_chunk", "SLOW one"), ("tool_call", "sleep 30"),
                     ("user_message_chunk", "Third"), ("tool_call", "echo hi")]


def test_protocol_errors(env, conn) -> None:
    fresh = FreehandAgent(Store(env["acp_home"]))
    with pytest.raises(RequestError) as e:
        run(fresh.new_session(cwd=str(env["work"])))
    assert e.value.code == -32600
    agent = make(env, conn)
    with pytest.raises(RequestError) as e:
        run(agent.prompt(session_id="acp-nope", prompt=text("hi")))
    assert e.value.code == -32002 and e.value.data == {"sessionId": "acp-nope"}
    with pytest.raises(RequestError) as e:
        run(agent.list_sessions(cwd=str(env["work"]), cursor="never-issued"))
    assert e.value.code == -32602


def test_usage_is_sent_only_when_it_changes(env, conn) -> None:
    agent = make(env, conn)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        await agent.prompt(session_id=s.session_id, prompt=text("hi"))

    run(go())
    usages = [(u.used, u.size) for u in conn.of("usage_update")]
    assert usages == [(120, 1000)]


def test_a_closed_session_needs_loading_again(env, conn) -> None:
    agent = make(env, conn)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        await agent.prompt(session_id=s.session_id, prompt=text("hi"))
        await agent.close_session(session_id=s.session_id)
        with pytest.raises(RequestError) as e:
            await agent.prompt(session_id=s.session_id, prompt=text("again"))
        assert e.value.code == -32002
        await agent.load_session(cwd=str(env["work"]), session_id=s.session_id)
        return await agent.prompt(session_id=s.session_id, prompt=text("again"))

    assert run(go()).stop_reason == "end_turn"


def test_terminal_output_for_clients_that_render_it(env, conn) -> None:
    agent = make(env, conn, terminal_output=True)
    replayed = type(conn)()
    other = make(env, replayed, terminal_output=True)

    async def go():
        s = await agent.new_session(cwd=str(env["work"]))
        await agent.prompt(session_id=s.session_id, prompt=text("hi"))
        await other.load_session(cwd=str(env["work"]), session_id=s.session_id)

    run(go())
    for c in (conn, replayed):
        end = c.of("tool_call_update")[0].model_dump(by_alias=True, exclude_none=True)
        assert end["content"][0]["type"] == "terminal"
        assert end["_meta"]["terminal_output"]["data"] == "hi\n"
        assert end["_meta"]["terminal_exit"]["exit_code"] == 0
