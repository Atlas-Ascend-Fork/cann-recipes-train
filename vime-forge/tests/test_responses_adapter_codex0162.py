# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Responses wire translation for Codex 0.162+ request shapes.

Codex 0.162+ sends its prompt as developer messages inside ``input`` (top-level
``instructions`` is empty), exposes ``apply_patch`` only through the shell, and
announces provider-native tools the adapter must omit. Every ``custom`` tool is
served as a JSON function tool with a single ``input`` string (the upstream vime
contract); instructions are never rewritten.
"""

import asyncio
import logging

import pytest
from aiohttp import web

from vime.agent.adapters.responses import (
    ResponsesAdapter,
    _build_reply_parts,
    _responses_tools_to_chat_tools,
    _translate_input,
)
from vime.agent.model_profile import ModelProfile
from vime.agent.parsing import ParsedModelOutput

PATCH = "*** Begin Patch\n*** Update File: pydantic/_internal/_repr.py\n@@ def a():\n- pass\n+ return 1\n*** End Patch"

CODEX_TOOLS = [
    {
        "type": "function",
        "name": "exec_command",
        "description": "Runs a command in a PTY.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    },
    {
        "type": "custom",
        "name": "apply_patch",
        "description": "Use the `apply_patch` tool to edit files.",
        "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"},
    },
    {
        "type": "namespace",
        "name": "multi_agent_v1",
        "tools": [
            {
                "type": "function",
                "name": "spawn_agent",
                "description": "x",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
    },
    {"type": "web_search"},
]


def _message(role, text):
    return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}


def _codex_first_turn_body(**overrides):
    body = {
        "model": "vime-actor",
        "store": False,
        "stream": True,
        "instructions": "",
        "input": [
            _message("developer", "You are a coding agent running in the Codex CLI."),
            _message("developer", "<skills_instructions>\n## Skills\n</skills_instructions>"),
            _message("user", "<environment_context>\n  <cwd>/testbed</cwd>\n</environment_context>"),
            _message("user", "Fix the bug."),
        ],
        "tools": CODEX_TOOLS,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "reasoning": {"effort": "medium", "summary": "auto"},
        "include": [],
        "client_metadata": {},
        "prompt_cache_key": "cache-key",
    }
    body.update(overrides)
    return body


def _adapter(**profile_kwargs):
    adapter = ResponsesAdapter.__new__(ResponsesAdapter)
    adapter.model_profile = ModelProfile.from_runtime(name="qwen3.5-4b", **profile_kwargs)
    return adapter


def test_cancelled_session_drain_waits_for_handler_on_adapter_loop():
    async def run():
        caller_loop = asyncio.get_running_loop()
        handler_started = caller_loop.create_future()
        adapter = _adapter()
        adapter.closed = set()
        adapter.inflight = {}
        adapter.logger = logging.getLogger(__name__)
        sid = "session"

        async def handle_turn():
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)

        async def serve():
            stopped = asyncio.Event()
            handler = asyncio.create_task(handle_turn())
            caller_loop.call_soon_threadsafe(handler_started.set_result, (handler, stopped))
            await stopped.wait()

        adapter_thread = asyncio.create_task(asyncio.to_thread(asyncio.run, serve()))
        handler, stopped = await handler_started
        adapter.inflight[sid] = {handler}
        try:
            drain = asyncio.create_task(adapter.shutdown_session(sid, wait_timeout=0.1))
            await asyncio.sleep(0)
            assert sid in adapter.closed
            drain.cancel()
            await asyncio.sleep(0)
            drain.cancel()
            with pytest.raises(asyncio.CancelledError):
                await drain
            assert handler.done()
        finally:
            handler.get_loop().call_soon_threadsafe(stopped.set)
            await adapter_thread

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_custom_tools_become_single_input_function_tools():
    tools = _responses_tools_to_chat_tools(CODEX_TOOLS)

    by_name = {tool["function"]["name"]: tool["function"] for tool in tools}
    assert set(by_name) == {"exec_command", "apply_patch", "multi_agent_v1.spawn_agent"}
    assert by_name["apply_patch"]["parameters"] == {
        "type": "object",
        "properties": {"input": {"type": "string"}},
        "required": ["input"],
    }
    assert "Pass raw text in the input string." in by_name["apply_patch"]["description"]
    assert '"syntax": "lark"' in by_name["apply_patch"]["description"]
    assert by_name["exec_command"]["parameters"]["required"] == ["cmd"]
    assert _responses_tools_to_chat_tools(None) is None


def test_codex_developer_messages_collapse_into_one_system_message():
    messages, tools = _adapter(coalesce_system_messages=True)._translate(_codex_first_turn_body())

    assert messages[0]["role"] == "system"
    assert "You are a coding agent running in the Codex CLI." in messages[0]["content"]
    assert "<skills_instructions>" in messages[0]["content"]
    assert [m["role"] for m in messages[1:]] == ["user", "user"]
    assert messages[-1]["content"] == "Fix the bug."
    assert [tool["function"]["name"] for tool in tools] == ["exec_command", "apply_patch", "multi_agent_v1.spawn_agent"]


def test_instructions_are_passed_through_untouched():
    instructions = (
        "- Use the `apply_patch` tool to edit files (NEVER try `applypatch` or `apply-patch`, only "
        '`apply_patch`): {"command":["apply_patch","*** Begin Patch\\n*** End Patch"]}'
    )
    body = _codex_first_turn_body(instructions=instructions, input=[_message("user", "Fix the bug.")])

    messages, _ = _adapter(coalesce_system_messages=True)._translate(body)

    assert messages[0] == {"role": "system", "content": instructions}


def test_stored_responses_are_rejected():
    with pytest.raises(web.HTTPBadRequest):
        _adapter()._translate(_codex_first_turn_body(store=True))


def test_custom_tool_call_history_uses_the_input_argument():
    messages = _translate_input(
        [
            _message("user", "Fix the bug."),
            {"type": "custom_tool_call", "name": "apply_patch", "call_id": "c1", "input": PATCH},
            {"type": "custom_tool_call_output", "call_id": "c1", "output": "Done!"},
        ]
    )

    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"][0]["function"] == {"name": "apply_patch", "arguments": {"input": PATCH}}
    assert messages[2] == {"role": "tool", "content": "Done!"}


def test_model_tool_call_is_returned_as_custom_tool_call_input():
    parsed = ParsedModelOutput(reasoning="", text="", tool_uses=[{"name": "apply_patch", "input": {"input": PATCH}}])

    output, manager = _build_reply_parts(parsed, custom_tool_names={"apply_patch"})

    assert output[0]["type"] == "custom_tool_call"
    assert output[0]["name"] == "apply_patch"
    assert output[0]["input"] == PATCH
    assert manager["tool_calls"][0]["function"] == {"name": "apply_patch", "arguments": {"input": PATCH}}
