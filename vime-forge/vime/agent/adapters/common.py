"""Shared adapter primitives for token-capturing agent rollouts.

A protocol adapter (Anthropic / OpenAI) subclasses BaseAdapter and fills in the
wire-specific hooks (_register_routes, _session_id, _translate, _build_reply,
_respond, and optionally _preprocess_body) plus a few class attributes (logger,
log_prefix, max_token_keys, stop_keys). The session lifecycle, per-sid turn cap,
inflight-task bookkeeping and the one-turn _run_turn pipeline are inherited.

flatten_content, tool_call_dict and manager_finish_reason cover the parts both
protocols handle identically.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import logging
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from typing import Any

import aiohttp
from aiohttp import web

from vime.agent.model_profile import ModelProfile
from vime.agent.parsing import parse_model_output
from vime.agent.trajectory import REPLAY_FIELDS, TrajectoryManager, TurnRecord
from vime.observability.trace_utils import (
    TraceHandle,
    bind_trace_carrier,
    build_vllm_meta_trace_attrs,
    trace_event,
    trace_span,
)
from vime.rollout.vllm_rollout import _inference_generate_meta_info, _inference_generate_tokens_and_logprobs
from vime.utils.score_centering import _score_centering_metadata, score_centering_request
from vime.utils.types import Sample

__all__ = ["ProvidedTurn", "TurnRecord"]


@asynccontextmanager
async def close_session_on_cancel(adapter: BaseAdapter, sid: str):
    """Stop admitting turns and cancel active requests before sandbox teardown."""
    try:
        yield
    except asyncio.CancelledError:
        await adapter.shutdown_session(sid, wait_timeout=0)
        raise


@dataclasses.dataclass
class PromptPrefix:
    messages: list[dict]
    tools: list[dict] | None
    turn: TurnRecord


@dataclasses.dataclass
class Session:
    """Per-sid adapter state: sampling defaults and context budget.

    Trajectory state lives in the shared TrajectoryManager (BaseAdapter.manager),
    not here.
    """

    sampling_defaults: dict = dataclasses.field(default_factory=dict)
    # Context budget used both to reject an overlong incoming prompt and to
    # report any final trajectory tokens clipped during Sample construction.
    max_context_tokens: int = 0
    main_agent_identity: str | None = None
    apply_chat_template_kwargs: dict = dataclasses.field(default_factory=dict)
    prompt_prefixes: list[PromptPrefix] = dataclasses.field(default_factory=list)
    trace: TraceHandle | None = None


@dataclasses.dataclass
class Reply:
    """Output of an adapter's _build_reply, consumed by _run_turn.

    manager_message and finish_reason feed record_turn and the debug callback;
    wire is opaque to the pipeline and only the adapter's own _respond reads it.
    """

    manager_message: dict
    finish_reason: str
    wire: Any


@dataclasses.dataclass
class ProvidedTurn:
    """A turn whose provider already produced protocol-native reply data."""

    turn: TurnRecord
    reply: Reply
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


def _render_token_ids(
    messages: list[dict],
    tokenizer,
    *,
    tools: list[dict] | None,
    add_generation_prompt: bool = True,
    chat_template_kwargs: dict[str, Any] | None = None,
    apply_chat_template_kwargs: dict | None = None,
) -> list[int]:
    """Render a chat-message list to token ids with the served chat template."""
    kwargs = {**(chat_template_kwargs or {}), **(apply_chat_template_kwargs or {})}
    reserved = {"tools", "tokenize", "add_generation_prompt"}.intersection(kwargs)
    if reserved:
        raise ValueError(f"chat_template_kwargs cannot override adapter-controlled arguments: {sorted(reserved)}")
    enc = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    ids = enc["input_ids"] if hasattr(enc, "__getitem__") and "input_ids" in enc else enc
    return list(ids)


def _session_prompt_ids(messages, tokenizer, *, tools, session: Session) -> list[int]:
    """Extend a replayed assistant message using its original model tokens.

    Wire clients can omit reasoning and reformat tool arguments. Match the
    complete message history and tool schema first, then use the template only
    for the new suffix. A changed/compacted history remains a separate branch.
    The end-of-message special token is the splice boundary; if the template
    cannot prove that boundary, leave its normal rendering intact.
    """
    kwargs = session.apply_chat_template_kwargs
    rendered = _render_token_ids(messages, tokenizer, tools=tools, apply_chat_template_kwargs=kwargs)
    special_ids = set(getattr(tokenizer, "all_special_ids", ()))
    for prefix in sorted(session.prompt_prefixes, key=lambda p: len(p.messages), reverse=True):
        turn = prefix.turn
        depth = len(prefix.messages)
        if (
            prefix.tools != tools
            or depth >= len(messages)
            or prefix.messages != messages[:depth]
            or turn.finish_reason != "stop"
            or not turn.output_ids
            or turn.output_ids[-1] not in special_ids
        ):
            continue
        # Two branches may have identical visible replies but different hidden
        # reasoning. Without a unique token history, do not guess which one the
        # client echoed.
        if any(
            other.messages == prefix.messages
            and other.tools == tools
            and (other.turn.prompt_ids != turn.prompt_ids or other.turn.output_ids != turn.output_ids)
            for other in session.prompt_prefixes
        ):
            continue
        anchor = _render_token_ids(
            messages[:depth], tokenizer, tools=tools, add_generation_prompt=False, apply_chat_template_kwargs=kwargs
        )
        if rendered[: len(anchor)] != anchor:
            continue
        end = next((i for i in range(len(anchor) - 1, -1, -1) if anchor[i] == turn.output_ids[-1]), None)
        if end is None or tokenizer.decode(anchor[end + 1:], skip_special_tokens=False).strip():
            continue
        return turn.prompt_ids + turn.output_ids + rendered[end + 1:]
    return rendered


def flatten_content(c: Any) -> str:
    """Flatten a wire content value into a chat-template string.

    Handles both Anthropic and OpenAI block shapes. A non-list value (str /
    dict / other) is returned via str() unchanged.
    """
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if not isinstance(c, list):
        return str(c)
    parts: list[str] = []
    for b in c:
        if isinstance(b, str):
            parts.append(b)
            continue
        if not isinstance(b, dict):
            parts.append(str(b))
            continue
        t = b.get("type")
        if t in {"text", "input_text", "output_text"}:
            parts.append(b.get("text", ""))
        elif t == "tool_result":
            parts.append(flatten_content(b.get("content")))
        elif t in {"image", "image_url", "input_image"}:
            parts.append("[image omitted]")
        elif "content" in b:
            parts.append(flatten_content(b.get("content")))
        elif "text" in b:
            parts.append(str(b.get("text") or ""))
    return "\n".join(p for p in parts if p)


def tool_call_dict(name: str, arguments: dict | None) -> dict:
    """Canonical OpenAI-shape tool call stored on manager_message.

    arguments stays a dict (not a JSON string): the chat template needs a
    mapping, and the trajectory manager matches history by dict equality, so a
    sampled leaf and its replayed echo compare equal regardless of key order.
    The wire-only tool-call id is dropped for the same reason.
    """
    return {"type": "function", "function": {"name": name, "arguments": arguments or {}}}


def manager_finish_reason(tool_uses: list[dict], raw_finish: str) -> str:
    """Finish reason stored on the manager turn: tool_calls if the turn called a
    tool, else the raw vllm finish."""
    return "tool_calls" if tool_uses else (raw_finish or "stop")


class BaseAdapter:
    """Base HTTP adapter: session lifecycle plus the shared one-turn pipeline.

    See the module docstring for the class attributes and hooks a subclass must
    supply; everything else is inherited.
    """

    logger: logging.Logger = logging.getLogger(__name__)
    log_prefix: str = "adapter"
    # body keys that cap max_new_tokens and carry stop sequences, in priority order
    max_token_keys: tuple[str, ...] = ()
    stop_keys: tuple[str, ...] = ()
    stream_heartbeat_interval_sec: float = 15.0
    manager: Any

    def __init__(
        self,
        *,
        tokenizer,
        vllm_url,
        tool_parser=None,
        reasoning_parser=None,
        model_profile: ModelProfile | None = None,
        max_turns_per_sid: int | None = None,
        fork_threshold_tokens: int | None = None,
        debug_callback: Callable[..., None] | None = None,
        turn_provider: Callable[..., Any] | None = None,
        rollout_args: Any = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.rollout_args = rollout_args
        self.vllm_url = vllm_url.rstrip("/") if isinstance(vllm_url, str) else vllm_url
        self.model_profile = model_profile or ModelProfile.from_runtime(
            tool_parser=tool_parser,
            reasoning_parser=reasoning_parser,
        )
        self.tool_parser = self.model_profile.tool_parser
        self.reasoning_parser = self.model_profile.reasoning_parser
        self.turn_provider = turn_provider
        self.store: dict[str, Any] = {}
        self.inflight: dict[str, set[asyncio.Task]] = {}
        self.closed: set[str] = set()
        self.app = web.Application(client_max_size=64 * 1024 * 1024)

        # one manager shared across all sids; per-sid trees live inside it.
        # fork_threshold_tokens left None means the manager uses its own default.
        mgr_kwargs: dict[str, Any] = {}
        if fork_threshold_tokens is not None:
            mgr_kwargs["fork_threshold_tokens"] = fork_threshold_tokens
        mgr_kwargs["require_routed_experts"] = bool(getattr(rollout_args, "use_rollout_routing_replay", False))
        self.manager = TrajectoryManager(**mgr_kwargs)

        self.debug_callback: Callable[..., None] | None = debug_callback
        # per-sid turn cap: return 429 to kill the run once exceeded
        self.max_turns_per_sid: int | None = max_turns_per_sid
        self._sid_turn_count: dict[str, int] = {}

        self.app.router.add_get("/healthz", _health)
        self.app.router.add_get("/v1/models", _health)
        self._register_routes(self.app)

    # -- wire hooks (subclass overrides) -------------------------------------

    def _register_routes(self, app: web.Application) -> None:
        """Register the protocol's POST route(s) and bind self._run_turn."""
        raise NotImplementedError

    def _session_id(self, request: web.Request, body: dict) -> str:
        raise NotImplementedError

    def _preprocess_body(self, body: dict) -> None:
        """Mutate the parsed body in place before sid resolution (default no-op)."""

    def _agent_identity(self, body: dict) -> str | None:
        """Optional request fingerprint used only to infer role metadata."""
        return None

    def _observe_request(self, sid: str, body: dict) -> dict[str, Any]:
        """Observe an admitted request; only Responses tracks adoption."""
        return {}

    def _on_turn_recorded(
        self,
        sid: str,
        turn_index: int,
        body: dict,
        turn: TurnRecord,
        request_metadata: dict[str, Any],
    ) -> None:
        """Observe a completion after it has been recorded in the trajectory."""

    def _clear_turn_dispositions(self, sid: str) -> None:
        """Discard protocol state when a session is dropped."""

    def _translate(self, body: dict) -> tuple[list[dict], list[dict] | None]:
        """Return (chat_messages, tools_schema) from the wire body."""
        raise NotImplementedError

    def _build_reply(
        self,
        parsed,
        raw_finish: str,
        translated: list[dict],
        tools_schema: list[dict] | None,
        body: dict,
    ) -> Reply:
        """Pack parsed model output into a Reply using the original request."""
        raise NotImplementedError

    async def _respond(
        self,
        request: web.Request,
        body: dict,
        reply: Reply,
        in_tok: int,
        out_tok: int,
        stream: bool,
    ) -> web.StreamResponse:
        raise NotImplementedError

    async def _prepare_stream_response(
        self,
        request: web.Request,
        body: dict,
        in_tok: int,
    ) -> web.StreamResponse | None:
        """Return an early stream response when the protocol supports keepalive."""
        return None

    async def _write_stream_heartbeat(self, response: web.StreamResponse) -> None:
        """Write one keepalive event to an early stream."""

    async def _fail_stream_response(self, response: web.StreamResponse) -> None:
        """Report failure after response headers have already been sent."""
        raise NotImplementedError

    async def _finish_stream_response(
        self,
        response: web.StreamResponse,
        body: dict,
        reply: Reply,
        in_tok: int,
        out_tok: int,
    ) -> None:
        raise NotImplementedError

    async def _await_with_stream_heartbeat(
        self,
        awaitable: Awaitable[TurnRecord | ProvidedTurn],
        response: web.StreamResponse | None,
        *,
        session_id: str | None = None,
    ) -> TurnRecord | ProvidedTurn:
        """Await generation, writing keepalives while an early stream is open."""
        if response is None:
            return await awaitable

        started_at = time.monotonic()
        heartbeat_count = 0
        generation_task = asyncio.ensure_future(awaitable)
        try:
            while True:
                done, _ = await asyncio.wait(
                    {generation_task},
                    timeout=self.stream_heartbeat_interval_sec,
                )
                if generation_task in done:
                    result = await generation_task
                    if heartbeat_count:
                        self.logger.info(
                            "[%s] sid=%s generation completed after %.1fs, heartbeats=%d",
                            self.log_prefix,
                            session_id or "-",
                            time.monotonic() - started_at,
                            heartbeat_count,
                        )
                    return result
                await self._write_stream_heartbeat(response)
                heartbeat_count += 1
        except BaseException as exc:
            self.logger.warning(
                "[%s] sid=%s generation interrupted after %.1fs, heartbeats=%d, error=%s",
                self.log_prefix,
                session_id or "-",
                time.monotonic() - started_at,
                heartbeat_count,
                type(exc).__name__,
            )
            if not generation_task.done():
                generation_task.cancel()
            await asyncio.gather(generation_task, return_exceptions=True)
            raise

    @staticmethod
    def _finalize_turn_dispositions(sid: str, *, trace: TraceHandle | None = None) -> None:
        """Resolve pending protocol decisions before exporting samples."""

    # -- session lifecycle ---------------------------------------------------

    def open_session(
        self,
        sid: str,
        *,
        sampling_defaults: dict | None = None,
        max_context_tokens: int = 0,
        apply_chat_template_kwargs: dict | None = None,
        trace: TraceHandle | None = None,
    ) -> None:
        """Register a fresh per-sid Session; sids must be unique."""
        if sid in self.store:
            raise ValueError(f"session_id {sid!r} already exists; sids must be unique per agent run")
        self.store[sid] = Session(
            sampling_defaults=dict(sampling_defaults or {}),
            max_context_tokens=int(max_context_tokens or 0),
            apply_chat_template_kwargs=dict(apply_chat_template_kwargs or {}),
            trace=trace,
        )

    async def shutdown_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        """Mark a sid closed and drain its in-flight turn tasks."""
        self.closed.add(sid)
        tasks = [t for t in self.inflight.pop(sid, ()) if not t.done()]
        if not tasks:
            return

        async def _drain() -> None:
            _, pending = await asyncio.wait(tasks, timeout=wait_timeout)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

        loop = tasks[0].get_loop()
        cancellation = None
        try:
            drain = asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_drain(), loop))
            # Rollout abort waits for this caller before tearing down the sandbox.
            # Keep the drain alive until it has joined the handlers on their loop.
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError as exc:
                    cancellation = exc
            drain.result()
        except Exception:
            self.logger.exception("[%s] sid=%s shutdown drain failed", self.log_prefix, sid)
        if cancellation is not None:
            raise cancellation

    async def finish_session(
        self,
        sid: str,
        *,
        base_sample,
        reward: float = 0.0,
        extra_metadata: dict | None = None,
        wait_timeout: float = 5.0,
    ) -> list:
        """Drain a session's trajectory into fully-formed Sample objects.

        Waits out in-flight requests for the sid, linearises the per-sid tree,
        then decodes each sample's trained tail into .response (the manager is
        tokenizer-free, so the adapter that owns the tokenizer fills this in).
        Idempotent: a second call for an already-popped sid returns [].
        """
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        session = self.store.pop(sid, None)
        max_sample_tokens = int(getattr(session, "max_context_tokens", 0) or 0) if session is not None else 0
        trace = (
            bind_trace_carrier(session.trace.carrier)
            if session is not None and session.trace is not None
            else None
        )
        self._finalize_turn_dispositions(sid, trace=trace)
        samples = self.manager.get_trajectory(
            sid,
            base_sample=base_sample,
            reward=reward,
            extra_metadata=extra_metadata,
            max_sample_tokens=max_sample_tokens,
            trace=trace,
        )
        for s in samples:
            rlen = int(s.response_length or 0)
            s.response = (
                self.tokenizer.decode(s.tokens[-rlen:], skip_special_tokens=False) if rlen and s.tokens else ""
            )
        return samples

    async def drop_session(self, sid: str, *, wait_timeout: float = 5.0) -> None:
        await self.shutdown_session(sid, wait_timeout=wait_timeout)
        self.store.pop(sid, None)
        self.manager.drop_session(sid)
        self._clear_turn_dispositions(sid)

    # -- shared request pipeline ---------------------------------------------

    def _check_turn_cap(self, sid: str) -> web.Response | None:
        """Enforce max_turns_per_sid, returning a 429 response once exceeded.

        Increments the per-sid counter as a side effect when under the cap.
        """
        cap = self.max_turns_per_sid
        if cap is None:
            return None
        prior = self._sid_turn_count.get(sid, 0)
        if prior >= cap:
            self.logger.warning("[%s] sid=%s exceeded max_turns_per_sid=%d; killing run", self.log_prefix, sid, cap)
            return web.json_response(
                {
                    "error": {
                        "type": "rate_limit_error",
                        "message": (f"adapter: sid {sid!r} exceeded max_turns_per_sid={cap}; killing run"),
                    }
                },
                status=429,
            )
        self._sid_turn_count[sid] = prior + 1
        return None

    def _run_debug_callback(self, sid, translated, tools_schema, manager_message, turn) -> None:
        """Run the optional debug-only data dump callback; unset in production."""
        callback = self.debug_callback
        if callback is None:
            return
        try:
            callback(sid, translated, tools_schema, manager_message, turn)
        except Exception:
            self.logger.exception("debug_callback failed (sid=%s)", sid)

    async def _run_turn(self, request: web.Request) -> web.StreamResponse:
        """One full agent turn: translate -> vllm -> parse -> append -> respond.

        The wire-specific steps are delegated to the subclass hooks; the rest
        (sid resolution, closed/cap guards, inflight tracking, record_turn) is
        shared across protocols.
        """
        body = await request.json()
        self._preprocess_body(body)
        sid = self._session_id(request, body)
        session = self.store.get(sid)
        trace = getattr(session, "trace", None)
        with trace_span(trace, "agent_model_turn", record_error=False) if trace else nullcontext():
            return await self._handle_turn(request, body, sid)

    async def _handle_turn(self, request: web.Request, body: dict, sid: str) -> web.StreamResponse:
        if sid in self.closed:  # session drained; refuse stragglers
            self.logger.debug("[%s] sid=%s request after session closed", self.log_prefix, sid)
            return web.Response(status=503, text="session closed")
        capped = self._check_turn_cap(sid)
        if capped is not None:
            return capped

        tok = self.tokenizer
        s = self.store.setdefault(sid, Session())
        s.apply_chat_template_kwargs = {**self.model_profile.chat_template_kwargs, **s.apply_chat_template_kwargs}
        agent_identity = self._agent_identity(body)
        agent_role = None
        if agent_identity:
            # The first observed fingerprint is assumed to be the main agent.
            # These labels are diagnostic; they do not control rewards or loss.
            if s.main_agent_identity is None:
                s.main_agent_identity = agent_identity
            agent_role = "main" if agent_identity == s.main_agent_identity else "subagent"
        task = asyncio.current_task()
        self.inflight.setdefault(sid, set()).add(task)
        t0 = time.monotonic()
        prepared_stream = None
        try:
            target = bind_trace_carrier(s.trace.carrier) if s.trace else None
            with trace_span(target, "agent_tokenize", record_error=False) if target else nullcontext():
                translated, tools_schema = self._translate(body)
                prompt_ids = _session_prompt_ids(
                    translated,
                    tok,
                    tools=tools_schema,
                    session=s,
                )

            context_limit = int(s.max_context_tokens or 0)
            # vLLM handles exhausted context with an empty length-limited turn.
            if self.turn_provider is not None and context_limit > 0 and len(prompt_ids) >= context_limit:
                self.logger.warning(
                    "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
                    self.log_prefix,
                    sid,
                    len(prompt_ids),
                    context_limit,
                )
                return web.json_response(
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": (
                                "Prompt is too long: "
                                f"{len(prompt_ids)} tokens exceeds the {context_limit}-token context limit"
                            ),
                        },
                    },
                    status=400,
                )
            request_metadata = self._observe_request(sid, body)
            stream = body.get("stream") is True or "text/event-stream" in request.headers.get("Accept", "")
            prepared_stream = await self._prepare_stream_response(request, body, len(prompt_ids)) if stream else None

            turn_metadata: dict[str, Any] = {}
            if self.turn_provider is None:
                generated: TurnRecord | ProvidedTurn = await self._await_with_stream_heartbeat(
                    call_vllm_generate(prompt_ids, s, body, adapter=self, session_id=sid),
                    prepared_stream,
                    session_id=sid,
                )
            else:
                provider_body = body
                if context_limit > 0 and self.max_token_keys:
                    remaining_context = context_limit - len(prompt_ids)
                    provider_body = dict(body)
                    max_token_key = self.max_token_keys[0]
                    requested = int(body.get(max_token_key, remaining_context))
                    provider_body[max_token_key] = min(requested, remaining_context)
                generated = await self._await_with_stream_heartbeat(
                    self.turn_provider(
                        prompt_ids=prompt_ids,
                        session=s,
                        body=provider_body,
                        adapter=self,
                        session_id=sid,
                        translated=translated,
                        tools_schema=tools_schema,
                    ),
                    prepared_stream,
                    session_id=sid,
                )

            if isinstance(generated, ProvidedTurn):
                turn = generated.turn
                reply = generated.reply
                turn_metadata = generated.metadata
            else:
                turn = generated
                raw_output = tok.decode(turn.output_ids, skip_special_tokens=False) if turn.output_ids else ""
                parsed = parse_model_output(
                    raw_output,
                    tokenizer=tok,
                    tools_schema=tools_schema,
                    tool_parser_name=self.tool_parser,
                    reasoning_parser_name=self.reasoning_parser,
                )
                reply = self._build_reply(parsed, turn.finish_reason, translated, tools_schema, body)
                turn = dataclasses.replace(turn, ill_formed=parsed.ill_formed)

            turn_metadata = {**turn_metadata, **request_metadata}
            if agent_role is not None:
                turn_metadata = {**turn_metadata, "agent_role": agent_role}

            in_tok, out_tok = len(prompt_ids), len(turn.output_ids)
            # Flush the response before recording the trajectory: a client that
            # disconnected during generation makes _respond raise here, and we
            # must not record a turn the client never received.
            try:
                if prepared_stream is not None:
                    await self._finish_stream_response(prepared_stream, body, reply, in_tok, out_tok)
                    response = prepared_stream
                else:
                    response = await self._respond(request, body, reply, in_tok, out_tok, stream)
            except (ConnectionResetError, asyncio.CancelledError) as e:
                self.logger.warning(
                    "[%s] sid=%s client disconnected before response flush: %s after %.1fs",
                    self.log_prefix,
                    sid,
                    type(e).__name__,
                    time.monotonic() - t0,
                )
                if isinstance(e, asyncio.CancelledError):
                    raise
                return web.Response(status=499, text="client disconnected")

            prepared_stream = None  # The successful response is already complete.
            self._run_debug_callback(
                sid,
                translated,
                tools_schema,
                reply.manager_message,
                turn,
            )

            prior_turn_count = self.manager.turn_count(sid)
            event_trace = bind_trace_carrier(s.trace.carrier) if s.trace else None
            self.manager.record_turn(
                sid,
                turn=turn,
                prompt_messages=translated,
                response_message=reply.manager_message,
                metadata={"sid": sid, **turn_metadata},
                trace=event_trace,
            )
            turn_index = self.manager.turn_count(sid)
            if turn_index > prior_turn_count:
                self._on_turn_recorded(sid, turn_index, body, turn, request_metadata)
            s.prompt_prefixes.append(
                PromptPrefix(copy.deepcopy(translated + [reply.manager_message]), copy.deepcopy(tools_schema), turn)
            )
            return response
        except Exception as exc:
            if prepared_stream is None:
                raise
            self.logger.exception("[%s] sid=%s streaming turn failed", self.log_prefix, sid)
            if s.trace is not None:
                trace_event(
                    bind_trace_carrier(s.trace.carrier),
                    "agentic.streaming_error",
                    attrs={"error_type": type(exc).__name__},
                )
            try:
                await self._fail_stream_response(prepared_stream)
            except ConnectionError:
                self.logger.debug("[%s] sid=%s client disconnected during error response", self.log_prefix, sid)
            return prepared_stream
        finally:
            self.inflight.get(sid, set()).discard(task)


def sid_from_bearer(request: web.Request) -> str | None:
    """sid from the Authorization: Bearer <sid> header, or None if absent."""
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip() or None
    return None


def sid_from_body(body: dict | None) -> str | None:
    """sid from the OpenAI-shape body (metadata.session_id / user), or None."""
    if not body:
        return None
    metadata = body.get("metadata")
    if isinstance(metadata, dict) and metadata.get("session_id"):
        return str(metadata["session_id"])
    if body.get("user"):
        return str(body["user"])
    return None


def _sampling_params(
    session: Any,
    body: dict,
    *,
    max_token_keys: tuple[str, ...],
    stop_keys: tuple[str, ...],
    rollout_args: Any,
) -> dict:
    sp: dict[str, Any] = {
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "no_stop_trim": True,
        "max_new_tokens": 4096,
        **(session.sampling_defaults or {}),
    }

    for key in max_token_keys:
        if body.get(key) is not None:
            sp["max_new_tokens"] = min(int(sp.get("max_new_tokens", body[key])), int(body[key]))
            break

    if getattr(rollout_args, "use_kl_cov", False) and rollout_args.train_backend == "torchtitan":
        # Training and evaluation each supply their own session sampling configuration.
        sp.setdefault("temperature", rollout_args.rollout_temperature)
    else:
        for key in ("temperature", "top_p", "top_k"):
            if key in body:
                sp[key] = body[key]

    for key in stop_keys:
        if body.get(key):
            sp["stop"] = body[key]
            break

    return sp


def _vllm_sampling_body(sp: dict) -> dict:
    """Map the canonical sampling dict to a vLLM ``/inference/v1/generate``
    ``sampling_params`` body. vLLM uses ``max_tokens`` (not ``max_new_tokens``) and returns
    per-token logprobs when ``logprobs`` is set."""
    body: dict[str, Any] = {
        "max_tokens": int(sp.get("max_new_tokens", 4096)),
        "logprobs": 1,
    }
    if "temperature" in sp:
        body["temperature"] = sp["temperature"]
    if sp.get("min_new_tokens") is not None:
        body["min_tokens"] = sp["min_new_tokens"]
    if sp.get("repetition_penalty") is not None:
        body["repetition_penalty"] = sp["repetition_penalty"]
    for key in (
        "seed",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "ignore_eos",
        "logit_bias",
        "spaces_between_special_tokens",
    ):
        if sp.get(key) is not None:
            body[key] = sp[key]
    if "top_p" in sp:
        body["top_p"] = sp["top_p"]
    tk = sp.get("top_k")
    if tk is not None and (tk > 0 or tk == -1):
        body["top_k"] = tk
    if sp.get("stop"):
        body["stop"] = sp["stop"]
        if sp.get("no_stop_trim") is not None:
            body["include_stop_str_in_output"] = sp["no_stop_trim"]
    if sp.get("stop_token_ids"):
        body["stop_token_ids"] = sp["stop_token_ids"]
    if sp.get("skip_special_tokens") is not None:
        body["skip_special_tokens"] = bool(sp["skip_special_tokens"])
    return body


async def call_vllm_generate(
    prompt_ids: list[int],
    session: Any,
    body: dict,
    *,
    adapter: BaseAdapter,
    session_id: str | None = None,
) -> TurnRecord:
    """Generate a complete turn, continuing interrupted requests in partial rollout.

    Module-level (not a method) so tests can monkeypatch it.
    """
    logger = adapter.logger
    sp = _sampling_params(
        session,
        body,
        max_token_keys=adapter.max_token_keys,
        stop_keys=adapter.stop_keys,
        rollout_args=adapter.rollout_args,
    )
    score_centering_request(adapter.rollout_args, sp)
    score_centering = getattr(adapter.rollout_args, "use_score_centering", False)
    routing_replay = getattr(adapter.rollout_args, "use_rollout_routing_replay", False)

    context_limit = session.max_context_tokens
    server_context = int(getattr(adapter.rollout_args, "vllm_max_model_len", 0) or context_limit)
    bounded_context = context_limit > 0 or server_context > 0
    if server_context > 0:
        context_limit = min(context_limit, server_context) if context_limit > 0 else server_context
    if bounded_context:
        remaining_context = context_limit - len(prompt_ids)
        if remaining_context <= 0:
            logger.warning(
                "[%s] sid=%s prompt exceeds max_context_tokens (%d >= %d)",
                adapter.log_prefix,
                session_id,
                len(prompt_ids),
                context_limit,
            )
            return TurnRecord(prompt_ids=list(prompt_ids), output_ids=[], finish_reason="length")
        sp["max_new_tokens"] = min(int(sp.get("max_new_tokens", remaining_context)), remaining_context)

    vllm_url = adapter.vllm_url
    rid = None
    headers = {"x-session-id": session_id} if session_id and session_id != "default" else None
    timeout = aiohttp.ClientTimeout(total=None, sock_read=900)
    cache_salt = None
    # Token-exact replay proves which sampled history this turn extends. A new
    # or compacted history with no sampled prefix receives a fresh binding.
    for prefix in sorted(
        getattr(session, "prompt_prefixes", []),
        key=lambda p: len(p.turn.prompt_ids) + len(p.turn.output_ids),
        reverse=True,
    ):
        turn = prefix.turn
        history = turn.prompt_ids + turn.output_ids
        if turn.output_ids and prompt_ids[:len(history)] == history:
            cache_salt = turn.cache_salt
            break
    captured = Sample(tokens=list(prompt_ids), cache_salt=cache_salt)
    max_new_tokens = int(sp.get("max_new_tokens", 16))
    partial_rollout = getattr(adapter.rollout_args, "partial_rollout", False)
    finish = "length"
    try:
        async with aiohttp.ClientSession(timeout=timeout) as sess:
            while captured.response_length < max_new_tokens:
                rid = uuid.uuid4().hex
                remaining = max_new_tokens - captured.response_length
                payload = {
                    "request_id": rid,
                    "token_ids": captured.tokens,
                    "sampling_params": _vllm_sampling_body({**sp, "max_new_tokens": remaining}),
                }
                if captured.cache_salt is not None:
                    payload["cache_salt"] = captured.cache_salt
                if score_centering and sp.get("top_p", 1.0) == 1:
                    payload["sampling_params"]["logprobs"] = adapter.rollout_args.score_centering_top_k + 1
                if routing_replay:
                    start = captured.get_rollout_routed_experts_length() if captured.response_length else 0
                    if captured.response_length and start != len(captured.tokens) - 1:
                        raise ValueError("R3 continuation must preserve every historical routing row")
                    payload["sampling_params"]["routed_experts_prompt_start"] = start
                target = bind_trace_carrier(session.trace.carrier) if getattr(session, "trace", None) else None
                request_trace = (
                    trace_span(
                        target,
                        "vllm_generate",
                        attrs={
                            "input_tokens": len(captured.tokens),
                            "max_new_tokens": remaining,
                            "continuation_tokens": captured.response_length,
                        },
                        record_error=False,
                    )
                    if target
                    else nullcontext()
                )
                with request_trace as span:
                    data = await _request_vllm_generation(adapter, payload, headers, session_id, span, sess)
                choice = (data.get("choices") or [{}])[0]
                if choice.get("logprobs") is None:
                    raise ValueError("vLLM must return sampled token logprobs for token-exact training")
                output_ids, output_log_probs = _inference_generate_tokens_and_logprobs(choice)
                meta = _inference_generate_meta_info(data)
                if "completion_tokens" in meta and int(meta["completion_tokens"]) != len(output_ids):
                    raise ValueError("vLLM completion_tokens does not match the captured output token count")
                if choice.get("token_ids") != output_ids:
                    raise ValueError("vLLM token_ids do not match the token IDs paired with logprobs")
                content_token_ids = [entry.get("token_id") for entry in choice["logprobs"].get("content", [])]
                # TODO: Score centering uses the token IDs attached to logprobs.
                if any(token_id is not None for token_id in content_token_ids) and content_token_ids != output_ids:
                    raise ValueError("vLLM logprob token IDs do not match token_ids")
                if any(not isinstance(token, int) or token < 0 for token in output_ids) or not all(
                    math.isfinite(logprob) for logprob in output_log_probs
                ):
                    raise ValueError("vLLM returned invalid output token IDs or non-finite logprobs")
                if len(output_ids) > remaining:
                    raise ValueError("vLLM output exceeds the remaining turn budget")
                if routing_replay:
                    meta["routed_experts_start_len"] = payload["sampling_params"]["routed_experts_prompt_start"]
                finish = meta["finish_reason"]["type"]
                if output_ids and sp.get("top_p", 1.0) < 1 and "top_p_token_ids" not in meta:
                    raise ValueError("vLLM must return nucleus token IDs and offsets for top-p replay")
                if output_ids and routing_replay and "routed_experts" not in meta:
                    raise ValueError("vLLM must return routed experts for R3")
                if score_centering and output_ids:
                    score_meta, normalized = _score_centering_metadata(
                        choice,
                        output_ids,
                        top_p=sp.get("top_p", 1.0),
                        top_k=adapter.rollout_args.score_centering_top_k,
                    )
                    meta.update(score_meta)
                    if normalized is not None:
                        output_log_probs = normalized
                captured.append_response_tokens(
                    adapter.rollout_args, tokens=output_ids, log_probs=output_log_probs, meta_info=meta
                )
                if finish != "abort" or not partial_rollout:
                    break
                if captured.response_length >= max_new_tokens:
                    finish = "length"
                    break
                logger.info(
                    "[%s] sid=%s continuing interrupted turn after %d tokens",
                    adapter.log_prefix,
                    session_id,
                    captured.response_length,
                )
                if not output_ids:
                    with (
                        trace_span(target, "partial_rollout_backoff", record_error=False) if target else nullcontext()
                    ):
                        await asyncio.sleep(0.1)
    except (asyncio.CancelledError, aiohttp.ClientError, asyncio.TimeoutError) as error:
        logger.debug("[%s] sid=%s rid=%s turn aborted: %s", adapter.log_prefix, session_id, rid, type(error).__name__)
        raise

    routed_experts = captured.materialize_rollout_routed_experts(replace=False)
    replay = {key: getattr(captured, key) for key in REPLAY_FIELDS if getattr(captured, key) is not None}
    return TurnRecord(
        prompt_ids=list(prompt_ids),
        output_ids=captured.tokens[len(prompt_ids):],
        finish_reason=finish,
        output_log_probs=captured.rollout_log_probs or [],
        replay=replay or None,
        rollout_routed_experts=routed_experts,
        weight_versions=captured.weight_versions,
        weight_version_spans=captured.weight_version_spans,
        cache_salt=captured.cache_salt,
        spec_info=captured.spec_info,
        prefix_cache_info=captured.prefix_cache_info,
    )


async def _request_vllm_generation(adapter, payload, headers, session_id, span, sess):
    async with sess.post(
        f"{adapter.vllm_url}/inference/v1/generate",
        json=payload,
        headers=headers,
    ) as r:
        if span is not None and hasattr(span, "set"):
            span.set("http_status", r.status)
        if r.status >= 400:
            text = await r.text()
            adapter.logger.warning(
                "[%s] sid=%s vllm upstream %d: %.200s",
                adapter.log_prefix,
                session_id,
                r.status,
                text,
            )
            raise RuntimeError(f"vllm upstream {r.status}: {text[:400]}")
        data = await r.json(content_type=None)
    if span is not None and hasattr(span, "update"):
        span.update(build_vllm_meta_trace_attrs(data))
    return data


async def _health(request: web.Request) -> web.Response:
    """Handler for /healthz and /v1/models readiness probes."""
    return web.json_response({"ok": True})
