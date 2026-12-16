# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gym sampling and Responses trajectory handling through the native adapters."""
import asyncio
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import replace
import json
import time
from types import SimpleNamespace

from aiohttp import ClientError, ClientSession, ClientTimeout

from vime.agent.adapters import AnthropicAdapter, OpenAIAdapter, ResponsesAdapter, common
from vime.agent.trajectory import TurnRecord
from vime.observability.trace_utils import bind_trace_carrier, build_vllm_meta_trace_attrs, trace_span

from .config import merge_sampling_extras
from .trajectory import GymTrajectoryManager, SubmissionTurns, TranscriptRecorder


def _gym_sampling_body(defaults, body, max_token_keys, stop_keys, remaining_context):
    """Build the vLLM request for the Gym turn provider."""
    sp = {"skip_special_tokens": False, "spaces_between_special_tokens": False, "no_stop_trim": True,
          **(defaults or {})}
    limit = int(sp.get("max_new_tokens", 4096))
    requested = next((body[key] for key in max_token_keys if body.get(key) is not None), None)
    if requested is not None:
        limit = min(limit, int(requested))
    if remaining_context is not None:
        limit = min(limit, remaining_context)

    params = {"max_tokens": limit, "logprobs": 1}
    for key in ("temperature", "top_p"):
        if key in body or key in sp:
            params[key] = body.get(key, sp.get(key))
    top_k = body.get("top_k", sp.get("top_k"))
    if top_k is not None and (top_k > 0 or top_k == -1):
        params["top_k"] = top_k
    for key in ("repetition_penalty", "seed", "min_p", "presence_penalty", "frequency_penalty",
                "ignore_eos", "logit_bias", "spaces_between_special_tokens"):
        if sp.get(key) is not None:
            params[key] = sp[key]
    if sp.get("min_new_tokens") is not None:
        params["min_tokens"] = sp["min_new_tokens"]
    if sp.get("skip_special_tokens") is not None:
        params["skip_special_tokens"] = bool(sp["skip_special_tokens"])
    stop = next((body[key] for key in stop_keys if body.get(key)), sp.get("stop"))
    if stop:
        params["stop"] = stop
        if sp.get("no_stop_trim") is not None:
            params["include_stop_str_in_output"] = sp["no_stop_trim"]
    if sp.get("stop_token_ids"):
        params["stop_token_ids"] = sp["stop_token_ids"]

    params = merge_sampling_extras(params, sp.get("extra_sampling_params"))
    requested = params["max_tokens"]
    params["max_tokens"] = limit if requested is None else min(requested, limit)
    return params


def _tokens_and_logprobs_from_choice(choice):
    """Match the native Adapter's parsing for custom Gym generation requests."""
    token_ids = choice.get("token_ids")
    if not (isinstance(token_ids, list) and token_ids and all(isinstance(token, int) for token in token_ids)):
        return [], []
    ids = [int(token) for token in token_ids]
    logprobs = choice.get("logprobs")
    content = logprobs.get("content") if isinstance(logprobs, dict) else None
    if not isinstance(content, list) or not content:
        return ids, [0.0] * len(ids)
    values = [
        float(item.get("logprob", 0.0)) if isinstance(item, dict) else 0.0
        for item in content[:len(ids)]
    ]
    return ids, values + [0.0] * (len(ids) - len(values))


class _GymSampling:
    def __init__(self, *args, generation_read_timeout_seconds=900, **kwargs):
        self._use_gym_provider = ContextVar("gym_turn_provider", default=False)
        self.generation_read_timeout_seconds = generation_read_timeout_seconds
        super().__init__(*args, **kwargs)

    @property
    def turn_provider(self):
        return self._generate_turn if self._use_gym_provider.get() else self._turn_provider

    @turn_provider.setter
    def turn_provider(self, provider):
        self._turn_provider = provider

    def active_session_id(self, request, body):
        sid = self._session_id(request, body)
        return sid if sid in self.store and sid not in self.closed else None

    async def _handle_turn(self, request, body, sid):
        active = self._use_gym_provider.set(False)
        try:
            return await super()._handle_turn(request, body, sid)
        finally:
            self._use_gym_provider.reset(active)

    def _observe_request(self, sid, body):
        metadata = super()._observe_request(sid, body)
        self._select_gym_turn_provider(body)
        return metadata

    def _select_gym_turn_provider(self, body):
        # The provider path clips the primary length key. Keep the aliases
        # accepted by the native adapters, including a null primary value.
        primary, *aliases = self.max_token_keys
        if body.get(primary) is None:
            body.pop(primary, None)
            for alias in aliases:
                if body.get(alias) is not None:
                    body[primary] = body[alias]
                    break
        # Select the provider here so exhausted context still yields the
        # native empty length-limited turn, not the provider's early HTTP 400.
        self._use_gym_provider.set(True)

    async def _generate_turn(self, *, prompt_ids, session, body, session_id, **_):
        if 0 < session.max_context_tokens <= len(prompt_ids):
            return await common.call_vllm_generate(prompt_ids, session, body, adapter=self, session_id=session_id)

        remaining_context = session.max_context_tokens - len(prompt_ids) if session.max_context_tokens > 0 else None
        params = _gym_sampling_body(session.sampling_defaults, body, self.max_token_keys, self.stop_keys,
                                    remaining_context)
        payload = {"token_ids": list(prompt_ids), "sampling_params": params}
        headers = {"x-session-id": session_id} if session_id and session_id != "default" else None
        timeout = ClientTimeout(total=None, sock_read=self.generation_read_timeout_seconds)
        started = time.monotonic()
        target = bind_trace_carrier(session.trace.carrier) if session.trace else None
        request_trace = trace_span(
            target, "vllm_generate",
            attrs={"input_tokens": len(prompt_ids), "max_new_tokens": params["max_tokens"]},
            record_error=False,
        ) if target else nullcontext()
        try:
            with request_trace as span:
                data = await self._post_generation(payload, headers=headers, timeout=timeout,
                                                   session_id=session_id, span=span)
            choice = (data.get("choices") or [{}])[0]
            ids, logprobs = _tokens_and_logprobs_from_choice(choice)
        except (asyncio.CancelledError, ClientError, asyncio.TimeoutError) as error:
            self.logger.warning(
                "[%s] sid=%s vllm turn aborted after %.1fs: %s (prompt_tokens=%d max_new_tokens=%d)",
                self.log_prefix, session_id, time.monotonic() - started, type(error).__name__,
                len(prompt_ids), params["max_tokens"],
            )
            if (task := asyncio.current_task()) is not None:
                task.cancel()
            raise
        finish = choice.get("finish_reason")
        return TurnRecord(list(prompt_ids), ids, finish if isinstance(finish, str) and finish else "stop", logprobs)

    async def _post_generation(self, payload, *, headers, timeout, session_id, span):
        async with ClientSession(timeout=timeout) as client, client.post(
            f"{self.vllm_url}/inference/v1/generate", json=payload, headers=headers,
        ) as response:
            if span is not None and hasattr(span, "set"):
                span.set("http_status", response.status)
            if response.status >= 400:
                error_body = await response.text()
                self.logger.warning("[%s] sid=%s vllm upstream %d: %.200s",
                                    self.log_prefix, session_id, response.status, error_body)
                raise RuntimeError(f"vllm upstream {response.status}: {error_body[:400]}")
            data = await response.json(content_type=None)
        if span is not None and hasattr(span, "update"):
            span.update(build_vllm_meta_trace_attrs(data))
        return data


def sampling_adapter_class(protocol):
    """Keep the original protocol behavior when only Gym sampling is needed."""
    native = {"chat": OpenAIAdapter, "responses": ResponsesAdapter, "anthropic": AnthropicAdapter}[protocol]
    return type(f"GymSampling{native.__name__}", (_GymSampling, native), {})


class GymResponsesAdapter(_GymSampling, ResponsesAdapter):
    """Gym thinking-budget masking and submission tracking over the Responses protocol."""

    def __init__(self, *args, thinking_budget_args=None, generation_read_timeout_seconds=900, **kwargs):
        super().__init__(*args, generation_read_timeout_seconds=generation_read_timeout_seconds, **kwargs)
        self.manager = GymTrajectoryManager(fork_threshold_tokens=kwargs.get("fork_threshold_tokens"))
        self.thinking_budget_args = thinking_budget_args or SimpleNamespace()
        self._submission_turns = {}
        self._reply_tools = ContextVar("gym_reply_tools", default=())

    def submission_turns(self, sid):
        turns = self._submission_turns.get(sid)
        return turns.bindings() if turns else {}

    async def finish_session(self, sid, **kwargs):
        try:
            kwargs["extra_metadata"] = dict(kwargs.get("extra_metadata") or {})
            budget = self._thinking_budget(sid)
            if budget is not None:
                kwargs["extra_metadata"]["gym_thinking_token_budget"] = budget
            plan = kwargs["extra_metadata"].get("gym_credit_plan")
            selection = kwargs["extra_metadata"].get("gym_selected_trajectory")
            truncate = selection is not None and selection["status"] == "resolved"
            if plan is not None or truncate:
                await self.shutdown_session(sid)
            if truncate:
                truncated = self.manager.keep_turn_prefix(sid, selection["turn_id"])
                status = "truncated" if truncated else "unavailable"
                kwargs["extra_metadata"]["gym_selected_trajectory"] = selection | {"status": status}
            nodes = self._prepare_credit_nodes(sid, plan) if plan is not None else {}
            samples = await super().finish_session(sid, **kwargs)
            if plan is not None:
                from .credit import attach_credit
                attach_credit(samples, nodes, plan, kwargs["extra_metadata"]["gym_local_advantage_weight"])
            return samples
        finally:
            self._submission_turns.pop(sid, None)

    async def drop_session(self, sid, **kwargs):
        try:
            return await super().drop_session(sid, **kwargs)
        finally:
            self._submission_turns.pop(sid, None)

    def _prepare_credit_nodes(self, sid, plan):
        nodes = self.manager.turn_nodes(sid)
        cutoff = plan.get("training_cutoff_turn")
        if cutoff in nodes:
            # Keep the transcript intact; pack later turns only as context.
            for index, node in nodes.items():
                if index > cutoff:
                    node.metadata["trainable"] = False
        return nodes

    def _observe_request(self, sid, body):
        # Use the Responses wire format, not Codex's turn-disposition policy.
        self._reply_tools.set(())
        turns = self._submission_turns.get(sid)
        if turns:
            turns.observe(body.get("input"))
        self._select_gym_turn_provider(body)
        return {}

    def _build_reply(self, parsed, raw_finish, translated, tools_schema, body):
        reply = super()._build_reply(parsed, raw_finish, translated, tools_schema, body)
        output = reply.wire["output"]
        # Pi replays these parameters in the next request. Preserve model order
        # so serializing the tool call does not break the trajectory token prefix.
        calls = (item for item in output if item["type"] in {"function_call", "custom_tool_call"})
        for item, call in zip(calls, reply.manager_message.get("tool_calls", ())):
            if item["type"] == "function_call":
                item["arguments"] = json.dumps(call["function"]["arguments"], ensure_ascii=False)
        self._reply_tools.set(output)
        return reply

    def _thinking_budget(self, sid):
        session = self.store.get(sid)
        sampling = (session.sampling_defaults or {}) if session is not None else {}
        return (sampling.get("extra_sampling_params") or {}).get("thinking_token_budget")

    def _on_turn_recorded(self, sid, turn_index, body, turn, request_metadata):
        tools = self._reply_tools.get()
        if tools:
            self._submission_turns.setdefault(sid, SubmissionTurns()).record(turn_index, tools)
        budget = self._thinking_budget(sid)
        if budget is not None:
            self.manager.record_thinking_mask(
                sid, turn_index, turn, args=self.thinking_budget_args, tokenizer=self.tokenizer, budget=budget,
            )


class AdapterRuntime:
    def __init__(self, args, config, *, adapter_cls=None, adapter_options=None, transcript_factory=None):
        from vime.agent.aiohttp_threaded import run_app_in_thread
        from vime.agent.model_profile import (
            ModelProfile, load_checkpoint_model_type, uses_single_system_message_policy,
        )
        from vime.utils.processing_utils import load_tokenizer
        from vime.utils.http_utils import get_host_info, _wrap_ipv6

        model_type = load_checkpoint_model_type(args.hf_checkpoint)

        profile = ModelProfile.from_runtime(
            tool_parser=getattr(args, "vllm_tool_call_parser", None),
            reasoning_parser=getattr(args, "vllm_reasoning_parser", None),
            chat_template_kwargs=getattr(args, "apply_chat_template_kwargs", None) or {},
            coalesce_system_messages=uses_single_system_message_policy(model_type),
        )
        if adapter_cls is None:
            adapter_cls = sampling_adapter_class(config.protocol)
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.transcript = transcript_factory(config.archive_dir, tokenizer) if transcript_factory else None
        self.adapter = adapter_cls(
            tokenizer=tokenizer, debug_callback=self.transcript.record_response if self.transcript else None,
            vllm_url=f"http://{args.vllm_router_ip}:{args.vllm_router_port}",
            model_profile=profile,
            **(adapter_options or {}),
        )
        if self.transcript is not None:
            self.adapter.app.middlewares.append(self.transcript.middleware(self.adapter))
        host = get_host_info()[1]
        self.handle = run_app_in_thread(self.adapter.app, host="::" if ":" in host else "0.0.0.0", port=0,
                                        runner_kwargs={"handler_cancellation": True})
        self.advertised_url = f"http://{_wrap_ipv6(host)}:{self.handle.port}"

    async def invoke(self, name, *args, **kwargs):
        async def call():
            result = getattr(self.adapter, name)(*args, **kwargs)
            return await result if asyncio.iscoroutine(result) else result
        future = asyncio.run_coroutine_threadsafe(call(), self.handle.loop)
        return await asyncio.wrap_future(future)

    async def open(self, sid, sampling, context_limit):
        await self.invoke("open_session", sid, sampling_defaults=sampling, max_context_tokens=context_limit)

    async def finish(self, sid, sample, reward, metadata):
        samples = await self.invoke("finish_session", sid, base_sample=sample, reward=reward, extra_metadata=metadata)
        if self.transcript is not None:
            for result in samples:
                result.metadata["gym_transcript"] = self.transcript_paths(sid)
        return samples

    def transcript_paths(self, sid):
        transcript = getattr(self, "transcript", None)
        return transcript.paths(sid) if transcript is not None else {}

    async def discard(self, sid):
        try:
            await self.invoke("drop_session", sid)
        finally:
            if transcript := getattr(self, "transcript", None):
                transcript.discard(sid)


_RUNTIME = None


def get_runtime(args, config, *, runtime_cls=AdapterRuntime):
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = runtime_cls(args, config)
    return _RUNTIME


class CANNAdapterRuntime(AdapterRuntime):
    def __init__(self, args, config):
        adapter_cls = None
        options = None
        if config.harness == "pi" and config.protocol == "responses":
            adapter_cls = GymResponsesAdapter
            options = {
                "generation_read_timeout_seconds": config.generation_read_timeout_seconds,
                "thinking_budget_args": args,
            }
        super().__init__(args, config, adapter_cls=adapter_cls, adapter_options=options,
                         transcript_factory=TranscriptRecorder)

    async def submission_turns(self, sid):
        if hasattr(self.adapter, "submission_turns"):
            return await self.invoke("submission_turns", sid)
        return {}

    def has_requests(self, sid):
        # Read only after the proxy binding and Adapter session have been closed.
        return bool(self.transcript.counts.get(sid, 0))

    def seed_failure_sample(self, sample, request, metadata):
        # Preserve the real task prompt, but do not invent an assistant token or
        # logprob. Native packing/loss supports a prompt-only, zero-loss sample.
        prompt = request["task"]["task_input"]["task_data"]["prompt"]
        return replace(sample, prompt=prompt,
            tokens=self.adapter.tokenizer.encode(prompt, add_special_tokens=False),
            response="", response_length=0, loss_mask=[], rollout_log_probs=[], reward=0.0,
            status=sample.Status.FAILED, remove_sample=True, metadata=dict(sample.metadata or {}) | metadata)


def get_cann_runtime(args, config):
    return get_runtime(args, config, runtime_cls=CANNAdapterRuntime)
