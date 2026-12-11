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

"""Coding-Agent RL: per-sample generate() function for vime.

    --custom-generate-function-path examples.swe_agent_rl.generate.generate

generate() is a four-stage orchestrator: swe.prepare_workspace + harness.run
-> swe.git_diff -> swe.run_evaluation -> adapter.finish_session. The (harness,
adapter) pair is chosen by VIME_RL_AGENT (legacy: SWE_AGENT; claude_code | codex); see
_AGENTS below.
Sandbox-side work is split across three layers: the provider-agnostic sandbox
contract (vime.agent.sandbox), the swappable harness lifecycle
(vime.agent.harness), and the SWE task layer (examples.swe_agent_rl.swe --
dataset parsing, workspace prep, diff, eval). LLM plumbing (Anthropic / Responses
<-> vLLM ``/inference/v1/generate``, token capture, segment split) is the
matching vime.agent.adapters adapter. swe.get_metadata documents the dataset row
schema and produces the md dict consumed below.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import secrets
import time
import traceback
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from vime.agent.adapters import AnthropicAdapter, ResponsesAdapter
from vime.agent.aiohttp_threaded import FilteredAccessLogger, run_app_in_thread
from vime.agent.config import bundle_path, effective_sandbox_env, rl_value, sandbox_backend, validate_sandbox_config
from vime.agent.harness import ClaudeCodeHarness, CodexHarness
from vime.agent.model_profile import (
    ModelProfile,
    load_checkpoint_model_type,
    uses_qwen3_apply_patch_policy,
    uses_single_system_message_policy,
)
from vime.agent.sandbox import E2BSandbox, Sandbox, SandboxAdmissionTimeout, sandbox_preparation
from vime.observability.trace_utils import TraceHandle, bind_trace
from vime.utils.misc import SingletonMeta
from vime.utils.processing_utils import load_tokenizer
from vime.utils.types import Sample

from . import swe
from .sandbox import create_sandbox
from .template_mapping import TemplateMappingError, apply_template_mapping, load_template_mapping
from .verifier_spec import VerifierSpecError, apply_verifier_spec, load_verifier_specs

logger = logging.getLogger(__name__)
logging.getLogger("e2b").setLevel(logging.WARNING)

_AGENTS = {
    "claude_code": (ClaudeCodeHarness, AnthropicAdapter),
    "codex": (CodexHarness, ResponsesAdapter),
}
AGENT_NAME = rl_value("swegym", "AGENT", "claude_code")
if AGENT_NAME not in _AGENTS:
    raise ValueError(f"VIME_RL_AGENT={AGENT_NAME!r} not in {sorted(_AGENTS)}")
HARNESS_CLS, ADAPTER_CLS = _AGENTS[AGENT_NAME]


@dataclass(frozen=True)
class SweConfig:
    eval_protocol: str  # eval-path schema/grader (SWE_EVAL_PROTOCOL)
    train_protocol: str  # train-path schema/grader (SWE_TRAIN_PROTOCOL)
    adapter_public_host: str | None
    adapter_public_port: int | None
    adapter_bind_host: str
    adapter_port: int
    max_turns_per_session: int | None
    fork_merge_threshold: int | None
    agent_time_budget_sec: int
    eval_timeout_sec: int
    rollout_guard_sec: int
    boot_concurrency: int
    boot_retries: int
    sandbox_selector_mode: str
    agentenv_template_map: str | None
    verifier_spec_map: str | None

    @classmethod
    def from_env(cls) -> SweConfig:
        agent_time_budget = int(rl_value("swegym", "AGENT_TIME_BUDGET_SEC", "1800"))
        eval_timeout = int(rl_value("swegym", "EVAL_TIMEOUT_SEC", "600"))
        guard = int(rl_value("swegym", "ROLLOUT_GUARD_SEC", "0") or 0) or (agent_time_budget + eval_timeout + 180)
        fork = int(v) if (v := os.environ.get("VIME_FORK_MERGE_MAX_RESPONSE_TOKENS")) else None
        selector_mode = effective_sandbox_env().get(
            "VIME_AGENT_E2B_SELECTOR_MODE", E2BSandbox.default_selector_mode
        ).strip()
        template_map = (bundle_path("swegym", "environment") or "").strip() or None
        verifier_map = (bundle_path("swegym", "verifier") or "").strip() or None
        public_port = os.environ.get("ADAPTER_PUBLIC_PORT", "").strip()
        max_turns = os.environ.get("VIME_AGENT_MAX_TURNS_PER_SESSION", "").strip()
        if sandbox_backend() == "agentenv" and template_map and selector_mode != "template":
            raise ValueError(
                "A prepared environment mapping requires AgentENV selector_mode=template; "
                f"got {selector_mode!r}"
            )
        return cls(
            eval_protocol=rl_value("swegym", "EVAL_PROTOCOL", swe.PROTOCOL_SCALESWE),
            train_protocol=rl_value("swegym", "TRAIN_PROTOCOL", swe.PROTOCOL_SCALESWE),
            adapter_public_host=os.environ.get("ADAPTER_PUBLIC_HOST"),
            adapter_public_port=int(public_port) if public_port else None,
            adapter_bind_host=os.environ.get("ADAPTER_BIND_HOST", "0.0.0.0"),
            adapter_port=int(os.environ.get("ADAPTER_PORT", "18001")),
            max_turns_per_session=int(max_turns) if max_turns else None,
            fork_merge_threshold=fork,
            agent_time_budget_sec=agent_time_budget,
            eval_timeout_sec=eval_timeout,
            rollout_guard_sec=guard,
            boot_concurrency=int(rl_value("swegym", "BOOT_CONCURRENCY", "16")),
            boot_retries=int(rl_value("swegym", "BOOT_RETRIES", "2")),
            sandbox_selector_mode=selector_mode,
            agentenv_template_map=template_map,
            verifier_spec_map=verifier_map,
        )


validate_sandbox_config()
CONFIG = SweConfig.from_env()
TEMPLATE_MAPPING = load_template_mapping(CONFIG.agentenv_template_map) if CONFIG.agentenv_template_map else None
VERIFIER_SPECS = load_verifier_specs(CONFIG.verifier_spec_map) if CONFIG.verifier_spec_map else None

_BOOT_SEM = asyncio.Semaphore(CONFIG.boot_concurrency)


async def _initialize_agent_sandbox(sb: Sandbox, instance_id: str, md: dict) -> None:
    started = time.monotonic()
    await sb.__aenter__()
    logger.info(
        "[swe_agent_rl] %s sandbox=%s stage=create elapsed_sec=%.3f",
        instance_id, sb.sandbox_id, time.monotonic() - started,
    )
    for stage, operation in (
        ("install_cli", lambda: HARNESS_CLS().install_cli(sb)),
        ("workspace", lambda: swe.prepare_workspace(sb, md["workdir"], md)),
    ):
        started = time.monotonic()
        try:
            await operation()
        except BaseException as error:
            logger.warning(
                "[swe_agent_rl] %s sandbox=%s stage=%s status=%s elapsed_sec=%.3f",
                instance_id, sb.sandbox_id, stage, type(error).__name__, time.monotonic() - started,
            )
            raise
        logger.info(
            "[swe_agent_rl] %s sandbox=%s stage=%s status=ok elapsed_sec=%.3f",
            instance_id, sb.sandbox_id, stage, time.monotonic() - started,
        )


async def _provision_agent_sandbox(sb: Sandbox, instance_id: str, md: dict) -> None:
    async with _BOOT_SEM:
        try:
            async with sandbox_preparation(sb):
                await _initialize_agent_sandbox(sb, instance_id, md)
        except BaseException:
            await sb.__aexit__(None, None, None)
            raise


@asynccontextmanager
async def boot_agent_sandbox(
    image: str, instance_id: str, md: dict, *, trace: TraceHandle | None = None
) -> AsyncIterator[Sandbox]:
    """Boot a fresh sandbox and prepare its toolchain and task workspace.

    Create the sandbox from the dataset image, install Node 22 + the harness CLI
    from host tarballs and prepare ownership under the preparation limit. Retry
    failures in a fresh sandbox, never by replaying a possibly executed command.
    """
    sb = None
    last_err: Exception | None = None
    for attempt in range(CONFIG.boot_retries):
        cand = create_sandbox(image, trace=trace)
        try:
            await _provision_agent_sandbox(cand, instance_id, md)
            sb = cand
            break
        except SandboxAdmissionTimeout:
            # Capacity waiting retains its FIFO ticket and original deadline.
            # Expiry is explicit; recreating would reset its place and budget.
            raise
        except Exception as e:
            last_err = e
            logger.warning(
                "[swe_agent_rl] %s: provision attempt %d/%d failed: %s: %s",
                instance_id,
                attempt + 1,
                CONFIG.boot_retries,
                type(e).__name__,
                str(e)[:200],
            )
            await asyncio.sleep(1 + attempt + random.random())
    if sb is None:
        assert last_err is not None
        raise last_err
    try:
        yield sb
    finally:
        await sb.__aexit__(None, None, None)


class _AdapterService(metaclass=SingletonMeta):
    def __init__(self, args) -> None:
        self.tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        self.max_context_len = int(getattr(args, "rollout_max_context_len", 0) or 0)
        self.tool_parser = getattr(args, "vllm_tool_call_parser", None) or None
        self.reasoning_parser = getattr(args, "vllm_reasoning_parser", None) or None
        checkpoint_model_type = load_checkpoint_model_type(str(args.hf_checkpoint))
        self.model_profile = ModelProfile.from_runtime(
            name=str(args.hf_checkpoint),
            tool_parser=self.tool_parser,
            reasoning_parser=self.reasoning_parser,
            normalize_apply_patch_description=uses_qwen3_apply_patch_policy(checkpoint_model_type),
            coalesce_system_messages=uses_single_system_message_policy(checkpoint_model_type),
        )
        logger.info(
            "[swe_agent_rl] checkpoint_model_type=%s normalize_apply_patch_description=%s "
            "coalesce_system_messages=%s",
            checkpoint_model_type,
            self.model_profile.normalize_apply_patch_description,
            self.model_profile.coalesce_system_messages,
        )
        vllm_url = f"http://{args.vllm_router_ip}:{args.vllm_router_port}"
        if not CONFIG.adapter_public_host:
            raise RuntimeError(
                "ADAPTER_PUBLIC_HOST is not set. Export it to the host IP that "
                "sandboxes can reach for reverse-connection to the adapter; "
                "without it the sandbox cannot dial back and the rollout aborts."
            )
        self.adapter = ADAPTER_CLS(
            tokenizer=self.tokenizer,
            vllm_url=vllm_url,
            tool_parser=self.tool_parser,
            reasoning_parser=self.reasoning_parser,
            model_profile=self.model_profile,
            fork_threshold_tokens=CONFIG.fork_merge_threshold,
            max_turns_per_sid=CONFIG.max_turns_per_session,
            require_routed_experts=bool(getattr(args, "use_rollout_routing_replay", False)),
        )
        # handler_cancellation=True so a client disconnect cancels the handler
        # coroutine, tearing down the in-flight engine ``/inference/v1/generate``
        # request. Without it a cancelled client leaves an inflight generate that
        # races with the next release_memory_occupation.
        self.app_handle = run_app_in_thread(
            self.adapter.app,
            host=CONFIG.adapter_bind_host,
            port=CONFIG.adapter_port,
            thread_name="anthropic-adapter",
            runner_kwargs={
                "handler_cancellation": True,
                "access_log_class": FilteredAccessLogger,
            },
        )
        public_port = CONFIG.adapter_public_port or self.app_handle.port
        self.adapter_url = f"http://{CONFIG.adapter_public_host}:{public_port}"
        logger.info(
            "[swe_agent_rl] tokenizer=%s adapter=%s max_context_len=%s tool_parser=%s reasoning_parser=%s",
            args.hf_checkpoint,
            self.adapter_url,
            self.max_context_len,
            self.tool_parser,
            self.reasoning_parser,
        )


async def generate(args, base_sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False):
    """Per-sample agent function with wall-clock guard (see rollout_guard_sec)."""
    state = _AdapterService(args)
    protocol = CONFIG.eval_protocol if evaluation else CONFIG.train_protocol
    md = swe.get_metadata(base_sample, protocol)
    instance_id = md["instance_id"]
    if TEMPLATE_MAPPING is not None:
        try:
            md = apply_template_mapping(md, TEMPLATE_MAPPING)
        except TemplateMappingError as error:
            logger.error("[swe_agent_rl] %s: template mapping rejected row: %s", instance_id, error)
            return _abort_result(base_sample, "invalid_agentenv_template_mapping", instance_id)
    # Without a configured manifest, SWE-bench retains its inline grading path.
    # A configured manifest must bind successfully; never fall back on mismatch.
    if protocol == swe.PROTOCOL_SWEBENCH and VERIFIER_SPECS is not None:
        try:
            md = apply_verifier_spec(md, VERIFIER_SPECS)
        except VerifierSpecError as error:
            logger.error("[swe_agent_rl] %s: VerifierSpec rejected row: %s", instance_id, error)
            return _abort_result(base_sample, "invalid_verifier_spec", instance_id)
    if not md["image"] or not md["workdir"]:
        return _abort_result(base_sample, "missing_image_or_workdir", instance_id)
    reason = swe.evaluability_check(md)
    if reason:
        return _abort_result(base_sample, f"unevaluatable:{reason}", instance_id)

    session_id = base_sample.session_id = _session_id(base_sample, instance_id)
    state.adapter.open_session(
        session_id,
        sampling_defaults=sampling_params,
        max_context_tokens=state.max_context_len,
    )
    trace = bind_trace(base_sample) if sandbox_backend() == "agentenv" else None
    t0 = time.time()
    try:
        async with asyncio.timeout(CONFIG.rollout_guard_sec):
            async with boot_agent_sandbox(md["image"], instance_id, md, trace=trace) as sb:
                agent_exit_code = await HARNESS_CLS().run(
                    sb,
                    workdir=md["workdir"],
                    session_id=session_id,
                    adapter_url=state.adapter_url,
                    time_budget_sec=CONFIG.agent_time_budget_sec,
                    prompt=swe.SWE_PROMPT,
                )
                diff_text = await swe.git_diff(sb, md["workdir"])

            eval_result = await swe.run_evaluation(
                md,
                diff_text=diff_text,
                timeout_sec=CONFIG.eval_timeout_sec,
                trace=trace,
            )
            reward = eval_result.reward
            applied_cleanly = eval_result.applied_cleanly
            if eval_result.infra_failure:
                if evaluation:
                    return _abort_result(
                        base_sample,
                        f"verifier_infra_error:{eval_result.reason or 'unknown'}",
                        instance_id,
                    )
                samples = await state.adapter.finish_session(
                    session_id,
                    base_sample=base_sample,
                    reward=0.0,
                    extra_metadata={
                        "instance_id": instance_id,
                        "verifier_spec_id": md.get("verifier_spec_id"),
                        "verifier_status": eval_result.status,
                        "verifier_infra_failure": True,
                        "verifier_reason": eval_result.reason,
                    },
                )
                if not samples:
                    return _abort_result(base_sample, "verifier_infra_error:empty_session", instance_id)
                for sample in samples:
                    sample.reward = 0.0
                    sample.remove_sample = True
                    sample.status = Sample.Status.ABORTED
                return samples
            if evaluation:
                logger.info(
                    "[swe_agent_rl] %s: reward=%.2f applied=%s agent_exit_code=%d elapsed=%.1fs (eval-only)",
                    instance_id,
                    float(reward),
                    bool(applied_cleanly),
                    agent_exit_code,
                    time.time() - t0,
                )
                return _eval_result(
                    base_sample,
                    reward=float(reward),
                    applied_cleanly=bool(applied_cleanly),
                    agent_exit_code=agent_exit_code,
                    instance_id=instance_id,
                )

            samples = await state.adapter.finish_session(
                session_id,
                base_sample=base_sample,
                reward=float(reward),
                extra_metadata={
                    "grading_solved": float(reward) == 1.0,
                    "instance_id": instance_id,
                    "sandbox_template_id": md.get("template_id"),
                    "sandbox_source_image": md.get("source_image"),
                    "verifier_spec_id": md.get("verifier_spec_id"),
                    "verifier_status": eval_result.status,
                    "verifier_infra_failure": False,
                    "verifier_reason": eval_result.reason,
                },
            )
            if not samples:
                return _abort_result(base_sample, "adapter_session_empty", instance_id)

            for s in samples:
                s.metadata = {**(s.metadata or {}), "agent_exit_code": agent_exit_code}
            if agent_exit_code != 0:
                reason = "time budget exceeded" if agent_exit_code < 0 else f"CLI error (exit {agent_exit_code})"
                logger.warning(
                    "[swe_agent_rl] %s: agent_exit_code=%d (%s)",
                    instance_id,
                    agent_exit_code,
                    reason,
                )
            logger.info(
                "[swe_agent_rl] %s: reward=%.2f applied=%s agent_exit_code=%d elapsed=%.1fs segments=%d",
                instance_id,
                float(reward),
                bool(applied_cleanly),
                agent_exit_code,
                time.time() - t0,
                len(samples),
            )
            return samples

    except SandboxAdmissionTimeout as error:
        logger.warning("[swe_agent_rl] %s: preparation admission failed: %s", instance_id, error)
        return _abort_result(base_sample, "preparation_admission_timeout", instance_id)
    except asyncio.TimeoutError:
        _log_timeout_diagnostic(t0, instance_id)
        return _abort_result(base_sample, "wall_clock_timeout", instance_id)
    except Exception as e:
        logger.warning(
            "[swe_agent_rl] %s: rollout failed: %s\n%s",
            instance_id,
            e,
            traceback.format_exc(),
        )
        return _abort_result(base_sample, f"exception:{type(e).__name__}", instance_id)
    finally:
        await state.adapter.drop_session(session_id, wait_timeout=30)  # cleanup only, idempotent
        await asyncio.sleep(10)


def _log_timeout_diagnostic(t0: float, instance_id: str) -> None:
    # Dump pending-task names when the wall-clock guard fires. Must not crash.
    try:
        elapsed = time.time() - t0
        pending = [t for t in asyncio.all_tasks() if not t.done()]
        stuck = []
        for t in pending[:5]:  # cap to avoid log spam
            coro = getattr(t, "_coro", None)
            stuck.append(getattr(coro, "__qualname__", repr(coro)))
        logger.warning(
            "[swe_agent_rl] %s: wall_clock_timeout after %.1fs "
            "(guard=%ds); %d tasks pending; sample of stuck: %s",
            instance_id,
            elapsed,
            CONFIG.rollout_guard_sec,
            len(pending),
            stuck,
        )
    except Exception:  # pragma: no cover - diag must never crash
        pass


def _session_id(sample: Sample, instance_id: str) -> str:
    if sample.session_id:
        return sample.session_id
    if sample.index is not None and sample.group_index is not None:
        return f"cagent-{instance_id}-{sample.index}-{sample.group_index}"
    return f"cagent-{instance_id}-{secrets.token_hex(8)}"


def _abort_result(sample: Sample, reason: str, instance_id: str) -> list[Sample]:
    """Mark ``sample`` aborted in place and return it in the list shape this
    fan-out generate function always yields."""
    # Preserve one identity per attempt, just as normal trajectory segments do.
    if sample.rollout_id is None:
        sample.rollout_id = sample.index
    sample.tokens = [0, 0]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.reward = 0.0
    sample.remove_sample = True
    sample.status = Sample.Status.ABORTED
    sample.metadata = {
        **(sample.metadata or {}),
        "abort_reason": reason,
        "instance_id": instance_id,
    }
    logger.warning("[swe_agent_rl] %s aborted: %s", instance_id, reason)
    return [sample]


def _eval_result(
    sample: Sample,
    *,
    reward: float,
    applied_cleanly: bool,
    agent_exit_code: int | None,
    instance_id: str,
) -> list[Sample]:
    """Eval-path placeholder: only ``reward`` matters for ``eval/sweb``."""

    sample.tokens = [0, 0]
    sample.response = ""
    sample.response_length = 1
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.reward = float(reward)
    sample.remove_sample = True
    sample.status = Sample.Status.COMPLETED
    sample.metadata = {
        **(sample.metadata or {}),
        "instance_id": instance_id,
        "grading_solved": float(reward) == 1.0,
        "applied_cleanly": applied_cleanly,
        "agent_exit_code": agent_exit_code,
    }
    return [sample]
