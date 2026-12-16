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

"""Run a single Pipeline/Gym episode with Vime's native Adapter and samples."""
import asyncio
from dataclasses import asdict, dataclass
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import time
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GymConnection:
    environment_url: str
    protocol: str = "responses"
    harness: str = "pi"
    episode_timeout: float | None = None
    cleanup_timeout: float = 180.0
    poll_interval: float = 5.0
    request_timeout: float = 30.0
    control_token_env: str = "VIME_GYM_CONTROL_TOKEN"
    archive_dir: str = "./gym-episodes"
    eval_alias: str | None = None
    evaluation_progress: bool = False  # Set from Gym discovery, if supported by the task.

    def __post_init__(self):
        parsed = urlsplit(self.environment_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("Gym service URL must be a trusted HTTP origin")
        if parsed.username is not None or parsed.password is not None or parsed.port == 0:
            raise ValueError("Gym service URL must be a trusted HTTP origin")
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise ValueError("Use an origin URL without a path/query")
        if self.protocol not in {"chat", "responses", "anthropic"}:
            raise ValueError("Unsupported Gym model protocol")
        if self.eval_alias is not None:
            error = "eval_alias must be a nonempty label of at most 180 characters"
            if not isinstance(self.eval_alias, str) or not self.eval_alias.strip():
                raise ValueError(error)
            if len(self.eval_alias) > 180 or any(ord(c) < 32 for c in self.eval_alias):
                raise ValueError(error)
        timeouts = (self.cleanup_timeout, self.poll_interval, self.request_timeout)
        if self.episode_timeout is not None:
            timeouts += (self.episode_timeout,)
        for value in timeouts:
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Timeouts must be positive finite numbers")

    @property
    def episode_wait_seconds(self):
        if self.episode_timeout is None:
            raise ValueError("Gym episode receipt timeout is missing; mount the deployment runtime.json "
                             "next to runtime.token or set cann_gym.episode_timeout")
        return self.episode_timeout

    def token(self):
        value = os.environ.get(self.control_token_env)
        filename = os.environ.get(self.control_token_env + "_FILE")
        if value and filename:
            raise ValueError("Set only one Gym control credential value or file")
        if filename:
            try:
                value = Path(filename).read_text().strip()
            except OSError:
                raise ValueError("Cannot read Gym control credential file") from None
        if not value or any(character.isspace() for character in value):
            raise ValueError("Missing Gym control credential: " + self.control_token_env)
        return value


class ProtocolError(ValueError):
    pass


class EpisodeUnavailable(RuntimeError):
    pass


class EpisodeDeadline(TimeoutError):
    pass


def capture_key(request):
    episode = request["episode_id"]
    attempt = episode.get("attempt", 0)
    return episode["rollout_id"] + (f"-a{attempt}" if attempt else "")


def validate_reply(request, result):
    if not isinstance(result, dict):
        raise ProtocolError("Gym reply must be an object")
    if result.get("episode_id") != request["episode_id"] or result.get("task_id") != request["task"]["task_id"]:
        raise ProtocolError("Gym reply identity mismatch")
    if (result.get("result") is None) == (result.get("failure") is None):
        raise ProtocolError("Gym must return exactly one result or failure")
    return result


class GymClient:
    _progress_interval = 60

    def __init__(self, config):
        self.config = config
        self.headers = {"Authorization": "Bearer " + config.token()}
        self.http = None
        self.progress = None  # One client per trial; never reuse evidence across episodes.
        self.progress_confirmed_at = None
        self.progress_conflict = None

    async def __aenter__(self):
        self.http = aiohttp.ClientSession(
            headers=self.headers, trust_env=False,
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout),
        )
        return self

    async def __aexit__(self, *exc):
        await self.http.close()

    async def describe(self):
        _, info = await self._request("GET", self.config.environment_url + "/pipeline/vime-info")
        protocols = {"pi": "responses", "codex": "responses", "claude_code": "anthropic"}
        error = "Gym does not expose a compatible Vime Adapter service"
        if not isinstance(info, dict):
            raise ProtocolError(error)
        version = info.get("adapter_protocol")
        if type(version) is not int or version != 1:
            raise ProtocolError(error)
        protocol = protocols.get(info.get("harness"))
        if protocol is None or info.get("protocol") != protocol:
            raise ProtocolError(error)
        return info

    async def bind(self, key, spec):
        # Retrying an identical PUT is safe; an indeterminate POST is not.
        for attempt in range(3):
            try:
                return await self._request("PUT", self.config.environment_url + "/vime/bindings/" + key, spec)
            except (aiohttp.ClientError, TimeoutError, EpisodeUnavailable):
                if attempt == 2:
                    raise
                await asyncio.sleep(self.config.poll_interval)

    async def prepare_task(self, materials, sample_id, *, deadline):
        payload = {"materials": materials, "sample_id": sample_id}
        if self.config.eval_alias is not None:
            payload["eval_alias"] = self.config.eval_alias
        url = self.config.environment_url + "/pipeline/tasks"
        for attempt in range(1, 11):  # Preparing the same task does not start another episode.
            try:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError("episode deadline reached")
                _, task = await self._request("POST", url, payload, raise_for_status=True,
                    timeout=aiohttp.ClientTimeout(total=min(self.config.request_timeout, remaining)))
                break
            except (asyncio.TimeoutError, TimeoutError, aiohttp.ClientConnectionError, aiohttp.ClientPayloadError,
                    aiohttp.ClientResponseError) as exc:
                if (
                    isinstance(exc, aiohttp.ClientResponseError)
                    and exc.status not in (408, 429)
                    and not 500 <= exc.status < 600
                ):
                    raise ProtocolError(f"POST /pipeline/tasks: sample={sample_id} HTTP {exc.status}") from exc
                delay = self.config.poll_interval * random.uniform(0.5, 1.5)
                if attempt == 10 or time.time() + delay >= deadline:
                    detail = f"POST /pipeline/tasks failed: sample={sample_id} attempt={attempt}"
                    logger.exception("%s", detail)
                    raise EpisodeUnavailable(detail) from exc
                await asyncio.sleep(delay)
        if (not isinstance(task, dict) or not isinstance(task.get("task_id"), dict)
                or not isinstance(task.get("task_input"), dict)):
            raise ProtocolError("Gym task preparation must return a task with task_id and task_input")
        data = task["task_input"].get("task_data")
        if not isinstance(data, dict) or data.get("sample_id") != sample_id:
            raise ProtocolError("Gym prepared task does not match the trial")
        return task

    async def close_binding(self, key):
        for attempt in range(3):
            try:
                _, result = await self._request("DELETE", self.config.environment_url + "/vime/bindings/" + key)
                return result
            except (aiohttp.ClientError, TimeoutError, EpisodeUnavailable):
                if attempt == 2:
                    raise
                await asyncio.sleep(self.config.poll_interval)

    async def wait(self, request, deadline):
        url = self.config.environment_url + "/episodes/" + capture_key(request)
        while time.time() < deadline:
            try:
                receipt = await self._read_receipt(url, request)
            except (aiohttp.ClientError, TimeoutError):
                pass
            else:
                if receipt is not None:
                    return receipt
            await asyncio.sleep(min(self.config.poll_interval, max(0, deadline - time.time())))
        raise EpisodeUnavailable("Episode reconciliation budget exhausted")

    async def refresh_progress(self, request):
        if self.progress_conflict:
            return False
        key = capture_key(request)
        revision = self.progress["revision"] if self.progress else ""
        url = f"{self.config.environment_url}/episodes/{key}/evaluation-progress?previous={revision}"
        try:
            status, view = await self._request("GET", url, return_error_status=409,
                                              timeout=aiohttp.ClientTimeout(total=min(5, self.config.request_timeout)))
        except (
            EpisodeUnavailable, asyncio.TimeoutError, TimeoutError,
            aiohttp.ClientConnectionError, aiohttp.ClientPayloadError,
        ):
            return False  # Keep the last confirmed snapshot during a transport outage.
        if status == 409:
            self.progress_conflict = f"GET evaluation-progress: HTTP 409 {view}".rstrip()
            self.progress = self.progress_confirmed_at = None
            logger.error("Gym evaluation evidence rejected: episode=%s; %s", key, self.progress_conflict)
            return False
        if status == 202 or view is None:
            return False
        if (not isinstance(view, dict) or view.get("sample_id") != key
                or not re.fullmatch("[a-f0-9]{64}", str(view.get("revision", "")))):
            raise ProtocolError("Gym evaluation progress identity/revision mismatch")
        if view["revision"] != revision:
            attempts = view.get("attempts")
            if not isinstance(attempts, list):
                raise ProtocolError("Incomplete Gym evaluation progress")
            if any(not isinstance(row, dict) or not isinstance(row.get("key"), str) for row in attempts):
                raise ProtocolError("Gym evaluation progress attempts must have string keys")
            if self.progress:
                old = self.progress
                current = {a["key"]: a for a in attempts}
                if any(a.get("evidence") and current.get(a["key"]) != a for a in old["attempts"]):
                    raise ProtocolError("Previously confirmed Gym evidence disappeared or changed")
            self.progress = view
        self.progress_confirmed_at = time.time()
        return True

    async def run(self, request, deadline):
        async def observe():
            while not run.done():
                await asyncio.sleep(self._progress_interval)
                if not run.done():
                    await self.refresh_progress(request)

        run = asyncio.create_task(self._run(request, deadline))
        observe_progress = self.config.harness == "pi" and self.config.evaluation_progress
        observer = asyncio.create_task(observe()) if observe_progress else None
        tasks = (run, observer) if observer is not None else (run,)
        try:
            done, _ = await asyncio.wait(tasks, timeout=max(0, deadline - time.time()),
                                         return_when=asyncio.FIRST_COMPLETED)
            if not done:
                raise EpisodeDeadline("Episode wall-time deadline reached")
            if observer in done:
                observer.result()  # Identity or evidence corruption is not a transport outage.
            return await run
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def cancel(self, request, *, reason="shutdown"):
        if reason not in {"episode_deadline", "shutdown"}:
            raise ValueError("Unknown episode cancellation reason")
        key = capture_key(request)
        try:
            status, result = await self._request(
                "POST", self.config.environment_url + "/episodes/" + key + "/cancel", {"reason": reason},
                return_error_status=404)
            if status == 404:
                return None
            if status == 200:
                return validate_reply(request, result)
        except (aiohttp.ClientError, TimeoutError, EpisodeUnavailable):
            pass
        return await self.wait(request, time.time() + self.config.cleanup_timeout)

    async def _request(self, method, url, payload=None, *, return_error_status=None, **options):
        async with self.http.request(method, url, json=payload, allow_redirects=False, **options) as reply:
            if reply.status == return_error_status:
                return reply.status, await reply.text()
            if reply.status >= 400:
                if reply.status in {400, 401, 403, 409, 422}:
                    raise ProtocolError(f"Gym {method} contract rejected: HTTP {reply.status}")
                raise EpisodeUnavailable(f"Gym {method} failed: HTTP {reply.status}")
            return reply.status, await reply.json()

    async def _read_receipt(self, url, request):
        async with self.http.get(url, allow_redirects=False) as reply:
            if reply.status == 200:
                return validate_reply(request, await reply.json())
            if reply.status in {401, 403}:
                raise ProtocolError("Episode receipt authentication failed")
            if reply.status == 202:
                state = (await reply.json()).get("state")
                if state == "unknown_after_restart":
                    raise EpisodeUnavailable("Gym restarted with an unresolved episode")
            elif reply.status != 404 and reply.status < 500:
                raise ProtocolError(f"Unexpected receipt status: {reply.status}")
        return None

    async def _run(self, request, deadline):
        try:
            status, result = await self._request("POST", self.config.environment_url + "/run", request)
            if status == 200:
                return validate_reply(request, result)
        except (aiohttp.ClientError, TimeoutError, EpisodeUnavailable):
            pass  # The original POST may have been accepted. Query the same key.
        return await self.wait(request, deadline)


async def _cancel_episode(client, request, record, *, reason="shutdown", strict_protocol=False):
    """Cancellation is best-effort; keep the original episode failure visible."""
    record["cancel_attempted"] = True
    try:
        reply = await client.cancel(request, reason=reason)
    except Exception as error:
        if strict_protocol and isinstance(error, ProtocolError):
            raise
        record["cancel_unconfirmed"] = True
        record["unresolved"] = type(error).__name__
        warning = f"{type(error).__name__}: {error}"
        record.setdefault("cancel_warnings", []).append(warning)
        logger.warning("Gym cancellation unconfirmed: episode=%s; %s", capture_key(request), warning)
        reply = None
    else:
        if reply is None:
            record["cancel_not_found"] = True
    return reply


async def _close_binding(client, key, record):
    """A lost cleanup receipt must not erase a settled score and local tokens."""
    warning = None
    try:
        binding = await client.close_binding(key)
    except (EpisodeUnavailable, aiohttp.ClientError, TimeoutError) as error:
        binding = {"state": "unconfirmed"}
        warning = f"{type(error).__name__}: {error}"
    else:
        if not isinstance(binding, dict):
            raise ProtocolError("Model binding closure reply must be an object")
        if binding.get("state") != "closed":
            warning = f"Unconfirmed binding state: {binding.get('state')!r}"
    record["binding"] = binding
    record["binding_unconfirmed"] = binding.get("state") != "closed"
    if warning:
        record.setdefault("binding_close_warnings", []).append(warning)
        logger.warning("Gym binding close unconfirmed: episode=%s; %s", key, warning)
    return binding


def archive(folder, key, record):
    path = Path(folder) / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    if path.exists():
        raise FileExistsError("Episode archive is immutable: " + key)
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _unscored_trajectory(samples):
    """Keep raw, aligned segments in the receipt, not in the training batch."""
    trajectory = []
    for segment in samples:
        if not 0 < segment.response_length <= len(segment.tokens):
            continue
        logprobs, mask = segment.rollout_log_probs, segment.loss_mask
        if logprobs is None or mask is None:
            continue
        if not len(logprobs) == len(mask) == segment.response_length or not all(map(math.isfinite, logprobs)):
            continue
        trajectory.append({"tokens": segment.tokens, "response_length": segment.response_length,
                           "rollout_log_probs": logprobs, "loss_mask": mask})
    return trajectory


class _Episode:
    """State passed to a task's optional settlement callback."""

    def __init__(self, config, client, runtime, sample, request, record):
        self.config, self.client, self.runtime = config, client, runtime
        self.sample, self.request, self.record = sample, request, record
        self.key = capture_key(request)
        self.reply = self.samples = None
        self.deadline_expired = False
        self.archive_unscored = False

    async def close_binding(self):
        return await _close_binding(self.client, self.key, self.record)

    def training_metadata(self, result, gym_reward, closed):
        return {
            "gym_episode": self.key, "gym_reward": gym_reward,
            "gym_receipt_path": str(Path(self.config.archive_dir) / "receipts" / (self.key + ".json")),
            "gym_execution": result.get("execution"),
            "gym_mask_sample": result.get("mask_sample"),
            "gym_delivery_failed": (bool(closed.get("delivery_failed")) if closed.get("state") == "closed" else None),
            "gym_binding_unconfirmed": closed.get("state") != "closed",
            "gym_resource_cleanup": result.get("resource_cleanup"),
        }

    async def finish(self, reward, metadata):
        self.samples = await self.runtime.finish(self.key, self.sample, reward, metadata)
        if not self.samples or not any(sum(s.loss_mask or []) for s in self.samples):
            raise ProtocolError("Episode has no recorded trainable tokens")
        for segment in self.samples:
            segment.metadata = dict(self.sample.metadata or {}) | dict(segment.metadata or {}) | {
                "gym_episode": self.key, "gym_valid": True,
            }
        return self.samples


async def _settle_scalar(episode):
    reply = episode.reply or {}
    result = reply.get("result")
    if not isinstance(result, dict):
        failure = reply.get("failure") or {}
        raise EpisodeUnavailable("Gym episode failed: " + str(failure.get("failure_reason", "missing result")))
    reward = result.get("reward")
    if isinstance(reward, bool) or not isinstance(reward, (int, float)) or not math.isfinite(reward):
        raise ProtocolError("Gym reward must be a finite number")
    closed = await episode.close_binding()
    samples = await episode.finish(reward, episode.training_metadata(result, reward, closed))
    episode.record.update(reward=reward, gym_reward=reward)
    return samples


async def _run_bound_episode(episode, deadline, *, allow_unscored):
    client, request, record = episode.client, episode.request, episode.record
    config, runtime, key = episode.config, episode.runtime, episode.key
    try:
        episode.reply = await client.run(request, deadline)
    except (EpisodeUnavailable, TimeoutError) as error:
        record["stop_reason"] = str(error)
        episode.deadline_expired = isinstance(error, EpisodeDeadline) or time.time() >= deadline
        if episode.deadline_expired:
            # Freeze local tokens before waiting on Gym to cancel or settle.
            await runtime.invoke("shutdown_session", key)
        episode.reply = await _cancel_episode(
            client, request, record, reason="episode_deadline",
            strict_protocol=episode.deadline_expired and config.evaluation_progress,
        )
        if episode.reply is None and not record.get("cancel_not_found"):
            # The original POST may already have taken effect. Do not issue another one.
            try:
                episode.reply = await client.wait(request, time.time() + config.request_timeout)
            except (EpisodeUnavailable, aiohttp.ClientError, TimeoutError) as failure:
                record["reconciliation_error"] = f"{type(failure).__name__}: {failure}"
        if episode.reply is None and not (allow_unscored and episode.deadline_expired):
            raise


async def _archive_failed_trajectory(episode):
    record, key = episode.record, episode.key
    try:
        if episode.samples is None:
            episode.samples = await episode.runtime.finish(key, episode.sample, None, {})
        record["unscored_trajectory"] = _unscored_trajectory(episode.samples)
    except Exception as error:
        record["trajectory_archive_error"] = f"{type(error).__name__}: {error}"
        logger.warning("Could not export unscored Gym trajectory: episode=%s; %s", key, error)


async def _cleanup_episode(episode, opened, run_attempted):
    client, request, record = episode.client, episode.request, episode.record
    runtime, key = episode.runtime, episode.key
    try:
        if hasattr(runtime, "transcript_paths"):
            record["transcript"] = runtime.transcript_paths(key)
        if not opened:
            return
        if run_attempted and episode.reply is None and not record.get("cancel_attempted"):
            cancel_reply = await asyncio.shield(_cancel_episode(client, request, record))
            if cancel_reply is not None:
                record["cancel_reply"] = cancel_reply
        if record.get("binding", {}).get("state") != "closed":
            try:
                await asyncio.shield(episode.close_binding())
            except ProtocolError as error:
                record["binding_unconfirmed"] = True
                logger.warning("Gym binding cleanup rejected: episode=%s; %s", key, error)
        await asyncio.shield(runtime.discard(key))
    except BaseException as error:
        record["cleanup_error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        if getattr(client, "progress_conflict", None):
            record["progress_conflict"] = client.progress_conflict
        record["finished_at"] = time.time()
        archive(Path(episode.config.archive_dir) / "receipts", key, record)


async def run_episode(sample, sampling, config, runtime, *, prepare, settle=None, evaluation=False,
                      client_factory=GymClient, episode_id=None, prepare_deadline=None):
    """Run once; prepare returns a Gym task, settle may export samples via episode.finish.

    prepare(client, sample_id, *, deadline) is the only required task callback.
    Without settle, train on the finite native Gym reward, never a synthetic zero.
    """
    if episode_id is None:
        episode_id = {"rollout_id": ("eval-" if evaluation else "train-") + uuid4().hex, "attempt": 0}
    if prepare_deadline is None:
        prepare_deadline = time.time() + config.episode_wait_seconds
    key = capture_key({"episode_id": episode_id})
    async with client_factory(config) as client:
        task = await prepare(client, key, deadline=prepare_deadline)
        request = {"episode_id": episode_id, "task": task}
        record = {"request": request, "state": "opening", "started_at": time.time(),
                  "sampling": dict(sampling), "config": asdict(config), "evaluation": evaluation}
        episode = _Episode(config, client, runtime, sample, request, record)
        opened = False
        run_attempted = False
        try:
            await runtime.open(key, sampling, sampling.get("_context_limit", 0))
            opened = True
            wait_seconds = config.episode_wait_seconds
            await client.bind(key, {
                "sid": key, "protocol": config.protocol, "adapter_url": runtime.advertised_url,
                "deadline": time.time() + wait_seconds,
                "sampling": {k: sampling[k] for k in ("temperature", "top_p", "top_k") if k in sampling},
            })
            record["state"] = "submitted"
            run_attempted = True
            allow_unscored = settle is not None and (config.evaluation_progress or not evaluation)
            await _run_bound_episode(episode, time.time() + wait_seconds, allow_unscored=allow_unscored)
            record["reply"] = episode.reply
            result = await (settle or _settle_scalar)(episode)
            record["state"] = "completed"
            return result
        except (ProtocolError, EpisodeUnavailable, aiohttp.ClientError, TimeoutError) as error:
            record.update(state="failed", reason=str(error))
            if episode.deadline_expired or episode.archive_unscored:
                await _archive_failed_trajectory(episode)
            raise
        except BaseException as error:
            record.update(state="cancelled" if isinstance(error, asyncio.CancelledError) else "failed",
                          reason=str(error), error_type=type(error).__name__)
            raise
        finally:
            await _cleanup_episode(episode, opened, run_attempted)
