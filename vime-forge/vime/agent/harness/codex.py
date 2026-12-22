"""Codex harness.

Two non-obvious bits: the provider base_url must be inline in the TOML (Codex
only honours env vars for the default OpenAI provider), and the config is written
via a base64 round-trip to dodge shell-quoting traps.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shlex
from pathlib import Path

from vime.agent.sandbox import Sandbox

from .common import BaseHarness, HarnessContext, install_npm_cli, run_agent
from .common import _artifact_base_url, _fetch_cli_tarball_via_http


class CodexHarness(BaseHarness):
    name = "codex"

    # host paths + CLI knobs, all under the agent-layer VIME_AGENT_* prefix
    node_tarball_env = "VIME_AGENT_NODE_TARBALL"
    cli_tarball_env = "VIME_AGENT_CODEX_TARBALL"
    native_tarball_env = "VIME_AGENT_CODEX_NATIVE_TARBALL"
    extra_args_env = "VIME_AGENT_CODEX_EXTRA_ARGS"
    extra_envs_env = "VIME_AGENT_CODEX_EXTRA_ENVS"
    context_window_env = "VIME_AGENT_MAX_CONTEXT_TOKENS"
    context_reserve_tokens_env = "VIME_AGENT_CODEX_CONTEXT_RESERVE_TOKENS"
    auto_compact_tokens_env = "VIME_AGENT_CODEX_AUTO_COMPACT_TOKENS"
    max_compactions_env = "VIME_AGENT_CODEX_MAX_COMPACTIONS"
    context_window_env = "VIME_AGENT_CODEX_CONTEXT_WINDOW"
    compact_token_limit_env = "VIME_AGENT_CODEX_COMPACT_TOKEN_LIMIT"

    # static flags after ``codex exec``; --skip-git-repo-check lets it run in
    # workdirs whose git check is brittle (e.g. shallow clones)
    # The outer Sandbox owns isolation. Codex's nested bwrap cannot run inside
    # an unprivileged PRoot sandbox. Never use this harness directly on the host.
    exec_flags = (
        "--skip-git-repo-check --dangerously-bypass-approvals-and-sandbox --dangerously-bypass-hook-trust --json"
    )

    # config.toml written into the sandbox. base_url MUST be inline here (Codex
    # only honours env vars for the default OpenAI provider). {model} / {base_url}
    # are filled per run in write_config; the rest is fixed wiring.
    config_toml = (
        'model = "{model}"\n'
        'model_provider = "vime"\n'
        'web_search = "disabled"\n'
        'model_reasoning_effort = "medium"\n'
        "\n"
        "[model_providers.vime]\n"
        'name = "vime"\n'
        'base_url = "{base_url}"\n'
        'env_key = "OPENAI_API_KEY"\n'
        'wire_api = "responses"\n'
        "requires_openai_auth = false\n"
        "supports_websockets = false\n"
        "\n[features]\n"
        "multi_agent = false\n"
    )

    async def install_cli(self, sb: Sandbox) -> None:
        harness_bin = await self._link_harness_volume(sb)
        expected = os.environ.get("VIME_AGENT_CODEX_VERSION", "").strip()
        if not expected and not harness_bin:
            # Without a volume the npm package name stays the version contract:
            # a preinstalled CLI that already matches it is reused, not reinstalled.
            match = re.search(r"-(\d+\.\d+\.\d+)\.tgz$", os.environ.get(self.cli_tarball_env, ""))
            expected = match.group(1) if match else ""
        if expected or harness_bin:
            code, out, _ = await sb.exec(
                "command -v codex >/dev/null 2>&1 && codex --version",
                user="root", timeout=30, check=False,
            )
            if code == 0 and (not expected or out.strip().split()[-1:] == [expected]):
                return
            if harness_bin:
                # The volume is the configured source of the CLI: do not fall
                # back to tarballs that this deployment does not ship.
                raise RuntimeError(
                    f"codex from the harness volume is unusable ({harness_bin}): codex --version "
                    f"returned exit={code}, output={out.strip()!r}; expected {expected or 'any version'}. "
                    "Check VIME_AGENT_HARNESS_VOLUME and VIME_AGENT_CODEX_VERSION."
                )
        check_cmd = "codex --version"
        if expected:
            check_cmd += f" | grep -Eq {shlex.quote('(^| )' + re.escape(expected) + '$')}"
        archive = os.environ.get(self.native_tarball_env)
        if archive:
            await self._install_native_cli(sb, archive, check_cmd)
            return
        await self._install_npm_cli(sb, check_cmd)

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        limit = int(os.environ.get(self.max_compactions_env, "-1"))
        if limit < -1:
            raise ValueError(f"{self.max_compactions_env} must be -1 or nonnegative")
        context_window = int(
            os.environ.get(self.context_window_env)
            or ctx.max_context_tokens
            or os.environ.get("VIME_AGENT_MAX_CONTEXT_TOKENS", "0")
        )
        context_config = ""
        if context_window > 0:
            configured_reserve = os.environ.get(self.context_reserve_tokens_env, "").strip()
            context_reserve = (
                int(configured_reserve)
                if configured_reserve
                else 0 if os.environ.get(self.context_window_env) else min(1024, max(1, context_window // 10))
            )
            if not 0 <= context_reserve < context_window:
                raise ValueError(
                    f"{self.context_reserve_tokens_env} must be between 0 and "
                    f"model context - 1 ({context_window - 1}), got {context_reserve}"
                )
            advertised_context = context_window - context_reserve
            configured_compact = (
                os.environ.get(self.compact_token_limit_env) or os.environ.get(self.auto_compact_tokens_env, "")
            ).strip()
            auto_compact = (
                int(configured_compact)
                if configured_compact
                else max(1, advertised_context * 80 // 100)
            )
            if not 0 < auto_compact < advertised_context:
                raise ValueError(
                    f"{self.auto_compact_tokens_env} must be between 1 and "
                    f"advertised model context - 1 ({advertised_context - 1}), got {auto_compact}"
                )
            context_config = (
                f"model_context_window = {advertised_context}\n"
                f"model_auto_compact_token_limit = {auto_compact}\n"
            )
        toml = context_config + self.config_toml.format(
            model=ctx.model_label,
            base_url=f"{ctx.adapter_url}/v1",
        )
        toml_b64 = base64.b64encode(toml.encode("utf-8")).decode("ascii")
        await sb.exec(
            "mkdir -p /home/agent/.codex && "
            # base64 round-trip avoids any single-quote / heredoc shell-quoting trap
            f"echo {shlex.quote(toml_b64)} | base64 -d > /home/agent/.codex/config.toml && "
            "chown -R agent:agent /home/agent/.codex",
            user="root",
            check=True,
            timeout=60,
        )
        hook_path = "/tmp/slime-codex-compaction.py"
        await sb.write_file(hook_path, Path(__file__).with_name("compaction.py"))
        command = f"python3 {hook_path} {shlex.quote(ctx.workdir + '/.harness')} {limit} json"
        await sb.write_file(
            "/home/agent/.codex/hooks.json",
            json.dumps(
                {
                    "hooks": {
                        event: [{"hooks": [{"type": "command", "command": command, "timeout": 10}]}]
                        for event in ("PreCompact", "PostCompact")
                    }
                }
            ),
        )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        # ``codex exec`` is the non-interactive entrypoint
        cmd = f"codex exec {self.exec_flags} {shlex.quote(prompt)}"
        extra = os.environ.get(self.extra_args_env, "").strip()
        if extra:
            cmd = f"{cmd} {extra}"
        env = {
            # Codex propagates OPENAI_API_KEY into Authorization: Bearer; the
            # vime adapter resolves the sid from that header.
            "OPENAI_API_KEY": ctx.session_id,
            "OPENAI_BASE_URL": f"{ctx.adapter_url}/v1",
        }
        # extra env vars as a JSON object, merged last so callers can override
        # the defaults above
        extra_envs = os.environ.get(self.extra_envs_env, "").strip()
        if extra_envs:
            env.update(json.loads(extra_envs))
        directory = shlex.quote(f"{ctx.workdir}/.harness")
        cmd = (
            f'printf \'%s\\n\' \'{{"attempts":0,"count":0,"limit_reached":false}}\' '
            f"> {directory}/compaction.json; {cmd}"
        )
        return await run_agent(sb, workdir=ctx.workdir, start_cmd=cmd, env=env, time_budget_sec=time_budget_sec)

    async def collect_metrics(self, sb: Sandbox, *, workdir: str) -> dict[str, int | float]:
        contents = await sb.read_file(f"{workdir}/.harness/compaction.json")
        if not contents.strip():
            return {}
        state = json.loads(contents)
        return {
            "compact_count": int(state.get("count", 0)),
            "compact_attempts": int(state.get("attempts", 0)),
            "compact_limit_reached": int(state.get("limit_reached", False)),
        }

    async def _link_harness_volume(self, sb: Sandbox) -> str | None:
        # Only the E2B/AgentENV backend mounts the volume: read the per-sandbox
        # state so a Harbor sandbox still falls back to the tarball path.
        mount = getattr(sb, "harness_volume", None)
        if not mount:
            return None
        harness_bin = f"{mount[0]}/bin"
        # The volume is the only source of the CLI: fail rather than fall back
        # to the image's own codex or to the tarball installation.
        code, out, _ = await sb.exec(
            "found=$(command -v codex || true); "
            f'if [ -n "$found" ] && ! [ "$found" -ef {shlex.quote(harness_bin)}/codex ]; then echo preinstalled; '
            f"elif [ ! -e {shlex.quote(harness_bin)}/codex ]; then echo missing; "
            "else echo ok; fi",
            user="root", timeout=30, check=False,
        )
        state = out.strip().splitlines()[-1] if out.strip() else ""
        if state == "preinstalled":
            raise RuntimeError(
                "the sandbox image already provides codex; unset VIME_AGENT_HARNESS_VOLUME "
                f"instead of mounting the harness volume at {mount[0]}"
            )
        if state != "ok":
            raise RuntimeError(
                f"harness volume mounted at {mount[0]} has no bin/codex "
                f"(check returned {state or 'no output'}); build it with scripts/agentenv/harness_volume.sh"
            )
        # Link only what the volume ships: a dangling link would shadow the image's own tool.
        await sb.exec(
            "mkdir -p /usr/local/bin && for tool in node npm npx codex rg; do "
            f"if [ -e {shlex.quote(harness_bin)}/$tool ]; then "
            f"ln -sf {shlex.quote(harness_bin)}/$tool /usr/local/bin/$tool; fi; done",
            user="root", check=True, timeout=30,
        )
        return harness_bin

    async def _install_native_cli(self, sb: Sandbox, archive: str, check_cmd: str) -> None:
        # Official @openai/codex platform npm archive: keep the sibling
        # resources/tools beside bin/codex. This is an offline install and
        # needs neither Node nor an npm optional-dependency download.
        archive_path = Path(archive)
        base_url = _artifact_base_url()
        destination = "/tmp/codex-native.tgz"
        if not (base_url and await _fetch_cli_tarball_via_http(sb, base_url, archive_path, destination)):
            await sb.write_file(destination, archive_path)
        await sb.exec(
            "mkdir -p /opt/codex /usr/local/bin && "
            "tar xzf /tmp/codex-native.tgz -C /opt/codex --strip-components=3 && "
            "ln -sf /opt/codex/bin/codex /usr/local/bin/codex && "
            "ln -sf /opt/codex/codex-path/rg /usr/local/bin/rg && " + check_cmd,
            user="root",
            timeout=180,
            check=True,
        )

    async def _install_npm_cli(self, sb: Sandbox, check_cmd: str) -> None:
        missing = [key for key in (self.node_tarball_env, self.cli_tarball_env) if not os.environ.get(key)]
        if missing:
            raise RuntimeError(
                "Codex installation requires VIME_AGENT_CODEX_NATIVE_TARBALL, "
                "or VIME_AGENT_HARNESS_VOLUME with a prebuilt harness volume, "
                "or the npm offline package: " + ", ".join(missing)
            )
        await install_npm_cli(
            sb,
            node_runtime=Path(os.environ[self.node_tarball_env]),
            npm_package=Path(os.environ[self.cli_tarball_env]),
            check_cmd=check_cmd,
        )
