"""Claude Code harness."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path

from vime.agent.sandbox import Sandbox

from .common import BaseHarness, HarnessContext, install_npm_cli, run_agent


class ClaudeCodeHarness(BaseHarness):
    name = "claude_code"
    version = "2.1.296"

    # host paths + CLI knobs, all under the agent-layer VIME_AGENT_* prefix
    node_tarball_env = "VIME_AGENT_NODE_TARBALL"
    cli_tarball_env = "VIME_AGENT_CC_TARBALL"
    native_tarball_env = "VIME_AGENT_CC_NATIVE_TARBALL"
    extra_args_env = "VIME_AGENT_CC_EXTRA_ARGS"
    extra_envs_env = "VIME_AGENT_CC_EXTRA_ENVS"
    tools_env = "VIME_AGENT_CC_TOOLS"
    max_output_tokens_env = "VIME_AGENT_CC_MAX_OUTPUT_TOKENS"
    default_tools = "Read,Edit,Write,Bash,Agent"
    max_compactions_env = "VIME_AGENT_CC_MAX_COMPACTIONS"

    launch_flags = (
        "--permission-mode bypassPermissions "
        "--output-format stream-json --include-partial-messages "
        "--include-hook-events --verbose"
    )

    static_env = {
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    }

    async def install_cli(self, sb: Sandbox) -> None:
        harness_bin = await self._link_harness_volume(sb)
        expected = f"{self.version} (Claude Code)"
        check_version = (
            'version=$(/usr/local/bin/claude --version) && '
            'printf "%s\\n" "$version" && '
            f'test "$version" = {shlex.quote(expected)}'
        )
        exit_code, installed_version, _ = await sb.exec(
            check_version,
            user="root",
            timeout=30,
            check=False,
        )
        if exit_code == 0:
            return
        if harness_bin:
            raise RuntimeError(
                f"claude from the harness volume is unusable ({harness_bin}): "
                f"/usr/local/bin/claude --version returned exit={exit_code}; expected {expected}. "
                "Check VIME_AGENT_HARNESS_VOLUME and the volume contents."
            )
        if archive := os.environ.get(self.native_tarball_env):
            await sb.write_file("/tmp/claude-native.tgz", Path(archive))
            await sb.exec(
                "set -e; mkdir -p /opt/claude-code /usr/local/bin; "
                "tar xzf /tmp/claude-native.tgz -C /opt/claude-code --strip-components=1; "
                "ln -sf /opt/claude-code/claude /usr/local/bin/claude; " + check_version,
                user="root",
                timeout=180,
                check=True,
            )
            return
        missing = [name for name in (self.node_tarball_env, self.cli_tarball_env) if not os.environ.get(name)]
        if missing:
            raise RuntimeError(
                f"Claude Code {self.version} is required (found {installed_version.strip() or 'no working CLI'}). "
                f"Set {self.native_tarball_env} or supply the missing archives: {', '.join(missing)}"
            )
        await install_npm_cli(
            sb,
            node_runtime=Path(os.environ[self.node_tarball_env]),
            npm_package=Path(os.environ[self.cli_tarball_env]),
            check_cmd=check_version,
        )

    async def write_config(self, sb: Sandbox, ctx: HarnessContext) -> None:
        """Pre-ack bypass-permissions so claude-code starts headless."""
        limit = int(os.environ.get(self.max_compactions_env, "-1"))
        if limit < -1:
            raise ValueError(f"{self.max_compactions_env} must be -1 or nonnegative")
        directory = f"{ctx.workdir}/.harness"
        hook_path = "/tmp/slime-claude-compaction.py"
        await sb.write_file(hook_path, Path(__file__).with_name("compaction.py"))
        command = f"python3 {hook_path} {shlex.quote(directory)} {limit}"
        settings = json.dumps(
            {
                "hasCompletedOnboarding": True,
                "bypassPermissionsModeAccepted": True,
                "hooks": {
                    event: [{"hooks": [{"type": "command", "command": command, "timeout": 10}]}]
                    for event in ("PreCompact", "PostCompact")
                },
            }
        )
        await sb.exec(
            "mkdir -p /home/agent/.claude && "
            f"echo {shlex.quote(settings)} "
            "| tee /home/agent/.claude.json /home/agent/.claude/settings.json > /dev/null && "
            "chown -R agent:agent /home/agent/.claude /home/agent/.claude.json",
            user="root",
            check=True,
            timeout=60,
        )

    async def launch_and_wait(self, sb: Sandbox, ctx: HarnessContext, prompt: str, time_budget_sec: int) -> int:
        cmd = f"/usr/local/bin/claude -p {shlex.quote(prompt)} {self.launch_flags}"
        tools = os.environ.get(self.tools_env, "").strip()
        if not tools:
            tools = self.default_tools
        if tools:
            cmd = f"{cmd} --tools {shlex.quote(tools)}"
        extra = os.environ.get(self.extra_args_env, "").strip()
        if extra:
            cmd = f"{cmd} {extra}"
        env = {
            "ANTHROPIC_BASE_URL": ctx.adapter_url,
            "ANTHROPIC_AUTH_TOKEN": ctx.session_id,
            "ANTHROPIC_MODEL": ctx.model_label,
            **self.static_env,
        }
        context_window = int(ctx.max_context_tokens or os.environ.get("VIME_AGENT_MAX_CONTEXT_TOKENS", "65536"))
        if context_window > 0:
            env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = os.environ.get(
                "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
                str(context_window),
            )
            env["CLAUDE_AUTOCOMPACT_PCT_OVERRIDE"] = os.environ.get(
                "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE",
                "80",
            )
        max_output_tokens = os.environ.get(self.max_output_tokens_env, "").strip()
        if max_output_tokens:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = max_output_tokens
        extra_envs = os.environ.get(self.extra_envs_env, "").strip()
        if extra_envs:
            env.update(json.loads(extra_envs))
        directory = shlex.quote(f"{ctx.workdir}/.harness")
        # The detached launcher stays alive to write its normal completion
        # marker when the compaction hook stops only the CLI child.
        cmd = (
            f'printf \'%s\\n\' \'{{"attempts":0,"count":0,"limit_reached":false}}\' '
            f"> {directory}/compaction.json; {cmd} &\n"
            f"slime_cli_pid=$!\nprintf '%s\\n' \"$slime_cli_pid\" > {directory}/cli.pid\n"
            'wait "$slime_cli_pid"'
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
        # to the image's own claude or to the tarball installation.
        code, out, _ = await sb.exec(
            "found=$(command -v claude || true); "
            f'if [ -n "$found" ] && ! [ "$found" -ef {shlex.quote(harness_bin)}/claude ]; then echo preinstalled; '
            f"elif [ ! -e {shlex.quote(harness_bin)}/claude ]; then echo missing; "
            "else echo ok; fi",
            user="root", timeout=30, check=False,
        )
        state = out.strip().splitlines()[-1] if out.strip() else ""
        if state == "preinstalled":
            raise RuntimeError(
                "the sandbox image already provides claude; unset VIME_AGENT_HARNESS_VOLUME "
                f"instead of mounting the harness volume at {mount[0]}"
            )
        if state != "ok":
            raise RuntimeError(
                f"harness volume mounted at {mount[0]} has no bin/claude "
                f"(check returned {state or 'no output'}); build it with scripts/agentenv/harness_volume.sh"
            )
        await sb.exec(
            "mkdir -p /usr/local/bin && "
            f"ln -sf {shlex.quote(harness_bin)}/claude /usr/local/bin/claude",
            user="root", check=True, timeout=30,
        )
        return harness_bin
