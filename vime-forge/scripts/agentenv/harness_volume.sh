#!/usr/bin/env bash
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

# Build one shared read-only volume for AgentENV task sandboxes with the aenv CLI.
# The volume holds the native Codex binary, and optionally the Claude Code binary, so
# a run mounts one read-only toolchain instead of installing it per sandbox. The
# training side mounts it through VIME_AGENT_HARNESS_VOLUME=<MOUNT>=<BASE>.

set -eu

AENV=${AENV:-aenv}
TASKS=${TASKS:-}
VIME_AGENT_CODEX_NATIVE_TARBALL=${VIME_AGENT_CODEX_NATIVE_TARBALL:-}
VIME_AGENT_CODEX_VERSION=${VIME_AGENT_CODEX_VERSION:-}
VIME_AGENT_CC_NATIVE_TARBALL=${VIME_AGENT_CC_NATIVE_TARBALL:-}
CC_VERSION=${CC_VERSION:-2.1.296}
MOUNT=${MOUNT:-/opt/harness}
SEED=${SEED:-codex-seed}
BASE=${BASE:-codex-base}
SAMPLE=${SAMPLE:-8}
UUID_RE=[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}
SBX=

usage() {
    cat <<EOF
Usage: harness_volume.sh build [TEMPLATE]   create the read-only volume; once per Codex version
       harness_volume.sh check [TEMPLATE..] mount the volume in task sandboxes and verify Codex runs
       harness_volume.sh all                build, then check

TEMPLATE is a task sandbox template. Without it, templates are read from TASKS
(the bundle's agentenv_templates.jsonl, or a JSON array with template_id /
old_template_id fields).

Required: VIME_AGENT_CODEX_NATIVE_TARBALL, the official Codex platform .tgz.

Optional (defaults): AENV=aenv, TASKS=, VIME_AGENT_CODEX_VERSION=<derived from the
package name>, VIME_AGENT_CC_NATIVE_TARBALL=, CC_VERSION=2.1.296, MOUNT=/opt/harness,
SEED=codex-seed, BASE=codex-base, SAMPLE=8. When VIME_AGENT_CC_NATIVE_TARBALL is set, its
claude binary (Claude Code $CC_VERSION) is also put at bin/claude and verified by check.

SEED is the writable volume build installs into; BASE is the read-only volume training
mounts. Use new SEED and BASE names for a new Codex version.
EOF
}

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

cleanup() {
    if [ -n "$SBX" ]; then
        "$AENV" delete "$SBX" >/dev/null 2>&1 || true
        SBX=
    fi
}

preflight() {
    command -v "$AENV" >/dev/null 2>&1 || fail "aenv is not installed or not on PATH"
    "$AENV" volume list >/dev/null 2>&1 || fail "aenv cannot talk to the AgentENV server; run 'aenv auth', and check that the aenv and server versions match"
    [ -n "$VIME_AGENT_CODEX_NATIVE_TARBALL" ] || fail "set VIME_AGENT_CODEX_NATIVE_TARBALL to the Codex platform .tgz package"
    [ -r "$VIME_AGENT_CODEX_NATIVE_TARBALL" ] || fail "missing $VIME_AGENT_CODEX_NATIVE_TARBALL"
    [ "$SAMPLE" -ge 1 ] 2>/dev/null || fail "SAMPLE must be a positive integer, got: $SAMPLE"
    if [ -z "$VIME_AGENT_CODEX_VERSION" ]; then
        VIME_AGENT_CODEX_VERSION=$(basename "$VIME_AGENT_CODEX_NATIVE_TARBALL" | sed -n 's/^[^0-9]*\([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
        [ -n "$VIME_AGENT_CODEX_VERSION" ] || fail "cannot derive the Codex version from $VIME_AGENT_CODEX_NATIVE_TARBALL; set VIME_AGENT_CODEX_VERSION"
    fi
    [ -z "$VIME_AGENT_CC_NATIVE_TARBALL" ] || [ -r "$VIME_AGENT_CC_NATIVE_TARBALL" ] || fail "missing $VIME_AGENT_CC_NATIVE_TARBALL"
}

volume_exists() {
    "$AENV" volume list --output json 2>/dev/null | grep -q "\"$1\""
}

task_templates() {
    [ -n "$TASKS" ] || return 0
    [ -r "$TASKS" ] || fail "TASKS is not readable: $TASKS"
    if command -v python3 >/dev/null 2>&1; then
        python3 - "$TASKS" <<'EOF'
import json, sys

text = open(sys.argv[1], encoding="utf-8").read()
try:
    items = json.loads(text)
except ValueError:
    items = []
    for line in text.splitlines():
        try:
            items.append(json.loads(line))
        except ValueError:
            pass
if not isinstance(items, list):
    items = [items]
seen = set()
for item in items:
    if isinstance(item, dict):
        template = item.get("old_template_id") or item.get("template_id")
        if isinstance(template, str) and template and template not in seen:
            seen.add(template)
            print(template)
EOF
    else
        grep -oE "$UUID_RE" "$TASKS"
    fi
}

start() {
    # The output can mention the template id too: never mistake it for the sandbox id.
    local out
    out=$("$AENV" start -d --timeout 1800 --volume "$MOUNT=$2" "$1" 2>&1) \
        || fail "aenv start $1 failed: $out"
    SBX=$(echo "$out" | grep -oE "$UUID_RE" | grep -vx -- "$1" | tail -1)
    [ -n "$SBX" ] || fail "aenv start $1 returned no sandbox id: $out"
}

# Same links and probe as CodexHarness.install_cli: link what the volume ships, with no volume
# directory on PATH.
LINK_AND_PROBE="mkdir -p /usr/local/bin
for tool in node npm npx codex rg claude; do if [ -e \"$MOUNT\"/bin/\$tool ]; then ln -sf \"$MOUNT\"/bin/\$tool /usr/local/bin/\$tool; fi; done
codex --version"

build() {
    local template=${1:-$(task_templates | head -1)} attempt=0
    [ -n "$template" ] || fail "no task template to build from; pass one as an argument or set TASKS"
    if volume_exists "$BASE"; then
        echo "$BASE already exists; nothing to build"
        return
    fi
    volume_exists "$SEED" || "$AENV" volume create "$SEED" --mode exclusive
    start "$template" "$SEED"
    "$AENV" upload "$SBX" "$VIME_AGENT_CODEX_NATIVE_TARBALL" "$MOUNT/codex.tgz"
    [ -z "$VIME_AGENT_CC_NATIVE_TARBALL" ] || "$AENV" upload "$SBX" "$VIME_AGENT_CC_NATIVE_TARBALL" "$MOUNT/claude.tgz"
    # Keep only the platform payload. bin/codex and bin/rg are relative links, so the volume can be
    # mounted at a path other than MOUNT. -f lets a build rerun on an existing seed volume.
    "$AENV" exec "$SBX" sh -c "set -e
mkdir -p \"$MOUNT\"/bin && tar -xf \"$MOUNT\"/codex.tgz -C \"$MOUNT\" --strip-components=1 package/vendor
(cd \"$MOUNT\"/bin && ln -sf ../vendor/*/bin/codex codex && ln -sf ../vendor/*/codex-path/rg rg)
if [ -e \"$MOUNT\"/claude.tgz ]; then tar -xf \"$MOUNT\"/claude.tgz -C \"$MOUNT\"/bin --strip-components=1 package/claude; fi
rm -f \"$MOUNT\"/codex.tgz \"$MOUNT\"/claude.tgz
chmod -R a+rX \"$MOUNT\"
$LINK_AND_PROBE"
    cleanup
    until "$AENV" volume create "$BASE" --mode ro --from-volume "$SEED"; do
        attempt=$((attempt + 1))
        [ "$attempt" -lt 5 ] || fail "aenv volume create $BASE failed"
        sleep 3
    done
    echo "built $BASE from $SEED using task sandbox template $template"
}

check() {
    local templates=$* list total step ok=0 failed= okv detail
    if [ -z "$templates" ]; then
        list=$(task_templates)
        [ -n "$list" ] || fail "no task templates found in ${TASKS:-TASKS}; pass templates as arguments"
        total=$(echo "$list" | wc -l)
        step=$((total / SAMPLE))
        # Fewer templates than SAMPLE: check all of them (NR % 1 is always 0).
        [ "$step" -ge 1 ] || step=1
        templates=$(echo "$list" | awk -v step="$step" 'step == 1 || NR % step == 1')
    fi
    volume_exists "$BASE" || fail "$BASE does not exist; run 'build' first"
    for template in $templates; do
        start "$template" "$BASE"
        codex_out=$("$AENV" exec "$SBX" sh -c "$LINK_AND_PROBE" 2>&1) || codex_out=
        okv=yes
        [ "$(printf '%s\n' "$codex_out" | tail -n 1 | awk '{print $NF}')" = "$VIME_AGENT_CODEX_VERSION" ] || okv=no
        detail="codex=$(echo "$codex_out" | tail -1)"
        if [ -n "$VIME_AGENT_CC_NATIVE_TARBALL" ]; then
            claude_out=$("$AENV" exec "$SBX" sh -c "/usr/local/bin/claude --version" 2>&1) || claude_out=
            detail="$detail claude=$claude_out"
            [ "$claude_out" = "$CC_VERSION (Claude Code)" ] || okv=no
        fi
        if [ "$okv" = yes ]; then
            ok=$((ok + 1)); echo "ok   $template  $detail"
        else
            failed="$failed $template"; echo "FAIL $template  $detail"
        fi
        cleanup
    done
    total=$(echo "$templates" | wc -w)
    echo "summary: $ok/$total ok${failed:+; failed:$failed}"
    [ -z "$failed" ]
}

case "${1:-}" in
    ''|help|-h|--help) usage; exit 0 ;;
esac

trap cleanup EXIT
preflight

case "${1:-help}" in
    build) shift; build "${1:-}" ;;
    check) shift; check "$@" ;;
    all) shift; build "${1:-}"; check "$@" ;;
    *) usage ;;
esac
