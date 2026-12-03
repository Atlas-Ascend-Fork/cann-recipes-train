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
# Usage: bash build-flat-image.sh [final-image:tag] [docker build options...]
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
FINAL_IMAGE=${1:-ascend_rl_cann9.3.0_dsv4_aarch_950_image:master}
if (( $# )); then shift; fi
BUILD_IMAGE=${BUILD_IMAGE:-${FINAL_IMAGE}-layered}
if [[ "$BUILD_IMAGE" == "$FINAL_IMAGE" ]]; then
    echo 'BUILD_IMAGE must differ from the final image tag.' >&2
    exit 1
fi
command -v docker >/dev/null
command -v python3 >/dev/null

# Keep the exported config for auditing; temporary rootfs needs substantial disk space.
ARTIFACT_DIR=${ARTIFACT_DIR:-${TMPDIR:-/tmp}/dsv4-flat-$(date +%Y%m%d-%H%M%S)-$$}
mkdir -p -- "$ARTIFACT_DIR"
ARTIFACT_DIR=$(cd -- "$ARTIFACT_DIR" && pwd)
CONTAINER_ID=
cleanup() {
    if [[ -n "$CONTAINER_ID" ]]; then docker rm "$CONTAINER_ID" >/dev/null || true; fi
    rm -f -- "$ARTIFACT_DIR/rootfs.tar"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Persist wheels in a dedicated directory so unrelated Docker files do not invalidate COPY.
WHEEL_ARCH=$(docker info --format '{{.Architecture}}')
FLA_NPU_RELEASE_BASE=${FLA_NPU_RELEASE_BASE:-https://github.com/flashserve/flash-linear-attention-npu/releases/download/v26.10.0-feature}
BUILD_ARGS=("$@")
for (( i=0; i<${#BUILD_ARGS[@]}; i++ )); do
    case "${BUILD_ARGS[i]}" in
        --platform=*) WHEEL_ARCH=${BUILD_ARGS[i]#--platform=} ;;
        --platform) WHEEL_ARCH=${BUILD_ARGS[i+1]:?Missing --platform value} ;;
        --build-arg=TARGETARCH=*) WHEEL_ARCH=${BUILD_ARGS[i]#--build-arg=TARGETARCH=} ;;
        --build-arg=FLA_NPU_RELEASE_BASE=*) FLA_NPU_RELEASE_BASE=${BUILD_ARGS[i]#--build-arg=FLA_NPU_RELEASE_BASE=} ;;
        --build-arg)
            case "${BUILD_ARGS[i+1]:-}" in
                TARGETARCH=*) WHEEL_ARCH=${BUILD_ARGS[i+1]#TARGETARCH=} ;;
                FLA_NPU_RELEASE_BASE=*) FLA_NPU_RELEASE_BASE=${BUILD_ARGS[i+1]#FLA_NPU_RELEASE_BASE=} ;;
            esac ;;
    esac
done
case "$WHEEL_ARCH" in
    arm64|aarch64|linux/arm64|linux/arm64/v8) WHEEL_ARCH=aarch64 ;;
    amd64|x86_64|linux/amd64) WHEEL_ARCH=x86_64 ;;
    *) echo "Unsupported wheel architecture: $WHEEL_ARCH" >&2; exit 1 ;;
esac
FLA_NPU="flash_linear_attention_npu_a5-26.10.0+feature-py3-none-manylinux_2_34_${WHEEL_ARCH}.whl"
WHEEL_DIR="$SCRIPT_DIR/fla-wheels"
mkdir -p -- "$WHEEL_DIR"
WHEEL_PATH="$WHEEL_DIR/$FLA_NPU"
if [[ ! -s "$WHEEL_PATH" ]]; then
    curl -fL -C - --connect-timeout 30 --retry 5 \
        "${FLA_NPU_RELEASE_BASE%/}/${FLA_NPU}" -o "$WHEEL_PATH.part"
    python3 -m zipfile -t "$WHEEL_PATH.part"
    mv -- "$WHEEL_PATH.part" "$WHEEL_PATH"
else
    python3 -m zipfile -t "$WHEEL_PATH"
    printf 'Using cached wheel: %s\n' "$WHEEL_PATH"
fi

docker build -f "$SCRIPT_DIR/Dockerfile.npu.rl" -t "$BUILD_IMAGE" "$@" "$REPO_ROOT"
SOURCE_ID=$(docker image inspect --format '{{.Id}}' "$BUILD_IMAGE")
docker image inspect "$SOURCE_ID" > "$ARTIFACT_DIR/source-image.json"

# Inspect the image configuration, not `env` in a shell: shell startup can alter it.
python3 - "$ARTIFACT_DIR" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
image = json.loads((root / 'source-image.json').read_text())[0]
config = image['Config']
if config.get('Volumes'):
    raise SystemExit('Cannot safely flatten an image with VOLUME declarations: docker export excludes mounted volume data.')
if config.get('Healthcheck'):
    raise SystemExit('This script does not restore HEALTHCHECK through docker import; source image left intact.')
changes = []
for item in config.get('Env') or []:
    key, value = item.split('=', 1)
    changes.append('ENV ' + key + '=' + json.dumps(value, ensure_ascii=False))
for field in ('Entrypoint', 'Cmd'):
    value = config.get(field)
    if value is not None:
        changes.append(field.upper() + ' ' + json.dumps(value, ensure_ascii=False))
for field in ('WorkingDir', 'User', 'StopSignal'):
    value = config.get(field)
    if value:
        if '\n' in value or '\r' in value:
            raise SystemExit('Unsupported newline in ' + field)
        instruction = {'WorkingDir': 'WORKDIR', 'User': 'USER', 'StopSignal': 'STOPSIGNAL'}[field]
        changes.append(instruction + ' ' + value)
for key, value in (config.get('Labels') or {}).items():
    changes.append('LABEL ' + json.dumps(key) + '=' + json.dumps(value))
for port in config.get('ExposedPorts') or {}:
    changes.append('EXPOSE ' + port)
for command in config.get('OnBuild') or []:
    changes.append('ONBUILD ' + command)
(root / 'import-changes.json').write_text(json.dumps(changes, ensure_ascii=False, indent=2))
(root / 'environment.json').write_text(json.dumps(config.get('Env') or [], ensure_ascii=False, indent=2))
PY

# docker create does not execute the image entrypoint or its default command.
CONTAINER_ID=$(docker create --entrypoint /bin/true "$SOURCE_ID")
docker export --output "$ARTIFACT_DIR/rootfs.tar" "$CONTAINER_ID"
python3 - "$ARTIFACT_DIR" "$FINAL_IMAGE" <<'PY'
import json
import pathlib
import subprocess
import sys

root = pathlib.Path(sys.argv[1])
args = ['docker', 'import']
for change in json.loads((root / 'import-changes.json').read_text()):
    args.extend(['--change', change])
temporary_tag = sys.argv[2] + '-flat-import-' + str(__import__('os').getpid())
args.extend([str(root / 'rootfs.tar'), temporary_tag])
subprocess.run(args, check=True)
try:
    source = json.loads((root / 'source-image.json').read_text())[0]
    # SHELL is not supported by docker import --change on older Docker versions.
    # Restore it with a metadata-only build; no RUN or COPY layers are added.
    metadata_dir = root / 'metadata'
    metadata_dir.mkdir(exist_ok=True)
    lines = ['FROM ' + temporary_tag]
    if source['Config'].get('Shell'):
        lines.append('SHELL ' + json.dumps(source['Config']['Shell']))
    (metadata_dir / 'Dockerfile').write_text('\n'.join(lines) + '\n')
    subprocess.run(['docker', 'build', '-t', sys.argv[2], str(metadata_dir)], check=True)
finally:
    subprocess.run(['docker', 'image', 'rm', temporary_tag], check=False)
result = json.loads(subprocess.check_output(['docker', 'image', 'inspect', sys.argv[2]]))[0]
for field in ('Env', 'Entrypoint', 'Cmd', 'WorkingDir', 'User', 'Labels', 'ExposedPorts', 'StopSignal', 'OnBuild', 'Shell'):
    if (source['Config'].get(field) or None) != (result['Config'].get(field) or None):
        raise SystemExit('Imported image configuration mismatch: ' + field)
(root / 'imported-image.json').write_text(json.dumps(result, indent=2))
print(f"Image size: {source['Size'] / 1024**3:.2f} GiB -> {result['Size'] / 1024**3:.2f} GiB")
PY
printf 'Final image: %s\nOriginal image: %s\nSaved configuration: %s\n' "$FINAL_IMAGE" "$BUILD_IMAGE" "$ARTIFACT_DIR"
