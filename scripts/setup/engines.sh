#!/usr/bin/env bash
# Install one official model server. This never starts a service.
set -euo pipefail

if [[ $# != 1 || ! $1 =~ ^(vllm|sglang|trtllm)$ ]]; then
    echo "Usage: scripts/setup/engines.sh {vllm|sglang|trtllm}" >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
env_dir="envs/$1/.venv"
if [[ ! -e "$env_dir" ]]; then
    uv venv --python 3.12 "$env_dir"
fi
indexes=()
if [[ $1 == sglang ]]; then
    # The official Git checkout uses setuptools-scm and optional Rust extensions.
    export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=0.5.23+miles.de700e69
    export SGLANG_BUILD_RUST_EXTS=none
    indexes=(--index https://download.pytorch.org/whl/cu130)
elif [[ $1 == trtllm ]]; then
    indexes=(--index https://pypi.nvidia.com)
fi
uv pip install --python "$env_dir/bin/python" "${indexes[@]}" \
    -r "manimux/configs/engines/requirements/$1.txt"
uv pip check --python "$env_dir/bin/python"
