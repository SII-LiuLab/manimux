#!/usr/bin/env bash
# Install or check one Ora component without starting services or opening devices.
set -euo pipefail

usage() { echo "Usage: scripts/setup/ora.sh [--check|--offline-check] {sglang|trtllm|weights|yam}"; }
fail() { echo "Ora: $*" >&2; exit 1; }

check=0
offline=0
case ${1:-} in
    --check) check=1; shift ;;
    --offline-check) check=1; offline=1; export CUDA_VISIBLE_DEVICES=""; shift ;;
esac
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# != 1 || ! $1 =~ ^(sglang|trtllm|weights|yam)$ ]]; then usage >&2; exit 2; fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ora=$root/third_party/Ora
[[ -e $ora/.git ]] || fail "Run git submodule update --init -- third_party/Ora"
[[ $(git -C "$ora" rev-parse HEAD) == "$(git -C "$root" rev-parse :third_party/Ora)" ]] ||
    fail "Ora differs from the ManiMux pin. Check local changes before updating."
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT UV_NO_CONFIG PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1

if [[ $1 == weights ]]; then
    models=${MODELS_DIR:-$ora/.cache/models}
    if (( !check )) && [[ ! -d $models/policy || ! -d $models/dflash2 ]]; then
        uv run --no-config --script "$ora/scripts/playground_models.py" \
            --models-dir "$models" --components policy dflash2
    fi
    [[ -d $models ]] || fail "Run scripts/setup/ora.sh weights"
    (cd "$models" && sha256sum --quiet --check "$root/scripts/setup/ora-bf16.sha256") ||
        fail "BF16 verification failed. Check MODELS_DIR or install into a fresh directory."
    echo "Verified BF16 policy and DFlash2 in $models"
    exit 0
fi

cd "$ora"
project=envs/$1
if [[ $1 == yam ]]; then project=envs/yam-hardware; fi
args=(--python 3.12 --frozen --no-dev)
if [[ $1 == sglang ]]; then
    args+=(--extra playground)
    # Two locked packages share the same Git fetch on a cold cache.
    export UV_LOCK_TIMEOUT=${UV_LOCK_TIMEOUT:-1800}
fi
python=$project/.venv/bin/python
if (( check )); then
    [[ -x $python ]] || fail "Run scripts/setup/ora.sh $1"
    args+=(--check --offline)
fi
uv sync --project "$project" "${args[@]}"
if [[ $1 == yam ]]; then
    "$python" -c 'import daqp, i2rt, mujoco, pyrealsense2, qpsolvers'
    echo "YAM imports OK"
    exit 0
fi

if [[ $1 == sglang ]]; then
    launcher=$project/.venv/manimux-ora
    if (( !check )); then
        "$python" "$project/apply_patch.py" >/dev/null
        # Adapt only the two local entry points. Leave the pinned checkout intact.
        stage=$(mktemp -d "$project/.venv/ora-launch.XXXXXXXX")
        cp serving/sglang/{run.sh,serve.py} "$stage/"
        patch --batch --fuzz=0 -d "$stage" -p1 < "$root/manimux/policies/ora/sglang.patch"
        mkdir -p "$launcher"
        # The YAM bridge uses cv2 for native camera frames. Reuse Ora's locked NumPy.
        uv pip install --python "$python" --target "$launcher/deps" --no-deps \
            opencv-python-headless==4.11.0.86
        mv "$stage"/{run.sh,serve.py} "$launcher/"
        rmdir "$stage"
    fi
    export PYTHONPATH="$ora:$ora/serving/sglang:$ora/$launcher/deps:$root"
    "$python" -c 'from ora.rl.rollout.sglang_serving import validate_serving_runtime
validate_serving_runtime(audit_files=True)'
    echo "SGLang streaming patch verified"
    if (( offline )); then
        "$python" -c 'import omni_yam.front'
        "$python" "$launcher/serve.py" --help >/dev/null
    fi
else
    # Importing tensorrt_llm initializes MPI. Only Ora's launcher should do that.
    "$python" -c 'from importlib.metadata import version
print("TensorRT-LLM", version("tensorrt-llm"), "Torch", version("torch"))'
fi
if (( check && !offline )); then
    if [[ $1 == sglang ]]; then
        cuda=${CUDA_HOME:-/usr/local/cuda-13.0}
        if [[ -z ${CUDA_HOME:-} && ! -x $cuda/bin/nvcc ]]; then cuda=/usr/local/cuda; fi
        "$cuda/bin/nvcc" --version | grep -q 'release 13\.' ||
            fail "Set CUDA_HOME to a CUDA 13 toolkit."
        export CUDA_HOME=$cuda PATH="$cuda/bin:$PATH"
    fi
    "$python" -c 'import torch
if not torch.cuda.is_available():
    raise SystemExit("Ora requires a visible GPU and a CUDA 13 compatible driver.")
print("Torch", torch.__version__, torch.cuda.get_device_name(0))'
    if [[ $1 == sglang ]]; then
        "$python" -c 'import sglang, omni_yam.front; print("SGLang", sglang.__version__)'
    fi
fi
