# Model servers

Use one environment per backend on Linux x86-64. Run from the repo root.

| Backend | Official entry point | Pin | Station path |
| --- | --- | --- | --- |
| `vllm` | `vllm serve` | [0.22.0, CUDA 12.9](requirements/vllm.txt) | `vllm_env` |
| `sglang` | `sglang serve` | [de700e69, CUDA 13](requirements/sglang.txt) | `sglang_env` |
| `trtllm` | `trtllm-serve serve` | [1.3.0rc25, CUDA 13](requirements/trtllm.txt) | `trtllm_env` |

## Install

Choose one backend. Skip installation if you already have a compatible environment.

```bash
scripts/setup/engines.sh sglang
```

Set the matching path in your private `manimux/configs/local/engines.yaml`.
Relative paths start at the YAML file.

```yaml
paths:
  sglang_env: ../../../envs/sglang/.venv
  checkpoints: <checkpoint-root>
```

## Check and serve

Save a recipe as `model.yaml`. Use a local Hugging Face directory with
`config.json`, tokenizer, processor if needed, and single or indexed Safetensors weights.

```yaml
backend: sglang
model: my-model
checkpoint: pretrained/my-model
port: 18081
```

```bash
python -m manimux engine --config model.yaml --local manimux/configs/local/engines.yaml --check
```

The offline check validates the recipe and local weights, then runs the official
CLI with `--help` and GPUs hidden. Test model compatibility and inference separately.

Run the server manually in a dedicated terminal. Its API is `http://127.0.0.1:18081/v1`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m manimux engine --config model.yaml --local manimux/configs/local/engines.yaml --serve
```

Use the [Fast-RUA recipe](fast_rua/README.md) for vLLM tool calling.
For [Ora](../../../skills/manimux-inference/references/deployment/ora-yam.md),
use `provider: ora` and its separate streaming environments.

## Native Python API

In the policy environment, open one engine per server and reuse it across requests.
Keep the ManiMux source root on the Python path.

| Import `open_engine` from | Settings | Native call |
| --- | --- | --- |
| `manimux.engines.sglang` | `sglang.Engine` | `await engine.async_generate(...)` |
| `manimux.engines.vllm` | `vllm.AsyncEngineArgs` | `async for output in engine.generate(...)` |
| `manimux.engines.trtllm` | `tensorrt_llm.LLM` | `engine.generate(...)` |

For TensorRT-LLM, add the environment's `lib/` to `LD_LIBRARY_PATH` before starting Python.

```python
from manimux.engines.sglang import open_engine

async def infer(settings, requests):
    with open_engine(**settings) as engine:
        async for request in requests:
            yield await engine.async_generate(**request)
```

Ora uses the native SGLang API. Fast-RUA uses the vLLM HTTP endpoint.
