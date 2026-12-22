# Fast-RUA-9B-SFT on vLLM

[9b_sft.yaml](9b_sft.yaml) owns the checkpoint identity, API name, loopback port
and single-GPU settings. [vllm.txt](../requirements/vllm.txt) pins the isolated
Linux x86-64 Python 3.12 environment, including vLLM 0.22.0 and PyTorch 2.11.0
CUDA 12.9 wheels. The runtime and RPent environments do not import vLLM.

Use the full [Fast-RUA-9B-SFT checkpoint](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT/tree/fe3303b771c8ffac285607e38e993d57e4840f80)
under `pretrained/Fast-RUA-9B-SFT` in the station checkpoint root. Include the
tokenizer, processor, chat template and model config. No separate Qwen weights
or speculative decoder are required.

Create a separate virtual environment on a Linux filesystem and install the
dependencies from the repository root. On exFAT, use the existing station's
copied interpreter and expanded dependencies. Keep this environment separate
from the root lockfile.

```bash
uv venv --python 3.12 <engine-env>
uv pip install --python <engine-env>/bin/python -r manimux/configs/engines/requirements/vllm.txt
uv pip check --python <engine-env>/bin/python
```

In a private station file passed via `--local`, set the following paths.

```yaml
paths:
  vllm_env: <engine-env>
  checkpoints: <checkpoint-root>
```

See the [engine runbook](../../../../skills/manimux-inference/references/deployment/fast-rua-vllm.md)
for standalone serving. Follow [Fast-RUA on YAM](../../../../skills/manimux-inference/references/deployment/fast-rua-yam.md) for the official Harness, SAM3 and dual-arm runtime.
