# Fast-RUA vLLM engine

For the native dual-arm Harness, use [Fast-RUA on YAM](fast-rua-yam.md).

Prepare the [isolated environment and station paths](../../../../manimux/configs/engines/fast_rua/README.md).
Run from the ManiMux root with ManiMux installed in the calling interpreter.
The engine command uses the station's vLLM interpreter for the model.

## Check offline

```bash
python -m manimux engine --config manimux/configs/engines/fast_rua/9b_sft.yaml --local <station.yaml> --check
```

This verifies the weight SHA-256 and architecture, then runs `vllm serve --help`
with GPUs hidden. Test image inputs and tool calling after manual startup.

## Serve manually

```bash
python -m manimux engine --config manimux/configs/engines/fast_rua/9b_sft.yaml --local <station.yaml> --serve
```

The foreground process serves on loopback. Select a single GPU with
`CUDA_VISIBLE_DEVICES` as needed. Stop the process in its terminal with Ctrl+C.
Check `http://127.0.0.1:18080/v1/models` for `fast-rua-9b-sft` before sending requests.
The engine does not manage cameras, RoboGUI or the runtime. Prepare, Warmup,
Start and Finish belong to the operator. No hardware action is implied.

## Optional RPent planner

In an agent YAML beside the other agent recipes, reference the same profile.

```yaml
planner: api
engine:
  config: ../engines/fast_rua/9b_sft.yaml
```

The path resolves beside the agent recipe. Omit `model` and `base_url`, including
CLI overrides. RPent derives both from the engine recipe and only uses the
OpenAI-compatible API. Use a local dummy `OPENAI_API_KEY` for the client in this
loopback-only setup. The existing [RPent contract](../../../manimux-development/references/rpent.md)
controls tool execution. Referencing an engine never starts, stops or replaces it.
Validate any experiment with `manimux inspect` and test tool use on a disconnected
synthetic runtime before considering a physical deployment.
