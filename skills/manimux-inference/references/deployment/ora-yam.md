# Ora on YAM

Use SGLang for the YAM runtime client. TensorRT-LLM is a standalone model host.
Keep `provider: ora` in both recipes to use Ora's streaming servers and dedicated environments.
Run from a ManiMux source checkout with the ManiMux Python environment active.

## Install

Use Linux x86-64, Git, GCC, GNU patch and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Use a CUDA 13 driver and toolkit. Ora lists Hopper and Blackwell for BF16.
Select `sglang` or `trtllm` below. Each uses its own frozen uv environment.

```bash
git submodule update --init -- third_party/Ora
ENGINE=sglang
scripts/setup/ora.sh "$ENGINE"
scripts/setup/ora.sh weights
```

Rerun `scripts/setup/ora.sh sglang` after changing the Ora pin or launcher patch.
It builds a private launcher in `envs/sglang/.venv/manimux-ora/` inside the Ora checkout.
ManiMux opens one native SGLang engine. Ora handles sessions, generation and action decoding.

## Check and serve

Use your private station YAML. The default weights directory is
`third_party/Ora/.cache/models`. For an existing cache, skip the download
and set `paths.ora_models` to the directory containing `policy/`.

```bash
python -m manimux engine --config "manimux/configs/engines/ora/$ENGINE.yaml" --local manimux/configs/local/station.yaml --check
```

The offline check hides GPUs. To check CUDA and serve on GPU 0, run the following
in the same terminal. Stop with Ctrl+C.

```bash
CUDA_VISIBLE_DEVICES=0 python -m manimux engine --config "manimux/configs/engines/ora/$ENGINE.yaml" --local manimux/configs/local/station.yaml --serve
```

| Engine | WebSocket | Check in a second terminal |
| --- | --- | --- |
| [SGLang](../../../../manimux/configs/engines/ora/sglang.yaml) | `ws://127.0.0.1:18060` | `curl -f http://127.0.0.1:8202/health` |
| [TensorRT-LLM](../../../../manimux/configs/engines/ora/trtllm.yaml) | `ws://127.0.0.1:18371` | `curl -f http://127.0.0.1:18371/health` |

Both recipes disable DFlash2. Keep `vision_graph: false` on the RTX 4090.

## ManiMux YAM client

Use one dedicated SGLang HTTP bridge per robot. Set `services.ora_yam.endpoint`
to `http://127.0.0.1:8202` in the private station file if overriding the default.
The client uses `/health`, `/reset` and `/act` in `client_pipelined` mode.

Use the local experiment `manimux/configs/experiments/example-yam-ora/sglang.yaml`
with `manimux/configs/policy/ora/yam/sglang.yaml`. Inspect the camera mapping and
YAM geometry first. The example disables execution and automatic start motion.

- Map top, left wrist and right wrist to RGB streams at 640×480 or 1280×720.
- Send left then right, each with six joint angles in radians and a normalized opening.
- Keep five rows at 30 Hz. Row zero is due five ticks after observation.
- On `policy_completed`, use Finish in RoboGUI. No zero target is sent.

## Optional YAM dependencies

On the station, install and check the SDKs without opening devices.
Keep Ora's `qpsolvers==4.12.0` override if `uv pip check` flags `i2rt`.

```bash
git submodule update --init -- third_party/Ora
scripts/setup/ora.sh yam
scripts/setup/ora.sh --check yam
```
