"""Bind portable deployment recipes to station devices, services and storage."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

from manimux.configuration import _merge, compose, read_yaml
from manimux.policies.recipe import bind_policy_server_paths, resolve_recipe_paths

DEFAULT_LOCAL_PATH = Path(__file__).resolve().parent / "configs/local/station.yaml"


def resolve_local_path(
    experiment: str | Path | None = None, local: str | Path | None = None
) -> Path:
    """Select the station for a deployment entry point; never fall back on missing files.

    Explicit CLI paths are relative to the working directory. A station reference
    saved in an experiment is relative to that experiment. Offline config readers
    do not call this resolver, so inspecting a model does not require a station.
    """
    if local is not None:
        return Path(local).expanduser().resolve()
    if experiment is not None:
        source = Path(experiment).expanduser().resolve()
        reference = compose(source)[0].get("local")
        if reference is not None:
            return (source.parent / Path(reference).expanduser()).resolve()
    return DEFAULT_LOCAL_PATH


def load_local(path: str | Path) -> dict:
    """Read device, service and path bindings; execution flags belong to experiments."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(
            f"station file {source} does not exist; copy a template from "
            "manimux/configs/local/ (for example yam_example.yaml) to "
            "manimux/configs/local/station.yaml, or pass --local <station.yaml>"
        )
    bindings = read_yaml(source)
    # Retain the existing boundary check so misplaced execution flags are not ignored.
    extra = set(bindings) - {"robot", "services", "paths"}
    extra |= set(bindings.get("robot", {})) - {"hardware", "components"}
    if extra:
        raise ValueError(f"unsupported local bindings: {sorted(extra)}")
    # Resolve paths beside the station file; components interpret device parameters.
    bindings["paths"] = {
        name: (source.parent / Path(value).expanduser()).resolve()
        for name, value in bindings.get("paths", {}).items()
    }
    return bindings


def bind_station(config: dict, local: str | Path) -> dict:
    """Bind device addresses and file locations without changing experiment semantics.

    Both experiment and standalone model-server entry points use this operation.
    Keep the caller's configuration intact so a deployment can be inspected before
    binding another station. Missing station files raise the normal file-read error.
    """
    raw = deepcopy(config)
    selected = Path(local).expanduser().resolve()
    raw["local"] = str(selected)
    bindings = load_local(selected)
    raw = resolve_recipe_paths(raw, bindings.get("paths", {}))
    robot = raw.setdefault("robot", {})
    hardware = bindings.get("robot", {}).get("hardware", {})
    components = bindings.get("robot", {}).get("components", {})
    services = bindings.get("services", {})
    paths = bindings.get("paths", {})
    options = robot.setdefault("options", {})
    if hardware:
        options["hardware"] = _merge(options.get("hardware", {}), hardware)
    if components:
        options["component_hardware"] = _merge(
            options.get("component_hardware", {}), components
        )
    for sensor in raw.get("sensors", []):
        service = sensor.get("service")
        if service in services:
            sensor.setdefault("options", {})["endpoint"] = services[service]["endpoint"]
    policy = raw.setdefault("policy", {})
    policy_service = policy.get("service", "policy")
    if policy_service in services:
        service = services[policy_service]
        policy.setdefault("options", {})["server"] = service["endpoint"]
        if "policy_server" in raw:
            address = urlsplit(service["endpoint"])
            # Clients use reachable addresses; servers may bind to a different host.
            raw["policy_server"].update(
                host=service.get("bind_host", address.hostname), port=address.port
            )
    camera_service = raw.get("camera_server", {}).get("service", "camera")
    if camera_service in services and "camera_server" in raw:
        service = services[camera_service]
        raw["camera_server"].update(
            pub_endpoint=service.get("bind_endpoint", service["endpoint"]),
            rep_endpoint=service.get("bind_request_endpoint", service["request_endpoint"]),
        )
    bind_policy_server_paths(raw, paths)
    if "output_dir" in paths and "run" in raw:
        raw["run"]["output_dir"] = str(paths["output_dir"])
    return raw
