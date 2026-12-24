"""Portable recipe paths. No environment expansion, model imports or device I/O."""

import re
from pathlib import Path

_REFERENCE = re.compile(r"\$\{(repo|paths\.[A-Za-z_][A-Za-z_0-9]*)\}")


def resolve_recipe_paths(value, paths: dict):
    """Expand explicit repository/station roots in nested recipe values."""
    if isinstance(value, dict):
        return {key: resolve_recipe_paths(item, paths) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_recipe_paths(item, paths) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match):
        key = match[1]
        if key == "repo":
            return str(Path(__file__).resolve().parents[2])
        name = key.removeprefix("paths.")
        if name not in paths:
            raise ValueError(f"Recipe requires station paths.{name}; set it in --local")
        return str(paths[name])

    return _REFERENCE.sub(replace, value)


def read_policy_recipe(path, *, local=None):
    """Read standalone recipes through the same root expansion as collections."""
    from manimux.configuration import read_yaml
    from manimux.station import load_local, resolve_local_path

    recipe = read_yaml(path)
    if not isinstance(recipe, dict):
        raise ValueError(f"Policy recipe must be a mapping: {path}")
    needs_station = "${paths." in str(recipe)
    paths = load_local(resolve_local_path(local=local))["paths"] if needs_station else {}
    return resolve_recipe_paths(recipe, paths)


def bind_policy_server_paths(config: dict, paths: dict) -> None:
    """Resolve provider-specific checkpoint fields using station storage roots."""
    server = config.get("policy_server")
    if server is not None:
        # Recipe-only metadata configures ManiMux's handshake check and is not
        # part of the model deployment arguments.
        server.pop("backend_identity", None)
        # Provider field names differ; station paths do not change the selected
        # checkpoint variant, normalization identity, horizon or action contract.
        pi05 = server.get("policy_name") in {"Pi_05", "Pi_05_VLASH"}
        if pi05 and server.get("observation_profile") == "tianji_taccap_pi05_zero_pose":
            # New EE profile: explicit checkpoint directories or a station storage root.
            if "checkpoints" in paths:
                for key in ("model_path", "norm_stats_path"):
                    server[key] = str((paths["checkpoints"] / server[key]).resolve())
            elif "checkpoint" in paths:
                server["model_path"] = str(paths["checkpoint"])
                server["norm_stats_path"] = str(paths["checkpoint"].parent.parent / "normalization")
        elif pi05:
            # The experiment selects a checkpoint; the station only supplies
            # its storage root, so switching tasks cannot reuse one fixed model.
            if "checkpoints" not in paths:
                raise ValueError(
                    "Pi05 requires paths.checkpoints in the station file. "
                    "Set the checkpoint root in your private station.yaml and pass it with --local."
                )
            for key in ("model_path", "norm_stats_path"):
                server[key] = str((paths["checkpoints"] / server[key]).resolve())
        elif "checkpoint" in paths:
            candidates = [key for key in ("checkpoint_path", "ckpt_dir", "model_path", "model_dir", "model_root")
                          if key in server]
            # Recipes may carry both a model directory and its selected weight
            # file. The explicit file field is the checkpoint override target.
            if "checkpoint_path" in candidates:
                candidates = ["checkpoint_path"]
            if len(candidates) != 1:
                raise ValueError("paths.checkpoint is ambiguous for this recipe; use explicit ${paths.<root>} references")
            server[candidates[0]] = str(paths["checkpoint"])
        if "norm_stats" in paths:
            server["norm_stats_path"] = str(paths["norm_stats"])
        if "vlm_processor" in paths:
            server["vlm_processor_path"] = str(paths["vlm_processor"])
        expected = config.get("policy", {}).get("expected_backend") or {}
        model = expected.get("model", {})
        if pi05 and model.get("policy_family") == "pi05":
            model["model_root"] = server["model_path"]
            model["norm_stats_path"] = server["norm_stats_path"]
