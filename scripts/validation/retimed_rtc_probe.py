"""Run the real edge loop on synthetic joints. No driver, camera or model service."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import zarr

from manimux.cli import prepare_experiment
from manimux.policies.capabilities import PolicyCapabilities
from manimux.runtime.edge import EdgeRuntime
from manimux.runtime.rtc.retimed import RetimedRtcStrategy
from manimux.types import InferenceResponse, RobotState, copy_group_vector


class Clock:
    time = 10**9

    def now_ns(self):
        return self.time

    def sleep_until_ns(self, target_ns):
        self.time = max(self.time, target_ns)


class Model:
    coordinates = (SimpleNamespace(unit="rad"), SimpleNamespace(unit="normalized"))

    def fk(self, row):
        pose = np.eye(4)
        pose[0, 3] = row[0]
        return pose


class Sink:
    def __init__(self, clock, kinematics):
        self.clock = clock
        self.kinematics = kinematics
        self.groups = {"arm": np.array([0.0, 0.5])}
        self.seq = 0

    def get_state(self):
        self.seq += 1
        return RobotState(copy_group_vector(self.groups), self.clock.now_ns(), self.seq)

    def send_command(self, command):
        self.groups = copy_group_vector(command.groups)

    def runtime_metadata(self):
        return {"execute": False, "source": "synthetic"}

    def connect(self):
        pass

    def home(self):
        pass

    def close(self):
        pass


class OfflineRuntime(EdgeRuntime):
    def _build_robot(self):
        return Sink(self._clock, SimpleNamespace(models={"arm": Model()}))


class Worker:
    capabilities = PolicyCapabilities(sampling_modes=frozenset({"default", "rtc"}))
    is_alive = True
    pending = None

    def __init__(self, clock):
        self.clock = clock
        self.requests = []

    def start(self):
        pass

    def close(self):
        self.is_alive = False

    request_stop = close

    def submit_latest(self, request):
        self.requests.append(request)
        q = request.observation.state.groups["arm"]
        seq = request.request_seq
        # Drop one reply into a gap. Drop another with an incompatible trajectory,
        # forcing the next request to use a fresh observation without a condition.
        self.ready = self.clock.now_ns() + (900_000_000 if seq in (2, 3) else 30_000_000)
        rows = np.tile(q, (32, 1))
        rows[:, 0] += np.linspace(0.0, 0.008, len(rows)) ** 2 / 0.008
        if seq == 3:
            rows[:, 0] += 0.15
        self.pending = InferenceResponse(
            request.session_id,
            seq,
            self.ready,
            0.0,
            {"format": "joint", "actions": {"arm": rows}},
            observation_time_ns=request.observation_time_ns,
        )

    def poll(self):
        if self.pending is None or self.clock.now_ns() < self.ready:
            return None
        result, self.pending = self.pending, None
        return result


def configuration(*, serial=False):
    layouts = {"arm": {"arm_dofs": 1, "gripper_dofs": 1}}
    return prepare_experiment(
        run={"task_prompt": "Synthetic trajectory", "max_control_steps": 115 if serial else 440},
        robot={
            "type": "offline",
            "control_hz": 100.0,
            "group_dims": {"arm": 2},
            "group_layouts": layouts,
            "options": {"execute": False},
        },
        sensors=[],
        robogui={"enabled": False},
        recording={"enabled": True},
        policy={
            "worker": "fake",
            "adapter": {
                "type": "manimux.policy_adapter.joint:JointAdapter",
                "group_layouts": layouts,
            },
            "action_dt_s": 1 / 30,
            "horizon_policy_steps": 32,
            "timeout_s": 2.0,
        },
        executor={
            "type": "direct",
            "motion_limits": {
                "arm": {"max_velocity": 1.0},
                "gripper": {"group_indices": {"arm": 1}, "max_velocity": 1.0},
            },
            "command_safety": {
                "position_lower": {"arm": [-2.0, 0.0]},
                "position_upper": {"arm": [2.0, 1.0]},
                "max_velocity": {"arm": [1.0, 1.0]},
            },
            "position_lead": {
                "enabled": True,
                "lead_ms": 50.0,
                "velocity_filter_tau_ms": 20.0,
                "max_offset_deg": 5.0,
            },
        },
        inference={
            "algorithm": "serial",
            "inference_schedule": "serial",
            "action_start_mode": "first_step_when_ready",
            "chunk_policy_steps": 32,
            "blend_policy_steps": 0,
        }
        if serial
        else {
            "algorithm": "rtc",
            "strategy": "manimux.runtime.rtc.retimed:RetimedRtcStrategy",
            "inference_schedule": "single_inflight",
            "action_start_mode": "drop_infer_latency",
            "chunk_policy_steps": 22,
            "handoff": "sigmoid_smooth",
            "blend_policy_steps": 0,
            "rtc": {
                "condition_source": "timeline",
                "initial_delay_policy_steps": 2,
                "delay_buffer_size": 1,
            },
            "rtc_retime": {"strength": 0.8},
            "max_plan_age_s": 1.5,
        },
    )


def run(directory, *, serial=False):
    config = configuration(serial=serial)
    clock = Clock()
    strategy = (
        None
        if serial
        else RetimedRtcStrategy(config, kinematics=SimpleNamespace(models={"arm": Model()}))
    )
    worker = Worker(clock)
    with patch("manimux.runtime.edge.PolicyWorkerClient", return_value=worker):
        runtime = OfflineRuntime(config, directory, strategy=strategy, clock=clock)
    result = runtime.run()
    root = Path(result.episode_dir)
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    accepted = [e for e in events if e["kind"] == "plan_accepted"]
    rejected = [e for e in events if e["kind"] == "plan_rejected"]
    z = zarr.open_group(str(root / "data.zarr"), mode="r")
    nominal = z["ticks/scheduled/arm"][:]
    target = z["ticks/pre_executor_target/arm"][:]
    valid = np.isfinite(target).all(axis=1)
    assert np.any(~valid)
    np.testing.assert_array_equal(nominal[valid, 1], target[valid, 1])
    assert 0 < np.abs(target[valid, 0] - nominal[valid, 0]).max() <= np.deg2rad(5)
    for key in z["plans"]:
        plan = z["plans"][key]
        assert plan["canonical_raw/arm"].shape == (32, 2)
        grid = plan["infra_output/runtime_trajectory"]
        assert grid["executor_groups/arm"].shape == grid["arm"].shape
    print(f"Passed: {result.steps} ticks, {len(accepted)} accepted, {len(rejected)} rejected")
    if serial:
        assert accepted and not rejected
        assert all("rtc_retime" not in e and "sigmoid_smooth" not in e for e in accepted)
        # Serial holds the last target with no residual lead.
        np.testing.assert_array_equal(target[valid][-1], nominal[valid][-1])
        print("Verified standalone position lead with ordinary Serial joint chunks.")
        return
    assert any(e["sigmoid_smooth"]["status"] == "smoothed" for e in accepted)
    assert any(e["rtc_retime"].get("gap_recovery") for e in accepted)
    assert any(e["request_seq"] == 3 and "no_compatible" in e["reason"] for e in rejected)
    restart = next(e for e in accepted if e["rtc_retime"].get("serial_restart"))
    assert restart["rtc_retime"]["matched_source_phase"] == 0
    assert restart["rtc_retime"]["startup_speed_ramp_s"] > 0
    requests = {r.request_seq: r for r in worker.requests}
    assert requests[restart["request_seq"]].action_condition is None
    assert any(r.action_condition is not None for r in worker.requests)
    assert any(
        r.request_seq > restart["request_seq"] and r.action_condition is not None
        for r in worker.requests
    )
    print("Verified sigmoid overlap, gap recovery, fresh restart, lead and Zarr recording.")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        run(Path(directory) / "serial", serial=True)
        run(Path(directory) / "rtc")
