"""Rollout state shared by dashboard events and operator callbacks."""

from typing import Any


class SessionState:
    """Keep transitions here independent of Viser and runtime I/O."""

    def __init__(self) -> None:
        self.service_ready = False
        self._last_operation_time = 0.0
        self._warmup: dict[str, Any] | None = None
        self._warmup_preview_closed = False
        self._start_identity: dict[str, Any] | None = None
        self.warmup_requested = False
        self.launch_mode = "unknown"
        self.active_home_available = True
        self.service_id = ""
        self.last_service_time = 0.0
        self._episode_started_time = 0.0
        self.shutdown_phase = ""
        self.last_shutdown_time = 0.0
        self._shutdown_detail = ""
        self._shutdown_recovery_token = ""
        self._shutdown_recovery_request: dict[str, Any] = {}
        self._shutdown_recovery_identity: dict[str, Any] = {}
        self._shutdown_can_home = False
        self.observe_only = False
        self._reset_session()

    def _reset_session(self) -> None:
        self.last_state_time = 0.0
        self.episode_finalized = False
        self.evaluation_complete = True
        self._episode_id = self._control_revision = ""
        self._control_status: dict[str, Any] | None = None
        self._pending_experiment_id = self._pending_initial_pose_id = ""
        self._clear_recovery()
        self._clear_motion_requests()
        self._reset_rollout()

    def _clear_motion_requests(self) -> None:
        """Only cross an episode boundary once outstanding commands are obsolete."""
        self.home_requested = self.finish_requested = False
        self.finish_home: bool | None = None
        self._home_request_id = self._finish_request_id = ""

    def _reset_rollout(self) -> None:
        # Disconnect and failure leave IDs, recovery and evaluation ownership intact.
        self.paused = True
        self.rollout_started = False
        self.home_requested = self.finish_requested = self.new_rollout_requested = False
        self.preparing_rollout = self.episode_active = False
        self._rollout_request: dict[str, Any] = {}

    @property
    def _setup_idle(self) -> bool:
        return not self.preparing_rollout and not self.episode_active

    @property
    def _selection_pending(self) -> bool:
        return bool(self._pending_experiment_id or self._pending_initial_pose_id)

    def _same_episode(self, meta: dict) -> bool:
        return meta.get("run_dir") == self.service_id and meta.get("episode_id") == self._episode_id

    def _accepts(self, kind: str, event: str, meta: dict) -> bool:
        """Route one packet to all views, including messages from older recordings."""
        if kind == "event":
            # These establish ownership or have a separate request/token handshake.
            if event in {"episode_started", "runtime_service_ready", "runtime_shutdown",
                         "runtime_preparing", "runtime_home", "rollout_prepare_accepted",
                         "episode_failed"}:
                return True
            if event == "agent_status" or event.startswith(("motion_call_", "policy_call_")):
                return self._same_episode(meta)
        elif self.shutdown_phase:
            return False
        if self.service_id and meta.get("run_dir", self.service_id) != self.service_id:
            return False
        episode = meta.get("episode_id", self._episode_id)
        if kind == "state" and not self.episode_active and meta.get("episode_active"):
            # A heartbeat can restore a missed Start, but not revive a finished episode.
            return not self.episode_finalized or episode != self._episode_id
        return episode == self._episode_id or (kind != "plan" and not self._episode_id)

    def available_controls(self) -> set[str]:
        """Compute both button state and click permission from current runtime intent."""
        if not self.episode_active or self.shutdown_phase or self.observe_only:
            return set()
        if self.finish_requested or self.home_requested:
            return set()
        controls = {"finish"}
        if not self.rollout_started:
            controls.add("back")
        if not self.paused:
            return controls | {"pause"}
        if self.active_home_available:
            controls.add("home")
        phase = (self._warmup or {}).get("phase")
        if phase == "idle" and not self.warmup_requested:
            controls.add("warmup")
        if phase not in {"idle", "draining", "resetting"}:
            controls.add("start")
        return controls

    def _clear_recovery(self) -> None:
        self.recovery_available = False
        self.recovery_actions: set[str] = set()
        self.hand_guiding_actions: set[str] = set()
        self.recovery_task = ""
        self.recovery_selections: tuple[str, ...] = ()
        self.recovery_busy = False
        self.recovery_state = "idle"
        self.recovery_request = ""
        self.recovery_request_id = ""
        self.recovery_lease = False
        self.recovery_error = ""
        self.recovery_arm = ""
        self.last_rollout_error = ""
        self.last_failure_id = ""
        self.last_rollout_failure: dict[str, Any] | None = None

    def _supports_hand_guiding(self, action: str) -> bool:
        return (
            action in self.recovery_actions
            and action in self.hand_guiding_actions
            and bool(self.recovery_selections)
        )

    def _recovery_pending(self) -> bool:
        return bool(self.recovery_request or self.recovery_busy)

    def _can_recover(self, action: str) -> bool:
        if not self.recovery_available or self._recovery_pending():
            return False
        if action not in self.recovery_actions:
            return False
        guided = self._supports_hand_guiding(action)
        if action in {"drag", "release", "release_5s"} and not guided:
            return False
        if self.episode_active:
            return guided and self.launch_mode == "serve" and "finish" in self.available_controls()
        return self.service_ready and not self.preparing_rollout
