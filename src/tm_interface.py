from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Literal
import numpy as np

FIELDS = [
    "checkpoints",
    "lap",
    "finished",
    "race_time_ms",
    "pos_x",
    "pos_y",
    "pos_z",
    "vel_x",
    "vel_y",
    "vel_z",
    "dir_x",
    "dir_y",
    "dir_z",
    "up_x",
    "up_y",
    "up_z",
    "speed",
    "engine_rpm",
    "gear",
    "slip_fl",
    "slip_fr",
    "slip_rl",
    "slip_rr",
    "ground_fl",
    "ground_fr",
    "ground_rl",
    "ground_rr",
    "wheels_skidding",
    "flying_duration",
    "adherence",
    "input_steer",
    "input_gas",
    "input_brake",
]
assert len(FIELDS) == 33
ACTIONS: list[tuple[float, float, float]] = [
    (g, b, s) for g, b in ((1.0, 0.0), (0.0, 0.0), (0.0, 1.0)) for s in (-1.0, 0.0, 1.0)
]
ACTION_NAMES = [
    f"{ {(1.0, 0.0): 'gaz', (0.0, 0.0): 'luz', (0.0, 1.0): 'hamulec'}[g, b]}+{ {-1.0: 'lewo', 0.0: 'prosto', 1.0: 'prawo'}[s]}"
    for g, b, s in ACTIONS
]


@dataclass(frozen=True)
class TelemetryState:
    values: np.ndarray
    skipped_frames: int = 0

    def __getattr__(self, name: str) -> float:
        try:
            return float(self.values[FIELDS.index(name)])
        except ValueError:
            raise AttributeError(name) from None

    @property
    def position(self) -> np.ndarray:
        return self.values[4:7].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.values[7:10].copy()

    @property
    def direction(self) -> np.ndarray:
        return self.values[10:13].copy()

    @property
    def speed_kmh(self) -> float:
        return float(self.values[16]) * 3.6

    @property
    def yaw(self) -> float:
        return math.atan2(float(self.values[10]), float(self.values[12]))

    @property
    def is_finished(self) -> bool:
        return self.values[2] > 0.5

    def as_dict(self) -> dict[str, float]:
        return {name: float(v) for name, v in zip(FIELDS, self.values)}


class TrackmaniaInterface:

    def __init__(
        self,
        backend: Literal["keyboard", "gamepad"] = "keyboard",
        host: str = "127.0.0.1",
        port: int = 9000,
        timeout_s: float = 10.0,
        telemetry=None,
        controller=None,
    ):
        if telemetry is None:
            from trackmaniarl.trackmania.telemetry import OpenPlanetClient, OpenPlanetClientConfig

            telemetry = OpenPlanetClient(
                OpenPlanetClientConfig(host=host, port=port, timeout_s=timeout_s)
            )
        if controller is None:
            if backend == "keyboard":
                from trackmaniarl.trackmania.keyboard_control import KeyboardController

                controller = KeyboardController()
            elif backend == "gamepad":
                from trackmaniarl.trackmania.control import GamepadController

                controller = GamepadController(restart_input="keyboard")
            else:
                raise ValueError(f"unknown backend: {backend}")
        self.telemetry = telemetry
        self.controller = controller
        self.backend = backend

    def connect(self) -> None:
        self.telemetry.connect()

    def read_state(self, newest: bool = True) -> TelemetryState:
        frame = self.telemetry.read() if newest else self.telemetry.read_next()
        return TelemetryState(frame.values, frame.skipped_frames)

    def apply_control(self, gas: float, brake: float, steer: float) -> None:
        self.controller.apply(np.asarray([gas, brake, steer], dtype=np.float32))

    def apply_action(self, action: int) -> None:
        if not 0 <= int(action) < len(ACTIONS):
            raise ValueError(f"invalid action {action}, expected 0..{len(ACTIONS) - 1}")
        self.apply_control(*ACTIONS[int(action)])

    def release(self) -> None:
        self.apply_control(0.0, 0.0, 0.0)

    def restart(self, mode: Literal["race", "editor"] = "race") -> None:
        self.controller.reset()
        if mode == "editor":
            import time

            time.sleep(0.5)
            self.controller.confirm_finish()

    def close(self) -> None:
        try:
            self.release()
        finally:
            if hasattr(self.controller, "close"):
                self.controller.close()
            self.telemetry.close()

    def __enter__(self) -> "TrackmaniaInterface":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
