"""Connection between the project code and TrackMania 2020.

The module uses two parts of the TrackmaniaRL library:

* ``OpenPlanetClient`` - reads telemetry streamed by the TrackmaniaRL Connect
  Openplanet plugin (localhost:9000, 33 float32 values per frame),
* ``KeyboardController`` / ``GamepadController`` - send driving inputs to the
  game (W/S/A/D keys or a virtual Xbox pad).

On top of that it defines the 9 discrete actions from the report
(gas / coast / brake x left / straight / right) and a readable
``TelemetryState`` with named fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Layout of the 33-field packet sent by TrackmaniaRL Connect 2.4.0
# (see openplanet/TrackmaniaRLConnect/Telemetry.as in TrackmaniaRL).
FIELDS = [
    "checkpoints", "lap", "finished", "race_time_ms",
    "pos_x", "pos_y", "pos_z",
    "vel_x", "vel_y", "vel_z",
    "dir_x", "dir_y", "dir_z",
    "up_x", "up_y", "up_z",
    "speed", "engine_rpm", "gear",
    "slip_fl", "slip_fr", "slip_rl", "slip_rr",
    "ground_fl", "ground_fr", "ground_rl", "ground_rr",
    "wheels_skidding", "flying_duration", "adherence",
    "input_steer", "input_gas", "input_brake",
]
assert len(FIELDS) == 33

# Discrete actions from the report: (gas, brake, steer).
# steer: -1 = left, 0 = straight, +1 = right (TrackmaniaRL convention).
ACTIONS: list[tuple[float, float, float]] = [
    (g, b, s)
    for (g, b) in ((1.0, 0.0), (0.0, 0.0), (0.0, 1.0))   # gas, coast, brake
    for s in (-1.0, 0.0, 1.0)                              # left, straight, right
]
ACTION_NAMES = [
    f"{ {(1.0, 0.0): 'gaz', (0.0, 0.0): 'luz', (0.0, 1.0): 'hamulec'}[(g, b)] }"
    f"+{ {-1.0: 'lewo', 0.0: 'prosto', 1.0: 'prawo'}[s] }"
    for g, b, s in ACTIONS
]


@dataclass(frozen=True)
class TelemetryState:
    """One telemetry frame with named fields."""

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
        # api.Speed is reported in m/s
        return float(self.values[16]) * 3.6

    @property
    def yaw(self) -> float:
        """Heading in the horizontal plane (TrackMania: Y is up)."""
        return math.atan2(float(self.values[10]), float(self.values[12]))

    @property
    def is_finished(self) -> bool:
        return self.values[2] > 0.5

    def as_dict(self) -> dict[str, float]:
        return {name: float(v) for name, v in zip(FIELDS, self.values)}


class TrackmaniaInterface:
    """Read telemetry from and send inputs to TrackMania 2020.

    ``telemetry`` and ``controller`` can be injected (e.g. fakes in tests);
    by default the TrackmaniaRL implementations are created.
    """

    def __init__(self, backend: Literal["keyboard", "gamepad"] = "keyboard",
                 host: str = "127.0.0.1", port: int = 9000,
                 timeout_s: float = 10.0, telemetry=None, controller=None):
        if telemetry is None:
            from trackmaniarl.trackmania.telemetry import (
                OpenPlanetClient, OpenPlanetClientConfig)
            telemetry = OpenPlanetClient(
                OpenPlanetClientConfig(host=host, port=port, timeout_s=timeout_s))
        if controller is None:
            if backend == "keyboard":
                from trackmaniarl.trackmania.keyboard_control import KeyboardController
                controller = KeyboardController()
            elif backend == "gamepad":
                # Needs the vgamepad package and the ViGEmBus driver.
                from trackmaniarl.trackmania.control import GamepadController
                controller = GamepadController(restart_input="keyboard")
            else:
                raise ValueError(f"unknown backend: {backend}")
        self.telemetry = telemetry
        self.controller = controller
        self.backend = backend

    # ---------------------------------------------------------------- reading
    def connect(self) -> None:
        self.telemetry.connect()

    def read_state(self, newest: bool = True) -> TelemetryState:
        """Return the newest (default) or the next queued telemetry frame."""
        frame = self.telemetry.read() if newest else self.telemetry.read_next()
        return TelemetryState(frame.values, frame.skipped_frames)

    # ---------------------------------------------------------------- control
    def apply_control(self, gas: float, brake: float, steer: float) -> None:
        """gas, brake in [0, 1]; steer in [-1 (left), 1 (right)]."""
        self.controller.apply(np.asarray([gas, brake, steer], dtype=np.float32))

    def apply_action(self, action: int) -> None:
        """Apply one of the 9 discrete actions from ``ACTIONS``."""
        if not 0 <= int(action) < len(ACTIONS):
            raise ValueError(f"invalid action {action}, expected 0..{len(ACTIONS) - 1}")
        self.apply_control(*ACTIONS[int(action)])

    def release(self) -> None:
        """Release all inputs."""
        self.apply_control(0.0, 0.0, 0.0)

    def restart(self) -> None:
        """Restart the race (Delete key / Give Up) - start of a new episode."""
        # Both TrackmaniaRL controllers release the inputs, bring the
        # Trackmania window to the front and press Delete (restart).
        self.controller.reset()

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
