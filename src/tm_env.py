from __future__ import annotations
import time
from dataclasses import dataclass
import gymnasium as gym
import numpy as np
from reward import RewardConfig, RewardInput, calculate_reward
from tm_interface import ACTIONS, TrackmaniaInterface
from track_line import TrackLine, wrap


@dataclass
class EnvConfig:
    dt: float = 0.1
    max_time_s: float = 60.0
    track_half_width: float = 12.0
    collision_speed_drop: float = 8.0
    stuck_time_s: float = 3.0
    start_grace_s: float = 3.0
    off_track_time_s: float = 2.0
    wrong_way_m: float = 20.0
    restart_mode: str = "race"
    start_timeout_s: float = 8.0


REWARD_CONFIG = RewardConfig(
    progress_weight=1.0,
    collision_penalty=10.0,
    off_track_penalty=1.0,
    time_penalty=1.0,
    finish_reward=100.0,
)


class TrackmaniaEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        line_path: str,
        tm: TrackmaniaInterface | None = None,
        config: EnvConfig = EnvConfig(),
        reward_config: RewardConfig = REWARD_CONFIG,
    ):
        self.line = TrackLine.load(line_path)
        self.cfg = config
        self.reward_config = reward_config
        self.tm = tm if tm is not None else TrackmaniaInterface()
        self.tm.connect()
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
        self.max_steps = int(round(config.max_time_s / config.dt))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.tm.release()
        self.tm.restart(self.cfg.restart_mode)
        deadline = time.monotonic() + self.cfg.start_timeout_s
        time.sleep(0.3)
        s = self.tm.read_state()
        while s.race_time_ms <= 0 and time.monotonic() < deadline:
            time.sleep(0.02)
            s = self.tm.read_state()
        a, b = self.line.to_plane(s.pos_x, s.pos_z)
        self.idx = self.line.nearest_global(a, b)
        self.start_idx = self.idx
        self.best_idx = self.idx
        self.steps = 0
        self.last_progress_step = 0
        self.off_track_steps = 0
        self.off_track_total = 0
        self.collisions = 0
        self.prev_speed = s.speed
        self.next_tick = time.monotonic() + self.cfg.dt
        self.state = s
        obs = self._obs(s)
        return (obs, self._info(s))

    def step(self, action: int):
        if not self.action_space.contains(int(action)):
            raise ValueError(f"invalid action {action}")
        self.tm.apply_action(int(action))
        delay = self.next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.next_tick = max(self.next_tick + self.cfg.dt, time.monotonic())
        s = self.tm.read_state()
        self.steps += 1
        a, b = self.line.to_plane(s.pos_x, s.pos_z)
        old_idx = self.idx
        self.idx = self.line.nearest(a, b, old_idx)
        progress_delta = (self.idx - old_idx) * self.line.ds
        if self.idx > self.best_idx:
            self.best_idx = self.idx
            self.last_progress_step = self.steps
        lateral = self.line.lateral(self.idx, a, b)
        off_track = abs(lateral) > self.cfg.track_half_width
        self.off_track_steps = self.off_track_steps + 1 if off_track else 0
        self.off_track_total += int(off_track)
        collision = self.prev_speed - s.speed > self.cfg.collision_speed_drop
        self.collisions += int(collision)
        self.prev_speed = s.speed
        finished = s.is_finished
        steps_per_s = 1.0 / self.cfg.dt
        stuck = (
            self.steps > self.cfg.start_grace_s * steps_per_s
            and self.steps - self.last_progress_step > self.cfg.stuck_time_s * steps_per_s
        )
        long_off = self.off_track_steps > self.cfg.off_track_time_s * steps_per_s
        wrong_way = (self.best_idx - self.idx) * self.line.ds > self.cfg.wrong_way_m
        reward = calculate_reward(
            RewardInput(
                progress_delta=progress_delta,
                collision=collision,
                off_track=off_track,
                elapsed_time=self.cfg.dt,
                finished=finished,
            ),
            self.reward_config,
        )
        terminated = finished or stuck or long_off or wrong_way
        truncated = not terminated and self.steps >= self.max_steps
        if terminated or truncated:
            self.tm.release()
        self.state = s
        info = self._info(s)
        info.update(
            collision=collision,
            off_track=off_track,
            finished=finished,
            end=(
                "meta"
                if finished
                else (
                    "zablokowanie"
                    if stuck
                    else (
                        "poza trasą"
                        if long_off
                        else "zła strona" if wrong_way else "limit czasu" if truncated else ""
                    )
                )
            ),
        )
        return (self._obs(s), float(reward), terminated, truncated, info)

    def close(self):
        self.tm.close()

    def _obs(self, s) -> np.ndarray:
        a, b = self.line.to_plane(s.pos_x, s.pos_z)
        lat = self.line.lateral(self.idx, a, b)
        head_err = wrap(self.line.car_heading(s.dir_x, s.dir_z) - self.line.heading[self.idx])
        return np.array(
            [
                s.speed / 50.0,
                head_err,
                lat / 10.0,
                self.line.turn_ahead(self.idx, 10),
                self.line.turn_ahead(self.idx, 30),
                self.line.turn_ahead(self.idx, 60),
                self.idx / max(1, len(self.line.points) - 1),
                float(abs(lat) <= self.cfg.track_half_width),
            ],
            dtype=np.float32,
        )

    def _info(self, s) -> dict:
        return {
            "steps": self.steps,
            "race_time_s": s.race_time_ms / 1000.0,
            "progress_m": (self.best_idx - self.start_idx) * self.line.ds,
            "progress_frac": self.best_idx / max(1, len(self.line.points) - 1),
            "speed_kmh": s.speed_kmh,
            "off_track_steps": self.off_track_total,
            "collisions": self.collisions,
            "skipped_frames": s.skipped_frames,
        }
