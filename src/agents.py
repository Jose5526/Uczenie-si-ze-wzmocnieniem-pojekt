from __future__ import annotations
import random
from pathlib import Path
import numpy as np
from tm_interface import ACTIONS

GAS, COAST, BRAKE = (1.0, 0.0, -1.0)


def action_index(throttle: float, steer: float) -> int:
    gas, brake = (1.0, 0.0) if throttle > 0 else (0.0, 1.0) if throttle < 0 else (0.0, 0.0)
    return ACTIONS.index((gas, brake, float(steer)))


class RandomAgent:
    name = "losowy"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def act(self, obs, greedy: bool = True) -> int:
        return self.rng.randrange(len(ACTIONS))


class GasAgent:
    name = "zawsze gaz"

    def act(self, obs, greedy: bool = True) -> int:
        return action_index(GAS, 0)


class HeuristicAgent:
    name = "heurystyczny"

    def __init__(
        self,
        k_turn=1.5,
        k_head=1.2,
        k_lat=0.15,
        dead=0.08,
        sharp=0.6,
        brake_speed=0.7,
        coast_speed=0.5,
    ):
        self.k_turn, self.k_head, self.k_lat, self.dead = (k_turn, k_head, k_lat, dead)
        self.sharp, self.brake_speed, self.coast_speed = (sharp, brake_speed, coast_speed)

    def act(self, obs, greedy: bool = True) -> int:
        v, head, lat, t10, t30, t60 = (float(x) for x in obs[:6])
        u = self.k_turn * t10 - self.k_head * head - self.k_lat * lat * 10.0
        steer = 1 if u > self.dead else -1 if u < -self.dead else 0
        turn = max(abs(t30), abs(t60) * 0.7)
        if turn > self.sharp and v > self.brake_speed:
            throttle = BRAKE
        elif turn > self.sharp * 0.6 and v > self.coast_speed:
            throttle = COAST
        else:
            throttle = GAS
        return action_index(throttle, steer)


SPEED_BINS = np.array([5, 15, 25, 35, 50]) / 50.0
HEAD_BINS = np.array([-0.5, -0.2, -0.07, 0.07, 0.2, 0.5])
LAT_BINS = np.array([-8, -4, -1.5, 1.5, 4, 8]) / 10.0
TURN_BINS = np.array([-0.8, -0.3, -0.1, 0.1, 0.3, 0.8])
STATE_SHAPE = (len(SPEED_BINS) + 1, len(HEAD_BINS) + 1, len(LAT_BINS) + 1, len(TURN_BINS) + 1)


def discretize(obs) -> int:
    v, head, lat, t10, t30 = (float(x) for x in obs[:5])
    idx = (
        int(np.searchsorted(SPEED_BINS, v)),
        int(np.searchsorted(HEAD_BINS, head)),
        int(np.searchsorted(LAT_BINS, lat)),
        int(np.searchsorted(TURN_BINS, t30)),
    )
    return int(np.ravel_multi_index(idx, STATE_SHAPE))


class QLearningAgent:
    name = "Q-learning"

    def __init__(self, alpha=0.1, gamma=0.98, epsilon=1.0, seed: int | None = None):
        self.alpha, self.gamma, self.epsilon = (alpha, gamma, epsilon)
        self.q = np.zeros((int(np.prod(STATE_SHAPE)), len(ACTIONS)))
        self.rng = random.Random(seed)

    def act(self, obs, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.randrange(len(ACTIONS))
        row = self.q[discretize(obs)]
        best = np.flatnonzero(row == row.max())
        return int(best[self.rng.randrange(len(best))])

    def update(self, obs, action, reward, next_obs, terminated: bool) -> None:
        s, s2 = (discretize(obs), discretize(next_obs))
        target = reward if terminated else reward + self.gamma * self.q[s2].max()
        self.q[s, action] += self.alpha * (target - self.q[s, action])

    def save(self, path: str | Path) -> None:
        np.save(path, self.q)

    def load(self, path: str | Path) -> None:
        self.q = np.load(path)


def run_episode(env, agent, learn: bool = False, greedy: bool = True) -> dict:
    obs, info = env.reset()
    total, steps = (0.0, 0)
    while True:
        a = agent.act(obs, greedy=greedy)
        nobs, r, term, trunc, info = env.step(a)
        if learn:
            agent.update(obs, a, r, nobs, term)
        obs, total, steps = (nobs, total + r, steps + 1)
        if term or trunc:
            break
    return {
        "return": round(total, 2),
        "steps": steps,
        "race_time_s": round(info["race_time_s"], 2),
        "progress_m": round(info["progress_m"], 1),
        "progress_frac": round(min(info["progress_frac"], 1.0), 3),
        "finished": bool(info["finished"]),
        "end": info["end"],
        "collisions": info["collisions"],
        "off_track_steps": info["off_track_steps"],
    }
