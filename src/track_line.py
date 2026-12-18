from __future__ import annotations
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def calibrate_sigma(
    dir_x: np.ndarray, dir_z: np.ndarray, steer: np.ndarray, speed: np.ndarray
) -> float:
    yaw = np.unwrap(np.arctan2(dir_x, dir_z))
    dyaw = np.diff(yaw)
    moving = speed[1:] > 5.0
    s = float(np.sum(steer[:-1][moving] * dyaw[moving]))
    return 1.0 if s >= 0 else -1.0


@dataclass
class TrackLine:
    points: np.ndarray
    heading: np.ndarray
    ds: float
    sigma: float

    @classmethod
    def from_recording(
        cls, pos_x, pos_z, sigma: float, ds: float = 1.0, smooth_m: float = 5.0
    ) -> "TrackLine":
        p = np.column_stack([np.asarray(pos_z, float), sigma * np.asarray(pos_x, float)])
        keep = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.05])
        p = p[keep]
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(int(s[-1] // ds), 2)
        s_new = np.linspace(0, s[-1], n)
        pts = np.column_stack([np.interp(s_new, s, p[:, 0]), np.interp(s_new, s, p[:, 1])])
        k = max(1, int(smooth_m / ds))
        if k > 1 and len(pts) > 2 * k:
            kernel = np.ones(k) / k
            pad = np.vstack([np.repeat(pts[:1], k, 0), pts, np.repeat(pts[-1:], k, 0)])
            pts = np.column_stack([np.convolve(pad[:, i], kernel, "same")[k:-k] for i in range(2)])
        d = np.gradient(pts, axis=0)
        heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        return cls(points=pts, heading=heading, ds=float(s[-1] / (n - 1)), sigma=sigma)

    def save(self, path: str | Path) -> None:
        np.savez(path, points=self.points, heading=self.heading, ds=self.ds, sigma=self.sigma)

    @classmethod
    def load(cls, path: str | Path) -> "TrackLine":
        d = np.load(path)
        return cls(
            points=d["points"], heading=d["heading"], ds=float(d["ds"]), sigma=float(d["sigma"])
        )

    @property
    def length(self) -> float:
        return (len(self.points) - 1) * self.ds

    def to_plane(self, pos_x: float, pos_z: float) -> tuple[float, float]:
        return (pos_z, self.sigma * pos_x)

    def car_heading(self, dir_x: float, dir_z: float) -> float:
        return math.atan2(self.sigma * dir_x, dir_z)

    def nearest(self, a: float, b: float, hint: int, back: int = 10, ahead: int = 60) -> int:
        lo = max(0, hint - back)
        hi = min(len(self.points), hint + ahead + 1)
        seg = self.points[lo:hi]
        d2 = (seg[:, 0] - a) ** 2 + (seg[:, 1] - b) ** 2
        return lo + int(np.argmin(d2))

    def nearest_global(self, a: float, b: float) -> int:
        d2 = (self.points[:, 0] - a) ** 2 + (self.points[:, 1] - b) ** 2
        return int(np.argmin(d2))

    def lateral(self, idx: int, a: float, b: float) -> float:
        h = self.heading[idx]
        da, db = (a - self.points[idx, 0], b - self.points[idx, 1])
        return -math.sin(h) * da + math.cos(h) * db

    def turn_ahead(self, idx: int, metres: float) -> float:
        j = min(len(self.heading) - 1, idx + int(round(metres / self.ds)))
        return float(self.heading[j] - self.heading[idx])
