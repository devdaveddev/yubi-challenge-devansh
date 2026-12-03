"""Live calibration monitor: does the 90% interval still cover ~90% of prints?

Keeps a rolling window of hit/miss outcomes and raises an alarm when the
Wilson upper confidence bound on coverage falls below target. Alarms
therefore mean "statistically significant under-coverage", not noise.
In production this would page the desk and trigger a model review.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


def wilson_bounds(hits: int, n: int, z: float = 2.58) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


@dataclass
class CalibrationMonitor:
    target: float = 0.90
    window: int = 300
    z: float = 2.58  # 99% two-sided
    _buf: deque = field(default_factory=deque)
    alarm_days: list = field(default_factory=list)
    series: list = field(default_factory=list)  # (day, rolling coverage)

    def feed(self, day: int, covered: bool) -> bool:
        self._buf.append(bool(covered))
        if len(self._buf) > self.window:
            self._buf.popleft()
        n, hits = len(self._buf), sum(self._buf)
        alarm = False
        if n >= self.window // 2:
            _, hi = wilson_bounds(hits, n, self.z)
            alarm = hi < self.target
            self.series.append((day, hits / n))
        if alarm and (not self.alarm_days or self.alarm_days[-1] != day):
            self.alarm_days.append(day)
        return alarm

    def alarm_episodes(self, gap: int = 3) -> list[tuple[int, int]]:
        eps: list[list[int]] = []
        for d in self.alarm_days:
            if eps and d - eps[-1][1] <= gap:
                eps[-1][1] = d
            else:
                eps.append([d, d])
        return [tuple(e) for e in eps]
