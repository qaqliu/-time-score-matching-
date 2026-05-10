"""Simple timer utility for measuring execution time.

Provides a `Timer` class with start/stop/reset/lap, total elapsed time
accumulation, and context-manager support.
"""
from __future__ import annotations

import time
from typing import List, Optional


class Timer:
    """Simple wall-clock timer.

    Usage:
        t = Timer()
        t.start()
        ...
        t.stop()
        print(t.elapsed())

    Also supports context manager:
        with Timer() as t:
            ...
        print(t.elapsed())
    """

    def __init__(self, auto_start: bool = False) -> None:
        self._start: Optional[float] = None
        self._accum: float = 0.0
        self._laps: List[float] = []
        if auto_start:
            self.start()

    def start(self) -> None:
        """Start or resume the timer."""
        if self._start is None:
            self._start = time.perf_counter()

    def stop(self) -> float:
        """Stop the timer and return elapsed since last start.

        The elapsed time is added to the accumulated total.
        """
        if self._start is None:
            return 0.0
        now = time.perf_counter()
        elapsed = now - self._start
        self._accum += elapsed
        self._laps.append(elapsed)
        self._start = None
        return elapsed

    def lap(self) -> float:
        """Record a lap without stopping the timer.

        Returns the time since the last start (or last lap if stopped
        and started again). Does not reset the running timer.
        """
        if self._start is None:
            return 0.0
        now = time.perf_counter()
        elapsed = now - self._start
        self._laps.append(elapsed)
        # reset base time so subsequent lap measures incremental
        self._start = now
        self._accum += elapsed
        return elapsed

    def reset(self) -> None:
        """Reset accumulated time and laps."""
        self._start = None
        self._accum = 0.0
        self._laps.clear()

    def elapsed(self) -> float:
        """Return total elapsed time (accumulated + current running)."""
        running = 0.0
        if self._start is not None:
            running = time.perf_counter() - self._start
        return self._accum + running

    @property
    def laps(self) -> List[float]:
        """Return a copy of recorded lap times."""
        return list(self._laps)

    def __enter__(self) -> "Timer":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def __repr__(self) -> str:
        return f"<Timer elapsed={self.elapsed():.6f}s laps={len(self._laps)}>"


if __name__ == "__main__":
    # Simple usage demo
    import time

    print("Timer demo — start/stop and context manager")

    t = Timer()
    print("Start timer, sleep 0.2s, lap, sleep 0.1s, stop")
    t.start()
    time.sleep(0.2)
    lap1 = t.lap()
    time.sleep(0.1)
    last = t.stop()
    print(f"lap1={lap1:.6f}s last_segment={last:.6f}s total={t.elapsed():.6f}s laps={t.laps}")

    print("Context manager demo: sleep 0.15s")
    with Timer() as t2:
        time.sleep(0.15)
    print(f"context elapsed={t2.elapsed():.6f}s")
