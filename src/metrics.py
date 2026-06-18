import os
import time
import psutil


def memory_mb() -> float:
    """Current process RSS in megabytes."""
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024


class Timer:
    """Context manager: elapsed time in seconds available as .elapsed after exit."""

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
