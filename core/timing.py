"""Opt-in console logging and timing; silent unless VERBOSE is set (main.py -v)."""
import time
from contextlib import contextmanager

VERBOSE = False


def log(msg):
    """Print a timestamped line, only with -v."""
    if VERBOSE:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}")


@contextmanager
def timed(name):
    """Log how long the with-block took, only with -v."""
    t = time.perf_counter()
    log(f"{name} ...")
    yield
    log(f"{name} done in {time.perf_counter() - t:.2f}s")
