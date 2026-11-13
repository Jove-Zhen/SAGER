"""Apply one run's feature settings without inheriting stale switches."""

from contextlib import contextmanager
import os
from threading import RLock


_environment_lock = RLock()


FEATURE_DEFAULTS = {
    "skill_reranker": True,
    "listwise": True,
    "stat_skill": True,
    "sync_during_warmup": True,
    "sync_during_eval": False,
    "facet_filter": True,
    "skill_hints": True,
}


@contextmanager
def runtime_environment(features, trace_dir, debug_dir=None, debug_users=10, fixed_candidates=None):
    """Apply one resolved config without inheriting switches from older experiments."""
    if not _environment_lock.acquire(blocking=False):
        raise RuntimeError("Concurrent experiments require separate processes")
    try:
        prefixes = ("SAGER_",)
        saved = {k: v for k, v in os.environ.items() if k.startswith(prefixes)}
        for key in saved:
            del os.environ[key]
        try:
            for name, enabled in features.items():
                os.environ[f"SAGER_{name.upper()}"] = "1" if enabled else "0"
            os.environ["SAGER_TRACE_DIR"] = str(trace_dir)
            if fixed_candidates:
                os.environ["SAGER_FIXED_CANDIDATES"] = str(fixed_candidates)
            if debug_dir:
                os.environ["SAGER_DEBUG_PROMPTS"] = "1"
                os.environ["SAGER_DEBUG_DIR"] = str(debug_dir)
                os.environ["SAGER_DEBUG_PROMPTS_N"] = str(debug_users)
            yield
        finally:
            for key in list(os.environ):
                if key.startswith(prefixes):
                    del os.environ[key]
            os.environ.update(saved)
    finally:
        _environment_lock.release()
