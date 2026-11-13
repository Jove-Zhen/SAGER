"""Request boundaries without prompt or credential serialization."""
import json
import threading
import time


class ObservedClient:
    """Record call boundaries without serializing prompts, responses, or credentials."""

    def __init__(self, client, event_file):
        self._client = client
        self._event_file = event_file
        self._lock = threading.Lock()
        self.failed_calls = 0

    def __getattr__(self, name):
        return getattr(self._client, name)

    def _call(self, method, *args, **kwargs):
        properties = kwargs.get("properties", {})
        kind = next((key for key in ("facets", "ranking", "scores", "user_memory",
                     "incremental_update", "likes") if key in properties), method)
        start = time.time()
        status, error = "ok", None
        try:
            return getattr(self._client, method)(*args, **kwargs)
        except Exception as exc:
            status, error = "failed", type(exc).__name__
            with self._lock:
                self.failed_calls += 1
            raise
        finally:
            event = {"kind": kind, "started_at": start, "finished_at": time.time(),
                     "status": status, "error_type": error}
            try:
                with self._lock:
                    with self._event_file.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(event) + "\n")
            except Exception:
                if status == "ok":
                    with self._lock:
                        self.failed_calls += 1
                raise

    def generate_json(self, *args, **kwargs):
        return self._call("generate_json", *args, **kwargs)

    def generate(self, *args, **kwargs):
        return self._call("generate", *args, **kwargs)
