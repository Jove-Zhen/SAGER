"""Run-scoped logging with restored process streams."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import logging
import sys


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False


@contextmanager
def run_logging(workspace):
    """Restore logging and streams on exit; importing the package has no side effects."""
    root = logging.getLogger()
    old_level = root.level
    with (workspace.root / "run.log").open("w", encoding="utf-8") as log:
        handler = logging.StreamHandler(log)
        handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        try:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                yield
        finally:
            root.removeHandler(handler)
            root.setLevel(old_level)
