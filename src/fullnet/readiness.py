"""Incrementally detect explicit fatal model-startup records."""
from pathlib import Path
import re


class StartupLogGuard:
    """Read bounded chunks; warnings and traceback source text are not fatal."""

    _level = re.compile(r"\b(?:DEBUG|INFO|WARNING|WARN|ERROR|CRITICAL)\b")
    _markers = ("WorkerProc hit an exception.", "EngineCore failed to start.",
                "Engine core initialization failed")

    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.partial = b""
        self.identity = None

    def check(self):
        try:
            with self.path.open("rb") as stream:
                stat = self.path.stat()
                identity = (stat.st_dev, stat.st_ino)
                if identity != self.identity or stat.st_size < self.offset:
                    self.offset = 0
                    self.partial = b""
                self.identity = identity
                stream.seek(self.offset)
                # One call catches up to 4 MiB without loading the whole log.
                for _ in range(64):
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    self.offset += len(chunk)
                    lines = (self.partial + chunk).split(b"\n")
                    self.partial = lines.pop()[-8192:]
                    for line in lines:
                        self._check_line(line)
                self._check_line(self.partial)
        except FileNotFoundError:
            return

    def _check_line(self, raw):
        line = raw.decode("utf-8", errors="replace")
        level = self._level.search(line)
        if level and level.group() in {"ERROR", "CRITICAL"} and any(marker in line for marker in self._markers):
            raise RuntimeError(f"model startup failed; {self.path}: {line[-2000:]}")
