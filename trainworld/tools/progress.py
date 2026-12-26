"""Live, line-oriented status for long tools and their children."""
import os
import subprocess
import sys
import threading
import time

MARK = "progress "


def line_buffered():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)


class Progress:
    def __init__(self, what, total=None, every=60):
        self.what, self.total, self.every = what, total, every
        self.start = time.monotonic()
        self.label = ""
        self.count = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._tick, daemon=True)
        self.thread.start()

    def _tick(self):
        while not self.stop.wait(self.every):
            self._print()

    def note(self, label):
        self.label = label
        self._print()

    def _print(self):
        count = f" {self.count} of {self.total}" if self.total is not None else ""
        print(f"{MARK}{self.what}{count} {self.label} ({time.monotonic() - self.start:.0f}s)", flush=True)

    def step(self, label):
        self.count += 1
        self.note(label)

    def done(self):
        self.stop.set()
        self.thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.done()


def run_child(cmd, *, log=None, echo=False, parse=None, every=60, **popen):
    """Keep full output for failure reports while forwarding only progress unless echo is set.

    parse returns the latest count label or None for a line that leaves it unchanged.
    """
    popen.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0))
    name = " ".join([os.path.basename(cmd[0]), *map(str, cmd[1:2])])
    chunks = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", **popen) as child, Progress(name, every=every) as status:
        status.note("started")
        status.label = "still running"
        for line in child.stdout:
            chunks.append(line)
            if log is not None:
                log.write(line)
                log.flush()
            if echo or line.startswith(MARK):
                # a log opened in cp1252 can't hold every character a child prints (a check mark)
                encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
                print(line.encode(encoding, "replace").decode(encoding), end="", flush=True)
            if parse:
                status.label = parse(line) or status.label
    return subprocess.CompletedProcess(cmd, child.returncode, stdout="".join(chunks))
