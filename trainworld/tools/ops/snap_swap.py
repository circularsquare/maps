"""Run from the snapshot app directory under snap8800.py's build lock."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
import shared_lock  # noqa: E402

DIST, OLD, NEW = map(Path, ("dist", "dist-old", "dist-new"))
STAMP = NEW / ".snap-ready"


def identity():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip()
    packs = os.environ.get("TW_PACKS")
    freeze = Path(packs).parent.name if packs else "--live"
    return f"{commit}\n{freeze}\n".encode()


def prepare(key):
    if OLD.exists():
        if DIST.exists():
            shutil.rmtree(OLD)
        else:
            shared_lock.publish_dir(OLD, DIST)
    if NEW.exists():
        if STAMP.is_file() and STAMP.read_bytes() == key and (NEW / "index.html").is_file():
            print("Reusing finished dist-new for the same commit and freeze")
        else:
            shutil.rmtree(NEW)


def swap(key):
    if not STAMP.exists():
        shared_lock.write_atomic(STAMP, key)
    deadline = time.monotonic() + 90
    while True:
        try:
            if DIST.exists():
                shared_lock.publish_dir(DIST, OLD)
            shared_lock.publish_dir(NEW, DIST)
            break
        except OSError as error:
            if OLD.exists():
                shared_lock.publish_dir(OLD, DIST)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print(f"8800 swap failed: {error}. Rerun with the same commit and freeze to reuse dist-new.")
                return 3
            print(f"Something is reading 8800's files ({error}). Retrying in 2 seconds.", flush=True)
            time.sleep(min(2, remaining))
    (DIST / STAMP.name).unlink()
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare(identity())
    elif sys.argv[1:] == ["swap"]:
        sys.exit(swap(identity()))
    else:
        sys.exit(__doc__)
