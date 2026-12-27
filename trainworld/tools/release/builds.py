"""Which release a build id belongs to (T-3770). feedback-inbox/builds.json maps each published build id (the base-36 stamp in
build.json, `version:` in a feedback report) to its release; deploy.py adds the new build when it publishes, so
nobody edits the file.

    label("mwlo7xyt")  -> "v0.4.1 (mwlo7xyt)"
    label("mxxxxxx")   -> "after v0.4.2 (mxxxxxx)"   newer than every listed build is after the newest release
    label("dev")       -> "dev"
    live()             -> "v0.5.1.1"                 newest non-beta release, or None
    before(id, table)  -> "my1szh8z"                 newest build of the non-beta release before the one id is in
"""
import json
import os
import re

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "feedback-inbox", "builds.json")  # served beside the inbox page
ID = re.compile(r"[a-z0-9]{6,10}")


def load(path=FILE):
    try:
        with open(path, encoding="utf-8") as f:
            b = json.load(f).get("builds")
        return b if isinstance(b, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def stamp_time(build):
    """The time a build stamp was made (vite.config.ts: Date.now() in base 36), or None for a stamp that isn't one."""
    try:
        t = int(build, 36) / 1000
    except ValueError:
        return None
    return t if 1.5e9 < t < 4e9 else None


def _full_releases(builds):
    """[(age order, id, release)] of the builds that are not betas."""
    return [
        (int(bid, 36), bid, rel.strip())
        for bid, rel in builds.items()
        if isinstance(bid, str) and ID.fullmatch(bid)
        and isinstance(rel, str) and rel.strip() and not rel.strip().lower().endswith("beta")
    ]


def live(path=FILE):
    """Newest non-beta release label from builds.json, or None when missing, unreadable, or beta-only."""
    return max(_full_releases(load(path)), default=(None, None, None))[2]


def before(build, builds):
    """KeyError or ValueError when `build` is not listed or no release came before its own."""
    release = builds[build].strip()
    return max(r for r in _full_releases(builds) if r[0] < int(build, 36) and r[2] != release)[1]


def label(build, builds=None):
    builds = load() if builds is None else builds
    if not isinstance(build, str) or not ID.fullmatch(build):
        return build
    if build in builds:
        return "%s (%s)" % (builds[build], build)
    n = int(build, 36)
    earlier = [b for b in builds if int(b, 36) < n]
    if not earlier:
        return build
    return "after %s (%s)" % (builds[max(earlier, key=lambda b: int(b, 36))], build)


def record(build, release, path=FILE):
    """Add `build` as part of `release` (newest first). A build already listed keeps its release."""
    builds = load(path)
    if not ID.fullmatch(build or "") or build in builds:
        return False
    rows = {build: release, **builds}
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('{\n  "builds": {\n%s\n  }\n}\n' % ",\n".join('    "%s": "%s"' % kv for kv in rows.items()))
    return True
