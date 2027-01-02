"""T-2962, T-4618: keep earlier builds' hashed files beside the new build's.

A tab opened before a publish (or before 8800's rebuild) still asks for the old build's lazy files: a
language's messages, a worker. So a build's folder keeps the files of the build before it, and of every
earlier build less than KEEP_DAYS old. `build-files.json` in the folder's root maps each file under
assets/ and fonts/ to the time (unix seconds) of the build that made it, with the folder's own build time
as "built". A folder with no manifest, or an old one (a plain list), counts everything it has as made by
the previous build.

    python trainworld/tools/keep_assets.py carry <old dist> <new dist>   before a dist swap: the new dist
        gets the old dist's files that are kept, and its own manifest
    keep_assets.carry_into(dest, dist)                                  deploy.py: dist's files into the
        website folder, the folder's files that are no longer kept removed
"""

import json
import os
import shutil
import sys
import time

MANIFEST = "build-files.json"
DIRS = ("assets", "fonts")
PROTECTED_PREFIXES = ("beta/",)
KEEP_DAYS = 2


def present(root):
    out = set()
    for d in DIRS:
        for r, _, fs in os.walk(os.path.join(root, d)):
            for f in fs:
                rel = os.path.relpath(os.path.join(r, f), root).replace(os.sep, "/")
                if not rel.startswith(PROTECTED_PREFIXES):
                    out.add(rel)
    return out


def load(root, now):
    """(built, {file: time of the build that made it}) of a folder: from its manifest, else everything it has
    counts as one build of time `now`; an old list manifest counts as one build of its own file's time."""
    m = os.path.join(root, MANIFEST)
    if not os.path.exists(m):
        return now, {rel: now for rel in present(root)}
    with open(m, encoding="utf-8") as manifest:
        data = json.load(manifest)
    if isinstance(data, list):
        built = int(os.path.getmtime(m))
        return built, {rel: built for rel in data}
    return data["built"], data["files"]


def write_manifest(root, built, files):
    with open(os.path.join(root, MANIFEST), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"built": built, "files": dict(sorted(files.items()))}, f, indent=0)


def kept(built, files, now):
    """The files of an earlier build that stay: the previous build's own, and older ones until KEEP_DAYS pass."""
    return {rel: t for rel, t in files.items() if t >= built or now - t < KEEP_DAYS * 86400}


def _copy(src_root, dst_root, rel):
    t = os.path.join(dst_root, *rel.split("/"))
    os.makedirs(os.path.dirname(t), exist_ok=True)
    shutil.copy2(os.path.join(src_root, *rel.split("/")), t)


def carry(old, new, now=None):
    """Into the new dist (not yet swapped in): the old dist's kept files that the new one lacks."""
    now = int(now or time.time())
    mine = present(new)
    files = {rel: now for rel in mine}
    n = 0
    if os.path.isdir(old):
        built, held = load(old, now)
        for rel, t in kept(built, held, now).items():
            if rel not in mine and os.path.exists(os.path.join(old, *rel.split("/"))):
                _copy(old, new, rel)
                files[rel] = t
                n += 1
    write_manifest(new, now, files)
    return n


def carry_into(dest, dist, dry=False, now=None):
    """dist's files go into dest (a website folder holding earlier publishes): dest's kept files stay, the rest
    go. Returns (kept, removed)."""
    now = int(now or time.time())
    built, mine = load(dist, now)
    exists = os.path.isdir(dest)
    keep = {}
    if exists:
        dbuilt, held = load(dest, now)
        keep = {rel: t for rel, t in kept(dbuilt, held, now).items() if rel not in mine}
    gone = (present(dest) - set(keep) - set(mine)) if exists else set()
    if not dry:
        for rel in gone:
            os.remove(os.path.join(dest, *rel.split("/")))
        for rel in sorted(mine):
            _copy(dist, dest, rel)
        write_manifest(dest, built, {**keep, **mine})
    return len(set(keep) & present(dest)) if exists else 0, len(gone)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "carry":
        print(f"carried {carry(sys.argv[2], sys.argv[3])} files from the previous build")
    else:
        sys.exit(__doc__)
