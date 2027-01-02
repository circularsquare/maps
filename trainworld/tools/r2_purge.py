"""Remove old published versions of the game's data from R2 (r2:anitamaps/trainworld/<version>), safely.

    python trainworld/tools/r2_purge.py 2026-11-07c 2026-11-08          (dry run: says what it would do)
    python trainworld/tools/r2_purge.py 2026-11-07c 2026-11-08 --yes    (does it)

Refuses, whatever is asked:
- anything that is not a dated version (YYYY-MM-DD with an optional letter), so never terrain-world or the root;
- the versions the live and beta pages read (the tw-data meta in the website repo's trainsworld/index.html and
  trainsworld/beta/index.html, and on https://anita.garden/trainsworld/ and /trainsworld/beta/ if they answer), so a
  purge can't break the game players have open;
- every desktop download in the website repo or live desktop.json, refusing if either cannot be checked;
- the KEEP newest versions on R2, so a tab opened on a recent hotfix keeps its data;
- a version not on R2 (a typo).
This is the one way to delete from R2; the permission rule allows this script, never a bare `rclone purge`.
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.error
import urllib.request

import twpaths


REMOTE = "r2:anitamaps/trainworld"
LIVE_URLS = (
    "https://anita.garden/trainsworld/",
    "https://anita.garden/trainsworld/beta/",
)
KEEP = 3
DATED = re.compile(r"^\d{4}-\d{2}-\d{2}[a-z]?$")
META = re.compile(r'<meta name="tw-data" content="[^"]*/trainworld/([^/"]+)/"')


VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)+")
DESKTOP = "desktop.json"


def website():
    return twpaths.maps().parent / "website" / "trainsworld"


def data_folder(name):
    # v folders are never purged today. Keep them on the same list in case that changes.
    return isinstance(name, str) and (DATED.fullmatch(name) or (name.startswith("v") and VERSION.fullmatch(name[1:])))


def downloads(raw):
    def valid_file(f):
        return (isinstance(f, dict) and f.keys() == {"url", "size", "sha256"}
                and isinstance(f["url"], str) and re.fullmatch(r"https://[^/\s]+/\S+", f["url"])
                and type(f["size"]) is int and f["size"] > 0
                and isinstance(f["sha256"], str) and re.fullmatch("[a-f0-9]{64}", f["sha256"]))

    def valid(d):
        return (isinstance(d, dict) and d.keys() == {"version", "dataVersion", "files"}
                and isinstance(d["version"], str) and VERSION.fullmatch(d["version"]) and data_folder(d["dataVersion"])
                and isinstance(d["files"], list) and d["files"] and all(map(valid_file, d["files"])))

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate field in desktop.json")
        return obj

    obj = json.loads(raw, object_pairs_hook=unique)
    if not (isinstance(obj, dict) and obj.keys() == {"downloads"} and isinstance(obj["downloads"], list)
            and obj["downloads"] and all(map(valid, obj["downloads"]))):
        raise ValueError("invalid desktop.json")
    return obj["downloads"]


def local_downloads(site):
    try:
        raw = (site / DESKTOP).read_bytes()
    except FileNotFoundError:
        if not site.is_dir():
            raise
        return []
    return downloads(raw)


def desktop_versions(site):
    releases = local_downloads(site)
    try:
        req = urllib.request.Request(LIVE_URLS[0] + DESKTOP, headers={"User-Agent": "r2-purge-check"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status != 200 or resp.geturl() != req.full_url:
                raise ValueError("unexpected desktop.json response")
            releases.extend(downloads(resp.read()))
    except urllib.error.HTTPError as e:
        if e.code != 404 or e.filename != req.full_url:
            raise
    return {d["dataVersion"] for d in releases}


def live_versions():
    found = set()
    site = website()
    for page in (site / "index.html", site / "beta/index.html"):
        try:
            with open(page, encoding="utf-8") as f:
                found.update(META.findall(f.read()))
        except OSError:
            pass
    for url in LIVE_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "r2-purge-check"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                found.update(META.findall(resp.read().decode("utf-8", "ignore")))
        except Exception as e:  # the repo copy alone still guards
            print(f"   (live page {url} not read: {e})")
    if not found:
        sys.exit("could not find the live version (website trainsworld/index.html nor the live page): refusing")
    try:
        return found | desktop_versions(site)
    except Exception as e:
        sys.exit(f"cannot verify desktop.json: {e}. Refusing to purge")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("versions", nargs="+")
    ap.add_argument("--yes", action="store_true", help="really purge (default: dry run)")
    a = ap.parse_args()
    out = subprocess.run(["rclone", "lsf", REMOTE + "/", "--dirs-only"], capture_output=True, text=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if out.returncode:
        sys.exit("rclone lsf failed:\n" + out.stderr)
    on_r2 = sorted(d.rstrip("/") for d in out.stdout.split() if DATED.match(d.rstrip("/")))
    live = live_versions()
    newest = set(on_r2[-KEEP:])
    print(f"on R2: {', '.join(on_r2)}\nlive: {', '.join(sorted(live))}\nkept as newest {KEEP}: {', '.join(sorted(newest))}")
    bad = []
    for v in a.versions:
        why = ("not a dated version" if not DATED.match(v) else "the live version" if v in live
               else f"one of the newest {KEEP}" if v in newest else "not on R2" if v not in on_r2 else None)
        if why:
            bad.append(f"{v}: {why}")
    if bad:
        sys.exit("refused, nothing purged:\n  " + "\n  ".join(bad))
    for v in a.versions:
        cmd = ["rclone", "purge", f"{REMOTE}/{v}", "--s3-no-check-bucket"]
        print(("" if a.yes else "(dry run) ") + " ".join(cmd))
        if a.yes and subprocess.run(cmd, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode:
            sys.exit(f"purge of {v} failed")
    if not a.yes:
        print("dry run: add --yes to purge")


if __name__ == "__main__":
    main()
