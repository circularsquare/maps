"""Publish anitabuilder (T-924): the data to Cloudflare R2, the app to the website repo.

    python trainworld/tools/deploy.py --dry-run                     what would go where, how much
    python trainworld/tools/deploy.py --version 2026-10-22 --smoked  do it, then stop before git
    python trainworld/tools/deploy.py --verify --version 2026-10-22  check the published copy
    python trainworld/tools/deploy.py --stage DIR --data-base URL    the website half into DIR, for a local test
    python trainworld/tools/deploy.py --retire-beta [--dry-run]     once a beta's series is live: its page goes to the main game
    python trainworld/tools/deploy.py --terrain-world [--terrain-dir dir] [--dry-run]   the terrain blocks to R2 (T-2901), once per data version

Run from the maps root. Nothing here commits or pushes; it prints the git commands.

During a batch, publish a build on a freeze (T-928) rather than one that copied data/packs mid-batch:
`python -I trainworld/pipeline/freeze.py build` (the newest freeze, the .tw-snap tree's code) prints
its dist, then `--dist <that dist>` here: the registry comes from the freeze (`frozen.json` names it).
The preflight refuses a freeze that is not publishable (freeze.py, T-5705), and a build on live data whose registry
lacks a zone once shipped.

What goes where. The build's `packs/` folder (city packs, market packs, outlines,
real saves, real-network graphs: about 1 GB in about 4,000 files) goes to
`r2:anitamaps/trainworld/<version>/`, read by the page from https://data.anita.garden/trainworld/<version>/.
Everything else in dist (index.html, assets/ with the JS, workers and WASM, fonts/, the favicon:
about 15 MB) goes to the website repo's `trainsworld/` (T-1707; its old `trainworld/` keeps only
redirect pages there, written in the same publish), since module workers and WASM must be
same-origin with the page. The page finds its data with game/dataBase.ts: the `tw-data` meta this
script writes into the published index.html, else `packs/` beside the page (every local build).
T-3707: `trainsworld/builds.json` lists the published builds' stamps, this one first, then the ones under 14 days old (the newest 3 at least; T-4570)
(dist/build.json holds the stamp); the account server keeps scores only from a build on it, so it goes live with the
page in the same website commit and needs no server deploy.

The terrain blocks (T-2901). 19k small files, about 0.7 GB, under one fixed prefix on R2 that is not the
release's (`r2:anitamaps/trainworld/terrain-world/v2/` since T-3372), so they go up once and not with every release. The build
holds them as hard links in `packs/terrain-world/`; a release leaves them out, the page finds them through the
`tw-terrain` meta, and a release is refused while the prefix on R2 is not complete.

Versioned prefix. Every object is uploaded `immutable` for a year, so a later upload goes to a new
version and never mixes with a browser's cached old files; the script refuses a version already on
R2 unless --resume. Old versions can be deleted once the new page is live (COMMANDS in notes/T-924.md).

Compression. R2 compresses nothing. JSON and GeoJSON are uploaded gzipped with
`Content-Encoding: gzip` (179 MB of market packs alone). The .bin packs go up as one gzip member per array
with the index in their header (T-2486, tools/packzip.py: about 0.54 of the size), with no Content-Encoding:
the clock worker and the walk grid read them with Range requests, and a range into a stream the browser
inflates is not a range into the file (religiondots/tools/deploy.py); the game maps a range onto the
members and inflates them itself. The .rgr graphs are gzip files the game inflates itself too.

`--s3-no-check-bucket` is required: without it rclone calls CreateBucket, which the token may not
do, and the copy fails with a 403 that looks like a dead token.
"""

import argparse
import datetime
import glob
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
TW = os.path.dirname(HERE)
MAPS = os.path.dirname(TW)
_RD_TOOLS = os.path.join(MAPS, "religiondots", "tools")
if not os.path.isdir(_RD_TOOLS):
    _RD_TOOLS = os.path.join(os.path.dirname(os.path.dirname(MAPS)), "religiondots", "tools")
sys.path.insert(0, _RD_TOOLS)
import web_wrap  # noqa: E402  front matter and the site's analytics include
sys.path.insert(0, HERE)
import keep_assets  # noqa: E402  T-2962: the previous build's hashed files stay beside the new ones
import master_tests  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "release"))
import builds as builds_table  # noqa: E402  T-3770: build id -> release
sys.path.insert(0, os.path.join(HERE, "ops"))
import disk  # noqa: E402
import pack_integrity  # noqa: E402  T-5435: the zones against their packs, shared with snap8800.py and check_resources.py
import freeze  # noqa: E402  on the path pack_integrity puts pipeline/ on

DIST = os.path.join(MAPS, ".tw-snap", "trainworld", "app", "dist")
STAGE = os.path.join(MAPS, "artifacts", "trainworld", "publish")
OFFLINE_LAYERS = os.path.join(MAPS, "artifacts", "trainworld", "offline")
# the data keeps its trainworld/ prefix on R2: old versions stay where they are, and nobody sees it
REMOTE = "r2:anitamaps/trainworld"
PUBLIC = "https://data.anita.garden/trainworld"
# T-2901: the terrain blocks' fixed prefix, shared by every release; a new data version gets a new vN
TERRAIN_PREFIX = "terrain-world/v2"
# T-1707: the game lives at /trainsworld/; the old /trainworld/ folder keeps only redirect pages
OLD_DIR = "trainworld"
CHANNEL_LIVE = "live"
CHANNEL_BETA = "beta"
# T-3707: the build's stamp (app/vite.config.ts), and the site's list of published ones the account server reads
BUILD_FILE = "build.json"
BUILDS_FILE = "builds.json"
BETA_FILE = "beta.json"
# T-4570: a build stays listed 14 days (its stamp is Date.now() in base 36, so the stamp holds its build time), and the
# newest 3 stay whatever their age; the server accepts at most 100 (shonei-server trainworld_builds.go)
BUILDS_DAYS = 14
BUILDS_MIN = 3
BUILDS_MAX = 100
SITE = "https://anita.garden/"
PAGE = SITE + freeze.SITE_DIR + "/"
OLD_PAGE = SITE + OLD_DIR + "/"

RCLONE_BASE = ["rclone", "--s3-no-check-bucket", "--checksum", "--transfers", "32", "--stats-one-line", "--stats", "30s"]
RCLONE = RCLONE_BASE + ["--header-upload", "Cache-Control: public, max-age=31536000, immutable"]
# T-8772: offline/<version>.json may be rewritten when a new layer (e.g. satellite) is added, so never immutable
RCLONE_MUTABLE = RCLONE_BASE + ["--header-upload", "Cache-Control: public, max-age=300"]
GZ = ["--header-upload", "Content-Encoding: gzip", "--header-upload", "Content-Type: application/json"]
GZ_EXT = (".json", ".geojson")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0 Safari/537.36"
DTYPE = pack_integrity.DTYPE
PACK_EXT = pack_integrity.ZONE_FILES
MB = 1e6
VERIFY_RETRY_S = 10


def files_under(root):
    for dp, _, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            yield os.path.relpath(p, root).replace("\\", "/"), p


def terrain_world_files(dist, root=None):
    """The build's terrain blocks (or those in `root`): (published name, path) pairs."""
    root = root or os.path.join(dist, "packs", "terrain-world")
    return list(files_under(root)) if os.path.isdir(root) else []


def r2_terrain_count():
    """Objects under the terrain prefix on R2, or None if it cannot be listed."""
    r = subprocess.run(["rclone", "lsf", "-R", "--files-only", "--s3-no-check-bucket", f"{REMOTE}/{TERRAIN_PREFIX}/"], capture_output=True, text=True)
    return None if r.returncode else len(r.stdout.split())


def is_gz(rel):
    """JSON goes up gzipped, except the realgraph index the page also probes for locally (tiny)."""
    return rel.endswith(GZ_EXT) and not rel.startswith("realgraph/")


def git(*args, cwd):
    return subprocess.run(["git", "-C", cwd, *args], capture_output=True, text=True).stdout.strip()


def blocks_listed(terrain):
    """How many blocks `index.bin` says have a file (its u32 at byte 12)."""
    path = dict(terrain)["index.bin"]
    with open(path, "rb") as f:
        return int.from_bytes(f.read(16)[12:16], "little")


def r2_files(version):
    """Every file name at the top of a data version on R2, or None when it can't be listed."""
    r = subprocess.run(["rclone", "lsf", f"{REMOTE}/{version}/", "--files-only", "--s3-no-check-bucket"],
                       capture_output=True, text=True, encoding="utf-8")
    return None if r.returncode else {l.strip() for l in r.stdout.splitlines() if l.strip()}


def preflight(dist, allow_dirty, app=None, r2_version=None):
    """The build's commit, the registry against the files, the sizes. Returns (problems, warnings, info).
    With r2_version (--skip-data) the registry is checked against that version's files on R2: the build's own
    packs/ never ship then, and a country run may be rewriting data/packs under it."""
    problems, warnings = [], []
    packs = os.path.join(dist, "packs")
    if not os.path.isfile(os.path.join(dist, "index.html")) or not os.path.isdir(packs):
        return [f"no build at {dist} (index.html and packs/)"], [], {}
    if maps := sorted(rel for rel, _ in files_under(dist) if rel.lower().endswith(".map")):
        problems.append(f"the build has source maps, which are never published: {', '.join(maps[:5])}")
    # T-928: a build on a freeze (pipeline/freeze.py build) names its freeze and the app it built
    fz = Path(dist) / "frozen.json"
    frozen = json.loads(fz.read_text(encoding="utf-8")) if fz.is_file() else None
    if frozen:
        if frozen.get("check"):
            return ["cannot deploy a check build. Rebuild with freeze.py build without --check"], warnings, {}
        app = app or frozen["app"]
        if not os.path.isdir(frozen["freeze"]):  # its registry is the one checked against the packs below
            return [f"freeze {frozen['stamp']} is gone (newer freezes rotated it out), so neither its registry nor whether it is "
                    f"publishable can be checked: build the newest publishable freeze (freeze.py list)"], warnings, {}
        bad = freeze.check(frozen["freeze"])
        if bad:
            warnings.append(f"freeze {frozen['stamp']} changed since the build ({len(bad)} files: {bad[0]}); the build copied it as it was")
        # T-5705 A1: never publish a freeze carrying or lacking a zone, or without its intercity drives
        why = freeze.publishable_at(frozen["freeze"])
        if why:
            problems.append(f"freeze {frozen['stamp']} is not publishable: {'; '.join(why[:12])}. Build the newest publishable one (freeze.py list)")
    # T-4199: the corridor file freeze.py build made (strict: fareBits current, the freeze's drives) is the one in the build;
    # whether the shipped WASM accepts it is only known by running that WASM (it holds the source key), which the build's
    # own corridor_file.mjs run did on the tree's WASM
    if frozen:
        want = (frozen.get("corridors") or {}).get("sha256")
        have = {hashlib.sha256(open(p, "rb").read()).hexdigest() for p in glob.glob(os.path.join(dist, "assets", "market-corridors*.bin"))}
        if not want:
            problems.append("frozen.json has no corridor file (T-4199): rebuild with freeze.py build, or every load works the corridors out")
        elif want not in have:
            problems.append("the build's corridor file is not the one freeze.py build made for it: rebuild")
    app = app or os.path.dirname(dist)
    repo = git("rev-parse", "--show-toplevel", cwd=app)
    head = git("rev-parse", "--short", "HEAD", cwd=app)
    dirty = git("status", "--porcelain", "--", "trainworld", cwd=app)
    if dirty and not allow_dirty:
        problems.append(f"{repo} has uncommitted trainworld changes; publish a build of a commit (the .tw-snap tree), or --allow-dirty")
    if untested := master_tests.refusal(head, repo, here=True):
        problems.append(untested)
    commit_t = int(git("log", "-1", "--format=%ct", cwd=app) or 0)
    built_t = os.path.getmtime(os.path.join(dist, "index.html"))
    if built_t < commit_t:
        problems.append(f"dist/index.html is older than {head}: rebuild before publishing")
    assets = os.path.join(dist, "assets")
    if not any("tw-data" in open(p, encoding="utf-8", errors="ignore").read()
               for p in (os.path.join(assets, f) for f in os.listdir(assets)) if p.endswith(".js")):
        problems.append("the build has no game/dataBase.ts (T-924): it would read packs/ beside the page and find nothing")
    if not build_stamp(dist):
        problems.append("the build has no build.json (T-3707): its scores would never be kept; rebuild with the current vite.config.ts")
    elif os.path.isfile(os.path.join(app, "unofficial-build.txt")):
        problems.append("the app has unofficial-build.txt (T-3707): every game it plays would be marked modded")

    reg, rows = pack_integrity.load_game(game=os.path.join(frozen["freeze"], "game") if frozen else os.path.join(app, "src", "game"))
    ids = [c["id"] for c in reg["cities"]]
    if not frozen and not r2_version:  # a build uploading live data/packs: the same rule as a freeze's, on the app's registry
        root = os.path.dirname(app)
        base = freeze.baseline(root)
        got = freeze.classify(set(ids), root, base)
        if got is None:
            problems.append(freeze.shipped_message(None, "the build's registry", base))
        elif got[0] or got[1]:
            why = freeze.zones_in_words(freeze.zone_states(got, root, base))
            problems.append(f"the build's registry lacks zones once shipped: {'; '.join(why[:12])}. Publish a build on the "
                            f"newest publishable freeze (freeze.py list, freeze.py build)")
    missing = []
    live = r2_files(r2_version) if r2_version else None
    if r2_version and live is None:
        problems.append(f"could not list {REMOTE}/{r2_version}/ to check the registry against it")
    if not r2_version:
        # T-5435: the build's zones against the packs it ships (files, headers, market packs, rows, drives)
        problems += pack_integrity.check(reg, rows, packs).lines()
    if live is not None:
        missing += [c + ext for c in ids for ext in PACK_EXT if c + ext not in live]
        missing += [f for f in ("outlines.json", "market-drives.bin") if f not in live]
        if "market-drives.bin" in live:
            try:
                served_zones_index(f"{PUBLIC}/{r2_version}/")  # a table it can't read stops the publish
                if "market-zones.bin" not in live:
                    missing.append("market-zones.bin")
            except (OSError, ValueError, zlib.error) as e:
                problems.append(f"could not read {r2_version}/market-drives.bin ({e})")
    for f in ([] if r2_version else ["outlines.json", "realgraph/index.json"]):
        if not os.path.isfile(os.path.join(packs, f)):
            missing.append(f)
    try:
        for cc in ([] if r2_version else json.load(open(os.path.join(packs, "realgraph", "index.json"), encoding="utf-8"))["regions"]):
            if not os.path.isfile(os.path.join(packs, "realgraph", cc + ".rgr")):
                missing.append(f"realgraph/{cc}.rgr")
    except (OSError, ValueError, KeyError):
        pass
    if not r2_version and not os.path.isfile(os.path.join(packs, "place-index", "index.json")):
        warnings.append("the build has no packs/place-index/: search finds near towns only (pipeline/place_index.py, then rebuild)")
    if missing:
        where = f"on R2 at {r2_version}" if r2_version else "in the build"
        problems.append(f"{len(missing)} files the registry needs are not {where}: {', '.join(missing[:12])}{' ...' if len(missing) > 12 else ''}")

    site = [(r, os.path.getsize(p)) for r, p in site_files(dist)]
    data = [(r, os.path.getsize(p)) for r, p in files_under(packs) if not r.startswith("terrain-world/")]
    terrain = terrain_world_files(dist)
    if not any(r == "index.bin" for r, _ in terrain):
        problems.append("the build has no packs/terrain-world/index.bin: run pipeline/world_terrain.py build, and rebuild")
    if terrain and len(terrain) != blocks_listed(terrain) + 1:
        problems.append(f"packs/terrain-world has {len(terrain) - 1} blocks and its index.bin lists {blocks_listed(terrain)}")
    for r, s in site:
        if s > 100 * MB:
            problems.append(f"{r} is {s / MB:.0f} MB: over GitHub's 100 MB file limit")
        elif s > 50 * MB:
            warnings.append(f"{r} is {s / MB:.0f} MB: GitHub warns over 50 MB")
        if os.path.basename(r).startswith(("_", ".")):
            problems.append(f"{r}: Jekyll skips files starting with _ or .")
    site_total = sum(s for _, s in site)
    if site_total > 900 * MB:
        problems.append(f"the website part is {site_total / MB:.0f} MB, near Pages' 1 GB site limit")
    for r, s in data:
        if s > 100 * MB:
            warnings.append(f"packs/{r} is {s / MB:.0f} MB")
    return problems, warnings, {"commit": head, "repo": repo, "app": app, "zones": len(ids), "site": site, "data": data, "frozen": frozen}


def site_dir_for(channel):
    return freeze.CHANNELS[channel]


def page_url_for(channel):
    return PAGE if channel == CHANNEL_LIVE else f"{PAGE}beta/"


def summary(info, channel=CHANNEL_LIVE, data_prefix="<version>"):
    fz = info.get("frozen")
    print(f"build of {info['commit']} in {info['repo']}, {info['zones']} zones (channel {channel})"
          + (f", data from freeze {fz['stamp']} ({fz['label'] or 'no label'})" if fz else ", data from data/packs at build time") + "\n")
    groups = {}
    for r, s in info["data"]:
        k = r.split("/")[0] + "/" if "/" in r else next((e for e in [".boundary.geojson", ".places.json", ".market.json", ".bin"] if r.endswith(e)), r if r in ("outlines.json", "realms.geojson") else ".json")
        g = groups.setdefault(k, [0, 0, 0])
        g[0] += 1
        g[1] += s
        g[2] += 0 if is_gz(r) or ("/" not in r and r.endswith(".bin")) else s  # T-2486: top-level .bin go up packed
    print(f"R2 {REMOTE}/{data_prefix}/  ({PUBLIC}/{data_prefix}/)")
    for k, (n, s, raw) in sorted(groups.items(), key=lambda x: -x[1][1]):
        print(f"   {k:20s} {n:5d} files {s / MB:8.1f} MB  {'raw' if raw else 'gzipped'}")
    tot = sum(s for _, s in info["data"])
    print(f"   {'total':20s} {len(info['data']):5d} files {tot / MB:8.1f} MB\n")
    site_rel = site_dir_for(channel).replace("/", os.sep)
    extra = f"  (and {OLD_DIR}{os.sep} becomes redirects)" if channel == CHANNEL_LIVE else "  (live untouched)"
    print(f"website {freeze.WEBSITE}{os.sep}{site_rel}{os.sep}{extra}")
    groups = {}
    for r, s in info["site"]:
        k = r.split("/")[0]
        g = groups.setdefault(k, [0, 0])
        g[0] += 1
        g[1] += s
    for k, (n, s) in sorted(groups.items(), key=lambda x: -x[1][1]):
        print(f"   {k:20s} {n:5d} files {s / MB:8.1f} MB")
    print(f"   {'total':20s} {len(info['site']):5d} files {sum(s for _, s in info['site']) / MB:8.1f} MB, largest {max(s for _, s in info['site']) / MB:.1f} MB\n")


def gzip_to(src, dst):
    """mtime 0, so the same bytes give the same file and --checksum skips it next time."""
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    with open(src, "rb") as fi, open(tmp, "wb") as fo, gzip.GzipFile(fileobj=fo, mode="wb", compresslevel=6, mtime=0) as gz:
        shutil.copyfileobj(fi, gz, 1 << 20)
    os.replace(tmp, dst)


def stage_bins(packs, version, jobs):
    """T-2486: the packs' .bin as gzip members, their headers with the index, market-drives.bin gzipped, market-zones.bin as it is
    (tools/packzip.py), checked against the build's raw files before anything goes up."""
    out = os.path.join(STAGE, version, "bin")
    tool = os.path.join(HERE, "packzip.py")
    for cmd in ("pack", "check"):
        rc = subprocess.call([sys.executable, "-I", tool, cmd, packs, out, "--all", "--jobs", str(jobs)])
        if rc:
            sys.exit(f"packzip {cmd} failed: nothing uploaded")
    return out


def stage_gz(packs, version, headers=None):
    """`headers`: a folder whose .json files replace the build's (the packed packs' headers)."""
    out = os.path.join(STAGE, version, "gz")
    jobs = [(r, p) for r, p in files_under(packs) if is_gz(r)]
    if headers:
        jobs = [(r, os.path.join(headers, r) if "/" not in r and os.path.exists(os.path.join(headers, r)) else p) for r, p in jobs]
    raw = comp = 0
    for i, (r, p) in enumerate(jobs):
        d = os.path.join(out, *r.split("/"))
        gzip_to(p, d)
        raw += os.path.getsize(p)
        comp += os.path.getsize(d)
        if i % 500 == 0:
            print(f"   compressing {i}/{len(jobs)}", flush=True)
    print(f"   {len(jobs)} files, {raw / MB:.0f} MB -> {comp / MB:.0f} MB in {out}")
    return out


def run(cmd, dry):
    print("   " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if dry:
        return 0
    return subprocess.call(cmd)


def remote_versions():
    r = subprocess.run(["rclone", "lsf", REMOTE + "/", "--dirs-only", "--s3-no-check-bucket"], capture_output=True, text=True)
    if r.returncode:
        return None
    return [l.strip("/") for l in r.stdout.split()]


def page_html(dist, base, channel=CHANNEL_LIVE):
    src = open(os.path.join(dist, "index.html"), encoding="utf-8").read()
    anchor = '<meta charset="utf-8" />'
    if anchor not in src:
        raise SystemExit("index.html has no <meta charset> to put the tw-data meta after")
    terrain = f"{PUBLIC}/{TERRAIN_PREFIX}/"
    metas = f'\n    <meta name="tw-data" content="{base}" />\n    <meta name="tw-terrain" content="{terrain}" />'
    if channel == CHANNEL_BETA:
        metas += '\n    <meta name="tw-channel" content="beta" />'
    return src.replace(anchor, anchor + metas, 1)


def build_stamp(dist):
    """T-3707: the build's stamp (app/vite.config.ts writes dist/build.json), or None."""
    try:
        b = json.load(open(os.path.join(dist, BUILD_FILE), encoding="utf-8")).get("build")
    except (OSError, ValueError, AttributeError):
        return None
    return b if isinstance(b, str) and re.fullmatch(r"[a-z0-9]{1,32}", b) else None


def published_builds(dest, stamp, now=None, key="builds"):
    """T-3707: the site's list of published builds with `stamp` first: the account server takes a score only from a
    build on it (shonei-server trainworld_builds.go). T-4570: the builds before it stay while they are under
    BUILDS_DAYS old, so tabs open across several publishes still count, and the newest BUILDS_MIN stay regardless."""
    now = time.time() if now is None else now
    try:
        old = json.load(open(os.path.join(dest, BUILDS_FILE), encoding="utf-8")).get(key) or []
    except (OSError, ValueError, AttributeError):
        old = []
    out = [stamp]
    for b in old:
        if not isinstance(b, str) or b in out:
            continue
        t = builds_table.stamp_time(b)
        if len(out) < BUILDS_MIN or (t is not None and now - t < BUILDS_DAYS * 86400):
            out.append(b)
    return out[:BUILDS_MAX]


def newest_update(app):
    """The version of the newest entry in the app's list of updates ("v0.5.0.6")."""
    ts = (Path(app) / "src" / "ui" / "updates.ts").read_text(encoding="utf-8")
    return re.search(r'^    version: "(v[\d.]+)"', ts, re.M).group(1)


def beta_refusal(app):
    """T-7482: why this app cannot go out as a beta, or None. A beta keeps its saves under its series' name (trackBuild.ts
    BETA_CHANNEL), so an update of the last series cut from code that names the next one would open with an empty list.
    Release code from before the names has only the one its beta always had."""
    try:
        code = (Path(app) / "src" / "game" / "trackBuild.ts").read_text(encoding="utf-8")
        if "BETA_CHANNEL" not in code:
            return None
        series = re.search(r'^export const BETA_CHANNEL = "beta-(\d+\.\d+)";', code, re.M).group(1)
        version = newest_update(app)
    except (OSError, AttributeError) as e:
        return f"the beta's series or version could not be read ({e})"
    if version[1:].split(".")[:2] == series.split("."):
        return None
    return (f"this code's beta is {series} (BETA_CHANNEL in trackBuild.ts) but its newest update is {version}: its players would "
            "find none of their beta saves. Cut the update from that release's own code")


def record_release(dist, app, dry, channel):
    """Read the label from the build's own tree. A beta's changelog can still lead with the last live release."""
    stamp = build_stamp(dist)
    src = Path(app) / "src"
    try:
        if channel == CHANNEL_BETA:
            messages = src / "i18n" / "messages" / "en.json"
            release = json.loads(messages.read_text(encoding="utf-8")).get("beta.version")
        else:
            release = newest_update(app)
    except (OSError, AttributeError, json.JSONDecodeError):
        release = None
    if not stamp or not release:
        print("   builds.json: build id or release not found, not recorded")
        return
    done = False if dry else builds_table.record(stamp, release)
    print(f"   feedback-inbox/builds.json: {stamp} = {release}" + (" (dry run)" if dry else "" if done else " (already listed)"))


def record_upload(frozen, prefix):
    """False only when the build has a freeze and it could not be recorded."""
    if not frozen:
        print(f"no freeze recorded for {prefix}: the next freezes compare with the previous publish")
        return True
    try:
        freeze.mark_uploaded(frozen["freeze"], prefix)
    except (OSError, ValueError) as e:
        print(f"warning: uploaded {prefix} but could not record its freeze ({e}). Retry with "
              f"python -I trainworld/pipeline/freeze.py uploaded {frozen['stamp']} {prefix}")
        return False
    return True


def drop_staged(prefix):
    """The packed copy of an upload R2 has answered for (`--resume` packs it again)."""
    folder = os.path.join(STAGE, prefix)
    removed, freed = disk.remove_own(folder, disk.STAGED, MAPS)
    print(f"   {folder}: " + (f"the upload's copy removed, {freed / 1e9:.1f} GB" if removed else "the upload's copy could not be removed"))


def site_files(dist):
    # The freeze record contains local paths and cannot describe the served data after --skip-data.
    return ((r, p) for r, p in files_under(dist) if not r.startswith("packs/") and r != "frozen.json")


def copy_site(dist, dest, base, dry, channel=CHANNEL_LIVE):
    """dist minus packs/ into dest (the website's trainsworld/ or trainsworld/beta/), index.html wrapped for Jekyll,
    and builds.json (live keeps ranked builds; beta marks builds unranked and leaves live builds.json untouched)."""
    print(f"   {dist} -> {dest}  (index.html with tw-data = {base}, channel = {channel})")
    stamp = build_stamp(dist)
    if channel == CHANNEL_BETA:
        unranked = published_builds(dest, stamp, key="unranked")
        builds_payload = {"builds": [], "unranked": unranked}
        print(f"   {BUILDS_FILE}: unranked ({', '.join(unranked)})")
        print(f"   {BETA_FILE}: active")
    else:
        builds = published_builds(dest, stamp)
        builds_payload = {"builds": builds}
        print(f"   {BUILDS_FILE}: {', '.join(builds)}")
    if dry:
        return
    os.makedirs(dest, exist_ok=True)
    # T-2962: a tab open across this publish still asks for the previous build's hashed files, so they stay;
    # the ones older than that go (tools/keep_assets.py). index.html keeps its front matter.
    kept, gone = keep_assets.carry_into(dest, dist)
    print(f"   assets/ and fonts/: the previous build's {kept} files kept, {gone} older ones removed")
    (Path(dest) / "frozen.json").unlink(missing_ok=True)
    for r, p in site_files(dist):
        if r in ("index.html", BUILD_FILE) or r.split("/")[0] in keep_assets.DIRS or r == keep_assets.MANIFEST:
            continue
        t = os.path.join(dest, *r.split("/"))
        os.makedirs(os.path.dirname(t), exist_ok=True)
        shutil.copy2(p, t)
    # Front matter only, no analytics include: the game page leaves the site's Google Analytics out
    # (Anita, 2026-10-29, T-1833), so web_wrap.wrap, which adds it, is not used here.
    page = os.path.join(dest, "index.html")
    fm = web_wrap.existing_front_matter(page) or "---\nsitemap: false\n---\n"
    open(page, "w", encoding="utf-8", newline="").write(fm + page_html(dist, base, channel))
    with open(os.path.join(dest, BUILDS_FILE), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(builds_payload) + "\n")
    if channel == CHANNEL_BETA:
        with open(os.path.join(dest, BETA_FILE), "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"active": True}) + "\n")


REDIRECT = """{fm}<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <title>trainsworld</title>
    <link rel="canonical" href="{canon}" />
    <script>location.replace("{rel}" + location.search + location.hash);</script>
    <meta http-equiv="refresh" content="0; url={rel}" />
    <meta name="robots" content="noindex" />
  </head>
  <body>
    <p>trainsworld has moved to <a href="{rel}">anita.garden/{new}/{page}</a>.</p>
  </body>
</html>
"""
# the old folder's pages besides index.html that people may have linked to
OLD_PAGES = ("privacy.html", "terms.html")


def write_redirect(path, rel, page=""):
    """`path` becomes a page that goes to the game's `page` at `rel`, keeping its front matter."""
    fm = web_wrap.existing_front_matter(path) or "---\nsitemap: false\n---\n"
    html = REDIRECT.format(fm=fm, canon=PAGE + page, rel=rel, new=freeze.SITE_DIR, page=page)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)


def retire_beta(dest, dry):
    """T-7482: the beta's page sends its players to the main game, which has their saves, and beta.json says no beta is on.
    Its assets stay, so tabs open on it keep working."""
    print(f"   {dest}: index.html redirects to ../, {BETA_FILE}: not active; assets kept")
    if dry:
        return
    write_redirect(os.path.join(dest, "index.html"), "../")
    with open(os.path.join(dest, BETA_FILE), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"active": False}) + "\n")


def write_redirects(old, dry):
    """T-1707: the website's trainworld/ becomes redirect pages into trainsworld/, keeping the query and
    hash (JS; the meta refresh and the link for no-JS drop them). index.html keeps its front matter, as
    web_wrap does; the old build's files (assets/, fonts/, the favicon, anything else) go."""
    print(f"   {old}: index.html, {', '.join(OLD_PAGES)} redirect to ../{freeze.SITE_DIR}/; everything else there removed")
    if dry:
        return
    os.makedirs(old, exist_ok=True)
    for name in os.listdir(old):
        p = os.path.join(old, name)
        if name in ("index.html",) + OLD_PAGES:
            continue
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    for name in ("index.html",) + OLD_PAGES:
        page = "" if name == "index.html" else name
        write_redirect(os.path.join(old, name), f"../{freeze.SITE_DIR}/{page}", page)


def fetch(url, headers):
    """The whole body, a gzip Content-Encoding undone."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, **headers})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read()
        return r.status, r.headers, gzip.decompress(body) if r.headers.get("Content-Encoding") == "gzip" else body


def served_header(base, zid):
    """A zone pack's header as served, parsed; None when it is not there (404)."""
    try:
        _, _, body = fetch(f"{base}{zid}.json", {"Accept-Encoding": "gzip", "Origin": "https://anita.garden"})
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    return json.loads(body)


def raw_headers_on_r2(version, zones):
    """T-2486: why a resume into `version` would pair packed .bin with raw headers, or None. Headers go up last, so
    one already there without `bin_gz` means the version holds a raw upload. `zones`: a few to look at."""
    base = f"{PUBLIC}/{version}/"
    for z in zones:
        try:
            h = served_header(base, z)
        except Exception as e:  # noqa: BLE001
            return f"its {z}.json could not be read ({e})"
        if h is not None and "bin_gz" not in h:
            return f"its {z}.json has no bin_gz (a raw upload)"
    return None


def range_through_members(base, zid="nyc", name="water_row"):
    """T-2486: one array read by Range through its gzip members equals the same bytes of the whole file inflated."""
    h = served_header(base, zid)
    z = (h or {}).get("bin_gz")
    if not z:
        return False, f"{zid}.json has no bin_gz"
    a = next(a for a in h["arrays"] if a["name"] == name)
    s, e = a["offset"], a["offset"] + a["count"] * DTYPE[a["dtype"]]
    parts = z["parts"]
    ends = [p[0] for p in parts[1:]] + [z["size"]]
    ks = [k for k, p in enumerate(parts) if p[0] < e and ends[k] > s]
    z0, z1 = parts[ks[0]][1], parts[ks[-1]][1] + parts[ks[-1]][2]
    c, _, buf = fetch(f"{base}{zid}.bin", {"Range": f"bytes={z0}-{z1 - 1}", "Origin": "https://anita.garden"})
    if c != 206:
        return False, f"Range answered {c}"
    span = b"".join(zlib.decompress(buf[parts[k][1] - z0:parts[k][1] - z0 + parts[k][2]], 31) for k in ks)
    got = span[s - parts[ks[0]][0]:e - parts[ks[0]][0]]
    _, _, whole = fetch(f"{base}{zid}.bin", {"Origin": "https://anita.garden"})
    raw = b"".join(zlib.decompress(whole[p[1]:p[1] + p[2]], 31) for p in parts)
    if len(raw) != z["size"]:
        return False, f"whole file inflates to {len(raw)}, not {z['size']}"
    return got == raw[s:e] and len(got) == e - s, f"{name}, {e - s} bytes from {len(ks)} member(s), {z1 - z0} fetched"


def served_zones_index(base):
    """T-7520: `pack_integrity.zones_index` of the drives table served at `base`."""
    _, _, body = fetch(base + "market-drives.bin", {"Origin": "https://anita.garden"})
    return pack_integrity.zones_index(zlib.decompress(body, 31))


def detours_by_range(base):
    """T-7520: a zone's block of market-zones.bin, read by Range where the live drives table says it is, inflates to
    whole groups."""
    index = served_zones_index(base)
    zid = "nyc" if "nyc" in index else next(iter(index))
    at, n = index[zid]
    c, h, buf = fetch(base + "market-zones.bin", {"Range": f"bytes={at}-{at + n - 1}", "Origin": "https://anita.garden"})
    if c != 206 or len(buf) != n or not h.get("Access-Control-Allow-Origin"):
        return False, f"Range answered {c} with {len(buf)} of {n} bytes, CORS {h.get('Access-Control-Allow-Origin') or 'none'}"
    groups = int.from_bytes(zlib.decompress(buf, 31)[:4], "little")
    return groups > 0, f"{zid}, {n} bytes, {groups} groups"


def verify(version, page, channel=CHANNEL_LIVE):
    """The URLs that failed, [] when all is well."""
    failed = []

    def result(good, url, text):
        print(f"   {'PASS' if good else 'FAIL'} {text}")
        if not good:
            failed.append(url)

    base = f"{PUBLIC}/{version}/"
    page_url = page_url_for(channel)
    site_path = os.path.join(freeze.WEBSITE, *site_dir_for(channel).split("/"))
    terrain = f"{PUBLIC}/{TERRAIN_PREFIX}/index.bin"
    checks = [
        ("the terrain blocks' index is on R2, immutable, with CORS", terrain, {"Origin": "https://anita.garden"},
         lambda c, h: c == 200 and not h.get("Content-Encoding") and "immutable" in (h.get("Cache-Control") or "") and h.get("Access-Control-Allow-Origin")),
        ("a .bin answers a Range request raw", base + "nyc.bin", {"Range": "bytes=0-99", "Origin": "https://anita.garden"},
         lambda c, h: c == 206 and not h.get("Content-Encoding") and h.get("Access-Control-Allow-Origin")),
        ("a .bin is packed (T-2486)", base + "nyc.bin", {"Range": "bytes=0-1", "Origin": "https://anita.garden"}, "gzip"),
        ("the drives table is gzipped (T-2486)", base + "market-drives.bin", {"Range": "bytes=0-1", "Origin": "https://anita.garden"}, "gzip"),
        ("a pack header is gzipped and immutable", base + "nyc.json", {"Accept-Encoding": "gzip", "Origin": "https://anita.garden"},
         lambda c, h: h.get("Content-Encoding") == "gzip" and "immutable" in (h.get("Cache-Control") or "") and h.get("Access-Control-Allow-Origin")),
        ("the realgraph index is plain JSON", base + "realgraph/index.json", {"Origin": "https://anita.garden"},
         lambda c, h: c == 200 and not h.get("Content-Encoding")),
    ]
    if page:
        checks.append(("the page carries this version", page_url, {}, None))
    for name, url, hd, test in checks:
        try:
            c, h, body = fetch(url, hd)
            good = (f"/{version}/" in body.decode("utf-8", "ignore")) if test is None else body[:2] == b"\x1f\x8b" if test == "gzip" else bool(test(c, h))
            result(good, url, f"{name}: {c}, encoding {h.get('Content-Encoding') or 'none'}, CORS {h.get('Access-Control-Allow-Origin') or 'none'}")
        except Exception as e:  # noqa: BLE001
            result(False, url, f"{name}: {url} {e}")
    # T-2486: the header carries the member index, and a Range read through the members gives the file's bytes
    try:
        h = served_header(base, "nyc")
        result(bool(h and h.get("bin_gz")), base + "nyc.json", "nyc.json has the packed index (bin_gz)")
        good, what = range_through_members(base)
        result(good, base + "nyc.bin", f"a Range read through the gzip members inflates to the file's bytes: {what}")
    except Exception as e:  # noqa: BLE001
        result(False, f"{base}nyc.json or nyc.bin", f"packed index or member Range read: {e}")
    detours = f"{base}market-drives.bin or market-zones.bin"
    try:
        good, what = detours_by_range(base)
        result(good, detours, f"a zone's detours read by Range: {what}")
    except Exception as e:  # noqa: BLE001
        result(False, detours, f"a zone's detours read by Range: {e}")
    if page:
        # module workers and WASM need the right types from Pages
        try:
            _, _, body = fetch(page_url, {})
            html = body.decode("utf-8", "ignore")
            if channel == CHANNEL_BETA:
                has_meta = 'name="tw-channel" content="beta"' in html
                result(has_meta, page_url, "beta page has tw-channel=beta meta")
            js = html.split('src="./assets/')[1].split('"')[0]
            c, h, _ = fetch(page_url + "assets/" + js, {})
            result("javascript" in (h.get("Content-Type") or ""), page_url + "assets/" + js, f"entry script type {h.get('Content-Type')}")
        except Exception as e:  # noqa: BLE001
            result(False, page_url, f"entry script: {e}")
        # T-3707: the account server keeps scores only from a build on the live list
        try:
            key = "unranked" if channel == CHANNEL_BETA else "builds"
            want = json.load(open(os.path.join(site_path, BUILDS_FILE), encoding="utf-8"))[key][0]
            _, _, body = fetch(page_url + f"{BUILDS_FILE}?t={int(datetime.datetime.now().timestamp())}", {})
            data = json.loads(body.decode("utf-8"))
            good = data.get(key, [None])[0] == want and (channel != CHANNEL_BETA or data.get("builds") == [])
            result(good, page_url + BUILDS_FILE, f"{BUILDS_FILE} lists this build ({want}) under {key}")
        except Exception as e:  # noqa: BLE001
            result(False, page_url + BUILDS_FILE, f"{BUILDS_FILE}: {e}")
        if channel == CHANNEL_BETA:
            try:
                _, _, body = fetch(page_url + f"{BETA_FILE}?t={int(datetime.datetime.now().timestamp())}", {})
                good = json.loads(body.decode("utf-8")).get("active") is True
                result(good, page_url + BETA_FILE, f"{BETA_FILE} marks beta active")
            except Exception as e:  # noqa: BLE001
                result(False, page_url + BETA_FILE, f"{BETA_FILE}: {e}")
        # T-1707: the old address is a redirect page into the new one (live channel only)
        if channel == CHANNEL_LIVE:
            try:
                _, _, body = fetch(OLD_PAGE, {})
                good = f"../{freeze.SITE_DIR}/" in body.decode("utf-8", "ignore")
                result(good, OLD_PAGE, f"{OLD_PAGE} redirects to {PAGE}")
            except Exception as e:  # noqa: BLE001
                result(False, OLD_PAGE, f"old address: {e}")
    return failed


def require_data(version, channel):
    """Exit unless the data on R2 reads back as it should: the website never points at data that doesn't."""
    print("\nverifying the data")
    if not verify(version, False, channel):
        return
    print(f"   checking once more in {VERIFY_RETRY_S} s, in case a file is slow to show")
    time.sleep(VERIFY_RETRY_S)
    failed = verify(version, False, channel)
    if failed:
        print("DATA CHECK FAILED, the website was not changed, do not push. What failed:")
        for url in dict.fromkeys(failed):
            print("  - " + url)
        print("Upload it again with --resume (and no --skip-data); if it still fails, upload to a new --version/--data-prefix")
        sys.exit(1)


def upload_terrain_world(dist, dry, root=None):
    """T-2901: the blocks to their fixed prefix, from the build or from `root` (T-3372: a new version's data folder,
    before any build holds it). rclone skips what is already there, so a rerun finishes a cut-off upload."""
    root = root or os.path.join(dist, "packs", "terrain-world")
    files = terrain_world_files(dist, root)
    if not any(r == "index.bin" for r, _ in files) or blocks_listed(files) != len(files) - 1:
        print(f"no complete terrain blocks in {root}: rebuild with pipeline/world_terrain.py done")
        return 1
    size = sum(os.path.getsize(p) for _, p in files)
    dest = f"{REMOTE}/{TERRAIN_PREFIX}"
    print(f"{len(files)} files, {size / 1e9:.2f} GB from {root} -> {dest}")
    # .terrain files are gzip the game inflates itself, so no Content-Encoding (as .rgr)
    rc = run(RCLONE + ["copy", root, dest], dry)
    if rc:
        print(f"rclone exited {rc}")
    elif not dry:
        print(f"on R2 now: {r2_terrain_count()} files")
    return rc


def publish_offline_list(dist, info, data_v, packed, gz, dry, layers_dir=None):
    """T-8772: build offline/<data_v>.json in a temp folder and upload it without immutable.
    Never stops the online release: on any failure, prints loudly how to rebuild and returns 1."""
    remote_dest = f"{REMOTE}/offline/{data_v}.json"
    packs = Path(dist) / "packs"
    game_dir = os.path.join(info["frozen"]["freeze"], "game") if info.get("frozen") else os.path.join(info["app"], "src", "game")
    registry = Path(game_dir) / "registry.json"
    layers_path = Path(layers_dir) if layers_dir is not None else Path(OFFLINE_LAYERS)
    retry = (f'python trainworld/tools/offline_list.py build --version {data_v} '
             f'--packs "{packs}" --stage-bin "{packed}" --stage-gz "{gz}" --registry "{registry}" '
             f'--layers-dir "{layers_path}" --dest "{data_v}.json" --gzip-dest "{data_v}.json.gz"')
    upload_cmd = " ".join(
        f'"{c}"' if " " in c else c
        for c in (RCLONE_MUTABLE + GZ + ["copyto", f"{data_v}.json.gz", remote_dest])
    )

    def warn(why):
        print(f"WARNING: THIS RELEASE HAS NO OFFLINE LIST ({remote_dest}): {why}")
        print(f"   The online release continues. Make and upload it again with:\n   {retry}\n   {upload_cmd}")
        return 1

    if dry:
        try:
            import offline_list

            offline_list.check_layers(registry, layers_dir=layers_path)
        except Exception as e:  # noqa: BLE001
            return warn(e)
        print(f"   (would write offline list for {data_v} in a temp folder from {packed} and {gz})")
        return run(RCLONE_MUTABLE + GZ + ["copyto", f"<temp>/{data_v}.json.gz", remote_dest], True)

    try:
        import offline_list

        with tempfile.TemporaryDirectory(prefix=f"tw-offline-{data_v}-") as tmp_dir:
            list_json = Path(tmp_dir) / f"{data_v}.json"
            list_gz = Path(tmp_dir) / f"{data_v}.json.gz"
            manifest, _ = offline_list.build_manifest(
                data_version=data_v,
                packs=packs,
                stage_bin=Path(packed),
                stage_gz=Path(gz),
                registry=registry,
                layers_dir=layers_path,
            )
            raw_n, gz_n = offline_list.write_manifest(manifest, list_json, gzip_dest=list_gz)
            print(f"   offline list: {len(manifest['zones'])} zones, {len(manifest['files'])} files, {raw_n / MB:.2f} MB -> {gz_n / MB:.2f} MB gzipped")
            rc = run(RCLONE_MUTABLE + GZ + ["copyto", str(list_gz), remote_dest], False)
            if rc:
                return warn(f"rclone exited {rc}")
    except Exception as e:  # noqa: BLE001
        return warn(e)
    return 0


def main():
    env_ch = os.environ.get("TW_CHANNEL")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--channel", choices=freeze.CHANNELS, default=env_ch if env_ch in freeze.CHANNELS else CHANNEL_LIVE, help="publish channel: live (/trainsworld/) or beta (/trainsworld/beta/)")
    ap.add_argument("--version", default=datetime.date.today().isoformat(), help="the R2 prefix, new for every upload (default today)")
    ap.add_argument("--data-prefix", help="R2 prefix under trainworld/ to reuse or upload packs to (defaults to --version)")
    ap.add_argument("--dist", default=DIST, help="the build to publish (default the 8800 snapshot's)")
    ap.add_argument("--app", help="the app folder the build came from, for its commit and registry (default the dist's parent)")
    ap.add_argument("--smoked", action="store_true", help="smoke passed on this build (checks/smoke.mjs on its folder)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--resume", action="store_true", help="upload into a version already on R2 (an interrupted upload)")
    ap.add_argument("--skip-data", action="store_true", help="only the website half (the data at --version / --data-prefix is already up)")
    ap.add_argument("--jobs", type=int, default=4, help="processes packing the .bin files (claim them in cores.py)")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--page", action="store_true", help="with --verify: also check the pushed page")
    ap.add_argument("--stage", help="write the website half into this folder instead (local test), nothing uploaded")
    ap.add_argument("--data-base", help="with --stage: the data URL the page reads")
    ap.add_argument("--retire-beta", action="store_true", help="the beta's page redirects to the main game (T-7482), then stop")
    ap.add_argument("--terrain-world", action="store_true", help="upload the terrain blocks to their fixed prefix (T-2901), then stop")
    ap.add_argument("--terrain-dir", help="with --terrain-world: upload this folder of blocks instead of the build's")
    a = ap.parse_args()
    v = a.version
    data_v = (a.data_prefix or v).strip("/")
    if not data_v:
        sys.exit("--data-prefix must not be empty")

    if a.terrain_world:
        sys.exit(upload_terrain_world(a.dist, a.dry_run, a.terrain_dir))

    if a.retire_beta:
        rel = site_dir_for(CHANNEL_BETA)
        retire_beta(os.path.join(a.stage or freeze.WEBSITE, *rel.split("/")), a.dry_run)
        if not a.stage:
            print(f"NOT COMMITTED. In the website repo:\n   git -C ../website add {rel}/\n   git -C ../website commit -m \"anitabuilder\"\n   git -C ../website push")
        return

    if a.verify:
        sys.exit(1 if verify(data_v, a.page, a.channel) else 0)

    problems, warnings, info = preflight(a.dist, a.allow_dirty or bool(a.stage), a.app, data_v if a.skip_data else None)
    if info:
        summary(info, a.channel, data_v)
        if a.channel == CHANNEL_BETA and (why := beta_refusal(info["app"])):
            problems.append(why)
    for w in warnings:
        print("warning: " + w)
    if problems:
        print("PREFLIGHT FAILED, nothing uploaded:")
        for p in problems:
            print("  - " + p)
        sys.exit(1)
    print("preflight ok\n")

    site_rel = site_dir_for(a.channel)
    if a.stage:
        copy_site(a.dist, os.path.join(a.stage, *site_rel.split("/")), a.data_base or f"{PUBLIC}/{data_v}/", False, a.channel)
        if a.channel == CHANNEL_LIVE:
            write_redirects(os.path.join(a.stage, OLD_DIR), False)
        return

    if not a.dry_run and not a.smoked:
        print(f"Run smoke on this build first, from its release tree (node trainworld/checks/smoke.mjs {a.dist}), then pass --smoked.")
        sys.exit(1)
    if not shutil.which("rclone"):
        print("rclone is not on PATH")
        sys.exit(1)
    have = remote_versions()
    if have is None:
        print(f"could not list {REMOTE}/ (rclone remote r2: missing or no access)")
        if not a.dry_run:
            sys.exit(1)
    else:
        print(f"on R2 now: {', '.join(have) or 'no versions'}")
        if data_v in have and not (a.resume or a.skip_data):
            print(f"version {data_v} is already on R2: pick a new --version/--data-prefix, or --resume an interrupted upload")
            if not a.dry_run:
                sys.exit(1)
        if data_v in have and a.resume and not a.skip_data:
            built = sorted(f[:-4] for f in os.listdir(os.path.join(a.dist, "packs")) if f.endswith(".bin") and os.path.exists(os.path.join(a.dist, "packs", f[:-4] + ".json")))
            why = raw_headers_on_r2(data_v, ["nyc"] + (built[::max(1, len(built) // 8)] if built else []))
            if why:
                print(f"version {data_v} cannot be resumed: {why}. Packed .bin would sit beside raw headers mid-upload; pick a new --version/--data-prefix")
                if not a.dry_run:
                    sys.exit(1)

    terrain_on_r2 = r2_terrain_count()
    terrain_here = len(terrain_world_files(a.dist))
    print(f"terrain blocks on R2 ({TERRAIN_PREFIX}): {terrain_on_r2}, in the build: {terrain_here}")
    if terrain_on_r2 != terrain_here:
        print("the terrain blocks are not on R2 in full: python trainworld/tools/deploy.py --terrain-world")
        if not a.dry_run:
            sys.exit(1)

    packs = os.path.join(a.dist, "packs")
    dest = f"{REMOTE}/{data_v}"
    recorded = False
    offline_ok = True
    if not a.skip_data:
        print(f"\ndata -> {dest}")
        # T-2486: the top-level .bin go up packed, with no Content-Encoding (the game inflates them itself)
        if a.dry_run:
            nb = sum(1 for r, _ in files_under(packs) if "/" not in r and r.endswith(".bin"))
            print(f"   (would pack {nb} .bin files into {os.path.join(STAGE, data_v, 'bin')})")
            packed = os.path.join(STAGE, data_v, "bin")
        else:
            packed = stage_bins(packs, data_v, a.jobs)
        rc = run(RCLONE + ["copy", packed, dest, "--filter", "+ /*.bin", "--filter", "- *"], a.dry_run)
        if rc:
            sys.exit(f"rclone exited {rc}: a 403 naming CreateBucket is a missing --s3-no-check-bucket, SignatureDoesNotMatch a bad secret")
        # the raw half: .rgr, .save, world.water and the realgraph index (see is_gz); the terrain blocks have their own prefix
        rc = run(RCLONE + ["copy", packs, dest, "--filter", "- terrain-world/**", "--filter", "- /*.bin", "--filter", "+ realgraph/index.json", "--filter", "- *.json", "--filter", "- *.geojson"], a.dry_run)
        if rc:
            sys.exit(f"rclone exited {rc}")
        if a.dry_run:
            n = sum(1 for r, _ in files_under(packs) if is_gz(r))
            print(f"   (would compress {n} JSON files into {os.path.join(STAGE, data_v, 'gz')}, the packed packs' headers from {packed})")
            gz = os.path.join(STAGE, data_v, "gz")
        else:
            gz = stage_gz(packs, data_v, packed)
        rc = run(RCLONE + GZ + ["copy", gz, dest], a.dry_run)
        if rc:
            sys.exit(f"rclone exited {rc}")
        offline_ok = publish_offline_list(a.dist, info, data_v, packed, gz, a.dry_run) == 0
        if not a.dry_run:
            recorded = record_upload(info["frozen"], data_v)

    if not a.dry_run:
        require_data(data_v, a.channel)
        if recorded and offline_ok:
            drop_staged(data_v)
    print("\nwebsite")
    copy_site(a.dist, os.path.join(freeze.WEBSITE, *site_rel.split("/")), f"{PUBLIC}/{data_v}/", a.dry_run, a.channel)
    if a.channel == CHANNEL_LIVE:
        write_redirects(os.path.join(freeze.WEBSITE, OLD_DIR), a.dry_run)
    record_release(a.dist, info["app"], a.dry_run, a.channel)

    print("\nNOT COMMITTED. In the website repo:")
    add_dirs = f"{freeze.SITE_DIR}/ {OLD_DIR}/" if a.channel == CHANNEL_LIVE else f"{site_rel}/"
    print(f"   git -C ../website add {add_dirs}")
    print('   git -C ../website commit -m "anitabuilder"')
    print("   git -C ../website push")
    ch_flag = f" --channel {a.channel}" if a.channel != CHANNEL_LIVE else ""
    dp_flag = f" --data-prefix {data_v}" if data_v != v else ""
    print(f"Then, once Pages has built: python trainworld/tools/deploy.py --verify --page --version {v}{dp_flag}{ch_flag}")
    print(f"and {page_url_for(a.channel)}")


if __name__ == "__main__":
    main()
