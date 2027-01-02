"""Build the unsigned Windows folder and zip. Never publishes.
    python trainworld/tools/desktop_pack.py 0.6 --url https://host/path/game.zip [--page DIR] [--out NEW_DIR]
    python trainworld/tools/desktop_pack.py 0.6 --allow-dirty --trial-dist DIR --out NEW_DIR
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

import keep_assets
import progress
import r2_purge as releases
import twpaths

RUNTIME = """chrome_100_percent.pak chrome_200_percent.pak d3dcompiler_47.dll dxcompiler.dll electron.exe electron_wer.dll
ffmpeg.dll icudtl.dat resources.pak snapshot_blob.bin v8_context_snapshot.bin version vk_swiftshader.dll
vk_swiftshader_icd.json vulkan-1.dll locales/en-US.pak locales/en-GB.pak""".split()
PUBLIC = """favicon.svg icon-192.png icon-512.png icon-maskable-512.png legacy-browser.js manifest.webmanifest
preview.png privacy.html terms.html mod-box.html basemap/positron.json basemap/sprite.json basemap/sprite.png
basemap/sprite@2x.json basemap/sprite@2x.png rtl/mapbox-gl-rtl-text.min.js sounds/construct.wav sounds/knock.wav
sounds/marimba.wav sounds/pop.wav sounds/rising.wav sounds/snap.wav""".split()
CREDITS = """fonts/OFL-HanziRound.txt fonts/OFL-Huninn.txt fonts/OFL-NotoSans.txt fonts/OFL-Nunito.txt
fonts/OFL-Parastoo.txt fonts/OFL-ZenMaruGothic.txt flags/LICENSE-circle-flags.md flags/LICENSE-flag-icons.txt
rtl/LICENSE-mapbox-gl-rtl-text.txt""".split()
ASSETS = """ar ca de es fr id it ja ko pl pt ru tr zh-Hans zh-TW attractions cacheWrite.worker clock.worker clockClient
commuters.worker country-arcs countryNear.worker debugProbes demand.worker demandSums.worker demandViews
demFlat.worker diagnostics diagram.worker ferryWater.worker freezeTrace.worker gzip.worker holidays index
linePlaces.worker local-splits maplibre-gl-worker market-corridors market-rows outlineTopo.worker place-names-zones
placeSearch.worker realRoute.worker registry runtimeInvariants shadeMesh.worker sim sim_bg StartLogo trainSlots
travelDraw.worker tzCountry video world-cells""".split()
NPM = """@formatjs/fast-memoize @formatjs/icu-messageformat-parser @formatjs/icu-skeleton-parser
@mapbox/jsonlint-lines-primitives @mapbox/point-geometry @mapbox/tiny-sdf @mapbox/unitbezier @mapbox/vector-tile
@maplibre/geojson-vt @maplibre/maplibre-gl-style-spec @maplibre/mlt @maplibre/vt-pbf @preact/signals
@preact/signals-core @types/geojson @types/leaflet acorn bidi-js earcut fflate gl-matrix intl-messageformat
json-stringify-pretty-compact kdbush maplibre-gl minimist murmurhash-js pako pbf pmtiles potpack preact
protocol-buffers-schema quickselect require-from-string resolve-protobuf-schema tinyqueue""".split()
CRATES = """bumpalo cfg-if dlmalloc equivalent hashbrown indexmap itoa libc memchr once_cell proc-macro2 quote
rustversion serde serde_core serde_derive serde_json syn unicode-ident wasm-bindgen wasm-bindgen-macro
wasm-bindgen-macro-support wasm-bindgen-shared windows-link windows-sys zmij""".split()
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def read(path):
    return path.read_text(encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy(src, dest):
    if not src.is_file() or not src.stat().st_size:
        raise ValueError(f"missing or empty: {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def approved(names, expected):
    if set(names) != set(expected):
        raise ValueError(f"licence list differs: {sorted(set(names) ^ set(expected))}")


def libraries(tw, dest):
    packages = json.loads(read(tw / "app/package-lock.json"))["packages"]
    deps = {p.removeprefix("node_modules/"): v for p, v in packages.items() if p and not v.get("dev")}
    approved(deps, NPM)
    for name, dep in deps.items():
        root = tw / "app/node_modules" / name
        if json.loads(read(root / "package.json"))["version"] != dep["version"]:
            raise ValueError(f"{name} differs from package-lock.json")
        if name == "pmtiles":
            src = tw / "desktop/licences/pmtiles.txt"
        elif name == "murmurhash-js":
            src = root / "README.md"
            if "## License (MIT)" not in read(src):
                raise ValueError("missing murmurhash-js licence")
        else:
            src, = [p for p in root.iterdir() if p.name.lower().startswith("license")]
        copy(src, dest / "npm" / name / src.name)
        if name == "pako":
            sources = json.loads(read(root / "dist/pako.mjs.map"))["sourcesContent"]
            notice = next(s.split("\n\n", 1)[0] for s in sources if "misrepresented" in s and s.startswith("// (C)"))
            if "3. This notice may not be removed" not in notice:
                raise ValueError("missing pako zlib notice")
            (dest / "npm/pako/Zlib.txt").write_text(notice, encoding="utf-8")

    lock = read(tw / "sim/Cargo.lock")
    crates = re.findall(r'^\[\[package\]\]\nname = "(.*?)"\nversion = "(.*?)"', lock, re.M)
    if len(crates) != lock.count("[[package]]"):
        raise ValueError("unrecognised Cargo.lock")
    approved([name for name, _ in crates], [*CRATES, "trainworld-sim"])
    registry = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "registry/src"
    for name, version in crates:
        if name == "trainworld-sim":
            continue
        root, = registry.glob(f"index.crates.io-*/{name}-{version}")
        texts = [p for p in root.iterdir() if p.name.lower().startswith("license")]
        if not texts or (name == "unicode-ident" and not (root / "LICENSE-UNICODE").exists()):
            raise ValueError(f"missing licence: {root}")
        for src in texts:
            copy(src, dest / "crates" / root.name / src.name)
    rust = Path(os.environ.get("RUSTUP_HOME", Path.home() / ".rustup")) / "toolchains/stable-x86_64-pc-windows-msvc"
    copy(rust / "share/doc/rust/COPYRIGHT-library.html", dest / "COPYRIGHT-library.html")


def licences(tw, electron, dest):
    for name in ("LICENSE", "LICENSES.chromium.html"):
        copy(electron / name, dest / "electron" / name)
    for name in ("LICENSE", "NOTICE.md"):
        copy(tw / "tools/opensource/files" / name, dest / name)
    for name in CREDITS:
        copy(tw / "app/public" / name, dest / Path(name).name)
    holidays, = (tw.parent / "venv/Lib/site-packages").glob("holidays-*.dist-info/licenses/LICENSE")
    copy(holidays, dest / "holidays.txt")
    for name in ("data.txt", "positron-licence.md", "terrain-tiles-attribution.md"):
        copy(tw / "desktop/licences" / name, dest / name)
    (dest / "source.txt").write_text("https://github.com/circularsquare/trainsworld\n", encoding="utf-8")
    libraries(tw, dest)


def page_files(page, dist, public):
    html = re.sub(r"\A---\n.*?\n---\n", "", read(page / "index.html"), count=1, flags=re.S)
    if not re.match(r"<!doctype html>\s*<html[^>]*>\s*<head>", html, re.I):
        raise ValueError("index.html has no opening head")
    names = releases.META.findall(html)
    if len(names) != 1 or not releases.data_folder(names[0]) or 'name="tw-channel"' in html:
        raise ValueError("expected a live page with one tw-data folder")
    built, files = keep_assets.load(page, None)
    # deploy retains old files for open tabs. Its manifest covers only assets and fonts.
    required = {rel for rel, stamp in files.items() if stamp == built}
    dist.mkdir(parents=True)
    (dist / "index.html").write_text(html, encoding="utf-8")
    for src in page.rglob("*"):
        rel = src.relative_to(page).as_posix()
        if rel.split("/")[0] in ("beta", "download") or rel in (
                "index.html", keep_assets.MANIFEST, "builds.json", releases.DESKTOP, "track.js", "build.json", "frozen.json"):
            continue
        if rel == "sounds/track.wav":
            print(f"skipping left-over website file: {rel}")
            continue
        if src.name.lower() == "packs" or src.name.lower().endswith(".map") or src.is_symlink():
            raise ValueError(f"forbidden: {rel}")
        if src.is_dir():
            continue
        if rel.split("/")[0] in keep_assets.DIRS:
            if rel not in files:
                raise ValueError(f"unlisted: {rel}")
            if rel not in required:
                continue
        asset = re.fullmatch(r"assets/([\w.-]+)-(?:[\w-]{8}|[a-f0-9]{16})\.(?:m?js|json|css|wasm|bin)", rel)
        if not (rel in PUBLIC or rel in CREDITS or (asset and asset[1] in ASSETS)
                or (re.fullmatch(r"flags/[\w.-]+\.svg|fonts/(?:[\w.-]+\.woff2|Zen Maru Gothic Regular,Noto Sans Regular/[\d-]+\.pbf)", rel)
                    and (public / rel).is_file())):
            raise ValueError(f"outside the licence list: {rel}")
        copy(src, dist / rel)
        required.discard(rel)
    if required:
        raise ValueError(f"missing current build files: {sorted(required)}")
    for asset in re.findall(r'(?:src|href)="(?:\./)?(assets/[^"]+)"', html):
        if not (dist / asset).is_file():
            raise ValueError(f"missing page asset: {asset}")
    return names[0]


def brand(exe, icon, version, tool):
    if tool.stat().st_size != 1360384 or sha(tool) != "3e7801db1a5edbec91b49a24a094aad776cb4515488ea5a4ca2289c400eade2a":
        raise ValueError("unrecognised rcedit")
    with tempfile.TemporaryDirectory() as tmp:
        ico = Path(tmp) / "game.ico"
        with Image.open(icon) as image:
            image.save(ico)
        number = version.removesuffix("-dirty")
        args = [tool, exe, "--set-icon", ico, "--set-file-version", number, "--set-product-version", number]
        for key, value in {"ProductName": "trainsworld", "FileDescription": "trainsworld", "InternalName": "trainsworld",
                           "OriginalFilename": exe.name, "CompanyName": "trainsworld", "ProductVersion": version}.items():
            args.extend(["--set-version-string", key, value])
        subprocess.run(args, creationflags=HIDDEN, check=True)


def pack(tw, page, runtime, out, version, allow_dirty, url):
    desktop = tw / "desktop"
    if not releases.VERSION.fullmatch(version):
        raise ValueError("expected a version such as 0.6")
    if allow_dirty:
        version += "-dirty"
    elif not url or subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", "desktop"], cwd=tw, creationflags=HIDDEN):
        raise ValueError("need a download URL and a clean desktop folder")
    package = json.loads(read(desktop / "package.json"))
    package["version"] = version
    wanted = package["devDependencies"]["electron"]
    electron = runtime / f"v{wanted}-win32-x64"
    if read(electron / "version").strip() != wanted:
        raise ValueError("wrong Electron version")
    if out.resolve().is_relative_to(page.resolve()):
        raise ValueError("output inside the page")
    out.mkdir(parents=True)
    folder = out / "trainsworld"
    app = folder / "resources/app"
    data = page_files(page, app / "dist", tw / "app/public")
    if not allow_dirty:
        old = releases.local_downloads(releases.website())
        if any(d["version"] == version and d["dataVersion"] != data for d in old):
            raise ValueError("a published version already uses another data folder")
    for name in ("main.cjs", "files.cjs"):
        copy(desktop / name, app / name)
    (app / "package.json").write_text(json.dumps(package, indent=2), encoding="utf-8")
    licences(tw, electron, folder / "licences")
    for name in RUNTIME:
        copy(electron / name, folder / name.replace("electron", "trainsworld"))
    brand(folder / "trainsworld.exe", app / "dist/icon-512.png", version, runtime / "rcedit-2.0.0/rcedit-x64.exe")
    archive = out / f"trainsworld-{version}-windows-x64.zip"
    size = 0
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for file in folder.rglob("*"):
            if file.name.lower().endswith(".map"):
                raise ValueError(f"forbidden: {file}")
            if file.is_file():
                size += file.stat().st_size
                z.write(file, file.relative_to(out))
    item = dict(url=url, size=archive.stat().st_size, sha256=sha(archive))
    print(f"folder {size} bytes, zip {item['size']} bytes, sha256 {item['sha256']}", flush=True)
    if not allow_dirty:
        new = dict(version=version, dataVersion=data, files=[item])
        rows = [new, *(d for d in old if d["version"] != version)]
        rows.sort(key=lambda d: tuple(map(int, d["version"].split("."))), reverse=True)
        manifest = json.dumps(dict(downloads=rows), indent=2) + "\n"
        releases.downloads(manifest)
        (out / releases.DESKTOP).write_text(manifest, encoding="utf-8")
    return folder, archive


def pack_trial(tw, site, runtime, out, dist):
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        page = root / "page"
        shutil.copytree(dist, page, ignore=shutil.ignore_patterns("packs", "frozen.json"))
        metas = [line for line in read(site / "index.html").splitlines() if re.search(r'<meta name="tw-(data|terrain)"', line)]
        if len(metas) != 2 or "/v0.6/" not in "".join(metas):
            raise ValueError("expected the 0.6 data and terrain settings")
        anchor = '<meta charset="utf-8" />'
        index = page / "index.html"
        index.write_text(read(index).replace(anchor, "\n".join([anchor, *metas]), 1), encoding="utf-8")
        pack(tw, page, runtime, out, "0.6", True, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--page", type=Path, default=releases.website())
    parser.add_argument("--out", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--url")
    parser.add_argument("--trial-dist", type=Path)
    args = parser.parse_args()
    artifacts = twpaths.maps() / "artifacts/trainworld"
    runtime = artifacts / "electron"
    out = args.out or artifacts / "desktop-release" / args.version
    with progress.Progress("Windows zip"):
        if args.trial_dist:
            if not args.allow_dirty or not args.out or args.version != "0.6":
                parser.error("the offline trial needs 0.6 --allow-dirty --out NEW_DIR")
            pack_trial(twpaths.tree(), args.page, runtime, out, args.trial_dist)
        else:
            pack(twpaths.tree(), args.page, runtime, out, args.version, args.allow_dirty, args.url)


if __name__ == "__main__":
    main()
