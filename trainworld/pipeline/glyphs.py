"""T-056: MapLibre glyph tiles for the basemap's place names, in Zen Maru Gothic.

    ..\\venv\\Scripts\\python.exe pipeline\\glyphs.py

writes app/public/fonts/Zen Maru Gothic Regular,Noto Sans Regular/{start}-{end}.pbf, the font stack
basemap.ts gives every basemap label (the name stays, so the app needs no change). Latin letters,
digits, punctuation and symbols come from our extended Zen Maru Gothic (pipeline/zenmaru_ext.py,
T-5597: every Vietnamese, Latin Extended-A and Romanian letter added); every other script comes
wholly from OpenFreeMap's Noto Sans Regular, the font the Positron style used before. Zen Maru has
Greek and Russian Cyrillic but not Ukrainian, Serbian or polytonic letters, so taking those scripts
from it would mix two fonts inside one word. MapLibre fetches one file per stack and range, so the
fallback has to live inside the file.

Left out, because MapLibre never fetches them:
- ranges whose every glyph is one MapLibre draws itself (kana, kanji, hangul and the other
  codepoints of its `localIdeographFontFamily` test, which are drawn by the browser);
- ranges with no glyph in any font here. Missing, the file is a 404 and MapLibre draws the
  codepoint locally; an empty file would make it vanish.

Ranges neither font has but Protomaps' Noto Sans Regular does (Canadian syllabics, Yi, Vai, Braille,
Buginese, Yijing) are copied from it, so the start menu's world map (Nunavut) logs no 404.

Steps: download the font and its licence and OpenFreeMap's Noto ranges (cached in
data/raw/glyphs/, 44 MB), write the page's web fonts (zenmaru_ext.write_web), build the extended Zen Maru keeping only
the scripts above, run
`build_pbf_glyphs` (Stadia Maps' sdf_font_tools, Rust) to render it and combine it with Noto (Zen
Maru first) in data/work/glyphs/, then copy the ranges worth shipping. The tool: `cargo install
build_pbf_glyphs --locked`; on Windows its bundled FreeType build needs zlib's headers, so set
CFLAGS=-I<cargo registry>/libz-sys-*/src/zlib first (the registry has libz-sys only after a first, failing
install). Pass its path with --tool if it is not on PATH. notes/T-056.md.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import time
import urllib.parse
import urllib.request

from fontTools import unicodedata as ud

import zenmaru_ext

HERE = pathlib.Path(__file__).resolve().parent.parent
RAW = HERE / "data" / "raw" / "glyphs"
WORK = HERE / "data" / "work" / "glyphs"
OUT = HERE / "app" / "public" / "fonts"

FONT_URL = "https://github.com/google/fonts/raw/main/ofl/zenmarugothic/"
ZEN = "ZenMaruGothic-TW-Regular"       # build_pbf_glyphs names a font's output folder after its file
# Scripts whose glyphs come from Zen Maru: Latin, the shared digits, punctuation, symbols and marks, and the Japanese
# ones (drawn by the browser, never fetched, kept so nothing there changes).
ZEN_SCRIPTS = {"Latn", "Zyyy", "Zinh", "Hani", "Hira", "Kana"}
NOTO_OFL_URL = "https://github.com/google/fonts/raw/main/ofl/notosans/OFL.txt"
NOTO = "Noto Sans Regular"
NOTO_URL = "https://tiles.openfreemap.org/fonts/{stack}/{range}.pbf"
PROTOMAPS_URL = "https://protomaps.github.io/basemaps-assets/fonts/Noto%20Sans%20Regular/{range}.pbf"
STACK = "Zen Maru Gothic Regular,Noto Sans Regular"
UA = {"User-Agent": "Mozilla/5.0 (glyph build)"}

# MapLibre GL 6's codePointUsesLocalIdeographFontFamily, the Basic Multilingual Plane part: these
# are drawn in the browser and never fetched while the map's localIdeographFontFamily is set
# (default "sans-serif").
LOCAL = [(0x02EA, 0x02EB), (0x1100, 0x11FF), (0x2E80, 0x2FDF), (0x3000, 0x30FF), (0x3105, 0x312F),
         (0x3131, 0x318E), (0x31A0, 0x4DBF), (0x4E00, 0xA48C), (0xA490, 0xA4C6), (0xA960, 0xA97C),
         (0xAC00, 0xD7C6), (0xD7CB, 0xD7FB), (0xF900, 0xFA6D), (0xFA70, 0xFAD9), (0xFE10, 0xFE1F),
         (0xFE30, 0xFE4F), (0xFF00, 0xFFEF)]


def local(cp):
    return any(a <= cp <= b for a, b in LOCAL)


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        data = r.read()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    time.sleep(0.05)


def varint(b, i):
    r = s = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return r, i


def fields(b):
    """(field number, value) of one protobuf message; values of length-delimited fields as bytes."""
    i = 0
    while i < len(b):
        key, i = varint(b, i)
        wire = key & 7
        if wire == 0:
            v, i = varint(b, i)
        elif wire == 2:
            n, i = varint(b, i)
            v, i = b[i:i + n], i + n
        elif wire == 5:
            v, i = b[i:i + 4], i + 4
        elif wire == 1:
            v, i = b[i:i + 8], i + 8
        else:
            raise ValueError(f"wire type {wire}")
        yield key >> 3, v


def glyph_ids(path):
    """Codepoints in a glyph PBF (glyphs.stacks[].glyphs[].id)."""
    ids = []
    for f, stack in fields(path.read_bytes()):
        if f == 1:
            ids += [next(v for k, v in fields(g) if k == 1) for k, g in fields(stack) if k == 3]
    return ids


def zen_maru(path):
    """The extended Zen Maru with the code points of every other script unmapped, so Noto draws those."""
    font = zenmaru_ext.build().font
    for t in font["cmap"].tables:
        if t.isUnicode():
            t.cmap = {cp: g for cp, g in t.cmap.items() if ud.script(cp) in ZEN_SCRIPTS}
    path.parent.mkdir(parents=True)
    font.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tool", default=shutil.which("build_pbf_glyphs") or "build_pbf_glyphs")
    args = ap.parse_args()

    # 1. Inputs, cached.
    for style in zenmaru_ext.WEB_WEIGHT:
        fetch(FONT_URL + zenmaru_ext.source(style).name, zenmaru_ext.source(style))
    fetch(FONT_URL + "OFL.txt", RAW / "OFL-ZenMaruGothic.txt")
    fetch(NOTO_OFL_URL, RAW / "OFL-NotoSans.txt")
    for r in range(256):
        rng = f"{r * 256}-{r * 256 + 255}"
        fetch(NOTO_URL.format(stack=urllib.parse.quote(NOTO), range=rng), RAW / "noto" / NOTO / f"{rng}.pbf")

    zenmaru_ext.write_web()
    # 2. Render Zen Maru and combine it with Noto, Zen Maru first.
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    shutil.copytree(RAW / "noto" / NOTO, WORK / NOTO)
    zen_maru(WORK / "ttf" / f"{ZEN}.ttf")
    combos = WORK / "glyph_combinations.json"
    combos.write_text(json.dumps({STACK: [ZEN, NOTO]}), encoding="utf-8")
    env = {**os.environ, "RAYON_NUM_THREADS": "2"}
    subprocess.run([args.tool, "-c", str(combos), str(WORK / "ttf"), str(WORK)], check=True, env=env,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    # 3. Ship the ranges MapLibre can ask for.
    out = OUT / STACK
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shipped = size = zen = 0
    zen_ids = {}
    for p in (WORK / ZEN).glob("*.pbf"):
        zen_ids[p.name] = set(glyph_ids(p))
    for r in range(256):
        name = f"{r * 256}-{r * 256 + 255}.pbf"
        src = WORK / STACK / name
        ids = glyph_ids(src)
        if not ids or all(local(cp) for cp in ids):
            continue
        shutil.copyfile(src, out / name)
        shipped += 1
        size += src.stat().st_size
        zen += bool(zen_ids.get(name, set()) - {cp for cp in zen_ids.get(name, set()) if local(cp)})
    # the ranges left out so far, from Protomaps' Noto Sans Regular where it has glyphs MapLibre would fetch
    extra = 0
    for r in range(256):
        name = f"{r * 256}-{r * 256 + 255}.pbf"
        if (out / name).exists():
            continue
        src = RAW / "protomaps" / name
        fetch(PROTOMAPS_URL.format(range=name[:-4]), src)
        ids = glyph_ids(src)
        if ids and not all(local(cp) for cp in ids):
            shutil.copyfile(src, out / name)
            extra += 1
            size += src.stat().st_size
    shipped += extra
    shutil.copyfile(RAW / "OFL-ZenMaruGothic.txt", OUT / "OFL-ZenMaruGothic.txt")
    shutil.copyfile(RAW / "OFL-NotoSans.txt", OUT / "OFL-NotoSans.txt")
    shutil.rmtree(WORK)     # 75 MB of intermediate ranges
    print(f"{out}: {shipped} ranges ({zen} with Zen Maru glyphs), {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
