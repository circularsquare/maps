"""Back up the shared files a run or join rewrites, before it: the state `restore.py` puts back.

    backup.py <task> <stage> <CC,CC,...|all> [--dry] [--tw <trainworld folder>]

    backup.py T1990 pre  VN,TH,SG,MY       before a run
    backup.py T1990 prejoin VN,TH,SG,MY    before the join

Copies to data/work/pre-<task>/<stage>/, keeping paths relative to trainworld/: the registry, market
rows, zone names and aliases, the world plan, realms and outlines, the pair files in data/built/pairs/
(hard-linked; `built_dirs.BACKUP_PAIR_GLOBS`, excluding dumps, dry runs and `*.part`),
and for each registered pack whose registry `country` is in the list (ISO 3166 alpha-2; list the
neighbours the join also touches): its .json, .bin, .market.json, .boundary.geojson and
data/built/res9/<id>.* files. `all` takes every registered pack. --dry counts and writes nothing.
Refuses a stage folder that exists. Delete the backup once a later state is checked clean
(CLAUDE.md "Pack rebuilds"). --tw points at another tree of the same layout (a scratch tree).
"""
import argparse
import glob
import json
import os
import shutil
import sys

TW = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(TW, "pipeline"))
import built_dirs  # noqa: E402

SHARED = ["app/src/game/registry.json", "app/src/game/market-rows.json", "app/src/game/zone-aliases.json",
          "pipeline/world_plan.json", "data/work/market_rows.json",
          "data/packs/realms.geojson", "data/packs/outlines.json", "app/src/game/zone-names.json",
          "app/src/game/zone-shown.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", help="task id for the folder name, e.g. T1990")
    ap.add_argument("stage", help="folder under it, e.g. pre or prejoin")
    ap.add_argument("countries", help="comma list of ISO alpha-2 codes, or all")
    ap.add_argument("--dry", action="store_true", help="count the files, copy nothing")
    ap.add_argument("--tw", default=TW, help="trainworld folder (default: this tree's)")
    a = ap.parse_args()
    tw = os.path.abspath(a.tw)
    countries = None if a.countries == "all" else set(a.countries.split(","))
    dest = os.path.join(tw, "data", "work", f"pre-{a.task}", a.stage)
    if os.path.exists(dest):
        sys.exit(f"{dest} exists")

    files = list(SHARED)
    pairs_dir = built_dirs.pairs(tw)
    res9_dir = built_dirs.res9(tw)
    pair_rels = set()
    if pairs_dir.is_dir():
        for pat in built_dirs.BACKUP_PAIR_GLOBS:
            for p in pairs_dir.glob(pat):
                if p.is_file():
                    pair_rels.add(os.path.relpath(p, tw))
    files += sorted(pair_rels)
    with open(os.path.join(tw, "app/src/game/registry.json"), encoding="utf8") as f:
        reg = json.load(f)
    ids = [c["id"] for c in reg["cities"] if countries is None or c.get("country") in countries]
    if not ids:
        sys.exit(f"no registered pack has country in {a.countries}")
    for i in ids:
        for pat in (f"data/packs/{i}.json", f"data/packs/{i}.bin", f"data/packs/{i}.market.json",
                    f"data/packs/{i}.boundary.geojson"):
            files += [os.path.relpath(p, tw) for p in glob.glob(os.path.join(tw, pat))]
        files += [os.path.relpath(p, tw) for p in glob.glob(os.path.join(res9_dir, f"{i}.*"))]
    n = 0
    size = 0
    for rel in sorted(set(files)):
        src = os.path.join(tw, rel)
        if not os.path.exists(src):
            continue
        if not a.dry:
            out = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if rel in pair_rels:
                os.link(src, out)
            else:
                shutil.copy2(src, out)
        n += 1
        size += os.path.getsize(src)
    print(f"{len(ids)} packs, {n} files, {size / 1e6:.0f} MB -> {dest}" + (" (dry: nothing copied)" if a.dry else ""))


if __name__ == "__main__":
    main()
