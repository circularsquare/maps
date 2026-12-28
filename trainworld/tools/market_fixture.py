"""Copy the five real places the Rust tests open (demand/intercity/tests.rs `fixture_world`) into sim/fixtures/market/.

    venv/Scripts/python.exe trainworld/tools/market_fixture.py

Run it in the tree of a change to what a market pack, its row or the market rule holds, once data/packs has the new packs. The
tests then read the same data on every computer, and it is part of the sim/ they pass on (T-8093).
"""
import json
import shutil
from pathlib import Path

IDS = ("tyo", "gnm", "osa", "suo", "mtn")


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "sim" / "fixtures" / "market"
    out.mkdir(parents=True, exist_ok=True)
    game = root / "app" / "src" / "game"
    market = json.loads((game / "registry.json").read_text(encoding="utf-8"))["market"]
    rows = json.loads((game / "market-rows.json").read_text(encoding="utf-8"))
    named = set()   # the places a pack sends commuters or outings to: the market refuses a pack without their rows
    for i in IDS:
        source = root / "data" / "packs" / f"{i}.market.json"
        pack = json.loads(source.read_text(encoding="utf-8"))
        named.update([pack["place"]], pack["commute_place"], pack["everyday_place"])
        shutil.copyfile(source, out / source.name)
    world = {"frame": market["frame"], "rule": market["rule"], "places": len(market["places"]),
             "rows": [r for r in rows.values() if r["place"] in named]}
    (out / "world.json").write_text(json.dumps(world, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{out}: {len(IDS)} packs, {len(world['rows'])} rows")


if __name__ == "__main__":
    main()
