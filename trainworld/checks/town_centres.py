"""T-3661: registry rows whose centre is not on the town they are named after. A row's town is the OSM city or town
of its name in its own place list (start_difficulty.named_places) whose 10 km circle holds at least half the people of
the centre's (CENTRE_MIN_PEOPLE: a village of the same name, or a desert box centre, is not it). Rows whose town is
within MIN_KM of the centre are left alone (a metro's centre is its densest pixel, a few km off the city node).
python checks/town_centres.py            list: id, name, kind, km, old -> new
python checks/town_centres.py --apply    write the new `center` (the pack's frame, `origin`, stays) into registry.json
Applying changes market zones' countries and airports and realms (the pipeline's next market and realms steps), and
start_difficulty (--fresh) reads the new centres."""
import json
import sys
from pathlib import Path

TW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TW / "pipeline"))
sys.stdout.reconfigure(encoding="utf-8")
import shared_lock  # noqa: E402
import start_difficulty as sd  # noqa: E402

MIN_KM = 10
reg = shared_lock.read_json(sd.ROOT / "app/src/game/registry.json")
moves = {}
for c in reg["cities"]:
    near = sd.named_places(c)
    if not near or near[0][0] <= MIN_KM:
        continue
    lon, lat, found = sd.centre(c, reach=1e9, zones=True)
    if found:
        km = next(k for k, a, b in near if (a, b) == (lon, lat))
        moves[c["id"]] = (km, c["name"], c.get("kind", "city"), c["center"], [lon, lat])
for cid, (km, name, kind, old, new) in sorted(moves.items(), key=lambda kv: -kv[1][0]):
    print(f"{cid} {name} {kind} {km:.1f} km {old} -> {new}")
print(f"{len(moves)} rows, {sum(1 for m in moves.values() if m[2] == 'zone')} zones")
if "--apply" in sys.argv:
    with shared_lock.held("registry", "town_centres.py --apply"):
        reg = shared_lock.read_json(sd.ROOT / "app/src/game/registry.json")
        for c in reg["cities"]:
            if c["id"] in moves:
                c["center"] = moves[c["id"]][4]
        shared_lock.write_atomic(sd.ROOT / "app/src/game/registry.json", json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
    print("applied")
