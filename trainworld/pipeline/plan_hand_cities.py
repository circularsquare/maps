"""One queue plan edit before retiring the old world_run commands."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_city  # noqa: E402
import routes  # noqa: E402
import shared_lock  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def fill(doc, root):
    countries = {c["id"]: c["country"] for c in shared_lock.read_json(root / "app/src/game/registry.json")["cities"]}
    rows = doc["metros"]
    order = max(r.get("order", 0) for r in rows)
    added = []
    for r in rows:
        if r.get("units") or r.get("extracts") or r["id"] not in countries:
            continue
        cid = r["id"]
        cfg = build_city.CITIES[cid]
        extracts = cfg.get("extract") or routes.extracts_of(shared_lock.read_json(root / f"data/packs/{cid}.json"))
        added.append(cid)
        r.update(iso2=countries[cid], order=order + len(added), status="shipped",
                 extracts=[extracts] if isinstance(extracts, str) else extracts)
    return added


if __name__ == "__main__":
    path = ROOT / "pipeline/world_plan.json"
    with shared_lock.held("plan", "configure hand-built cities", root=ROOT):
        doc = shared_lock.read_json(path)
        added = fill(doc, ROOT)
        if added:
            shared_lock.write_atomic(path, json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
        print(f"{len(added)} rows configured: {' '.join(added)}")
