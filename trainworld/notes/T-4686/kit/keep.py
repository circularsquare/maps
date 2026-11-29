"""T-4686: mark shipped zone rows as drawn (`source.hand_edit`) under the plan lock, units and status unchanged, so the
replan after it keeps them as they are (plan_edit can't: it sets every row it touches planned).

    keep.py <spec.json>          dry: what would be marked
    keep.py <spec.json> --go     written

Spec: {"task": "T-4686", "rows": ["kpa"], "why": "..."}. Refuses a row that is not a shipped zone row."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "T-3688", "kit")
sys.path.insert(0, os.path.abspath(KIT))
import plan_edit  # noqa: E402


def mark(doc, spec):
    by_id = {r["id"]: r for r in doc["metros"]}
    for k in spec["rows"]:
        r = by_id.get(k)
        if not r or r.get("kind") != "zone" or r.get("status") != "shipped":
            sys.exit(f"{k}: not a shipped zone row; nothing marked")
        r.setdefault("source", {})["hand_edit"] = {"task": spec["task"], "why": spec.get("why", "")}
        print(f"{k} {r['name']}: marked, {sum(len(v) for v in r['units'].values())} units, status {r['status']}")


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    if "--go" not in sys.argv:
        mark(json.loads(json.dumps(plan_edit.shared_lock.read_json(plan_edit.PLAN))), spec)
        print("(dry: nothing written)")
        return
    with plan_edit.shared_lock.held("plan", f"keep {spec['task']}"):
        doc = plan_edit.shared_lock.read_json(plan_edit.PLAN)
        mark(doc, spec)
        plan_edit.shared_lock.write_atomic(plan_edit.PLAN, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print("plan written")


if __name__ == "__main__":
    main()
