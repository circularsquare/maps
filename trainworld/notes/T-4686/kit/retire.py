"""T-4686: after a country's replan (world_plan.py zones --replan), check the plan came out as its dry run did, then
retire the old rows (plan_edit.py's retire: unregistered, market heal, data/packs/<id>.* moved to
data/work/pre-<task>/retired/) and write zone-names.json (plan_edit.py's names), before the new rows build.

    retire.py <spec.json>          dry: the check, what would be retired and named
    retire.py <spec.json> --go     the same, written

Spec: {"task": "T-4686", "iso": "NZL", "retire": {"<old id>": "<new id or empty>"}, "rows": ["<new id>", ...],
       "names": {"drop": [...], "set": {"<id>": {"name": ..., "aliases": [...]}}}}
Refuses (exit 1) unless the country's planned rows are exactly `rows` and no `retire` id is still a plan row: a replan
that came out differently (the plan moved on since the dry run) needs a look before anything is retired.
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
KIT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "T-3688", "kit")
sys.path.insert(0, os.path.abspath(KIT))
import plan_edit  # noqa: E402


def main():
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    go = "--go" in sys.argv
    iso = spec["iso"]
    doc = plan_edit.shared_lock.read_json(plan_edit.PLAN)
    mine = [r for r in doc["metros"] if (r.get("units") or {}).get(iso)]
    planned = sorted(r["id"] for r in mine if r.get("status", "planned") == "planned")
    still = sorted(k for k in spec["retire"] if any(r["id"] == k for r in mine))
    if planned != sorted(spec["rows"]) or still:
        print(f"{iso}: the plan is not the dry run's: planned {planned}, expected {sorted(spec['rows'])}; "
              f"old rows still in the plan {still}")
        sys.exit(1)
    print(f"{iso}: planned rows as expected: {' '.join(planned)}")
    plan_edit.retire(spec, go)
    plan_edit.apply_names(spec, go)


if __name__ == "__main__":
    main()
