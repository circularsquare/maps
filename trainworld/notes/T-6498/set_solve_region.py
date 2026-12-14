"""Preview Indonesia's solve regions. Pass --go to update only solve_region under the plan lock."""
import argparse
import json
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

TW = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TW / "pipeline"))
import shared_lock  # noqa: E402
import world_plan as wp  # noqa: E402

ISO = "IDN"


def apply(doc, by):
    counts = Counter()
    for row in doc["metros"]:
        if ISO not in row.get("countries", ()):
            continue
        units = [by[i] for i in row["units"][ISO]]
        lead = units[0] if row.get("kind") == "zone" else wp.metro_lead(ISO, units)
        region = wp.solve_region(ISO, lead)
        if not region or lead.parents[0][1] not in wp.SOLVE_REGIONS[ISO]:
            raise SystemExit(f"{row['id']}: no mapped solve region for {lead.id} {lead.parents}")
        row["solve_region"] = region
        counts[region] += 1
    if not counts:
        raise SystemExit("No IDN rows")
    for region, count in sorted(counts.items()):
        print(region, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--go", action="store_true")
    args = parser.parse_args()
    by = {u.id: u for u in wp.load_state()["units"] if u.iso == ISO}
    with shared_lock.held("plan", "set_solve_region.py", root=TW) if args.go else nullcontext():
        doc = shared_lock.read_json(wp.OUT)
        apply(doc, by)
        if args.go:
            shared_lock.write_atomic(wp.OUT, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        else:
            print("dry: plan not written")


if __name__ == "__main__":
    main()
