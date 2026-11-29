"""T-4686: a country's replan as a dry run on a scratch copy of the plan; the tree's world_plan.json is never written.
Rows named after the country get `source.hand_edit` in the copy first, so the replan keeps them as they are.

    dry.py <ISO3> <out.json> [row id to keep ...]

Writes <out.json> (the plan), its .extents.geojson and <out>.base.json (the copy the replan started from). About 10 minutes
for the Philippines on one core."""
import os
import sys
import json
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "pipeline"))
import world_plan as wp  # noqa: E402

iso, out = sys.argv[1], Path(sys.argv[2])
keep = sys.argv[3:]
doc = json.loads(Path(wp.OUT).read_text(encoding="utf-8"))
missing = [k for k in keep if not any(r["id"] == k for r in doc["metros"])]
if missing:
    sys.exit(f"no such row: {missing}")
for r in doc["metros"]:
    if r["id"] in keep:
        r.setdefault("source", {})["hand_edit"] = {"task": "T-4686", "why": "kept as shipped so the replan works round it"}
base = out.with_name(out.stem + ".base.json")
base.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
wp.OUT = base
wp.plan_zones([iso], str(out), replan=True)
