"""world_run.py's text for people: a batch's report.txt (text) and `world_run.py status` (status)."""
import collections
import json
from pathlib import Path

import shared_lock


def text(report, rows, jobs):
    """report.txt of a batch: `report` (Run.report) over the plan rows now (`rows`, by id)."""
    lines = [f"world_run batch {report['batch']}: {report['seconds'] / 60:.0f} minutes, jobs {jobs}"
             f"{', STOPPED early' if report['stopped'] else ''}"]
    for res in ("shipped", "gated", "parked", "built", "planned"):
        ids = [i for i in report["rows"] if rows.get(i, {}).get("status") == res]
        ids += [i for rr in report["regions"] for i in rr["rows"] if rows.get(i, {}).get("status") == res and i not in ids]
        if ids:
            lines.append(f"{res}: {len(ids)}")
        for i in ids:
            r, run = rows[i], rows[i].get("run", {})
            st = run.get("steps", {})
            t = f"build {sum(st.values()) / 60:.1f} min ({', '.join(f'{k} {v:.0f}s' for k, v in st.items())})" if st else ""
            f = run.get("failed")
            extra = f"; FAILED ({f.get('stage', '?')}): {f.get('reason', '')}" if f else \
                "; " + run.get("reason", "") if res == "parked" else \
                "; WARN " + ", ".join(run["gate"]["warn"]) if run.get("gate", {}).get("warn") else ""
            lines.append(f"  {i} {r['name']} ({r.get('iso2')}, {r['people'] / 1e6:.2f}M): {t}{extra}")
    for rr in report["regions"]:
        lines.append(f"region {rr['n']} ({', '.join(rr['extracts'])}): " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in rr["seconds"].items()))
    if "join_seconds" in report:
        lines.append(f"joint solve and market, once for the batch: {report['join_seconds'] / 60:.1f} min")
    if report.get("seamless_stale", {}).get("packs"):
        lines.append(f"seamless factor: packs solved at an old one (join --reseam --ids): {','.join(report['seamless_stale']['packs'])}")
    lines += [f"skipped, unchanged since failure (--retry-unchanged \"<why>\" builds it): {i}; {w[:200]}" for i, w in report.get("skipped", {}).items()]
    lines += ["note: " + p for p in report.get("notes", [])]
    lines += ["problem: " + p for p in report.get("problems", [])]
    return "\n".join(lines)


def status(root, real):
    """Rows by status, each row past planned, the STOP file and the locks held now (T-786), of the tree `root` (None:
    `real`, the runner's own tree, whose extract locks a scratch tree's status lists too)."""
    plan = Path(root or real) / "pipeline/world_plan.json"
    rows = [r for r in json.loads(plan.read_text(encoding="utf-8"))["metros"] if r.get("units")]
    stop = Path(root or real) / "data/work/world_run/STOP"
    print(f"STOP file: {stop}{' (present: the next run will not start)' if stop.exists() else ''}")
    print(dict(collections.Counter(r["status"] for r in rows)))
    for r in sorted(rows, key=lambda r: r["order"]):
        run = r.get("run") or {}
        f = run.get("failed")
        if r["status"] in ("built", "gated", "shipped", "parked") or f:
            claim = run.get("claim")
            live = claim and shared_lock.is_held(f"batch-{claim}", root or real)
            why = f"; {run.get('reason', '')}" if r["status"] == "parked" else f"; FAILED ({f.get('stage', '?')}): {f.get('reason', '')}" if f else ""
            print(f"  {r['order']:>4} {r['id']} {r['name']}: {r['status']}{why}"
                  f"{'; claimed by run ' + claim if live else ''}")
    locks = sorted((Path(root or real) / "data/work/world_run/locks").glob("*.lock"))
    if root:
        locks += sorted((Path(real) / "data/work/world_run/locks").glob("extract-*.lock"))
    for p in locks:
        if shared_lock.is_held(p.stem, p.parents[4]):
            w = shared_lock.who(p.stem, p.parents[4]) or {}
            print(f"lock {p.stem}: held by pid {w.get('pid')} ({w.get('what')}) since {w.get('since')}")
