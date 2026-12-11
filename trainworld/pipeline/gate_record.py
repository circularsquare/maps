"""T-5883: a gated row's record of its ship verdict, so a row is gated once whatever ends a run later. A gate that ships
a pack sets its plan row `gated` with the verdict's time (`run.gated`), its warnings and the sha256 of the pack's .json
and .bin (`run.gate_sha`, as merge_cells stamps them); the row is gated again only once those files change. world_run.py
uses it; `world_run.py mark-gated` (mark) records rows an earlier batch's gate shipped."""
import datetime
import hashlib
import json
from pathlib import Path

import shared_lock


def pack_sha(packs, cid):
    """The sha256 of a pack's .json and .bin; None for a file missing."""
    return {f"{ext}_sha256": hashlib.sha256(shared_lock.read_bytes(p)).hexdigest() if p.exists() else None
            for ext in ("json", "bin") for p in [Path(packs) / f"{cid}.{ext}"]}


def built_ok(packs, cid):
    return all((Path(packs) / f"{cid}{x}").exists() for x in (".json", ".bin", ".boundary.geojson", ".places.json"))


def built_record(packs, row, keep=False):
    """T-5931: the pack hash and build-input stamp of a built or parked row (`keep`: keep existing stamps if present)."""
    import simbin
    cid, run = row["id"], row.get("run") or {}
    sha = (run.get("built_sha") if keep else None) or (pack_sha(packs, cid) if built_ok(packs, cid) else None)
    on = (run.get("built_on") if keep else None) or (simbin.row_inputs(row) if sha else None)
    return {"built_sha": sha, "built_on": on}


def needs_build(row, packs):
    """Whether `row` must build (and download/read extracts) rather than go straight to the gate (T-5931): planned,
    pack missing on disk, built_sha missing (on a parked row), or build inputs changed since built_on. A pack whose
    bytes changed on disk (regate_changed, merge_cells --through --force) goes straight to the gate to be judged."""
    import simbin
    st, cid, run = row["status"], row["id"], row.get("run") or {}
    if st in ("gated", "shipped", "held"):
        return False
    if st == "planned" or not built_ok(packs, cid):
        return True
    on = run.get("built_on")
    if st == "parked":
        return not run.get("built_sha") or on != simbin.row_inputs(row)
    return bool(on) and on != simbin.row_inputs(row)


def record(packs, cid, when, warns):
    """The run-record fields of a ship verdict given at `when`."""
    return {"gated": when, "gate": {"warn": warns}, "gate_sha": pack_sha(packs, cid)}


def changed(rows, packs, ids):
    """Of these gated rows (`rows`: {id: plan row}), those whose pack is not the one their verdict judged (no hash
    recorded counts as changed)."""
    return [i for i in ids if (rows[i].get("run") or {}).get("gate_sha") != pack_sha(packs, i)]


def unjudged(packs, i, res, row):
    """Why the pack on disk may not be the one a verdict `res` judged, or None. A verdict carrying `pack_sha` holds for
    those bytes only. An older one holds while the pack's four files exist with times between its row's build start
    (run.built less its steps' seconds, a minute's slack) and the verdict: an older pack put back (restore.py and the
    joint solve's restore keep file times) or a newer one fails."""
    if res.get("pack_sha"):
        return None if res["pack_sha"] == pack_sha(packs, i) else "its pack's bytes are not the ones judged"
    run = row.get("run") or {}
    if not run.get("built"):
        return "no build record to date its pack by"
    lo = datetime.datetime.fromisoformat(run["built"]).timestamp() - sum((run.get("steps") or {}).values()) - 60
    hi = datetime.datetime.fromisoformat(res["gated"]).timestamp()
    files = [Path(packs) / f"{i}{x}" for x in (".json", ".bin", ".boundary.geojson", ".places.json")]
    bad = [f.name for f in files if not f.exists() or not lo <= f.stat().st_mtime <= hi]
    return f"{', '.join(bad)} missing or not written between its build ({run['built']}) and its verdict ({res['gated']})" if bad else None


def marks(gate_dir, rows, packs, claimed, want=None):
    """({id: (verdict time, warnings)} to set gated, {id: why left as is}) for batch gate results in `gate_dir`: a ship
    verdict of a `built` row no live run claims (`claimed(row)`: its batch or None) whose pack it judged (unjudged).
    `want`: only these ids."""
    mark, why = {}, {}
    for p in sorted(Path(gate_dir).glob("*.json")):
        i = p.stem
        if "." in i or (want is not None and i not in want):
            continue  # <id>.row.json: the browser check's input
        res, r = json.loads(p.read_text(encoding="utf-8")), rows.get(i)
        when = res.get("gated")
        if r is None:
            why[i] = "not a plan row"
        elif res.get("verdict") != "ship" or not when:
            why[i] = f"verdict {res.get('verdict')}"
        elif r["status"] not in ("built", "parked"):
            why[i] = f"now {r['status']}"
        elif claimed(r):
            why[i] = f"claimed by live run {claimed(r)}"
        elif unjudged(packs, i, res, r):
            why[i] = unjudged(packs, i, res, r)
        else:
            mark[i] = (when, [f"{c['name']} {c.get('value')}" for c in res["checks"] if c["status"] == "WARN"])
    return mark, why


def mark(plan_path, packs, gate_dir, claimed, registered, want=None, dry=False, batch=""):
    """`world_run.py mark-gated`: print what `marks` finds and, unless dry, write it in one plan write."""
    rows = {r["id"]: r for r in shared_lock.read_json(plan_path)["metros"] if r.get("units")}
    found, why = marks(gate_dir, rows, packs, claimed, want)
    for i, w in sorted(why.items()):
        print(f"  {i}: left as is: {w}")
    for i, (when, _) in sorted(found.items()):
        print(f"  {i} {rows[i]['name']}: {rows[i]['status']} -> gated (verdict {when}{'' if i in registered else '; not registered: the join registers it again'})")
    print(f"batch {batch}: {len(found)} rows {'would be ' if dry else ''}set gated, {len(why)} left as is", flush=True)
    if dry or not found:
        return
    with shared_lock.held("plan", f"mark-gated {batch}", root=Path(plan_path).parents[1]):
        doc = shared_lock.read_json(plan_path)
        now, _ = marks(gate_dir, {r["id"]: r for r in doc["metros"] if r.get("units")}, packs, claimed, set(found))  # judged again, locked
        for r in doc["metros"]:
            if r.get("id") in now and r.get("units"):
                r["status"] = "gated"
                rec = r.setdefault("run", {})
                for k in ("reason", "parked", "ran_on", "failed"):
                    rec.pop(k, None)
                rec.update(record(packs, r["id"], *now[r["id"]]))
        shared_lock.write_atomic(plan_path, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    print(f"batch {batch}: {len(now)} rows set gated{f' ({len(found) - len(now)} changed meanwhile, left)' if len(now) < len(found) else ''}", flush=True)
