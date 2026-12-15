"""world_run.py's text for people: a batch's report.txt (text), `world_run.py status` (status), dry-run plan/preview,
step help, and orchestrator inbox message bodies."""
import argparse
import ast
import collections
import getpass
import json
import os
import re
import shlex
import subprocess
from pathlib import Path

import shared_lock
from rebuild import build_rows

MSG_REASON_MAX = 300
STOPPED = 4


def stop_by(*paths, env=None):
    env = os.environ if env is None else env
    for path in (*paths, env.get("TW_JOB_STOP"), env.get("TW_BATCH_STOP"), env.get("TW_WORLD_STOP")):
        if path and Path(path).is_file():
            return Path(path).read_text(encoding="utf-8", errors="replace").strip() or "STOP file"


def check_stop():
    if who := stop_by():
        print(stop_message(who), flush=True)
        raise SystemExit(STOPPED)


def stop_message(who):
    return f"stopped by {who}"


def kill_tree(pid, since, job=None):
    """A reused PID must never let a stale record stop an unrelated tree."""
    query = (f'Get-CimInstance Win32_Process -Filter "ProcessId={int(pid)}" | '
             'Select-Object Name,CommandLine,@{n="started";e={$_.CreationDate.ToString("yyyy-MM-ddTHH:mm:ss")}} '
             '| ConvertTo-Json -Compress')
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
                            capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW, check=True)
    proc = json.loads(result.stdout.strip() or "{}")
    args = [a.strip('"') for a in shlex.split(proc.get("CommandLine") or "", posix=False)][1:]
    while args and re.fullmatch("-[IuB]+", args[0]):
        args.pop(0)
    script = Path(args[0]).name.lower() if args else ""
    matches = (script == "rebuildq.py" and args[1:3] == ["exec", job] if job else
               script == "world_run.py" and args[1:2] in (["run"], ["join"]))
    if proc.get("Name", "").lower() != "python.exe" or not proc.get("started") or proc["started"] > since or not matches:
        raise SystemExit(f"refused --now: pid {pid} does not match the recorded run")
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], creationflags=subprocess.CREATE_NO_WINDOW, check=True)


def batch_folder(root, real, batch):
    logs = root / "artifacts" if root != real else real.parent / "artifacts/trainworld/world_run"
    return logs / batch


def stop(argv, real):
    parser = argparse.ArgumentParser(prog="world_run.py stop")
    parser.add_argument("target")
    parser.add_argument("--now", action="store_true")
    parser.add_argument("--root", type=Path, default=real)
    args = parser.parse_args(argv)
    name, root, who = args.target, args.root.resolve(), getpass.getuser()
    if not re.fullmatch("[a-z0-9-]+", name):
        parser.error("expected a batch or job id")
    lock = f"batch-{name}"
    if shared_lock.is_held(lock, root=root):
        owner = shared_lock.who(lock, root=root)
        if not owner:
            raise SystemExit(f"cannot read owner of {lock}")
        if " job " not in owner["what"]:
            folder = batch_folder(root, real, name)
            shared_lock.write_atomic(folder / "STOP", who)
            if args.now and shared_lock.is_held(lock, root=root) and shared_lock.who(lock, root=root) == owner:
                kill_tree(owner["pid"], owner["since"])
                shared_lock.write_atomic(folder / "report.txt", f"{name}: {stop_message(who)} (--now)\n")
            print(f"{name}: stop requested by {who}")
            return
        name = owner["what"].split(" job ")[1]
    elif root != real:
        raise SystemExit(f"no live batch named {name} at {root}")
    import rebuildq
    rebuildq.stop_job(name, who, args.now)


def clip(text, limit=MSG_REASON_MAX):
    """Single-line text clipped to `limit` chars so log output cannot inject multi-line inbox messages."""
    return " ".join(str(text or "").split())[:limit]


def results(lines):
    for line in lines:
        if line.startswith("RESULT "):
            try:
                yield json.loads(line[7:])
            except ValueError:
                pass  # steps sharing preview.log can interleave a line


def step_result(text):
    return next(results(reversed(text.splitlines())), None)


def fit_line(countries):
    return "RESULT " + json.dumps({"fit_held_job": sorted(countries)})


def fit_countries(log):
    # A chain forwards one result per held join in the same job log.
    with log.open(encoding="utf-8", errors="replace") as lines:
        return {cc for result in results(lines) if isinstance(result, dict)
                for cc in result.get("fit_held_job", [])}


def fit_message(countries):
    return "fit held: " + ", ".join(countries) + " (after approval run python trainworld/pipeline/fit_board.py yes <cc>)"


def end_body(report, logs, code=0, err=None):
    """One-line summary for a run's or join's end message (done, not done, refused, run fault, or crash)."""
    if isinstance(code, BaseException):
        err, code = code, None
    rows = report.get("rows") or {}
    shipped = sum(1 for v in rows.values() if v.get("result") == "shipped")
    parked = sum(1 for v in rows.values() if v.get("result") == "parked")
    failed = sum(1 for v in rows.values() if v.get("failed"))
    counts = f"{shipped} shipped, {parked} parked, {failed} failed"
    rep = Path(logs) / "report.txt"
    rep_part = f" | report {rep}" if rep.exists() else ""
    if err is not None:
        body = f"crashed: {clip(f'{type(err).__name__}: {err}')}" + (f" ({counts})" if rows else "")
    elif isinstance(code, str):
        body = f"refused: {clip(code)}"
    elif report.get("stopped_by"):
        body = stop_message(report["stopped_by"])
    elif "fault" in report or code == 2:
        body = f"run fault ({counts}): {clip(report.get('fault') or 'exit 2')}"
    elif code in (0, None) and report.get("fit_held"):
        body = fit_message(report["fit_held"])
    elif code in (0, None):
        body = f"done ({counts})"
    else:
        probs = report.get("problems") or []
        tail = f": {clip('; '.join(probs))}" if probs else ""
        body = f"not done (exit {code}; {counts}){tail}"
    return body + rep_part


def step_help(name, here, real):
    """`step <name> --help` (or -h): the script's docstring, read from its source without importing
    or running it. Whatever flags the step parses itself, it never gets to see the help flag."""
    print(f"world_run.py step {name} [args...]")
    if name.startswith("@"):
        print("a runner piece (@read_extract, @groups, @preview, @corridors); see its function in world_run.py")
        return
    path = next((p for d in (here, real / "checks") for p in [d / (name + ".py")] if p.exists()), None)
    if path is None:
        raise SystemExit(f"no step named {name} in pipeline/ or checks/")
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8-sig")))
    print(f"\n{path}\n\n{doc or '(no docstring; read the script for its arguments)'}")
    print("\nThe step was not run. Its own flags are in its source; --help is never passed on.")


def preview(ids):
    """For a dry run: each id's planned extent against the registered packs and the other ids,
    within GAP_KM (the groups it would join)."""
    import intercity
    import osm_units
    root = intercity.ROOT
    reg = json.loads((root / "app/src/game/registry.json").read_text(encoding="utf-8"))
    doc = json.loads((root / "pipeline/world_plan.json").read_text(encoding="utf-8"))
    want = set(ids)
    rows = [r for r in doc["metros"] if r["id"] in want and r.get("units")]
    plan = osm_units.row_extents(rows, doc["unit_sources"])
    packs = {c["id"]: intercity.outline(root / f"data/packs/{c['id']}.boundary.geojson") for c in reg["cities"]
             if (root / f"data/packs/{c['id']}.boundary.geojson").exists()}
    out = {}
    for i in ids:
        g = plan.get(i)
        if g is None:
            out[i] = {"error": "no units in pipeline/world_plan.json"}
            continue
        near = {}
        for j, s in [(k, v) for k, v in packs.items() if k != i] + [(k, plan[k]) for k in ids if k != i and k in plan]:
            gb, sb = g.bounds, s.bounds
            if sb[0] - 2 < gb[2] and gb[0] - 2 < sb[2] and sb[1] - 2 < gb[3] and gb[1] - 2 < sb[3]:
                d = intercity.gap_km(g, s)
                if d <= intercity.GROUP_GAP_KM:
                    near[j] = round(d, 1)
        out[i] = {"near": near}
    return out


def row_size(r):
    return f"{r.get('iso2')}, {r['people'] / 1e6:.2f}M" if "people" in r else f"{r.get('iso2')}, hand-built"


def dry_plan(regs, prev, osm, caches):
    """Print each region's extracts/cache state and rows for `world_run.py plan`."""
    for k, reg in enumerate(regs, 1):
        exs = sorted({e for r in reg for e in r["extracts"]})
        print(f"region {k}: {', '.join(exs)}")
        for e in exs:
            stem = osm / e.replace("/", "_")
            have = [c for c in caches if Path(str(stem) + c).exists()]
            pbf = Path(str(stem) + ".osm.pbf").exists()
            print(f"  {e}: {'cached' if len(have) == len(caches) else ('pbf on disk' if pbf else 'to download')}"
                  f"{'; caches ' + ' '.join(have) if have and len(have) < len(caches) else ''}")
        for r in reg:
            p = prev.get(r["id"], {})
            near = ", ".join(f"{j} {d:g} km" for j, d in sorted(p.get("near", {}).items(), key=lambda x: x[1]))
            detail = f", {sum(len(v) for v in r['units'].values())} units, {r['archetype']}" if r.get("units") else ""
            print(f"  {r['order']:>4} {r['id']} {r['name']} ({row_size(r)}{detail}{', ' + r['module'] if r.get('module') else ''})"
                  f" status {r['status']}{'; joins ' + near if near else ''}")


def text(report, rows, jobs):
    """report.txt of a batch: `report` (Run.report) over the plan rows now (`rows`, by id)."""
    lines = [f"world_run batch {report['batch']}: {report['seconds'] / 60:.0f} minutes, jobs {jobs}"
             + (", " + stop_message(report["stopped_by"]) if report.get("stopped_by") else "")]
    if "places" in report:
        lines.append(f"{report['kind']} {report['task']}: {' '.join(report['places'])}")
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
            lines.append(f"  {i} {r['name']} ({row_size(r)}): {t}{extra}")
    for rr in report["regions"]:
        lines.append(f"region {rr['n']} ({', '.join(rr['extracts'])}): " + ", ".join(f"{k} {v / 60:.1f} min" for k, v in rr["seconds"].items()))
    if "join_seconds" in report:
        lines.append(f"joint solve and market, once for the batch: {report['join_seconds'] / 60:.1f} min")
    if report.get("seamless_stale", {}).get("packs"):
        lines.append(f"seamless factor: packs solved at an old one (join --reseam --ids): {','.join(report['seamless_stale']['packs'])}")
    lines += [f"skipped, unchanged since failure (--retry-unchanged \"<why>\" builds it): {i}; {w[:200]}" for i, w in report.get("skipped", {}).items()]
    if report.get("fit_held"):
        lines.append(fit_message(report["fit_held"]))
    lines += ["note: " + p for p in report.get("notes", [])]
    lines += ["problem: " + p for p in report.get("problems", [])]
    return "\n".join(lines)


def status(root, real):
    """Rows by status, each row past planned, the STOP file and the locks held now (T-786), of the tree `root` (None:
    `real`, the runner's own tree, whose extract locks a scratch tree's status lists too)."""
    plan = Path(root or real) / "pipeline/world_plan.json"
    rows = build_rows(json.loads(plan.read_text(encoding="utf-8")))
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
