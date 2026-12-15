"""`world_run.py run --rows a,b --rebuild T-x` (T-4659, T-5711, T-5889): which rows it takes, which it sets planned, their
new origins (T-1765) and the backup it takes first. A mixin of world_run.Run (self.o, self.step, self.registry, ...)."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import shared_lock
import simbin

KINDS = ("build", "solve", "rebuild")
REAL = Path(__file__).resolve().parents[1]


def named_rows(opts, plan_rows=()):
    """Row ids a `world_run.py run` names, before --limit, claim or retry skips."""
    if opts.get("rows"):
        return [w for w in opts["rows"].split(",") if w]
    cs = set(opts["countries"].split(",")) if opts.get("countries") else None
    st = ("planned", "built", "gated") if cs else ("planned", "built")  # --limit alone leaves gated to `join` (T-5883)
    return [r["id"] for r in plan_rows if r.get("status") in st and (cs is None or r.get("iso2") in cs)]


def build_rows(doc):
    rows = []
    for r in doc["metros"]:
        if r.get("units"):
            rows.append(r)
        elif r.get("extracts") and "order" in r:
            import build_city
            if r["id"] in build_city.CITIES:
                rows.append(r)
    return rows


def parse_kind(kind, argv):
    parser = argparse.ArgumentParser(prog=f"world_run.py {kind}", allow_abbrev=False, add_help=False)
    parser.add_argument("task")
    parser.add_argument("names")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--root")
    parser.add_argument("--jobs", default="2")
    if kind != "solve":
        parser.add_argument("--why", dest="retry_unchanged")
    opts = vars(parser.parse_args(argv))
    if not re.fullmatch(r"T-\d+", opts["task"]):
        parser.error("expected a task id such as T-6646")
    if opts["jobs"] != "{cores}" and not re.fullmatch(r"[1-9]\d*", opts["jobs"]):
        parser.error("--jobs takes a positive number")
    simbin.why_given(opts.get("retry_unchanged"), "--why")
    return dict(opts, kind=kind)


def places(kind, names, root=REAL, rows=None):
    """Selected plan rows or registry entries, in source order, keyed by id."""
    game = root / "app/src/game"
    if kind == "solve":
        rows = shared_lock.read_json(game / "registry.json")["cities"]
    elif rows is None:
        rows = build_rows(shared_lock.read_json(root / "pipeline/world_plan.json"))
    by_id = {r["id"]: r for r in rows}
    countries = {i: r.get("country" if kind == "solve" else "iso2") for i, r in by_id.items()}
    wanted = set()
    realms = None
    for token in names.split(","):
        if not token:
            raise SystemExit(f"{kind}: missing place")
        if token in by_id:
            wanted.add(token)
            continue
        if re.fullmatch("[A-Z]{2}", token):
            ids = [i for i, cc in countries.items() if cc == token]
        else:
            if realms is None:
                realms = {r["id"]: r for r in shared_lock.read_json(game / "realms.json")["realms"]}
                registry = rows if kind == "solve" else shared_lock.read_json(game / "registry.json")["cities"]
                assigned = {c["id"]: c.get("realm") for c in registry}
            realm = realms.get(token, {})
            ids = []
            for i, cc in countries.items():
                if cc in realm.get("units", {}) and not assigned.get(i):
                    raise SystemExit(f"{token}: unknown realm for {i} in {cc}, name individual ids")
                if cc in realm.get("countries", []) or assigned.get(i) == token:
                    ids.append(i)
        if not ids:
            raise SystemExit(f"{kind}: empty or unknown place {token!r}")
        wanted.update(ids)
    if missing := [i for i in wanted if not countries[i]]:
        raise SystemExit(f"missing country for {missing}")
    return {i: r for i, r in by_id.items() if i in wanted}


class Rebuild:
    REBUILD_FROM = ("shipped", "parked", "planned", "built")

    def select(self):
        rows = sorted(self.rows(), key=lambda r: r["order"])
        busy, self.left_out = {r["id"]: self.claimed(r) for r in rows if self.claimed(r)}, []
        if self.o.get("kind") == "solve":
            return [r for r in rows if r["id"] in self.places and r["status"] == "gated"]
        if self.o.get("origins") and not self.o.get("rebuild"):
            raise SystemExit("--origins goes with --rebuild only")
        if self.o.get("rebuild"):
            return self.rebuild_rows(rows, busy)
        want = named_rows(self.o, rows)
        if self.o.get("rows") and (missing := [w for w in want if w not in {r["id"] for r in rows}]):
            raise SystemExit(f"not plan rows: {missing}")
        want_set = set(want)
        pick = [r for r in rows if r["id"] in want_set and (not self.o.get("rows") or r["status"] != "shipped")]
        self.left_out = [r["id"] for r in pick if r["id"] in busy] if self.o.get("countries") else []
        if busy and (taken := [f"{r['id']} ({busy[r['id']]})" for r in pick if r["id"] in busy]):
            print(f"claimed by a live run, left out: {' '.join(taken)}")
        pick = [r for r in pick if r["id"] not in busy]
        pick = self.skip_unchanged(pick)
        return pick if self.o.get("rows") else pick[:int(self.o.get("limit") or 10)]

    def skip_unchanged(self, rows):
        """T-5719: parked or failed rows unchanged since their failure (simbin.ran_on) are left out, not counted
        against the run, unless --retry-unchanged "<why>"."""
        if simbin.why_given(self.o.get("retry_unchanged"), "--retry-unchanged"):
            return rows
        sb, same, code = simbin, {}, None
        for r in rows:
            run = r.get("run") or {}
            if r["status"] != "parked" and not run.get("failed"):
                continue
            if code is None:
                code = sb.code_on(self.root)
            if r["status"] == "parked" and sb.unchanged(self.root, run, r, code=code):
                same[r["id"]] = ("parked", run.get("parked", "?"), run.get("reason", ""))
            elif run.get("failed") and sb.unchanged(self.root, run["failed"], r, code=code):
                f = run["failed"]
                same[r["id"]] = (f"failed ({f.get('stage', '?')})", f.get("at", "?"), f.get("reason", ""))
        for i in sorted(set(same) - set(self.report.setdefault("skipped", {}))):
            what, when, why = same[i]
            print(f"{i}: skipped, unchanged since {what} {when} ({why[:120]})", flush=True)
        self.report["skipped"].update({i: why for i, (_, _, why) in same.items()})
        return [r for r in rows if r["id"] not in same]

    def rebuilt_already(self, r):
        """T-5889, T-5931: a row a `--rebuild T-x` set planned (or found planned) that has been built since (built,
        gated, shipped, or parked with its pack and inputs intact, with source.rebuilt_for T-x): a retry of the same
        task keeps its status instead of resetting it."""
        return bool(self.o.get("rebuild")) and (r.get("source") or {}).get("rebuilt_for") == self.o["rebuild"] \
            and (r["status"] in ("built", "gated", "shipped") or (r["status"] == "parked" and not self.needs_build(r)))

    def resets(self, r):
        """A --rebuild row the claim sets planned (so the backup covers it): not planned, not rebuilt for it already."""
        if self.o.get("kind") and (r["status"] in ("built", "gated") or r["status"] == "parked" and not self.needs_build(r)):
            return False
        return bool(self.o.get("rebuild")) and r["status"] != "planned" and not self.rebuilt_already(r)

    def rebuild_rows(self, rows, busy):
        """T-4659: the --rows of a --rebuild, in plan order, or SystemExit naming every row refused. A claimed row
        belongs to its live run and a gated one to the join; one a failed run left built is built afresh (T-5711). A
        shipped row the registry lacks means plan and registry disagree, which a rebuild would hide."""
        if not self.o.get("rows") or self.o.get("countries") or self.o.get("limit"):
            raise SystemExit("--rebuild takes --rows only (an explicit list), never --countries or --limit")
        want = self.o["rows"].split(",")
        by = {r["id"]: r for r in rows}
        reg = {c["id"] for c in self.registry()["cities"]}
        bad = [f"{w}: not a plan row" for w in want if w not in by]
        for w in want:
            r = by.get(w)
            if r is None:
                continue
            if w in busy:
                bad.append(f"{w}: claimed by live run {busy[w]}")
            elif self.rebuilt_already(r) or self.o.get("kind") and r["status"] == "gated":
                continue
            elif r["status"] not in self.REBUILD_FROM:
                bad.append(f"{w}: {r['status']}" + (" (join it first)" if r["status"] == "gated" else ""))
            elif r["status"] == "shipped" and w not in reg:
                bad.append(f"{w}: shipped but not in the registry")
        bad += [f"{w}: in --origins but not in --rows" for w in self.new_origins() if w not in want]
        if bad:
            raise SystemExit("--rebuild refused, nothing changed: " + "; ".join(bad))
        done = [r for r in rows if r["id"] in want and self.rebuilt_already(r)]
        if done and not self.report.get("rebuilt_already"):
            self.report["rebuilt_already"] = [r["id"] for r in done]
            print(f"--rebuild {self.o['rebuild']}: already rebuilt for it, status kept (shipped left out, built/parked gated, gated joined): "
                  + " ".join(f"{r['id']} {r['status']}" for r in done), flush=True)
        return self.skip_unchanged([r for r in rows if r["id"] in want and not (r in done and r["status"] == "shipped")])

    def new_origins(self):
        """T-1765: --origins f.json, {id: [lon, lat]}: the origin each rebuilt row takes, set in the claim's plan
        write (the old one kept as source.origin_was), so a refused or unstarted run leaves the plan as it was."""
        if not self.o.get("origins"):
            return {}
        d = json.loads(Path(self.o["origins"]).read_text(encoding="utf-8"))
        bad = [k for k, v in d.items() if not (isinstance(v, list) and len(v) == 2 and -180 <= v[0] <= 180 and -90 <= v[1] <= 90)]
        if bad:
            raise SystemExit(f"--origins: not [lon, lat]: {bad}")
        return d

    def rebuild_backup(self, ids, dry=False):
        """T-4659: backup.py of the shared files and of every country the rows' joint solve touches (its
        units' members and fixed neighbours, intercity.solve_units), under data/work/pre-<task>/<batch>/.
        Returns the restore command."""
        ok, _, groups = self.step("@groups", ids, self.work / "world_run" / f"rebuild-{self.batch}.groups.log", threads=1, quiet=True)
        if not ok or not isinstance(groups, list):
            raise SystemExit(f"--rebuild: the rows' solve units could not be read, nothing changed: {str(groups)[-300:]}")
        country = {c["id"]: c.get("country") for c in self.registry()["cities"]}
        iso = {r["id"]: r.get("iso2") for r in self.rows()}
        touch = set(ids) | {i for u in groups for i in u.get("members", []) + u.get("fixed", [])}
        cs = sorted({country.get(i) or iso.get(i) for i in touch} - {None})
        tag = self.o["rebuild"].replace("-", "")
        tool = REAL / "tools/country/backup.py"
        cmd = [sys.executable, "-I", str(tool), tag, self.batch, ",".join(cs), "--tw", str(self.root)] + (["--dry"] if dry else [])
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(f"  backup of {','.join(cs)}: {(r.stdout + r.stderr).strip()[-300:]}", flush=True)
        if r.returncode:
            raise SystemExit("--rebuild: the backup failed, nothing changed")
        return f"venv\\Scripts\\python.exe -I trainworld\\tools\\country\\restore.py {tag} {self.batch} --go"
