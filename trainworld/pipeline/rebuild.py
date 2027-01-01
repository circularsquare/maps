"""World job kinds, place selection and backup before resetting rows."""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import shared_lock
import simbin

KINDS = ("build", "solve", "rebuild")
REAL = Path(__file__).resolve().parents[1]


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


def live_claim(row, root):
    """The batch that has claimed this plan row, if that run is still live (T-786), else None."""
    b = (row.get("run") or {}).get("claim")
    return b if b and shared_lock.is_held(f"batch-{b}", root) else None


def parse_kind(kind, argv):
    parser = argparse.ArgumentParser(prog=f"world_run.py {kind}", allow_abbrev=False, add_help=False)
    parser.add_argument("task")
    parser.add_argument("names")
    parser.add_argument("--dry", action="store_true")
    parser.add_argument("--root")
    parser.add_argument("--jobs", default="2")
    if kind != "solve":
        parser.add_argument("--why", dest="retry_unchanged")
        parser.add_argument("--fresh")
    opts = vars(parser.parse_args(argv))
    if not re.fullmatch(r"T-\d+", opts["task"]):
        parser.error("expected a task id such as T-6646")
    if opts["jobs"] != "{cores}" and not re.fullmatch(r"[1-9]\d*", opts["jobs"]):
        parser.error("--jobs takes a positive number")
    simbin.why_given(opts.get("retry_unchanged"), "--why")
    if simbin.why_given(opts.get("fresh"), "--fresh"):
        opts["retry_unchanged"] = opts["retry_unchanged"] or opts["fresh"]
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
    REBUILD_FROM = ("shipped", "parked", "built", "gated")
    repeat_pair = frozenset()

    def select(self):
        rows = sorted(self.rows(), key=lambda r: r["order"])
        if self.o["kind"] == "solve":
            return [r for r in rows if r["id"] in self.places and r["status"] == "gated"]
        busy = {r["id"]: owner for r in rows if (owner := self.claimed(r))}
        self.repeat_pair = set()
        by = {r["id"]: r for r in rows if r["id"] in self.places}
        pending = {i for i, r in by.items() if self.needs_build(r) or self.resets(r)}
        # A host may also own another piece. Follow the whole chain before the backup and disk check.
        while pending:
            i = pending.pop()
            for m in by[i].get("run", {}).get("moves", []):
                pair = {m["from"], m["to"]}
                if not pair <= by.keys():
                    raise SystemExit(f"restart with both sides of the move: {sorted(pair)}")
                pending.update(pair - self.repeat_pair)
                self.repeat_pair.update(pair)
        return self.rebuild_rows(rows, busy)

    def skip_unchanged(self, rows):
        """T-5719: parked or failed rows unchanged since their failure (simbin.ran_on) are left out, not counted
        against the run, unless --why or --fresh supplies a reason."""
        if simbin.why_given(self.o.get("retry_unchanged"), "--why"):
            return rows
        sb, same, code = simbin, {}, None
        for r in rows:
            run = r.get("run") or {}
            if r["id"] in self.repeat_pair or (r["status"] != "parked" and not run.get("failed")):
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
        """T-5889, T-5931: a row a `rebuild T-x` set planned (or found planned) that has been built since (built,
        gated, shipped, or parked with its pack and inputs intact, with source.rebuilt_for T-x): a retry of the same
        task keeps its status instead of resetting it."""
        return r["id"] not in self.repeat_pair and (r.get("source") or {}).get("rebuilt_for") == self.o["task"] \
            and (r["status"] in ("built", "gated", "shipped") or (r["status"] == "parked" and not self.needs_build(r)))

    def resets(self, r):
        if self.o["kind"] == "solve" or self.rebuilt_already(r):
            return False
        if self.o.get("fresh") or r["id"] in self.repeat_pair:
            return r["status"] in self.REBUILD_FROM
        return r["status"] == "shipped" or r["status"] == "parked" and self.needs_build(r)

    def rebuild_rows(self, rows, busy):
        want = self.places
        by = {r["id"]: r for r in rows}
        reg = {c["id"] for c in self.registry()["cities"]}
        bad = [f"{w}: not a plan row" for w in want if w not in by]
        for w in want:
            r = by.get(w)
            if r is None:
                continue
            if w in busy:
                bad.append(f"{w}: claimed by live run {busy[w]}")
            elif self.rebuilt_already(r) or r["status"] == "planned":
                continue
            elif r["status"] not in self.REBUILD_FROM:
                bad.append(f"{w}: {r['status']}")
            elif r["status"] == "shipped" and w not in reg:
                bad.append(f"{w}: shipped but not in the registry")
        if bad:
            raise SystemExit("rebuild refused, nothing changed: " + "; ".join(bad))
        done = [r for r in rows if r["id"] in want and self.rebuilt_already(r)]
        if done and not self.report.get("rebuilt_already"):
            self.report["rebuilt_already"] = [r["id"] for r in done]
            print(f"{self.o['kind']} {self.o['task']}: already rebuilt for it, status kept (shipped left out, built/parked gated, gated joined): "
                  + " ".join(f"{r['id']} {r['status']}" for r in done), flush=True)
        return self.skip_unchanged([r for r in rows if r["id"] in want and not (r in done and r["status"] == "shipped")])

    def rebuild_backup(self, ids):
        """T-4659: backup.py of the shared files and of every country the rows' joint solve touches (its
        units' members and fixed neighbours, intercity.solve_units), under data/work/pre-<task>/<batch>/.
        Returns the restore command."""
        ok, _, groups = self.step("@groups", ids, self.work / "world_run" / f"rebuild-{self.batch}.groups.log", threads=1, quiet=True)
        if not ok or not isinstance(groups, list):
            raise SystemExit(f"rebuild: the rows' solve units could not be read, nothing changed: {str(groups)[-300:]}")
        country = {c["id"]: c.get("country") for c in self.registry()["cities"]}
        iso = {r["id"]: r.get("iso2") for r in self.rows()}
        touch = set(ids) | {i for u in groups for i in u.get("members", []) + u.get("fixed", [])}
        cs = sorted({country.get(i) or iso.get(i) for i in touch} - {None})
        tag = self.o["task"].replace("-", "")
        tool = REAL / "tools/country/backup.py"
        cmd = [sys.executable, "-I", str(tool), tag, self.batch, ",".join(cs), "--tw", str(self.root)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        print(f"  backup of {','.join(cs)}: {(r.stdout + r.stderr).strip()[-300:]}", flush=True)
        if r.returncode:
            raise SystemExit("rebuild: the backup failed, nothing changed")
        return f"venv\\Scripts\\python.exe -I trainworld\\tools\\country\\restore.py {tag} {self.batch} --go"
