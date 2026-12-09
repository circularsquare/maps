"""`world_run.py run --rows a,b --rebuild T-x` (T-4659, T-5711, T-5889): which rows it takes, which it sets planned, their
new origins (T-1765) and the backup it takes first. A mixin of world_run.Run (self.o, self.step, self.registry, ...)."""
import json
import os
import subprocess
import sys
from pathlib import Path

REAL = Path(__file__).resolve().parents[1]


class Rebuild:
    REBUILD_FROM = ("shipped", "parked", "planned", "built")

    def rebuilt_already(self, r):
        """T-5889, T-5931: a row a `--rebuild T-x` set planned (or found planned) that has been built since (built,
        gated, shipped, or parked with its pack and inputs intact, with source.rebuilt_for T-x): a retry of the same
        task keeps its status instead of resetting it."""
        return bool(self.o.get("rebuild")) and (r.get("source") or {}).get("rebuilt_for") == self.o["rebuild"] \
            and (r["status"] in ("built", "gated", "shipped") or (r["status"] == "parked" and not self.needs_build(r)))

    def resets(self, r):
        """A --rebuild row the claim sets planned (so the backup covers it): not planned, not rebuilt for it already."""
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
            elif self.rebuilt_already(r):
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
