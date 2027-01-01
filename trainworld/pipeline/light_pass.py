"""T-3244: the light pass, every demand change that needs no extract read and no joint solve, over every
shipped tier 0 pack (docs/world-run.md "The light pass").

    python -I pipeline/world_run.py step light_pass run [--jobs N] [--from STEP] [--batch NAME]
    python -I pipeline/world_run.py step light_pass plan          the id lists and what would run, nothing written

Steps, in order (each its own process and log in ../artifacts/trainworld/light_pass/<batch>/):
  backup     data/packs and data/built/res9 into data/work/pre-T3244/ (`--backup NAME`: data/work/NAME/) as hard links (every writer replaces its
             file atomically, so a link keeps the old file at no space)
  wikidata   wikidata_prefill.py: student counts, parents, labels and airport figures, 200 ids a query,
             then campus_pools.py build (each institution's count shared over its campuses in the world)
  through    merge_cells --through, --keep-going, N workers: "tier0 {id} --education --airports" for the
             packs whose airport audit names an airport, "tier0 {id} --education" for the rest
             (`--airports-only`: the first alone, "tier0 {id} --airports"; `--with a,b` adds hand-made tier 0 packs;
             `--through TEMPLATE`: that step for every pack instead, e.g. "tier0 {id} --everyday")
  cross      cross_everyday.py --group auto with N threads (universities cross zone lines)
  market     market_zones.py --workers N --full: every zone file and every market row
  trips      zones.local_trips: every registered zone's localTrips in the registry, in N processes; then the market's
             corridor file (`@corridors`) and from it every zone's interTrips (zones.py --inter)
  gate       checks/pack_gate.py --no-browser over every pack, in N processes, figures and rates
  load       checks/t2213_packs_load.py after.json --against the baseline
  freeze     freeze.py
`--from STEP` starts there (the steps before it done; with `--steps`, keeps its steps from `STEP` on in `STEPS` order); `--steps a,b` runs those alone; `--ids FILE` only
the packs listed (a proof on a scratch tree: TW_RUN_ROOT, docs/world-run.md "A scratch tree"). The run holds the `packs` lock throughout, so no
world_run gate or join starts meanwhile; it claims N cores in cores.py. A through failure leaves that pack
res-9 in data/packs (or merged if --undo did not run): the run stops after `through` with the failed plan
ids in failed.txt; rerun with the two printed commands.
"""
import datetime
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import built_dirs
import checkout
import pair_files
import run_report

HERE = Path(__file__).resolve().parent
TW = HERE.parent
MAPS = checkout.MAPS
SIM = HERE.parent / "sim"  # the real tree's, also in a scratch run (Redirect moves TW)
PACKS = TW / "data/packs"
WORK = TW / "data/work"
REG = TW / "app/src/game/registry.json"
PLAN = HERE / "world_plan.json"
STEPS = ["backup", "wikidata", "through", "cross", "market", "trips", "gate", "load", "freeze"]
BASELINE = MAPS / "artifacts/trainworld/t3244/baseline/packs_load_before.json"
BASELINE_GATE = MAPS / "artifacts/trainworld/light_pass/baseline-head/gate"  # the gate on the packs before the pass
PY = sys.executable


def opt(args, flag, default=None):
    return args[args.index(flag) + 1] if flag in args else default


def _rerun_args(args, replace):
    """Copy `args[1:]`, replacing each `--flag` and its value from `replace` (None drops it)."""
    out, i = [], 1
    while i < len(args):
        if args[i] in replace:
            i += 2
        else:
            out.append(args[i])
            i += 1
    for k, v in replace.items():
        if v is not None:
            out += [k, str(v)]
    return " ".join(f'"{a}"' if any(c.isspace() for c in a) else a for a in out)


def registered():
    return {c["id"] for c in json.loads(REG.read_text(encoding="utf-8"))["cities"]}


def id_lists(only=None, airports_only=False, *, in_place=False):
    """Registered shipped tier 0 plan rows by airport audit, plus the number omitted."""
    reg = registered()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    shipped = [r["id"] for r in plan["metros"] if r.get("units") and r.get("status") == "shipped"
               and r["id"] in reg]
    if only is not None:
        unknown = sorted(set(only) - set(shipped))
        if unknown:
            raise SystemExit(
                f"light_pass: --ids names zone(s) that are not shipped, registered tier-0 zones: {' '.join(unknown)}")
        cand = [i for i in shipped if i in only]
    else:
        cand = shipped
    if airports_only or in_place:
        ids, omitted = cand, 0
    else:
        res9 = built_dirs.res9()
        ids = [i for i in cand if (res9 / f"{i}.bin").exists()]
        omitted = len(cand) - len(ids)
        if only is not None and omitted:
            raise SystemExit(f"light_pass: no res-9 copy for {' '.join(sorted(set(only) - set(ids)))}")
    if airports_only and only is not None:
        return ids, [], omitted
    air, rest = [], []
    for cid in ids:
        p = WORK / f"{cid}.airports.audit.json"
        a = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        (air if isinstance(a, list) and a else rest).append(cid)
    return air, rest, omitted


class Run:
    def __init__(self, args):
        self.args = list(args)
        self.jobs = int(opt(args, "--jobs", 2))
        self.batch = opt(args, "--batch") or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.logs = MAPS / "artifacts/trainworld/light_pass" / self.batch
        f = opt(args, "--ids")
        self.only = set(Path(f).read_text().split()) if f else None
        self.airports_only = "--airports-only" in args
        import merge_cells
        self.template = opt(args, "--through")
        self.steps = opt(args, "--steps", "").split(",") if "--steps" in args else None
        through = "through" in self.todo_steps(opt(args, "--from"))
        self.in_place = merge_cells.allows_in_place(self.template or self.air_template())
        # Keep every named zone for the combined refusal before backup.
        self.air, self.rest, self.omitted_no_copy = id_lists(
            self.only, airports_only=self.airports_only, in_place=self.in_place or not through or self.only is not None)
        self.extra_with = [i for i in (opt(args, "--with") or "").split(",")
                           if i and i not in self.air and i not in self.rest]
        self.air += self.extra_with
        if self.airports_only:
            self.rest = []
        self.backup_dir = WORK / opt(args, "--backup", "pre-T3244")
        self.times = {}

    def air_template(self):
        return "tier0 {id} --airports" if self.airports_only else "tier0 {id} --education --airports"

    def preflight(self):
        import build_city as b
        import enrich_medical
        import enrich_universities
        import merge_cells
        import tier0

        if self.only is None and not self.extra_with:
            return
        res9 = built_dirs.res9(TW)
        issues = []
        template = shlex.split(self.template or self.air_template())
        for cid in (self.air + self.rest if self.only is not None else self.extra_with):
            reasons = []
            fine = [(res9 / f"{cid}.{ext}").exists() for ext in ("bin", "json")]
            if not all((PACKS / f"{cid}.{ext}").exists() for ext in ("bin", "json")):
                reasons.append("missing pack")
            elif all(fine):
                if merge_cells.stale(cid, PACKS, res9):
                    reasons.append("stale res-9 copy")
            elif any(fine) or not self.in_place or not merge_cells._in_place_merged(cid, PACKS):
                reasons.append("no complete res-9 copy")
            if not (PACKS / f"{cid}.boundary.geojson").exists():
                reasons.append("missing outline")
            elif template[0] == "enrich_medical":
                try:
                    enrich_medical.require_caches(cid, tier0.pack_outline(cid))
                except FileNotFoundError as exc:
                    reasons.append(f"missing medical cache {exc}")
            if "--education" in template or "--universities" in template:
                if not Path(tier0.raw(tier0.row_caches.OSM_EDUCATION.format(cid))).exists():
                    reasons.append("missing education cache")
                if cid in b.CITIES and b.CITIES[cid].get("universities"):
                    for name in enrich_universities.FILES:
                        if not (Path(b.RAW) / f"{name}.zip").exists():
                            reasons.append(f"missing IPEDS {name}.zip")
            if reasons:
                issues.append(f"{cid}: {', '.join(reasons)}")
        if issues:
            raise SystemExit("light_pass: " + "\n".join(issues))

    def step(self, name, cmd, env=None, check=True):
        log = self.logs / f"{name}.log"
        t = time.time()
        print(f"[{datetime.datetime.now():%H:%M}] {name}: {' '.join(str(c) for c in cmd)[:300]}  (log {log})", flush=True)
        with open(log, "a", encoding="utf-8") as f:
            r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, cwd=str(MAPS),
                               env=dict(os.environ, **(env or {})))
        self.times[name] = self.times.get(name, 0) + round(time.time() - t)
        print(f"  {name}: exit {r.returncode} in {time.time() - t:.0f} s", flush=True)
        if check and r.returncode:
            raise SystemExit(f"{name} failed (exit {r.returncode}); see {log}")
        return r.returncode

    def tw(self, *a):
        return [PY, "-I", HERE / "world_run.py", "step", *a]

    def threads(self):
        n = str(self.jobs)
        return {"OMP_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n, "MKL_NUM_THREADS": n}

    # ---------------------------------------------------------------- the steps
    def backup(self):
        dst = self.backup_dir
        n = 0
        for src_dir, sub in ((PACKS, "packs"), (built_dirs.res9(), "res9")):
            (dst / sub).mkdir(parents=True, exist_ok=True)
            for p in src_dir.iterdir():
                if not p.is_file():
                    continue
                q = dst / sub / p.name
                if q.exists():
                    continue  # a backup made by an earlier start of this pass is the one to keep
                os.link(p, q)
                n += 1
        for f in ("registry.json", "market-rows.json"):
            if not (dst / f).exists():
                shutil.copy2(TW / "app/src/game" / f, dst / f)
        print(f"  backup: {n} files into {dst}", flush=True)

    def wikidata(self):
        self.step("wikidata", self.tw("wikidata_prefill"))

    def through(self):
        failed, failed_state = [], {}
        air = self.air_template()
        groups = (((self.air + self.rest, self.template, "through-template"),) if self.template else
                  ((self.air, air, "through-airports"), (self.rest, "tier0 {id} --education", "through-education")))
        for ids, tmpl, name in groups:
            if not ids:
                continue
            lst = self.logs / f"{name}.ids"
            lst.write_text(" ".join(ids))
            self.step(name, self.tw("merge_cells", *ids, "--through", tmpl, "--workers", str(self.jobs), "--keep-going"),
                      check=False)
            log = (self.logs / f"{name}.log").read_text(encoding="utf-8", errors="replace")
            # the log is appended across reruns of a batch: a pack's last line decides
            last = {ln.split()[1]: ln.split() for ln in log.splitlines() if ln.startswith(("FAILED ", "DONE "))}
            for i in ids:
                if (tok := last.get(i)) and tok[0] == "FAILED":
                    failed.append(i)
                    failed_state[i] = tok[3] if len(tok) > 3 else "res9"
        extra_set = set(getattr(self, "extra_with", ()))
        failed_plan = [i for i in failed if i not in extra_set]
        failed_with = [i for i in failed if i in extra_set]
        (self.logs / "failed.txt").write_text(" ".join(failed_plan))
        if failed:
            n_res9 = sum(failed_state[i] == "res9" for i in failed)
            state = ("left res-9 in data/packs" if n_res9 == len(failed) else
                     "stayed merged in data/packs" if not n_res9 else
                     f"{n_res9} left res-9 in data/packs, {len(failed) - n_res9} stayed merged")
            rerun = _rerun_args(self.args, {"--from": "through", "--ids": str(self.logs / "failed.txt"),
                                            "--with": ",".join(failed_with) if failed_with else None})
            tail = f", then {_rerun_args(self.args, {'--from': 'cross'})}" if self.todo_steps("cross") else ""
            raise SystemExit(f"through: {len(failed)} packs failed ({state}): {self.logs / 'failed.txt'}; "
                             f"rerun with {rerun}{tail}")

    def todo_steps(self, start=None):
        chosen = list(self.steps) if self.steps else list(STEPS)
        if start is None:
            return chosen
        cut = STEPS.index(start)
        return [s for s in chosen if STEPS.index(s) >= cut]

    def _scope(self):
        return None if self.only is None else sorted(self.only | set(self.extra_with))

    def cross(self):
        some = self._scope()
        if some == []:
            print("  cross: skipped (0 zones)", flush=True)
            return
        self.step("cross", self.tw("cross_everyday", "--group", "auto", *(some or [])), env=self.threads())

    def market(self):
        some = self._scope()
        if some == []:
            print("  market: skipped (0 zones)", flush=True)
            return
        if some:
            named = set(some)
            members = set()
            for entry in pair_files.files(built_dirs.pairs(TW), "everyday").values():
                solved = entry["solved"]
                if not named.isdisjoint(solved):
                    members.update(solved)
            some = sorted(named | (members & registered()))
        self.step("market", self.tw("market_zones", *(some or ["--full"]), "--workers", str(self.jobs)))

    def trips(self):
        self.step("trips", self.tw("light_pass", "trips"), env=self.threads())
        if self.step("corridors", self.tw("@corridors"), check=False) or self.step("inter", self.tw("zones", "--inter"), check=False):
            print("  PROBLEM: cities' trips to other places (interTrips) not worked out again, so the map shows the old ones "
                  "(again: world_run.py step @corridors, then step zones --inter)", flush=True)

    def gate(self):
        exe = self.exe
        ids = self.air + self.rest
        out = self.logs / "gate"
        out.mkdir(exist_ok=True)
        procs = []
        for k in range(self.jobs):
            part = ids[k::self.jobs]
            log = open(self.logs / f"gate-{k}.log", "w", encoding="utf-8")
            env = dict(os.environ, OMP_NUM_THREADS="1", **({"TW_TRIP_BANDS_EXE": str(exe)} if exe else {}))
            procs.append((subprocess.Popen([*self.tw("pack_gate"), *part, "--no-browser", "--out", out],
                                           stdout=log, stderr=subprocess.STDOUT, cwd=str(MAPS), env=env), log))
        t = time.time()
        for p, log in procs:
            p.wait()
            log.close()
        self.times["gate"] = round(time.time() - t)
        def failing(d):
            got = {}
            for p in Path(d).glob("*.json"):
                r = json.loads(p.read_text(encoding="utf-8"))
                got[p.stem] = {c["name"] for c in r.get("checks", []) if c.get("status") == "FAIL"}
            return got
        now, before = failing(out), failing(BASELINE_GATE)
        # today's packs FAIL some checks already (joint_borders on a pack gated alone): only new FAILs count
        new = {c: sorted(f - before.get(c, set())) for c, f in now.items() if f - before.get(c, set())}
        (self.logs / "gate-fails.txt").write_text("\n".join(f"{c}: {', '.join(sorted(f))}" for c, f in sorted(now.items()) if f))
        (self.logs / "gate-new-fails.txt").write_text("\n".join(f"{c}: {', '.join(f)}" for c, f in sorted(new.items())))
        print(f"  gate: {len(ids)} packs in {time.time() - t:.0f} s, {sum(1 for f in now.values() if f)} with a FAIL, "
              f"{len(new)} with a FAIL the baseline lacks ({self.logs / 'gate-new-fails.txt'})", flush=True)

    def everyday_exe(self):
        import simbin
        sim = Path(os.environ.get("TW_SIM_DIR") or SIM)
        log = self.logs / "trip_bands.log"
        try:
            exe, _ = simbin.build(TW, "trip_bands", sim=sim, jobs=self.jobs, log=log)
        except (OSError, subprocess.CalledProcessError):
            print(f"  the rates program did not build ({log}), each gate process builds it", flush=True)
            return None
        # Other jobs can replace the shared target before this batch reaches its gate.
        return shutil.copy2(exe, self.logs / exe.name)

    def load(self):
        self.step("load", [*self.tw("t2213_packs_load"), self.logs / "packs_load_after.json",
                           "--against", BASELINE, "--jobs", str(self.jobs)], check=False)

    def fit(self, before):
        log = self.logs / "fit.log"
        start = log.stat().st_size if log.exists() else 0
        self.step("fit", self.tw("fit_board", "settle", "--before", str(before)), env=self.threads())
        with log.open("rb") as f:
            f.seek(start)
            result = run_report.step_result(f.read().decode("utf-8", errors="replace"))
        if held := result["fit_held_job"]:
            print(run_report.fit_line(held), flush=True)
        before.unlink()

    def freeze(self):
        self.step("freeze", self.tw("freeze", "--locked"), env=self.threads())  # this run holds the packs lock

    def go(self, start=None):
        os.environ.setdefault("TW_CORE_POOL", "world")
        sys.path.insert(0, str(HERE))
        import fit_board
        import freeze
        import shared_lock
        # waits until all jobs are free (a claim is never granted past the cap); exits if none come. A parent that
        # claimed for it (tools/rebuildq.py) says so with TW_CORES, or this would wait for the parent's cores.
        own_claim = not os.environ.get("TW_CORES")
        if own_claim:
            subprocess.run([PY, MAPS / "cores.py", "claim", str(self.jobs), "light-pass", "--pid", str(os.getpid()),
                            f"T-3244 light pass {self.batch}"], cwd=str(MAPS), check=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        extra = f" ({self.omitted_no_copy} shipped omitted, no res-9 copy)" if self.omitted_no_copy else ""
        print(f"light pass {self.batch}: {len(self.air)} packs with airports, {len(self.rest)} without{extra}; jobs {self.jobs}; "
              f"logs {self.logs}", flush=True)
        t0 = time.time()
        todo = self.todo_steps(start)
        # the rates program from sim/ as it is at the start, so a sim edit meanwhile changes nothing (T-931)
        self.exe = self.everyday_exe() if "gate" in todo else None
        try:
            with shared_lock.held("packs", f"light_pass {self.batch}"):
                if "through" in todo:
                    self.preflight()
                freeze.wait_gates(TW)
                before = self.logs / "fit-before.json"
                for s in todo:
                    # A resumed batch still owns the packs written before the interruption.
                    if not before.exists():
                        fit_board.write_stamps(TW, before)
                    if s == "freeze":
                        self.fit(before)
                    getattr(self, s)()
                    (self.logs / "done.json").write_text(json.dumps({"last": s, "times": self.times}, indent=1))
                if todo[-1] != "freeze":
                    self.fit(before)
        finally:
            if own_claim:
                subprocess.run([PY, MAPS / "cores.py", "release", "light-pass"], cwd=str(MAPS))
            print(f"light pass: {time.time() - t0:.0f} s; times {self.times}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TW_CORE_POOL", "world")
    args = sys.argv[1:]
    if args[:1] == ["trips"]:  # the trips step, in its own process
        import shared_lock
        import zones
        with shared_lock.held("registry", "light_pass trips"):
            reg = shared_lock.read_json(REG)
            t = zones.local_trips(reg)
            shared_lock.write_atomic(REG, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
        print(f"{len(t)} zones' localTrips, {sum(t.values()):,.0f} in all")
        sys.exit(0)
    if not args or args[0] not in ("run", "plan"):
        sys.exit(__doc__)
    r = Run(args)
    if args[0] == "plan":
        extra = f" ({r.omitted_no_copy} shipped omitted, no res-9 copy)" if r.omitted_no_copy else ""
        print(f"{len(r.air)} packs with airports, {len(r.rest)} without{extra}; steps {' '.join(r.todo_steps(opt(args, '--from')))}; logs {r.logs}")
    else:
        r.go(opt(args, "--from"))
