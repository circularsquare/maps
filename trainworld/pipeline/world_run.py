"""World plan runner. See docs/world-run.md for steps, locks and retries.

    world_run.py build   T-123 ids,countries,realms [--jobs N] [--root DIR] [--dry] [--why reason]
    world_run.py solve   T-123 ids,countries,realms [--jobs N] [--root DIR] [--dry]
    world_run.py rebuild T-123 ids,countries,realms [--jobs N] [--root DIR] [--dry] [--why reason]
    world_run.py stop <batch or job> [--now] [--root DIR]
    world_run.py status [--root DIR]
"""
import argparse
import contextlib
import datetime
import faulthandler
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import checkout  # noqa: E402  (shared_lock puts its TOOLS on the path)
import built_dirs  # noqa: E402
import freeze  # noqa: E402
import gate_record  # noqa: E402
import geofabrik  # noqa: E402
import market_rows  # noqa: E402
import osm_sweep  # noqa: E402
import row_caches  # noqa: E402
import run_commit as commits  # noqa: E402
import run_report  # noqa: E402
import shared_lock  # noqa: E402
import simbin  # noqa: E402
import solve_stage  # noqa: E402
import work_from_home  # noqa: E402
from gate_record import pack_sha  # noqa: E402
from netget import UA  # noqa: E402
from rebuild import KINDS, Rebuild, build_rows, live_claim, parse_kind, places  # noqa: E402
from run_redirect import Redirect, run_main  # noqa: E402
from run_report import STOPPED  # noqa: E402

# A step imports its own payload after Redirect. Importing inbox there would put live pipeline/ first.
if sys.argv[1:2] != ["step"]:
    import build_city  # noqa: F401
    import inbox
    import intercity
REAL = HERE.parent
MAPS = checkout.MAPS
OSM = REAL / "data/raw/osm"
BUILD_STEPS = ["build", "stations", "places", "routes", "merge", "everyday"]
VITE_FILES = (".json", ".bin", ".boundary.geojson", ".places.json", ".market.json")  # vite.config.ts copies these
QUIET_S = 1200  # a step whose log has not grown this long dumps its stack into the log (T-764)
STEP_ALARM_S = 3600  # a step still running after 1 h dumps its stack once and alerts the orchestrator (T-6037)
# A step still running after this long is stopped and its row parks (four times as long for a row
# over BIG_PEOPLE): the longest seen, a 20M pack's build, takes under an hour on 3 cores.
STEP_LIMIT_S = {"build_city": 5400, "routes": 3600, "pack_gate": 5400, "intercity": 7200, "fit_board": 7200, None: 1800}
SHARE_S_PER_PACK = 30
MARKET_BASE_S, MARKET_S_PER_ZONE = 1800, 2  # the solve's market step: 1800 s plus 2 s per registered zone (T-2627)
DRIVES_BASE_S, DRIVES_S_PER_PLACE = 3600, 20  # Twice the time per place China needed on two workers.
BIG_PEOPLE = 15e6
# T-1978, T-5932: a region's built rows are gated in chunks of at most this many (while building once
# GATE_CHUNK wait, and in chunks of GATE_CHUNK after builds end so a fault costs one small chunk;
# at least 1). A chunk takes GATE_SLOTS of the run's build slots.
GATE_CHUNK = max(1, int(os.environ.get("TW_GATE_CHUNK", 10)))
GATE_SLOTS = 2


class RunFault(Exception):
    """A fault of the run, not of a row (T-764, T-773): the run stops and parks nothing for it."""


def browser_fault(results):
    """T-2399: the message when 3 or more gated rows' browser checks all failed the same way (results: {id: the
    gate's result; a row not sampled has no `pass`, T-5884), which says the app or the check is broken, not the rows."""
    sigs = {i: b.get("sig") for i, r in results.items() if "pass" in (b := r.get("browser") or {})}
    if len(sigs) >= 3 and all(sigs.values()) and len(set(sigs.values())) == 1:
        return f"the browser check failed the same way on all {len(sigs)} rows ({next(iter(sigs.values()))}), so the app or the check is at fault"
    return None


class Slots:
    """A run's build slots (T-1978). A taker marked `first` keeps builds from starting until it has
    its slots: a builder gives its slot back and takes the next at once, so a gate would wait out
    every build of the region otherwise."""

    def __init__(self, n):
        self.n, self.free, self.first = n, n, 0
        self.cond = threading.Condition()

    def take(self, k, first=False):
        k = max(0, min(k, self.n))
        with self.cond:
            self.first += first
            while self.free < k or (not first and self.first):
                self.cond.wait()
            self.first -= first
            self.free -= k
        return k

    def give(self, k):
        with self.cond:
            self.free += k
            self.cond.notify_all()


def shared():
    return shared_lock


def simbin_mod():
    return simbin


def staged_failure(what, tail, verb="failed"):
    text = str(tail)
    if text.startswith("stopped after"):
        return f"{what} {text}"
    return next((ln for ln in text.splitlines() if intercity.UNSETTLED in ln), None) or f"{what} {verb}: {text[-300:]}"


def step_compile_error(log, tail=None):
    """T-5050: the cargo/rustc compile error in the latest step written to `log` (from its last
    `### ` header), or in `tail` when the log is absent (tests). None when not a compile error."""
    text = None
    if log is not None:
        p = Path(log)
        if p.exists():
            raw = p.read_text(encoding="utf-8", errors="replace")
            idx = raw.rfind("\n### ")
            text = raw[idx + 1:] if idx >= 0 else raw
    if text is None and tail is not None:
        text = str(tail)
    return simbin_mod().compile_error(text)


# ================================================================ a step, in its own process

def step_main(argv):
    """`step <script> args...` runs a pipeline or checks script; `step @<name> args...` one of
    the runner's own pieces below."""
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8")
    if os.environ.get("TW_FAULT_S"):  # a step that hangs silently: every N seconds its stack goes to its log
        faulthandler.dump_traceback_later(int(os.environ["TW_FAULT_S"]), repeat=True, file=sys.stderr)
    elif os.environ.get("TW_STEP_LOG"):
        quiet_watch(os.environ["TW_STEP_LOG"], int(os.environ.get("TW_QUIET_S", QUIET_S)), int(os.environ.get("TW_STEP_ALARM_S", STEP_ALARM_S)))
    sys.path[:0] = [str(HERE), str(REAL / "checks")]
    if argv and any(a in ("--help", "-h") for a in argv[1:]):
        return run_report.step_help(argv[0], HERE, REAL)  # before anything imports or runs: no step may see --help (T-2398)
    root = os.environ.get("TW_RUN_ROOT")
    if root:
        Redirect(root).install()
    name, args = argv[0], argv[1:]
    if not name.startswith("@"):
        return run_main(name, args)
    if name == "@borders":
        import zone_borders
        out = zone_borders.prepare(*json.loads(Path(args[0]).read_text(encoding="utf-8")))
    else:
        out = {"@read_extract": read_extract, "@groups": groups_of,
               "@corridors": corridors_file}[name](args)
    if out is not None:
        print("RESULT " + json.dumps(out))


def corridors_file(args):
    """T-4199: the market's corridor file (tools/corridor_file.mjs) over the run root's rows, drives and demand WASM."""
    root = Path(os.environ.get("TW_RUN_ROOT") or REAL)
    if root.resolve() == checkout.TOOLS.parent:  # it loads this tree's demand WASM and app/ sources
        shared().wait_app(root)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    r = subprocess.run(["node", str(root / "tools/corridor_file.mjs"), "--strict", "--need-drives", *args], cwd=str(root.parent),
                       stdout=sys.stdout, stderr=subprocess.STDOUT, creationflags=flags)
    if r.returncode:
        raise SystemExit(r.returncode)


def quiet_watch(log, secs, alarm=STEP_ALARM_S):
    """Dump stacks into the step's log after `secs` of silence (C timer, fires even while C holds the GIL),
    re-armed whenever the log grows, plus a one-off dump at `alarm` seconds from step start (T-6037)."""
    faulthandler.dump_traceback_later(secs, repeat=True, file=sys.stderr)
    t0 = time.time()

    def watch():
        size, dumped = -1, False
        while True:
            time.sleep(min(30, secs / 4))
            if not dumped and alarm and time.time() - t0 >= alarm:
                dumped = True
                with contextlib.suppress(OSError):
                    sys.stderr.write(f"\n--- step still running after {alarm / 60:.0f} min (STEP_ALARM_S); thread stacks ---\n")
                    sys.stderr.flush()
                    faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
            try:
                s = os.path.getsize(log)
            except OSError:
                continue
            if s != size:
                size = s
                faulthandler.dump_traceback_later(secs, repeat=True, file=sys.stderr)
    threading.Thread(target=watch, daemon=True).start()


def read_extract(args):
    """Every cache the region's builds read from one extract, made once before the builds."""
    ex, admin = args[0], "--admin" in args
    import osm_features
    import osm_water
    import routes
    osm_features.build(ex)
    osm_water.read_inland(ex)
    routes.read_ways(ex, keep_pbf=True)
    if admin:
        import osm_units
        osm_units.admin_areas(ex)


def groups_of(ids):
    """The solve units (intercity.solve_units, T-786) holding any of these ids."""
    import intercity
    reg = json.loads((intercity.ROOT / "app/src/game/registry.json").read_text(encoding="utf-8"))
    return intercity.solve_units(reg, intercity.ROOT, only=ids)


# ================================================================ the run, in the parent

class Run(Rebuild):
    def __init__(self, opts):
        self.o = opts
        self.root = Path(opts["root"]).resolve() if opts.get("root") else REAL
        self.scratch = self.root != REAL
        self.plan_path, self.reg_path = self.root / "pipeline/world_plan.json", self.root / "app/src/game/registry.json"
        self.packs, self.work = self.root / "data/packs", self.root / "data/work"
        self.stop_file = self.work / "world_run/STOP"
        self.batch = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.logs = run_report.batch_folder(self.root, REAL, self.batch)
        self.jobs = max(1, int(opts.get("jobs", 2)))
        self.browser = not self.scratch
        self.lock = threading.Lock()
        # Builds share the slots with one gate chunk at a time.
        self.slots = Slots(self.jobs)
        self.gate_turn = threading.Lock()
        self.streak = (None, 0)  # T-775: the last park's reason, as compared, and how many in a row
        self._short_told = False  # T-6037: at most one "first row short" message per run (guarded by self.lock)
        self.stopping = False
        self.vite = None
        self.frozen = None  # the run's copy of app/ every gate serves (freeze_app, T-2298, T-5885)
        self.frozen_sim = None  # the run's copy of sim/ (freeze_sim, T-5050)
        self.code = None  # simbin.code_on at the run's start (may_start), in each park's stamp: a fix landing mid-run was not tried
        self.everyday = None  # the gate's rates program, built once a run (build_everyday)
        self.places = {}
        self.fit_args = []
        self.report = {"batch": self.batch, "root": str(self.root), "jobs": self.jobs, "rows": {}, "regions": []}

    # ---------------------------------------------------------------- files

    def plan_doc(self):
        return shared().read_json(self.plan_path)

    def rows(self):
        return build_rows(self.plan_doc())

    def held(self, name, what, root=None):
        """A shared_lock lock of this tree (or `root`'s), held by this run."""
        return shared().held(name, f"world_run {self.batch}: {what}", root=root or self.root)

    def set_row(self, cid, status=None, **run):
        """One row's status and run record, the plan re-read first (other runs and tools write it too)."""
        with self.held("plan", f"row {cid}"):
            doc = shared().read_json(self.plan_path)
            row = next(r for r in build_rows(doc) if r.get("id") == cid)
            if status:
                row["status"] = status
            rec = row.setdefault("run", {})
            for k, v in run.items():
                if v is None:
                    rec.pop(k, None)
                elif k == "steps":
                    rec.setdefault("steps", {}).update(v)
                else:
                    rec[k] = v
            shared().write_atomic(self.plan_path, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")

    def registry(self):
        return shared().read_json(self.reg_path)

    def unregister(self, ids):
        """Take packs out of the registry again (a parked pack): its entry and market pack go; its
        market place stays in `market.places`, unused (place ids are positions, append only)."""
        with self.held("registry", f"unregister {' '.join(ids)}"[:200]):
            reg = self.registry()
            before = len(reg["cities"])
            reg["cities"] = [c for c in reg["cities"] if c["id"] not in ids]
            gone = len(reg["cities"]) != before
            if gone:
                shared().write_atomic(self.reg_path, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
                market_rows.save(reg, market_rows.load(self.root), self.root)
            for i in ids:
                p = self.packs / f"{i}.market.json"
                if p.exists():
                    p.unlink()
        if gone:
            self.heal_market()

    def heal_market(self):
        """T-1743, T-1986: registered market packs still naming a place no registered pack holds (of
        packs just unregistered) are rewritten, or the next `market_pack` refuses them ("invalid
        commute between zones"). Every pack is read, whatever its distance: a joint group's commutes
        reached past any fixed radius (China's gyn, szu, aku, T-1806); about 30 s for 2,000 packs."""
        reg = self.registry()
        held = {c.get("place") for c in reg["cities"]}
        stale = []
        for c in reg["cities"]:
            p = self.packs / f"{c['id']}.market.json"
            if p.exists():
                m = json.loads(p.read_text(encoding="utf-8"))
                if any(q not in held for k in ("commute_place", "everyday_place") for q in m.get(k, [])):
                    stale.append(c["id"])
        if stale:
            ok, _, tail = self.step("market_zones", stale, self.logs / "market-heal.log")
            if not ok:
                self.problem(f"market packs naming gone places not rewritten ({' '.join(stale)[:200]}): {str(tail)[-300:]}")

    def problem(self, msg, note=False):
        """A part of what the run was asked to do that it did not do, so the run ends not done (end); with note, only
        worth knowing (report.txt's note lines)."""
        self.report.setdefault("notes" if note else "problems", []).append(msg)

    def end(self, asked=(), want="shipped", undo=None):
        if self.report.get("stopped_by"):
            sys.exit(STOPPED)
        if "fault" in self.report:
            sys.exit(2)
        now, steps, n = {r["id"]: r["status"] for r in self.rows()}, ("built", "gated", "shipped"), len(self.report.get("problems", []))
        if self.o.get("kind") == "solve":
            for i in asked:
                now.setdefault(i, "shipped")
        left = [f"{i} {now.get(i)}" for i in asked if now.get(i) not in steps[steps.index(want):]]
        why = [f"not {want}: {', '.join(left)}"] * bool(left) + [f"{n} problems (above)"] * bool(n)
        if undo:
            print(f"backup: to undo the whole batch (nothing else may have written since): {undo}" if left or self.report.get("fit_held") else
                  f"backup: every row reached {want}; the backup goes once checked clean ({undo.split(' --go')[0]} lists it)", flush=True)
        if why:
            print(f"not done: {'; '.join(why)}", flush=True)
            sys.exit(3 if undo and left else 1)

    def tell(self, text):
        """Send one line to the active orchestrator via inbox.send; scratch or non-main runs send nothing."""
        if self.scratch:
            return None
        try:
            if not shared().twpaths.is_main(REAL):
                return None
            head = f"[world_run, automatic] batch {self.batch}" + (f" (rq {rq})" if (rq := os.environ.get("REBUILDQ_JOB")) else "")
            return inbox.send(" ".join(f"{head}: {text}".split()))
        except Exception as e:  # noqa: BLE001 (messaging must never fail a run or mask its exit code)
            print(f"world_run.tell failed ({type(e).__name__}: {e})", file=sys.stderr)
            return None

    def tell_end(self, code=0, err=None):
        """Log every end. Dry runs, scratch runs and queue jobs skip the inbox."""
        try:
            body = run_report.end_body(self.report, self.logs, code, err)
            print(run_report.end_line(body), flush=True)
            sent = None
            if not os.environ.get("REBUILDQ_JOB") and not self.o.get("dry"):
                sent = self.tell(body)
            if self.logs.is_dir():
                shared().write_atomic(self.logs / run_report.END_FILE, body + "\n")
            return sent
        except Exception as e:  # noqa: BLE001 (messaging must never mask the run's exit code)
            print(f"world_run.tell_end failed ({type(e).__name__}: {e})", file=sys.stderr)
            return None

    def stop_asked(self):
        if who := run_report.stop_by(self.logs / "STOP", self.stop_file):
            self.report["stopped_by"] = who
        return self.stopping or "stopped_by" in self.report

    # ---------------------------------------------------------------- gated rows (T-5883)

    def regate_changed(self, ids):
        """Of these gated rows, those whose pack changed since their verdict (gate_record.changed) go back to `built`,
        to be gated again; returns them."""
        rows = {r["id"]: r for r in self.rows()}
        moved = gate_record.changed(rows, self.packs, ids)
        if moved:  # out of the registry too: no solve or freeze may take a pack no verdict judged
            with self.held("packs", "unregister stale packs"):
                self.unregister(moved)
        for i in moved:
            self.set_row(i, "built", gated=None, gate_sha=None)
            print(f"  {i}: its pack changed since its gate ({rows[i]['run'].get('gated')}); back to built, to be gated again", flush=True)
        return moved

    def register_gated(self, ids, L):
        """The rows to solve, under the packs lock: gated rows the registry lost since their gate (a restore, a hand
        unregister) registered again with their market packs, as the gate did; a register failure is a run fault,
        the rows staying gated. Their verdict stands: the gate judged the pack, which is unchanged (regate_changed)."""
        have = {c["id"] for c in self.registry()["cities"]}
        gone = [i for i in ids if i not in have]
        if gone:
            log = f"{L}.register-gated.log"
            ok, _, tail = self.step("register", gone + ["--market"], log)
            if ok:
                print(f"  gated, registered again: {' '.join(gone)}", flush=True)
            else:
                self.unregister(gone)
                err = step_compile_error(log, tail)
                why = f"sim/ did not compile ({err})" if err else str(tail)[-300:]
                raise RunFault(f"register failed ({why}); {' '.join(gone)} stay gated (see {log})")
        return ids

    def disk_cap(self, rows, reset):
        """T-5888: the extracts this run reads (a row to build; `reset` rows are built afresh) and those of rows other
        live runs claim and still build, against osm_sweep.KEEP_MAX before anything is downloaded or reset: SystemExit
        naming them when they would take the downloads kept on disk past it."""
        mine = {e for r in rows if r["id"] in reset or self.needs_build(r) for e in r["extracts"]}
        if not mine:
            return None
        why = osm_sweep.over_cap(OSM, mine, {e for r in self.rows() if self.claimed(r) and self.needs_build(r) for e in r["extracts"]}, geofabrik.size)
        if why:
            raise SystemExit(f"refused, nothing changed: {why}")

    # ---------------------------------------------------------------- one step

    def step(self, name, args, log, threads=None, env=None, quiet=False, big=False, limit=None, abort=None, share_packs=0):
        """(ok, seconds, the RESULT line's value or the log's last lines). A step outside a row's
        build gets every core of --jobs: a run's regions go one at a time, so its builds are idle."""
        t = threads or self.jobs
        e = dict(os.environ, OMP_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t),
                 RAYON_NUM_THREADS=str(t), CARGO_BUILD_JOBS=str(t), PYTHONIOENCODING="utf-8", **(env or {}))
        if self.frozen_sim and "TW_SIM_DIR" not in e:
            e["TW_SIM_DIR"] = str(self.frozen_sim / "sim")
            e.setdefault("TW_CARGO_TARGET_DIR", str(self.frozen_sim / "target"))
        if self.scratch and not (env or {}).get("TW_RUN_ROOT"):  # a solve runs in its stage
            e["TW_RUN_ROOT"] = str(self.root)
        log = Path(log)
        e.update(TW_STEP_LOG=str(log), TW_BATCH_STOP=str(self.logs / "STOP"), TW_WORLD_STOP=str(self.stop_file))
        log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0  # ctrl-c stops the runner, not a step
        hush = int(e.get("TW_QUIET_S", QUIET_S))
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"### {datetime.datetime.now().isoformat(timespec='seconds')} {name} {' '.join(args)}\n")
            f.flush()
            start = log.stat().st_size  # a log is shared by steps and reruns: only this step's own lines are its result
            p = subprocess.Popen([sys.executable, "-I", "-u", str(HERE / "world_run.py"), "step", name, *args],
                                 stdout=f, stderr=subprocess.STDOUT, env=e, cwd=str(MAPS), creationflags=flags)
            base = STEP_LIMIT_S.get(name, STEP_LIMIT_S[None]) * (4 if big else 1)
            limit = limit or base + SHARE_S_PER_PACK * share_packs
            alarm = int(e.get("TW_STEP_ALARM_S", STEP_ALARM_S))
            size, still, said, alarmed, why = -1, time.time(), False, False, None
            while True:
                try:
                    code = p.wait(timeout=2 if abort else min(30, hush / 4))
                    break
                except subprocess.TimeoutExpired:
                    pass
                now = time.time()
                why = abort() if abort else None
                if why or now - t0 >= limit:
                    self.kill(p)
                    code = None
                    break
                if not alarmed and alarm and now - t0 >= alarm:
                    alarmed = True
                    what = f"{name} {run_report.clip(' '.join(args), 120)}".strip()
                    tail = "" if e.get("TW_FAULT_S") else " | stack dumped into the log at the hour"
                    self.tell(f"step still running after {(now - t0) / 60:.0f} min: {what} | log {log}{tail}")
                s = log.stat().st_size
                if s != size:
                    size, still, said = s, now, False
                elif not said and now - still >= hush:
                    print(f"    {name} {' '.join(args)[:60]}: no log growth for {hush / 60:.0f} min; its stack goes to {log}",
                          flush=True)
                    said = True
        secs = round(time.time() - t0, 1)
        with open(log, "rb") as f:
            f.seek(start)
            text = f.read().decode("utf-8", errors="replace")
        res = run_report.step_result(text)
        if code is None:
            res = why or f"stopped after {limit / 60:.0f} minutes (STEP_LIMIT_S); last lines: " + " | ".join(text.rstrip().splitlines()[-3:])
        elif res is None:
            res = "\n".join(text.rstrip().splitlines()[-6:])
        if not quiet:
            print(f"    {name} {' '.join(a for a in args if len(a) < 60)[:80]}: "
                  f"{'ok' if code == 0 else 'STOPPED' if why else 'TIMED OUT' if code is None else 'FAILED'} {secs:.0f} s", flush=True)
        return code == 0, secs, res

    @staticmethod
    def kill(p):
        """One step's process and its children only."""
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else:
            p.kill()
        p.wait(timeout=60)

    # ---------------------------------------------------------------- selection

    def claimed(self, r):
        """The batch of another run that is live and has claimed this row, else None (T-786)."""
        b = live_claim(r, self.root)
        return b if b != self.batch else None

    def claim(self, rows):
        """Mark the rows as this run's, under the plan lock; rows another live run claimed in the
        meantime are dropped. Returns the rows kept. Rows needing fresh builds are set planned."""
        with self.held("plan", "claim rows"):
            doc = shared().read_json(self.plan_path)
            by = {r["id"]: r for r in build_rows(doc)}
            keep = []
            for r in rows:
                cur = by[r["id"]]
                if self.claimed(cur):
                    print(f"  {r['id']}: claimed by {self.claimed(cur)} meanwhile, left out", flush=True)
                    continue
                cur.setdefault("run", {})["claim"] = self.batch
                reset = self.resets(cur)
                if self.o["kind"] != "solve" and not self.rebuilt_already(cur):
                    intact = not reset and cur["status"] in ("built", "parked") and not self.needs_build(cur)
                    cur.setdefault("source", {})["rebuilt_for"] = self.o["task"]  # a row planned already too (T-5889)
                    if intact:  # The task tag changes row_inputs without changing a build input.
                        cur["run"]["built_on"] = simbin.row_inputs(cur)
                if reset:
                    print(f"  {cur['id']} {cur['name']}: {cur['status']} -> planned, rebuilt for {self.o['task']}", flush=True)
                    cur["run"]["rebuilt_from"] = cur["status"]
                    cur["status"] = "planned"
                keep.append(cur)
            shared().write_atomic(self.plan_path, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        return keep

    def unclaim(self):
        with self.held("plan", "release claims"):
            doc = shared().read_json(self.plan_path)
            for r in doc["metros"]:
                if (r.get("run") or {}).get("claim") == self.batch:
                    del r["run"]["claim"]
            shared().write_atomic(self.plan_path, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")

    @staticmethod
    def regions(rows):
        """Rows sharing an extract, chained, each region in the plan order of its first row."""
        parent = list(range(len(rows)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        by = {}
        for i, r in enumerate(rows):
            for e in r["extracts"]:
                if e in by:
                    parent[find(i)] = find(by[e])
                by.setdefault(e, i)
        out = {}
        for i, r in enumerate(rows):
            out.setdefault(find(i), []).append(r)
        return sorted(out.values(), key=lambda g: g[0]["order"])

    # ---------------------------------------------------------------- the run

    def may_start(self):
        if who := run_report.stop_by(self.stop_file):  # start() has yet to reserve a unique batch
            self.report["stopped_by"] = who
            print(run_report.stop_message(who), flush=True)
            sys.exit(STOPPED)
        self.code = simbin_mod().code_on(self.root)
        try:
            self.check_sim()
        except RunFault as x:
            raise SystemExit(f"RUN FAULT, nothing run: {x}")

    def start(self):
        """The batch's log folder (a second run started in the same second gets its pid added) and
        its lock, held for the run's life: its row claims are live while it is held."""
        try:
            self.logs.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            self.batch += f"-{os.getpid()}"
            self.report["batch"] = self.batch
            self.logs = self.logs.parent / self.batch
            self.logs.mkdir(parents=True, exist_ok=True)
        return self.held(f"batch-{self.batch}", "the run" + (f" job {j}" if (j := os.getenv("REBUILDQ_JOB")) else ""))

    def solving(self):
        return self.o.get("kind") in ("solve", "rebuild")

    def named(self):
        kind, task = self.o["kind"], self.o["task"]
        self.places = places(kind, self.o["names"], self.root)
        self.job = os.getenv("REBUILDQ_JOB") or f"{kind} {task} {','.join(sorted(self.places))}"
        countries = {r["country" if kind == "solve" else "iso2"] for r in self.places.values()}
        self.fit_args = ["--countries", ",".join(sorted(countries))]
        self.report.update(kind=kind, task=task, places=list(self.places))
        print(f"{kind} {task}: {' '.join(self.places)}", flush=True)
        if self.o.get("dry"):
            rows = self.select()
            regs = self.regions(rows) if kind != "solve" else []
            print(f"{len(regs)} build regions, {self.jobs} jobs")
            run_report.dry_plan(regs, OSM, osm_sweep.CACHES)
            for u in intercity.solve_units(self.registry(), self.root, only=list(self.places)):
                print(f"unit {u['name']}: {' '.join(u['members'])}")
            return
        self.go()

    def go(self):
        asked = list(self.places)
        want, undo = "shipped" if self.solving() else "gated", None
        if not self.select() and not self.solving():
            print("nothing to build")
            return self.end(asked, want)
        self.may_start()
        with self.start():
            shared().wait_landing(self.root)
            rows = self.select()
            reset = [r["id"] for r in rows if self.resets(r)]
            if self.o.get("kind") != "solve":
                self.disk_cap(rows, reset)
            if reset:
                undo = self.rebuild_backup(reset)
            rows = self.claim(rows)
            moved = self.regate_changed([r["id"] for r in rows if r["status"] == "gated"])
            for r in rows:
                if r["id"] in moved:
                    r["status"] = "built"
            if self.o.get("kind") == "solve":
                rows = [r for r in rows if r["id"] not in moved]
            if rows or self.solving():
                try:
                    self.run_rows(rows)
                finally:
                    self.unclaim()
        if not rows and not self.solving():
            print("nothing to build: every row is claimed by another live run")
            return self.end(asked, want)
        print()
        status(self.root)
        self.clean_up(asked)
        self.end(asked, want, undo)
        if self.solving() and not self.report.get("fit_held"):
            solve_stage.drop(self.root, asked, job=self.job)

    def clean_up(self, asked):
        """A batch's end (T-5888): its finished extracts' downloads, then the sweep of every extract nothing may still build from."""
        if not self.report.get("stopped_by"):
            self.clean_finished(asked)
            if "fault" not in self.report and not self.scratch:
                osm_sweep.sweep(self.rows, REAL, OSM, go=True)

    def run_rows(self, rows):
        signal.signal(signal.SIGINT, self.on_ctrl_c)
        t0 = time.time()
        # T-5883: rows gated earlier (their packs unchanged since, regate_changed) go straight to the solve
        selected = rows
        ready = [r["id"] for r in rows if r["status"] == "gated"]
        rows = [r for r in rows if r["status"] != "gated"]
        regs = self.regions(rows)
        print(f"batch {self.batch}: {len(rows)} rows in {len(regs)} regions{f', {len(ready)} gated before' if ready else ''}; "
              f"jobs {self.jobs}; "
              f"logs {self.logs}; world_run.py stop {self.batch}", flush=True)
        self.sim_vs_head()
        try:
            self.freeze_sim()
            if self.browser and rows:
                self.freeze_app()
            self.everyday = self.build_everyday()
            self.country_inputs(rows)
            self.prepare(selected)
            gated = ready + self.run_regions(regs)
            if self.solving() and not self.stop_asked():
                t = time.time()
                with self.packs_window("joint solve"):
                    gated = self.register_gated(gated, self.logs / "join")
                    self.solve_places(gated, self.logs / "join")
                    self.freeze()
                self.report["join_seconds"] = round(time.time() - t)
            elif gated:
                print(f"  gated for world_run.py solve {self.o['task']} {','.join(gated)}", flush=True)
        except RunFault as x:
            self.stop_vite()
            self.report["fault"] = str(x)
            self.stopping = True
            print(f"\nRUN FAULT, the run stops (no row parked for it): {x}", flush=True)
        finally:
            self.drop_frozen_sim()
            self.stop_vite()  # one still serving the app copy would keep it from going
            self.drop_frozen()
        if not self.stop_asked():
            from zone_borders import waiting
            self.report["waiting"] = waiting(self.places, self.root)
            for r in self.report["waiting"]:
                msg = f"border {r['owner']} -> {r['host']} {r['km2']} km2 at {r['at']}"
                if r["fault"]:
                    self.problem(msg)
                else:
                    print("waiting:", msg, flush=True)
        self.write_report(t0)

    def sim_vs_head(self):
        """T-775: the TW_SIM_DIR copy against HEAD's sim/ (pipeline scripts run from this tree, the
        sim from the copy; a stale copy broke T-613's merges). Differences are printed and go in
        the report's problems; each says whether the tree's own sim/ has the copy's version (a
        change not yet committed, carried on purpose)."""
        sim = os.environ.get("TW_SIM_DIR")
        if not sim:
            return
        try:
            notes = simbin_mod().vs_head(sim, REAL)
        except OSError as x:
            self.problem(f"sim copy not checked: {x}", note=True)
            return
        if not notes:
            print(f"sim copy {sim}: same as HEAD's sim/", flush=True)
            return
        msg = f"sim copy {sim} is not HEAD's sim/ in {len(notes)} files: " + "; ".join(notes[:10])
        print("  " + msg, flush=True)
        self.problem(msg, note=True)

    def sim_dir(self):
        """The sim/ copy this run builds from (caller's TW_SIM_DIR, else our frozen_sim), or None."""
        if os.environ.get("TW_SIM_DIR"):
            return Path(os.environ["TW_SIM_DIR"])
        return (self.frozen_sim / "sim") if self.frozen_sim else None

    def sim_target(self):
        """Cargo target dir for this run's sim/ copy (caller's TW_CARGO_TARGET_DIR, else the frozen copy's own)."""
        return os.environ.get("TW_CARGO_TARGET_DIR") or str(self.frozen_sim / "target" if self.frozen_sim else self.work / "target")

    def freeze_sim(self):
        """T-5050, T-6175: freeze sim/ into a content-keyed cache entry when the caller set no TW_SIM_DIR
        (and not a --root scratch tree), so landings mid-run neither recompile nor break steps in flight."""
        if os.environ.get("TW_SIM_DIR") or self.scratch or self.frozen_sim is not None:
            return
        try:
            top, sim = simbin_mod().freeze_sim(self.root)
        except OSError as x:
            raise RunFault(f"could not freeze sim/ for the run: {x}")
        if top is not None:
            self.frozen_sim = top
            print(f"  sim/ is frozen at {sim}", flush=True)

    def drop_frozen_sim(self):
        """At a batch's end: release this run's lease on the cached frozen sim/."""
        top, self.frozen_sim, self.everyday = self.frozen_sim, None, None
        simbin_mod().drop_frozen_sim(top)

    def check_sim(self):
        """The TW_SIM_DIR (or frozen) copy's `data` and `app` junctions beside it, which the joint solve reads
        (T-616): missing, they fail every row, so the run stops instead (T-764)."""
        sim = self.sim_dir()
        if not sim:
            return
        bad = []
        if not (sim / "Cargo.toml").exists():
            bad.append(f"{sim / 'Cargo.toml'} missing")
        for rel, want in (("data/packs", self.packs), ("app/src/game/registry.json", self.reg_path)):
            p = sim.parent / rel
            top, target = sim.parent / rel.split("/")[0], want.parents[len(rel.split("/")) - 2]
            if not p.exists() and not os.path.lexists(top) and os.name == "nt" and (sim / "Cargo.toml").exists():
                # junctions in a scratch folder have vanished mid-run twice, cause unknown (T-613, T-779):
                # put the same junction back and say so rather than stop a long run
                subprocess.run(["cmd", "/c", "mklink", "/J", str(top), str(target)], capture_output=True)
                print(f"  sim copy: junction {top} was missing, made again to {target}", flush=True)
                self.problem(f"junction {top} made again at {datetime.datetime.now().isoformat(timespec='seconds')}", note=True)
            if not p.exists():
                bad.append(f"{p} missing")
            elif not os.path.samefile(p, want):
                bad.append(f"{p} is not {want}")
        if bad:
            raise RunFault("the TW_SIM_DIR copy cannot see this tree's packs: " + "; ".join(bad) +
                           " (junctions: docs/world-run.md, Running the pipeline)")

    def build_everyday(self):
        """Build the gate's rates program from this run's frozen sources."""
        sim = self.sim_dir() or (self.root / "sim")
        log = self.logs / "trip_bands.log"
        try:
            exe, _ = simbin_mod().build(self.root, "trip_bands", sim=sim, target=self.sim_target(), jobs=self.jobs, log=log)
        except (OSError, subprocess.CalledProcessError):
            err = step_compile_error(log)
            if err:
                raise RunFault(f"sim/ did not compile ({err}; see {log})")
            print(f"  the gate's rates program did not build ({log}); each gate builds it", flush=True)
            return None
        print(f"  the gate's rates program ready ({log})", flush=True)
        return exe

    def country_inputs(self, rows):
        """T-1979: the national figures every planned row's build reads (pipeline/netget.py), fetched
        once for the run's countries before any build: 9 builds asking the World Bank at once had it
        reset them (Australia, 8 rows rebuilt). A failure only says so; each build asks again, with
        retries."""
        isos = sorted({r["iso2"] for r in rows if r.get("iso2") and self.needs_build(r)})
        if not isos:
            return
        ok, secs, tail = self.step("netget", isos, self.logs / "country-inputs.log", threads=1, quiet=True)
        print(f"  country inputs for {' '.join(isos)}: {'ok' if ok else 'not all fetched, the builds ask again'} {secs:.0f} s", flush=True)
        if not ok:
            self.problem(f"country inputs not all fetched: {str(tail)[-300:]}", note=True)

    def on_ctrl_c(self, *_):
        if not self.stopping:
            print("\nctrl-c: stopping once the city under way is done (the steps keep running)", flush=True)
        self.report["stopped_by"] = "ctrl-c"
        self.stopping = True

    def rec(self, cid, **kv):
        self.report["rows"].setdefault(cid, {}).update(kv)

    def prepare(self, rows):
        from plan_config import MODULE_OUTLINES
        self.prepared = time.time()
        todo = [r for r in rows if self.needs_build(r)]
        if not todo:
            return
        for r in todo:
            self.clear_row_caches(r["id"])
        extracts = sorted({e for r in todo for e in r["extracts"]})
        admin = {e for r in todo if r.get("module") not in MODULE_OUTLINES for e in r["extracts"]}
        with contextlib.ExitStack() as locks:
            for e in extracts:
                locks.enter_context(self.held("extract-" + e.replace("/", "_"), "prepare", root=REAL))
            before = {e: set(self.caches(e)) for e in extracts}
            try:
                failed = self.downloads(extracts, admin)
                for e in extracts:
                    if self.stop_asked():
                        return
                    if e in failed:
                        continue
                    ok, _, tail = self.step("@read_extract", [e] + (["--admin"] if e in admin else []),
                                            self.logs / "prepare.read.log", threads=min(self.jobs, 2))
                    if not ok:
                        failed[e] = tail
            finally:
                self.made({e: sorted(set(self.caches(e)) - before[e]) for e in extracts})
            if self.stop_asked():
                return
            if failed:
                for r in todo:
                    bad = next((e for e in r["extracts"] if e in failed), None)
                    if bad:
                        self.fail_row(r["id"], "extract", f"extract {bad}: {str(failed[bad])[-300:]}")
                raise RunFault("cannot settle borders without " + ", ".join(failed))
            active = [r["id"] for r in todo]
            # Skipped parked packs have no registry entry and never reach the build queue.
            fixed = sorted(i for i in (set(self.places) | {r["id"] for r in rows}) - set(active)
                           if (self.packs / f"{i}.boundary.geojson").exists())
            spec = self.logs / "borders.json"
            spec.parent.mkdir(parents=True, exist_ok=True)
            spec.write_text(json.dumps([active, fixed]), encoding="utf-8")
            ok, _, moves = self.step("@borders", [str(spec)], self.logs / "borders.log",
                                     limit=STEP_LIMIT_S["build_city"] * len(active))
            if not ok:
                raise RunFault(f"settling borders failed: {moves}")
            if moves:
                self.record_moves(moves)
        self.report["prepare_seconds"] = round(time.time() - self.prepared)

    def record_moves(self, moves, clear=False):
        with self.held("plan", "border moves"):
            doc = self.plan_doc()
            for r in build_rows(doc):
                relevant = [m for m in moves if r["id"] in (m["from"], m["to"])]
                if not relevant:
                    continue
                rec = r.setdefault("run", {})
                old = rec.get("moves", [])
                keep = [m for m in old if m not in relevant]
                if not clear:
                    keep.extend(relevant)
                if keep:
                    rec["moves"] = keep
                else:
                    rec.pop("moves", None)
            shared().write_atomic(self.plan_path, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")

    def run_regions(self, regs):
        """The last gate chunk can overlap the next region's builds."""
        n = len(regs)
        may_build = [threading.Event() for _ in range(n + 1)]
        may_build[0].set()
        out, errors, threads = [[] for _ in regs], [None] * n, []

        def go(i):
            try:
                out[i] = self.region(i + 1, regs[i], may_build[i + 1])
            except BaseException as x:  # noqa: BLE001 (raised again in the main thread)
                errors[i] = x
                self.stopping = True
            finally:
                may_build[i + 1].set()

        for i in range(n):
            while not self.wait_or_stop(may_build[i]):
                pass
            if self.stop_asked():
                break
            t = threading.Thread(target=go, args=(i,), name=f"region{i + 1}", daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            while t.is_alive():
                t.join(1)  # a join with a timeout lets ctrl-c reach the main thread
        for x in errors:
            if x is not None:
                raise x
        return [i for o in out for i in o]

    def wait_or_stop(self, ev, secs=2.0):
        """Wait for an event a while; True once it is set or the run is stopping."""
        return ev.wait(secs) or self.stop_asked()

    def region(self, k, reg, next_build):
        """One region, holding its extracts (T-786: another run sharing one waits, and a run's end deletes none
        another holds; data/raw is this tree's in a scratch run too)."""
        with contextlib.ExitStack() as st:
            for e in sorted({e for r in reg if self.needs_build(r) for e in r["extracts"]}):
                st.enter_context(self.held("extract-" + e.replace("/", "_"), f"region {k}", root=REAL))
            return self.region_held(k, reg, next_build)

    def region_held(self, k, reg, next_build):
        ids = [r["id"] for r in reg]
        exs = sorted({e for r in reg for e in r["extracts"]})
        rr = {"n": k, "extracts": exs, "rows": ids, "seconds": {}}
        self.report["regions"].append(rr)
        print(f"region {k}: {' '.join(ids)} ({', '.join(exs)})", flush=True)
        # a row registered with no ship verdict (a run that died mid-gate, or a gated row whose pack changed since) is
        # taken out first; a gated row never reaches a region (run_rows)
        stale = [i for i in ids if i in {c["id"] for c in self.registry()["cities"]}]
        if stale:
            print(f"  unregistering {stale}: not shipped", flush=True)
            with self.held("packs", "unregister stale packs"):
                self.unregister(stale)
        already = [r["id"] for r in reg if not self.needs_build(r)]
        todo = [r for r in reg if r["id"] not in already]
        built, done, kick = list(already), threading.Event(), threading.Event()
        gater = None
        if not self.stop_asked():
            gater = ThreadPoolExecutor(1, thread_name_prefix=f"gate{k}")
            gating = gater.submit(self.gate_chunks, k, ids, built, done, kick, rr)
        try:
            if todo and not self.stop_asked():
                t = time.time()

                def build(r):
                    with self.slots_held(1):
                        ok = self.build_row(r)
                    if ok:
                        with self.lock:
                            built.append(r["id"])
                        kick.set()
                with ThreadPoolExecutor(self.jobs) as pool:
                    list(pool.map(build, todo))
                rr["seconds"]["builds"] = round(time.time() - t)
        finally:
            done.set()
            kick.set()
            next_build.set()
            t = time.time()
            shipped = gating.result() if gater else []
            if gater:
                gater.shutdown()
                rr["seconds"]["gate_after_builds"] = round(time.time() - t)
        if self.stop_asked():
            print("  stopped: the region's built rows not gated yet are gated by the next run", flush=True)
        return shipped

    def gate_chunks(self, k, ids, built, done, kick, rr):
        """T-1978, T-5932: gate the region's built rows in chunks of at most GATE_CHUNK (plan order),
        both while later rows build and after builds end. Returns the rows that ship."""
        try:
            return self._gate_chunks(k, ids, built, done, kick, rr)
        except BaseException as x:
            self.stopping = True  # a run fault: the builds under way finish, no new one starts
            # Other regions can spend hours finishing reads before the run reports its end.
            self.tell(f"region {k} gate fault: {run_report.clip(x)} | logs {self.logs}")
            raise

    def _gate_chunks(self, k, ids, built, done, kick, rr):
        gated, shipped, n = set(), [], 0
        rr["seconds"]["gate"] = 0
        while True:
            finished = done.is_set()
            with self.lock:
                ready = [i for i in ids if i in built and i not in gated]
            if self.stop_asked() or (finished and not ready):
                return shipped
            if ready and (finished or len(ready) >= GATE_CHUNK):
                chunk = ready[:GATE_CHUNK]
                n += 1
                L = self.logs / (f"region{k}" if n == 1 else f"region{k}.{n}")
                t = time.time()
                with self.gate_turn, self.slots_held(GATE_SLOTS, first=True):
                    print(f"  region {k} gate{'' if n == 1 else ' ' + str(n)}: {len(chunk)} rows{'' if finished else ' (builds go on)'}", flush=True)
                    shipped += self.gate(chunk, L)
                gated |= set(chunk)
                rr["seconds"]["gate"] += round(time.time() - t)
                rr["gate_chunks"] = n
                continue
            kick.wait(5)
            kick.clear()

    @contextlib.contextmanager
    def slots_held(self, n, first=False):
        """n of the run's build slots (fewer when the run has fewer), held for the block; `first`
        (a gate chunk, a read ahead) goes before builds waiting for one."""
        n = self.slots.take(n, first)
        try:
            yield
        finally:
            self.slots.give(n)

    @staticmethod
    def caches(e):
        stem = str(OSM / e.replace("/", "_"))
        return [c for c in osm_sweep.CACHES if Path(stem + c).exists()]

    def made(self, add=None, drop=()):
        """The OSM caches runs have made and not yet deleted, by extract (those already on disk
        before a run stay when it cleans up)."""
        p = REAL / "data/work/world_run/made.json"  # this tree's, as the caches are (data/raw is shared)
        with self.held("made", "made.json", root=REAL):
            made = shared().read_json(p) if p.exists() else {}
            for e, cs in (add or {}).items():
                made[e] = sorted(set(made.get(e, [])) | set(cs))
            for e in drop:
                made.pop(e, None)
            made = {e: cs for e, cs in made.items() if cs}
            p.parent.mkdir(parents=True, exist_ok=True)
            shared().write_atomic(p, json.dumps(made, indent=1))
        return made

    def status(self, cid):
        return next(r["status"] for r in self.rows() if r["id"] == cid)

    def built_ok(self, cid):
        return gate_record.built_ok(self.packs, cid)

    def needs_build(self, r):
        return gate_record.needs_build(r, self.packs)

    def downloads(self, exs, admin):
        """Each extract whose caches are not all on disk, unless its .osm.pbf is: four tries."""
        failed = {}
        for e in exs:
            if self.stop_asked():
                break
            stem = str(OSM / e.replace("/", "_"))
            need = osm_sweep.CACHES + ((".admin.fgb",) if e in admin else ())
            if all(Path(stem + c).exists() for c in need) or Path(stem + ".osm.pbf").exists():
                continue
            path = Path(stem + ".osm.pbf")
            for attempt in range(4):
                t = time.time()
                try:
                    url = geofabrik.url(e)
                    with requests.get(url, headers=UA, timeout=600, stream=True) as r:
                        r.raise_for_status()
                        with open(str(path) + ".part", "wb") as f:
                            for chunk in r.iter_content(1 << 20):
                                f.write(chunk)
                    os.replace(str(path) + ".part", path)
                    print(f"    downloaded {e}: {path.stat().st_size / 1e6:.0f} MB in {time.time() - t:.0f} s", flush=True)
                    break
                except (requests.RequestException, OSError, RuntimeError) as x:
                    print(f"    download {e} try {attempt + 1}: {type(x).__name__} {x}", flush=True)
                    if attempt == 3:
                        failed[e] = f"download failed: {type(x).__name__} {x}"
                    else:
                        time.sleep(30 * 2 ** attempt)
        return failed

    def build_row(self, r):
        cid = r["id"]
        if self.stop_asked():
            return
        print(f"  {cid} {r['name']}: building", flush=True)
        self.set_row(cid, "planned", run_batch=self.batch, reason=None, failed=None, steps=None, gate=None, gated=None,
                     gate_sha=None, built_sha=None, built_on=None, parked=None, ran_on=None, again=self.o.get("retry_unchanged"))
        L = self.logs / cid
        steps, t0 = {}, time.time()
        ex = ",".join(r["extracts"])
        cmds = {"build": ("build_city", [cid]), "stations": ("pack_gate", ["stations", cid, "--extracts", ex]),
                "places": ("places", [cid]),
                "routes": ("routes", [cid, "--extracts", ex, "--workers", "1", "--keep-pbf"]),
                "merge": ("merge_cells", [cid]), "everyday": ("everyday_rates", [cid])}
        for s in BUILD_STEPS:
            mod, args = cmds[s]
            big = r.get("people", 0) > BIG_PEOPLE
            log_path = f"{L}.{s}.log"
            secs = 0
            for wait in (0, 60):  # once more: most failures here are a download or a server's timeout
                time.sleep(wait)
                ok, took, tail = self.step(mod, args, log_path, threads=1, big=big)
                secs += took
                err = None if ok else step_compile_error(log_path, tail)
                if err:
                    self.stopping = True
                    raise RunFault(f"{cid} {s}: sim/ did not compile ({err}; see {log_path})")
                if ok or str(tail).startswith("stopped after"):
                    break
            steps[s] = secs
            if not ok:
                self.set_row(cid, steps=steps)
                self.fail_row(cid, f"build:{s}", f"{s} failed: {str(tail)[-400:]}")
                return
        old = self.reused_caches(cid, self.prepared)
        if old:
            self.set_row(cid, steps=steps)
            self.fail_row(cid, "build:caches", f"built on caches older than its build, an earlier row's of its id: {', '.join(old)[:300]}")
            return
        self.set_row(cid, "built", failed=None, steps=steps, built=datetime.datetime.now().isoformat(timespec="seconds"), **gate_record.built_record(self.packs, r))
        with self.lock:
            self.streak = (None, 0)
        self.rec(cid, name=r["name"], build_s=round(time.time() - t0), steps=steps)
        print(f"  {cid}: built in {time.time() - t0:.0f} s", flush=True)
        return True

    def row_caches(self, cid):
        return row_caches.existing(cid, REAL, self.root)  # data/raw is the real tree's in a scratch run too

    def clear_row_caches(self, cid):
        """A planned row (new, or its units changed since it was last built) is built from scratch: an
        earlier row with its id, or its own old outline, left caches the build would read back (T-1743, T-891)."""
        gone = []
        for p in self.row_caches(cid):
            p.unlink()
            gone.append(p.name)
        if gone:
            print(f"  {cid}: cleared {len(gone)} old caches ({', '.join(gone)[:200]})", flush=True)

    def reused_caches(self, cid, t0):
        """The id's cache files older than this build's start: an earlier row's, which the build read back
        (T-2437: rows parked before their build skipped clear_row_caches and shipped with European OSM jobs)."""
        return sorted({p.name for p in self.row_caches(cid) if p.stat().st_mtime < t0 - 60})

    # T-2554: a build's hand-offs to its own later steps (build_city to the gravity, routes to the pack);
    # nothing reads them once the row ships, and every build writes them again
    HANDOFFS = ("{}.cells.bin", "{}.cells.json", "{}.walk_zone.u8", "{}.walk_zone.u8.part")

    def drop_handoffs(self, cid):
        for pat in self.HANDOFFS:
            (self.work / pat.format(cid)).unlink(missing_ok=True)

    STREAK = 3

    def _streak(self, cid, reason):
        # T-775: three rows in a row failing on one reason is a fault of the run, so the run stops. The row's id is
        # taken out; a failed step's log tail loses its numbers, while a gate's figures stay.
        key = reason.replace(cid, "<id>")
        if not key.startswith("gate:"):
            key = re.sub(r"\d+(\.\d+)?", "#", key)
        with self.lock:
            n = self.streak[1] + 1 if self.streak[0] == key else 1
            self.streak = (key, n)
        if n >= self.STREAK and not self.stopping:
            self.stopping = True
            msg = f"{n} rows in a row failed on one reason, so the run stops (T-775): {reason[:300]}"
            self.problem(msg)
            print(f"  {msg}", flush=True)

    def short_row(self, cid, word, reason):
        """Print a row's PARKED or FAILED line and, once per run,
        message the active orchestrator (T-6037)."""
        print(f"  {cid}: {word}: {reason[:300]}", flush=True)
        with self.lock:
            first = not self._short_told
            self._short_told = True
        if first:
            self.tell(f"first row short: {cid} {word}: {run_report.clip(reason)}")

    def fail_row(self, cid, stage, reason, streak=True):
        """Record a run-step failure on a row without changing its status (T-5930)."""
        rec = {"stage": stage, "reason": reason, "at": datetime.datetime.now().isoformat(timespec="seconds"),
               "ran_on": simbin_mod().ran_on(self.root, next(r for r in self.rows() if r["id"] == cid), code=self.code)}
        self.set_row(cid, failed=rec)
        self.rec(cid, failed=rec)
        self.short_row(cid, f"FAILED ({stage})", reason)
        if streak:
            self._streak(cid, reason)

    def park(self, cid, reason, gate=None, streak=True):
        """Park a row on its own gate or re-gate check FAIL only (T-5930); keeps its pack and built_sha (T-5931)."""
        row = next(r for r in self.rows() if r["id"] == cid)
        self.set_row(cid, "parked", reason=reason, failed=None, gate=gate, gate_sha=None,
                     parked=datetime.datetime.now().isoformat(timespec="seconds"),
                     ran_on=simbin_mod().ran_on(self.root, row, code=self.code),
                     **gate_record.built_record(self.packs, row, keep=True))
        self.rec(cid, result="parked", reason=reason)
        self.short_row(cid, "PARKED", reason)
        if streak:
            self._streak(cid, reason)

    # ---------------------------------------------------------------- gate

    def gate(self, ids, L):
        """Gate the region's built rows, each registered with its market pack; returns those that
        ship (registered), the rest parked and unregistered again. Gates of several runs overlap, but
        never a joint solve (T-786), which would change packs between the snapshot and the verdicts:
        the gate holds its own gate lock and backs off while a solve holds (or waits for) packs."""
        sl = shared()
        while True:
            with self.held(f"gate-{self.batch}", f"gate {L.name} {' '.join(ids)}"[:200]):
                if not sl.is_held("packs", self.root):
                    return self.gate_held(ids, L)
            with self.held("packs", "a gate waiting for a joint solve to end"):
                pass

    @contextlib.contextmanager
    def packs_window(self, what):
        with self.held("packs", what):
            freeze.wait_gates(self.root)
            ok, _, tail = self.step("fit_board", ["stamps", str(self.logs / "fit-before.json")] + self.fit_args,
                                    self.logs / "fit.log", threads=1)
            if not ok:
                raise RunFault(f"fit stamps failed: {str(tail)[-300:]}")
            yield

    def gate_held(self, ids, L):
        gd = L.parent / "gate"
        if not ids:
            return []
        self.check_sim()
        snap = L.parent / f"{L.name}.snapshot.json"
        ok, _, tail = self.step("pack_gate", ["snapshot", str(snap)], f"{L}.snapshot.log", threads=1)
        if not ok:
            raise RunFault(f"gate snapshot failed ({str(tail)[-300:]}); the rows stay built for the next run (see {L}.snapshot.log)")
        reg_log = f"{L}.register.log"
        ok, _, tail = self.step("register", ids + ["--market"], reg_log)
        if not ok:
            self.unregister(ids)
            err = step_compile_error(reg_log, tail)
            why = f"sim/ did not compile ({err})" if err else str(tail)[-300:]
            raise RunFault(f"register failed ({why}); the rows stay built for the next run (see {reg_log})")
        env = {"TW_TRIP_BANDS_EXE": str(self.everyday)} if self.everyday else {}
        # a region gate of 100+ rows can sit quiet longer than the default while others share the machine (T-1308)
        env["TW_QUIET_S"] = str(max(int(os.environ.get("TW_QUIET_S", QUIET_S)), 30 * len(ids)))
        args = ids + ["--since", str(snap), "--out", str(gd)] + (["--browser", "--sample", self.batch] if self.browser else [])
        rows = {r["id"]: r for r in self.rows()}
        for i in ids:
            log = self.logs / f"{i}.build.log"
            made = (rows.get(i, {}).get("run") or {}).get("run_batch")
            if not log.exists() and made:  # a row built by an earlier batch, gated by this one (T-725)
                log = self.logs.parent / made / f"{i}.build.log"
            args += ["--log", f"{i}={log}"]
            (gd / f"{i}.json").unlink(missing_ok=True)
        try:  # any fault before verdicts unregisters the whole chunk and stops Vite
            try:
                env.update({"BASE": self.start_vite(L), "WORKERS": "1"} if self.browser else {})
                # the chunk holds GATE_SLOTS of the run's slots while builds may go on (its rates program counts on them)
                ok, _, tail = self.step("pack_gate", args, f"{L}.gate.log", threads=min(GATE_SLOTS, self.jobs), env=env,
                                        abort=self.vite_error if self.browser else None)
                broken = self.vite_error() if self.browser else None
            finally:
                self.stop_vite()
            self.check_sim()
            if broken:
                raise RunFault(f"the gate's Vite: {broken}; the rows stay built for the next run (see {L}.vite.log)")
            results = {}
            for i in ids:
                with contextlib.suppress(OSError, ValueError):
                    res = json.loads((gd / f"{i}.json").read_text(encoding="utf-8"))
                    if isinstance(res, dict) and "verdict" in res and "checks" in res:
                        results[i] = res
            # T-2399: a browser check failing the same way on every row (3 or more) is the check or the app, not the rows
            if self.browser and (fault := browser_fault(results)):
                raise RunFault(f"{fault}; the rows stay built for the next run (see {L}.gate.log, and run checks/smoke.mjs)")
        except RunFault:
            self.unregister(ids)
            raise
        shipped = []
        for i, res in results.items():
            fails = [f"{c['name']} {c.get('value')} {c.get('detail') or ''}".strip() for c in res["checks"] if c["status"] == "FAIL"]
            warns = [f"{c['name']} {c.get('value')}" for c in res["checks"] if c["status"] == "WARN"]
            self.rec(i, warns=warns)
            if res["verdict"] == "ship":
                shipped.append(i)
                # T-5883: gated from here, whatever stops the run later; gated again only once its pack changes
                self.set_row(i, "gated", failed=None, reason=None, parked=None, ran_on=None, **gate_record.record(self.packs, i, res["gated"], warns))
                self.rec(i, result="gated")
                self.streak = (None, 0)
            else:
                self.park(i, "gate: " + "; ".join(fails)[:600], gate={"fail": fails, "warn": warns})
        if drop := [i for i in ids if i not in shipped]:
            self.unregister(drop)
        # a pack's own error is a FAIL in its result: no result means the gate itself died (T-773); verdicts written before it stand
        if none := [i for i in ids if i not in results]:
            raise RunFault(f"the gate {'crashed' if not ok else 'ended'} with no result for {' '.join(none)} "
                           f"({str(tail)[-300:]}); the rest stay built for the next run (see {L}.gate.log)")
        return shipped

    def gate_port(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            return sock.getsockname()[1]

    def check_port(self):
        # A competing server could answer the readiness poll after the temporary bind closes.
        port = self.gate_port()
        for host in ("127.0.0.1", "::1"):
            try:
                socket.create_connection((host, port), timeout=2).close()
            except OSError:
                continue
            raise RunFault(f"port {port} is already taken (another session's Vite?)")
        return port

    def start_vite(self, L):
        port = self.check_port()
        log = open(f"{L}.vite.log", "a", encoding="utf-8")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.vite_log = (log.name, os.path.getsize(log.name))  # appended to: an earlier gate's errors don't count
        # T-5885: the run's app copy with the zones' json as the registry lock's writers left it (freeze.GAME: the app
        # imports registry.json, which a Vite reads once); other json stays frozen with the code reading it
        app, game = self.freeze_app(), commits
        with self.held("registry", f"the game json for {Path(L).name}"):
            for src in (p for p in (self.root / game.GAME_DIR / g for g in game.freeze.GAME) if p.exists()):
                shutil.copyfile(src, app.parent / game.GAME_DIR / src.name)
        env = dict(os.environ, TW_APP_DIR=str(app))
        self.vite = subprocess.Popen(["node", str(REAL / "checks/dev-nowatch.mjs"), str(port)], cwd=str(MAPS),
                                     stdout=log, stderr=subprocess.STDOUT, creationflags=flags, env=env)
        base = f"http://localhost:{port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(base + "/", timeout=5)
                time.sleep(1)
                if self.vite.poll() is not None:  # something else answers: ours is gone
                    raise RunFault(f"Vite on {port} exited while the URL answers, so another server holds the port (see {L}.vite.log)")
                return base
            except RunFault:
                raise
            except Exception:
                if self.vite.poll() is not None:
                    raise RunFault(f"Vite on {port} did not start (see {L}.vite.log)")
                time.sleep(1)
        raise RunFault(f"Vite on {port} did not answer in 2 minutes")

    def freeze_app(self):
        """T-2298, T-5885: the app/ copy every gate serves (simbin.freeze_app), made once at the run's start: no landing changes it."""
        if self.frozen is None:
            shared().wait_app(REAL)
            try:
                self.frozen = simbin_mod().freeze_app(self.root)
            except OSError as x:
                raise RunFault(f"the gate's app copy: {x}")
            print(f"    the gate's app/ is frozen at {self.frozen / 'app'}", flush=True)
        return self.frozen / "app"

    def drop_frozen(self):
        top, self.frozen = self.frozen, None
        simbin_mod().drop_linked(top)

    def vite_error(self):
        """The first import the gate's Vite could not resolve, or None: the page would only time out (T-5625)."""
        path, start = self.vite_log
        m = re.search(r"Failed to resolve import [^\r\n\x1b]*", Path(path).read_bytes()[start:].decode("utf-8", "replace"))
        return m[0] if m else None

    def stop_vite(self):
        """The runner's own Vite only: its PID and its children."""
        if self.vite and self.vite.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.vite.pid), "/T", "/F"], capture_output=True)
            else:
                self.vite.terminate()
            self.vite.wait(timeout=30)
        self.vite = None

    # ---------------------------------------------------------------- joint gravity and the market

    def groups(self, ids, log):
        """The solve units holding `ids` (@groups); a failure is a run fault."""
        if self.stop_asked():
            return []
        ok, _, out = self.step("@groups", ids, log, threads=1)
        if not ok or not isinstance(out, list):
            raise RunFault(f"joint gravity groups failed for {' '.join(ids)}: {str(out)[-300:]}")
        return out

    def solve_places(self, gated, L):
        live = self.registry()
        status = {r["id"]: r["status"] for r in self.rows()}
        ready = set(gated) | {c["id"] for c in live["cities"] if status.get(c["id"], "shipped") == "shipped"}
        missing = self.places.keys() - ready
        blocked = set(missing)
        if missing:
            # Parking unregisters a pack. Include its outline only to find the unit it blocks.
            absent = [dict(id=i, country=self.places[i].get("iso2") or self.places[i].get("country"))
                      for i in missing - {c["id"] for c in live["cities"]}]
            known = [c for c in absent if (self.packs / f"{c['id']}.boundary.geojson").exists()]
            augmented = {"cities": live["cities"] + known}
            keys = intercity.solve_key({"cities": live["cities"] + absent}, self.root)
            uncertain = {keys[c["id"]] for c in absent if c not in known}
            blocked.update(i for i, key in keys.items() if key in uncertain)
            for u in intercity.solve_units(augmented, self.root, only=missing):
                blocked.update(u["members"])
            self.problem(f"not ready: {' '.join(sorted(missing))}; unsolved: {' '.join(sorted(blocked))}")
        ship = set(gated) - blocked
        changed = set()
        for u in self.groups(list(self.places), f"{L}.groups.log"):
            if self.stop_asked():
                return
            members = set(u["members"])
            if members & blocked:
                ship -= members
                continue
            new = [i for i in u["members"] if i in gated]
            if not self.solve(self.live_unit(u), new, L):
                ship -= members
                continue
            changed.update(members | set(u.get("fixed", [])))
        if not self.stop_asked():
            changed.update(ship)
            ids = [c["id"] for c in self.registry()["cities"] if c["id"] in changed]
            self.publish(ids, [i for i in gated if i in ship], L)

    def publish(self, ids, shipped, L):
        if not self.market_step(ids, L) or self.stop_asked():
            return
        for i in shipped:
            missing = [x for x in VITE_FILES if not (self.packs / f"{i}{x}").exists()]
            if missing:
                self.unregister([i])
                self.set_row(i, "built", gated=None, gate_sha=None)
                self.fail_row(i, "join", f"files a production build copies are missing: {', '.join(missing)}", streak=False)
                continue
            self.set_row(i, "shipped", failed=None, shipped=datetime.datetime.now().isoformat(timespec="seconds"))
            self.rec(i, result="shipped")
            self.drop_handoffs(i)
            print(f"  {i}: SHIPPED", flush=True)
        # Rebuilt rows need their realm before outlines are split into per-realm files.
        for name, args, tag, what in (("realms", [], "realms", "realms"),
                                      ("zone_outlines", ["--jobs", str(self.jobs)], "outlines", "coarse zone outlines"),
                                      ("zone_aliases", [], "aliases", "zone search aliases"),
                                      ("place_index", [], "placeindex", "place name index")):
            try:
                ok, _, tail = self.step(name, args, f"{L}.{tag}.log")
            except Exception as e:
                ok, tail = False, e
            if not ok:
                self.problem(f"{what} not rebuilt (again: world_run.py step {' '.join([name, *args])}): {str(tail)[-300:]}")

    def market_step(self, ids, L):
        """The solve's market and trips step for `ids` (registry order). Its limit grows with the registry,
        since the local trips run over every registered zone whatever the ids (T-2627: 3,545 zones took 26
        minutes on a busy machine); a hung step is still told by QUIET_S's stack dump."""
        zones = len(self.registry()["cities"])
        limit = MARKET_BASE_S + MARKET_S_PER_ZONE * zones
        mlog = f"{L}.market.log"
        if ids:
            ok, _, tail = self.step("register", ids + ["--market", "--trips"], mlog, limit=limit)
        else:
            ok, _, tail = self.step("market_zones", ["--rows"], mlog, limit=limit)
        if not ok:
            err = step_compile_error(mlog, tail)
            if err:
                raise RunFault(f"market step: sim/ did not compile ({err}; see {mlog})")
            # the packs are registered and gated; a market failure leaves them so and says it
            self.problem(f"market step failed: {str(tail)[-300:]}")
            return ok
        self.drives(ids, L)
        return ok

    def drives(self, ids, L):
        """T-2054: the routed drives (market_drives.py) for the places the market step added or moved, over the market
        rows it wrote. Each place's searches are cached, so a solve routes its new places and their partners within
        ZONE_MAX_KM only. A failure leaves the old table, where a missing place takes the drive rule, so it parks
        nothing and does not stop the freeze."""
        places = len(ids or self.registry()["cities"])
        limit = DRIVES_BASE_S + DRIVES_S_PER_PLACE * places
        ok, _, tail = self.step("market_drives", ["build", "--jobs", str(self.jobs)], f"{L}.drives.log", threads=1, limit=limit)
        if not ok:
            self.problem(
                f"routed drives not rebuilt, so the new zones take the drive rule (again: world_run.py step market_drives build): {str(tail)[-300:]}")
        # T-4199: the market's corridor file for the rows and drives now (a stale one only makes loads slower). It loads the
        # tree's demand WASM: a rebuild under way is waited for here, outside the step's time limit.
        if not self.scratch:
            shared().wait_app(REAL)
        ok, _, tail = self.step("@corridors", [], f"{L}.corridors.log", threads=1, limit=600)
        if not ok:
            self.problem(
                f"MARKET CORRIDOR FILE NOT MADE (a stale fareBits.json, no drives or a script failure): browsers would refuse it, so loads work the corridors out at the old speed, "
                f"and cities' trips to other places (interTrips) stay the old ones; "
                f"fix it before a publish (again: world_run.py step @corridors, then step zones --inter): {str(tail)[-300:]}")
            print("PROBLEM: market corridor file not made; see the report's problems", flush=True)
            return
        # T-3077: read from the file just made, so without one the registry keeps its old figures
        ok, _, tail = self.step("zones", ["--inter"], f"{L}.inter.log", threads=1)
        if not ok:
            self.problem(f"cities' trips to other places not worked out again, so the map shows the old ones (again: world_run.py step zones --inter): {str(tail)[-300:]}")

    def commit_outputs(self, sync_only=False):
        """T-4760, T-5896: commit pipeline files and sync master's game json from the newest freeze (run_commit.py)."""
        if self.scratch:
            return
        fn = commits.sync if sync_only else commits.commit
        what, problem = fn(self.root, self.batch)
        if problem and problem not in self.report.get("problems", []):
            self.problem(problem)
            print(f"PROBLEM: {problem}", flush=True)
        elif "merge window" in what or "skipped " in what:
            self.problem(f"run commit note: {what}", note=True)

    def freeze(self):
        """Freeze a completed solve when no other run is live, then sync master's game json from the freeze."""
        if self.stop_asked():
            return
        if any(p.startswith("market step failed") for p in self.report.get("problems", [])):
            print("  not frozen for publishing: the market step failed", flush=True)
            return
        from zone_borders import verify_moves
        complete = []
        rows = self.rows()
        if any(r.get("run", {}).get("moves") for r in rows):
            complete, faults = verify_moves(rows, self.registry(), self.packs)
            if faults:
                return self.problem("not frozen: rebuild " + ", ".join(faults))
        args = ["settle", "--before", str(self.logs / "fit-before.json")] + self.fit_args
        ok, _, res = self.step("fit_board", args, self.logs / "fit.log")
        if self.stop_asked():
            return
        if not ok or not isinstance(res, dict) or "fit_held_job" not in res:
            return self.problem(f"fit settle failed: {str(res)[-300:]}")
        if held := res["fit_held_job"]:
            self.report["fit_held"] = sorted(set(self.report.get("fit_held", [])) | set(held))
            print(run_report.fit_line(held), flush=True)
        if others := [b for b in freeze.live_runs(self.root) if b != f"batch-{self.batch}"]:
            print(f"  not frozen for publishing: {' '.join(others)} live", flush=True)
            return
        # Other countries' stale measures (a market change outside any run) are refreshed under the fit board's
        # limit, so the freeze step's own limit holds however many there are.
        ok, _, res = self.step("fit_board", ["refresh"], self.logs / "fit-refresh.log")
        if self.stop_asked():
            return
        if not ok:
            return self.problem(f"fit refresh failed, so not frozen: {str(res)[-300:]}")
        ok, _, res = self.step("freeze", ["--label", self.batch, "--locked"], self.logs / "freeze.log")
        if self.stop_asked():
            return
        if not ok:
            return self.problem(f"freeze failed: {str(res)[-300:]}")
        if complete:
            self.record_moves(complete, clear=True)
        for note in freeze.run_notes(res):
            self.problem(note, note=True)
        self.commit_outputs(sync_only=True)

    def live_unit(self, u):
        """T-997: the unit with its fixed list cut to the packs registered now. The lists are made
        before the first solve, and a unit that parked since has unregistered its packs, which
        joint_gravity refuses as fixed."""
        live = {c["id"] for c in self.registry()["cities"]}
        fixed = [i for i in u.get("fixed", []) if i in live]
        if len(fixed) != len(u.get("fixed", [])):
            left = [i for i in u["fixed"] if i not in live]
            print(f"  joint group {u['name']}: fixed without {' '.join(left)} (parked, no longer registered)", flush=True)
        return {**u, "fixed": fixed}

    def solve(self, u, new, L):
        """Only a complete unit that passes its re-gate can go live."""
        g, fixed, name = u["members"], u.get("fixed", []), u["name"]
        if not self.places.keys() & set(g):
            raise RunFault(f"joint group {name} has no named place")
        u = dict(u, job=self.job)
        if solve_stage.done(self.root, u):
            print(f"  joint group {name}: solved before with these packs ({solve_stage.path(self.root, name)}), not again", flush=True)
            return True
        tag = f"{L}.group-{name}"
        print(f"  joint group {name}: {' '.join(g)} (new: {' '.join(new)})"
              f"{'; fixed: ' + ' '.join(fixed) if fixed else ''}", flush=True)
        self.check_sim()
        # every step runs in the stage, which has no sim/ or cargo target of its own
        env = {"TW_RUN_ROOT": str(solve_stage.tree(self.root, name)), "TW_SIM_DIR": str(self.sim_dir() or self.root / "sim"),
               "TW_CARGO_TARGET_DIR": self.sim_target(),
               "TW_QUIET_S": str(max(int(os.environ.get("TW_QUIET_S", QUIET_S)), 30 * len(g))), **({"TW_TRIP_BANDS_EXE": str(self.everyday)} if self.everyday else {})}
        state = solve_stage.kept(self.root, u)
        if state:
            print(f"  joint group {name}: {state} in its stage before ({solve_stage.path(self.root, name)}), not solved again", flush=True)
        else:
            self.solve_staged(u, new, tag, env)
        if state != "passed" and (bad := self.regate(u, new, tag, env)):
            return self.solve_failed(u, new, tag, bad)
        try:
            n = solve_stage.swap(self.root, u)
        except OSError as x:
            if state and isinstance(x, solve_stage.Conflict):  # a kept stage older than a live change: it is dropped, so solve afresh
                print(f"  joint group {name}: its kept stage is out of date ({x}); solved again", flush=True)
                return self.solve(u, new, L)
            raise RunFault(f"joint group {name}: its passed solve did not all go live ({x}); the next run finishes or redoes it")
        print(f"  joint group {name}: passed, {n} files live", flush=True)
        for i in set(g) & {r["id"] for r in self.rows() if r["status"] == "gated"}:  # the re-gate is their verdict now: a fault later leaves them gated as solved
            self.set_row(i, gate_sha=pack_sha(self.packs, i))
        return True

    def solve_staged(self, u, new, tag, env):
        """`u`'s stage made, its snapshot and pre-solve rates taken and the solve run in it, recorded "solved"; a fault drops it."""
        g, fixed, name = u["members"], u.get("fixed", []), u["name"]
        try:
            solve_stage.make(self.root, u)
        except OSError as x:
            raise RunFault(f"joint group {name}: its stage was not made ({x}); the live packs are untouched")
        # the re-gate's baseline: the packs just before this solve, and the rates (a member already outside them is not its doing, T-3682)
        from job_density import needs_jobs
        packs = solve_stage.tree(self.root, name) / "data/packs"
        res9 = solve_stage.tree(self.root, name) / built_dirs.RES9
        back = [i for i in g if (res9 / f"{i}.json").exists()]

        def run(what, mod, args, **kw):
            solo = mod == "intercity"  # nothing else runs during the solve: each step takes every core, and a big unit's solve the long limit
            ok, _, tail = self.step(mod, args, f"{tag}.log", threads=1 if what == "snapshot" else None, env=env, big=solo and len(g) > 100, **kw)
            if not ok:
                solve_stage.drop(self.root, [], name=name)
                self.check_sim()  # intercity builds from the sim copy
                why = (f"{what} failed because sim/ did not compile ({err})" if (err := step_compile_error(f"{tag}.log", tail)) else
                       staged_failure(what, tail))
                raise RunFault(f"joint group {name}: {why}; the live packs are untouched and its new packs ({' '.join(new)}) stay registered for the next run (see {tag}.log)")
            return tail
        work_from_home.put_at_share(run, g, back)  # T-6307, before the snapshot
        if self.everyday:
            run("pre-solve rates", "pack_gate", ["rates", ",".join(g), "--to", str(solve_stage.rates_before(self.root, name))])
        update = [i for i in g if needs_jobs(shared_lock.read_json(packs / f"{i}.json"))]
        if update:
            fine = [i for i in update if i in back]
            if fine:
                run("merge_cells", "merge_cells", [*fine, "--undo"])
            run("jobs", "tier0", [*update, "--jobs"], share_packs=len(update))
            if fine:
                run("merge_cells", "merge_cells", [*fine, "--unsolved"])
        run("snapshot", "pack_gate", ["snapshot", str(solve_stage.snapshot(self.root, name))])
        if back:
            run("merge_cells", "merge_cells", [*back, "--undo"])
        run("intercity", "intercity", ["--solve", ",".join(g), "--name", name] + (["--fixed", ",".join(fixed)] if fixed else []))
        if back:
            run("merge_cells", "merge_cells", back)
        solve_stage.mark(self.root, name, "solved")

    def regate(self, u, new, tag, env):
        """The re-gate of `u`'s solved stage (`env` runs in it): {member: its FAILs} for the members that did not
        pass. No result for a member is a run fault, which keeps the stage solved for the next run."""
        g, name, gd = u["members"], u["name"], Path(f"{tag}-gate")
        for i in g:
            (gd / f"{i}.json").unlink(missing_ok=True)
        # T-930: only what the solve writes; the rest was gated with each member's own build
        # the rates read the everyday_kept_* arrays the solve just wrote (T-3682); with no built test they SKIP
        ok, _, tail = self.step("pack_gate", g + ["--joint", "--since", str(solve_stage.snapshot(self.root, name)), "--out", str(gd),
                                                  "--rates-before", str(solve_stage.rates_before(self.root, name))],
                                f"{tag}.gate.log", env=env)
        self.check_sim()
        none = [i for i in g if not (gd / f"{i}.json").exists()]
        if none:
            why = staged_failure("the re-gate", tail, "crashed" if not ok else "ended")
            raise RunFault(f"joint group {name}: {why}; no result for "
                           f"{' '.join(none)}; the live packs are untouched, the solve is kept for "
                           f"the next run and its new packs ({' '.join(new)}) stay registered (see {tag}.gate.log)")
        res = {i: json.loads((gd / f"{i}.json").read_text(encoding="utf-8")) for i in g}
        bad = {i: ", ".join(f"{c['name']} {c.get('value')}" for c in r["checks"] if c["status"] == "FAIL")
               for i, r in res.items() if r["verdict"] != "ship"}
        if not bad:
            solve_stage.mark(self.root, name, "passed")
        return bad

    def solve_failed(self, u, new, tag, bad):
        """Keep the whole unit out of publication. Only failing new members park."""
        g, name = u["members"], u["name"]
        solve_stage.drop(self.root, [], name=name)
        fail = "after the joint solve " + "; ".join(f"{i}: {v}" for i, v in bad.items())
        if not new:  # a solve of shipped packs again: nothing to park, so say it
            self.problem(f"joint group {name} ({' '.join(g)}) solved again and not kept: {fail[:300]}")
            return False
        if not (set(bad) <= set(new)):  # an older member failed: never park new rows or halt the queue for it (T-5930)
            self.problem(f"joint group {name} ({' '.join(g)}): older member(s) failed re-gate ({fail[:300]}); not kept, "
                         f"{' '.join(new)} left gated (see {tag}.gate.log)")
            return False
        parked = [i for i in new if i in bad]
        self.unregister(parked)
        for i in parked:
            self.park(i, f"joint group {g[0]} ({' '.join(g)}): after the joint solve: {bad[i]}"[:600])
        return False

    # ---------------------------------------------------------------- clean up and report

    def clean_finished(self, asked):
        """T-5888: at the end, the .osm.pbf files and the OSM caches runs made (those there before stay, and the small
        .admin.fgb) of each extract no row asked of this run may still build from (osm_sweep.finished): a run
        stopped or faulted keeps them for the next, as does an extract a run holds, a live run's row or a queued job
        uses, and in a scratch tree one any row of the real plan uses (data/raw is the real tree's). Each is judged
        again holding its extract lock, so no run starts reading it while it goes."""
        real = {e for r in shared().read_json(REAL / "pipeline/world_plan.json")["metros"] for e in r.get("extracts", [])} if self.scratch else set()
        gone = []

        def finished():
            now = {r["id"]: r for r in self.rows()}
            done = osm_sweep.finished([now[i] for i in asked if i in now], list(now.values()), osm_sweep.main_tree(REAL), self.packs, self.claimed)
            return [e for e in done if e not in real]

        def delete(e):
            gone.extend(osm_sweep.remove(OSM, [e], self.made()))
            self.made(drop=[e])
        osm_sweep.take(finished, delete, REAL, f"world_run {self.batch}: clean up")
        if gone:
            print(f"  downloads of the run's finished extracts deleted: {', '.join(gone)}", flush=True)

    def write_report(self, t0):
        """The batch's end: its time since t0, the run commit, then report.txt and report.json."""
        self.report.update(seconds=round(time.time() - t0), stopped=self.stop_asked())
        if not self.report.get("stopped_by"):
            self.commit_outputs()
        text = run_report.text(self.report, {r["id"]: r for r in self.rows()}, self.jobs)
        print("\n" + text, flush=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        (self.logs / "report.txt").write_text(text + "\n", encoding="utf-8")
        (self.logs / "report.json").write_text(json.dumps(self.report, indent=1, ensure_ascii=False), encoding="utf-8")


def status(root):
    run_report.status(root, REAL)


def run_cli(opts):
    r, code, err = Run(opts), 0, None
    try:
        r.named()
    except BaseException as e:
        code, err = (e.code, None) if isinstance(e, SystemExit) else (None, e)
        raise
    finally:
        r.tell_end(code, err)


if __name__ == "__main__":
    os.environ.setdefault("TW_CORE_POOL", "world")
    if len(sys.argv) > 1 and sys.argv[1] == "step":
        sys.exit(step_main(sys.argv[2:]))
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "stop":
        sys.exit(run_report.stop(sys.argv[2:], REAL))
    if cmd in KINDS:
        run_cli(parse_kind(cmd, sys.argv[2:]))
    elif cmd == "status":
        parser = argparse.ArgumentParser(prog="world_run.py status", allow_abbrev=False)
        parser.add_argument("--root")
        status(parser.parse_args(sys.argv[2:]).root)
    else:
        raise SystemExit(__doc__)
