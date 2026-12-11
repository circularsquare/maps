"""T-540, pipeline stage 8: the runner. Builds world plan rows into shipped or parked packs with no
agent judgement (docs/world-run.md "Running the pipeline"; design notes/T-535.md).

    python -I pipeline/world_run.py plan   [select]            what a run would do; nothing built
    python -I pipeline/world_run.py run    [select] [options]  build, gate, register, join, clean up
    python -I pipeline/world_run.py join   [--countries ..] [--jobs N]
                                                               the joint solve for every gated row
    python -I pipeline/world_run.py join --reseam [--ids a,b] [--dry]
                                                               seams.py, then the solves again of the
                                                               shipped packs whose seamless factor moved (T-2112)
    python -I pipeline/world_run.py status                     rows by status, parked reasons, locks
    python -I pipeline/world_run.py sweep-osm [--dry-run]      delete the OSM downloads of fully shipped extracts
    python -I pipeline/world_run.py mark-gated --batch B [--rows a,b] [--dry]
                                                               built rows batch B's gate shipped, their packs no
                                                               newer than the verdict, set gated (T-5883)

    select   --rows a,b,c  (in plan order, any status but shipped; gated ones go straight to the join) |
             --countries GB,PT (planned, built and gated rows) |
             --limit N (the next N planned or half-done rows in plan order; default 10)
             --rows a,b,c --rebuild T-123  shipped (parked, built) rows built again on today's code
                              (T-4659, T-5711): the whole call is refused if any row is gated, held,
                              claimed by a live run, or shipped but not registered; then the shared
                              files and the packs of every country their joint solve touches are
                              backed up (tools/country/backup.py T123 <batch>), and the rows set
                              planned and claimed in one plan write, so no other run or replan
                              takes them between. A row built, gated, shipped, or parked with its
                              pack intact since a --rebuild of the same task set it planned
                              (source.rebuilt_for, T-5889, T-5931) keeps its status: a retry builds
                              only what the last try did not. Builds replace
                              the old pack; the newest freeze keeps it, unpublished, until the new
                              one gates (freeze.py carried/). The run exits 3 if any of them ends
                              unshipped (restore.py names the undo). With `plan`, what it would do;
                              nothing written.
             --retry-unchanged "<why>"  retry a parked or failed --rows row unchanged since it failed (T-5719), else skipped
             --origins f.json with --rebuild, {id: [lon, lat]}: those rows' new origins, set in the
                              same plan write (old kept as source.origin_was; T-1765,
                              checks/zone_new_origins.py --out makes one)
    options  --jobs N         cores in all (default 2; 12 only on an overnight run Anita approves)
             --workers W      rows built at once (default N, each step on one thread: a build
                              step uses about 0.9 cores whatever threads it is given, T-966)
             --port P         the runner's own Vite for the gate's browser check (default 6360);
                              runners at once need a port each
             --no-browser     gate without the browser check
             --no-join        stop after the regions, gated rows registered, for one `join` once
                              every parallel run is done (T-786)
             --build-only     download, read and build only: rows stay "built", for a later run
                              to gate (once a rented machine's wave, T-1065)
             --keep-downloads keep the run's .osm.pbf and OSM caches
             --coarse T       4 km blocks where every 2 km zone makes under T trip ends a weekday
                              (T-852, coarse_zones.py, a step before routes); off by default
             --root DIR       a scratch tree instead of this one (below)

Several runs at once (T-786): each claims its rows (a row claimed by a live run is not selected),
holds its region's extracts, and takes the shared_lock locks for every read-modify-write of the
plan, the registry and market rows, and made.json. Gates overlap; a joint solve holds the "packs"
lock and waits for gates under way, and no gate starts while it is held: a gate's snapshot would
see the solve's changes.

A run goes a region at a time: rows sharing a Geofabrik extract, chained, in plan order. For each:
download (or reuse) and read its extracts, then per row build_city, places, routes, merge_cells,
everyday_rates (status "built"); meanwhile the gate on the built rows in chunks (T-1978),
each registered with its market pack against a snapshot taken before the chunk (status "gated" with
the hash of its .json and .bin, T-5883, or "parked" with the failing checks, unregistered again).
The next region downloads and reads while this one builds (T-1980, one ahead). After the last
region, seams.py (the seamless pairs of the registered packs, T-2112), then the joint gravity groups the batch's gated packs joined, one solve a group for the whole
batch (T-723), the group re-gated after it, both in its stage (solve_stage.py; a FAIL leaves the live packs and parks its new ones);
then market_zones and local trips, the routed drives of the new places (market_drives.py, T-2054), and
a freeze of the data for publishing (pipeline/freeze.py,
T-928), status "shipped". Last, the downloads of each extract whose rows of the run all shipped or
parked are deleted (T-5888). A run whose extracts would take the OSM downloads kept on disk past
osm_sweep.KEEP_MAX (15 GB) is refused at its start, before anything is downloaded or reset: split it
by region. Status and a record of
times live in each row of pipeline/world_plan.json; a report a batch goes to
../artifacts/trainworld/world_run/<batch>/.

Stop: ctrl-c, or create trainworld/data/work/world_run/STOP (`status` and the run's first line print
the path; with --root, that tree's). The city under way finishes its steps first; the rows a gate
shipped stay gated, whatever ends the run, and the next run (or `join`) takes up rows where they were:
built ones are gated, gated ones joined, unless their pack changed since its verdict. A run fault (the TW_SIM_DIR copy without
its `data`/`app` junctions, a gate or re-gate that leaves no result) stops the run without parking
anything for it. A step dumps stacks into its log after QUIET_S of silence and once at STEP_ALARM_S (1 h), when
the runner messages the orchestrator via inbox.send (also on the first parked/failed row and run/join end; skipped under REBUILDQ_JOB, --dry, --root, or non-main trees). The run
ends by printing `status`, then exits 0 only if it did what it was asked (Run.end, T-5736): 2 a run fault, 1 a row asked
for not shipped or a report problem (3 with --rebuild).

Each step runs in its own process (`world_run.py step ...`, `python -I`), with OMP_NUM_THREADS and
CARGO_BUILD_JOBS from --jobs; TW_SIM_DIR and TW_CARGO_TARGET_DIR pass through, for a copy of sim/
while the tree's own is mid-edit. With --root, every step's paths into data/packs, data/work,
app/ and the world plan point into that tree instead (data/raw there should be a junction to this
tree's, so caches are shared; sim/ a copy, for the gate's rates test), and the browser check is
off, since Vite serves only this tree.
"""
import ast
import contextlib
import datetime
import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(HERE))
import built_dirs  # noqa: E402
import gate_record  # noqa: E402
import osm_sweep  # noqa: E402
import row_caches  # noqa: E402
import run_report  # noqa: E402
import solve_stage  # noqa: E402
from gate_record import pack_sha  # noqa: E402
from rebuild import Rebuild  # noqa: E402
from run_redirect import Redirect  # noqa: E402
REAL = HERE.parent
MAPS = REAL.parent
OSM = REAL / "data/raw/osm"
UA = {"User-Agent": "trainworld-pipeline/0.1 (rail game data build; python-requests)"}
BUILD_STEPS = ["build", "stations", "places", "routes", "merge", "everyday"]
VITE_FILES = (".json", ".bin", ".boundary.geojson", ".places.json", ".market.json")  # vite.config.ts copies these
CACHES = (".points.fgb", ".stations.fgb", ".areas.fgb", ".water.fgb", ".piers.fgb", ".ways2.npz")  # an extract's OSM caches
QUIET_S = 1200  # a step whose log has not grown this long dumps its stack into the log (T-764)
STEP_ALARM_S = 3600  # a step still running after 1 h dumps its stack once and alerts the orchestrator (T-6037)
MODULE_OUTLINES = {"england", "france", "germany", "usa"}  # plan_hooks giving a boundary_file (T-555)
# A step still running after this long is stopped and its row parks (four times as long for a row
# over BIG_PEOPLE): the longest seen, a 20M pack's build, takes under an hour on 3 cores.
STEP_LIMIT_S = {"build_city": 5400, "routes": 3600, "pack_gate": 5400, "intercity": 7200, None: 1800}
MARKET_BASE_S, MARKET_S_PER_ZONE = 1800, 2  # the join's market step: 1800 s plus 2 s per registered zone (T-2627)
DRIVES_S = 3600  # the join's routed drives (T-2054): minutes for a country; routing every place, after a recipe change, is longer
BIG_PEOPLE = 15e6
# T-1978, T-5932: a region's built rows are gated in chunks of at most this many (while building once
# GATE_CHUNK wait, and in chunks of GATE_CHUNK after builds end so a fault costs one small chunk;
# at least 1). A chunk takes GATE_SLOTS of the run's build slots.
GATE_CHUNK = max(1, int(os.environ.get("TW_GATE_CHUNK", 10)))
GATE_SLOTS = 2


def named_rows(opts, plan_rows=()):
    """Row ids a `world_run.py run` names, before --limit, claim or retry skips."""
    if opts.get("rows"):
        return [w for w in opts["rows"].split(",") if w]
    cs = set(opts["countries"].split(",")) if opts.get("countries") else None
    st = ("planned", "built", "gated") if cs else ("planned", "built")  # --limit alone leaves gated to `join` (T-5883)
    return [r["id"] for r in plan_rows if r.get("status") in st and (cs is None or r.get("iso2") in cs)]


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
    """pipeline/shared_lock, imported at first use (HERE is on the path from the top of this file)."""
    import shared_lock
    return shared_lock


def run_commit():
    """pipeline/run_commit, imported at first use."""
    import run_commit as mod
    return mod


def simbin_mod():
    """pipeline/simbin, imported at first use."""
    import simbin
    return simbin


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

def run_main(modname, args):
    """A pipeline script's `if __name__ == "__main__":` block, run in its already imported (and,
    with --root, redirected) module, with sys.argv as the script would see it."""
    m = importlib.import_module(modname)
    tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8-sig"))  # market_drives.py starts with a BOM
    blocks = [n for n in tree.body if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
              and isinstance(n.test.left, ast.Name) and n.test.left.id == "__name__"]
    if not blocks:
        raise SystemExit(f"{modname}: no __main__ block")
    sys.argv = [m.__file__] + list(args)
    exec(compile(ast.Module(body=blocks[-1].body, type_ignores=[]), m.__file__, "exec"), m.__dict__)


def step_main(argv):
    """`step <script> args...` runs a pipeline or checks script; `step @<name> args...` one of
    the runner's own pieces below."""
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8")
    if os.environ.get("TW_FAULT_S"):  # a step that hangs silently: every N seconds its stack goes to its log
        import faulthandler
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
    out = {"@read_extract": read_extract, "@groups": groups_of,
           "@preview": run_report.preview, "@corridors": corridors_file}[name](args)
    if out is not None:
        print("RESULT " + json.dumps(out))


def corridors_file(args):
    """T-4199: the market's corridor file (tools/corridor_file.mjs) over the run root's rows, drives and demand WASM."""
    root = Path(os.environ.get("TW_RUN_ROOT") or REAL)
    if root.resolve() == REAL.resolve():  # it loads this tree's demand WASM and app/ sources
        shared().wait_app(REAL)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    r = subprocess.run(["node", str(root / "tools/corridor_file.mjs"), "--strict", "--need-drives", *args], cwd=str(root.parent),
                       stdout=sys.stdout, stderr=subprocess.STDOUT, creationflags=flags)
    if r.returncode:
        raise SystemExit(r.returncode)


def quiet_watch(log, secs, alarm=STEP_ALARM_S):
    """Dump stacks into the step's log after `secs` of silence (C timer, fires even while C holds the GIL),
    re-armed whenever the log grows, plus a one-off dump at `alarm` seconds from step start (T-6037)."""
    import faulthandler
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
        built_dirs.res9(self.root)
        self.scratch = self.root != REAL
        self.plan_path, self.reg_path = self.root / "pipeline/world_plan.json", self.root / "app/src/game/registry.json"
        self.packs, self.work = self.root / "data/packs", self.root / "data/work"
        self.stop_file = self.work / "world_run/STOP"
        self.batch = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        base = (self.root / "artifacts") if self.scratch else (MAPS / "artifacts/trainworld/world_run")
        self.logs = base / self.batch
        self.jobs = max(1, int(opts.get("jobs", 2)))
        self.workers = int(opts.get("workers") or self.jobs)
        self.threads = max(1, self.jobs // self.workers)
        self.browser = not opts.get("no_browser") and not self.scratch
        self.port = int(opts.get("port", 6360))
        self.lock = threading.Lock()
        # T-1978, T-1980: builds, a gate chunk during builds (GATE_SLOTS) and a region's read ahead
        # (one) share the run's `workers` slots; gate chunks go one at a time
        self.slots = Slots(self.workers)
        self.gate_turn = threading.Lock()
        self.streak = (None, 0)  # T-775: the last park's reason, as compared, and how many in a row
        self._short_told = False  # T-6037: at most one "first row short" message per run (guarded by self.lock)
        self.stopping = False
        self.vite = None
        self.frozen = None  # the run's copy of app/ every gate serves (freeze_app, T-2298, T-5885)
        self.frozen_sim = None  # the run's copy of sim/ (freeze_sim, T-5050)
        self.code = None  # simbin.code_on at the run's start (may_start), in each park's stamp: a fix landing mid-run was not tried
        self.everyday = None  # the gate's rates test, built once a run (build_everyday)
        self.report = {"batch": self.batch, "root": str(self.root), "jobs": self.jobs, "rows": {}, "regions": []}

    # ---------------------------------------------------------------- files

    def plan_doc(self):
        return shared().read_json(self.plan_path)

    def rows(self):
        return [r for r in self.plan_doc()["metros"] if r.get("units")]

    def held(self, name, what, root=None):
        """A shared_lock lock of this tree (or `root`'s), held by this run."""
        return shared().held(name, f"world_run {self.batch}: {what}", root=root or self.root)

    def set_row(self, cid, status=None, **run):
        """One row's status and run record, the plan re-read first (other runs and tools write it too)."""
        with self.held("plan", f"row {cid}"):
            doc = shared().read_json(self.plan_path)
            row = next(r for r in doc["metros"] if r.get("id") == cid and r.get("units"))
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
            gone = [c["center"] for c in reg["cities"] if c["id"] in ids and c.get("center")]
            reg["cities"] = [c for c in reg["cities"] if c["id"] not in ids]
            gone = len(reg["cities"]) != before
            if gone:
                shared().write_atomic(self.reg_path, json.dumps(reg, indent=2, ensure_ascii=False) + "\n")
                import market_rows  # shared() put the pipeline on the path (the runner runs with -I, T-779)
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
        """T-5736: the exit code says whether the run did what it was asked, so a queue job is done only when its output
        shipped: 2 a run fault; else 3 (--rebuild, printing its undo) or 1 when a row asked for ended short of `want`
        (built < gated < shipped) or the report has a problem; else 0."""
        if "fault" in self.report:
            sys.exit(2)
        now, steps, n = {r["id"]: r["status"] for r in self.rows()}, ("built", "gated", "shipped"), len(self.report.get("problems", []))
        left = [f"{i} {now.get(i)}" for i in asked if now.get(i) not in steps[steps.index(want):]]
        why = [f"not {want}: {', '.join(left)}"] * bool(left) + [f"{n} problems (above)"] * bool(n)
        if undo:
            print(f"--rebuild: to undo the whole batch (nothing else may have written since): {undo}" if left else
                  f"--rebuild: every row shipped; the backup goes once checked clean ({undo.split(' --go')[0]} lists it)", flush=True)
        if why:
            print(f"not done: {'; '.join(why)}", flush=True)
            sys.exit(3 if undo and left else 1)

    def tell(self, text):
        """Send one line to the active orchestrator via inbox.send; scratch or non-main runs send nothing."""
        if self.scratch:
            return None
        try:
            if not shared().twpaths.is_main(REAL):  # shared() also adds tools/ to sys.path before any lock
                return None
            import inbox
            head = f"[world_run, automatic] batch {self.batch}" + (f" (rq {rq})" if (rq := os.environ.get("REBUILDQ_JOB")) else "")
            return inbox.send(" ".join(f"{head}: {text}".split()))
        except Exception as e:  # noqa: BLE001 (messaging must never fail a run or mask its exit code)
            print(f"world_run.tell failed ({type(e).__name__}: {e})", file=sys.stderr)
            return None

    def tell_end(self, code=0, err=None):
        """Send one run-end message; skipped for dry runs, scratch runs, and under REBUILDQ_JOB."""
        if os.environ.get("REBUILDQ_JOB") or self.o.get("dry"):
            return None
        try:
            return self.tell(run_report.end_body(self.report, self.logs, code, err))
        except Exception as e:  # noqa: BLE001 (messaging must never mask the run's exit code)
            print(f"world_run.tell_end failed ({type(e).__name__}: {e})", file=sys.stderr)
            return None

    def stop_asked(self):
        return self.stopping or self.stop_file.exists()

    # ---------------------------------------------------------------- gated rows (T-5883)

    def regate_changed(self, ids):
        """Of these gated rows, those whose pack changed since their verdict (gate_record.changed) go back to `built`,
        to be gated again; returns them."""
        rows = {r["id"]: r for r in self.rows()}
        moved = gate_record.changed(rows, self.packs, ids)
        if moved:  # out of the registry too: no join, seams or freeze may take a pack no verdict judged
            self.unregister(moved)
        for i in moved:
            self.set_row(i, "built", gated=None, gate_sha=None)
            print(f"  {i}: its pack changed since its gate ({rows[i]['run'].get('gated')}); back to built, to be gated again", flush=True)
        return moved

    def register_gated(self, ids, L):
        """The rows to join, under the packs lock: gated rows the registry lost since their gate (a restore, a hand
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

    def disk_cap(self, rows, reset, dry=False):
        """T-5888: the extracts this run reads (a row to build; `reset` rows are built afresh) and those of rows other
        live runs claim and still build, against osm_sweep.KEEP_MAX before anything is downloaded or reset: SystemExit
        naming them (dry: the message returned) when they would take the downloads kept on disk past it."""
        mine = {e for r in rows if r["id"] in reset or self.needs_build(r) for e in r["extracts"]}
        if not mine:
            return None
        import geofabrik
        why = osm_sweep.over_cap(OSM, mine, {e for r in self.rows() if self.claimed(r) and self.needs_build(r) for e in r["extracts"]}, geofabrik.size)
        if why and not dry:
            raise SystemExit(f"refused, nothing changed: {why}")
        return why

    def mark_gated(self):
        """`mark-gated --batch B [--rows a,b] [--dry]`: built rows batch B's gate shipped, set gated (gate_record.mark)."""
        b = self.o.get("batch") or ""
        if not b:
            raise SystemExit("mark-gated needs --batch <batch>")
        main = osm_sweep.main_tree(REAL).parent / "artifacts/trainworld/world_run"  # a worktree's batches are the main tree's
        gd = next((p for p in (self.logs.parent / b / "gate", main / b / "gate") if p.is_dir()), None)
        if gd is None:
            raise SystemExit(f"no gate results for batch {b} under {self.logs.parent}")
        gate_record.mark(self.plan_path, self.packs, gd, self.claimed, {c["id"] for c in self.registry()["cities"]},
                         set(self.o["rows"].split(",")) if self.o.get("rows") else None, self.o.get("dry"), b)

    # ---------------------------------------------------------------- one step

    def step(self, name, args, log, threads=None, env=None, quiet=False, big=False, limit=None, abort=None):
        """(ok, seconds, the RESULT line's value or the log's last lines). A step outside a row's
        build gets every core of --jobs: a run's regions go one at a time, so its builds are idle."""
        t = threads or self.jobs
        e = dict(os.environ, OMP_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS=str(t), MKL_NUM_THREADS=str(t),
                 RAYON_NUM_THREADS=str(t), CARGO_BUILD_JOBS=str(t), PYTHONIOENCODING="utf-8", **(env or {}))
        if self.frozen_sim and "TW_SIM_DIR" not in e:
            e["TW_SIM_DIR"] = str(self.frozen_sim / "sim")
        if self.scratch and not (env or {}).get("TW_RUN_ROOT"):  # a solve's step runs in its stage
            e["TW_RUN_ROOT"] = str(self.root)
        log = Path(log)
        e["TW_STEP_LOG"] = str(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0  # ctrl-c stops the runner, not a step
        hush = int(e.get("TW_QUIET_S", QUIET_S))
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"### {datetime.datetime.now().isoformat(timespec='seconds')} {name} {' '.join(args)}\n")
            f.flush()
            p = subprocess.Popen([sys.executable, "-I", "-u", os.path.abspath(__file__), "step", name, *args],
                                 stdout=f, stderr=subprocess.STDOUT, env=e, cwd=str(MAPS), creationflags=flags)
            limit = limit or STEP_LIMIT_S.get(name, STEP_LIMIT_S[None]) * (4 if big else 1)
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
        text = log.read_text(encoding="utf-8", errors="replace")
        res = None
        for ln in text.splitlines():
            if ln.startswith("RESULT "):
                try:  # two steps sharing one log (preview.log) can interleave a line; the last whole one counts
                    res = json.loads(ln[7:])
                except ValueError:
                    pass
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
        b = (r.get("run") or {}).get("claim")
        return b if b and b != self.batch and shared().is_held(f"batch-{b}", self.root) else None

    def select(self):
        rows = sorted(self.rows(), key=lambda r: r["order"])
        busy, self.left_out = {r["id"]: self.claimed(r) for r in rows if self.claimed(r)}, []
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
        if simbin_mod().why_given(self.o.get("retry_unchanged"), "--retry-unchanged"):
            return rows
        sb, same, code = simbin_mod(), {}, None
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

    def claim(self, rows):
        """Mark the rows as this run's, under the plan lock; rows another live run claimed in the
        meantime are dropped. Returns the rows kept. With --rebuild, every row not planned is set planned
        in the same write (T-4659), so it builds afresh, the status it had kept in run.rebuilt_from."""
        origins = self.new_origins()
        with self.held("plan", "claim rows"):
            doc = shared().read_json(self.plan_path)
            by = {r["id"]: r for r in doc["metros"] if r.get("units")}
            keep = []
            for r in rows:
                cur = by[r["id"]]
                if self.claimed(cur):
                    print(f"  {r['id']}: claimed by {self.claimed(cur)} meanwhile, left out", flush=True)
                    continue
                cur.setdefault("run", {})["claim"] = self.batch
                reset = self.resets(cur)
                if self.o.get("rebuild") and not self.rebuilt_already(cur):
                    cur.setdefault("source", {})["rebuilt_for"] = self.o["rebuild"]  # a row planned already too (T-5889)
                if reset:
                    print(f"  {cur['id']} {cur['name']}: {cur['status']} -> planned, rebuilt for {self.o['rebuild']}", flush=True)
                    cur["run"]["rebuilt_from"] = cur["status"]
                    cur["status"] = "planned"
                if r["id"] in origins and cur["origin"] != origins[r["id"]]:
                    cur.setdefault("source", {})["origin_was"] = cur["origin"]
                    cur["origin"] = origins[r["id"]]
                    print(f"  {cur['id']}: origin {cur['source']['origin_was']} -> {cur['origin']}", flush=True)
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

    # ---------------------------------------------------------------- dry run

    def dry(self):
        rows = self.select()
        if self.o.get("rebuild"):
            origins = self.new_origins()
            for r in rows:
                print(f"--rebuild {self.o['rebuild']}: {r['id']} {r['name']} {r['status']}"
                      f"{' (kept: rebuilt for it already)' if self.rebuilt_already(r) else ' -> planned' if r['status'] != 'planned' else ''}"
                      f"{'; origin ' + str(r['origin']) + ' -> ' + str(origins[r['id']]) if r['id'] in origins else ''}")
            reset = [r["id"] for r in rows if self.resets(r)]
            if reset:
                self.rebuild_backup(reset, dry=True)
        why = self.disk_cap(rows, [r["id"] for r in rows if self.resets(r)], dry=True)
        print(f"OSM downloads: {why or 'within the cap'}")
        regs = self.regions(rows)
        print(f"{len(rows)} rows in {len(regs)} regions; jobs {self.jobs}: {self.workers} at a time, {self.threads} threads each; "
              f"browser check {'on, Vite on ' + str(self.port) if self.browser else 'off'}; root {self.root}")
        ok, _, prev = self.step("@preview", [r["id"] for r in rows], self.work / "world_run/preview.log", threads=1, quiet=True)
        run_report.dry_plan(regs, prev if ok and isinstance(prev, dict) else {}, OSM, CACHES)

    # ---------------------------------------------------------------- the run

    def may_start(self, sim=True):
        """SystemExit, nothing run, while the STOP file is there or (sim) sim/ does not build."""
        if self.stop_file.exists():
            raise SystemExit(f"{self.stop_file} exists: delete it to run")
        self.code = simbin_mod().code_on(self.root)
        try:
            if sim:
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
        return self.held(f"batch-{self.batch}", "the run")

    def go(self):
        # asked: every --rows row (a skipped or claimed one too), else the rows selected and --countries' claimed ones
        asked = self.o["rows"].split(",") if self.o.get("rows") else []
        want, undo = "built" if self.o.get("build_only") else "gated" if self.o.get("no_join") else "shipped", None
        if not self.select():
            print("nothing to build")
            return self.end(asked or self.left_out, want)
        if self.browser:
            self.check_port()
        self.may_start()
        with self.start():
            rows = self.select()
            asked = asked or [r["id"] for r in rows] + self.left_out
            reset = [r["id"] for r in rows if self.resets(r)]
            self.disk_cap(rows, reset)
            if reset:
                undo = self.rebuild_backup(reset)
            rows = self.claim(rows)
            moved = self.regate_changed([r["id"] for r in rows if r["status"] == "gated"])
            for r in rows:
                if r["id"] in moved:
                    r["status"] = "built"
            if rows:
                try:
                    self.run_rows(rows)
                finally:
                    self.unclaim()
        if not rows:
            print("nothing to build: every row is claimed by another live run")
            return self.end(asked, want)
        print()
        status(self.root)
        self.clean_up(asked)
        self.end(asked, want, undo)

    def clean_up(self, asked):
        """A run's or join's end (T-5888): its finished extracts' downloads, then the sweep of fully shipped ones."""
        if not self.o.get("keep_downloads"):
            self.clean_finished(asked)
            if "fault" not in self.report and not self.scratch:
                osm_sweep.run(self.rows(), REAL, OSM, go=True)

    def run_rows(self, rows):
        signal.signal(signal.SIGINT, self.on_ctrl_c)
        t0 = time.time()
        # T-5883: rows gated earlier (their packs unchanged since, regate_changed) go straight to the join
        ready = [r["id"] for r in rows if r["status"] == "gated"]
        rows = [r for r in rows if r["status"] != "gated"]
        regs = self.regions(rows)
        print(f"batch {self.batch}: {len(rows)} rows in {len(regs)} regions{f', {len(ready)} gated before' if ready else ''}; "
              f"jobs {self.jobs} ({self.workers} x {self.threads}); "
              f"{'no joint solve (--no-join); ' if self.o.get('no_join') else ''}"
              f"logs {self.logs}; to stop, create {self.stop_file}", flush=True)
        self.sim_vs_head()
        gated = []
        try:
            self.freeze_sim()
            if self.browser and rows and not self.o.get("build_only"):
                self.freeze_app()
            self.everyday = None if self.o.get("build_only") else self.build_everyday()
            self.country_inputs(rows)
            gated = ready + self.run_regions(regs)
            if self.o.get("build_only"):
                built = [i for i in self.report["rows"] if self.status(i) == "built"]
                print(f"  built, for a run to gate: {' '.join(built) or 'none'}", flush=True)
            # one joint solve a group for the whole batch, after every region (T-723: a covered country's
            # group re-solved after each of its regions was most of the join's time); with --no-join (T-786) one
            # `join` after several runs' regions instead
            elif not self.o.get("no_join") and not self.stop_asked() and (
                    gated or any(self.report["rows"].get(i, {}).get("result") == "parked" for i in self.report["rows"])):
                t = time.time()
                with self.held("packs", "joint solve"):
                    self.wait_gates()
                    gated = self.register_gated(gated, self.logs / "join")
                    if gated or any(v.get("result") == "parked" for v in self.report["rows"].values()):
                        self.join(gated, self.logs / "join")
                        self.freeze()
                self.report["join_seconds"] = round(time.time() - t)
            elif gated:
                print(f"  gated, for `world_run.py join` (or a run with these rows): {' '.join(gated)}", flush=True)
        except RunFault as x:
            self.stop_vite()
            self.report["fault"] = str(x)
            self.stopping = True
            print(f"\nRUN FAULT, the run stops (no row parked for it): {x}", flush=True)
        finally:
            self.drop_frozen_sim()
            self.stop_vite()  # one still serving the app copy would keep it from going
            self.drop_frozen()
        self.write_report(t0, stopped=self.stop_asked())

    def join_only(self):
        """T-786: the joint solve for every gated row (of --countries), once, after the parallel
        runs' regions; one at a time (the packs lock), on every core of --jobs. With --market-only
        (T-2777) only the market and trips step of a failed join, see market_only."""
        if self.o.get("market_only"):
            return self.market_only()
        if self.o.get("reseam"):
            return self.reseam_only()
        rows = [r for r in self.rows() if r["status"] == "gated"]
        if self.o.get("countries"):
            cs = set(self.o["countries"].split(","))
            rows = [r for r in rows if r.get("iso2") in cs]
        if not rows:
            print("nothing gated to join")
            return
        self.may_start()
        asked = [r["id"] for r in rows]  # a row another live run claims is asked too: this join does not ship it
        with self.start():
            ids = [r["id"] for r in self.claim(rows)]
            moved = self.regate_changed(ids)
            ids = [i for i in ids if i not in moved]
            if not ids:
                self.unclaim()
                print("nothing to join: every gated row is claimed by another live run, or its pack changed since its gate")
                return self.end(asked)
            t0 = time.time()
            print(f"batch {self.batch}: the joint solve for {len(ids)} gated rows ({' '.join(ids)}); jobs {self.jobs}; logs {self.logs}",
                  flush=True)
            self.sim_vs_head()
            self.report["regions"].append({"n": 0, "extracts": [], "rows": ids, "seconds": {}})
            try:
                self.freeze_sim()
                self.everyday = self.build_everyday()  # the re-gate's rates test (T-3682); built before the packs lock is held
                with self.held("packs", "joint solve"):
                    self.wait_gates()
                    ids = self.register_gated(ids, self.logs / "join")
                    if ids:
                        self.join(ids, self.logs / "join")
                        self.freeze()
            except RunFault as x:
                self.report["fault"] = str(x)
                print(f"\nRUN FAULT, the join stops (no row parked for it): {x}", flush=True)
            finally:
                self.drop_frozen_sim()
                self.unclaim()
            self.write_report(t0, join=True)
            print()
            status(self.root)
        self.clean_up(asked)
        self.end(asked)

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

    def freeze_sim(self):
        """T-5050: freeze sim/ for the run when the caller set no TW_SIM_DIR (and not a --root scratch
        tree), so landings mid-run neither recompile nor break steps in flight."""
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
        """At a batch's end: the frozen sim/ and the gate's rates test built on it."""
        top, self.frozen_sim, test, self.everyday = self.frozen_sim, None, self.everyday, None
        simbin_mod().drop_frozen_sim(top)
        if test:
            test.unlink(missing_ok=True)

    def check_sim(self):
        """The TW_SIM_DIR (or frozen) copy's `data` and `app` junctions beside it, which the gate's rates test and
        the joint solve read (T-616): missing, they fail every row, so the run stops instead (T-764)."""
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
        """T-931: the gate's `every_pack_everyday` test binary, built once at the run's start from
        the sim the gate reads (TW_SIM_DIR, else the tree's sim/) and copied beside the run's locks,
        so every region's gate runs the same binary however sim/ changes meanwhile (a recompile
        took 10-65 minutes). None if it does not build: each gate then builds the test itself."""
        sim = self.sim_dir() or (self.root / "sim")
        log = self.logs / "everyday-test.log"
        e = dict(os.environ, CARGO_BUILD_JOBS=str(self.jobs))
        e["CARGO_TARGET_DIR"] = os.environ.get("TW_CARGO_TARGET_DIR") or str(self.root / "data/work/target")
        e["PATH"] = os.path.join(os.path.expanduser("~"), ".cargo", "bin") + os.pathsep + e.get("PATH", "")
        t0 = time.time()
        cargo = shutil.which("cargo", path=e["PATH"])
        if not cargo:
            print("  cargo not found: each gate builds the rates test itself", flush=True)
            return None
        with open(log, "w", encoding="utf-8") as f:
            p = subprocess.run([cargo, "test", "--release", "--features", "demand", "--lib", "--no-run",
                                "--message-format", "json-render-diagnostics", "--manifest-path", str(sim / "Cargo.toml")],
                               env=e, stdout=subprocess.PIPE, stderr=f, text=True, encoding="utf-8", errors="replace")
        exe = None
        for ln in p.stdout.splitlines():
            if ln.startswith("{"):
                m = json.loads(ln)
                if m.get("reason") == "compiler-artifact" and m.get("executable") and m.get("profile", {}).get("test"):
                    exe = m["executable"]
        if p.returncode != 0 or not exe:
            err = step_compile_error(log)
            if err:
                raise RunFault(f"sim/ did not compile ({err}; see {log})")
            print(f"  the gate's rates test did not build ({log}); each gate builds it", flush=True)
            return None
        out = self.work / "world_run" / f"everyday-{self.batch}{Path(exe).suffix}"
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exe, out)
        print(f"  the gate's rates test built from {sim} in {time.time() - t0:.0f} s", flush=True)
        return out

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
        self.stopping = True

    def rec(self, cid, **kv):
        self.report["rows"].setdefault(cid, {}).update(kv)

    def run_regions(self, regs):
        """The regions as a pipeline, each in its own thread holding its extracts throughout (T-786).
        Region k+1 downloads and reads while region k builds and gates (T-1980), one region ahead at
        most (a GDAL read commits about 6 GB, T-1080): it reads once region k's builds have started,
        and builds once region k's builds are done, while k's last gate chunk runs (T-1978). A fault
        in one region stops the others at their next stage, and is raised here."""
        n = len(regs)
        may_read = [threading.Event() for _ in range(n + 1)]
        may_build = [threading.Event() for _ in range(n + 1)]
        may_read[0].set()
        may_build[0].set()
        out, errors, threads = [[] for _ in regs], [None] * n, []

        def go(i):
            try:
                out[i] = self.region(i + 1, regs[i], (may_read[i], may_read[i + 1], may_build[i], may_build[i + 1]))
            except BaseException as x:  # noqa: BLE001 (raised again in the main thread)
                errors[i] = x
                self.stopping = True
            finally:
                may_read[i + 1].set()
                may_build[i + 1].set()

        for i in range(n):
            while not self.wait_or_stop(may_read[i]):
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

    def region(self, k, reg, turns):
        """One region, holding its extracts (T-786: another run sharing one waits, and a run's end deletes none
        another holds; data/raw is this tree's in a scratch run too)."""
        with contextlib.ExitStack() as st:
            for e in sorted({e for r in reg if self.needs_build(r) for e in r["extracts"]}):
                st.enter_context(self.held("extract-" + e.replace("/", "_"), f"region {k}", root=REAL))
            return self.region_held(k, reg, *turns)

    def region_held(self, k, reg, may_read, next_read, may_build, next_build):
        ids = [r["id"] for r in reg]
        exs = sorted({e for r in reg for e in r["extracts"]})
        rr = {"n": k, "extracts": exs, "rows": ids, "seconds": {}}
        self.report["regions"].append(rr)
        print(f"region {k}: {' '.join(ids)} ({', '.join(exs)})", flush=True)
        L = self.logs / f"region{k}"
        # a row registered with no ship verdict (a run that died mid-gate, or a gated row whose pack changed since) is
        # taken out first; a gated row never reaches a region (run_rows)
        stale = [i for i in ids if i in {c["id"] for c in self.registry()["cities"]}]
        if stale:
            print(f"  unregistering {stale}: not shipped", flush=True)
            self.unregister(stale)
        # downloads and reads, once a region, while the region before builds (T-1980)
        already = [r["id"] for r in reg if not self.needs_build(r)]
        todo = [r for r in reg if r["id"] not in already]
        if todo:
            while not self.wait_or_stop(may_read):
                pass
            if self.stop_asked():
                return []
            t = time.time()
            # osm_units' outline reads the admin relations, unless the country module draws its own
            bexs = sorted({e for r in todo for e in r["extracts"]})
            admin = {e for r in todo if r.get("module") not in MODULE_OUTLINES for e in r["extracts"]}
            before = {e: self.caches(e) for e in bexs}
            failed = self.downloads(bexs, admin)
            rr["seconds"]["download"] = round(time.time() - t)
            t = time.time()
            for e in bexs:
                if e in failed:
                    continue
                with self.slots_held(1, first=True):  # a read is one core, taken from the builds under way
                    ok, _, tail = self.step("@read_extract", [e] + (["--admin"] if e in admin else []), f"{L}.read.log", threads=2)
                if not ok:
                    failed[e] = tail
            self.made({e: sorted(set(self.caches(e)) - set(before[e])) for e in bexs})
            rr["seconds"]["read"] = round(time.time() - t)
            for r in todo:
                bad = [e for e in r["extracts"] if e in failed]
                if bad:
                    self.fail_row(r["id"], "extract", f"extract {bad[0]}: {str(failed[bad[0]])[-300:]}")
            todo = [r for r in todo if not any(e in failed for e in r["extracts"])]
        # builds once the region before has built, its gate's last chunk meanwhile (T-1978)
        while not self.wait_or_stop(may_build):
            pass
        next_read.set()
        built, done, kick = list(already), threading.Event(), threading.Event()
        gater = None
        if not self.o.get("build_only") and not self.stop_asked():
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
                with ThreadPoolExecutor(self.workers) as pool:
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
        except BaseException:
            self.stopping = True  # a run fault: the builds under way finish, no new one starts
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
        return [c for c in CACHES if Path(stem + c).exists()]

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
        import requests
        import geofabrik
        failed = {}
        for e in exs:
            stem = str(OSM / e.replace("/", "_"))
            need = CACHES + ((".admin.fgb",) if e in admin else ())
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
        # every row that actually builds clears its old caches first (T-2437)
        self.clear_row_caches(cid)
        self.set_row(cid, "planned", run_batch=self.batch, reason=None, failed=None, steps=None, gate=None, gated=None,
                     gate_sha=None, built_sha=None, built_on=None, parked=None, ran_on=None, again=self.o.get("retry_unchanged"))
        L = self.logs / cid
        steps, t0 = {}, time.time()
        ex = ",".join(r["extracts"])
        cmds = {"build": ("build_city", [cid] + (["--coarse-next"] if self.o.get("coarse") else [])), "stations": ("pack_gate", ["stations", cid, "--extracts", ex]),
                "places": ("places", [cid]),
                "routes": ("routes", [cid, "--extracts", ex, "--workers", str(self.threads), "--keep-pbf"]),
                "merge": ("merge_cells", [cid]), "everyday": ("everyday_rates", [cid]),
                "coarse": ("coarse_zones", [cid, "--under", str(self.o.get("coarse"))])}
        # T-852: the coarse grid re-solves the gravity before the routes are made for its zones
        order = BUILD_STEPS if not self.o.get("coarse") else [x for s in BUILD_STEPS for x in (["coarse", s] if s == "routes" else [s])]
        for s in order:
            mod, args = cmds[s]
            big = r["people"] > BIG_PEOPLE
            log_path = f"{L}.{s}.log"
            secs = 0
            for wait in (0, 60):  # once more: most failures here are a download or a server's timeout
                time.sleep(wait)
                ok, took, tail = self.step(mod, args, log_path, threads=self.threads, big=big)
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
        old = self.reused_caches(cid, t0)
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
        """Print a row's PARKED or FAILED line (word for word for rebuildq.log_reason) and, once per run,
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

    def wait_gates(self):
        """A joint solve, holding packs (so no gate starts), waits for gates under way (T-786)."""
        sl, said = shared(), False
        while True:
            busy = [p.stem for p in (self.work / "world_run/locks").glob("gate-*.lock")
                    if p.stem != f"gate-{self.batch}" and sl.is_held(p.stem, self.root)]
            if not busy:
                return
            if not said:
                print(f"    the joint solve waits for gates under way: {' '.join(busy)}", flush=True)
                said = True
            time.sleep(5)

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
        env = {"TW_EVERYDAY_EXE": str(self.everyday)} if self.everyday else {}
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
                ok, _, tail = self.step("pack_gate", args, f"{L}.gate.log", env=env, abort=self.vite_error if self.browser else None)
                broken = self.vite_error() if self.browser else None
            finally:
                self.stop_vite()
            self.check_sim()  # the junctions went during the gate (T-613): its rates test read nothing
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

    def check_port(self, fault=False):
        """T-1079, T-1986: a server already on the gate's port would answer the gate's poll and be taken
        for the runner's own Vite (37 US rows parked on another session's), so a run stops here, at its
        start as well as before each gate."""
        import socket
        for host in ("127.0.0.1", "::1"):
            try:
                socket.create_connection((host, self.port), timeout=2).close()
            except OSError:
                continue
            raise (RunFault if fault else SystemExit)(f"port {self.port} is already taken (another session's Vite?); pick a free one with --port")

    def start_vite(self, L):
        import urllib.request
        self.check_port(fault=True)
        log = open(f"{L}.vite.log", "a", encoding="utf-8")
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        self.vite_log = (log.name, os.path.getsize(log.name))  # appended to: an earlier gate's errors don't count
        # T-5885: the run's app copy with the zones' json as the registry lock's writers left it (freeze.GAME: the app
        # imports registry.json, which a Vite reads once); other json stays frozen with the code reading it
        app, game = self.freeze_app(), run_commit()
        with self.held("registry", f"the game json for {Path(L).name}"):
            for src in (p for p in (self.root / game.GAME_DIR / g for g in game.freeze.GAME) if p.exists()):
                shutil.copyfile(src, app.parent / game.GAME_DIR / src.name)
        env = dict(os.environ, TW_APP_DIR=str(app))
        self.vite = subprocess.Popen(["node", str(REAL / "checks/dev-nowatch.mjs"), str(self.port)], cwd=str(MAPS),
                                     stdout=log, stderr=subprocess.STDOUT, creationflags=flags, env=env)
        base = f"http://localhost:{self.port}"
        for _ in range(120):
            try:
                urllib.request.urlopen(base + "/", timeout=5)
                time.sleep(1)
                if self.vite.poll() is not None:  # something else answers: ours is gone
                    raise RunFault(f"Vite on {self.port} exited while the URL answers, so another server holds the port (see {L}.vite.log)")
                return base
            except RunFault:
                raise
            except Exception:
                if self.vite.poll() is not None:
                    raise RunFault(f"Vite on {self.port} did not start (see {L}.vite.log)")
                time.sleep(1)
        raise RunFault(f"Vite on {self.port} did not answer in 2 minutes")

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

    def seams(self, L, dry=False):
        """T-2112: seams.py ahead of a solve, so the solve reads the seamless list the registered packs make
        now (a new pack or a replan moves it). Returns the pairs whose factor moved, or None when the step
        failed, which only warns: the solve then uses the list as it stands."""
        ok, _, res = self.step("seams", ["--dry"] if dry else [], f"{L}.seams.log", threads=1)
        if ok and isinstance(res, dict):
            return [tuple(p) for p in res["changed"]]
        msg = f"seamless pairs not rebuilt, the solve used the list as it was (again: world_run.py step seams): {str(res)[-300:]}"
        self.problem(msg, note=True)
        print(f"  warning: {msg}", flush=True)
        return None

    def pair_ids(self, pairs):
        """The registered packs of these pack pairs, in registry order."""
        order = [c["id"] for c in self.registry()["cities"]]
        return sorted({i for p in pairs for i in p} & set(order), key=order.index)

    def reseam_ids(self, want, moved):
        """T-4692: the packs `join --reseam` solves: --ids, else the packs of a moved pair plus the packs whose
        last solve read another seamless factor than borders.json's now (seam_record.py). An --ids id not registered is a
        problem (T-5736), as in pack_gate."""
        order = [c["id"] for c in self.registry()["cities"]]
        if want:
            if set(want) - set(order):
                self.problem(f"--ids not registered, not solved: {' '.join(i for i in want if i not in order)}")
            return [i for i in want if i in order]
        shared()
        import seam_record
        old = seam_record.stale_ids(seam_record.check(self.packs, self.root / "pipeline/borders.json"))
        return sorted(set(self.pair_ids(moved or [])) | (set(old) & set(order)), key=order.index)

    def groups(self, ids, log):
        """The solve units holding `ids` (@groups); a failure is a run fault."""
        ok, _, out = self.step("@groups", ids, log, threads=1)
        if not ok or not isinstance(out, list):
            raise RunFault(f"joint gravity groups failed for {' '.join(ids)}: {str(out)[-300:]}")
        return out

    def join(self, shipped, L):
        changed = set(shipped)
        solved, joined = set(), set()
        moved = self.seams(L) if shipped else None
        if shipped:
            groups = self.groups(shipped, f"{L}.groups.log")
            # T-786: a solve unit is one country's packs of a group, its neighbours within the cut fixed
            # (intercity.solve_units); units solve in turn, so a later one sees an earlier one's factors
            for u in groups:
                g = u["members"]
                new = [i for i in g if i in shipped]
                if not new:
                    continue
                u = self.live_unit(u)
                joined |= set(g)
                parked, retry, held = self.solve(u, new, L)
                if retry:  # only some new members failed: the group again without them, once (T-773)
                    for u2 in self.groups(retry, f"{L}.groups-again.log"):
                        joined |= set(u2["members"])
                        p2, _, h2 = self.solve(self.live_unit(u2), [i for i in u2["members"] if i in retry], L, again=True)
                        parked += p2
                        held += h2
                        if not p2 and not h2:
                            changed |= set(u2["members"])
                            solved |= set(u2["members"])
                elif not parked and not held:
                    # the fixed neighbours too: their commutes into the members come from this solve now
                    changed |= set(g) | set(u.get("fixed", []))
                    solved |= set(g)
                drop = set(parked) | set(held)
                shipped = [i for i in shipped if i not in drop]
                changed -= drop
        # a pair whose factor moved with neither pack in a unit this join solved keeps its old solve
        stale = [p for p in (moved or []) if not set(p) & solved]
        ids_stale = self.pair_ids(stale)
        if ids_stale:
            self.problem(f"seamless factors moved for {', '.join('-'.join(p) for p in stale)}, outside this join's solves; "
                         f"their solves are stale (world_run.py join --reseam --ids {','.join(ids_stale)})", note=True)
        self.seam_stale()
        order = [c["id"] for c in self.registry()["cities"]]
        ids = sorted((i for i in changed if i in order), key=order.index)  # a unit that parked later took its packs out
        self.market_step(ids, L)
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
        solve_stage.drop(self.root, joined)
        # the coarse zone outlines (T-800), realms (T-975), search aliases (T-836) and the far-town name index (T-4004):
        # a failure only leaves the old file and warns
        for name, args, tag, what in (("zone_outlines", ["--jobs", str(self.jobs)], "outlines", "coarse zone outlines"),
                                      ("realms", [], "realms", "realms"), ("zone_aliases", [], "aliases", "zone search aliases"),
                                      ("place_index", [], "placeindex", "place name index")):
            try:
                ok, _, tail = self.step(name, args, f"{L}.{tag}.log")
            except Exception as e:
                ok, tail = False, e
            if not ok:
                print(f"  warning: {what} not rebuilt: {str(tail)[-200:]}", flush=True)

    def resolve(self, ids, L):
        """T-2112: every solve unit holding `ids` solved again with no new member (shipped packs whose seamless
        pair moved), then the market step for the units that held. A unit that fails is not kept and is named in
        the report's problems; nothing parks or unregisters."""
        groups = self.groups(ids, f"{L}.groups.log")
        changed = set()
        for u in groups:
            before = len(self.report.get("problems", []))
            self.solve(self.live_unit(u), [], L)
            if len(self.report.get("problems", [])) == before:
                changed |= set(u["members"]) | set(u.get("fixed", []))
        solve_stage.drop(self.root, [i for u in groups for i in u["members"]])  # a reseam never skips a unit
        order = [c["id"] for c in self.registry()["cities"]]
        self.market_step(sorted((i for i in changed if i in order), key=order.index), L)

    def seam_stale(self):
        """T-4692: every registered pack whose last solve read a seamless factor other than borders.json's now
        (seam_record.py), named in the output and the report; it is a note, not a problem, since the packs it names
        are mostly not this join's (`join --reseam --ids a,b` solves them). A failed check only warns."""
        try:
            shared()  # puts the pipeline on the path (the runner runs with -I, T-779)
            import seam_record
            res = seam_record.check(self.packs, self.root / "pipeline/borders.json")
        except Exception as e:
            print(f"  warning: seamless factors of the packs not checked: {e}", flush=True)
            return
        self.report["seamless_stale"] = {"packs": seam_record.stale_ids(res), "unrecorded": len(res["unrecorded"])}
        for ln in seam_record.lines(res)[:len(res["stale"])]:
            print("  " + ln, flush=True)
        if res["stale"]:
            print(f"  {len(res['stale'])} packs solved at an old seamless factor (world_run.py join --reseam --ids {','.join(seam_record.stale_ids(res))})", flush=True)

    def market_step(self, ids, L):
        """The join's market and trips step for `ids` (registry order). Its limit grows with the registry,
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
        self.drives(L)
        return ok

    def drives(self, L):
        """T-2054: the routed drives (market_drives.py) for the places the market step added or moved, over the market
        rows it wrote. Each place's searches are cached, so a join routes its new places and their partners within
        ZONE_MAX_KM only. A failure leaves the old table, where a missing place takes the drive rule, so it parks
        nothing and does not stop the freeze."""
        ok, _, tail = self.step("market_drives", ["build", "--jobs", str(self.jobs)], f"{L}.drives.log", threads=1, limit=DRIVES_S)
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
                f"MARKET CORRIDOR FILE NOT MADE (a stale fareBits.json, no drives or a script failure): browsers would refuse it, so loads work the corridors out at the old speed; "
                f"fix it before a publish (again: world_run.py step @corridors): {str(tail)[-300:]}")
            print("PROBLEM: market corridor file not made; see the report's problems", flush=True)

    def market_only(self):
        """T-2777: a failed join's market and trips step again, on its own. The ids are the join's own
        register line (the last `register ... --market --trips` header of --from-log, else of the newest
        `<batch>/join.market.log`), or --ids; the packs lock is held and gates are waited for, as in a join.
        The solves are not redone. Ends with the freeze the failed join skipped."""
        if self.o.get("ids"):
            want = self.o["ids"].split(",")
        else:
            want = self.join_ids(self.o.get("from_log"))
        self.may_start(sim=False)
        with self.start():
            print(f"batch {self.batch}: the market step again for {len(want)} ids; jobs {self.jobs}; logs {self.logs}", flush=True)
            t0 = time.time()
            try:
                self.freeze_sim()
                with self.held("packs", "market step"):
                    self.wait_gates()
                    order = [c["id"] for c in self.registry()["cities"]]
                    gone = [i for i in want if i not in order]
                    if gone:
                        print(f"  not registered now, left out: {' '.join(gone)}", flush=True)
                    ids = sorted((i for i in want if i in order), key=order.index)
                    if not ids:
                        raise SystemExit("none of the ids is registered")
                    ok = self.market_step(ids, self.logs / "join")
                    for i in ids:
                        missing = [x for x in VITE_FILES if not (self.packs / f"{i}{x}").exists()]
                        if missing:
                            self.problem(f"{i}: files a production build copies are missing: {', '.join(missing)}")
                    if ok:
                        self.freeze()
            except RunFault as x:
                self.report["fault"] = str(x)
                print(f"\nRUN FAULT, the market step stops: {x}", flush=True)
            finally:
                self.drop_frozen_sim()
            self.write_report(t0)
            print(f"market step {'ok' if not self.report.get('problems') else 'with problems: ' + '; '.join(self.report['problems'])}"
                  f"; {self.report['seconds']} s", flush=True)
        self.end()

    def reseam_only(self):
        """T-2112: `join --reseam`. seams.py, then the solve units holding a registered pack whose seamless
        factor moved, solved again (--ids a,b names the packs instead of the moved pairs, for a solve that
        failed or a join that listed stale ones), the market step and the freeze. With --dry the pairs and
        units are printed and nothing is written, borders.json included."""
        want = self.o["ids"].split(",") if self.o.get("ids") else None
        if self.o.get("dry"):
            self.logs.mkdir(parents=True, exist_ok=True)
            moved = self.seams(self.logs / "join", dry=True)
            ids = self.reseam_ids(want, moved)
            ok, _, groups = self.step("@groups", ids, self.logs / "join.groups.log", threads=1) if ids else (True, 0, [])
            print(f"{len(ids)} packs: {' '.join(ids)}")
            for u in groups if isinstance(groups, list) else []:
                print(f"  solve unit {u['name']}: {len(u['members'])} members, {len(u.get('fixed', []))} fixed: {' '.join(u['members'][:12])}"
                      f"{' ...' if len(u['members']) > 12 else ''}")
            return
        self.may_start()
        with self.start():
            t0 = time.time()
            L = self.logs / "join"
            print(f"batch {self.batch}: the solves for seamless pairs that moved; jobs {self.jobs}; logs {self.logs}", flush=True)
            self.sim_vs_head()
            try:
                self.freeze_sim()
                self.everyday = self.build_everyday()  # the re-gate's rates test (T-3682); built before the packs lock is held
                with self.held("packs", "seamless solves"):
                    self.wait_gates()
                    moved = self.seams(L)
                    if moved is None:
                        raise RunFault("seams.py failed, so there is no list to solve against; see the log")
                    ids = self.reseam_ids(want, moved)
                    for p in moved:
                        print(f"  moved: {'-'.join(p)}", flush=True)
                    if ids:
                        self.resolve(ids, L)
                        self.freeze()
                    else:
                        print("  no seamless factor moved, nothing to solve", flush=True)
            except RunFault as x:
                self.report["fault"] = str(x)
                print(f"\nRUN FAULT, the solves stop: {x}", flush=True)
            finally:
                self.drop_frozen_sim()
            self.write_report(t0, join=True)
        self.end()

    def join_ids(self, log=None):
        """The id list of a join's market step: the last register header in its log. The newest
        join.market.log of any batch when no log is named."""
        base = (self.root / "artifacts") if self.scratch else (MAPS / "artifacts/trainworld/world_run")
        if log:
            p = Path(log)
        else:
            found = sorted(base.glob("*/join.market.log"), key=lambda q: q.stat().st_mtime)
            if not found:
                raise SystemExit(f"no join.market.log under {base}; name the ids with --ids a,b or the log with --from-log")
            p = found[-1]
        ids = None
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.startswith("### ") and " register " in ln and ln.rstrip().endswith("--market --trips"):
                ids = ln.split(" register ", 1)[1].rsplit(" --market --trips", 1)[0].split()
        if not ids:
            raise SystemExit(f"{p} has no register step header; name the ids with --ids a,b")
        print(f"  ids from {p}: {len(ids)}", flush=True)
        return ids

    def commit_outputs(self, sync_only=False):
        """T-4760, T-5896: commit pipeline files and sync master's game json from the newest freeze (run_commit.py)."""
        if self.scratch:
            return
        fn = run_commit().sync if sync_only else run_commit().commit
        what, problem = fn(self.root, self.batch)
        if problem and problem not in self.report.get("problems", []):
            self.problem(problem)
            print(f"PROBLEM: {problem}", flush=True)
        elif "merge window" in what or "skipped " in what:
            self.problem(f"run commit note: {what}", note=True)

    def freeze(self):
        """T-928, T-5896: freeze the state this join left (pipeline/freeze.py), unless its market step failed or another
        run is live, then sync master's game json from the freeze's copies."""
        others = [p.stem for p in (self.work / "world_run/locks").glob("batch-*.lock")
                  if p.stem != f"batch-{self.batch}" and shared().is_held(p.stem, self.root)]
        why = ("the market step failed" if any(p.startswith("market step failed") for p in self.report.get("problems", [])) else
               f"{' '.join(others)} live" if others else None)
        if why:
            print(f"  not frozen for publishing: {why}", flush=True)
            return
        ok, _, res = self.step("freeze", ["--label", self.batch, "--locked"], self.logs / "freeze.log", threads=1)
        if not ok:
            self.problem(f"freeze failed: {str(res)[-300:]}")
            return
        if isinstance(res, dict) and res.get("carried"):  # zones being rebuilt elsewhere; Run.end judges this run's own rows
            self.problem(f"frozen, {res['carried']}: not publishable until they ship (freeze.py list)", note=True)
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

    def solve(self, u, new, L, again=False):
        """One solve unit's joint solve (`u`: name, members, fixed) in its stage (solve_stage.py), swapped in only when its
        re-gate passes; a kept stage is taken up, not solved again, and a join's unit swapped since is skipped (a reseam's
        never). Returns (parked, retry, held) as solve_failed; a member left without a re-gate result is a run fault (T-773)."""
        g, fixed, name = u["members"], u.get("fixed", []), u["name"]
        if new and solve_stage.done(self.root, u):
            print(f"  joint group {name}: solved before with these packs ({solve_stage.path(self.root, name)}), not again", flush=True)
            return [], [], []
        tag = f"{L}.group-{name}" + ("-again" if again else "")
        print(f"  joint group {name}{' again' if again else ''}: {' '.join(g)} (new: {' '.join(new)})"
              f"{'; fixed: ' + ' '.join(fixed) if fixed else ''}", flush=True)
        self.check_sim()
        # every step runs in the stage, which has no sim/ or cargo target of its own
        env = {"TW_RUN_ROOT": str(solve_stage.tree(self.root, name)), "TW_SIM_DIR": str(self.sim_dir() or self.root / "sim"),
               "TW_CARGO_TARGET_DIR": os.environ.get("TW_CARGO_TARGET_DIR") or str(self.work / "target"),
               "TW_QUIET_S": str(max(int(os.environ.get("TW_QUIET_S", QUIET_S)), 30 * len(g))), **({"TW_EVERYDAY_EXE": str(self.everyday)} if self.everyday else {})}
        state = solve_stage.kept(self.root, u)
        if state:
            print(f"  joint group {name}: {state} in its stage before ({solve_stage.path(self.root, name)}), not solved again", flush=True)
        else:
            self.solve_staged(u, new, tag, env)
        if state != "passed" and (bad := self.regate(u, new, tag, env)):
            return self.solve_failed(u, new, tag, bad, again)
        try:
            n = solve_stage.swap(self.root, u)
        except OSError as x:
            if state and isinstance(x, solve_stage.Conflict):  # a kept stage older than a live change: it is dropped, so solve afresh
                print(f"  joint group {name}: its kept stage is out of date ({x}); solved again", flush=True)
                return self.solve(u, new, L, again)
            raise RunFault(f"joint group {name}: its passed solve did not all go live ({x}); the next run finishes or redoes it")
        print(f"  joint group {name}: passed, {n} files live", flush=True)
        for i in set(g) & {r["id"] for r in self.rows() if r["status"] == "gated"}:  # the re-gate is their verdict now: a fault later leaves them gated as solved
            self.set_row(i, gate_sha=pack_sha(self.packs, i))
        return [], [], []

    def solve_staged(self, u, new, tag, env):
        """`u`'s stage made, its snapshot and pre-solve rates taken and the solve run in it, recorded "solved"; a fault drops it."""
        g, fixed, name = u["members"], u.get("fixed", []), u["name"]
        try:
            solve_stage.make(self.root, u)
        except OSError as x:
            raise RunFault(f"joint group {name}: its stage was not made ({x}); the live packs are untouched")
        import intercity
        # the re-gate's baseline: the packs just before this solve, and the rates (a member already outside them is not its doing, T-3682)
        rates = [("pre-solve rates", "pack_gate", ["rates", ",".join(g), "--to", str(solve_stage.rates_before(self.root, name))])] if self.everyday else []
        steps = [("snapshot", "pack_gate", ["snapshot", str(solve_stage.snapshot(self.root, name))]), *rates, ("merge_cells", "merge_cells", g + ["--undo"]),
                 ("intercity", "intercity", ["--solve", ",".join(g), "--name", name] + (["--fixed", ",".join(fixed)] if fixed else [])),
                 ("merge_cells", "merge_cells", g)]
        for what, mod, args in steps:
            # nothing else runs during the join: each step takes every core, and a big unit's solve the long limit
            solo = mod == "intercity"
            ok, _, tail = self.step(mod, args, f"{tag}.log", threads=1 if what == "snapshot" else None, env=env,
                                    big=solo and len(g) > 100)
            if not ok:
                solve_stage.drop(self.root, [], name=name)
                self.check_sim()  # intercity builds from the sim copy
                err = step_compile_error(f"{tag}.log", tail)
                why = (f"{what} failed because sim/ did not compile ({err})" if err else
                       f"{what} {tail}" if solo and str(tail).startswith("stopped after") else
                       next((ln for ln in str(tail).splitlines() if intercity.UNSETTLED in ln), None) or
                       f"{what} failed: {str(tail)[-300:]}")
                raise RunFault(f"joint group {name}: {why}; the live packs are untouched and its new packs "
                               f"({' '.join(new)}) stay registered for the next run (see {tag}.log)")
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
        self.check_sim()  # the junctions going during the re-gate leave its rates test reading nothing (T-613)
        none = [i for i in g if not (gd / f"{i}.json").exists()]
        if none:
            raise RunFault(f"joint group {name}: the re-gate {'crashed' if not ok else 'ended'} with no result for "
                           f"{' '.join(none)} ({str(tail)[-300:]}); the live packs are untouched, the solve is kept for "
                           f"the next run and its new packs ({' '.join(new)}) stay registered (see {tag}.gate.log)")
        res = {i: json.loads((gd / f"{i}.json").read_text(encoding="utf-8")) for i in g}
        bad = {i: ", ".join(f"{c['name']} {c.get('value')}" for c in r["checks"] if c["status"] == "FAIL")
               for i, r in res.items() if r["verdict"] != "ship"}
        if not bad:
            solve_stage.mark(self.root, name, "passed")
        return bad

    def solve_failed(self, u, new, tag, bad, again):
        """A re-gate FAIL of `u`: its stage dropped, the live packs as they were. (parked, retry, held): when only new
        members FAIL, those park and `retry` (the other new ones) go to a second solve without them; when an older
        member FAILs, every new member is held gated; on the second solve the FAILed new members park, the rest held."""
        g, name = u["members"], u["name"]
        solve_stage.drop(self.root, [], name=name)
        fail = "after the joint solve " + "; ".join(f"{i}: {v}" for i, v in bad.items())
        if not new:  # a solve of shipped packs again (resolve): nothing to park, so say it
            self.problem(
                f"joint group {name} ({' '.join(g)}) solved again and not kept: {fail[:300]} "
                f"(again: world_run.py join --reseam --ids {','.join(g)})")
            return [], [], []
        if not (set(bad) <= set(new)):  # an older member failed: never park new rows or halt the queue for it (T-5930)
            self.problem(f"joint group {name} ({' '.join(g)}): older member(s) failed re-gate ({fail[:300]}); not kept, "
                         f"{' '.join(new)} left gated (see {tag}.gate.log)")
            return [], [], list(new)
        parked = [i for i in new if i in bad]
        rest = [i for i in new if i not in parked]
        self.unregister(parked)
        for i in parked:
            self.park(i, f"joint group {g[0]} ({' '.join(g)}): after the joint solve: {bad[i]}"[:600])
        if again:
            if rest:  # second solve failed on some new members: never park or ship the passing ones (T-5930)
                self.problem(f"joint group {name} ({' '.join(g)}): second solve failed on {' '.join(parked)} (parked); "
                             f"not kept, {' '.join(rest)} left gated (see {tag}.gate.log)")
            return parked, [], rest
        return parked, rest, []

    # ---------------------------------------------------------------- clean up and report

    def clean_finished(self, asked):
        """T-5888: at the end, the .osm.pbf files and the OSM caches runs made (those there before stay, and the small
        .admin.fgb) of each extract whose rows asked of this run all ended shipped or parked (osm_sweep.finished): a run
        stopped or faulted keeps them for the next, as does an extract a run holds, a live run's row or a queued job
        uses, and in a scratch tree one any row of the real plan uses (data/raw is the real tree's). Each is judged
        again holding its extract lock, so no run starts reading it while it goes."""
        def finished():
            now = {r["id"]: r for r in self.rows()}
            return osm_sweep.finished([now[i] for i in asked if i in now], list(now.values()), osm_sweep.main_tree(REAL), self.claimed, self.packs)
        real = {e for r in shared().read_json(REAL / "pipeline/world_plan.json")["metros"] for e in r.get("extracts", [])} if self.scratch else set()
        gone = []
        for e in [e for e in finished() if e not in real]:
            lock = "extract-" + e.replace("/", "_")
            if shared().is_held(lock, REAL):
                continue
            with self.held(lock, "clean up", root=REAL):
                if e in finished():
                    gone += osm_sweep.remove(OSM, [e], self.made())
                    self.made(drop=[e])
        if gone:
            print(f"  downloads of the run's finished extracts deleted: {', '.join(gone)}", flush=True)

    def write_report(self, t0, join=False, stopped=False):
        """The batch's end: its time since t0 (a join's all join time), the run commit, then report.txt and report.json."""
        self.report.update(seconds=round(time.time() - t0), stopped=stopped)
        if join:
            self.report["join_seconds"] = self.report["seconds"]
        self.commit_outputs()
        text = run_report.text(self.report, {r["id"]: r for r in self.rows()}, self.jobs)
        print("\n" + text, flush=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        (self.logs / "report.txt").write_text(text + "\n", encoding="utf-8")
        (self.logs / "report.json").write_text(json.dumps(self.report, indent=1, ensure_ascii=False), encoding="utf-8")


def status(root):
    run_report.status(root, REAL)


def parse(argv):
    o = {}
    flags = {"--no-browser": "no_browser", "--keep-downloads": "keep_downloads", "--no-join": "no_join",
             "--build-only": "build_only", "--market-only": "market_only",
             "--reseam": "reseam", "--dry": "dry", "--dry-run": "dry_run"}
    valued = {"--ids": "ids", "--from-log": "from_log", "--rows": "rows", "--countries": "countries", "--limit": "limit", "--jobs": "jobs",
              "--port": "port", "--root": "root", "--workers": "workers", "--coarse": "coarse", "--rebuild": "rebuild",
              "--origins": "origins", "--retry-unchanged": "retry_unchanged", "--batch": "batch"}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in flags:
            o[flags[a]] = True
        elif a in valued:
            o[valued[a]] = argv[i + 1]
            i += 1
        else:
            raise SystemExit(f"unknown argument {a}\n{__doc__}")
        i += 1
    return o


def run_cli(cmd, opts):
    """Run `run` or `join` and send its one end message in finally (T-6037)."""
    r, code, err = Run(opts), 0, None
    try:
        (r.go if cmd == "run" else r.join_only)()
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
    opts = parse(sys.argv[2:])
    if cmd == "plan":
        Run(opts).dry()
    elif cmd in ("run", "join"):
        run_cli(cmd, opts)
    elif cmd == "mark-gated":
        Run(opts).mark_gated()
    elif cmd == "status":
        status(opts.get("root"))
    elif cmd == "sweep-osm":
        osm_sweep.run(Run(opts).rows(), REAL, OSM, go=not opts.get("dry_run"))
    else:
        raise SystemExit(__doc__)
