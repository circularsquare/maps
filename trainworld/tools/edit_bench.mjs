// T-4139: the edit bench. One fixed set of edits replayed on a real save in a real game (checks/lib/play.mjs: the
// real toolbar, pointer and panels), each timed from the input to the frame that shows it, on cores claimed and
// pinned, so two builds can be compared and two runs of one build agree. Every edit-speed task reports its numbers
// before and after. How to read it: notes/T-4139.md.
//
//   node trainworld/tools/edit_bench.mjs [--url http://127.0.0.1:PORT/] [--save asia|nyc|<file>[,..]] [--runs 3]
//        [--calculating] [--no-ledger] [--label L] [--compare <hash or run id>] [--only a,b] [--cores 4] [--list lines|stations]
//        [--baseline] [--dist <perf build folder>] [--steps] [--ready <seconds>]
//   --ready sets the wait for a game to open, independently of the wait for final trips.
//   --only stop,burst   single stops then running-clock bursts with a step split (also for singles with --steps)
//   --only rebuildquote   the Rebuild quote of the 500 built pieces nearest Tokyo at level +1 (T-6959; run it on the Asia save)
//   --dist requires a perf build with T-6758 and serves it instead of starting Vite. --build overrides its label and commit.
//
//   Without --url it times this tree's own app, on a Vite it starts on a free port and stops at the end.
//   Inside .tw-trees/<name>/ --runs defaults to 1, the save to nyc, and a run is diffed against master's stored lines
//   (editbench/baseline.json) by itself, a lone sample against the baseline's first (T-4293). Only the main tree writes
//   the baseline, with --baseline (replaces the file with this run's lines). A run with more than 4 other cores claimed at its start
//   or end is stamped NOISY (n) on its lines.
//
//   (default)        paused clock, trips final first: the edits' own wait
//   --calculating    also a second pass (`--calculating only`: just that pass) in a game opened with the demand cache missing
//                    (T-4151: `?perfOff=nocache<n>`, a made-up flag that is part of the cache key), so its trips are
//                    calculated from the load on and the edits are made while that goes on. The pass logs when the trips
//                    went final (`finalAtS`, seconds from the game's start; null: still calculating at the end); edits
//                    after that moment ran quiet.
//   --compare <hash or run id> the change per action against one run: the run id (printed at the end of a run, in the ledger's `run`) or the newest run of that build hash; only that run's lines are read
//   --show [hash or run id]    print one run's table from the ledger, no run (the newest run without an argument)
//   --steps          each edit's steps, ms from the input: posted, word, drawn ahead, rows, network in, taken, drawn (T-4097);
//                    T-4240: also the worker's laps for the state and its trips (a DEV build's `timing`; `fromApply` counts from
//                    the follow-up's first edit; T-4456: the board lap's parts, `sync ensure keys shares assemble` ms, `sharesN`
//                    `accountsN` counts and `shape`), trips in, the page's take and setNetwork, its long tasks, and a second
//                    station's steps (logged, not counted); T-4281: per click of the click run, how long it waited in the
//                    worker before its apply (`queued`) and the worker's tasks in that wait (`behind`, ms each); T-4442: and
//                    the page's side from the press to the confirm (`pageLong`, its long tasks; `page`, what it sent, got, took)
//
// Actions (times in ms, median of --runs repeats; shows = the first frame that changes, built = the frame that
// draws the edit as built): ghost trail (px the drawn ghost trails the pointer at a steady speed, and the answer
// time of each move), a track piece, a station, Construct a line, a stop click (removed, added back), undo
// after a stop click (--only undo or reorder), deleting a line, and a click run (T-4267: four stations pressed 0.3 s apart on a line's track, 0.2-0.8 of a stretch clear of stations; each
// click's confirm is its press to the worker's word or refusal in the page, a press that tries several spots timed by
// the try that decided it (its edits found by the press's naming ticket), the first click apart from the later ones,
// which wait on the ones before), and Double up's price on the selection bar for a pick of the save's 20 longest runs of
// double track (doubleprice, T-4542: its questions to the worker timed post to answer, summed and the slowest, and the
// pick to the last answer). The ledger is the main tree's notes/edit-ledger.jsonl, from any tree.
//
// Steady numbers: it claims cores in the root ledger (cores.py) and pins the Chrome and its workers to them, holds
// a lock so two benches never run together, and records how busy those cores were before it started (`loaded`).
import { spawn, spawnSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync, unlinkSync } from 'node:fs';
import { cpus } from 'node:os';
import { setReadyWait } from '../checks/lib/ready.mjs';
import { join, resolve } from 'node:path';
import { TREE, MAPS, TREE_NAME, refuseReferenceInTree, noiseWatch, claim, release, median, r1, sleep, readDistIdentity, serveBenchDist } from './bench_gate.mjs';

const LEDGER = join(MAPS, 'trainworld', 'notes', 'edit-ledger.jsonl');
const HOME = join(MAPS, 'artifacts', 'trainworld', 'editbench');
const LOCK = join(HOME, 'bench.lock');
const BASELINE = join(HOME, 'baseline.json');                           // master's lines of one run

const SAVES = {
  asia: join(MAPS, 'artifacts', 'trainworld', 't3600-asianita-1852.save'),
  nyc: join(TREE, 'trainworld', 'T-007-real-nyc.save'),
};

const args = process.argv.slice(2);
const opt = (k, d) => { const i = args.indexOf('--' + k); return i < 0 ? d : (args[i + 1] === undefined || args[i + 1].startsWith('--') ? true : args[i + 1]); };
const pct = (a, p) => { const s = a.filter((x) => typeof x === 'number' && !Number.isNaN(x)).sort((x, y) => x - y); if (!s.length) return null; return s[Math.min(s.length - 1, Math.max(0, Math.ceil(p * s.length) - 1))]; };
const git = (...a) => spawnSync('git', ['-C', TREE, ...a], { encoding: 'utf8', windowsHide: true }).stdout?.trim() ?? '';
const log = (...a) => console.log(...a);

// ------------------------------------------------------------------------------------------ cores, lock, load

const alive = (pid) => { try { process.kill(pid, 0); return true; } catch (e) { return e.code === 'EPERM'; } };

/** one bench at a time: waits (up to 40 minutes) for a live holder, takes over a dead one's lock */
async function takeLock() {
  mkdirSync(HOME, { recursive: true });
  const until = Date.now() + 40 * 60000;
  for (;;) {
    let holder = null;
    try { holder = JSON.parse(readFileSync(LOCK, 'utf8')); } catch { /* none */ }
    if (!holder || !alive(holder.pid)) break;
    if (Date.now() > until) throw new Error('another edit bench (pid ' + holder.pid + ') held the lock for 40 minutes');
    log('waiting for the edit bench of pid ' + holder.pid + ' (' + holder.what + ')');
    await sleep(15000);
  }
  writeFileSync(LOCK, JSON.stringify({ pid: process.pid, what: opt('label', git('rev-parse', '--short=8', 'HEAD')), at: new Date().toISOString() }));
  const drop = () => { try { if (JSON.parse(readFileSync(LOCK, 'utf8')).pid === process.pid) unlinkSync(LOCK); } catch { /* gone */ } };
  process.on('exit', drop);
  return drop;
}

const coreTimes = () => cpus().map((c) => ({ ...c.times }));
/** busy percent of the given core numbers between two snapshots */
function busyOn(a, b, cores) {
  let busy = 0, all = 0;
  for (const i of cores) {
    const d = Object.fromEntries(Object.keys(a[i]).map((k) => [k, b[i][k] - a[i][k]]));
    const t = d.user + d.nice + d.sys + d.irq + d.idle;
    busy += t - d.idle; all += t;
  }
  return all ? Math.round((100 * busy) / all) : 0;
}

/** The game's Chrome runs above normal priority on its own cores, so the below-normal builds and checks other sessions
 * leave on the same cores take a smaller share of them (win_pin.py pins heavy tools below normal; an interactive
 * session's light children run at normal priority on cores 2-15). */
function boost(profile) {
  const ps = "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($env:TW_BOOST) } | ForEach-Object { try { (Get-Process -Id $_.ProcessId -ErrorAction Stop).PriorityClass = 'AboveNormal' } catch {} }";
  const go = () => { try { spawn('powershell', ['-NoProfile', '-NonInteractive', '-Command', ps], { windowsHide: true, stdio: 'ignore', env: { ...process.env, TW_BOOST: profile.replace(/\//g, '\\') } }).on('error', () => {}); } catch { /* best effort */ } };
  go();
  return setInterval(go, 5000);
}

// ------------------------------------------------------------------------------------------ in the page

/** Installed once per game. Stamps what the edit path does, in page time: inputs, messages both ways, the state
 * taken, the renderer's calls and the frames drawn. Each wrap checks that the thing is there, so a build that has
 * renamed one loses that mark and no more. */
function INSTALL() {
  if (window.__eb) return;
  const eb = window.__eb = { ev: [], long: [], ptr: null, ghost: null, ghostDrawn: null, answers: [], trail: [], trailOn: false, dirty: false };
  // the page's long tasks (--steps), kept apart: they arrive after the fact
  try { new PerformanceObserver((l) => { for (const e of l.getEntries()) eb.long.push({ t: e.startTime, ms: e.duration }); }).observe({ type: 'longtask' }); } catch { /* none */ }
  const now = () => performance.now();
  const push = (k, o = {}) => { eb.ev.push({ t: now(), k, ...o }); eb.dirty = true; };
  const tw = window.tw, c = tw.client, r = tw.renderer;
  const edits = new Map();
  eb.mark = (step) => {
    eb.step = step;
    eb.requests = [];
    return eb.ev.length;
  };
  eb.mark('setup');
  if (typeof c.post === 'function') {
    const post = c.post.bind(c);
    c.post = (msg, tr) => {
      if (msg.kind !== 'epoch') push('post', { kind: msg.kind, op: msg.op?.op, seq: msg.seq, q: msg.q?.what, ticket: msg.op?.ticket, station: msg.op?.station });
      if (msg.kind === 'edit') {
        edits.set(msg.seq, { step: eb.step, seq: msg.seq, edit: msg.op });
        eb.requests.push(msg);
      }
      // Price queries can trial a rail change without ever posting an edit.
      else if (msg.kind === 'query' || (msg.kind.startsWith('preview') && msg.kind !== 'previewStale')) eb.requests.push(msg);
      return post(msg, tr);
    };
  }
  if (typeof c.arrive === 'function') {
    const arrive = c.arrive.bind(c);
    c.arrive = (msg) => {
      if (msg.kind === 'edited') push('arrive', { kind: 'edited', seq: msg.seq, ok: msg.ok, ms: msg.ms, issues: msg.ok ? undefined : msg.issues });
      else if (msg.kind === 'applied') push('arrive', { kind: 'applied', seq: msg.seq, noNet: msg.noNet });
      // The client can defer these breaks until a paint, and play polls even later. Keep the
      // context on each example so the banner's worst still points to its own edit.
      else if (msg.kind === 'invariants') {
        const applied = edits.get(eb.ev.findLast((e) => e.kind === 'applied')?.seq);
        const context = { step: eb.step, applied, requests: eb.requests.slice() };
        for (const b of msg.breaks) if (!b.opening) b.bench = context;
      }
      else if (msg.kind === 'state') { const s = msg.state; push('arrive', { kind: 'state', rows: !!s.rows, net: !!s.net, service: !!s.service, ms: s.ms, timing: msg.timing }); }
      // (--steps: no frame is owed for these)
      else if (msg.kind === 'trips') eb.ev.push({ t: now(), k: 'trips', boardMs: msg.boardMs, timing: msg.timing });
      else if (msg.kind === 'snapshot') eb.ev.push({ t: now(), k: 'snapshot' });
      return arrive(msg);
    };
  }
  if (typeof c.takeStateNow === 'function') {
    const tsn = c.takeStateNow.bind(c);
    c.takeStateNow = (msg) => { const t = now(); try { return tsn(msg); } finally { push('take', { ms: now() - t, rows: !!msg.state?.rows, net: !!msg.state?.net }); } };
  }
  for (const m of ['setNetwork', 'setService', 'keepPreviewAsPlaced', 'addPlaced', 'setTrips', 'flushStaged']) {
    if (typeof r[m] !== 'function') continue;
    const f = r[m].bind(r);
    r[m] = (...a) => { const t = now(); try { return f(...a); } finally { push('r.' + m, { ms: now() - t }); } };
  }
  // T-4145: an edit drawn ahead of the network (game/pending.ts); `build` false is a network clearing it, not a show
  if (typeof r.setAhead === 'function') {
    const sa = r.setAhead.bind(r);
    // (only a model that draws something: one emptied by a refusal or a network is no show)
    const drawsSome = (m) => m.lines.size || m.hideEdges.size || m.edges.size || m.hideStations.size || m.stations.length || m.colours.size || m.track.length || m.lineStrokes.length || m.hideLines?.size || m.rawStations?.length;
    r.setAhead = (m, build = true) => { const t = now(); try { return sa(m, build); } finally { if (build && drawsSome(m)) push('r.setAhead', { ms: now() - t }); } };
  }
  if (typeof r.stage === 'function') {
    const st = r.stage.bind(r);
    r.stage = (v, at, put, lf) => { push('r.stage', { v }); return st(v, at, () => { const t = now(); put(); push('r.staged', { ms: now() - t }); }, lf); };
  }
  if (typeof r.draw === 'function') {
    const draw = r.draw.bind(r);
    r.draw = (...a) => {
      const t = now();
      try { return draw(...a); } finally {
        eb.ghostDrawn = eb.ghost;
        if (eb.dirty) { eb.dirty = false; eb.ev.push({ t, k: 'draw', ms: now() - t }); }
      }
    };
  }
  for (const typ of ['pointerdown', 'keydown']) addEventListener(typ, (e) => eb.ev.push({ t: e.timeStamp, k: 'input', typ, key: e.key }), true);
  addEventListener('pointermove', (e) => { eb.ptr = { t: e.timeStamp, x: e.clientX, y: e.clientY }; }, true);
  const tl = tw.tools;
  if (tl && typeof tl.showPreview === 'function') {
    const sp = tl.showPreview.bind(tl);
    tl.showPreview = (a, key) => { const p = a?.pts; if (p && p.length >= 6) eb.ghost = { x: p[p.length - 3], y: p[p.length - 2] }; return sp(a, key); };
  }
  if (typeof c.preview === 'function') {
    const pv = c.preview.bind(c);
    c.preview = (req, cb) => { const t = now(); return pv(req, (a) => { eb.answers.push({ t, ms: now() - t }); return cb(a); }); };
  }
  // T-4147: an edit's guess drawn in a panel or the bus layer is a show too (game/pending.ts bumps its version for each)
  let first = true;
  tw.pendingVersion.subscribe(() => {
    if (first) { first = false; return; }
    push('r.setAhead', { ms: 0 });
    requestAnimationFrame(() => eb.ev.push({ t: now(), k: 'draw', ms: 0 }));
  });
  eb.trailStart = () => {
    eb.trail = []; eb.answers = []; eb.ghost = null; eb.ghostDrawn = null; eb.trailOn = true;
    const loop = () => {
      if (!eb.trailOn) return;
      const p = eb.ptr, g = eb.ghostDrawn;
      if (p && g) {
        const rect = tw.map.getCanvas().getBoundingClientRect();
        const [sx, sy] = tw.tools.screen(g.x, g.y);
        eb.trail.push({ t: now(), d: Math.hypot(rect.left + sx - p.x, rect.top + sy - p.y) });
      }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  };
  eb.trailStop = () => { eb.trailOn = false; return { trail: eb.trail, answers: eb.answers, lastMove: eb.ptr?.t ?? null }; };
  /** resolves when the client has nothing in flight and no edit-path event happened for quietMs (or after maxMs: -1) */
  eb.quiet = async (maxMs = 25000, quietMs = 1500, burstStart) => {
    const t0 = now();
    let cursor = burstStart, last = t0, owed = null;
    while (now() - t0 < maxMs) {
      await new Promise((res) => setTimeout(res, 100));
      if (cursor === undefined) last = eb.ev.findLast((e) => e.k !== 'input')?.t ?? 0;
      // With the clock running the panel polls today every 250 ms, marking even unrelated draws.
      // A stop answer can precede its network by seconds, and one network can cover several words.
      else for (; cursor < eb.ev.length; cursor++) {
        const e = eb.ev[cursor];
        if (e.kind === 'applied' && !e.noNet) owed = 'r.setNetwork';
        else if (e.k === owed) owed = owed === 'r.setNetwork' ? 'draw' : null;
        else if (e.kind !== 'edit' && e.kind !== 'edited' && e.kind !== 'applied' && !(e.k === 'take' && (e.rows || e.net))) continue;
        last = e.t;
      }
      if (!owed && (c.pending?.size ?? 0) === 0 && now() - last > quietMs) return Math.round(now() - t0);
    }
    return -1;
  };
}

// ------------------------------------------------------------------------------------------ reading the events

/** one record per edit message: input to the frames that show it; `long`: the page's long tasks, for --steps */
function editsOf(ev, long = [], burst = false) {
  const out = [];
  const r0 = (x) => (x == null ? null : Math.round(x));
  for (const [i, p] of ev.entries()) {
    if (!(p.k === 'post' && p.kind === 'edit')) continue;
    const inp = ev.slice(0, i).reverse().find((e) => e.k === 'input' && e.t <= p.t && (burst || p.t - e.t < 3000));
    const t0 = inp?.t ?? p.t;
    const after = (j, pred) => { for (let k = j; k < ev.length; k++) if (pred(ev[k])) return k; return -1; };
    const frameAfter = (k) => { if (k < 0) return null; const d = ev[after(k, (e) => e.k === 'draw')]; return d ? d.t + (d.ms ?? 0) - t0 : null; };
    const placed = after(i, (e) => e.k === 'r.keepPreviewAsPlaced' || e.k === 'r.addPlaced');
    // (an edit shown ahead is drawn at its click, before its message)
    const aheadAt = after(inp ? ev.indexOf(inp) : Math.max(0, i - 6), (e) => e.k === 'r.setAhead' && e.t >= t0 - 30);
    const ans = after(i, (e) => e.k === 'arrive' && e.kind === 'edited' && e.seq === p.seq);
    const word = after(i, (e) => e.k === 'arrive' && e.kind === 'applied' && e.seq === p.seq);
    // Earlier edits can still send states until this edit's word. Several words can share the next state.
    const start = word >= 0 ? word : i;
    const rowsIn = after(start, (e) => e.k === 'arrive' && e.rows);
    const take = after(start, (e) => e.k === 'take' && e.rows);
    const netIn = after(start, (e) => e.k === 'arrive' && e.net);
    const netTake = after(start, (e) => e.k === 'take' && e.net);
    const noop = p.op === 'finalizeLineCrossovers' && ev[word]?.noNet;
    const net = noop ? -1 : after(start, (e) => e.k === 'r.setNetwork' || e.k === 'r.setService' || e.k === 'r.staged');
    const rows = frameAfter(take), built = frameAfter(net), drawnAhead = aheadAt >= 0 && (net < 0 || aheadAt < net) ? frameAfter(aheadAt) : null;
    // (T-4210: the track tool's stand-in for a placed segment is drawn ahead too)
    const standIn = [frameAfter(placed), drawnAhead].filter((x) => x != null).reduce((m, x) => Math.min(m, x), Infinity);
    const shows = [standIn, rows, built, drawnAhead].filter((x) => x != null && Number.isFinite(x));
    out.push({ op: p.op, station: p.station, noNet: ev[word]?.noNet, ...(burst ? { press: inp?.t } : {}),
      rowsIn: rowsIn >= 0 ? r0(ev[rowsIn].t - t0) : null, seq: p.seq, post: r0(p.t - t0), answer: ans >= 0 ? r0(ev[ans].t - t0) : null, ok: ans >= 0 ? ev[ans].ok : null,
      standIn: Number.isFinite(standIn) ? r0(standIn) : null, rows: r0(rows), built: r0(built), shows: shows.length ? r0(Math.min(...shows)) : null, work: ans >= 0 ? ev[ans].ms ?? null : null,
      // the steps between (T-4097): the edit's word in, the drawn-ahead frame, the network's state in and taken
      word: word >= 0 ? r0(ev[word].t - t0) : null, ahead: r0(drawnAhead), netIn: netIn >= 0 ? r0(ev[netIn].t - t0) : null, netTake: netTake >= 0 ? r0(ev[netTake].t - t0) : null,
      ...(STEPS || burst ? stepDetail(ev, long, i, t0, netIn, netTake, built) : {}) });
  }
  return out;
}

const STEPS = !!opt('steps', false);
/** --steps: what the worker's state and trips say of their own time (DEV builds), the page's take and network, and the
 * page's long tasks between the input and the built frame */
function stepDetail(ev, long, i, t0, netIn, netTake, built) {
  const r0 = (x) => (x == null ? null : Math.round(x));
  const after = (j, pred) => { for (let k = Math.max(0, j); k < ev.length; k++) if (pred(ev[k])) return k; return -1; };
  const trips = after(netIn, (e) => e.k === 'trips');
  const setNet = netIn < 0 ? -1 : after(netIn, (e) => e.k === 'r.setNetwork');
  const snap = after(i, (e) => e.k === 'snapshot');
  const end = t0 + (built ?? 0);
  const round = (o) => o && Object.fromEntries(Object.entries(o).map(([k, v]) => [k, typeof v === 'number' ? Math.round(v * 10) / 10 : v]));
  return {
    stateMs: netIn >= 0 ? ev[netIn].ms ?? null : null, stateTiming: netIn >= 0 ? round(ev[netIn].timing) : null,
    tripsIn: trips >= 0 ? r0(ev[trips].t - t0) : null, tripsTiming: trips >= 0 ? round({ ...(ev[trips].timing ?? {}), boardMs: ev[trips].boardMs }) : null,
    takeMs: netTake >= 0 ? r0(ev[netTake].ms) : null, setNetMs: setNet >= 0 ? r0(ev[setNet].ms) : null,
    snapIn: snap >= 0 ? r0(ev[snap].t - t0) : null,
    long: long.filter((x) => x.t + x.ms >= t0 && x.t <= end).map((x) => [r0(x.t - t0), r0(x.ms)]),
  };
}

// ------------------------------------------------------------------------------------------ the game and its places

/** Places that depend on the save, from the save itself: a stretch of open ground off the end of its biggest rail
 * line (the same on every run of one save), and that line's stops. */
function PLACES(burst) {
  const s = window.tw.world.value.save, w = window.tw.world.value;
  const byId = new Map(s.stations.map((x) => [String(x.id), x]));
  const km = (a, b) => Math.hypot((b.lng - a.lng) * Math.cos(a.lat * Math.PI / 180), b.lat - a.lat) * 111;
  const rail = s.lines.filter((l) => !(l.bus || l.ferry || l.kind === 'bus' || l.kind === 'ferry' || w.lineStats?.[l.id]?.bus));
  const L = rail.sort((a, b) => b.stops.length - a.stops.length || a.id - b.id)[0];
  const ends = [[L.stops.at(-1), L.stops.at(-2)], [L.stops[0], L.stops[1]]].map(([e, p]) => ({ e: byId.get(String(e)), p: byId.get(String(p)) }));
  const crowd = (st) => s.stations.filter((b) => km(st, b) < 3).length;
  ends.sort((a, b) => crowd(a.e) - crowd(b.e) || a.e.id - b.e.id);
  const { e: E, p: P } = ends[0];
  const kx = 1 / (111 * Math.cos(E.lat * Math.PI / 180)), ky = 1 / 111;
  let dx = (E.lng - P.lng) / kx, dy = (E.lat - P.lat) / ky; const dl = Math.hypot(dx, dy); dx /= dl; dy /= dl;
  const rot = (a) => [dx * Math.cos(a) - dy * Math.sin(a), dx * Math.sin(a) + dy * Math.cos(a)];
  const at = (o, v, d) => [o[0] + v[0] * d * kx, o[1] + v[1] * d * ky];
  const e0 = [E.lng, E.lat], u = rot(Math.PI / 3), perp = rot(Math.PI / 2);
  const sites = Array.from({ length: 16 }, (_, k) => k).map((k) => {
    const p0 = at(at(e0, u, 2.0), perp, 1.4 * k);
    const pts = [0, 1, 2].map((i) => at(p0, [dx, dy], 0.85 * i));
    const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    return { pts, st: [mid(pts[0], pts[1]), mid(pts[1], pts[2])] };
  });
  const n = L.stops.length;
  const pick = (i) => { const st = byId.get(String(L.stops[i])); return { id: st.id, name: st.name, lng: st.lng, lat: st.lat }; };
  const lineOf = (l) => ({ num: l.num, name: l.name, n: l.stops.length, id: l.id });
  const candidates = [];
  if (burst) {
    // Keep the comparison sample consistent with the runs that picked rows by title.
    const names = new Map();
    for (const l of s.lines) names.set(l.name, (names.get(l.name) ?? 0) + 1);
    for (const l of rail) if (l !== L && names.get(l.name) === 1 && l.stops.length >= 6 && w.lineStats[l.id]?.status === 'running')
      candidates.push({ ...lineOf(l), stops: l.stops });
    candidates.reverse();
  }
  return { line: lineOf(L), candidates, top: rail.slice(0, 3).map((l) => l.stops.length), stations: byId.size, sites, ghost: at(at(e0, u, 2.0), perp, -1.6), mid: pick(n >> 1) };
}

/** T-4267: up to `n` built edges on running rail lines other than `skip` (the line the stop actions use) with a stretch
 * `minM`–`maxM` m clear of stations and at least `minTracks` tracks (`from`, `to`: its ends as fractions of the edge),
 * those on the most lines first. */
function CLICK_EDGES([n, skip, minM = 3000, maxM = 8000, minTracks = 1]) {
  const w = window.tw.world.value, s = w.save, edges = new Map(w.edges.map((e) => [e.id, e])), on = new Map();
  for (const l of s.lines) for (const p of w.lineStats[l.id]?.path ?? []) on.set(p >> 1, (on.get(p >> 1) ?? new Set()).add(l.id));
  // T-4521: stations inside a piece (tw/track's anchors, T-4037), by piece, as fractions along its drawn track; master
  // cuts a piece at each station, so there the whole piece is clear
  const tk = window.tw.tools, map = window.tw.map, inside = new Map();
  for (const nd of w.nodes.values()) if (nd.anchor !== undefined && nd.platform > 0) (inside.get(nd.anchor) ?? inside.set(nd.anchor, []).get(nd.anchor)).push(nd);
  const fracOf = (id, nd) => {
    const pts = tk.pickNet?.edgePts.get(id);
    if (!pts || pts.length < 6) return null;
    const q = map.project([nd.lng, nd.lat]);
    let total = 0, best = Infinity, at = 0;
    for (let k = 0; k + 5 < pts.length; k += 3) {
      const [x0, y0] = tk.screen(pts[k], pts[k + 1]), [x1, y1] = tk.screen(pts[k + 3], pts[k + 4]);
      const dx = x1 - x0, dy = y1 - y0, l2 = dx * dx + dy * dy, l = Math.sqrt(l2), t = l2 ? Math.max(0, Math.min(1, ((q.x - x0) * dx + (q.y - y0) * dy) / l2)) : 0;
      const d = (x0 + t * dx - q.x) ** 2 + (y0 + t * dy - q.y) ** 2;
      if (d < best) best = d, at = total + t * l;
      total += l;
    }
    return total ? at / total : null;
  };
  const out = [];
  for (const l of s.lines) {
    const st = w.lineStats[l.id];
    if (l.id === skip || st?.status !== 'running' || st.bus) continue;
    for (const p of st.path ?? []) {
      const e = edges.get(p >> 1), a = e && w.nodes.get(e.a), b = e && w.nodes.get(e.b);
      if (!e || !a || !b || !e.built || e.tracks < minTracks || out.some((x) => x.id === e.id)) continue;
      // the longest stretch of the piece between its ends and the stations inside it, 3-8 km as master's pieces are
      const cuts = [0, ...(inside.get(e.id) ?? []).map((nd) => fracOf(e.id, nd)), 1];
      if (cuts.some((f) => f === null)) continue;
      cuts.sort((x, y) => x - y);
      let from = 0, to = 0;
      for (let i = 1; i < cuts.length; i++) if (cuts[i] - cuts[i - 1] > to - from) [from, to] = [cuts[i - 1], cuts[i]];
      const m = (to - from) * e.lengthM;
      if (m < minM || (maxM > 0 && m > maxM)) continue;
      out.push({ id: e.id, lines: on.get(e.id)?.size ?? 1, from, to, mid: [(a.lng + b.lng) / 2, (a.lat + b.lat) / 2] });
    }
  }
  return out.sort((x, y) => y.lines - x.lines || x.id - y.id).slice(0, n);
}
/** T-4294: what Edit stops holds at page px (x, y): the line its markers are for, the station a press there picks and its
 * tier, and station `mid`'s tier and marker (its distance from the point, CSS px) */
function STOP_WHY([x, y, mid]) {
  const k = window.tw.tools.stops, r = window.tw.map.getContainer().getBoundingClientRect();
  if (!k) return null;
  const px = x - r.left, py = y - r.top, at = k.pick(px, py), m = k.marks.get(String(mid));
  const st = (id) => id === null ? null : { id, name: k.names.get(id) ?? null, tier: k.tiers.get(id) ?? 'none' };
  return { line: k.line ? { num: k.line.num, name: k.line.name } : null, picked: st(at), mid: { ...st(String(mid)), shown: !!m?.shown, px: m?.shown ? Math.round(Math.hypot(m.x - px, m.y - py)) : null } };
}
/** T-4267: each pressed station's times from its press (the presses in order, as the station tool keeps them): its
 * edit posted, the worker's word or refusal in (confirm), and its answer. A press can post several edits, one per spot
 * the station tool tries until one is taken (`firstAccepted`), each sent after the one before is answered; they share
 * the press's naming ticket, so a press is its ticket's edits and is timed by the try that decided it */
function clickRunOf(ev, presses, long = []) {
  const posts = ev.filter((e) => e.k === 'post' && e.kind === 'edit' && (e.op === 'addStation' || e.op === 'addBrtStation'));
  const byClick = new Map();
  for (const p of posts) { const k = p.ticket ?? 'seq' + p.seq; if (!byClick.has(k)) byClick.set(k, []); byClick.get(k).push(p); }
  const clicks = [...byClick.values()];
  const answerOf = (p) => ev.find((e) => e.k === 'arrive' && e.kind === 'edited' && e.seq === p.seq);
  return presses.map((t0, i) => {
    const tries = clicks[i];
    if (!tries) return null;
    const answers = tries.map(answerOf);
    const k = answers.findIndex((a) => a?.ok);
    const p = tries[k >= 0 ? k : tries.length - 1], ans = answers[k >= 0 ? k : tries.length - 1];
    const word = ev.find((e) => e.k === 'arrive' && e.kind === 'applied' && e.seq === p.seq);
    const confirm = word ?? ans;
    // the tries refused before the one that decided it, with the worker's issues
    const refusedTries = answers.slice(0, k >= 0 ? k : tries.length - 1).map((a) => a?.issues ?? null);
    // T-4281: the follow-ups the worker ran whole in one block since the edit before (what ran each, ms), and the questions
    // the page asked since the press before
    const forced = lapsOf(ans?.ms, 'forced:');
    // T-4281: from its post to its apply in the worker (`queued`), and what the worker ran meanwhile (each task's ms of it)
    const behind = lapsOf(ans?.ms, 'behind:', 1);
    const asked = ev.filter((e) => e.k === 'post' && e.kind === 'query' && e.t >= (i ? presses[i - 1] : t0 - 1000) && e.t <= tries[0].t).map((e) => e.q);
    // T-4442: the page's side from the press to the confirm, ms from the press: its long tasks (at+ms), what it sent other
    // than edits, what arrived, and its takes and renderer calls that took 5 ms or more (at+ms)
    const t9 = confirm?.t ?? ans?.t ?? tries[0].t, at = (t) => Math.round(t - t0);
    const pageLong = long.filter((l) => l.t + l.ms >= t0 && l.t <= t9).map((l) => at(l.t) + '+' + Math.round(l.ms));
    const page = ev.filter((e) => e.t >= t0 && e.t <= t9 && ((e.k === 'post' && e.kind !== 'edit') || e.k === 'arrive' || ((e.k === 'take' || e.k.startsWith('r.')) && e.ms >= 5)))
      .map((e) => e.k === 'post' ? at(e.t) + ' sent ' + e.kind : e.k === 'arrive' ? at(e.t) + ' ' + e.kind : at(e.t - e.ms) + '+' + Math.round(e.ms) + ' ' + e.k);
    return { post: tries[0].t - t0, confirm: confirm ? confirm.t - t0 : null, answer: ans ? ans.t - t0 : null, ok: ans?.ok ?? null, tries: tries.length, refusedTries, issues: ans?.ok ? undefined : ans?.issues, queued: ans?.ms?.queued ?? null, behind, apply: ans?.ms?.apply ?? null, patch: ans?.ms?.patch ?? null,
      patchLines: ans?.ms?.patchLines ?? null, patchSettle: ans?.ms?.patchSettle ?? null, noPatch: ans?.ms?.noPatch ?? 0,
      forced, asked, pageLong, page };
  });
}

// Forced follow-ups can start before the post and overlap behind:* laps. Only the latter divide queued.
const lapsOf = (ms, prefix, min = 0, round = Math.round) => Object.fromEntries(Object.entries(ms ?? {})
  .filter(([k, v]) => k.startsWith(prefix) && v >= min).map(([k, v]) => [k.slice(prefix.length), round(v)]));

function splitOf(e, answerMs) {
  const { queued, apply } = answerMs ?? {};
  const ends = { page: e.post, queue: e.post + Math.round(queued), apply: e.post + Math.round(queued + apply),
    'rows out': e.rowsIn, 'rows taken and drawn': e.rows, 'network wait': e.netIn, 'network take': e.netTake, drawn: e.built };
  const steps = {};
  let prev = 0;
  for (const [name, end] of Object.entries(ends)) {
    if (!Number.isFinite(end) || end < prev) return { unordered: name };
    steps[name] = end - prev;
    prev = end;
  }
  const behind = lapsOf(answerMs, 'behind:', 0, (v) => v);
  behind.rest = Math.max(0, queued - sum(Object.values(behind)));
  const pageLong = sum(e.long.map(([at, ms]) => Math.max(0, Math.min(e.built, at + ms) - Math.max(0, at))));
  return { steps, behind, forced: lapsOf(answerMs, 'forced:'), pageLong };
}

const sum = (a) => a.reduce((x, y) => x + y, 0);

function summarize(label, clicks, note) {
  const ordered = clicks.filter((c) => c.split?.steps);
  const whole = sum(ordered.map((c) => c.built));
  const sums = ordered.filter((c) => sum(Object.values(c.split.steps)) === c.built).length;
  note(label + ': split sums ' + sums + '/' + ordered.length + ', unordered ' + (clicks.length - ordered.length));
  if (!ordered.length) return;
  const row = (name, values) => note('    ' + name.padEnd(28) + ' median ' + r1(median(values)) + ' ms, ' + r1(100 * sum(values) / whole) + '%');
  for (const key of Object.keys(ordered[0].split.steps)) row(key, ordered.map((c) => c.split.steps[key]));
  const names = new Set(ordered.flatMap((c) => Object.keys(c.split.behind)));
  const items = [...names].map((key) => [key, ordered.map((c) => c.split.behind[key] ?? 0)]);
  for (const [key, values] of items.sort((a, b) => sum(b[1]) - sum(a[1])).slice(0, 3)) row('  queue: ' + key, values);
  note('    page long tasks (overlap) median ' + median(ordered.map((c) => c.split.pageLong)) + ' ms');
}

// CDP queues a player's next press even when the page is still handling the last one.
async function fireClicks(page, pts, gapMs, leadMs) {
  const cdp = await page.context().newCDPSession(page);
  const send = (delay, event) => new Promise((resolve, reject) => setTimeout(() =>
    cdp.send('Input.dispatchMouseEvent', event).then(resolve, reject), delay));
  try {
    await Promise.all(pts.flatMap((p, i) => {
      const xy = { x: Math.round(p.x), y: Math.round(p.y) };
      return [send(i * gapMs, { type: 'mouseMoved', ...xy }),
        ...['mousePressed', 'mouseReleased'].map((type) => send(i * gapMs + leadMs, { type, ...xy, button: 'left', clickCount: 1 }))];
    }));
  } finally { await cdp.detach().catch(() => {}); }
}

/** pacing: `fn(i)` every 16.7 ms on an absolute clock */
async function paced(n, fn) {
  const t0 = performance.now();
  for (let i = 0; i < n; i++) {
    const wait = t0 + i * (1000 / 60) - performance.now();
    if (wait > 1) await sleep(wait);
    await fn(i);
  }
}

// ------------------------------------------------------------------------------------------ one game, all actions

/** Plays every action on `g` (an open game), pushing samples into `acc` as `acc[name] = [ms, ...]`. */
async function play(g, runs, only, acc, note, records, list) {
  const page = g.page;
  const add = (name, v) => { if (typeof v === 'number') (acc[name] ??= []).push(v); };
  const want = (a) => !only || only.includes(a);
  await page.evaluate(INSTALL);
  const C = await page.evaluate(PLACES, only?.includes('burst'));
  note('places: line ' + C.line.name + ' (' + C.line.n + ' stops), ' + Math.min(runs, C.sites.length) + ' sites, top rail stop counts ' + C.top.join('/') + ', stations ' + C.stations);
  const quiet = (ms = 25000, q = 1500, burstStart) => page.evaluate((args) => window.__eb.quiet(...args), [ms, q, burstStart]);
  const mark = (label) => page.evaluate((label) => window.__eb.mark(label), label);
  const events = (m) => page.evaluate((m) => ({ ev: window.__eb.ev.slice(m), long: window.__eb.long }), m);
  const since = async (m) => { const { ev, long } = await events(m); return editsOf(ev, long); };
  const stopOps = ['toggleStop', 'insertStop', 'dropStop', 'setStops', 'stopPassed'];
  const sample = async (fn, ops, keys, label) => {
    await quiet(20000, 1000);
    const m = await mark(label);
    let err = null;
    try { await fn(); } catch (e) { err = e.message.split('\n')[0]; }
    await quiet(40000, 1500);
    const seen = await page.evaluate((m) => window.__eb.ev.slice(m).filter((x) => x.k === 'post' || x.k === 'input').map((x) => x.k === 'post' ? x.kind + ':' + (x.op ?? x.q ?? '') : 'input:' + x.typ), m);
    const edits = (await since(m)).filter((e) => !ops || ops.includes(e.op));
    const e = edits[0];
    if (!e || err) {
      const v = await page.evaluate(() => { const m = window.tw.map, c = m.getCenter(), s = window.tw.selection.value; return JSON.stringify({ center: [+c.lng.toFixed(4), +c.lat.toFixed(4)], zoom: +m.getZoom().toFixed(2), pitch: m.getPitch(), bearing: m.getBearing(), selection: s ? s.kind : null }); }).catch(() => '?');
      note('  ' + label + ': no sample' + (err ? ' (' + err + ')' : ' (no edit message; saw ' + (seen.join(', ') || 'nothing') + ')') + ' view ' + v);
      return null;
    }
    if (e.ok === false) note('  ' + label + ': refused');
    if (STEPS && ops === stopOps && Object.keys(keys).length) {
      e.split = splitOf(e, e.work);
      records.push({ label, clicks: [e] });
    }
    if (STEPS) note('  ' + label + ': ' + JSON.stringify(e));
    for (const [k, name] of Object.entries(keys)) add(name, e[k]);
    return e;
  };

  const track = { snap: { streets: false, real: false, roads: false, beside: false } };
  const setTrack = async (extra) => {
    const opts = extra ? { ...track, ...extra } : track;
    try { await g.act.tool('track', opts); } catch { await g.act.tool('track', extra); }
  };

  // ghost: a fixed path at a steady speed over open ground
  if (want('ghost')) for (let k = 0; k < runs; k++) {
    await mark('ghost ' + (k + 1));
    await g.act.key('Escape');
    await g.act.camera(C.ghost, 15);
    await setTrack();
    const [c0] = await g.toScreen([C.ghost]);
    const S = { x: Math.round(c0.x), y: Math.round(c0.y) };
    const way = [[0, 0], [260, 0], [260, 160], [0, 160], [0, 0], [-120, 90]].map(([a, b]) => [S.x + a, S.y + b]);
    const steps = [];
    for (let i = 1; i < way.length; i++) {
      const [ax, ay] = way[i - 1], [bx, by] = way[i], l = Math.hypot(bx - ax, by - ay), n = Math.max(1, Math.round(l / 6));
      for (let j = 1; j <= n; j++) steps.push([ax + ((bx - ax) * j) / n, ay + ((by - ay) * j) / n]);
    }
    await g.driver.move(S.x, S.y, { steps: 2 });
    await g.driver.press(S.x, S.y);
    await sleep(600);
    await quiet(15000, 800);
    await page.evaluate(() => window.__eb.trailStart());
    await paced(steps.length, (i) => g.driver.move(steps[i][0], steps[i][1], { steps: 1 }));
    await sleep(1500);
    const r = await page.evaluate(() => window.__eb.trailStop());
    const moving = r.trail.filter((x) => x.t <= r.lastMove + 5).map((x) => x.d);
    const rest = r.trail.filter((x) => x.t > r.lastMove + 1200).map((x) => x.d);
    const answers = r.answers.map((x) => x.ms);
    if (moving.length < 20) note('  ghost: only ' + moving.length + ' frames with a ghost');
    add('ghost trail px median', median(moving)); add('ghost trail px p90', pct(moving, 0.9));
    add('ghost answer ms median', median(answers)); add('ghost answer ms p90', pct(answers, 0.9));
    if (rest.length) add('ghost rest px', median(rest));
    const caught = r.trail.find((x) => x.t > r.lastMove && x.d <= (median(rest) ?? 0) + 3);
    add('ghost catch-up ms', caught ? caught.t - r.lastMove : null);
    await g.act.key('Escape');
  }

  // sites: a track piece, a station, a line, Construct
  const names = [];
  for (const [k, site] of C.sites.slice(0, runs).entries()) {
    const [a, b, c] = site.pts;
    await g.act.key('Escape');
    await g.act.camera(site.pts[1], 14.5);
    if (want('track') || want('station') || want('construct') || want('delete')) {
      await setTrack();
      if (list) await g.act.tab(list);
      await sample(() => g.act.drawTrack([a, b]), ['route'], { standIn: 'track piece: stand-in', built: 'track piece: built' }, 'track piece ' + (k + 1));
      await quiet(20000, 1000);
      await mark('track piece ' + (k + 1) + 'b');
      await g.act.drawTrack([b, c]);
      await quiet(20000, 1000);
      await g.act.tool('station');
      await sample(() => g.act.placeStation(site.st[0]), ['addStation', 'addBrtStation'], { shows: 'station: shows', built: 'station: built' }, 'station ' + (k + 1));
      await quiet(20000, 1000);
      // (--steps: the second station's steps are logged too, not counted)
      if (STEPS) await sample(() => g.act.placeStation(site.st[1]), ['addStation', 'addBrtStation'], {}, 'station ' + (k + 1) + 'b');
      else {
        await mark('station ' + (k + 1) + 'b');
        await g.act.placeStation(site.st[1]);
      }
      await quiet(20000, 1000);
      await g.act.key('Escape');
      const name = 'EB' + (k + 1);
      await mark('new line ' + name);
      await g.act.newLine(site.st, { name, zoom: 15 });
      await quiet(20000, 1000);
      names.push(name);
      await g.act.openLine(name);
      await sample(() => g.act.click('Construct', { within: '#inspector', exact: false }), ['constructLine'], { shows: 'construct a line: shows', built: 'construct a line: built' }, 'construct ' + (k + 1));
      await g.act.key('Escape');
    }
  }

  // T-4148: the select tool's edits that change how track and stations look, on blueprint laid at the later sites
  const doEdit = (op) => page.evaluate((op) => window.tw.edit(op, true), op);
  const settle = async () => { await quiet(20000, 1000); };
  const undo = async () => {
    await page.evaluate(() => window.__eb.mark('undo after ' + window.__eb.step));
    await g.act.key('Control+Z');
    await settle();
  };
  // --shots <dir>: a picture before an edit, just after its message (before the network), and once it settled
  const SHOTS = opt('shots', false) ? String(opt('shots')) : null;
  const shot = async (name) => { if (SHOTS) await page.screenshot({ path: join(SHOTS, name + '.png'), clip: { x: 250, y: 150, width: 900, height: 600 } }); };
  const shotEdit = async (op, name) => {
    await shot(name + '-0');
    const done = doEdit(op);
    await sleep(Number(opt('shot-wait', 60)));
    await shot(name + '-1');
    const a = await done;
    await quiet(20000, 1000);
    await shot(name + '-2');
    return a;
  };
  if (want('pieces')) for (let k = 0; k < runs; k++) {
    const site = C.sites[runs + k];
    await mark('pieces setup ' + (k + 1));
    if (!site) { note('  pieces: no site ' + (runs + k)); break; }
    const [a, b, c] = site.pts;
    await g.act.key('Escape');
    await g.act.camera(site.pts[1], 14.5);
    const was = await page.evaluate(() => { const w = window.tw.world.value; return { e: w.edges.map((x) => x.id), s: w.save.stations.map((x) => x.num) }; });
    await setTrack();
    await g.act.drawTrack([a, b]); await settle();
    await g.act.drawTrack([b, c]); await settle();
    await g.act.tool('station');
    await g.act.placeStation(site.st[0]); await settle();
    await g.act.placeStation(site.st[1]); await settle();
    await g.act.key('Escape');
    const F = await page.evaluate((was) => { const w = window.tw.world.value; return { edges: w.edges.filter((e) => !was.e.includes(e.id)).map((e) => e.id), stations: w.save.stations.filter((s) => !was.s.includes(s.num)).map((s) => s.num) }; }, was);
    if (!F.edges.length) { note('  pieces ' + (k + 1) + ': no new edges'); continue; }
    const plain = async (op) => { await mark('pieces ' + op.op + ' ' + (k + 1)); await doEdit(op); await settle(); };
    await plain({ op: 'edgesTracks', edges: F.edges, tracks: 2 });
    await sample(() => (SHOTS && k === 0 ? shotEdit({ op: 'edgesKind', edges: F.edges, kind: 2 }, 'kind') : doEdit({ op: 'edgesKind', edges: F.edges, kind: 2 })), ['edgesKind'], { shows: 'track type: shows', built: 'track type: built' }, 'track type ' + (k + 1));
    await plain({ op: 'edgesKind', edges: F.edges, kind: 1 });
    await sample(() => (SHOTS && k === 0 ? shotEdit({ op: 'addTrack', edges: [F.edges[0]], side: 0 }, 'double') : doEdit({ op: 'addTrack', edges: [F.edges[0]], side: 0 })), ['addTrack'], { shows: 'double up: shows', built: 'double up: built' }, 'double up ' + (k + 1));
    await undo();
    await plain({ op: 'edgesTracks', edges: F.edges, tracks: 1 });
    await sample(() => (SHOTS && k === 0 ? shotEdit({ op: 'oneWays', edges: F.edges, dirs: F.edges.map(() => 1) }, 'oneway') : doEdit({ op: 'oneWays', edges: F.edges, dirs: F.edges.map(() => 1) })), ['oneWays'], { shows: 'one way on: shows', built: 'one way on: built' }, 'one way on ' + (k + 1));
    await sample(() => (SHOTS && k === 0 ? shotEdit({ op: 'oneWays', edges: F.edges, dirs: F.edges.map(() => 0) }, 'oneway-off') : doEdit({ op: 'oneWays', edges: F.edges, dirs: F.edges.map(() => 0) })), ['oneWays'], { shows: 'one way off: shows', built: 'one way off: built' }, 'one way off ' + (k + 1));
    await plain({ op: 'edgesTracks', edges: F.edges, tracks: 2 });
    if (F.stations.length) {
      await sample(() => (SHOTS && k === 0 ? shotEdit({ op: 'blueprintOff', edges: [], stations: F.stations, off: true }, 'stationoff') : doEdit({ op: 'blueprintOff', edges: [], stations: F.stations, off: true })), ['blueprintOff'], { shows: 'station off: shows', built: 'station off: built' }, 'station off ' + (k + 1));
      await plain({ op: 'blueprintOff', edges: [], stations: F.stations, off: false });
    }
    await plain({ op: 'construct', edges: F.edges, stations: F.stations });
    await sample(() => (SHOTS && k === 0 ? shotEdit({ op: 'rebuild', edges: F.edges, stations: [], level: null, kind: 2, tracks: 0 }, 'rebuild') : doEdit({ op: 'rebuild', edges: F.edges, stations: [], level: null, kind: 2, tracks: 0 })), ['rebuild'], { shows: 'rebuild: shows', built: 'rebuild: built' }, 'rebuild ' + (k + 1));
  }

  // T-4542: Double up's price on the selection bar, for a pick of the save's 20 longest runs of double track
  // a build without Double up on the selection bar (tw/track's Add a track, T-4024), or a pick it can't make, is noted
  // and skipped so the actions before it still reach the ledger (T-4521)
  if (want('doubleprice')) try {
    await mark('double up price');
    await g.act.key('Escape');
    await g.act.tool('select');
    const { STATE } = await import('../checks/lib/reads.mjs');
    const r = await page.evaluate(STATE.doubleUpPricing, { n: 20 });
    note('  double up price: ' + JSON.stringify(r));
    add('double up price, 20 runs: every question', r.sumMs);
    add('double up price, 20 runs: slowest question', r.maxMs);
    add('double up price, 20 runs: pick to price', r.wallMs);
    await page.evaluate(() => window.tw.clearBpPicked());
    await g.act.key('Escape');
  } catch (e) {
    note('  double up price: skipped, ' + String(e.message).split('\n')[0]);
    await g.act.key('Escape').catch(() => {});
  }

  // T-6959: the Rebuild quote of the 500 built pieces nearest Tokyo, level +1 on the selection bar. Only on request: it is
  // meant for the Asia save and takes minutes there.
  if (only?.includes('rebuildquote')) try {
    await mark('rebuild quote');
    await g.act.key('Escape');
    await g.act.tool('select');
    const { STATE } = await import('../checks/lib/reads.mjs');
    const r = await page.evaluate(STATE.rebuildQuotePricing, { n: 500 });
    note('  rebuild quote: ' + JSON.stringify(r));
    add('rebuild quote, 500 pieces: question', r.questionMs);
    add('rebuild quote, 500 pieces: in the worker', r.workMs);
    add('rebuild quote, 500 pieces: click to price', r.wallMs);
    await page.evaluate(() => window.tw.clearBpPicked());
    await g.act.key('Escape');
  } catch (e) {
    note('  rebuild quote: skipped, ' + String(e.message).split('\n')[0]);
    await g.act.key('Escape').catch(() => {});
  }

  const openStops = async (line) => {
    await g.act.key('Escape');
    await g.act.tab('lines');
    // The previous burst can leave the camera in a different place from the next line.
    await g.driver.control({ css: '#dock .line-list-actions .scope button:last-child' });
    const row = '#dock .pane li[data-drop="l:' + line.id + '"]';
    for (let i = 0; i < 3; i++) {
      await g.driver.control({ css: row });
      const selected = await page.waitForFunction((id) => {
        const s = window.tw.selection.value;
        return s?.kind === 'line' && s.line === id;
      }, line.id, { timeout: 3000 }).then(() => true, () => false);
      if (selected) break;
      if (i === 2) throw new Error('could not select line ' + line.id + ' (' + line.name + ')');
      note('  stop: the Lines tab sorted under the press, retrying ' + line.name);
    }
    await g.act.click('Edit stops', { exact: false });
    return page.waitForFunction((num) => window.tw.tools.stops?.line?.num === num, line.num, { timeout: 10000 }).then(() => true, () => false);
  };

  const wantUndo = want('reorder') || want('undo');
  if (want('stop') || wantUndo) {
    await mark('open stops ' + C.line.name);
    const editing = await openStops(C.line);
    if (editing && list) await g.act.tab(list);
    if (!editing) note('  stop: Edit stops is not on line ' + C.line.name + ' (' + JSON.stringify(await page.evaluate(STOP_WHY, [0, 0, C.mid.id])) + '): its stop clicks are not sampled');
    await g.act.camera([C.mid.lng, C.mid.lat], 15);
    await sleep(1500);
    // T-4234: every click brings its station to the middle of the map first, as a player pans to a stop before clicking
    // it. The camera was left where the line's stops had put it (Edit stops, the earlier lines' panels, a click's own
    // selection) and the station sat outside the view for the second press.
    // T-4294: what the markers held at the press, said when a press sends no edit
    let why = null;
    const pressStop = async () => {
      await g.act.camera([C.mid.lng, C.mid.lat], 15);
      await sleep(300);
      const [s] = await g.toScreen([[C.mid.lng, C.mid.lat]]);
      why = await page.evaluate(STOP_WHY, [s.x, s.y, C.mid.id]);
      return g.act.press([C.mid.lng, C.mid.lat]);
    };
    const stopSample = async (keys, label) => {
      const e = await sample(pressStop, stopOps, keys, label);
      if (!e) note('    the press, as the markers stood: ' + JSON.stringify(why));
      return e;
    };
    for (let k = 0; k < runs && want('stop') && editing; k++) {
      await stopSample({ shows: 'stop click, removed: shows', rows: 'stop click, removed: panel rows', built: 'stop click, removed: line path' }, 'stop remove ' + (k + 1));
      await stopSample({ shows: 'stop click, added: shows', rows: 'stop click, added: panel rows', built: 'stop click, added: line path' }, 'stop add ' + (k + 1));
    }
    if (records.length) summarize('single stops', records.flatMap((r) => r.clicks), note);
    for (let k = 0; k < runs && wantUndo && editing; k++) {
      const e = await stopSample({}, 'stop before undo ' + (k + 1));
      if (e?.ok) await sample(() => g.act.key('Control+Z'), ['undo'], { shows: 'undo after stop click: shows', built: 'undo after stop click: built' }, 'undo ' + (k + 1));
    }
    await mark('leave stops ' + C.line.name);
    await g.act.click('Stop editing', { exact: false }).catch(() => {});
    await g.act.key('Escape');
  }

  if (only?.includes('burst')) {
    const running = (on) => page.evaluate((on) => window.tw.clock.setRunning(on), on);
    const stopsOf = (num) => page.evaluate((num) => window.tw.world.value.save.lines.find((l) => l.num === num).stops, num);
    const still = async (start) => { if (await quiet(120000, 2000, start) < 0) note('  burst: quiet timed out'); };
    await running(true);
    let short;
    for (const size of ['long', 'short']) {
      const line = size === 'long' ? C.line : short;
      if (!line) { note('  burst: no other uniquely named running rail line with at least six stops'); continue; }
      for (const gap of [400, 1500]) for (let k = 0; k < runs; k++) {
        const label = 'stop burst ' + gap / 1000 + ' s, ' + size + ' line';
        if (!await openStops(line)) throw new Error(label + ': failed to enter Edit stops on ' + line.name);
        const before = await stopsOf(line.num);
        const fit = await page.evaluate((ids) => {
          const stations = new Map(window.tw.world.value.save.stations.map((s) => [String(s.id), s]));
          const stops = ids.map((id) => {
            const { lng, lat, num, name } = stations.get(String(id));
            return { id, num, name, point: [lng, lat] };
          });
          // The highest fitting zoom gives the smallest spread relative to the usable map in both axes.
          let best = null;
          for (let i = 0; i + 4 <= stops.length; i++) {
            const targets = stops.slice(i, i + 4);
            if (new Set(targets.map((s) => s.id)).size !== targets.length) continue;
            const lng = targets.map((s) => s.point[0]), lat = targets.map((s) => s.point[1]);
            const bounds = [[Math.min(...lng), Math.min(...lat)], [Math.max(...lng), Math.max(...lat)]];
            const view = window.tw.map.cameraForBounds(bounds, { padding: 100 });
            if (view && (!best || view.zoom > best.zoom))
              best = { targets, center: view.center.toArray(), zoom: view.zoom };
          }
          return best;
        }, before);
        if (!fit) throw new Error(label + ': cannot fit four consecutive distinct stops on ' + line.name);
        const { targets, center, zoom } = fit;
        await g.act.camera(center, zoom, { bearing: 0, pitch: 0 });
        await still(await mark('open ' + label + ' ' + (k + 1)));
        const reachable = new Set(await page.evaluate(() => {
          const markers = window.tw.tools.stops;
          // Before isRefused, stopMarkers kept its no-click tiers private.
          const refused = typeof markers.isRefused === 'function'
            ? (id) => markers.isRefused(id)
            : (id) => ['cut', 'tram', 'port'].includes(markers.tiers.get(id));
          return [...markers.tiers.keys()].filter((id) => !refused(id));
        }));
        if (size === 'long' && short === undefined) {
          // Some saves (NYC) give each line its own isolated track.
          const connected = C.candidates.find((l) => l.stops.every((id) => reachable.has(String(id))));
          short = connected ?? C.candidates[0] ?? null;
          if (short && !connected) note('  burst: no connected candidate, using shortest running line ' + short.name + ' on separate track');
        }
        note(label + ' ' + (k + 1) + ': ' + line.name + ', ' + before.length + ' stops, reachable ' + reachable.size + '/' + C.stations);
        const pts = await g.toScreen(targets.map((s) => s.point));
        if (pts.some((p) => !p.onMap)) throw new Error(label + ': four stops not visible ' + JSON.stringify(pts));
        const m = await mark(label + ' ' + (k + 1));
        await fireClicks(page, pts.concat(pts), gap, 150);
        await still(m);
        const { ev, long } = await events(m);
        const presses = ev.filter((e) => e.k === 'input' && e.typ === 'pointerdown');
        const edits = editsOf(ev, long, true);
        const clicks = [];
        for (const [i, station] of targets.concat(targets).entries()) {
          const press = presses[i]?.t;
          const edit = edits.find((e) => press != null && e.press === press && stopOps.includes(e.op));
          if (!edit) {
            const { x, y } = pts[i % pts.length];
            throw new Error(label + ' press ' + (i + 1) + ' sent no edit. STOP_WHY ' + JSON.stringify(await page.evaluate(STOP_WHY, [x, y, station.id])));
          }
          const click = { ...edit, target: station, action: i < 4 ? 'remove' : 'add', split: splitOf(edit, edit.work) };
          clicks.push(click);
          note('  ' + click.action + ' ' + station.name + ' ' + JSON.stringify(click));
          add(label + ': panel rows', edit.rows);
          add(label + ': line path', edit.built);
        }
        summarize(label, clicks, note);
        const good = clicks.filter((e) => e.ok && e.op === 'toggleStop' && e.station === e.target.num && e.built != null).length;
        note('  toggleStop with line path ' + good + '/' + clicks.length);
        const exit = await mark('leave ' + label + ' ' + (k + 1));
        await g.act.click('Stop editing', { exact: false });
        await still(exit);
        const leave = (await since(exit)).find((e) => e.op === 'finalizeLineCrossovers');
        const ms = leave?.built ?? leave?.answer;
        note('  leave Edit stops: ' + ms + ' ms ' + (leave?.noNet ? 'noop' : 'network') + ' ' + JSON.stringify(leave));
        add('stop burst: leave Edit stops, network', ms);
        const restored = JSON.stringify(before) === JSON.stringify(await stopsOf(line.num));
        if (!restored) note('  ' + line.name + ' stops differ after burst');
        records.push({ label, line: line.name, stops: before.length, reachable: reachable.size, stations: C.stations, clicks, leave, restored });
      }
    }
    await running(false);
    await g.act.key('Escape');
  }

  // T-4147: the group panel's stop edits, line groups, bus and ferry panels, on the save's own lines (each
  // put back by an undo or the opposite edit)
  const live = (fn, arg) => page.evaluate(fn, arg);
  if (want('order') && C.line.n >= 8) {
    const nOf = C.line.n;
    await g.act.key('Escape');
    await g.act.camera([C.mid.lng, C.mid.lat], 14);
    for (let k = 0; k < runs; k++) {
      await sample(() => doEdit({ op: 'dropStop', line: C.line.num, index: 0 }), ['dropStop'], { shows: 'group panel: drop an end stop, shows', built: 'group panel: drop an end stop, network' }, 'dropStop end ' + (k + 1));
      await undo();
      await sample(() => doEdit({ op: 'dropStop', line: C.line.num, index: (nOf >> 1) + k }), ['dropStop'], { shows: 'group panel: drop a middle stop, shows', built: 'group panel: drop a middle stop, network' }, 'dropStop middle ' + (k + 1));
      await undo();
      await sample(() => doEdit({ op: 'endLineAt', line: C.line.num, index: nOf - 4 - k }), ['endLineAt'], { shows: 'group panel: end line here, shows', built: 'group panel: end line here, network' }, 'endLineAt ' + (k + 1));
      await undo();
    }
  }
  if (want('groups')) {
    const F = await live((num) => { const w = window.tw.world.value; const L = w.save.lines.filter((l) => l.num !== num && !w.lineStats[l.id]?.bus && !l.group); return L.slice(0, 2).map((l) => l.num); }, C.line.num);
    if (F.length < 2) note('  groups: no two ungrouped rail lines');
    else for (let k = 0; k < runs; k++) {
      await g.act.key('Escape');
      await sample(() => doEdit({ op: 'groupMembers', lines: F, groups: [], group: 'new', parent: 0 }), ['groupMembers'], { shows: 'groups: merge two lines, shows', rows: 'groups: merge two lines, rows' }, 'groupMembers ' + (k + 1));
      await settle();
      const gr = await live((n) => window.tw.world.value.save.lines.find((l) => l.num === n)?.group ?? 0, F[0]);
      if (!gr) { note('  groups: the merge made no group'); break; }
      await sample(() => doEdit({ op: 'groupName', group: gr, name: 'Group bench ' + k }), ['groupName'], { shows: 'groups: name, shows', rows: 'groups: name, rows' }, 'groupName ' + (k + 1));
      await settle();
      await sample(() => doEdit({ op: 'groupLook', group: gr, symbol: 'GB', colour: '#cc3300' }), ['groupLook'], { shows: 'groups: look, shows', rows: 'groups: look, rows' }, 'groupLook ' + (k + 1));
      await settle();
      await sample(() => doEdit({ op: 'groupMembers', lines: F, groups: [], group: 0, parent: 0 }), ['groupMembers'], { shows: 'groups: split, shows', rows: 'groups: split, rows' }, 'groupMembers split ' + (k + 1));
      await settle();
    }
  }
  for (const kind of ['bus', 'ferry'].filter(want)) {
    const B = await live((kind) => {
      const w = window.tw.world.value;
      const l = w.save.lines.find((x) => { const b = w.lineStats[x.id]?.bus; return b && (kind === 'ferry' ? b.ferry : !b.ferry && !b.hand && !b.brt); });
      if (!l) return null;
      const b = w.lineStats[l.id].bus;
      return { num: l.num, built: b.built, spacing: b.spacing, hand: b.hand, boat: b.ferry ? (b.ferry.boat ?? 0) : null, route: b.route, kinds: b.kinds, ports: b.ferry ? b.ferry.ports.map((p) => ({ node: p.node })) : null, x: b.stops[Math.max(1, b.stops.length >> 1)] };
    }, kind);
    if (!B) note('  ' + kind + ': no line on this save');
    else {
      await g.act.key('Escape');
      const ll = await live((num) => { const b = window.tw.world.value.lineStats[window.tw.world.value.save.lines.find((l) => l.num === num).id].bus; const s = b.stops[b.stops.length >> 1] ?? b.stops[0]; return s ? [s.lng, s.lat] : null; }, B.num);
      if (ll) await g.act.camera(ll, 14);
      const route3 = B.route.length && B.kinds ? Array.from({ length: B.kinds.length }, (_, i) => [B.route[2 * i], B.route[2 * i + 1], B.kinds[i]]).flat() : null;
      for (let k = 0; k < runs; k++) {
        if (kind === 'bus') {
          await sample(() => doEdit({ op: 'busSpacing', line: B.num, spacing: 400 + 100 * k }), ['busSpacing'], { shows: 'bus: stop spacing, shows', rows: 'bus: stop spacing, rows', built: 'bus: stop spacing, network' }, 'busSpacing ' + (k + 1));
          await settle();
          if (route3) {
            await sample(() => doEdit({ op: 'busRoute', line: B.num, route: route3 }), ['busRoute'], { shows: 'bus: route, shows', rows: 'bus: route, rows', built: 'bus: route, network' }, 'busRoute ' + (k + 1));
            await settle();
          }
          await sample(() => doEdit({ op: 'busHand', line: B.num }), ['busHand'], { shows: 'bus: place stops manually, shows', rows: 'bus: place stops manually, rows', built: 'bus: place stops manually, network' }, 'busHand ' + (k + 1));
          await settle();
          await undo(); await undo();
          await sample(() => doEdit({ op: 'copyLine', line: B.num }), ['copyLine'], { shows: 'bus: copy line, shows', rows: 'bus: copy line, rows', built: 'bus: copy line, network' }, 'bus copy ' + (k + 1));
          await settle();
          await undo(); await undo();
        } else {
          await sample(() => doEdit({ op: 'ferryBoat', line: B.num, boat: (B.boat + 1) % 3 }), ['ferryBoat'], { shows: 'ferry: boat size, shows', rows: 'ferry: boat size, rows', built: 'ferry: boat size, network' }, 'ferryBoat ' + (k + 1));
          await settle();
          await undo();
        }
      }
    }
  }

  // T-4267: the click run, four stations pressed 0.3 s apart on a line's track, the clicks not waiting for each other
  if (want('clickrun')) {
    const spots = await page.evaluate(CLICK_EDGES, [runs, C.line.id]);
    if (!spots.length) note('  click run: no built track on a running line with 3-8 km clear of stations');
    for (const [k, sp] of spots.entries()) {
      await g.act.key('Escape');
      await g.act.camera(sp.mid, 12);
      await sleep(800);
      const along = (f) => sp.from + (sp.to - sp.from) * f;
      const m = await g.state.trackPoint({ edge: sp.id, frac: along(0.5) });
      if (!m) { note('  click run ' + (k + 1) + ': edge ' + sp.id + ' not drawn'); continue; }
      await g.act.camera(m.lngLat, 13.5);
      await g.act.tool('station');
      await sleep(1200);
      const aims = [];
      for (const f of [0.2, 0.4, 0.6, 0.8]) aims.push(await g.state.trackPoint({ edge: sp.id, frac: along(f) }));
      const miss = aims.find((a) => !a?.screen.onMap);
      if (miss !== undefined) { note('  click run ' + (k + 1) + ': a point not on its track: ' + (miss?.screen.cover ?? 'not drawn')); continue; }
      const pts = aims.map((a) => a.screen);
      await quiet(20000, 1000);
      const m0 = await mark('click run ' + (k + 1) + ' edge ' + sp.id);
      await g.driver.move(pts[0].x, pts[0].y, { steps: 4 });
      await sleep(700);
      await fireClicks(page, pts, 300, 0);
      await quiet(40000, 2000);
      const { x, long } = await page.evaluate((m) => ({ x: window.__eb.ev.slice(m), long: window.__eb.long ?? [] }), m0);
      const presses = x.filter((e) => e.k === 'input' && e.typ === 'pointerdown').map((e) => e.t).slice(0, 4);
      if (presses.length < 4) { note('  click run ' + (k + 1) + ': ' + presses.length + ' of 4 presses reached the page'); continue; }
      const clicks = clickRunOf(x, presses, long);
      // T-4456: each trips message the run sent (ms from the first press) with the worker's laps (DEV: trips, places, board, ms from the send's start)
      if (STEPS) {
        const laps = (e, keys) => ({
          at: Math.round(e.t - presses[0]),
          ...Object.fromEntries(Object.entries(e.timing ?? {}).filter(([a]) => !keys || keys.includes(a)).map(([a, b]) => [a, Math.round(b * 10) / 10])),
        });
        const rows = ['state', 'sAhead', 'sKeptAhead', 'nAhead', 'sTake', 'sEdges', 'sNodes', 'sLines', 'sLineRails', 'nHanded', 'nBuilt', 'sEnds', 'sFold', 'sSync', 'sSamples', 'sMarks', 'sFull', 'sCosts', 'sPhases', 'sBld', 'cxOf', 'bldLL'];
        note('  click run ' + (k + 1) + ' trips: ' + JSON.stringify(x.filter((e) => e.k === 'trips').map((e) => laps(e))));
        note('  click run ' + (k + 1) + ' states: ' + JSON.stringify(x.filter((e) => e.k === 'arrive' && e.kind === 'state').map((e) => laps(e, rows))));
        note('  click run ' + (k + 1) + ' (edge ' + sp.id + ', ' + sp.lines + ' lines): ' + JSON.stringify(clicks.map((c) => c && Object.fromEntries(Object.entries(c).map(([a, b]) => [a, typeof b === 'number' ? Math.round(b) : b])))));
      }
      const refused = clicks.filter((c) => c && c.ok === false).length;
      if (refused) note('  click run ' + (k + 1) + ': ' + refused + ' of 4 refused: ' + JSON.stringify(clicks.map((c) => c && c.ok === false ? c.issues ?? [] : null)));
      const retried = clicks.filter((c) => c && c.refusedTries.length);
      if (retried.length) note('  click run ' + (k + 1) + ': ' + retried.length + ' of 4 placed after a refused try: ' + JSON.stringify(clicks.map((c) => c?.refusedTries.length ? c.refusedTries : null)));
      for (const [i, c] of clicks.entries()) {
        if (!c) { note('  click run ' + (k + 1) + ': click ' + (i + 1) + ' sent no edit'); continue; }
        add(i ? 'click run: confirm, later clicks' : 'click run: confirm, first click', c.confirm);
        if (i) add('click run: answer, later clicks', c.answer);
      }
      await g.act.key('Escape');
    }
  }

  // delete the lines made above
  if (want('delete')) for (const name of names) {
    await g.act.key('Escape');
    await g.act.openLine(name);
    await sample(() => g.act.click('Delete line', { within: '#inspector', exact: false }), ['removeLine'], { shows: 'delete a line: shows', built: 'delete a line: gone' }, 'delete ' + name);
  }

  // T-5442: Remove one track of a multi-track piece (built on a running line + blueprint)
  if (want('deleteTracks')) {
    const spots = await page.evaluate(CLICK_EDGES, [runs, C.line.id, 500, 0, 2]);
    if (!spots.length) note('  deleteTracks built: no built multi-track edge on a running line');
    for (const [k, sp] of spots.entries()) {
      await g.act.key('Escape');
      await g.act.camera(sp.mid, 12);
      await sleep(500);
      const midF = (sp.from + sp.to) / 2;
      const m = await g.state.trackPoint({ edge: sp.id, frac: midF });
      if (!m) { note('  deleteTracks built ' + (k + 1) + ': edge ' + sp.id + ' not drawn'); continue; }
      await g.act.camera(m.lngLat, 15.5);
      await g.act.tool('delete', { mode: 'one' });
      await settle();
      const p = (await g.state.trackPoint({ edge: sp.id, frac: midF }))?.screen;
      if (!p?.onMap) { note('  deleteTracks built ' + (k + 1) + ': point not on its track: ' + (p?.cover ?? 'not drawn')); continue; }
      const confirmBtn = page.locator('dialog.confirmation .btn.danger');
      await mark('deleteTracks built preview ' + (k + 1));
      const t0 = performance.now();
      await g.driver.press(p.x, p.y);
      const opened = await confirmBtn.waitFor({ state: 'visible', timeout: 15000 }).then(() => true, () => false);
      if (!opened) {
        note('  deleteTracks built ' + (k + 1) + ': confirm dialog did not open');
        await g.act.key('Escape');
        continue;
      }
      add('remove track (built): preview', Math.round(performance.now() - t0));
      const e = await sample(() => confirmBtn.click(), ['deleteTracks'], { shows: 'remove track (built): shows', built: 'remove track (built): built' }, 'deleteTracks built ' + (k + 1));
      if (e?.ok) await undo();
      await g.act.key('Escape');
    }
    for (let k = 0; k < runs; k++) {
      const site = C.sites[2 * runs + k];
      await mark('deleteTracks blueprint setup ' + (k + 1));
      if (!site) { note('  deleteTracks blueprint: no site ' + (2 * runs + k)); break; }
      const [a, b] = site.pts;
      await g.act.key('Escape');
      await g.act.camera(site.st[0], 14.5);
      const was = await page.evaluate(() => window.tw.world.value.edges.map((x) => x.id));
      await setTrack({ tracks: 2 });
      await g.act.drawTrack([a, b]);
      await settle();
      const edgeId = await page.evaluate((was) => window.tw.world.value.edges.find((e) => !was.includes(e.id) && e.tracks >= 2)?.id ?? null, was);
      if (edgeId === null) { note('  deleteTracks blueprint ' + (k + 1) + ': no new 2-track edge'); continue; }
      await g.act.camera(site.st[0], 15.5);
      await g.act.tool('delete', { mode: 'one' });
      await settle();
      const p = (await g.state.trackPoint({ edge: edgeId, frac: 0.5 }))?.screen;
      if (!p?.onMap) { note('  deleteTracks blueprint ' + (k + 1) + ': point not on its track: ' + (p?.cover ?? 'not drawn')); continue; }
      const e = await sample(() => g.driver.press(p.x, p.y), ['deleteTracks'], { shows: 'remove track (blueprint): shows', built: 'remove track (blueprint): built' }, 'deleteTracks blueprint ' + (k + 1));
      if (e?.ok) await undo();
      await undo();
      await g.act.key('Escape');
    }
  }

  // T-5442: Construct all blueprints via the C key (with Build tab closed so any pre-edit quote wait is included)
  if (want('constructAll')) {
    // Flush any leftover blueprints (e.g. click-run stations on built track or save blueprints) outside timing so each sample builds only its own CA line.
    await mark('constructAll flush');
    await doEdit({ op: 'constructAll' });
    await settle();
    for (let k = 0; k < runs; k++) {
      const site = C.sites[3 * runs + k];
      await mark('constructAll setup ' + (k + 1));
      if (!site) { note('  constructAll: no site ' + (3 * runs + k)); break; }
      const [a, b, c] = site.pts;
      await g.act.key('Escape');
      await g.act.camera(site.pts[1], 14.5);
      await setTrack();
      await g.act.drawTrack([a, b]); await settle();
      await g.act.drawTrack([b, c]); await settle();
      await g.act.tool('station');
      await g.act.placeStation(site.st[0]); await settle();
      await g.act.placeStation(site.st[1]); await settle();
      await g.act.key('Escape');
      await g.act.newLine(site.st, { name: 'CA' + (k + 1), zoom: 15 });
      await settle();
      await g.act.key('Escape');
      await sample(() => g.act.key('c'), ['constructAll'], { shows: 'construct blueprints: shows', built: 'construct blueprints: built' }, 'constructAll ' + (k + 1));
      await g.act.key('Escape');
    }
  }
}

// ------------------------------------------------------------------------------------------ main

function tableFrom(rows) {
  const w = Math.max(...rows.map((r) => r.action.length));
  return rows.map((r) => r.action.padEnd(w) + '  ' + String(r.median).padStart(7) + '  p90 ' + String(r.p90).padStart(7) + '  n ' + r.n).join('\n');
}

function readLedger() { return existsSync(LEDGER) ? readFileSync(LEDGER, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l)) : []; }

function hashNow() {
  const dirty = git('status', '--porcelain', '--', 'trainworld/app', 'trainworld/sim');
  return git('rev-parse', '--short=8', 'HEAD') + (dirty ? '+changes' : '');
}

/** a run's id: lines before the ids existed share their hash, label and core mask */
const runOf = (r) => r.run ?? [r.hash, r.label ?? '', r.mask ?? ''].join('|');

/** the lines of one run, found by its run id or else by a build hash (then the newest run of that hash); the ledger is
 * shared with other agents, so lines of any other run are never read */
function linesOf(rows, id) {
  const hit = rows.filter((r) => r.run === id);
  const run = hit.length ? id : rows.findLast((r) => r.hash === id || r.hash?.startsWith(id)) && runOf(rows.findLast((r) => r.hash === id || r.hash?.startsWith(id)));
  const m = new Map();
  if (run) for (const r of rows) if (runOf(r) === run) m.set(r.save + '|' + r.pass + '|' + r.action, r);
  return m;
}

function compare(rows, cur, base) {
  const b = linesOf(rows, base);
  const out = [];
  for (const r of cur) {
    if (r.banners) continue;
    const o = b.get(r.save + '|' + r.pass + '|' + r.action);
    // T-4293: a lone sample is the action's first in its game (a cold build, often 1.5-3x the later ones), so it is set
    // against the base's first sample, never its median, and the base's spread is shown beside it
    const first = r.n === 1 && o?.all?.length > 1;
    const ref = first ? o.all[0] : o?.median;
    if (!o || !ref || !r.median) { out.push(r.save + ' ' + r.pass + ' ' + r.action + ': no line for ' + base); continue; }
    const ch = Math.round((100 * (r.median - ref)) / ref);
    const spread = o.all?.length > 1 ? ', its ' + o.all.length + ' samples ' + Math.round(Math.min(...o.all)) + '-' + Math.round(Math.max(...o.all)) : '';
    out.push(r.save + ' ' + r.pass.padEnd(5) + ' ' + r.action + ': ' + (first ? 'first ' : '') + ref + ' -> ' + r.median + ' (' + (ch > 0 ? '+' : '') + ch + '%' + spread + ')');
  }
  return out;
}

/** a game's own load is calculating trips: its clock is held until that load's final (game/loading.ts `loadComplete`).
 * Not the demand view's `final`: until the loaded save's first result arrives the view is still the empty game's, which is final. */
const loading = async (g) => !!(await g.state.clock()).held;

function bannerText({ message, step, applied, requests = [] }) {
  const last = applied ? `last applied at ${applied.step} #${applied.seq} ${JSON.stringify(applied.edit)}` : 'no applied edit';
  const others = requests.filter((r) => r.kind !== 'edit' || r.seq !== applied?.seq)
    .map(({ kind, seq, op, q, ...args }) => `${kind} #${seq} ${JSON.stringify(op ?? q ?? args)}`);
  return `${message} [${[step, last, ...others].join(', ')}]`;
}

async function main() {
  if (opt('show', false)) {
    const rows = readLedger();
    const h = typeof opt('show') === 'string' ? opt('show') : runOf(rows.at(-1) ?? {});
    for (const [, r] of linesOf(rows, h)) {
      if (r.banners) for (const b of r.banners) log(r.save, r.pass, 'RED INVARIANT BANNER:', bannerText(b));
      else log(r.save.padEnd(5), r.pass.padEnd(5), r.action.padEnd(36), String(r.median).padStart(7), 'p90', String(r.p90).padStart(7), 'n', r.n, r.loaded ? 'loaded' : '');
    }
    return;
  }
  const ready = opt('ready');
  if (ready !== undefined) setReadyWait(process.env, ready);
  let url = String(opt('url', ''));
  const saveNames = String(opt('save', TREE_NAME ? 'nyc' : 'asia,nyc')).split(',');
  refuseReferenceInTree(opt('baseline', false) && '--baseline');
  const runs = Number(opt('runs', TREE_NAME ? 1 : 3));
  const only = opt('only', null) ? String(opt('only')).split(',') : null;
  const list = opt('list', null);
  if (list !== null && !['lines', 'stations'].includes(list)) throw new Error('--list wants lines or stations');
  const passes = opt('calculating', false) === 'only' ? ['calc'] : opt('calculating', false) ? ['quiet', 'calc'] : ['quiet'];
  const dist = opt('dist', null);
  if (dist && url) throw new Error('choose --url or --dist');
  let meta = null;
  if (dist && !opt('build')) {
    meta = readDistIdentity(resolve(dist));
    if (!meta.label || !meta.commit) throw new Error(`dist ${resolve(dist)} is missing perf-build.json label/commit (pass --build to override)`);
  }
  const hash = String(opt('build', meta ? meta.label + '-' + meta.commit : hashNow()));
  const name = 'editbench-' + process.pid;
  if (spawnSync('python', [join(MAPS, 'cores.py'), 'total'], { stdio: 'ignore', windowsHide: true, cwd: MAPS }).status !== 0) throw new Error('the cores ledger is over its cap: not measured (no measuring on an overbooked machine)');
  const drop = await takeLock();
  // T-5762: a landing's or agent's WASM build is light; the bench times the shipped profile
  if (!dist) {
    const full = spawnSync('python', [join(TREE, 'trainworld', 'tools', 'snap_wasm.py'), '--if-light', join(HOME, 'target-track'), join(HOME, 'target-demand'), join(TREE, 'trainworld', 'app')], { stdio: 'inherit', windowsHide: true, cwd: MAPS });
    if (full.status !== 0) throw new Error('the full WASM build failed: not measured');
  }
  const want = Number(opt('cores', 4));
  const cores = claim(want, name, 'edit_bench ' + hash, Math.min(want, 3));
  if (!cores) throw new Error('no free cores within 30 minutes: not measured');
  process.env.TW_CORES = String(cores);
  // the quietest cores (above Anita's two), so another session's work on the machine lands on them least
  const q0 = coreTimes(); await sleep(3000); const q1 = coreTimes();
  const quietest = [...Array(q0.length).keys()].filter((i) => i >= 2).map((i) => [i, busyOn(q0, q1, [i])]).sort((a, b) => a[1] - b[1] || b[0] - a[0]).slice(0, cores).map(([i]) => i);
  if (!process.env.TW_CORE_MASK) process.env.TW_CORE_MASK = String(quietest.reduce((m, i) => m | (1 << i), 0));
  const { openGame } = await import('../checks/lib/play.mjs');
  const { dismissLoadDialogs, pickFreePort, startVite } = await import('../checks/lib.mjs');
  const { corePlan } = await import('../checks/cores.mjs');
  const plan = corePlan();
  const noise = noiseWatch(cores);
  noise.sample();
  const since = Math.floor(Date.now() / 1000);
  const RUN = hash + '@' + new Date().toISOString().slice(0, 19).replace(/[-:T]/g, '') + '-' + process.pid;
  const all = [];
  const splits = [];
  let vite = null, srv = null;
  try {
    // started after the WASM build, so it serves what was just built
    if (dist) {
      srv = await serveBenchDist(resolve(dist));
      url = srv.url;
    } else if (!url) {
      vite = await startVite(await pickFreePort());
      url = vite.url;
    }
    log('timing ' + url + (vite ? ', this tree\'s own Vite' : ''));
    for (const sn of saveNames) {
      const file = SAVES[sn] ?? resolve(sn);
      if (!existsSync(file)) throw new Error('no save ' + file);
      for (const [index, pass] of passes.entries()) {
        const t = Date.now();
        // how busy the claimed cores are with nothing of ours running
        const c0 = coreTimes(); await sleep(2500);
        const pre = plan ? busyOn(c0, coreTimes(), plan.cores) : null;
        const c1 = coreTimes();
        log(`\n${sn} / pass ${index + 1} of ${passes.length} (${pass}): cores ` + (plan?.cores.join(',') ?? 'unpinned') + ', those cores ' + pre + '% busy before the game');
        // calc: a flag no code reads, so the cached result of this save (or of the quiet pass before) is not found
        const query = pass === 'calc' ? { perfOff: 'nocache' + process.pid + '-' + Date.now() } : '';
        const banners = [];
        const describeInvariant = (message, { worst }) => {
          const banner = { message, step: 'load', ...worst.bench };
          banners.push(banner);
          return bannerText(banner);
        };
        const g = await openGame({ url, save: file, saveVia: 'post', paused: true, query, prefix: 'tw-editbench-', size: [1400, 900], describeInvariant });
        const acc = {};
        let final = null, finalAtS = null, finalWatch = null;
        const t0 = Date.now();
        const boosting = boost(g.chrome.profile ?? g.chrome.dir ?? 'tw-editbench-');
        try {
          if (srv) await srv.verifyPage(g.page);
          if (!await g.page.evaluate(() => !!window.tw.slotLines)) {
            throw new Error('this build predates T-6758: build a tree that has it (perf_bench build <tree folder>)');
          }
          const finalWait = Number(opt('final-wait', 900));
          await dismissLoadDialogs(g.page, { timeout: finalWait * 1000 });
          if (pass === 'quiet') {
            // (held: the load's card stays up while its clock is held, which can outlast the main view's final, T-4284)
            await g.waitDemand({ timeout: finalWait * 1000, held: true }).then(() => { final = true; }, () => { final = false; });
            if (!final) log('  trips were still calculating after ' + finalWait + ' s: the quiet pass ran with them calculating');
          } else {
            final = !(await loading(g));
            if (final) log('  trips were already final: this pass is the quiet pass again');
            // the load's card covers part of the map until its final: closed as a player does, once it has its close button
            else await g.page.locator('.loading-card-close').click({ timeout: 120000 }).catch(() => log('  the load card never offered its close button'));
            finalWatch = setInterval(() => { if (finalAtS === null) loading(g).then((l) => { if (!l && finalAtS === null) finalAtS = Math.round((Date.now() - t0) / 1000); }, () => {}); }, 2000);
          }
          const records = [];
          await play(g, runs, only, acc, log, records, list);
          if (records.length) {
            splits.push({ save: sn, pass, records });
            const folder = join(HOME, 'splits');
            mkdirSync(folder, { recursive: true });
            const path = join(folder, RUN.replace(/[<>:"/\\|?*]/g, '_') + '.json');
            writeFileSync(path, JSON.stringify({ run: RUN, splits }, null, 2));
            log('  splits: ' + path);
          }
          if (finalWatch) {
            clearInterval(finalWatch);
            const d = await g.state.demand();
            if (!(await loading(g)) && finalAtS === null) finalAtS = Math.round((Date.now() - t0) / 1000);
            log('  trips ' + (finalAtS === null ? 'were still calculating at the end of the pass' : 'went final ' + finalAtS + ' s into the pass (of ' + Math.round((Date.now() - t0) / 1000) + ' s): the edits after that ran quiet') + '; demand view v' + d.version + ', newest solve v' + d.newest);
          }
          const busy = plan ? busyOn(c1, coreTimes(), plan.cores) : null;
          const rows = Object.entries(acc).map(([action, v]) => ({ action, median: r1(median(v), action.includes('px') ? 1 : 0), p90: r1(pct(v, 0.9), action.includes('px') ? 1 : 0), n: v.length, all: v.map((x) => r1(x, 1)) }));
          const line = { run: RUN, date: new Date().toISOString().slice(0, 16), hash, label: opt('label', null), save: sn, pass, final, ...(pass === 'calc' ? { finalAtS } : {}), cores: plan?.n ?? null, mask: plan?.cores.join(',') ?? null, loaded: pre != null && pre >= 15, preBusy: pre, busy, workers: plan?.workers ?? null };
          for (const r of rows) all.push({ ...line, ...r });
          log(tableFrom(rows));
          log('  ' + Math.round((Date.now() - t) / 1000) + ' s, those cores ' + busy + '% busy over the game' + (g.pageErrors().length ? ', ' + g.pageErrors().length + ' page errors: ' + String(g.pageErrors()[0]).slice(0, 120) : ''));
        } finally {
          clearInterval(boosting);
          if (finalWatch) clearInterval(finalWatch);
          await g.close().catch(() => {});
          // Close polls once more. A pass can have banners even if no sample succeeded.
          if (banners.length) all.push({ run: RUN, hash, save: sn, pass, action: 'invariants', banners });
        }
      }
    }
    noise.sample();
  } finally { srv?.close(); vite?.child.kill(); release(name); drop(); }
  const noisy = noise.stamp();
  if (noisy) { log('\nNOISY: ' + noisy + ' other cores were claimed during the run (limit 4): report these numbers as noisy and stop'); for (const r of all) r.noisy = noisy; }
  if (TREE_NAME) for (const r of all) r.tree = TREE_NAME;
  const fair = spawnSync('python', [join(MAPS, 'cores.py'), 'total', '--since', String(since)], { stdio: 'ignore', windowsHide: true, cwd: MAPS }).status === 0;
  if (!fair) log('\nTHE CORES LEDGER WENT OVER ITS CAP DURING THE RUN: nothing appended to the ledger');
  const prior = readLedger();
  if (opt('baseline', false)) {
    if (fair && !noisy) { writeFileSync(BASELINE, JSON.stringify(all)); log('\nbaseline written (' + all.length + ' lines): ' + BASELINE); }
    else log('\nBASELINE NOT WRITTEN: ' + (noisy ? 'the run was noisy' : 'the cores ledger went over its cap'));
  }
  if (TREE_NAME && existsSync(BASELINE)) {
    const bl = JSON.parse(readFileSync(BASELINE, 'utf8'));
    if (bl.length) { log('\nagainst master\'s baseline (' + bl[0].hash + ', run ' + bl[0].run + '):'); for (const l of compare(bl, all, bl[0].run)) log('  ' + l); }
  } else if (TREE_NAME) log('\nNO MASTER BASELINE (' + BASELINE + '): nothing to diff against');
  if (opt('compare', false)) { { const b = linesOf(prior, String(opt('compare'))); log('\nagainst ' + opt('compare') + (b.size ? ' (run ' + runOf([...b.values()][0]) + ')' : '') + ':'); } for (const l of compare(prior, all, String(opt('compare')))) log('  ' + l); }
  if (!opt('no-ledger', false) && fair) {
    mkdirSync(join(MAPS, 'trainworld', 'notes'), { recursive: true });
    appendFileSync(LEDGER, all.map((r) => JSON.stringify(r)).join('\n') + '\n');
    log('\n' + all.length + ' lines in notes/edit-ledger.jsonl for build ' + hash + ', run ' + RUN);
  }
}

main().then(() => process.exit(0), (e) => { console.error(e); process.exit(1); });
