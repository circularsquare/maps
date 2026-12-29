// T-4248 landing 5: the map with a moved seam (docs/world.md "The seam"). One game is opened twice, as it is and with
// `&seam=<longitude>`, which has the track model cut the world there; both play the same script (previews, edits, undo, redo,
// Construct, a move of built track, trains, questions, the schematic, a save) and every message the clock worker posts is
// recorded. Each number has to be the same in both, and so have the exported save and the picture on screen.
//   node trainworld/checks/t4248-seam.mjs [url] [real|new|<path of a save>] [--seam=100] [--at=-73.98,40.73] [--bare]
//     (from the maps root; default http://localhost:6171/ real)
//   --seam: 100 puts New York on the copy of the world past 180, -60 too, -100 leaves its x as it is. -180 is the control, the
//     same game twice: what differs there is the order things came in, not the seam
//   --at: where the script lays its own track
//   --bare: on a computer without terrain and road data, construct as if it were there
import { existsSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { launchGames } from './lib/play.mjs';
import { REAL_SAVE } from './lib.mjs';

const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const opt = (k, d) => process.argv.find((a) => a.startsWith(`--${k}=`))?.slice(k.length + 3) ?? d;
const URL_ = args[0] ?? 'http://localhost:6171/', GAME = args[1] ?? 'real', SEAM = opt('seam', '100');
const AT = opt('at', '-73.98,40.73').split(',').map(Number), BARE = process.argv.includes('--bare');
const SAVE = GAME === 'new' ? null : GAME === 'real' ? REAL_SAVE : GAME;
if (SAVE && !existsSync(SAVE)) { console.error(`no save at ${SAVE}`); process.exit(2); }

/** in the page, before it loads: every message of the clock worker kept as text, by the step it came in */
function record() {
  const W = window.Worker;
  window.__rec = []; window.__step = 'open';
  const plain = (v) => {
    if (typeof v === 'number') return Number.isFinite(v) ? v : String(v);
    if (typeof v === 'bigint') return String(v);
    if (v === null || v === undefined || typeof v === 'function') return null;
    if (typeof v !== 'object') return v;
    if (ArrayBuffer.isView(v)) return Array.from(v, plain);
    if (v instanceof ArrayBuffer) return v.byteLength;
    if (v instanceof Map) return [...v].map(([a, b]) => [plain(a), plain(b)]);
    if (v instanceof Set || Array.isArray(v)) return [...v].map(plain);
    return Object.fromEntries(Object.entries(v).map(([k, q]) => [k, plain(q)]));
  };
  window.Worker = function (u, o) {
    const w = new W(u, o);
    if (/clock\.worker/.test(String(u))) {
      w.addEventListener('message', ({ data }) => {
        if (data?.kind === 'exported') window.__export = data.parts;
        if (data?.kind === 'state') window.__owes = data.state?.rows ? performance.now() + 5000 : 0; // the panels' rows alone: the whole one comes later, or none
        if (data?.kind === 'answer' && data.seq === window.__asked) window.__asked = 0;
        if (window.__step !== 'open') window.__rec.push([window.__step, data?.kind ?? '', JSON.stringify(plain(data))]);
      });
    }
    return w;
  };
  window.Worker.prototype = W.prototype;
}

/** in the page: the script; what came back that is no number of the worker's */
async function play([lng, lat]) {
  const tw = window.tw, c = tw.client, log = [], sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  tw.clock.setRunning?.(false);
  // at rest, so that both games are compared at the same moment: nothing owed, nothing posted for `quiet` ms, and then a
  // question answered with nothing posted before it
  let asked = 4e6;
  const idle = async (quiet) => {
    const t0 = performance.now(), late = () => performance.now() - t0 > 60000, own = () => window.__rec.filter(([, kind]) => kind !== 'answer').length;
    for (let done = false; !done && !late();) {
      let n = -1;
      for (let t = performance.now(); performance.now() - t < quiet && !late(); await sleep(20)) if (own() !== n || window.__owes > performance.now() || tw.unsettled().length) (n = own()), (t = performance.now());
      window.__asked = ++asked;
      c.post({ kind: 'query', seq: asked, q: { what: 'lineMarks', line: 0 } });
      while (window.__asked && !late()) await sleep(20);
      done = own() === n;
    }
    if (late()) log.push(`${window.__step}: not at rest after a minute`);
  };
  tw.map.jumpTo({ center: [lng, lat], zoom: 13 });
  await idle(1500);
  let k = 0, seq = 5e6;
  const step = (name) => { window.__step = `${String(++k).padStart(3, '0')} ${name}`; };
  const edit = async (op, quiet = 400) => {
    step(op.op);
    const a = await c.edit(op);
    await idle(quiet);
    log.push(`${window.__step}: ${a?.ok ? 'ok' : JSON.stringify(a?.issues)}`);
    return a ?? {};
  };
  const post = async (m, name = m.kind) => {
    step(name);
    const from = window.__rec.length, mine = `"seq":${++seq}`;
    c.post({ seq, ...m });
    for (let i = 0; i < 500 && !window.__rec.slice(from).some(([, , text]) => text.includes(mine)); i++) await sleep(20);
    await idle(150);
  };
  const ask = (q) => post({ kind: 'query', q }, `ask ${q.what}`);
  const mm = (v) => Math.round(v * 1000) * 0.001, P = tw.lngLatToPack(lng, lat), X = (x) => mm(P.x + x), Y = (y) => mm(P.y + y);
  const nodes = () => [...tw.world.value.nodes.values()], edges = () => [...tw.world.value.edges.values()];
  const lines = () => tw.world.value.save.lines.map((l) => +(l.num ?? l.id));
  const near = (x, y) => nodes().reduce((b, n) => { const d = Math.hypot(n.x - X(x), n.y - Y(y)); return d < b[0] ? [d, n.id] : b; }, [Infinity, -1])[1];
  const free = (x, y, level = 0) => ({ kind: 'free', x: X(x), y: Y(y), level }), at = (x, y) => ({ kind: 'node', node: near(x, y) });
  const pi = (x, y, level = 0) => ({ x: X(x), y: Y(y), level }), xy = (...p) => p.flatMap(([x, y, ...kind]) => [X(x), Y(y), ...kind]);

  // the lines and track there are
  for (const line of lines().slice(0, 12)) {
    for (const what of ['stopTiers', 'markerTiers', 'linePlatforms', 'linePlatformVisits', 'droppableCrossovers', 'lineMarks', 'lineProfile']) await ask({ what, line });
    const stop = tw.world.value.save.lines.find((l) => +(l.num ?? l.id) === line)?.stops?.at(-1);
    if (stop !== undefined) {
      await ask({ what: 'editPath', op: { op: 'toggleStop', line, station: Number(stop) } });
      await ask({ what: 'stationPicture', node: Number(stop) });
      await edit({ op: 'toggleStop', line, station: Number(stop) });
      await edit({ op: 'undo' });
    }
    await edit({ op: 'setTrainCount', line, trains: [5, 3, 2] });
  }
  for (const { id, x, y } of nodes().slice(0, 4)) {
    const to = { node: id, x: mm(x + 40), y: mm(y + 30) };
    await post({ kind: 'previewNode', ...to });
    await edit({ op: 'moveNode', ...to });
    await edit({ op: 'undo' });
  }

  // its own: a curve with stations, a branch, a line over it, buildings, a bus, a ferry
  await post({ kind: 'preview', from: free(0, 0), to: free(3000, 900), pis: [pi(1500, 0)], tracks: 2, through: true });
  await edit({ op: 'route', from: free(0, 0), to: free(3000, 900), pis: [pi(1500, 0)], tracks: 2, through: true });
  const first = edges().at(-1)?.id;
  await post({ kind: 'preview', from: at(3000, 900), to: free(6000, -400), pis: [pi(4500, 1500)], tracks: 4, through: true });
  await edit({ op: 'route', from: at(3000, 900), to: free(6000, -400), pis: [pi(4500, 1500)], tracks: 2, through: true });
  const made = [];
  for (const [x, y] of [[0, 0], [3000, 900], [6000, -400]]) made.push((await edit({ op: 'addStation', at: at(x, y), platform: 200, name: `Seam ${x}` })).stations?.[0]);
  await post({ kind: 'previewStation', at: { kind: 'edge', edge: first, x: X(800), y: Y(0), pick: { template: 1, count: 1, x: X(800), y: Y(0) } }, platform: 200 });
  await edit({ op: 'route', from: { kind: 'edge', edge: first, x: X(1300), y: Y(5) }, to: free(2600, -1500), pis: [pi(2000, -100)], tracks: 2, through: true });
  await edit({ op: 'route', from: free(1700, -2500, 1), to: free(1700, 3000, 1), pis: [pi(1900, 500, 1)], tracks: 2, through: true });
  const over = edges().at(-1)?.id;
  await ask({ what: 'edgePis', edge: over });
  await post({ kind: 'previewEdge', edge: over, pis: [{ x: X(1950), y: Y(500) }] });
  await edit({ op: 'edgePis', edge: over, pis: [{ x: X(1950), y: Y(500) }] });
  await edit({ op: 'undo' });
  await edit({ op: 'redo' });
  if (made.every((s) => s !== undefined)) await edit({ op: 'addLine', stops: made, name: 'Seam', colour: '#d7263d' });
  await post({ kind: 'query', q: { what: 'buildingQuote', id: null, corners: xy([-100, -100], [100, -100], [100, 100], [-100, 100]) } }, 'ask buildingQuote');
  await edit({ op: 'addBuilding', corners: xy([-100, -100], [100, -100], [100, 100], [-100, 100]), name: '' });
  const bus = [[0, -300, 1], [900, -350, 0], [1500, -900, 1], [2600, -1700, 1]];
  await edit({ op: 'addBusLine', route: xy(...bus), name: 'Seam bus', colour: '#aa7700' }, 3000); // (its roads and its drawing come later)
  const ferry = [[-1000, 3500, 1, 11], [0, 3900, 0, 11], [2000, 4200, 2, 11], [4000, 3700, 1, 11]];
  await edit({ op: 'addFerryLine', ports: [ferry[0], ferry[3]].map(([x, y], i) => ({ x: X(x), y: Y(y - 60), bx: X(x), by: Y(y), name: `Seam port ${i}` })), route: xy(...ferry), name: 'Seam boat', colour: '#008899' }, 3000);
  await edit({ op: 'constructAll' });
  for (const line of lines().slice(-3)) await edit({ op: 'setTrainCount', line, trains: [4, 3, 2] });
  // built track moved: the move plan
  const end = near(6000, -400);
  await post({ kind: 'previewNode', node: end, x: X(6100), y: Y(-300) });
  await edit({ op: 'moveNode', node: end, x: X(6100), y: Y(-300) });
  step('schematic');
  c.post({ kind: 'diagram', on: true });
  await idle(3000);
  c.post({ kind: 'diagram', on: false });
  step('save');
  c.post({ kind: 'export' });
  for (let i = 0; i < 300 && !window.__export; i++) await sleep(100);
  step('end');
  tw.map.jumpTo({ center: [lng + 0.02, lat + 0.004], zoom: 13.2 });
  await sleep(2500);
  const bytes = [];
  for (const p of window.__export ?? []) bytes.push(...new Uint8Array(p.buffer ?? p));
  const cut = tw.anchor().cut;
  // the save opened again, as the second of the session: the map is held as before (an opening sets an anchor of its own)
  tw.map.jumpTo({ center: [lng + 20, lat], zoom: 13 });
  await idle(1500);
  step('open again');
  c.post({ kind: 'import', bytes: new Uint8Array(bytes).buffer });
  for (let i = 0; i < 600 && !window.__rec.some(([s, kind]) => s === window.__step && kind === 'loaded'); i++) await sleep(100);
  await idle(3000);
  return { log, bytes, cut, again: tw.anchor().cut, stats: Object.values(tw.world.value.lineStats).map((s) => [s.status, s.riders ?? null, s.lengthM ?? null]) };
}

const games = await launchGames({ prefix: 'tw-seam-' });
await games.chrome.ctx.addInitScript(record);
if (BARE) {
  await games.chrome.ctx.route(/clockGround\.ts/, async (route) => {
    const response = await route.fetch(), body = (await response.text()).replace(/function missingTerrain\(/, 'function missingTerrain(){return 0}function _missing(').replace(/roadFeed\.missing\(/g, '((x)=>0)(');
    await route.fulfill({ response, body });
  });
}
const runs = [];
try {
  for (const seam of [null, SEAM]) {
    const g = await games.open({ url: URL_, save: SAVE, query: seam === null ? '' : `seam=${seam}` });
    if (!BARE) await g.waitDemand();
    const r = await g.page.evaluate(play, AT);
    if (!BARE) { await g.waitDemand(); r.riders = await g.page.evaluate(() => Object.values(window.tw.world.value.lineStats).map((s) => s.riders ?? null)); }
    r.rec = await g.page.evaluate(() => window.__rec);
    r.shot = await g.shot(`t4248-seam-${seam ?? 'none'}.png`);
    runs.push(r);
    await g.page.close();
  }
} finally { await games.close(); }

const [a, b] = runs, fails = [];
const same = (what, x, y) => { if (JSON.stringify(x) !== JSON.stringify(y)) fails.push(`${what} differ`); };
if (a.cut !== -180 || (b.cut === -180) !== (SEAM === '-180')) fails.push(`the seam: ${a.cut}, then ${b.cut}`);
same('the answers to the edits', a.log, b.log);
same('the lines', a.stats, b.stats);
same('the riders', a.riders, b.riders);

// the save: the same network to the byte, and the same header but for the game's clock and what it counts
// (`lineage` has the game's random name; the demand worked out so far, which --bare does not wait for)
const SAVE_CLOCK = new Set(['clock', 'lineage', ...(BARE ? ['demandFine', 'demandBuilt'] : [])]);
const [sa, sb] = runs.map((r) => (r.bytes.length ? gunzipSync(Buffer.from(r.bytes)) : Buffer.alloc(0)));
const parts = (b) => { const n = b.length ? b.readUInt32LE(4) : 0; return [n ? JSON.parse(b.subarray(8, 8 + n)) : {}, b.subarray(8 + n)]; };
const [[ha, ta], [hb, tb]] = [parts(sa), parts(sb)];
// (the network keeps the moment of some edits, the header's `clock` to the bit)
const f64 = (v) => { const q = Buffer.alloc(8); q.writeDoubleLE(v); return q; };
if (ha.clock !== undefined) for (let i = ta.indexOf(f64(ha.clock)); i >= 0; i = ta.indexOf(f64(ha.clock), i + 8)) if (tb.length >= i + 8 && tb.subarray(i, i + 8).equals(f64(hb.clock))) f64(hb.clock).copy(ta, i);
const headers = [...new Set([...Object.keys(ha), ...Object.keys(hb)])].filter((k) => JSON.stringify(ha[k]) !== JSON.stringify(hb[k])), wrong = headers.filter((k) => !SAVE_CLOCK.has(k));
const off = ta.length === tb.length ? [...ta.keys()].filter((i) => ta[i] !== tb[i]) : [];
console.log(`the save: a network of ${ta.length} and ${tb.length} bytes, ${off.length} of them differ (${off.slice(0, 40)}); in the header ${headers.join(', ') || 'nothing'}`);
if (!ta.length || !ta.equals(tb)) fails.push('the saved network differs');
if (wrong.length) fails.push(`the save's ${wrong.join(', ')} differ`);
if (b.again !== b.cut || a.again !== a.cut) fails.push(`the save opened again: drawn as cut at ${a.again} and ${b.again}, not ${a.cut} and ${b.cut}`);

// (answers to the page's own questions come at any time, so only the script's are compared)
// every number posted, by step and kind of message, from the last of each backwards (a first one may come before the script)
const TIMED = new Set(['saved', 'ground', 'error', 'workedFigures', 'saveSlots', 'exported', 'busy', 'working']), CLOCK = new Set(['slot', 'ms', 'timing', 'at', 'version', 'epoch', 'seq', 'serial', 'base', 'generation', 'bendGeneration', 'effectiveAt', 'why', 'anchor', 'edit', 'upTo']);
const MAP_W = 40075016.686, NEAR = 0.1;
const by = (r) => { const m = new Map(); for (const [step, kind, text] of r.rec) if (!TIMED.has(kind) && !(kind === 'answer' && +/"seq":(\d+)/.exec(text)[1] < 5e6)) { const k = `${step} | ${kind}${(kind === 'trips' && /"epoch":\d+/.exec(text)?.[0]) || ''}`; m.set(k, [...(m.get(k) ?? []), text]); } return m; };
const [ma, mb] = [by(a), by(b)], worst = new Map();
let numbers = 0, now = '';
const note = (path, d, x, y) => { const w = worst.get(path) ?? { n: 0, d: 0, steps: new Set() }; w.n++; w.steps.add(now); if (d >= w.d) Object.assign(w, { d, x, y }); worst.set(path, w); };
// (`board`: the trips' riders, there once the demand is, which --bare does not wait for)
const compare = (x, y, path) => {
  if (typeof x === 'number' && typeof y === 'number') {
    numbers++;
    let d = Math.abs(x - y);
    // a path asked for is in the worker's own map units, which the page's anchor takes on any copy of the world
    if (path.startsWith('answer')) d = Math.min(d, Math.abs(d - MAP_W));
    if (d > 1e-3) note(path, d, x, y);
  } else if (x && y && typeof x === 'object' && typeof y === 'object') {
    if (Array.isArray(x) && x.length !== y.length) note(`${path}.length`, Infinity, x.length, y.length);
    else for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) if (!CLOCK.has(k) && !/(Ms|Max)$/.test(k) && k !== 'moneyPatch' && !(BARE && k === 'board') && !(k === 'patch' && path.endsWith('.net'))) compare(x[k] ?? null, y[k] ?? null, Array.isArray(x) ? `${path}[]` : `${path}.${k}`);
  } else if (x !== y && !(path.startsWith('trips') && (x === null || y === null))) note(path, Infinity, x, y); // (riders come with the trips or after them)
};
// (a network ahead of its rows, trips sent again and what the demand is told come once or not for several edits, by the time there is)
const EITHER = /\| (netAhead|snapshot|trips("epoch":\d+)?)$/;
let missing = 0;
for (const k of new Set([...ma.keys(), ...mb.keys()])) {
  const x = ma.get(k) ?? [], y = mb.get(k) ?? [];
  if (!x.length || !y.length) {
    missing++;
    const fine = EITHER.test(k);
    console.log(`${fine ? '  ' : '! '}only in one: ${k}`);
    if (!fine) fails.push(`${k} came in one game only`);
    continue;
  }
  now = k.split(' | ')[0];
  // (of the states and an hour's trips of one step the last: how many come before it is a matter of time)
  for (let i = 1; i <= (/\| (state|trips.*)$/.test(k) ? 1 : Math.min(x.length, y.length)); i++) compare(JSON.parse(x.at(-i)), JSON.parse(y.at(-i)), k.split('| ')[1]);
}
// a segment's words: an angle in 32767ths, none at a point where two tracks meet (the last bit says which); a place in 256ths; a
// schematic's shape is cut to its corners within 15 m, and the last bit says which of two corners as far out is kept
const WORDS = (path, d) => /\.band\[\]$/.test(path) || (/\.places\[\]$/.test(path) && d <= 1) || (path === 'diagramGraph.graphs[].hop[]' && d <= 30);
for (const [path, w] of [...worst].sort((p, q) => q[1].d - p[1].d)) {
  const fine = w.d <= NEAR || WORDS(path, w.d);
  console.log(`${fine ? '  ' : '! '}${path}: ${w.n} differ, most by ${w.d} (${JSON.stringify(w.x)} and ${JSON.stringify(w.y)}), in ${[...w.steps].slice(0, 3).join(', ')}`);
  if (!fine) fails.push(path);
}
console.log(`${numbers} numbers compared, ${missing} kinds of message in one run only; pictures: ${runs.map((r) => r.shot).join(' ')}`);
if (numbers < 1000) fails.push('too few numbers to say');
if (fails.length) { console.error(`FAIL t4248-seam: ${fails.join('; ')}`); process.exit(1); }
console.log('PASS t4248-seam');
