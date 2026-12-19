// T-5419: track and line invariants on Anita's real Tallinn save (artifacts/trainworld/tallinn-repro.save), each case a
// small destructive sequence on a freshly loaded copy, in a headless game of its own (its own Vite and Chrome).
//
//   node trainworld/checks/t5419-tallinn-invariants.mjs [--strict] [--landed T-5414,T-5416] [--only a,c] [--port 6173] [--save f]
//
// --port picks its Vite's port (a free one when not given; never 8800, the published build). It loads the save ten
// times: about 10 minutes.
//
// The general rules checked (notes/T-5419.md):
//   - track already placed never moves when other track, a crossover or a station is added or deleted;
//   - every running line's path is one continuous chain of pieces, out and back;
//   - a running line is one cycle a train can drive: where run 0 ends and run 1 starts (and back) the train turns on
//     the same track of the same piece, or runs on through the piece's end;
//   - a stop edit changes only that stop: one added row, the other rows kept, and no other line broken by it;
//   - a broken line says why truthfully and recovers when the stop is put back.
// Cases whose fix has not landed (`gate`) are reported but do not fail the run, unless `--strict`, or their gate is in
// `--landed`. A gated case that passes is flagged, so its gate can be dropped from the table.
import { existsSync } from 'node:fs';
import { createServer } from 'node:net';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { startVite } from './lib.mjs';
import { launchGames } from './lib/play.mjs';

const ME = fileURLToPath(import.meta.url);
const CASE_S = 300;
// artifacts/ is not in a worker's tree: the maps root's copy, from the tree or from a tree under .tw-trees
const SAVE_AT = 'artifacts/trainworld/tallinn-repro.save';

/** what each case checks, the task whose landing makes it mandatory (null: mandatory now), and whether it edits the
 * world and so starts from a fresh load (a read-only case reuses the load before it), so `--only` sees the same world
 * as a full run. Baseline on 2026-12-03 (notes/T-5419.md): the gated four fail, every other case passes. */
const CASES = [
  { id: 'continuity', title: 'every running line is one continuous chain of pieces, out and back', gate: null, fresh: true },
  { id: 'cycle', title: 'every running line turns on the track it arrived on at both ends (T-5410 1.2)', gate: 'T-5414', fresh: false },
  { id: 'b', title: '(b) island station on a double laid 10 m and 20 m apart (T-5413)', gate: null, fresh: true },
  { id: 'shift', title: 'placed track never moves on crossover and track edits', gate: null, fresh: true },
  { id: 'e', title: '(e) one-way double: far stop out, crossovers deleted, one drawn by hand, far stop back', gate: null, fresh: true },
  { id: 'f', title: '(f) two-way double with its crossovers deleted runs only as a drivable cycle', gate: null, fresh: true },
  { id: 't5407', title: 'red Line 4 exact stop removed then put back: truthful broken reason, recovery (T-5407)', gate: null, fresh: true },
  { id: 'first', title: 'red Line 4 first exact stop removed then put back by a platform click', gate: 'T-5416', fresh: true },
  { id: 'a', title: '(a) red Line 4 drops its huge loop once a crossover is drawn on its track', gate: 'T-5417', fresh: true },
  { id: 'c', title: '(c) one platform click on exact red Line 4 adds one stop, keeps the rest', gate: 'T-5416', fresh: true },
  { id: 'd', title: '(d) adding one stop to any running line breaks no line', gate: null, fresh: true },
];

// ---- in the page: reads and edits on the open game (one function, as page.evaluate sends it as source)

const PAGE = async ({ what, arg }) => {
  const tw = window.tw, w = tw.world.value;
  const E = new Map(w.edges.map((e) => [e.id, e]));
  const lineOf = (id) => w.save.lines.find((l) => Number(l.id) === Number(id));
  const rowsOf = (id) => (tw.client.lastLines ?? []).find((l) => l && l.id === Number(id))?.runRows;
  const ends = (p) => { const e = E.get(p >> 1); return e ? (p & 1 ? [e.b, e.a] : [e.a, e.b]) : null; };
  const backOf = (id) => {
    const rr = rowsOf(id), out = [];
    for (let i = 0; rr && i < rr.back.length; i += 7) { const p = (rr.back[i] << 1) | rr.back[i + 4]; if (out.at(-1) !== p) out.push(p); }
    return out;
  };
  const exactRows = (st) => {
    const v = st?.exact ? st.visits ?? [] : [], runs = [[], []];
    // line_visits rows: [run, place, node, stops_here, side, plat_place, pin]
    for (let k = 0; k + 6 < v.length; k += 7) if (v[k + 3] === 1) runs[v[k]].push({ node: v[k + 2], side: v[k + 4], place: v[k + 5] });
    return runs;
  };
  const facts = (id) => {
    const l = lineOf(id), st = w.lineStats[l.id];
    return { id: Number(l.id), name: l.name, status: st?.status ?? null, stops: l.stops.map(Number), exact: exactRows(st),
      km: st ? Math.round(st.km * 100) / 100 : null, path: st?.path ?? [], back: backOf(l.id), passed: (st?.passed ?? []).map((p) => p.node) };
  };
  const rail = () => w.save.lines.filter((l) => { const st = w.lineStats[l.id]; return st && st.path?.length && rowsOf(l.id); });

  if (what === 'edit') {
    // the answer, once the world has taken it (a refused edit leaves the world as it was)
    const w0 = tw.world.value, t = performance.now();
    const a = await tw.client.edit(arg);
    if (a?.ok !== false) while (tw.world.value === w0 && performance.now() - t < 4000) await new Promise((r) => setTimeout(r, 30));
    await new Promise((r) => setTimeout(r, 60));
    return { ok: a?.ok !== false, issues: a?.issues ?? [], line: a?.line ?? null };
  }
  if (what === 'facts') return facts(arg);
  if (what === 'lines') return w.save.lines.map((l) => ({ id: Number(l.id), name: l.name, colour: l.colour, status: w.lineStats[l.id]?.status ?? null }));
  if (what === 'reason') {
    const l = lineOf(arg), st = w.lineStats[l.id];
    if (st?.status !== 'broken') return null;
    const d = await (await import('/src/workers/clockClient.ts')).queryClock({ what: 'routeFaults', lines: [l.num], stations: [0xffffffff] });
    return d?.length && d[1] === 1 ? 'gap' : 'noRoute';
  }
  if (what === 'plats') {
    const d = await (await import('/src/workers/clockClient.ts')).queryClock({ what: 'linePlatforms', line: Number(arg) });
    const out = [];
    for (let i = 0; d && i + 6 < d.length; i += 7) out.push({ station: d[i], side: d[i + 1], on: d[i + 3] === 1, place: d[i + 4] });
    return out;
  }
  if (what === 'continuity') {
    const bad = [];
    for (const l of rail()) {
      for (const [run, path] of [[0, w.lineStats[l.id].path], [1, backOf(l.id)]]) {
        for (let i = 1; i < path.length; i++) {
          const x = ends(path[i - 1]), y = ends(path[i]);
          if (!x || !y || x[1] !== y[0]) { bad.push({ line: l.name, run, at: i, from: x, to: y }); break; }
        }
      }
    }
    return { lines: rail().length, bad };
  }
  if (what === 'cycle') {
    // where one run hands over to the next, as rows [piece, track, w0, w1, dir, stretch, pair]: a turn needs the same
    // track of the same piece at the same place; running on needs the two pieces to meet
    const row = (a, i) => a.slice(i * 7, i * 7 + 7);
    const startOf = (r) => ({ piece: r[0], track: r[1], at: r[4] ? r[3] : r[2] });
    const endOf = (r) => ({ piece: r[0], track: r[1], at: r[4] ? r[2] : r[3] });
    const nodeAt = (p) => { const e = E.get(p.piece); return !e ? null : p.at < 0.01 ? e.a : p.at > 0.99 ? e.b : null; };
    const partner = (r) => (r[6] < 0 ? r[1] : r[1] === r[6] ? r[6] + 1 : r[6]);
    const bad = [];
    let n = 0;
    for (const l of rail().filter((x) => arg === undefined || arg === null || Number(x.id) === arg)) {
      const rr = rowsOf(l.id), own = rr.own, n0 = own.length / 7;
      if (!n0) continue;
      n++;
      // a mirrored run 1 is run 0 backward on each track's partner
      const back = rr.mirror ? Array.from({ length: n0 }, (_, i) => { const r = row(own, n0 - 1 - i); return [r[0], partner(r), r[2], r[3], 1 - r[4], r[5], r[6]]; }).flat() : rr.back;
      const n1 = back.length / 7;
      const joins = n1 ? [[row(own, n0 - 1), row(back, 0), rr.runsOn[0]], [row(back, n1 - 1), row(own, 0), rr.runsOn[1]]] : [[row(own, n0 - 1), row(own, 0), rr.runsOn[0]]];
      for (const [k, [x, y, on]] of joins.entries()) {
        const a = endOf(x), b = startOf(y);
        const same = a.piece === b.piece && a.track === b.track && Math.abs(a.at - b.at) < 0.02;
        const meet = !same && nodeAt(a) !== null && nodeAt(a) === nodeAt(b);
        if (on ? !(same || meet) : !same) bad.push({ line: l.name, at: k ? 'run 1 -> run 0' : 'run 0 -> run 1', on, end: a, start: b });
      }
    }
    return { lines: n, bad };
  }
  if (what === 'detour') {
    // run 0 against the shortest track between its stops, way and turning ignored: a floor no route can beat
    const adj = new Map();
    for (const e of w.edges) for (const [u, v] of [[e.a, e.b], [e.b, e.a]]) (adj.get(u) ?? adj.set(u, []).get(u)).push([v, e.lengthM]);
    const st = w.lineStats[lineOf(arg).id];
    const at = (s) => { const n = w.nodes.get(s); return adj.has(s) ? [s] : n?.anchor !== undefined && E.get(n.anchor) ? [E.get(n.anchor).a, E.get(n.anchor).b] : []; };
    const dist = (from, to) => {
      const d = new Map(from.map((s) => [s, 0])), q = from.map((s) => [0, s]), want = new Set(to);
      while (q.length) {
        q.sort((x, y) => x[0] - y[0]);
        const [du, u] = q.shift();
        if (want.has(u)) return du;
        if (du > d.get(u)) continue;
        for (const [v, len] of adj.get(u) ?? []) if (du + len < (d.get(v) ?? Infinity)) { d.set(v, du + len); q.push([du + len, v]); }
      }
      return null;
    };
    const stops = exactRows(st)[0].length ? exactRows(st)[0].map((r) => r.node) : facts(arg).stops;
    let floor = 0;
    for (let i = 1; i < stops.length; i++) floor += dist(at(stops[i - 1]), at(stops[i])) ?? NaN;
    const run0 = st?.stopS?.[0]?.at(-1) ?? null;
    return { stops, floorKm: Math.round(floor / 10) / 100, run0Km: run0 === null ? null : Math.round(run0 / 10) / 100, status: st?.status ?? null };
  }
  // each track of a piece by its stored offsets: its points in local metres, offset from the middle
  const net = tw.tools?.pickNet ?? tw.renderer?.net;
  const tracks = (e) => {
    const pts = net?.edgePts?.get(e.id);
    if (!pts || pts.length < 6) return [];
    const offs = e.offsets?.length ? e.offsets : Array.from({ length: e.tracks * 3 }, (_, i) => (Math.floor(i / 3) - (e.tracks - 1) / 2) * (e.spacing ?? 4));
    const k = 1 / Math.cos((tw.toLngLat(pts[0], pts[1])[1] * Math.PI) / 180);
    const out = [];
    for (let t = 0; t < e.tracks; t++) {
      const line = [];
      for (let i = 0; i + 2 < pts.length; i += 3) {
        const j = i + 3 < pts.length ? i : i - 3, dx = pts[j + 3] - pts[j], dy = pts[j + 4] - pts[j + 1], l = Math.hypot(dx, dy) || 1;
        const off = e.tracks < 2 ? 0 : i === 0 ? offs[t * 3 + 1] : i + 3 >= pts.length ? offs[t * 3 + 2] : offs[t * 3];
        line.push([pts[i] + (dy / l) * off * k, pts[i + 1] - (dx / l) * off * k]);
      }
      out.push(line);
    }
    return out;
  };
  // pack metres of track `slot` of piece `edge` (its middle line when null), `frac` of the way from its end a, with
  // the chainage there
  const pointOn = (edge, slot, frac) => {
    const e = E.get(edge), pts = net.edgePts.get(edge);
    const ln = slot === null ? Array.from({ length: pts.length / 3 }, (_, i) => [pts[i * 3], pts[i * 3 + 1]]) : tracks(e)[slot];
    const seg = ln.slice(1).map((p, i) => Math.hypot(p[0] - ln[i][0], p[1] - ln[i][1])), total = seg.reduce((a, b) => a + b, 0);
    let want = frac * total, i = 0;
    while (i < seg.length - 1 && want > seg[i]) { want -= seg[i]; i++; }
    const u = seg[i] ? want / seg[i] : 0, x = ln[i][0] + (ln[i + 1][0] - ln[i][0]) * u, y = ln[i][1] + (ln[i + 1][1] - ln[i][1]) * u;
    const [lng, lat] = tw.toLngLat(x, y), p = tw.lngLatToPack(lng, lat);
    return { x: p.x, y: p.y, s: frac * e.lengthM, lngLat: [lng, lat] };
  };
  if (what === 'slotPoint') return pointOn(arg.edge, arg.slot, arg.frac);
  if (what === 'pieceAt') {
    // the double whose middle line passes nearest [lng, lat], and how far along it that is (pieces split since)
    const c = tw.lngLatToPack(arg[0], arg[1]);
    let best = null;
    for (const e of w.edges.filter((x) => x.tracks === 2)) {
      for (let f = 0; f <= 1.0001; f += 0.01) {
        const p = pointOn(e.id, null, f), d = Math.hypot(p.x - c.x, p.y - c.y);
        if (!best || d < best.d) best = { edge: e.id, frac: f, d };
      }
    }
    return best;
  }
  if (what === 'snap') {
    // every track as now drawn, kept in the page for the next 'snap' to compare against
    const all = new Map(w.edges.map((e) => [e.id, tracks(e)]));
    if (arg?.keep) { window.__t5419 = { all, ids: new Set(w.edges.map((e) => e.id)) }; return { edges: all.size }; }
    // 'moved': each track kept from the snapshot (not on a piece deleted on purpose) must still have a drawn track
    // within 0.5 m of its middle points
    const was = window.__t5419;
    const segs = [];
    for (const ls of all.values()) for (const ln of ls) for (let i = 1; i < ln.length; i++) segs.push([ln[i - 1], ln[i]]);
    const near = (p) => {
      let best = Infinity;
      for (const [a, b] of segs) {
        if (Math.max(a[0], b[0]) < p[0] - 200 || Math.min(a[0], b[0]) > p[0] + 200) continue;
        if (Math.max(a[1], b[1]) < p[1] - 200 || Math.min(a[1], b[1]) > p[1] + 200) continue;
        const dx = b[0] - a[0], dy = b[1] - a[1], L = dx * dx + dy * dy || 1, u = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L));
        best = Math.min(best, Math.hypot(a[0] + u * dx - p[0], a[1] + u * dy - p[1]));
      }
      return best;
    };
    const gone = new Set(arg?.gone ?? []), moved = [];
    for (const [id, ls] of was.all) {
      if (gone.has(id)) continue;
      for (const [t, ln] of ls.entries()) {
        const mids = ln.slice(1, -1).filter((_, i) => i % 3 === 0);
        for (const p of mids.length ? mids : [[(ln[0][0] + ln.at(-1)[0]) / 2, (ln[0][1] + ln.at(-1)[1]) / 2]]) {
          const d = near(p) * Math.cos((tw.toLngLat(p[0], p[1])[1] * Math.PI) / 180);
          if (d > 0.5) { moved.push({ piece: id, track: t, m: Math.round(d * 10) / 10 }); break; }
        }
      }
    }
    return { checked: was.all.size - gone.size, moved: moved.slice(0, 12), movedN: moved.length };
  }
  if (what === 'station') {
    // a station with the station tool's `template` (0 side platforms, 1 island) `frac` along piece `edge`: the
    // platforms it got
    const e = E.get(arg.edge), p = pointOn(arg.edge, null, arg.frac ?? 0.5);
    const before = new Set(w.save.stations.map((s) => s.num));
    const a = await tw.client.edit({ op: 'addStation', at: { kind: 'edge', edge: e.id, x: p.x, y: p.y, pick: { template: arg.template, count: 2, x: p.x, y: p.y } }, platform: 120, name: '' });
    const t = performance.now();
    while (tw.world.value.save.stations.every((s) => before.has(s.num)) && performance.now() - t < 4000) await new Promise((r) => setTimeout(r, 30));
    const s = tw.world.value.save.stations.find((x) => !before.has(x.num));
    const n = s ? tw.world.value.nodes.get(s.num) : null;
    return { ok: a?.ok !== false && !!s, issues: a?.issues ?? [], station: s?.num ?? null, slots: n?.slots ?? null };
  }
  if (what === 'empty') {
    // a spot with no node within `m` metres, searched outward from [lng, lat]
    const [lng0, lat0] = arg.near, k = Math.cos(lat0 * Math.PI / 180), ns = [...w.nodes.values()];
    for (let r = 0; r < 12; r++) for (let a = 0; a < 8; a++) {
      const lng = lng0 + (r * 0.01 * Math.cos(a * Math.PI / 4)) / k, lat = lat0 + r * 0.01 * Math.sin(a * Math.PI / 4);
      if (ns.every((n) => Math.hypot((n.lng - lng) * k, n.lat - lat) * 111320 > arg.m)) return [lng, lat];
    }
    return null;
  }
  if (what === 'nearStation') {
    // the rail station nearest station `from`, within `km`, other than those in `not`
    const o = w.nodes.get(arg.from), k = Math.cos((o.lat * Math.PI) / 180);
    const m = (s) => Math.hypot((s.lng - o.lng) * k, s.lat - o.lat) * 111.32;
    const rail = new Set(w.edges.flatMap((e) => [e.a, e.b]));
    const c = w.save.stations.filter((s) => !arg.not.includes(s.num) && (rail.has(s.num) || w.nodes.get(s.num)?.anchor !== undefined) && m(s) <= arg.km);
    return c.sort((x, y) => m(x) - m(y))[0]?.num ?? null;
  }
  if (what === 'node') { const n = w.nodes.get(arg); return n ? [n.lng, n.lat] : null; }
  if (what === 'pack') return arg.map(([lng, lat]) => tw.lngLatToPack(lng, lat));
  if (what === 'newEdges') return w.edges.filter((e) => !arg?.includes(e.id)).map((e) => ({ id: e.id, a: e.a, b: e.b, tracks: e.tracks, built: e.built, join: e.join ?? 0, lengthM: Math.round(e.lengthM), oneWay: e.oneWay ?? 0, lines: e.lines ?? [] }));
  throw new Error(`no page read ${what}`);
};

// ---- each case, given the open game (`page`)

const ev = (page, what, arg) => page.evaluate(PAGE, { what, arg });
const edit = (page, op) => ev(page, 'edit', op);

export async function runCase(id, { page }) {
  return CASE_RUN[id](page);
}

const CASE_RUN = {
  async continuity(page) {
    const r = await ev(page, 'continuity');
    return { pass: r.lines > 0 && r.bad.length === 0, lines: r.lines, bad: r.bad };
  },
  async cycle(page) {
    const r = await ev(page, 'cycle'), badLines = [...new Set(r.bad.map((b) => b.line))];
    // the counts come before `bad` so the 900-character log line keeps them on saves with many failing lines
    return { pass: r.lines > 0 && r.bad.length === 0, lines: r.lines, badEnds: r.bad.length, badLineCount: badLines.length, badLines, bad: r.bad };
  },
  async b(page) {
    const out = {};
    let at = await ev(page, 'empty', { near: [24.70, 59.40], m: 1500 });
    for (const spacing of [10, 20]) {
      const d = await double(page, at, { spacing, km: 0.6 });
      const s = d.piece === null ? { ok: false, issues: d.issues } : await ev(page, 'station', { edge: d.piece, template: 1 });
      out[`${spacing} m`] = { ...s, pass: s.ok && s.slots?.length === 2 };
      at = [at[0], at[1] + 0.01];
    }
    return { pass: Object.values(out).every((x) => x.pass), ...out };
  },
  async a(page) {
    // a crossover drawn by hand on the longest double red Line 4 runs over: the line is worked out again on the track
    // as it now is, so it drops its loop (as it does when one of its stops is put back, `byStopEdit`)
    const L = await lineNamed(page, 'Line 4', '#d7263d');
    const short = (d) => d.run0Km !== null && d.run0Km <= Math.max(2 * d.floorKm, d.floorKm + 1);
    const stored = await ev(page, 'detour', L), f = await ev(page, 'facts', L);
    const pieces = (await ev(page, 'newEdges', null)).filter((e) => e.tracks === 2 && f.path.some((p) => p >> 1 === e.id));
    const longest = pieces.sort((x, y) => y.lengthM - x.lengthM)[0];
    const x = await crossover(page, (await ev(page, 'slotPoint', { edge: longest.id, slot: null, frac: 0.4 })).lngLat);
    const built = await edit(page, { op: 'constructAll' });
    const afterTrack = await ev(page, 'detour', L);
    const row = f.exact[0][1];
    await edit(page, { op: 'dropExactStop', line: L, run: 0, index: 1 });
    await edit(page, { op: 'addExactStopAfter', line: L, run: 0, after: 0, station: row.node, side: row.side, place: row.place });
    const byStopEdit = await ev(page, 'detour', L);
    return { pass: x.ok && built.ok && afterTrack.status === 'running' && short(afterTrack), stored, crossover: { piece: longest.id, ok: x.ok, issues: x.issues }, built: { ok: built.ok, issues: built.issues }, afterTrack, byStopEdit };
  },
  async c(page) {
    // a click on an unlit platform of a station red Line 4 runs through: exactly one row more, the others kept in order
    const L = await lineNamed(page, 'Line 4', '#d7263d');
    const f0 = await ev(page, 'facts', L), tries = [];
    for (const station of f0.passed.filter((s) => !f0.stops.includes(s))) {
      const click = await clickPlatform(page, L, station);
      if (!click.ok) { tries.push({ station, refused: click.tried.map((t) => t.issues.join(',')) }); continue; }
      const f1 = await ev(page, 'facts', L);
      const kept = f0.exact.every((run, k) => isSubsequence(run.map((r) => r.node), f1.exact[k].map((r) => r.node)));
      const added = f1.exact.flat().length - f0.exact.flat().length;
      return { pass: kept && added === 1 && f1.status === 'running', station, before: rowsText(f0), after: rowsText(f1), added, kept, status: f1.status, refusedFirst: tries };
    }
    return { pass: false, error: 'no platform click was taken', tries };
  },
  async d(page) {
    // one stop added to each running rail line (each undone after): a station it runs through, and the nearest one
    // past its first stop, which makes it a new end where turnbacks may be laid. No line breaks.
    const lines = (await ev(page, 'lines')).filter((l) => l.status === 'running');
    const tries = [];
    for (const l of lines) {
      const f = await ev(page, 'facts', l.id);
      if (!f.path.length) continue;
      const beyond = await ev(page, 'nearStation', { from: f.stops[0], not: [...f.stops, ...f.passed], km: 2 });
      for (const station of [f.passed.find((s) => !f.stops.includes(s)), beyond].filter((s) => s !== undefined && s !== null)) {
        const before = await ev(page, 'lines');
        const r = f.exact[0].length ? await clickPlatform(page, l.id, station) : await edit(page, { op: 'toggleStop', line: l.id, station });
        const after = await ev(page, 'lines');
        const broke = after.filter((x) => x.status === 'broken' && before.find((y) => y.id === x.id)?.status === 'running').map((x) => x.name);
        const t = { line: l.name, station, taken: r.ok, broke };
        tries.push(t);
        if (r.ok) t.undone = (await edit(page, { op: 'undo' })).ok;
      }
    }
    return { pass: tries.some((t) => t.taken) && tries.every((t) => !t.broke.length && (!t.taken || t.undone)), tries };
  },
  async shift(page) {
    // a crossover drawn by hand between the two tracks of a constructed double, constructed, then deleted; and a new
    // double joined onto the end of one: no other track moves
    const out = {};
    const site = await layout(page, { oneWay: false, line: false });
    await ev(page, 'snap', { keep: true });
    const x = await crossover(page, site.mark);
    const built = await edit(page, { op: 'constructAll' });
    out.crossover = { ok: x.ok && built.ok, issues: [...x.issues, ...built.issues], ...(await ev(page, 'snap', {})) };
    await ev(page, 'snap', { keep: true });
    const gone = (await ev(page, 'newEdges', null)).filter((e) => e.join && x.made.some((m) => m.id === e.id)).map((e) => e.id);
    const del = await edit(page, { op: 'removePieces', edges: gone, stations: [] });
    out.deleted = { ok: del.ok && gone.length > 0, pieces: gone, ...(await ev(page, 'snap', { gone })) };
    await ev(page, 'snap', { keep: true });
    const far = await ev(page, 'node', site.end);
    const end = await ev(page, 'pack', [[far[0] + 0.01, far[1] + 0.003]]);
    const r = await edit(page, { op: 'route', from: { kind: 'node', node: site.end }, to: { kind: 'free', x: end[0].x, y: end[0].y, level: 0 }, pis: [], tracks: 2 });
    out.extended = { ok: r.ok, issues: r.issues, ...(await ev(page, 'snap', {})) };
    return { pass: [out.crossover, out.deleted, out.extended].every((s) => s.ok && s.movedN === 0), ...out };
  },
  e: (page) => turnaround(page, true),
  f: (page) => turnaround(page, false),
  t5407: (page) => dropAndPutBack(page, false),
  first: (page) => dropAndPutBack(page, true),
};

/** Each exact row of red Line 4 (only its very first row when `first`, else every other) taken out, then put back:
 * where the line broke, by a click on the station's unlit platform (the T-5407 recovery), else (or with no unlit
 * platform) by the list's own insert. Broken by a stop edit is never blamed on track that is still there, and once put back the line runs with the
 * same stops (the recovery may put the stop in either run). */
async function dropAndPutBack(page, first) {
  const L = await lineNamed(page, 'Line 4', '#d7263d');
  const f0 = await ev(page, 'facts', L), rows0 = rowsText(f0), key0 = rowsKey(f0), tries = [];
  let restored = true;
  for (const [run, list] of f0.exact.entries()) {
    for (const [index, row] of list.entries()) {
      if (!restored) break;
      if ((run === 0 && index === 0) !== first) continue;
      const drop = await edit(page, { op: 'dropExactStop', line: L, run, index });
      const f1 = await ev(page, 'facts', L), why = await ev(page, 'reason', L);
      let back = { ok: false };
      if (drop.ok && (f1.status === 'broken' || index === 0)) back = await clickPlatform(page, L, row.node);
      // a station the other run still stops at has no unlit platform to click: the list's insert puts it back
      if (drop.ok && !back.ok && !back.tried?.length && index > 0) back = await edit(page, { op: 'addExactStopAfter', line: L, run, after: index - 1, station: row.node, side: row.side, place: row.place });
      const f2 = await ev(page, 'facts', L);
      const t = { row: `run ${run} #${index} station ${row.node}`, dropped: drop.ok, status: f1.status, reason: why, putBack: back.ok, ...(back.tried && !back.ok ? { refused: back.tried } : {}), after: f2.status, rows: rowsText(f2) };
      t.pass = drop.ok && (f1.status !== 'broken' || why === 'noRoute') && back.ok && f2.status === 'running' && stationsOf(f2) === stationsOf(f0);
      tries.push(t);
      // back to the very rows (platform side and place too) before the next row is tried
      for (let k = 0; k < 3 && rowsKey(await ev(page, 'facts', L)) !== key0; k++) if (!(await edit(page, { op: 'undo' })).ok) break;
      restored = rowsKey(await ev(page, 'facts', L)) === key0;
      if (!restored) { t.pass = false; t.notRestored = rowsText(await ev(page, 'facts', L)); }
    }
  }
  // t5407 must see the line broken at least once, or its reason and recovery went untested
  const tested = tries.length > 0 && (first || tries.some((t) => t.status === 'broken'));
  return { pass: tested && tries.every((t) => t.pass), rows: rows0, tries };
}

const stationsOf = (f) => f.exact.flat().map((r) => r.node).sort((x, y) => x - y).join(' ');
const rowsText = (f) => f.exact.map((run) => run.map((r) => r.node).join(' ')).join(' | ');
const rowsKey = (f) => JSON.stringify(f.exact.map((run) => run.map((r) => [r.node, r.side, r.place])));

/** the line by its name, and its colour when two share the name */
async function lineNamed(page, name, colour = null) {
  const ls = (await ev(page, 'lines')).filter((l) => l.name === name && (!colour || l.colour === colour));
  if (ls.length !== 1) throw new Error(`${ls.length} lines named ${name}${colour ? ` in ${colour}` : ''}`);
  return ls[0].id;
}

/** a click on a platform of `station` the line does not stop at, as the line tool sends it (`platformStop`): the first
 * platform it takes */
async function clickPlatform(page, line, station) {
  const plats = (await ev(page, 'plats', line)).filter((p) => p.station === station && !p.on);
  const tried = [];
  for (const p of plats) {
    const r = await edit(page, { op: 'platformStop', line, station, side: p.side, place: p.place });
    tried.push({ side: p.side, place: p.place, ok: r.ok, issues: r.issues });
    if (r.ok) return { ok: true, tried };
  }
  return { ok: false, tried };
}

/** (e) and (f): a 2-station line on a constructed double of its own, run one way per track (`oneWay`) or both ways. Its
 * far stop is taken out and its auto crossovers deleted; on one-way track a crossover is drawn by hand before the far
 * platform; then the far stop is put back. Whenever the line runs, it must be a cycle a train can drive. */
async function turnaround(page, oneWay) {
  const site = await layout(page, { oneWay, line: true }), L = site.line;
  const state = async (what) => {
    const f = await ev(page, 'facts', L), c = await ev(page, 'cycle', L);
    return { what, status: f.status, stops: f.stops, drivable: f.status !== 'running' || c.bad.length === 0, ...(c.bad.length ? { jump: c.bad[0] } : {}) };
  };
  const steps = [await state(`laid with ${site.crossovers.length} auto crossovers`)];
  // a crossover a line runs over cannot be deleted, so the line is cut to one stop first
  const out = await edit(page, { op: 'toggleStop', line: L, station: site.s2 });
  steps.push({ ...(await state('far stop taken out')), taken: out.ok });
  const del = await edit(page, { op: 'removePieces', edges: site.crossovers, stations: [] });
  steps.push({ ...(await state('auto crossovers deleted')), deleted: del.ok, issues: del.issues });
  let hand = null;
  if (oneWay) {
    hand = await crossover(page, site.mark);
    const built = await edit(page, { op: 'constructAll' });
    hand = { ...hand, ok: hand.ok && built.ok, issues: [...hand.issues, ...built.issues] };
    steps.push({ ...(await state('crossover drawn by hand before the far platform')), drawn: hand.ok, issues: hand.issues });
  }
  const put = await edit(page, { op: 'toggleStop', line: L, station: site.s2 });
  // with the stop refused there is nothing new to lay or build
  const fin = put.ok ? await edit(page, { op: 'finalizeLineCrossovers', line: L }) : { ok: true, issues: [] };
  const built = put.ok ? await constructLeft(page) : { ok: true, issues: [] };
  steps.push({ ...(await state('far stop put back, constructed')), taken: put.ok, laid: fin.ok, built: built.ok, issues: [...put.issues, ...fin.issues, ...built.issues] });
  const last = steps.at(-1);
  // two-way track may turn anywhere, so a refusal there is acceptable; on one-way track the hand-drawn crossover
  // must be enough
  const pass = out.ok && del.ok && fin.ok && built.ok && steps.every((s) => s.drivable) && (!oneWay || (hand.ok && put.ok && last.status === 'running'));
  return { pass, steps };
}

/** a 2-station blueprint-free double of its own, `oneWay` per track or not, with a line between the stations when
 * `line`: its piece, end node, stations, line and the crossovers its line had laid */
async function layout(page, { oneWay, line }) {
  // open ground south of the centre; where the ground there refuses a station (a slope), the next spot
  let d, s1, s2, why = [];
  for (const near of [[24.70, 59.40], [24.66, 59.38], [24.80, 59.38], [24.60, 59.42], [24.85, 59.40]]) {
    d = await double(page, await ev(page, 'empty', { near, m: 1500 }), { km: 1.2 });
    if (d.piece === null) { why.push(...d.issues); continue; }
    s1 = await ev(page, 'station', { edge: d.piece, template: 0, frac: 0.3 });
    // the far station near the piece's end, its platform leaving a short tail past it (T-5410 (e))
    s2 = s1.ok ? await ev(page, 'station', { edge: d.piece, template: 0, frac: 0.93 }) : s1;
    if (s1.ok && s2.ok) break;
    why.push(...s2.issues);
  }
  if (!s1?.ok || !s2?.ok) throw new Error(`no site took a line: ${why.join(', ')}`);
  const mark = (await ev(page, 'slotPoint', { edge: d.piece, slot: null, frac: 0.8 })).lngLat;
  const must = async (what, op) => {
    const r = await edit(page, op);
    if (!r.ok) throw new Error(`${what} refused: ${r.issues.join(', ')}`);
    return r;
  };
  await must('construction', { op: 'constructAll' });
  if (oneWay) await must('ways', { op: 'trackWays', edges: [d.piece, d.piece], slots: [0, 1], ways: [1, 2] });
  const ids0 = await edgeIds(page);
  let L = null;
  if (line) {
    L = (await must('line', { op: 'addLine', stops: [s1.station], name: 'T-5419', colour: '#0a7d3b' })).line;
    await must('second stop', { op: 'toggleStop', line: L, station: s2.station });
    await must('line crossovers', { op: 'finalizeLineCrossovers', line: L });
    const r = await constructLeft(page);
    if (!r.ok) throw new Error(`construction of the line refused: ${r.issues.join(', ')}`);
  }
  const joins = (await ev(page, 'newEdges', ids0)).filter((e) => e.join);
  // the line must run over built track before its far stop is taken out, or (e)/(f) test a blueprint
  if (joins.some((e) => !e.built)) throw new Error(`crossovers left in blueprint: ${joins.filter((e) => !e.built).map((e) => e.id).join(', ')}`);
  // one-way tracks can only turn over crossovers, so none laid means the auto layer was not exercised
  if (line && oneWay && !joins.length) throw new Error('the one-way line was laid with no auto crossovers');
  const crossovers = joins.map((e) => e.id);
  return { piece: d.piece, end: d.made.find((e) => e.id === d.piece).b, mark, s1: s1.station, s2: s2.station, line: L, crossovers };
}

/** a crossover drawn by hand from track 1 of the double at [lng, lat] to its track 0 50 m on toward its end b, as the
 * track tool's two clicks send it: a train run toward b on track 0 turns back over it onto track 1 */
async function crossover(page, at) {
  const { edge: piece, frac } = await ev(page, 'pieceAt', at);
  const len = (await ev(page, 'newEdges', null)).find((e) => e.id === piece).lengthM;
  const p = await ev(page, 'slotPoint', { edge: piece, slot: 1, frac }), q = await ev(page, 'slotPoint', { edge: piece, slot: 0, frac: Math.min(0.98, frac + 50 / len) });
  const ids0 = await edgeIds(page);
  const r = await edit(page, { op: 'route', from: { kind: 'edge', edge: piece, x: p.x, y: p.y }, to: { kind: 'edge', edge: piece, x: q.x, y: q.y }, pis: [], tracks: 1,
    pick: [{ piece, slot: 1, s: p.s }, { piece, slot: 0, s: q.s }] });
  return { ...r, made: await ev(page, 'newEdges', ids0) };
}

/** Construct where a blueprint may or may not be left: on built host track `finalizeLineCrossovers` builds and pays for
 * the line's crossovers itself, so `NothingToConstruct` alone is no refusal; any other issue still is */
async function constructLeft(page) {
  const r = await edit(page, { op: 'constructAll' });
  return !r.ok && r.issues.length === 1 && r.issues[0] === 'NothingToConstruct' ? { ok: true, issues: [] } : r;
}

const edgeIds = async (page) => (await ev(page, 'newEdges', null)).map((e) => e.id);

const isSubsequence = (a, b) => { let i = 0; for (const x of b) if (x === a[i]) i++; return i === a.length; };

/** a straight blueprint double from `at` eastward, `km` long, its tracks `spacing` m apart: the piece it laid */
async function double(page, at, { spacing = 4, km = 1, tracks = 2 } = {}) {
  const ids0 = await edgeIds(page);
  const dLng = km / (111.32 * Math.cos((at[1] * Math.PI) / 180));
  const [p, q] = await ev(page, 'pack', [at, [at[0] + dLng, at[1]]]);
  const r = await edit(page, { op: 'route', from: { kind: 'free', x: p.x, y: p.y, level: 0 }, to: { kind: 'free', x: q.x, y: q.y, level: 0 }, pis: [], tracks, spacing });
  const made = await ev(page, 'newEdges', ids0);
  return { ...r, piece: made.find((e) => e.tracks === tracks)?.id ?? null, made };
}

// ---- the runner

/** `--name value` or `--name=value`; null when absent */
function opt(name) {
  const eq = process.argv.find((a) => a.startsWith(`--${name}=`));
  if (eq) return eq.slice(name.length + 3);
  const i = process.argv.indexOf(`--${name}`);
  return i > 0 && i + 1 < process.argv.length ? process.argv[i + 1] : null;
}

async function freePort() {
  const s = createServer();
  await new Promise((ok, fail) => { s.once('error', fail); s.listen(0, '127.0.0.1', ok); });
  const { port } = s.address();
  await new Promise((ok) => s.close(ok));
  return port;
}

const within = (p, ms, what) => {
  let timer;
  return Promise.race([p, new Promise((_, fail) => { timer = setTimeout(() => fail(new Error(`${what}: over ${ms / 1000} s`)), ms); })]).finally(() => clearTimeout(timer));
};

/** the exit code: 0 all mandatory cases pass, 1 one fails, 2 the run could not start */
async function main() {
  const strict = process.argv.includes('--strict');
  const landed = new Set((opt('landed') ?? '').split(',').filter(Boolean));
  const only = opt('only')?.split(',');
  const save = [opt('save'), resolve(SAVE_AT), resolve(ME, '../../..', SAVE_AT), resolve(ME, '../../../../..', SAVE_AT)].find((p) => p && existsSync(p));
  if (!save) { console.log(`no ${SAVE_AT}; pass --save`); return 2; }
  const given = opt('port');
  const port = given === null ? await freePort() : Number(given);
  if (!Number.isInteger(port) || port <= 0 || port === 8800) { console.log(`--port ${given}: not a port this check may start its Vite on (8800 is the published build)`); return 2; }
  let vite = null, games = null, g = null, fails = 0, flips = 0;
  try {
    vite = await startVite(port);
    games = await launchGames({ prefix: 'tw-t5419-' });
    for (const c of CASES.filter((x) => !only || only.includes(x.id))) {
      if (c.fresh || !g) {
        await g?.close().catch(() => {});
        g = null;
        try { g = await games.open({ url: vite.url, save, saveVia: 'post' }); } catch (e) { console.log(`load failed: ${e.message}`); return 2; }
      }
      let res;
      try { res = await within(runCase(c.id, g), CASE_S * 1000, c.id); } catch (e) {
        res = { pass: false, error: String(e?.message ?? e).slice(0, 400) };
        // a case cut short leaves the world half edited: the next case loads afresh
        await g.close().catch(() => {});
        g = null;
      }
      const must = strict || !c.gate || landed.has(c.gate);
      const tag = res.pass ? 'PASS' : must ? 'FAIL' : 'open';
      if (!res.pass && must) fails++;
      if (res.pass && !must) flips++;
      console.log(`${tag.padEnd(4)} ${c.id.padEnd(10)} ${c.title}${c.gate ? ` [${c.gate}]` : ''}${res.pass && !must ? '  <- passes before its gate: drop the gate' : ''}`);
      const { pass, ...rest } = res;
      console.log('     ' + JSON.stringify(rest).slice(0, 900));
    }
  } finally {
    await games?.close().catch(() => {});
    vite?.child.kill();
  }
  console.log(`${fails ? 'FAILED' : 'ok'}: ${fails} mandatory failing, ${flips} gated passing early`);
  return fails ? 1 : 0;
}

// file URLs compared case-blind: Windows may hand argv[1] with a lower-case drive letter
if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href.toLowerCase() === import.meta.url.toLowerCase()) process.exit(await main());
