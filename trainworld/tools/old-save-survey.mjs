// What a set of old saves loses in a newer build: each save opened in two builds' track models, line by line (T-7491).
//   node trainworld/tools/old-save-survey.mjs --before <build> --after <build> [--folder <folder>]
// A build is a folder with the track model's sim.js and sim_bg.wasm (app/src/wasm/track), or a built site with them in
// assets/ (artifacts/trainworld/perfbench/dist/<label>). The folder holds saves.json, [{ id, path, group }]: `sample`
// is the group whose shares stand for every public game. Written there: survey-<before>-<after>.json (every save),
// .csv (every line) and .md (the cases, commonest first), with progress in survey.log. A build's reading of a save is kept in raw/ and used again.
// The model runs alone: no water, terrain or street speeds, no riders. Both builds go without them.
import { createHash } from 'node:crypto';
import { appendFileSync, existsSync, mkdirSync, readFileSync, readdirSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { gunzipSync, gzipSync } from 'node:zlib';
import { corePlan } from '../checks/cores.mjs';
import { loadApp } from '../checks/lib.mjs';
import { progress, runChild } from '../checks/lib/progress.mjs';
import { maps } from '../checks/twpaths.mjs';

const script = fileURLToPath(import.meta.url);
const TIMEOUT_S = 1800, SLOW_S = 120;
const ALONE_BYTES = 600_000; // saves above this open one at a time: a load can take 3 GB
const CHANGED = 0.05, MUCH = 0.2, MOVED_M = 5, GONE_M = 50;
const EARTH_R = 6371008.8;

const readJson = file => JSON.parse(readFileSync(file, 'utf8'));
const readRaw = file => JSON.parse(gunzipSync(readFileSync(file)));
const sha = bytes => createHash('sha256').update(bytes).digest('hex').slice(0, 12);
const tenth = x => Math.round(x * 10) / 10;
const ground = y => Math.cosh(y / EARTH_R); // map metres per metre on the ground
const place = (x, y) => [Math.atan(Math.sinh(y / EARTH_R)), x / EARTH_R].map(r => Math.round(r * 180 / Math.PI * 1e5) / 1e5);
function write(file, data) {
  writeFileSync(file + '.part', data);
  renameSync(file + '.part', file);
}

function findBuild(dir) {
  if (existsSync(join(dir, 'sim.js'))) return { js: join(dir, 'sim.js'), wasm: join(dir, 'sim_bg.wasm') };
  const assets = join(dir, 'assets');
  for (const f of readdirSync(assets)) {
    if (!/^sim-[\w-]+\.js$/.test(f)) continue;
    const text = readFileSync(join(assets, f), 'utf8');
    if (/ as TrackApi\b/.test(text)) return { js: join(assets, f), wasm: join(assets, /sim_bg-[\w-]+\.wasm/.exec(text)[0]) };
  }
  throw new Error('No track model in ' + dir);
}

// ---- one save in one build ----

function rows(flat, stride) {
  if (flat.length % stride) throw new Error(`${flat.length} numbers do not make rows of ${stride}`);
  return Array.from({ length: flat.length / stride }, (_, i) => Array.from(flat.slice(i * stride, (i + 1) * stride)));
}

const daysOf = lineDays => new Map(Object.entries(lineDays ?? {}).filter(([, v]) => v.length).map(([id, v]) => [Number(id), rows(v, 3)]));
async function ranBefore(head, info, layout) {
  if (head.running) return head.running;
  const { ranAtSave } = await loadApp("export { ranAtSave } from '@app/src/workers/ranAtSave.ts';");
  return ranAtSave(info, daysOf(head.lineDays), (head.level ?? 0) <= layout.LEGACY_04_LEVEL);
}

async function extract({ js, wasm }, savePath, layout) {
  const { initSync, TrackApi } = await import(pathToFileURL(js));
  initSync({ module: readFileSync(wasm) });
  const file = readFileSync(savePath), save = file[0] === 0x1f ? gunzipSync(file) : file;
  const end = 8 + save.readUInt32LE(4), head = JSON.parse(save.subarray(8, end));
  let track = save.subarray(end);
  const from = performance.now();
  if (!['TWT6', 'TWT7'].includes(track.toString('latin1', 0, 4))) {
    const converted = TrackApi.convert_save_frame(track, layout.MERC_FRAME_KIND);
    if (converted.length) track = converted;
  }
  const api = new TrackApi(0, 0, true);
  api.set_load_level(head.level ?? 0);
  if (!api.load(track)) return { ok: false, error: 'The save does not load' };
  const seconds = tenth((performance.now() - from) / 1000);
  // before 0.5 a line's row ends at the cars that fit, and a bus was a third of a car
  const now = typeof api.line_issue === 'function', { LINE_COL: col } = layout;
  const upgrades = new Map(rows(api.station_upgrades(), 2));
  const crossovers = now ? null : new Set(api.crossover_edges());
  const stations = {}, edges = [], lines = {};
  for (const [id, x, y, , , , , platform, built] of rows(api.nodes_info(), layout.NODE_INFO_STRIDE)) {
    if (!(platform > 0)) continue;
    const up = upgrades.get(id) ?? 0;
    stations[id] = { x, y, platform, built, one: api.station_one(id), up: up & ~8, passing: now ? api.station_passing_state(id) > 0 : (up & 8) > 0 };
  }
  for (const [id, , , tracks, built, length] of rows(api.edges_info(), layout.EDGE_INFO_STRIDE)) {
    edges.push({ tracks, built, length, cross: now ? api.edge_crossover(id) : crossovers.has(id), xy: Array.from(api.edge_polyline(id, 0), tenth) });
  }
  const info = Array.from(api.lines_info());
  for (const row of rows(info, now ? layout.LINE_INFO_STRIDE : 22)) {
    const id = row[col.id];
    const figs = Array.from(api.line_rows(id)); // the two builds may give a different number of figures a period
    const mode = api.is_ferry(id) ? 'ferry' : api.is_bus(id) ? 'bus' : api.line_tram(id) ? 'tram' : 'train';
    const cars = mode === 'bus' ? (now ? layout.BUS_TYPES[api.bus_size(id)].ridersScale : 1 / 3) : mode === 'ferry' ? [1, 2, 8][api.ferry_boat(id)] : row[col.carsFit];
    lines[id] = {
      mode, cars, runs: row[col.running] === 1, length: row[col.length], stops: Array.from(api.line_stops(id)),
      issue: now ? api.line_issue(id) : row[col.broken] ? 'broken' : '',
      set: api.line_auto(id).length ? null : Array.from(api.line_row_trains(id)), // null: the trains follow a headway
      periods: rows(figs, figs.length / api.line_period_count(id)).map(([trip, trains, held, tph, weekendTph]) => ({ trip, trains, held, tph, weekendTph })),
    };
  }
  // US$M an hour in a weekday period. 0.4's figure leaves out the trains finishing after service ends, so 'costs more a
  // day' can list a save for that alone
  const rates = typeof api.line_run_rates === 'function' && Object.keys(lines).map(id => api.line_run_rates(Number(id)));
  const runCost = i => (rates ? rates.reduce((sum, r) => sum + r[i], 0) / 1e6 : api.running_cost_period(i));
  return {
    ok: true, seconds, city: head.city, level: head.level, day: Math.floor(head.clock / 86400), sandbox: head.mode === 'sandbox',
    stations, edges, lines,
    needed: Array.from(api.fleet_needed()), owned: layout.FLEET_FIELDS.map(k => head[k] ?? 0),
    running: layout.PERIOD_HOURS.reduce((sum, h, i) => sum + h * runCost(i), 0), upkeep: Array.from(api.upkeep()),
    changes: now ? Array.from(api.load_changes(Uint32Array.from(await ranBefore(head, info, layout)))) : [], legacy: now ? api.legacy_station_count() : 0,
    lowered: now ? api.take_counts_lowered() : false,
  };
}

// ---- the two readings against each other ----

const CELL = 200; // map metres; with GONE_M a point's own and the 8 cells around it hold every piece it could match

class Tracks {
  constructor(edges) {
    this.edges = edges;
    this.cells = new Map();
    this.segments = [];
    edges.forEach((edge, e) => {
      const { xy } = edge;
      for (let i = 2; i < xy.length; i += 2) {
        const [ax, ay, bx, by] = xy.slice(i - 2, i + 2), s = this.segments.push([ax, ay, bx, by, e]) - 1;
        const steps = Math.ceil(Math.hypot(bx - ax, by - ay) / (CELL / 2)) || 1;
        for (let k = 0, last; k <= steps; k++) {
          const key = this.key(ax + (bx - ax) * k / steps, ay + (by - ay) * k / steps);
          if (key === last) continue;
          last = key;
          if (!this.cells.has(key)) this.cells.set(key, []);
          this.cells.get(key).push(s);
        }
      }
    });
  }
  key(x, y, dx = 0, dy = 0) { return (Math.floor(x / CELL) + dx) * 4e6 + Math.floor(y / CELL) + dy; }
  * near(x, y) {
    const k = ground(y);
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) {
      for (const s of this.cells.get(this.key(x, y, dx, dy)) ?? []) {
        const [ax, ay, bx, by, e] = this.segments[s], vx = bx - ax, vy = by - ay, sq = vx * vx + vy * vy;
        const t = sq ? Math.max(0, Math.min(1, ((x - ax) * vx + (y - ay) * vy) / sq)) : 0;
        yield [Math.hypot(x - ax - t * vx, y - ay - t * vy) / k, e];
      }
    }
  }
  off(x, y) {
    let best = Infinity;
    for (const [d] of this.near(x, y)) if (d < best) best = d;
    return best;
  }
  widest(x, y) {
    let most = 0;
    for (const [d, e] of this.near(x, y)) if (d < 3 && !this.edges[e].cross) most = Math.max(most, this.edges[e].tracks);
    return most;
  }
}

// Up to 12 points along a piece, each standing for its share of the piece's metres.
function* samples({ xy, length }) {
  const part = [0];
  for (let i = 2; i < xy.length; i += 2) part.push(part.at(-1) + Math.hypot(xy[i] - xy[i - 2], xy[i + 1] - xy[i - 1]));
  const n = Math.max(1, Math.min(12, Math.ceil(length / 25)));
  for (let k = 0, i = 1; k < n && part.at(-1) > 0; k++) {
    const at = part.at(-1) * (k + 0.5) / n;
    while (part[i] < at) i++;
    const t = (at - part[i - 1]) / (part[i] - part[i - 1]), j = 2 * i;
    yield [xy[j - 2] + (xy[j] - xy[j - 2]) * t, xy[j - 1] + (xy[j + 1] - xy[j - 1]) * t, length / n];
  }
}

function strayed(edges, tracks) {
  const out = { moved: 0, gone: 0 };
  for (const edge of edges) {
    if (edge.cross) continue;
    for (const [x, y, metres] of samples(edge)) {
      const off = tracks.off(x, y);
      if (off <= MOVED_M) continue;
      const kind = off > GONE_M ? 'gone' : 'moved';
      out[kind] += metres;
      out[kind + 'At'] ??= place(x, y);
    }
  }
  return out;
}

const share = (a, b) => (a === b ? 0 : a ? b / a - 1 : Infinity);
/** the period whose figure changed most, as [before, after] */
function furthest(before, after, figure) {
  let most = [figure(before.periods[0], before), figure(after.periods[0], after)];
  before.periods.forEach((p, i) => {
    const pair = [figure(p, before), figure(after.periods[i], after)];
    if (Math.abs(share(...pair)) > Math.abs(share(...most))) most = pair;
  });
  return most;
}
const FIGURES = {
  trip: p => p.trip,
  trains: p => p.trains,
  headway: p => (p.tph ? 3600 / p.tph : Infinity),
  capacity: (p, line) => p.tph * line.cars * 160, // riders an hour each way at the rated load, RATED_PER_CAR
};

function compare(before, after) {
  const was = new Tracks(before.edges), is = new Tracks(after.edges);
  const found = {}; // case -> [{ line or station, at }]
  const add = (key, item) => (found[key] ??= []).push(item);
  const at = (reading, id) => { const s = reading.stations[id]; return s && place(s.x, s.y); };
  const lines = [], much = [];
  for (const [id, a] of Object.entries(before.lines)) {
    const b = after.lines[id], line = Number(id), where = at(before, a.stops[0]) ?? null;
    const row = { line, mode: a.mode, at: where, ran: a.runs, runs: !!b?.runs, issue: b ? b.issue : 'gone', wasIssue: a.issue, cases: [] };
    const mark = key => { row.cases.push(key); add(key, { line, at: where }); };
    lines.push(row);
    if (!b) { mark('line gone'); continue; }
    const fewer = a.set && b.set ? Math.max(0, ...a.set.map((n, i) => n - (b.set[i] ?? n))) : 0;
    if (fewer) { row.fewer = fewer; row.cases.push('stored trains lowered'); add('stored trains lowered', { line, at: where, trains: fewer }); }
    if (!a.runs || !b.runs) {
      if (a.runs) mark('stopped: ' + (b.issue || 'no trains'));
      else if (b.runs) mark('starts running');
      else if (a.issue || b.issue) mark('already stopped in 0.4');
      continue;
    }
    if (a.periods.length !== b.periods.length) { mark('periods differ'); continue; }
    for (const [name, figure] of Object.entries(FIGURES)) row[name] = furthest(a, b, figure);
    Object.assign(row, { length: [a.length, b.length], stops: [a.stops.length, b.stops.length], cars: [a.cars, b.cars] });
    const over = (name, up, down) => {
      const s = share(...row[name]);
      if (s > CHANGED) mark(up); else if (s < -CHANGED) mark(down);
    };
    over('trip', 'round trip longer', 'round trip shorter');
    over('trains', 'more trains', 'fewer trains');
    over('headway', 'trains less often', 'trains more often');
    for (const part of [0.1, 0.5]) for (const [name, what] of [['trip', 'round trip'], ['length', 'route']]) {
      if (share(...row[name]) > part) mark(`${what} over ${100 * part}% longer`);
    }
    if (a.periods.some((p, i) => p.trains - b.periods[i].trains > 2 && b.periods[i].trains < p.trains / 2)) mark('loses over half its trains and over 2');
    if (['trip', 'length', 'headway'].some(f => share(...row[f]) > MUCH)) much.push({ line, at: where });
    over('length', 'route longer', 'route shorter');
    if (a.mode !== 'bus') over('cars', 'longer trains', 'shorter trains');
    else over('cars', 'bus carries more', 'bus carries less');
    if (Math.abs(share(...row.capacity)) > CHANGED) row.cases.push('capacity');
    if (b.stops.length < a.stops.length) mark('stops lost');
    else if (b.stops.length > a.stops.length) mark('stops gained');
  }
  for (const id of Object.keys(after.lines)) if (!before.lines[id]) add('line added', { line: Number(id) });

  const spots = Object.entries(after.stations);
  for (const [id, a] of Object.entries(before.stations)) {
    const b = after.stations[id] ?? spots.find(([, s]) => Math.hypot(s.x - a.x, s.y - a.y) < 30 * ground(a.y))?.[1];
    const mark = key => add(key, { station: Number(id), at: place(a.x, a.y) });
    if (!b) { mark('station gone'); continue; }
    if (Math.hypot(a.x - b.x, a.y - b.y) / ground(a.y) > MOVED_M) mark('station moved');
    if (Math.abs(a.platform - b.platform) > 1) mark(b.platform < a.platform ? 'platforms shorter' : 'platforms longer');
    if (a.one !== b.one) mark(b.one ? 'platforms on one track now' : 'platforms on both tracks now');
    if (a.passing && !b.passing) mark('passing tracks lost');
    if (a.up & ~b.up) mark('station upgrade lost');
    const [p, q] = [was.widest(a.x, a.y), is.widest(b.x, b.y)];
    if (p !== q && !a.passing) mark(q < p ? 'fewer tracks at station' : 'more tracks at station');
  }

  const old = strayed(before.edges, is), fresh = strayed(after.edges, was);
  if (old.moved > MOVED_M) add('track moved', { at: old.movedAt, metres: Math.round(old.moved) });
  if (old.gone > MOVED_M) add('track gone', { at: old.goneAt, metres: Math.round(old.gone) });
  const crossed = new Tracks(before.edges.filter(e => e.cross));
  const middle = ({ xy }) => { const i = 2 * Math.floor(xy.length / 4); return [xy[i], xy[i + 1]]; };
  for (const e of after.edges) if (e.cross && crossed.off(...middle(e)) > GONE_M) add('crossover added', { at: place(...middle(e)) });

  const rail = r => r.edges.reduce((sum, e) => sum + (e.cross ? 0 : e.length * e.tracks), 0);
  const cost = r => r.running + r.upkeep[0];
  const costs = [cost(before), cost(after)];
  if (Math.abs(share(...costs)) > CHANGED) add(costs[1] > costs[0] ? 'costs more a day' : 'costs less a day', {});
  const short = r => r.needed.map((n, i) => Math.max(0, n - (r.owned[i] ?? 0))).reduce((x, y) => x + y, 0);
  if (short(after) > short(before)) add('needs more vehicles than owned', { vehicles: short(after) });
  if (after.legacy) add('asked to redraw platforms', { stations: after.legacy });
  for (const [name, r] of [['0.4', before], ['now', after]]) if (r.seconds > SLOW_S) add('opens slowly in ' + name, { seconds: r.seconds });
  return {
    ok: true, city: before.city, day: before.day, level: before.level, sandbox: before.sandbox,
    seconds: [before.seconds, after.seconds], costs, running: [before.running, after.running], upkeep: [before.upkeep, after.upkeep],
    rail: [rail(before), rail(after)].map(Math.round), track: { ...old, added: Math.round(fresh.moved + fresh.gone) },
    lowered: after.lowered, changes: after.changes, much, found, lines,
  };
}

// ---- the result ----

// What the update card lists: load_changes' kinds.
const CARD = { 1: 'lost over half its trains (card)', 2: 'longer route (card)', 3: 'set One way (card)', 4: 'given crossovers (card)', 5: 'passing tracks lost (card)' };
const BROKEN = /^(stopped|line gone|stops lost|station gone|track gone|does not open now|opens slowly in now)/;
const UNSEEN = /^(already stopped|given crossovers|lost over half its trains \(card\)|longer route \(card\)|set One way \(card\)|passing tracks lost \(card\)|asked to redraw|opens slowly in 0.4|starts running|on the card)/;

function verdict(save) {
  const keys = Object.keys(save.found);
  return keys.some(k => BROKEN.test(k)) ? 'broken' : keys.some(k => !UNSEEN.test(k)) ? 'small' : 'none';
}

/** the 95% range (Wilson) of a share seen in k of n, percent */
function range(k, n) {
  if (!n) return '';
  const z = 1.96, p = k / n, d = 1 + z * z / n, mid = p + z * z / (2 * n), half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n));
  return `${Math.round(100 * p)}% (${Math.max(0, Math.round(100 * (mid - half) / d))}-${Math.round(100 * (mid + half) / d)})`;
}

const size = save => (save.lines.length < 20 ? 0 : save.lines.length <= 100 ? 1 : 2);

function report(saves, names) {
  const sample = saves.filter(s => s.group === 'sample'), cases = new Map();
  for (const s of saves) for (const [key, items] of Object.entries(s.found)) {
    const c = cases.get(key) ?? cases.set(key, { saves: [], items: 0, example: null }).get(key);
    c.saves.push(s);
    c.items += items.length;
    if (!c.example && items[0]?.at) c.example = `${s.id}${items[0].line == null ? '' : ' line ' + items[0].line} ${items[0].at.join(', ')}`;
  }
  const count = (list, test) => list.filter(test).length;
  const strata = [0, 1, 2].map(k => sample.filter(s => size(s) === k));
  const out = [`# ${names[0]} against ${names[1]}: ${saves.length} saves, ${saves.reduce((n, s) => n + s.lines.length, 0)} lines`, '',
    '| case | saves | places | of the sample (95% range) | under 20 lines | 20-100 | over 100 | example |', '|---|--:|--:|--:|--:|--:|--:|---|'];
  for (const [key, c] of [...cases].sort((a, b) => BROKEN.test(b[0]) - BROKEN.test(a[0]) || b[1].saves.length - a[1].saves.length)) {
    const has = s => key in s.found;
    out.push(`| ${key} | ${c.saves.length} | ${c.items} | ${range(count(sample, has), sample.length)} | ${strata.map(l => `${count(l, has)}/${l.length}`).join(' | ')} | ${c.example ?? c.saves[0].id} |`);
  }
  out.push('', '| what a player sees | saves | of the sample |', '|---|--:|--:|');
  for (const v of ['none', 'small', 'broken']) out.push(`| ${v} | ${count(saves, s => verdict(s) === v)} | ${range(count(sample, s => verdict(s) === v), sample.length)} |`);
  const early = new Set(saves.slice(0, -50).flatMap(s => Object.keys(s.found)));
  const late = [...new Set(saves.slice(-50).flatMap(s => Object.keys(s.found)))].filter(k => !early.has(k));
  if (saves.length > 50) out.push('', `Cases first seen in the last 50 saves: ${late.length}${late.length ? ' (' + late.join(', ') + ')' : ''}`);
  return out.join('\n') + '\n';
}

function csv(saves) {
  const pairs = ['trip', 'trains', 'headway', 'capacity', 'length', 'stops'];
  const head = ['save', 'group', 'line', 'mode', 'lat', 'lon', 'ran', 'runs', 'issue', 'told', 'trains taken', ...pairs.flatMap(p => [p + ' before', p + ' after']), 'cases'];
  const body = saves.flatMap(s => s.lines.map(l => [s.id, s.group, l.line, l.mode, ...(l.at ?? ['', '']), l.ran, l.runs, l.issue, !!l.told, l.fewer ?? 0,
    ...pairs.flatMap(p => (l[p] ?? ['', '']).map(v => (typeof v === 'number' ? Number(v.toPrecision(4)) : ''))), l.cases.join('; ')]));
  return [head, ...body].map(r => r.join(',')).join('\n') + '\n';
}

async function main() {
  const { values: args } = parseArgs({ options: {
    before: { type: 'string' }, after: { type: 'string' },
    folder: { type: 'string', default: join(maps(), 'artifacts/trainworld/scratch/t7491') },
  } });
  if (!args.before || !args.after) throw new Error('Expected --before <build> --after <build>');
  const folder = resolve(args.folder), raw = join(folder, 'raw');
  mkdirSync(raw, { recursive: true });
  const logFile = join(folder, 'survey.log'), print = console.log;
  writeFileSync(logFile, '');
  console.log = (...said) => { appendFileSync(logFile, said.join(' ') + '\n'); print(...said); };
  // the app reads the page's address at import, as in held-saves.mjs
  globalThis.self ??= globalThis;
  globalThis.location ??= { search: '', hash: '', href: 'http://localhost/' };
  const app = await loadApp("export { MERC_FRAME_KIND } from '@app/src/game/frame.ts'; export { PERIOD_HOURS } from '@app/src/game/periods.ts';" +
    "export { BUS_TYPES } from '@app/src/game/trackSpecs.ts'; export { FLEET_FIELDS } from '@app/src/workers/saveFile.ts'; export { LEGACY_04_LEVEL } from '@app/src/workers/cloud.ts';" +
    "export { EDGE_INFO_STRIDE, NODE_INFO_STRIDE, LINE_INFO_STRIDE, LINE_COL } from '@app/src/workers/infoRows.ts';");
  const builds = [args.before, args.after].map(dir => {
    const b = findBuild(resolve(dir));
    return { ...b, hash: sha(readFileSync(b.wasm)) };
  });
  const seen = new Set(), saves = [];
  for (const save of readJson(join(folder, 'saves.json'))) {
    const bytes = readFileSync(save.path), hash = sha(bytes);
    if (!seen.has(hash)) saves.push({ ...save, hash, bytes: bytes.length });
    seen.add(hash);
  }
  const queue = [...saves].sort((a, b) => a.bytes - b.bytes), done = [];
  const active = new Set(), log = progress('old saves', { total: queue.length, sample: () => [...active].join(', ') });
  const layout = join(raw, 'layout.json');
  write(layout, JSON.stringify(app));
  const child = (save, ...argv) => runChild(save.id, process.execPath, ['--max-old-space-size=8192', script, ...argv], { timeout: TIMEOUT_S * 1000, every: 1e6 });
  async function open(save, build) {
    const out = join(raw, `${build.hash}-${save.hash}.json.gz`);
    if (existsSync(out)) return out;
    const { code, out: said } = await child(save, 'extract', build.js, build.wasm, save.path, layout, out);
    if (code !== 0) write(out, gzipSync(JSON.stringify({ ok: false, error: code === null ? `over ${TIMEOUT_S} s` : said.slice(-500) })));
    return out;
  }
  async function next(alone) {
    while (queue.length && (alone || queue[0].bytes < ALONE_BYTES)) {
      const save = queue.shift();
      active.add(save.id);
      const files = [];
      for (const build of builds) files.push(await open(save, build));
      const out = join(raw, `${builds.map(b => b.hash).join('-')}-${save.hash}.json`);
      const { code, out: said } = await child(save, 'compare', ...files, out);
      if (code !== 0) throw new Error(`${save.id}: ${said.slice(-800)}`);
      done.push({ ...save, path: undefined, ...readJson(out) });
      active.delete(save.id);
      log.step(save.id);
    }
  }
  await Promise.all(Array.from({ length: corePlan()?.n ?? 3 }, () => next(false)));
  await next(true);
  log.done();
  const order = new Map(saves.map((s, i) => [s.id, i]));
  done.sort((a, b) => order.get(a.id) - order.get(b.id));
  for (const save of done) {
    if (!save.ok) continue;
    const told = new Set();
    for (const [kind, id] of rows(save.changes, 3)) {
      if (kind === 0) told.add(id);
      else (save.found[CARD[kind] ?? 'card kind ' + kind] ??= []).push(kind === 5 ? { station: id } : { line: id });
    }
    for (const line of save.lines) {
      line.told = told.has(line.line);
      if (line.told && !line.ran) (save.found['on the card as stopped, did not run in 0.4'] ??= []).push({ line: line.line, at: line.at });
      const stopped = line.cases.find(c => c.startsWith('stopped'));
      if (stopped) (save.found[line.told ? 'stopped, on the card' : 'stopped, not on the card'] ??= []).push({ line: line.line, at: line.at });
    }
    const listed = new Set([1, 2, 3, 4].flatMap(k => save.found[CARD[k]] ?? []).map(x => x.line)), silent = save.much.filter(x => !listed.has(x.line));
    if (silent.length) save.found['runs over 20% slower, longer or rarer, not on the card'] = silent;
    delete save.much;
  }
  for (const save of done) save.verdict = verdict(save);
  const base = join(folder, 'survey-' + builds.map(b => b.hash).join('-'));
  write(base + '.json', JSON.stringify(done));
  write(base + '.csv', csv(done));
  write(base + '.md', report(done, builds.map(b => b.hash)));
  console.log(readFileSync(base + '.md', 'utf8') + base + '.json');
}

const [, , job, ...rest] = process.argv;
if (job === 'extract') {
  const [js, wasm, save, layout, out] = rest;
  const result = await extract({ js, wasm }, save, readJson(layout)).catch(e => ({ ok: false, error: String(e?.stack ?? e).slice(0, 500) }));
  write(out, gzipSync(JSON.stringify(result), { level: 1 }));
} else if (job === 'compare') {
  const [before, after] = rest.slice(0, 2).map(readRaw), failed = [before, after].map(r => (r.ok ? null : r.error));
  write(rest[2], JSON.stringify(before.ok && after.ok ? compare(before, after)
    : { ok: false, failed, city: before.city ?? after.city, lines: [], found: {
      ...(failed[0] ? { 'does not open in 0.4': [{}] } : {}), ...(failed[1] ? { 'does not open now': [{}] } : {}) } }));
} else await main();
