// Save conversions and repairs must preserve rail, running routes and peak service, and leave no diagonal links.
// node trainworld/checks/held-saves.mjs [--landing] [--new <track WASM directory>] [--root <held folder>]
// node trainworld/checks/held-saves.mjs --detours [--against <previous JSON>] [--out <folder>] [--new <track WASM directory>]
// pin --wasm <dir> --why "<answer>" (--rail | --all | (--lines <save>:<ids>)... | --stopped <save>:<ids> | [--add <file.save>] [--add-list <json> --from <folder>])
// pin --wasm <dir> (--rail-loss <save> --why "<answer>")...
// pin --wasm <dir> --why "<answer>" --stop-count <save>:<id>
// pin --wasm <dir> --why "<answer>" --tph  (fill missing peak rates from master)
// pin --wasm <dir> (--fewer-trains <save> <id> --why "<answer>")... (combine approvals when several failures affect a save)
// The reference holds the routes from before T-6551 plus the approved changes in its pin history. Approve only what Anita or a decision covers.
// A landing takes the approvals on `agent-tree.mjs finish`, one save per flag, each with --why "<decision and reason>":
//   --pin "<held.save>:<id,id,...>"      a changed route: only running lines whose stop count didn't change, or a running
//                                        line the reference lacks
//   --stop-count "<held.save>:<id>"      one running line's changed stop count, pinned with its route as it is now
//   --fewer-trains "<held.save>" <id>    only that line's lower peak rate
//   --stopped "<held.save>:<id,id,...>"  a line whose only failure is `stopped`: it leaves the reference
//   --rail-loss "<held.save>"            a loss over 1 m: updates only that save's rail total
// Any other failure still blocks. The landing rechecks the verdict under its lock and writes approvals after master moves.
// Every line that runs on opening needs an entry; the check prints the `pin --lines` command for those without one.
// By hand, `pin` runs with main's or an archived WASM, and --lines repeats, one per save. A missing rail total
// only warns: --rail with master's WASM fills the missing ones. --all replaces the whole reference: only when Anita approves that.
// --new <main tree's app/src/wasm/track> shows whether master already fails.
import { execFileSync, fork } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readFileSync, realpathSync, renameSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { gunzipSync } from 'node:zlib';
import { corePlan, MACHINE_EXIT } from './cores.mjs';
import { progress } from './lib/progress.mjs';
import { maps } from './twpaths.mjs';

const script = fileURLToPath(import.meta.url);
const loadPath = /^trainworld\/sim\/src\/track\/(?:save\/|(?:save|legacy|wasm\/(?:saves|mend)|world\/load)\.rs$)/;
const loadName = /\b(?:settle_old_joins|meet_old_joins|meet_pairs|pair_met_ends|drop_cross_pairs|off_track_pairs|pin_station_runs|faces_onto_pieces|init_legacy_spreads|mark_legacy_stations|home_saved|tidy_network|lay_old_loops|lay_old_passing|keep_backs|save::(?:\w*LEVEL|OLD_\w+)|conns_old|cycle_lenient|load_level|lay_turn|lay_line|lay_input|lay_past_split|spot_past_split|try_turns|mend_one|set_line_with_service|put_line_with_service|write_line_with_service|RestoreLine|sync_stops)\b/;

export function saveLoadReason(dir, base, head) {
  const scope = ['--', 'trainworld/sim/', ':!*tests.rs', ':!**/tests/**'];
  const git = (...args) => execFileSync('git', [...args, ...scope], {
    cwd: dir, windowsHide: true, encoding: 'utf8', maxBuffer: 1 << 28,
  }).split('\n').filter(Boolean);
  const diff = (...opts) => git('diff', '--no-renames', ...opts, base, ...(head ? [head] : []));
  const added = head ? [] : git('ls-files', '--others', '--exclude-standard');
  const paths = [...diff('--name-only'), ...added];
  const file = paths.find(p => p.startsWith('trainworld/sim/save-levels/')) ?? paths.find(p => loadPath.test(p));
  if (file || !paths.length) return file ?? null;
  // The Rust hunk header catches a changed body even when the signature didn't move.
  const changed = diff('-U0').filter(l => /^@@|^[+-](?![+-]{2} )/.test(l)).map(l => l.startsWith('@@') ? l : l.slice(1));
  for (const path of added) if (path.endsWith('.rs')) {
    for (const line of readFileSync(join(dir, path), 'utf8').split('\n')) changed.push(line);
  }
  for (const line of changed) {
    if (/^\s*\/\//.test(line)) continue;
    const match = loadName.exec(line);
    if (match) return match[0];
  }
  return null;
}

const sha = bytes => createHash('sha1').update(bytes).digest('hex');
const tenth = x => Math.round(x * 10) / 10;
const toleranceMetres = 1;

function railLength(edges, { EDGE_INFO_STRIDE, EDGE_COL }) {
  let metres = 0;
  for (let i = 0; i < edges.length; i += EDGE_INFO_STRIDE) {
    metres += edges[i + EDGE_COL.length] * edges[i + EDGE_COL.tracks];
  }
  if (!Number.isFinite(metres)) throw new Error('Invalid rail length');
  return metres;
}

// Use the longest piece's first rail to estimate ground metres per map unit, as in the T-6604 diagnosis.
function scaleOf(api, edges, { EDGE_INFO_STRIDE, EDGE_COL, RAIL_TRACK }, [stride, , , point]) {
  let longest = 0, piece;
  for (let i = 0; i < edges.length; i += EDGE_INFO_STRIDE) {
    const length = tenth(edges[i + EDGE_COL.length]);
    if (length > longest) { longest = length; piece = edges[i + EDGE_COL.id]; }
  }
  const v = api.rail_polylines(), start = 1 + v[0] * stride;
  for (let i = 1; i < start; i += stride) {
    if (v[i] !== piece || v[i + 5] !== RAIL_TRACK) continue;
    const first = start + v[i + stride - 2] * point, end = first + v[i + stride - 1] * point;
    let length = 0;
    for (let j = first + point; j < end; j += point) length += Math.hypot(v[j] - v[j - point], v[j + 1] - v[j + 1 - point]);
    return length ? longest / length : 1;
  }
  return 1;
}

function routes(api, v, { LINE_COL: col, LINE_INFO_STRIDE, LINE_STROKE }, [, stride, , , point]) {
  const lines = {}, info = api.lines_info();
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    const id = info[i + col.id];
    // A train allocation can change independently of whether the line still works.
    if (!info[i + col.ok] || info[i + col.broken]) continue;
    const tph = info[i + col.tph];
    if (!Number.isFinite(tph) || tph < 0) throw new Error('Invalid peak rate for L' + id);
    lines[id] = { name: api.line_name(id), stops: api.line_stops(id).length, length: tenth(info[i + col.length]), tph, runs: [[], []] };
  }
  const start = 1 + v[0] * stride;
  for (let i = 1; i < start; i += stride) {
    const line = lines[v[i]];
    if (!line || v[i + 13] !== -1 || (v[i + 8] & LINE_STROKE)) continue;
    const run = line.runs[v[i + 1]], first = v[i + stride - 2], count = v[i + stride - 1];
    for (let j = 0; j < count; j++) {
      if (j % 3 && j !== count - 1) continue;
      const p = start + (first + j) * point;
      run.push([tenth(v[p]), tenth(v[p + 1])]);
    }
  }
  return lines;
}

function distance(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], squared = dx * dx + dy * dy;
  const t = squared ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / squared)) : 0;
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}

function off(a, b, scale) {
  let length = 0, at;
  for (let i = 0; i < a.length; i++) {
    const p = a[i];
    let d = b.length === 1 ? distance(p, b[0], b[0]) : Infinity;
    for (let j = 1; j < b.length && d * scale > 8; j++) d = Math.min(d, distance(p, b[j - 1], b[j]));
    if (d * scale > 8) {
      at ??= p;
      if (i) length += Math.hypot(p[0] - a[i - 1][0], p[1] - a[i - 1][1]) * scale;
    }
  }
  return { metres: Math.round(length), at };
}

function railLossReason(old, railMetres) {
  const lost = (old.railMetres ?? railMetres) - railMetres;
  return lost > toleranceMetres ? 'lost ' + tenth(lost) + ' m of rail' : null;
}

function diagonalLeads(api, edges, { EDGE_INFO_STRIDE, EDGE_COL }) {
  const tracks = new Map();
  for (let i = 0; i < edges.length; i += EDGE_INFO_STRIDE) {
    tracks.set(edges[i + EDGE_COL.id], edges[i + EDGE_COL.tracks]);
  }
  const rows = api.track_rows(), start = 1 + 7 * rows[0], nodes = new Set();
  let count = 0;
  for (let i = start; i + 5 < rows.length; i += 6) {
    if ((tracks.get(rows[i + 1]) ?? 0) >= 2 && (tracks.get(rows[i + 5]) ?? 0) >= 2) {
      count++;
      nodes.add(rows[i]);
    }
  }
  return { count, nodes: [...nodes].sort((a, b) => a - b) };
}

function unjoinedMeets(api) {
  if (typeof api.unjoined_meets !== 'function') {
    throw new Error('WASM lacks unjoined_meets export; rebuild WASM');
  }
  const raw = api.unjoined_meets();
  const nodes = new Set();
  for (let i = 0; i + 2 < raw.length; i += 3) nodes.add(raw[i]);
  return { count: Math.floor(raw.length / 3), nodes: [...nodes].sort((a, b) => a - b) };
}

export function compare(old, lines, railMetres, leads = { count: 0, nodes: [] }, meets = { count: 0, nodes: [] }) {
  const loss = railLossReason(old, railMetres);
  const failures = loss ? [{ railMetres, reasons: [loss] }] : [];
  if (leads?.count) {
    failures.push({
      reasons: [leads.count + ' diagonal ' + (leads.count === 1 ? 'link' : 'links') + ' at nodes ' + leads.nodes.join(', ')],
    });
  }
  if (meets?.count) {
    failures.push({
      reasons: [meets.count + ' unjoined ' + (meets.count === 1 ? 'meet' : 'meets') + ' at nodes ' + meets.nodes.join(', ')],
    });
  }
  // Every running line is watched: one without an entry would later stop unseen.
  for (const id of new Set([...Object.keys(old.lines), ...Object.keys(lines)])) {
    const before = old.lines[id], after = lines[id], reasons = [];
    if (!before) reasons.push('runs but is not in the reference');
    else if (!after) reasons.push('stopped');
    else {
      if (before.tph != null && after.tph < before.tph * 0.98) {
        failures.push({ id, name: before.name, tph: after.tph, reasons: ['trains an hour ' + tenth(before.tph) + ' -> ' + tenth(after.tph)] });
      }
      if (before.stops !== after.stops) reasons.push('stops ' + before.stops + ' -> ' + after.stops);
      if (Math.abs(before.length - after.length) > toleranceMetres) reasons.push('length ' + before.length + ' -> ' + after.length + ' m');
      for (const [run, a] of before.runs.entries()) {
        const b = after.runs[run];
        if (a.length === b.length && a.every(([x, y], i) => x === b[i][0] && y === b[i][1])) continue;
        for (const [side, result] of [['old', off(a, b, old.scale)], ['new', off(b, a, old.scale)]]) {
          if (result.metres > 100) reasons.push(side + ' run ' + run + ' ' + result.metres + ' m off, leaving at (' + result.at + ')');
        }
      }
    }
    if (reasons.length) failures.push({ id, name: (before ?? after).name, reasons, route: after });
  }
  return failures;
}

async function afterLoad(api, { LINE_COL, LINE_INFO_STRIDE }) {
  const { decodeDetours } = await import('../app/src/workers/infoRows.ts');
  const lines = {}, info = api.lines_info();
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    const id = info[i + LINE_COL.id];
    const detours = decodeDetours(api.line_detours(id)).map(({ from, to, real, short, place }) => ({
      from, to, fromName: api.node_name(from), toName: api.node_name(to), place,
      real, short, extraKm: Math.round(real - short) / 1000,
    }));
    lines[id] = { name: api.line_name(id), detours };
  }
  return lines;
}

async function extract({ wasm, track, level, convert, layout, old, railOnly, detours }) {
  const { initSync, TrackApi } = await import(pathToFileURL(join(wasm, 'sim.js')));
  initSync({ module: readFileSync(join(wasm, 'sim_bg.wasm')) });
  const api = new TrackApi(0, 0, true);
  try {
    if (convert != null) {
      const net = TrackApi.convert_save_frame(track, convert);
      if (net.length) track = net;
    }
    api.set_load_level(level);
    const start = performance.now();
    if (!api.load(track)) throw new Error('load returned false');
    if (detours) return await afterLoad(api, layout);
    const seconds = (performance.now() - start) / 1000;
    const edges = api.edges_info(), railMetres = railLength(edges, layout);
    if (railOnly) return { railMetres };
    const strides = TrackApi.polyline_strides(), rows = api.line_polylines(), lines = routes(api, rows, layout, strides);
    const leads = diagonalLeads(api, edges, layout);
    if (!old) return { seconds, scale: scaleOf(api, edges, layout, strides), lines, railMetres };
    const failures = compare(old, lines, railMetres, leads, unjoinedMeets(api));
    appGlobals();
    const { i5Breaks } = await import(layout.appUrl);
    const breaks = i5Breaks(api, rows, api.stop_stand_points());
    for (const b of breaks) failures.push({ reasons: [`I5 L${b.line} node ${b.node} ${b.cause}: ${b.detail}`] });
    return failures;
  } catch (error) {
    return { error: String(error) };
  } finally { api.free(); }
}

function child(job) {
  return new Promise((accept, reject) => {
    const worker = fork(script, ['extract'], { windowsHide: true, serialization: 'advanced' });
    let result;
    worker.once('error', reject);
    worker.once('message', data => { result = data; });
    worker.once('exit', code => code === 0 && result ? accept(result) : reject(new Error('extract exited ' + code)));
    worker.send(job);
  });
}

// The app reads the view hash at import, in the parent and the save readers.
function appGlobals() {
  globalThis.self ??= globalThis;
  globalThis.location ??= { search: '', hash: '', href: 'http://localhost/' };
}

export async function loadSaveLayout() {
  const { loadApp } = await import('./lib.mjs');
  appGlobals();
  // The readers import this same bundle, so Vite only builds I5 once.
  const { i5Breaks, ...layout } = await loadApp(
    "export const appUrl = import.meta.url;" +
    "export { isMercTrack } from '@app/src/workers/saveFile.ts'; export { MERC_FRAME_KIND } from '@app/src/game/frame.ts';" +
    "export { LINE_STROKE, RAIL_TRACK, i5Breaks } from '@app/src/workers/railPolylines.ts';" +
    "export { EDGE_INFO_STRIDE, EDGE_COL, LINE_INFO_STRIDE, LINE_COL } from '@app/src/workers/infoRows.ts';");
  return layout;
}

// An approval cannot cover a stopped line or a change in another line, and a stop count changes only when it was named as one.
// A line without an entry gets the whole of what runs now.
export function acceptedRoutes(before, after, ids, newCount = false) {
  const lines = { ...before };
  for (const id of ids) {
    if (!after[id] || (newCount && !before[id])) throw new Error('Line must run in both builds: L' + id);
    if (!before[id]) {
      lines[id] = after[id];
      continue;
    }
    const { stops, length, runs } = after[id];
    if ((before[id].stops !== stops) !== newCount) throw new Error('Stop count ' + (newCount ? 'unchanged' : 'changed') + ': L' + id);
    lines[id] = { ...before[id], stops, length, runs };
  }
  return lines;
}

export function fillPeakRates(save, before, after) {
  for (const [id, line] of Object.entries(before)) {
    if (line.tph != null) continue;
    if (!after[id]) throw new Error(save + ' L' + id + ' stopped while pinning peak rates');
    line.tph = after[id].tph;
  }
}

async function run(names, saves, folder, wasm, pin, after) {
  const n = corePlan()?.n ?? 3;
  const { isMercTrack, MERC_FRAME_KIND, ...layout } = await loadSaveLayout();
  const queue = [...names].sort((a, b) => (saves[b].seconds ?? 0) - (saves[a].seconds ?? 0));
  const active = new Set(), failures = [];
  const log = progress('held saves', { total: queue.length, sample: () => [...active].join(', ') });
  async function next() {
    while (queue.length) {
      const save = queue.shift(), old = saves[save];
      active.add(save);
      let raw = readFileSync(join(folder, save));
      if (sha(raw) !== old.sha1) throw new Error('Held bytes changed for ' + save);
      if (raw[0] === 0x1f) raw = gunzipSync(raw);
      const end = 8 + raw.readUInt32LE(4), track = raw.subarray(end);
      const level = JSON.parse(raw.subarray(8, end)).level ?? 0;
      const convert = isMercTrack(track) ? null : MERC_FRAME_KIND;
      const result = await child({ wasm, track, level, convert, layout, old: pin || after ? null : old, railOnly: pin?.rail, detours: !!after });
      if (result.error) failures.push({ save, reasons: ['save no longer loads: ' + result.error] });
      else if (after) after[save] = { sha1: old.sha1, lines: result };
      else if (pin?.lines) old.lines = acceptedRoutes(old.lines, result.lines, pin.lines[save]);
      else if (pin?.tph) fillPeakRates(save, old.lines, result.lines);
      else if (pin) Object.assign(old, result);
      else for (const failure of result) failures.push({ save, ...failure });
      active.delete(save);
      log.step(save);
    }
  }
  try { await Promise.all(Array.from({ length: n }, next)); }
  finally { log.done(); }
  return failures;
}

function add(files, folder, saves) {
  const known = new Set(Object.values(saves).map(s => s.sha1)), names = [];
  mkdirSync(folder, { recursive: true });
  for (const file of files) {
    const sha1 = sha(readFileSync(file));
    if (known.has(sha1)) continue;
    let name = basename(file);
    if (saves[name]) name = basename(dirname(file)) + '-' + name;
    if (saves[name]) throw new Error('Held name already taken: ' + name);
    copyFileSync(file, join(folder, name));
    known.add(sha1);
    saves[name] = { sha1 };
    names.push(name);
  }
  return names;
}

function write(file, value) {
  mkdirSync(dirname(file), { recursive: true });
  const tmp = file + '.' + process.pid;
  writeFileSync(tmp, JSON.stringify(value));
  renameSync(tmp, file);
}

export function checkPinSource(wasm) {
  const file = join(wasm, 'sim_bg.wasm');
  for (const path of [realpathSync(wasm), realpathSync(file)]) {
    if (path.toLowerCase().split(sep).includes('.tw-trees')) {
      throw new Error('Tree WASM can only be pinned by agent-tree.mjs finish <tree> ... (' + approvalFlags.join('|') + ') with --why "<decision and reason>"');
    }
  }
}

const heldRoot = () => join(maps(), 'artifacts/trainworld/held-saves');
// Cover the loader's level bands with short saves that still have running lines.
export const LANDING = [
  'player-typical.save',
  'trainsworld-game-day-212.save',
  'trainsworld-new-york-day-1.save',
  'trainsworld-helsinki-day-5.save',
  'trainsworld-helsinki-day-77.save',
  'trainsworld-new-york-boblovespi-day-489.save',
  'trainsworld-helsinki-day-99.save',
  'trainsworld-shanghai-metro-reality-dalex-day-8.save',
  'trainsworld-helsinki-day-121.save',
  'trainsworld-new-york-day-1 (1).save',
  'trainsworld-sao-paulo-day-925.save',
  'trainsworld-world-sandbox-day-73.save',
];

export function verdict(root, hash, bytes, check, set = 'all') {
  const files = [check, ...['railPolylines', 'infoRows'].map(f => join(dirname(check), `../app/src/workers/${f}.ts`))];
  const key = [hash, sha(bytes), sha(Buffer.concat(files.map(f => readFileSync(f))))].join('-');
  return join(root, 'verdicts', key + (set === 'all' ? '' : '-' + set) + '.json');
}

function publish(root, wasm, hash, ref, approvals) {
  const keep = join(root, 'wasm-' + hash);
  mkdirSync(keep, { recursive: true });
  for (const f of ['sim.js', 'sim_bg.wasm', 'package.json']) if (existsSync(join(wasm, f))) copyFileSync(join(wasm, f), join(keep, f));
  for (const approval of approvals) ref.pins.push({ at: new Date().toISOString(), wasm: hash, ...approval });
  write(join(root, 'reference.json'), ref);
}

// The field each approval flag's line ids are kept under, in a parsed approval and the reference's pin history.
const lineFields = { '--pin': 'lines', '--stopped': 'stopped', '--stop-count': 'stopCount', '--fewer-trains': 'fewerTrains' };
export const approvalFlags = [...Object.keys(lineFields), '--rail-loss'];

export function parseLines(value, flag = '--pin') {
  const match = /^([^:]+):(\d+(?:,\d+)*)$/.exec(value);
  if (!match) throw new Error('Expected <held save>:<id,id,...>');
  const lines = match[2].split(',');
  if (new Set(lines).size !== lines.length) throw new Error('Duplicate line id in ' + value);
  if ((flag === '--stop-count' || flag === '--fewer-trains') && lines.length > 1) throw new Error('Expected one line: <held save>:<id>');
  return { saves: [match[1]], [lineFields[flag]]: lines };
}

export function parseApproval(flag, value, ...rest) {
  if (flag === '--fewer-trains') value += ':' + rest.shift();
  const [whyFlag, reason] = rest;
  const why = reason?.trim();
  if (whyFlag !== '--why' || !why || why.startsWith('--')) throw new Error('Expected --why "<decision and reason>"');
  if (flag === '--rail-loss') {
    if (!value?.trim() || value.includes(':') || value.startsWith('--')) throw new Error('Expected <held save>');
    return { saves: [value], railLoss: true, why };
  }
  return { ...parseLines(value, flag), why };
}

// PowerShell quoting, for the commands printed to be pasted.
const quote = s => /^[\w-]+$/.test(s) ? s : "'" + s.replaceAll("'", "''") + "'";

// The one command that gives every unlisted line an entry. It names them all, past the printed list's limit.
export function addCommand(saves, failures) {
  const missing = new Map();
  for (const { save, id, route } of failures) {
    if (id == null || !route || saves[save].lines[id]) continue;
    if (!missing.has(save)) missing.set(save, []);
    missing.get(save).push(id);
  }
  if (!missing.size) return null;
  return 'node trainworld/checks/held-saves.mjs pin --wasm trainworld/app/src/wasm/track --why ' + quote('<decision and reason>') +
    [...missing].map(([save, ids]) => ' --lines ' + quote(save + ':' + ids.join(','))).join('');
}

export function approveFailures(saves, failures, pins, finish) {
  const pending = new Map();
  for (const { save, id, route, reasons, railMetres, tph } of failures) {
    if (!pending.has(save)) pending.set(save, { lines: Object.fromEntries(Object.keys(lineFields).map(flag => [flag, {}])) });
    const changes = pending.get(save);
    if (id != null && Number.isFinite(tph)) {
      changes.lines['--fewer-trains'][id] = { tph };
      continue;
    }
    const loss = Number.isFinite(railMetres) && railMetres >= 0 && saves[save] && railLossReason(saves[save], railMetres);
    if (id == null && loss && reasons?.length === 1 && reasons[0] === loss) {
      changes.railMetres = railMetres;
      continue;
    }
    const stopped = !route && reasons?.length === 1 && reasons[0] === 'stopped';
    const rerouted = route && !reasons?.includes('stopped');
    if (id == null || (!stopped && !rerouted)) {
      throw new Error('Only rail losses, stopped lines or running lines can be approved.');
    }
    const entry = saves[save]?.lines?.[id];
    const flag = stopped ? '--stopped' : !entry || route.stops === entry.stops ? '--pin' : '--stop-count';
    changes.lines[flag][id] = { route, reasons };
  }
  for (const approval of pins) {
    const { saves: [save], railLoss, why } = approval;
    const changes = pending.get(save);
    if (railLoss) {
      if (!why?.trim()) throw new Error('Rail loss needs --why');
      if (changes?.railMetres == null) throw new Error('No matching failure for --rail-loss ' + save);
      saves[save].railMetres = changes.railMetres;
      delete changes.railMetres;
      continue;
    }
    const [flag, field] = Object.entries(lineFields).find(([, field]) => approval[field]);
    const ids = approval[field];
    const remaining = changes?.lines[flag];
    const before = saves[save]?.lines;
    for (const id of ids) {
      if (!remaining?.[id]) throw new Error('No matching failure for ' + flag + ' ' + save + ':' + id);
    }
    if (flag === '--stopped') for (const id of ids) delete before[id];
    else if (flag === '--fewer-trains') {
      if (!why?.trim()) throw new Error('Fewer trains needs --why');
      for (const id of ids) before[id] = { ...before[id], tph: remaining[id].tph };
    } else {
      const after = Object.fromEntries(ids.map(id => [id, remaining[id].route]));
      saves[save].lines = acceptedRoutes(before, after, ids, flag === '--stop-count');
      if (flag === '--stop-count') for (const id of ids) {
        console.log(save + ' L' + id + ' ' + JSON.stringify(before[id].name) + ' accepted as it is now: ' + remaining[id].reasons.join(', '));
      }
    }
    for (const id of ids) delete remaining[id];
  }
  const flags = [];
  const suggest = (...args) => flags.push(...args, '--why', '<decision and reason>');
  for (const [save, changes] of pending) {
    if (changes.railMetres != null) suggest('--rail-loss', save);
    for (const [flag, lines] of Object.entries(changes.lines)) {
      const ids = Object.keys(lines);
      if (flag === '--fewer-trains') for (const id of ids) suggest(flag, save, id);
      else if (flag === '--stop-count') for (const id of ids) suggest(flag, save + ':' + id);
      else if (ids.length) suggest(flag, save + ':' + ids.join(','));
    }
  }
  if (flags.length && !finish) throw new Error('Other held save failures remain unapproved.');
  if (flags.length) throw new Error('Only with approval for these changes:\nnode trainworld/checks/agent-tree.mjs finish ' +
    [...finish, ...flags].map(quote).join(' '));
  if (!failures.length) throw new Error('No held save failures to approve.');
}

// The verdict belongs to the rebased tree. Keep approvals in memory until its fast-forward succeeds.
export function preparePins(dir, pins, finish, output, requireLanding, set = 'all') {
  const root = heldRoot(), reference = join(root, 'reference.json');
  const wasm = join(dir, 'trainworld/app/src/wasm/track');
  const hash = sha(readFileSync(join(wasm, 'sim_bg.wasm'))), bytes = readFileSync(reference);
  const memo = verdict(root, hash, bytes, join(dir, 'trainworld/checks/held-saves.mjs'), set);
  if (!output.endsWith(memo)) throw new Error('No matching held-save verdict for this build and reference.');
  const ref = JSON.parse(bytes);
  approveFailures(ref.saves, JSON.parse(readFileSync(memo)), pins, finish);
  return () => {
    requireLanding();
    if (!readFileSync(reference).equals(bytes) || sha(readFileSync(join(wasm, 'sim_bg.wasm'))) !== hash) {
      throw new Error('Held reference or WASM changed during landing');
    }
    publish(root, wasm, hash, ref, pins);
  };
}

export function parseHeldArgs(argv) {
  const string = { type: 'string' }, multiple = { ...string, multiple: true, default: [] };
  const { values: args, positionals, tokens } = parseArgs({ args: argv, allowPositionals: true, tokens: true, options: {
    'rail-loss': string, 'fewer-trains': string, tph: { type: 'boolean' }, landing: { type: 'boolean' }, detours: { type: 'boolean' }, against: string, out: string,
    root: string, new: string, wasm: string, why: string, lines: multiple, stopped: string,'stop-count': string, all: { type: 'boolean' }, rail: { type: 'boolean' }, add: multiple, 'add-list': multiple, from: multiple,
  } });
  const pin = positionals[0] === 'pin';
  if (args.detours && (pin || args.landing)) throw new Error('--detours requires all saves without pinning');
  if (!args.detours && (args.against != null || args.out != null)) throw new Error('--against and --out require --detours');
  if (pin && args.landing) throw new Error('pin cannot be combined with --landing');
  const requests = tokens.filter(t => approvalFlags.includes(t.rawName));
  const fewer = requests.filter(t => t.name === 'fewer-trains').length;
  const modes = [args.all, args.rail, args.tph, requests.length, args.lines.length, args.add.length || args['add-list'].length].filter(Boolean);
  if (positionals.length !== Number(pin) + fewer || modes.length !== Number(pin) ||
      (pin ? !args.wasm || !args.why?.trim() || args.new : args.wasm || args.why)) {
    throw new Error('Expected [--new <dir>] or pin --wasm <dir> --why <reason> with --rail, --rail-loss, --tph, --fewer-trains, --all, --lines, --stopped, --stop-count or additions');
  }
  const reasons = tokens.filter(t => t.name === 'why');
  if (requests.length && requests.length !== reasons.length) throw new Error('Each approval needs one --why');
  const reviews = requests.map((t, i) => {
    const ids = t.name === 'fewer-trains' ? [argv[t.index + (t.inlineValue ? 1 : 2)]] : [];
    const why = reasons[i];
    if ((requests.length > 1 || t.name === 'rail-loss') &&
        (why.index < t.index || why.index > requests[i + 1]?.index)) throw new Error('Expected --why after each approval');
    return parseApproval(t.rawName, t.value, ...ids, why.rawName, why.value);
  });
  const routes = args.lines.map(value => ({ ...parseLines(value), why: args.why }));
  if (new Set(routes.map(r => r.saves[0])).size !== routes.length) throw new Error('One --lines per save');
  return { args, pin, reviews, routes };
}

export function compareDetours(before, after) {
  const changes = [], unpaired = [];
  let unchanged = 0;
  for (const save of new Set([...Object.keys(before), ...Object.keys(after)])) {
    const a = before[save], b = after[save];
    if (!a || !b || a.sha1 !== b.sha1) {
      unpaired.push(save);
      continue;
    }
    for (const id of new Set([...Object.keys(a.lines), ...Object.keys(b.lines)])) {
      const old = a.lines[id], line = b.lines[id];
      const remaining = [...(old?.detours ?? [])], unmatched = [];
      const sameHop = d => other => other.from === d.from && other.to === d.to;
      // A line can visit the same pair more than once. Reserve exact matches first.
      for (const d of line?.detours ?? []) {
        const i = remaining.findIndex(p => sameHop(d)(p) && p.extraKm === d.extraKm);
        if (i < 0) unmatched.push(d);
        else remaining.splice(i, 1);
      }
      if (!remaining.length && !unmatched.length) unchanged++;
      const add = (kind, from, to) => changes.push({ save, id, name: (line ?? old).name, kind, before: from, after: to });
      for (const d of unmatched) {
        const i = remaining.findIndex(sameHop(d));
        if (i < 0) add('new', null, d);
        else {
          const [p] = remaining.splice(i, 1);
          add(d.extraKm > p.extraKm ? 'longer' : 'shorter', p, d);
        }
      }
      for (const p of remaining) add('gone', p, null);
    }
  }
  return { changes, unchanged, unpaired };
}

async function reportDetours(args, names, saves, folder, wasm, hash) {
  const commit = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: wasm, windowsHide: true, encoding: 'utf8' }).trim();
  const file = resolve(args.out ?? join(maps(), 'artifacts/trainworld/detours'), commit + '.json');
  const previous = args.against ? JSON.parse(readFileSync(args.against)) : null;
  if (args.against && !previous?.after) throw new Error('Expected a detours report for --against');
  const after = {};
  const failures = await run(names, saves, folder, wasm, null, after);
  if (failures.length) throw new Error(JSON.stringify(failures));
  if (sha(readFileSync(join(wasm, 'sim_bg.wasm'))) !== hash) throw new Error('WASM changed during survey');
  const comparison = previous && { against: previous.commit, ...compareDetours(previous.after, after) };
  write(file, { commit, wasm: hash, after, comparison });
  const rows = Object.entries(after).flatMap(([save, s]) => Object.entries(s.lines).flatMap(([id, line]) =>
    line.detours.map(d => ({ save, id, name: line.name, kind: 'present', after: d }))));
  console.log(names.length + ' saves, ' + rows.length + ' detours after load');
  if (!comparison) {
    console.log('No pre-load routes available. Baseline only.');
    rows.sort((a, b) => b.after.extraKm - a.after.extraKm);
  }
  for (const { save, id, name, kind, before, after } of comparison?.changes ?? rows) {
    const d = after ?? before;
    const km = [before, after].filter(Boolean).map(p => p.extraKm).join(' -> ');
    console.log(save, 'L' + id, JSON.stringify(name), kind, d.fromName || d.from, '->', d.toName || d.to, km, 'extra km');
  }
  if (comparison) {
    for (const save of comparison.unpaired) console.warn('Unmatched save, skipped comparison:', save);
    console.log(comparison.unchanged + ' lines unchanged');
  }
  console.log(file);
}

async function main() {
  const { args, pin, reviews, routes } = parseHeldArgs(process.argv.slice(2));
  const root = resolve(args.root ?? heldRoot());
  const folder = join(root, 'saves'), reference = join(root, 'reference.json');
  const wasm = resolve(args.wasm ?? args.new ?? join(dirname(script), '../app/src/wasm/track'));
  if (pin) checkPinSource(wasm);
  const hash = sha(readFileSync(join(wasm, 'sim_bg.wasm')));
  const bytes = pin && !existsSync(reference) ? null : readFileSync(reference);
  const ref = bytes ? JSON.parse(bytes) : { pins: [], saves: {} };
  const { saves } = ref;
  if (args['add-list'].length !== args.from.length) throw new Error('Each --add-list needs a --from folder');
  const files = [...args['add-list'].flatMap((list, i) => JSON.parse(readFileSync(list)).map(f => join(args.from[i], f))), ...args.add];
  let names = args.landing ? LANDING : Object.keys(saves), approval = {};
  const missing = names.filter(name => saves[name]?.railMetres == null);
  if (args.tph) {
    names = names.filter(name => Object.values(saves[name].lines).some(line => line.tph == null));
    if (!names.length) return console.log('No missing peak rates');
    approval = { tph: true };
  } else if (args.rail) {
    if (!missing.length) return console.log('No missing rail totals');
    names = missing;
    approval = { rail: true };
  } else if (reviews.length) {
    names = [...new Set(reviews.flatMap(review => review.saves))];
  } else if (routes.length) {
    approval = { lines: Object.fromEntries(routes.map(r => [r.saves[0], r.lines])) };
    names = Object.keys(approval.lines);
  } else if (pin && !args.all) names = add(files, folder, saves);
  for (const name of names) if (!Object.hasOwn(saves, name)) throw new Error('Unknown held save: ' + name);
  if (!names.length) throw new Error('No saves to check or add');
  if (args.detours) return reportDetours(args, names, saves, folder, wasm, hash);
  if (!pin) for (const name of missing) console.warn(name + ': no pinned rail total');
  const memo = pin ? null : verdict(root, hash, bytes, script, args.landing ? 'landing' : 'all');
  const cached = memo && existsSync(memo);
  const failures = cached ? JSON.parse(readFileSync(memo))
    : await run(names, saves, folder, wasm, pin && !reviews.length && approval);
  if (reviews.length) {
    approveFailures(saves, failures, reviews);
    failures.length = 0;
  }
  if (pin && !failures.length) {
    const approved = reviews.length ? reviews : routes;
    publish(root, wasm, hash, ref, approved.length ? approved : [{ saves: names, ...approval, why: args.why }]);
  }
  if (memo && !cached) write(memo, failures);
  const lines = names.reduce((sum, name) => sum + Object.keys(saves[name].lines ?? {}).length, 0);
  console.log(names.length + ' saves, ' + lines + ' running lines, ' + failures.length + ' failures' + (cached ? ' (cached)' : ''));
  let shownLines = 0;
  for (const { save, id, name, reasons } of failures) {
    if (id != null && ++shownLines > 30) continue;
    console.log(save + (id ? ' L' + id + ' ' + JSON.stringify(name) : '') + ': ' + reasons.join(', '));
  }
  const command = addCommand(saves, failures);
  if (command) console.log('Add the lines without an entry:\n' + command);
  console.log(pin ? (failures.length ? 'Reference unchanged' : reference) : memo);
  if (failures.length) process.exitCode = 1;
}

if (process.argv[1] && resolve(process.argv[1]) === script) {
  if (process.argv[2] === 'extract' && process.send) process.once('message', async job => process.send(await extract(job)));
  else main().catch(error => { console.error(error); process.exitCode = MACHINE_EXIT; });
}
