// Count the same edit on one, two and four copies of NYC, in sim and worker. Run node trainworld/checks/edit-size.mjs.
// --write creates reach-known.json once (or seeds a newly added side). Thereafter it only removes resolved edit/function pairs.
import fs from 'node:fs';
import inspector from 'node:inspector';
import path from 'node:path';
import v8 from 'node:v8';
import { spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { maps } from './twpaths.mjs';
import { bundleWorker, runCity } from './lib/edit-steps.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const limits = { TW_SIZE_RATIO: '1.5', TW_SIZE_FLOOR: '16' };
const known = path.join(here, 'reach-known.json');
const sides = ['sim', 'worker'];

function sim() {
  const venv = path.join(maps(), 'venv', 'Scripts', 'python.exe');
  const python = process.env.TW_PYTHON || (fs.existsSync(venv) ? venv : 'python');
  const r = spawnSync(python, ['tools/agent_cargo.py', 'save-size'], {
    cwd: path.dirname(here), stdio: 'inherit', windowsHide: true, env: { ...process.env, ...limits },
  });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error('Simulation coverage failed');
  const dir = path.resolve(here, '../sim/target/save-size/counts');
  const rows = [], unstable = {};
  for (const line of fs.readFileSync(path.join(dir, 'windows.txt'), 'utf8').trimEnd().split(/\r?\n/)) {
    const [edit, bytes, indices] = line.split(' ');
    if (indices) unstable[`sim:${edit}`] = indices.split(',');
    if (+bytes) rows.push({ side: 'sim', file: 'allocator', function: 'bytes', edit, growth: +bytes });
    const file = path.join(dir, edit + '.json');
    if (!fs.existsSync(file)) continue;
    for (const [src, name, at, growth] of JSON.parse(fs.readFileSync(file, 'utf8'))) {
      rows.push({ side: 'sim', file: src, function: name, line: at, edit, growth });
    }
  }
  return { rows, unstable };
}

function copiedCityHash() {
  const nyc = fs.readFileSync(path.resolve(here, '../T-007-real-nyc.save'));
  const util = fs.readFileSync(path.resolve(here, '../sim/src/track/wasm/tests/util.rs'));
  let h = 0xcbf29ce484222325n;
  const mask = 0xffffffffffffffffn, prime = 0x100000001b3n;
  const update = (buf) => { for (const b of buf) h = ((h ^ BigInt(b)) * prime) & mask; };
  update(nyc);
  h = ((h ^ 0xffn) * prime) & mask;
  update(util);
  return h.toString(16).padStart(16, '0');
}

const B64 = new Int8Array(128).fill(-1);
for (let i = 0; i < 64; i++) B64['ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.charCodeAt(i)] = i;

function makeLocator(code, map) {
  const starts = [0];
  for (let i = 0; i < code.length; i++) if (code.charCodeAt(i) === 10) starts.push(i + 1);
  const sources = (map?.sources ?? []).map(s => {
    const norm = s.replace(/\\/g, '/');
    const i1 = norm.indexOf('app/src/');
    if (i1 >= 0) return norm.slice(i1);
    const i2 = norm.indexOf('src/');
    return i2 >= 0 ? 'app/' + norm.slice(i2) : norm;
  });
  const lines = [];
  let src = 0, srcLine = 0, srcCol = 0;
  for (const segs of (map?.mappings || '').split(';')) {
    const row = [];
    let genCol = 0;
    if (segs) {
      for (const seg of segs.split(',')) {
        let i = 0;
        const vals = [];
        while (i < seg.length) {
          let v = 0, shift = 0, b;
          do { b = B64[seg.charCodeAt(i++)]; v |= (b & 31) << shift; shift += 5; } while (b & 32);
          vals.push(v & 1 ? -(v >> 1) : v >> 1);
        }
        if (vals.length >= 4) {
          genCol += vals[0]; src += vals[1]; srcLine += vals[2]; srcCol += vals[3];
          row.push([genCol, src, srcLine + 1]);
        } else if (vals.length >= 1) {
          genCol += vals[0];
        }
      }
    }
    lines.push(row);
  }
  return (offset) => {
    let lo = 0, hi = starts.length - 1;
    while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= offset) lo = mid; else hi = mid - 1; }
    const col = offset - starts[lo];
    const row = lines[lo];
    if (!row?.length) return null;
    let a = 0, b = row.length - 1;
    while (a < b) { const m = (a + b + 1) >> 1; if (row[m][0] <= col) a = m; else b = m - 1; }
    const file = sources[row[a][1]];
    return file && file.startsWith('app/src/') ? { file, line: row[a][2] } : null;
  };
}

function post(session, method, params) {
  let out, err;
  session.post(method, params, (e, r) => { err = e; out = r; });
  if (err) throw err;
  return out;
}

function valueBytes(v) {
  if (ArrayBuffer.isView(v) || v instanceof ArrayBuffer) return v.byteLength;
  if (typeof v === 'string') return Buffer.byteLength(v);
  if (Array.isArray(v)) return v.length * 8;
  return 0;
}

export async function worker() {
  const { mod, url, code, map } = await bundleWorker();
  const locate = makeLocator(code, map);
  const wasmMod = await import(pathToFileURL(path.resolve(here, '../app/src/wasm/track/sim.js')).href);
  await wasmMod.default({ module_or_path: fs.readFileSync(path.resolve(here, '../app/src/wasm/track/sim_bg.wasm')) });
  const { TrackApi } = wasmMod;

  const hash = copiedCityHash();
  const saveDir = path.join(maps(), 'artifacts', 'trainworld', 'save-size');
  const ratio = +limits.TW_SIZE_RATIO, floor = +limits.TW_SIZE_FLOOR;
  const delta = (a, b, c) => { const d = c - b; return d > floor && d > ratio * (b - a) ? d : 0; };

  const session = new inspector.Session();
  session.connect();
  post(session, 'Profiler.enable');
  post(session, 'Profiler.startPreciseCoverage', { callCount: true, detailed: true });

  const takeCounts = () => {
    const { result } = post(session, 'Profiler.takePreciseCoverage');
    const counts = new Map();
    for (const s of result) {
      if (s.url !== url) continue;
      for (const fn of s.functions) {
        const name = fn.functionName || '<anon>';
        for (const r of fn.ranges) {
          if (r.count > 0) counts.set(`${name}\0${r.startOffset}\0${r.endOffset}`, r.count);
        }
      }
    }
    return counts;
  };

  function runCopies(copies) {
    const savePath = path.join(saveDir, `nyc-x${copies}-${hash}.save`);
    if (!fs.existsSync(savePath)) throw new Error(`Missing cached save ${savePath}`);
    let active = false, returnedBytes = 0, postedBytes = 0;
    const windows = [];
    const wrapApi = (rawApi) => new Proxy(rawApi, {
      get(target, prop) {
        const val = Reflect.get(target, prop, target);
        if (typeof val !== 'function') return val;
        return function (...args) {
          const res = val.apply(target, args);
          if (active) returnedBytes += valueBytes(res);
          return res;
        };
      },
    });
    const onPost = (obj) => { if (active) postedBytes += v8.serialize(obj).byteLength; };
    const measure = (name, fn) => {
      returnedBytes = 0; postedBytes = 0;
      takeCounts();
      active = true;
      fn();
      active = false;
      const counts = takeCounts();
      windows.push({ name, counts, returnedBytes, postedBytes });
    };
    runCity({ TrackApi, saveBytes: fs.readFileSync(savePath), mod, measure, wrapApi, onPost });
    return windows;
  }

  function repeat(copies) {
    console.log(`Worker NYC x${copies}, two runs`);
    const a = runCopies(copies), b = runCopies(copies);
    if (a.length !== b.length) throw new Error('window count mismatch');
    return a.map((w, i) => {
      const o = b[i];
      if (w.name !== o.name) throw new Error(`window name mismatch: ${w.name} vs ${o.name}`);
      const stable = new Map(), unstableKeys = new Set();
      for (const k of new Set([...w.counts.keys(), ...o.counts.keys()])) {
        const va = w.counts.get(k) ?? 0, vb = o.counts.get(k) ?? 0;
        if (va === vb) stable.set(k, va); else unstableKeys.add(k);
      }
      return {
        name: w.name,
        counts: stable,
        unstableKeys,
        returnedBytes: w.returnedBytes === o.returnedBytes ? w.returnedBytes : -1,
        postedBytes: w.postedBytes === o.postedBytes ? w.postedBytes : -1,
      };
    });
  }

  // Warm up V8 compilation before taking repeated coverage counts.
  runCopies(1);
  const [one, two, four] = [1, 2, 4].map(repeat);
  post(session, 'Profiler.stopPreciseCoverage');
  post(session, 'Profiler.disable');
  session.disconnect();

  const rows = [], unstable = {};
  for (let i = 0; i < one.length; i++) {
    const x = one[i], y = two[i], z = four[i];
    const editName = x.name;
    const bad = new Set([...x.unstableKeys, ...y.unstableKeys, ...z.unstableKeys]);
    const allKeys = new Set([...x.counts.keys(), ...y.counts.keys(), ...z.counts.keys()]);
    for (const k of allKeys) {
      if (bad.has(k)) continue;
      const g = delta(x.counts.get(k) ?? 0, y.counts.get(k) ?? 0, z.counts.get(k) ?? 0);
      if (!g) continue;
      const [fnName, startStr] = k.split('\0');
      const loc = locate(+startStr);
      if (!loc) continue;
      rows.push({ side: 'worker', file: loc.file, function: fnName, line: loc.line, edit: editName, growth: g });
    }
    const checkBytes = (file, fnName, a, b, c) => {
      if (a < 0 || b < 0 || c < 0) { bad.add(`${file}:${fnName}`); return; }
      const g = delta(a, b, c);
      if (g) rows.push({ side: 'worker', file, function: fnName, edit: editName, growth: g });
    };
    checkBytes('wasm', 'returned-bytes', x.returnedBytes, y.returnedBytes, z.returnedBytes);
    checkBytes('post', 'posted-bytes', x.postedBytes, y.postedBytes, z.postedBytes);
    if (bad.size) unstable[`worker:${editName}`] = [...bad];
  }
  return { rows, unstable };
}

function owner({ edit, file }) {
  if (edit === 'compact') return 'occasional pool compaction after discarded spans';
  if (/^(crossover|flyover|merge)/.test(edit)) return 'T-6565';
  if (/^(station|beside)/.test(edit)) return 'T-6566, T-7231';
  if (/^(construct|new-line|delete-line|copy-line)/.test(edit) || file.includes('/world/')) return 'T-6567';
  return 'unassigned';
}

const key = r => JSON.stringify([r.side, r.file, r.function, r.edit]);
const describe = r => `${r.side} ${r.file}${r.line ? ':' + r.line : ''} ${r.function} ${r.edit}`;

// Stable keys omit line numbers and magnitudes so a source move leaves the list alone.
function compare(rows, write) {
  const previous = fs.existsSync(known) ? JSON.parse(fs.readFileSync(known, 'utf8')) : null;
  if (!previous && !write) throw new Error('Missing reach-known.json. Use --write to create it.');
  const prevSides = new Set(previous?.sides ?? []);
  const addedSides = sides.filter(s => !prevSides.has(s));
  const removedSides = (previous?.sides ?? []).filter(s => !sides.includes(s));
  if (previous && (removedSides.length || (!write && addedSides.length))) throw new Error('Coverage sides changed');
  const old = new Map();
  for (const { edits, ...entry } of previous?.entries ?? []) {
    for (const edit of edits) old.set(key({ ...entry, edit }), { ...entry, edit });
  }
  const groups = new Map(), added = [];
  for (const row of rows) {
    const prior = old.get(key(row));
    if (previous && !prior && prevSides.has(row.side)) {
      added.push(row);
      continue;
    }
    old.delete(key(row));
    const { side, file, function: name, edit } = row;
    const task = prior?.owner ?? owner(row);
    const id = JSON.stringify([side, file, name, task]);
    if (!groups.has(id)) groups.set(id, { side, file, function: name, owner: task, edits: [] });
    groups.get(id).edits.push(edit);
  }
  if (write && (!previous || old.size || addedSides.length)) {
    const entries = [...groups.values()].map(g => JSON.stringify({ ...g, edits: g.edits.sort() }));
    fs.writeFileSync(known, `{\n  "sides": ${JSON.stringify(sides)},\n  "entries": [\n    ${entries.join(',\n    ')}\n  ]\n}\n`);
    console.log(`Wrote ${entries.length} groups to ${known}`);
  }
  for (const r of added) console.error('New growth:', describe(r));
  for (const r of old.values()) console.error(write ? 'Removed:' : 'Resolved (run --write):', describe(r));
  if (added.length || (!write && old.size)) process.exitCode = 1;
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 1 && args[0] === '--limits') return console.log(JSON.stringify(limits));
  if (args.length && (args.length !== 1 || args[0] !== '--write')) throw new Error('Expected only optional --write');
  const s = sim();
  const w = await worker();
  const rows = [...s.rows, ...w.rows];
  const unstable = { ...s.unstable, ...w.unstable };
  const worst = new Map();
  for (const r of rows) if (!worst.has(key(r)) || worst.get(key(r)).growth < r.growth) worst.set(key(r), r);
  const ranked = [...worst.values()].sort((a, b) => b.growth - a.growth || key(a).localeCompare(key(b)));
  const dir = path.join(maps(), 'artifacts', 'trainworld', 'save-size');
  fs.mkdirSync(dir, { recursive: true });
  const result = path.join(dir, `growth-${Date.now()}-${process.pid}.json`);
  fs.writeFileSync(result, JSON.stringify({ sides, ranked, unstable }));
  console.log(`Growth from x2 to x4, worst first. Unstable counters by edit in ${result}`);
  for (const r of ranked) console.log(r.growth, describe(r));
  // HashMap seeds vary between processes, even when both repeats agree on allocated bytes.
  const blocks = ranked.filter(r => r.file !== 'allocator');
  console.log(`${blocks.length} growing edit/function pairs, ${ranked.length - blocks.length} allocation increases (report only), ${Object.keys(unstable).length} windows with unstable counters`);
  compare(blocks, args.includes('--write'));
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
