// Count the same edit on one, two and four copies of NYC. Run node trainworld/checks/edit-size.mjs.
// --write creates reach-known.json once. Thereafter it only removes resolved edit/function pairs.
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { maps } from './twpaths.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const limits = { TW_SIZE_RATIO: '1.5', TW_SIZE_FLOOR: '16' };
const known = path.join(here, 'reach-known.json');
const sides = ['sim'];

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
    if (indices) unstable[edit] = indices.split(',');
    if (+bytes) rows.push({ side: 'sim', file: 'allocator', function: 'bytes', edit, growth: +bytes });
    const file = path.join(dir, edit + '.json');
    if (!fs.existsSync(file)) continue;
    for (const [src, name, at, growth] of JSON.parse(fs.readFileSync(file, 'utf8'))) {
      rows.push({ side: 'sim', file: src, function: name, line: at, edit, growth });
    }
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
  if (previous && JSON.stringify(previous.sides) !== JSON.stringify(sides)) throw new Error('Coverage sides changed');
  const old = new Map();
  for (const { edits, ...entry } of previous?.entries ?? []) {
    for (const edit of edits) old.set(key({ ...entry, edit }), { ...entry, edit });
  }
  const groups = new Map(), added = [];
  for (const row of rows) {
    const prior = old.get(key(row));
    if (previous && !prior) {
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
  if (write && (!previous || old.size)) {
    const entries = [...groups.values()].map(g => JSON.stringify({ ...g, edits: g.edits.sort() }));
    fs.writeFileSync(known, `{\n  "sides": ${JSON.stringify(sides)},\n  "entries": [\n    ${entries.join(',\n    ')}\n  ]\n}\n`);
    console.log(`Wrote ${entries.length} groups to ${known}`);
  }
  for (const r of added) console.error('New growth:', describe(r));
  for (const r of old.values()) console.error(write ? 'Removed:' : 'Resolved (run --write):', describe(r));
  if (added.length || (!write && old.size)) process.exitCode = 1;
}

function main() {
  const args = process.argv.slice(2);
  if (args.length === 1 && args[0] === '--limits') return console.log(JSON.stringify(limits));
  if (args.length && (args.length !== 1 || args[0] !== '--write')) throw new Error('Expected only optional --write');
  const { rows, unstable } = sim();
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

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
