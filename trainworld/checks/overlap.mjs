// Who holds which trainworld file (T-5761): each open tree (a board agent with a tree) holds the files it changed (committed,
// uncommitted or untracked, against its merge base with master) and the files declared for it at launch; the main tree holds its
// uncommitted and untracked files. Two owners of one file will meet in a conflict or a refused fast-forward, so:
//   node trainworld/checks/overlap.mjs [--json]                       the clashes now (board/watch.py prints them as "clash:")
//   node trainworld/checks/overlap.mjs launch <tree> [--files a,b/]  why a new tree may not start (tasks.py launch); exit 1 when refused
//   node trainworld/checks/overlap.mjs work <tree>...                 the named trees with work a landing would take, as JSON
// agent-tree.mjs finish and land refuse up front when the main tree's dirty files meet the landing (mainBlockers).
// The owners are read from git on every call, never stored, so they can't go stale; only the declaration sits on the board row.
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { changedFiles } from './line-limit.mjs';
import { maps as twMaps } from './twpaths.mjs';

// Files trees change without planning to (the save format, the worker allowlist): a launch that declares no
// files is refused while another owner holds one of these. A path ending in / is a folder.
export const HOTSPOTS = [
  'trainworld/sim/src/track/save.rs', 'trainworld/sim/src/track/save/encode.rs', 'trainworld/sim/src/track/save/decode.rs',
  'trainworld/sim/src/track/net.rs', 'trainworld/tools/worker_allowlist.py',
];
export const CHANGELOG = 'trainworld/changelog/next.json';
export const MAIN = 'the main tree';

const git = (cwd, ...args) => execFileSync('git', ['-C', cwd, ...args], { encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });

// The main tree's uncommitted game json, copied into a new tree (agent-tree.mjs copyGameJson). The record lives in the tree's git
// dir (never committed): the files copied and a hash of each copy, so a copy is told from the agent's own edit. agent-tree.mjs new
// writes it last and nothing removes it, so it also says the tree is made.
export const copiedFile = (dir) => path.join(git(dir, 'rev-parse', '--absolute-git-dir').trim(), 'tw-copied-game-json.json');
export const sha = (p) => createHash('sha256').update(fs.readFileSync(p)).digest('hex');
const copiedRecord = (dir) => { try { return JSON.parse(fs.readFileSync(copiedFile(dir), 'utf8')); } catch { return {}; } };
export function copiedUnedited(dir) {
  return Object.entries(copiedRecord(dir)).filter(([rel, hash]) => fs.existsSync(path.join(dir, rel)) && sha(path.join(dir, rel)) === hash).map(([rel]) => rel);
}
// T-5841: the copies whose bytes are the main tree's file now, so removing the tree loses nothing of them (an unedited copy the
// main tree has changed since is not one).
export function copiedAsMain(dir, root = twMaps()) {
  const same = (a, b) => { try { return fs.readFileSync(a).equals(fs.readFileSync(b)); } catch { return false; } };
  return Object.keys(copiedRecord(dir)).filter((rel) => same(path.join(dir, rel), path.join(root, rel)));
}
// A tree's own work under trainworld/: unedited copies and the changelog (moved item by item at landing) are not it.
export function treeFiles(dir) {
  const drop = new Set(copiedUnedited(dir));
  return changedFiles(dir).filter((f) => f.startsWith('trainworld/') && !drop.has(f) && f !== CHANGELOG);
}
// The main tree's uncommitted and untracked files under trainworld/ (each file of an untracked folder, both names of a rename).
export function mainDirty(root = twMaps()) {
  if (!fs.existsSync(path.join(root, '.git'))) return [];
  const parts = git(root, 'status', '--porcelain', '-z', '--untracked-files=all', '--', 'trainworld').split('\0');
  const out = [];
  for (let i = 0; i < parts.length; i++) {
    const e = parts[i];
    if (e.length < 4) continue;
    out.push(e.slice(3));
    if (/^[RC]/.test(e)) out.push(parts[++i]);
  }
  return out.filter((f) => f && f !== CHANGELOG);
}

// A declared path names a file, or with a trailing / a folder; written from trainworld/ or from the maps root.
export const normPath = (p) => { const s = p.trim().replace(/\\/g, '/').replace(/^\.\//, ''); return s.startsWith('trainworld/') ? s : `trainworld/${s}`; };
export const meets = (a, b) => a === b || (a.endsWith('/') && b.startsWith(a)) || (b.endsWith('/') && a.startsWith(b));
// Docs and markdown files never count as overlap between trees (T-6049; landings still check mainBlockers).
export const isDoc = (f) => { const p = normPath(f).toLowerCase(); return p.endsWith('.md') || p.startsWith('trainworld/docs/') || p.startsWith('trainworld/wiki/'); };

function boardTrees(root) {
  try {
    const b = JSON.parse(fs.readFileSync(path.join(root, 'trainworld', 'notes', 'board-live.json'), 'utf8'));
    const byTree = new Map();
    for (const a of b.agents ?? []) {
      const t = path.basename(String(a.tree ?? '').replace(/[/\\]+$/, ''));
      if (t) byTree.set(t, [...(byTree.get(t) ?? []), ...(a.files ?? []).map(normPath)]);
    }
    return byTree;
  } catch { return new Map(); }
}

// [{ name, changed, declared }] for each open tree and the main tree.
export function owners(root = twMaps()) {
  const out = [{ name: MAIN, changed: mainDirty(root), declared: [] }];
  const dirTrees = path.join(root, '.tw-trees');
  for (const [name, declared] of boardTrees(root)) {
    const dir = path.join(dirTrees, name);
    // a tree still being checked out reads as deleting most of master
    const made = fs.existsSync(path.join(dir, '.git')) && fs.existsSync(copiedFile(dir));
    out.push({ name, changed: made ? treeFiles(dir) : [], declared });
  }
  return out;
}

// Files two or more owners changed: [{ file, owners }].
export function clashes(list) {
  const by = new Map();
  for (const o of list) for (const f of new Set(o.changed)) if (!isDoc(f)) by.set(f, [...(by.get(f) ?? []), o.name]);
  return [...by].filter(([, n]) => n.length > 1).map(([file, n]) => ({ file, owners: n })).sort((a, b) => a.file.localeCompare(b.file));
}
export const clashLine = (c) => `${c.file.replace(/^trainworld\//, '')} changed by ${c.owners.join(' and ')}`;

// Why a tree named `name` declaring `declared` may not start, one line each; [] lets it start.
export function launchRefusals(name, declared, list, hotspots = HOTSPOTS) {
  const mine = declared.map(normPath).filter((f) => !isDoc(f));
  const out = [];
  for (const o of list) {
    if (o.name === name) continue;
    const held = [...new Set([...o.changed, ...o.declared])].filter((f) => !isDoc(f));
    const hit = held.filter((f) => mine.some((m) => meets(m, f)));
    if (hit.length) {
      const what = hit.slice(0, 6).map((f) => f.replace(/^trainworld\//, '')).join(', ') + (hit.length > 6 ? ` and ${hit.length - 6} more` : '');
      out.push(o.name === MAIN ? `the main tree has ${what} uncommitted: commit it first, so the tree starts with it`
        : `${o.name} already holds ${what} (changed or declared): wait for it to land, or declare other files`);
    }
    const hot = declared.length ? [] : hotspots.filter((h) => held.some((f) => meets(h, f)));
    if (hot.length) out.push(`${o.name} holds the shared file(s) ${hot.map((f) => f.replace(/^trainworld\//, '')).join(', ')}: declare this tree's files with --files (they must not include them), or wait for it to land`);
  }
  return out;
}

// The landing's files the main tree has uncommitted or untracked copies of: git refuses the fast-forward over them.
export function mainBlockers(files, root = twMaps()) {
  const want = new Set(files);
  return mainDirty(root).filter((f) => want.has(f));
}
export const blockerMessage = (blockers, root = twMaps()) =>
  `the main tree has uncommitted or untracked ${blockers.join(', ')}, which the landing also changes, so git would refuse the fast-forward; nothing was landed or changed.\n` +
  `Commit them (git -C ${root} add -- <file> then commit) or, when the tree has the same text, delete the main tree's copy; then land again`;

function main() {
  const args = process.argv.slice(2);
  const opt = (flag) => { const i = args.indexOf(flag); if (i < 0) return null; const v = args[i + 1] ?? ''; args.splice(i, 2); return v; };
  const files = opt('--files');
  const root = path.resolve(opt('--maps') ?? twMaps());   // tasks.py passes its own --root's maps folder
  const json = args.includes('--json');
  const [cmd, name] = args.filter((a) => a !== '--json');
  if (cmd === 'launch') {
    if (!name) { console.error('overlap.mjs launch <tree> [--files a,b/] [--maps <dir>]'); process.exit(2); }
    const why = launchRefusals(name, (files ?? '').split(',').filter((s) => s.trim()), owners(root));
    for (const w of why) console.log(`launch refused: ${w}`);
    process.exit(why.length ? 1 : 0);
  }
  if (cmd === 'work') {
    // T-5841: board/watch.py offers to land only trees a landing would take something from
    const names = args.filter((a) => a !== '--json').slice(1);
    const has = (n) => { const dir = path.join(root, '.tw-trees', n); try { return treeFiles(dir).length > 0; } catch { return false; } };
    console.log(JSON.stringify(names.filter(has)));
    return;
  }
  if (cmd) { console.error(`unknown command ${cmd}`); process.exit(2); }
  const found = clashes(owners(root));
  if (json) console.log(JSON.stringify(found));
  else for (const c of found) console.log(`clash: ${clashLine(c)}`);
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
