import fs from 'node:fs';
import path from 'node:path';
import { ownerAlive } from './cores.mjs';
import { git } from './lib/tree-files.mjs';
import { masterTests } from './lib/master-tests.mjs';

export const PARK_HOURS = 1;

// A landing can still owe its full Rust run after releasing landing.lock, before the test process exists.
const finishMark = dir => path.join(git(dir, 'rev-parse', '--absolute-git-dir'), 'tw-finish');
export const markFinishing = (dir, failedCommit) =>
  fs.writeFileSync(finishMark(dir), failedCommit ? 'failed ' + failedCommit : String(process.pid));
function landingHold(dir) {
  let mark, value;
  try {
    mark = finishMark(dir);
    value = fs.readFileSync(mark, 'utf8');
    if (!value.startsWith('failed ')) return ownerAlive(value, fs.statSync(mark).mtimeMs / 1000) !== false ? 'its landing is still running' : null;
  } catch { return null; }
  try {
    const sim = ref => git(dir, 'rev-parse', ref + ':trainworld/sim');
    if (sim(value.slice(7)) === sim('master') && masterTests().state !== 'green') return 'kept for the failed full Rust tests';
  } catch { return 'cannot check the failed landing'; }
  return null;
}

export function closedTrees(file, isArchived) {
  const latest = new Map();
  try {
    for (const line of fs.readFileSync(file, 'utf8').split('\n')) {
      if (!line.trim()) continue;
      const { tree, tasks } = JSON.parse(line);
      latest.set(tree, tasks);
    }
  } catch (e) {
    // A partial append could hide a newer launch for any tree.
    console.warn(`park: keeping worktrees, cannot read launches: ${e.message}`);
    latest.clear();
  }
  return (name) => {
    const tasks = latest.get(name);
    return Array.isArray(tasks) && tasks.length > 0 && tasks.every(t => /^T-\d+$/.test(t) && isArchived(t));
  };
}

// Bytes under dir and the newest mtime of anything in it (the folder included); stops early once something is newer than `since`.
export function targetUse(dir, since = Infinity) {
  let bytes = 0;
  let newest = 0;
  const stack = [dir];
  try { newest = fs.statSync(dir).mtimeMs; } catch { return { bytes, newest, recent: false }; }
  while (stack.length) {
    const d = stack.pop();
    let ents;
    try { ents = fs.readdirSync(d, { withFileTypes: true }); } catch { continue; }
    for (const e of ents) {
      const p = path.join(d, e.name);
      if (e.isDirectory()) { stack.push(p); continue; }
      try {
        const st = fs.lstatSync(p);
        bytes += st.size;
        if (st.mtimeMs > newest) newest = st.mtimeMs;
        if (newest > since) return { bytes, newest, recent: true };
      } catch { /* gone while we looked */ }
    }
  }
  return { bytes, newest, recent: newest > since };
}

// Why a tree is not parked, or null when it is. `use` is targetUse(), `live` the live tree map, `lock` liveHolder().
export function parkVerdict(name, use, live, lock, now = Date.now(), hours = PARK_HOURS) {
  if (name === '_seed' || name === 'seed-copies') return 'seed';
  if (live.has(name.toLowerCase())) return live.get?.(name.toLowerCase()) || 'a worker runs in it';
  if (use && (use.recent || now - use.newest < hours * 3600e3)) return `target written in the last ${hours} h`;
  if (lock) return 'landing.lock is held, so nothing is parked now';
  return null;
}

export function parkTrees({ trees, live, lock, dry, fail, closed, remove }) {
  if (!live) return fail('park: could not check tree activity (live_trees.py failed), so nothing was parked');
  const now = Date.now();
  let freed = 0;
  let n = 0;
  for (const entry of fs.existsSync(trees) ? fs.readdirSync(trees, { withFileTypes: true }) : []) {
    if (!entry.isDirectory()) continue;
    const name = entry.name;
    const dir = path.join(trees, name);
    const target = path.join(dir, 'trainworld', 'sim', 'target');
    if (!fs.lstatSync(path.join(dir, '.git'), { throwIfNoEntry: false })?.isFile()) continue;
    const keep = use => parkVerdict(name, use, live, lock(), now) ?? landingHold(dir);
    const guard = keep(null);
    if (guard) { if (guard !== 'seed') console.log(`keep ${name}: ${guard}`); continue; }
    try {
      if (closed(name)) {
        const reason = remove(name, dry);
        if (!reason) {
          console.log(`${dry ? 'would remove' : 'removed'} ${name}: task closed, nothing unlanded`);
          continue;
        }
        console.log(`keep ${name}: task closed but ${reason.split(';')[0]}`);
      }
    } catch (e) {
      console.log(`could not remove ${name}: ${e.message}`);
      continue;
    }
    if (!fs.existsSync(target)) continue;
    const use = targetUse(target, now - PARK_HOURS * 3600e3);
    const why = keep(use);
    if (why) { console.log(`keep ${name}: ${why}`); continue; }
    if (!dry) {
      try { fs.rmSync(target, { recursive: true, force: true, maxRetries: 2 }); } catch (e) { console.log(`could not park ${name}: ${e.message}`); continue; }
    }
    freed += use.bytes;
    n++;
    console.log(`${dry ? 'would park' : 'parked'} ${name}: ${(use.bytes / 1e9).toFixed(1)} GB, last written ${((now - use.newest) / 3600e3).toFixed(1)} h ago`);
  }
  console.log(`${dry ? 'would park' : 'parked'} ${n} trees, ${(freed / 1e9).toFixed(1)} GB ${dry ? 'to free' : 'freed'}`);
}
