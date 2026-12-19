// Idle trees: a tree with no live board agent whose trainworld/sim/target nothing has written for PARK_HOURS loses it; the next
// agent_cargo.py run in the tree copies the seed back. Never the main tree, _seed or seed-copies, or while a landing holds landing.lock.
import fs from 'node:fs';
import path from 'node:path';

export const PARK_HOURS = 6;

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
  if (live.has(name.toLowerCase())) return 'a worker runs in it';
  if (use.recent || now - use.newest < hours * 3600e3) return `target written in the last ${hours} h`;
  if (lock) return 'landing.lock is held, so nothing is parked now';
  return null;
}

export function parkTrees({ trees, live, lock, dry, fail }) {
  if (!live) fail('park: could not read the run folders (live_trees.py failed), so nothing was parked');
  const now = Date.now();
  let freed = 0;
  let n = 0;
  for (const name of fs.existsSync(trees) ? fs.readdirSync(trees).sort() : []) {
    const dir = path.join(trees, name);
    const target = path.join(dir, 'trainworld', 'sim', 'target');
    if (!fs.existsSync(path.join(dir, '.git')) || !fs.existsSync(target)) continue;
    const use = targetUse(target, now - PARK_HOURS * 3600e3);
    const why = parkVerdict(name, use, live, lock, now);
    if (why) { if (why !== 'seed') console.log(`keep ${name}: ${why}`); continue; }
    if (!dry) {
      try { fs.rmSync(target, { recursive: true, force: true, maxRetries: 2 }); } catch (e) { console.log(`could not park ${name}: ${e.message}`); continue; }
    }
    freed += use.bytes;
    n++;
    console.log(`${dry ? 'would park' : 'parked'} ${name}: ${(use.bytes / 1e9).toFixed(1)} GB, last written ${((now - use.newest) / 3600e3).toFixed(1)} h ago`);
  }
  console.log(`${dry ? 'would park' : 'parked'} ${n} trees, ${(freed / 1e9).toFixed(1)} GB ${dry ? 'to free' : 'freed'}`);
}
