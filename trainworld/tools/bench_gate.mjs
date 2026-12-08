// What perf_bench and edit_bench share: where they run, the core claim, and the NOISY stamp from the core ledger.
import { spawnSync } from 'node:child_process';
import { basename, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const HERE = fileURLToPath(new URL('.', import.meta.url));
export const TREE = resolve(HERE, '../..');
export const MAPS = TREE.replace(/[\\/]\.tw-trees[\\/][^\\/]+$/, '');
export const TREE_NAME = TREE === MAPS ? null : basename(TREE);
export const NOISY_OTHERS = 4;

/** `asked` (--baseline, published) sets the stored numbers every tree's run is judged against: the main tree's only */
export function refuseReferenceInTree(asked) {
  if (!TREE_NAME || !asked) return;
  console.error('REFUSED in tree ' + TREE_NAME + ': ' + asked + ' is the orchestrator\'s, on master');
  process.exit(2);
}

/** cores claimed by anyone, from the ledger (cores.py list's last line); null when unreadable */
export function claimedNow() {
  const r = spawnSync('python', [join(MAPS, 'cores.py'), 'list'], { encoding: 'utf8', windowsHide: true, cwd: MAPS });
  const m = /claimed (\d+) of cap (\d+)/.exec(r.stdout ?? '');
  return m ? Number(m[1]) : null;
}

/** Cores claimed beyond the run's own, tracked at the start and the end: sample() at each, then stamp() */
export function noiseWatch(own) {
  const seen = [];
  return {
    sample() { const c = claimedNow(); if (c != null) seen.push(Math.max(0, c - own)); },
    /** the most others seen when it was over the limit, else null */
    stamp() { if (process.env.TW_CORE_HOLD) return null; /* cores held (bench_hold.ps1): other claims no longer share them */ const m = Math.max(0, ...seen); return m > NOISY_OTHERS ? m : null; },
  };
}

export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const r1 = (x, d = 1) => (typeof x === 'number' ? Math.round(x * 10 ** d) / 10 ** d : x);
export const median = (a) => {
  const s = a.filter((x) => typeof x === 'number' && !Number.isNaN(x)).sort((x, y) => x - y);
  if (!s.length) return null;
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

/** Claim cores from the root ledger (cores.py); TW_CORE_HOLD bypasses when bench_hold.ps1 already claimed them. */
export function claim(want, name, what, min = want) {
  if (process.env.TW_CORE_HOLD) return Number(process.env.TW_CORE_HOLD);
  const r = spawnSync('python', [join(MAPS, 'cores.py'), 'claim', String(want), name, '--pid', String(process.pid), '--min', String(min), '--timeout', '1800', what], { encoding: 'utf8', windowsHide: true, cwd: MAPS, stdio: ['ignore', 'pipe', 'inherit'] });
  const n = Number((r.stdout ?? '').trim().split('\n').at(-1));
  return r.status === 0 && n >= 1 ? n : null;
}

export const release = (name) => spawnSync('python', [join(MAPS, 'cores.py'), 'release', name], { stdio: 'ignore', windowsHide: true, cwd: MAPS });
