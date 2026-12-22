import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { withMasterExcludes } from '../line-limit.mjs';
import { pythonExe } from '../cores.mjs';
import { maps } from '../twpaths.mjs';
import { git, gitRaw } from './tree-files.mjs';

export const benchName = 'round-bench';
const target = dir => path.join(dir, 'trainworld/sim/target');
const head = dir => git(dir, 'rev-parse', 'HEAD');
export const filesBetween = (dir, base, commit) =>
  gitRaw(dir, 'diff', '--no-renames', '--name-only', '-z', base, commit, '--', 'trainworld').split('\0').filter(Boolean);

function resetBench(dir) {
  const admin = git(dir, 'rev-parse', '--absolute-git-dir');
  if (['rebase-merge', 'rebase-apply'].some(kind => fs.existsSync(path.join(admin, kind))))
    git(dir, 'rebase', '--abort');
  // Staging lets Git discard even new wiki files without walking ignored junctions or the build cache.
  withMasterExcludes(dir, ex => git(dir, ...ex, 'add', '--all'));
  git(dir, 'reset', '-q', '--hard', 'HEAD');
}

// Rename a populated directory so a waiter can never see a half-written owner.
// A stale reader can only unlink the pid it saw, never the next owner's.
function unlock(lock, pid) {
  fs.rmSync(path.join(lock, String(pid)), { force: true });
  try { fs.rmdirSync(lock); } catch (e) {
    if (!['ENOENT', 'ENOTEMPTY', 'EEXIST'].includes(e.code)) throw e;
  }
}

export function freeBench(dir) {
  unlock(dir + '.lock', process.pid);
}

function ownerStart() {
  const r = spawnSync(pythonExe(), ['-B', '-c', 'import cores, sys; print(cores.born(sys.argv[1]))', String(process.pid)],
    { cwd: maps(), windowsHide: true, encoding: 'utf8', timeout: 5000 });
  return Number(r.stdout) ? r.stdout.trim() : '';
}

export function takeBench(dir, { alive, wait, holders, create, link }) {
  const lock = dir + '.lock';
  const pending = fs.mkdtempSync(lock + '-');
  fs.writeFileSync(path.join(pending, String(process.pid)), ownerStart());
  try {
    for (;;) {
      try { fs.renameSync(pending, lock); break; }
      catch (e) {
        if (!['EEXIST', 'ENOTEMPTY', 'EPERM', 'EACCES'].includes(e.code)) throw e;
        let pid;
        try { [pid] = fs.readdirSync(lock); }
        catch (err) { if (err.code === 'ENOENT') continue; throw err; }
        if (!pid) { try { fs.rmdirSync(lock); } catch (err) { if (err.code !== 'ENOENT') throw err; } }
        else {
          const marker = path.join(lock, pid);
          let born, since;
          try {
            born = fs.readFileSync(marker, 'utf8').trim();
            since = fs.statSync(marker).mtimeMs / 1000;
          } catch (err) { if (err.code === 'ENOENT') continue; throw err; }
          if (alive(pid, since, born)) wait(pid);
          else unlock(lock, pid);
        }
      }
    }
  } finally { fs.rmSync(pending, { recursive: true, force: true }); }
  try {
    const busy = holders(dir);
    if (busy.length) throw new Error(`bench still in use: ${busy.join('\n')}`);
    if (!fs.existsSync(dir)) create(dir);
    if (!fs.lstatSync(path.join(dir, '.git')).isFile() || git(dir, 'rev-parse', '--abbrev-ref', 'HEAD') !== 'HEAD')
      throw new Error(`${dir} is not a detached worktree`);
    fs.rmSync(path.join(git(dir, 'rev-parse', '--absolute-git-dir'), 'index.lock'), { force: true });
    resetBench(dir);
    link(dir);
    fs.mkdirSync(target(dir), { recursive: true });
    const now = new Date();
    fs.utimesSync(target(dir), now, now);
  } catch (e) { freeBench(dir); throw e; }
}

export function buildChain(dir, base, members, build, aside) {
  const entries = [];
  let top = base;
  for (const s of members) {
    try {
      // A rebase over unrelated docs can reuse checks only for the original worker tips.
      s.source ??= head(s.dir);
      git(dir, 'checkout', '-q', '--detach', '--force', s.source);
      const wiki = build({ ...s, dir }, top);
      const commit = head(dir);
      entries.push({ s, base: top, commit, wiki, tw: filesBetween(dir, top, commit) });
      top = commit;
    } catch (e) {
      let paths;
      try { paths = git(dir, 'diff', '--name-only', '--diff-filter=U'); }
      catch { /* Keep the original checkout error even if the index is unreadable. */ }
      const earlier = entries.map(x => x.s.name).join(', ') || 'master';
      aside(s, paths ? new Error(`conflicts with ${earlier} in ${paths}; finish again after resolving against master`) : e);
      resetBench(dir);
    }
  }
  git(dir, 'checkout', '-q', '--detach', top);
  return entries;
}

export function approvals(entries) {
  return {
    pins: entries.flatMap(({ s }) => s.pins ?? []),
    args: entries.flatMap(({ s }, i) => [...(i ? ['--and'] : []), ...(s.args ?? [s.name])]),
  };
}

const runs = dir => path.join(target(dir), 'agent-cargo-runs.jsonl');
export const runOffset = dir => fs.statSync(runs(dir), { throwIfNoEntry: false })?.size ?? 0;

function failures(dir, offset) {
  if (runOffset(dir) <= offset) return [];
  for (const line of fs.readFileSync(runs(dir)).subarray(offset).toString().split('\n').reverse()) {
    try {
      const row = JSON.parse(line);
      if (row.key === '(full)' && row.exit && Array.isArray(row.failed)) return row.failed;
    } catch { /* torn row */ }
  }
  return [];
}

export function firstBad(dir, { base, entries }, error, probe) {
  const rust = error.row === 'rust tests';
  const names = rust ? failures(dir, error.offset) : [];
  const label = rust && !names.length ? 'rust compile' : error.row;
  function fails(n) {
    const commit = entries[n - 1].commit;
    git(dir, 'checkout', '-q', '--detach', commit);
    return probe({ label, names, base, files: filesBetween(dir, base, commit), ...approvals(entries.slice(0, n)) });
  }
  let lo = 0, hi = entries.length;
  if (!fails(hi))
    throw new Error(`${error.message}\nchain search: ${names.join(', ') || (rust ? 'compile check' : label)} passed on retry; no tree identified`);
  while (hi - lo > 1) {
    const mid = Math.floor((lo + hi) / 2);
    if (fails(mid)) hi = mid;
    else lo = mid;
  }
  return entries[hi - 1];
}

export function requireSource({ s }) {
  if (head(s.dir) !== s.source || git(s.dir, 'rev-parse', s.branch) !== s.source ||
      git(s.dir, 'status', '--porcelain', '--', 'trainworld'))
    throw new Error(`${s.name}: tree changed during checks, land again`);
}

export function alignBranch(entry) {
  requireSource(entry);
  git(entry.s.dir, 'checkout', '-q', '-B', entry.s.branch, entry.commit);
}
