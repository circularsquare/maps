// T-5411: the 2,000-line gate. A landing may not leave a non-test source file over 2,000 lines bigger than it found it:
// growing one past the limit, or adding net lines to one already past it, fails; shrinking one already past it passes.
// gates.mjs runs it, for a landing's quick checks (finish/land; --skip-checks skips it) and for a worker before its report.
// Run: node trainworld/checks/line-limit.mjs [<ref>]   this tree's changes against its merge base with <ref> (default master)

import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const LIMIT = 2000;
// brief.py warns this far short of the limit, where one task's additions can cross it
const NEAR = 100;
const SOURCE = /\.(rs|ts|tsx|py|mjs|js|css)$/;
// tests (incl. the #[cfg(test)]-only demand/t720.rs and intercity/t<N>.rs), checks/t<N>* task checks, scratch in
// notes/, vendored or minified scripts, and generated WASM bindings
const TEST_RE = [/_tests\.rs$/, /(^|\/)tests(\.rs$|\/)/, /\.test\.(?:tsx?|m?js)$/, /(^|\/)test_[^/]*\.py$/,
  /^trainworld\/checks\/t\d+[^/]*\.(mjs|py)$/, /^trainworld\/sim\/src\/demand\/(?:t720|intercity\/t\d+)\.rs$/];
export const isTest = (rel) => TEST_RE.some((re) => re.test(rel));
const EXEMPT = [...TEST_RE, /^trainworld\/notes\//, /\.min\.js$/, /^trainworld\/app\/public\//, /^trainworld\/app\/src\/wasm\//];

export const gated = (rel) => rel.startsWith('trainworld/') && SOURCE.test(rel) && !EXEMPT.some((re) => re.test(rel));
export const countLines = (text) => (text ? text.split('\n').length - (text.endsWith('\n') ? 1 : 0) : 0);

// files: [{ file, before, after }] line counts (before 0 for a new file, after 0 for a deleted one)
export const overLimit = (files) => files.filter((f) => gated(f.file) && f.after > LIMIT && f.after > f.before);

export function lineLimitMessage(bad) {
  const rows = bad.map((f) => `  ${f.file}: ${f.before} -> ${f.after} lines`).join('\n');
  return `the ${LIMIT}-line source limit failed, so nothing was landed or changed:\n${rows}\n`
    + `A file this long is doing too much: refactor or simplify the design so it shrinks (shared helpers, one rule instead of special cases, `
    + `a module with one clear job), not just cut it into several files. Land again once each file is back at or under its old length `
    + `or ${LIMIT} lines (--skip-checks lands anyway, for a check already failing on master).`;
}

// Git frames each blob by byte length. A path `ref` lacks reads as null.
export function blobs(dir, ref, files, encoding = 'utf8') {
  if (!files.length) return [];
  const data = execFileSync('git', ['-C', dir, 'cat-file', '--batch'], {
    input: files.map(f => ref + ':' + f + '\n').join(''), maxBuffer: 1 << 28, windowsHide: true,
  });
  let pos = 0;
  return files.map(() => {
    const end = data.indexOf(10, pos);
    const header = data.toString('utf8', pos, end);
    pos = end + 1;
    if (header.endsWith(' missing')) return null;
    const size = Number(header.split(' ').at(-1));
    if (!Number.isInteger(size) || data[pos + size] !== 10) throw Error('Bad git cat-file response: ' + header);
    const text = data.toString(encoding, pos, pos + size);
    pos += size + 1;
    return text;
  });
}

// Scope a .gitignore at `prefix` ('' for repo root, 'trainworld', ...) to repo-root core.excludesFile rules.
function scopeIgnoreLines(text, prefix) {
  if (!prefix) return text;
  const out = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.replace(/(?<!\\)[ \t]+$/, '');
    if (!line || line.startsWith('#')) continue;
    const neg = line.startsWith('!');
    const pat = neg ? line.slice(1) : line;
    if (!pat) continue;
    const body = pat.endsWith('/') ? pat.slice(0, -1) : pat;
    out.push(`${neg ? '!' : ''}/${prefix}/${body.includes('/') ? pat.replace(/^\//, '') : `**/${pat}`}`);
  }
  return out.join('\n');
}

// Run `fn(excludeArgs)` with `-c core.excludesFile=<tmp>` built from `into`'s .gitignore files (root + trainworld/**),
// so an older worktree's stale .gitignore never exposes build output (e.g. sim/target-demand/) as untracked work.
export function withMasterExcludes(dir, fn, into = 'master') {
  const git = (...a) => spawnSync('git', ['-C', dir, ...a], { encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true });
  const list = git('ls-tree', '-r', '--name-only', into, '--', '.gitignore', 'trainworld');
  const files = list.status === 0 ? list.stdout.split('\n')
    .filter((p) => p === '.gitignore' || p.endsWith('/.gitignore'))
    .sort((a, b) => (a.match(/\//g)?.length ?? 0) - (b.match(/\//g)?.length ?? 0)) : [];
  if (!files.length) return fn([]);
  const chunks = blobs(dir, into, files).map((text, i) =>
    scopeIgnoreLines(text, files[i] === '.gitignore' ? '' : files[i].slice(0, -'/.gitignore'.length)));
  const tmp = path.join(os.tmpdir(), `tw-excludes-${process.pid}-${Math.random().toString(36).slice(2)}.txt`);
  fs.writeFileSync(tmp, chunks.join('\n') + '\n');
  try { return fn(['-c', `core.excludesFile=${tmp.replace(/\\/g, '/')}`]); }
  finally { fs.rmSync(tmp, { force: true }); }
}

// Among `paths`, the ones ignored by `into`'s .gitignore rules (--no-index so already-staged/tracked paths count).
export function ignoredByMaster(dir, paths, into = 'master') {
  if (!paths.length) return [];
  return withMasterExcludes(dir, (ex) => {
    const r = spawnSync('git', ['-C', dir, ...ex, 'check-ignore', '--no-index', '--stdin', '-z'],
      { input: paths.join('\0') + '\0', encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true });
    if (r.status === 1) return [];
    if (r.status !== 0) throw new Error(`git check-ignore failed (exit ${r.status}): ${(r.stderr || '').trim()}`);
    return r.stdout.split('\0').filter(Boolean);
  }, into);
}

// What the tree changes against its merge base with `into`: committed, uncommitted and untracked.
export function changedFiles(dir, into = 'master') {
  const git = (...a) => execFileSync('git', ['-C', dir, ...a], { encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true }).split('\n').filter(Boolean);
  const base = git('merge-base', into, 'HEAD')[0];
  return withMasterExcludes(dir, (ex) => [...new Set([...git('diff', '--name-only', base), ...git(...ex, 'ls-files', '--others', '--exclude-standard')])], into);
}

// Counts in the tree as it stands (working copy) against the merge base with `into`. A renamed or moved file (git mv) is
// measured against its old path, since the diff names only the new one and a move alone must not count as growth.
export function lineLimitIn(dir, files, into = 'master') {
  return lineLimitPairs(sourcePairs(dir, files, into));
}

export function lineLimitPairs(pairs) {
  return overLimit(pairs.map((p) => ({ file: p.file, before: countLines(p.before), after: countLines(p.after) })));
}

// The gated (or `keep`) files among `files` as { file, before, after } texts (merge base vs working copy; '' for a new or
// deleted file), shared with deletes.mjs and gates.mjs so every gate pairs files the same way.
export function sourcePairs(dir, files, into = 'master', keep = gated) {
  const base = execFileSync('git', ['-C', dir, 'merge-base', into, 'HEAD'], { encoding: 'utf8', windowsHide: true }).trim();
  const now = (rel) => { try { return fs.readFileSync(path.join(dir, rel), 'utf8'); } catch { return ''; } };
  // -z output: R<score>\0old\0new\0 per rename
  const renames = execFileSync('git', ['-C', dir, 'diff', '--name-status', '-z', '-M', '--diff-filter=R', base], { encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true }).split('\0');
  const from = new Map();
  for (let i = 0; i + 2 < renames.length; i += 3) from.set(renames[i + 2], renames[i + 1]);
  const selected = files.filter(keep);
  const before = blobs(dir, base, selected.map(file => from.get(file) ?? file));
  return selected.map((file, i) => ({ file, before: before[i] ?? '', after: now(file), moved: from.has(file) }));
}

// Of the mentioned paths (as written in a task: full, or ending in a tracked path), the gated tracked files over the limit
// or within NEAR lines of it, as [{ file, lines, limit }]. A name matching several tracked files is skipped. brief.py warns agents with it.
export function nearLimitMentioned(dir, mentioned) {
  const tracked = execFileSync('git', ['-C', dir, 'ls-files'], { encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true }).split('\n').filter(gated);
  const out = new Map();
  for (const m of mentioned) {
    const p = m.replace(/\\/g, '/').replace(/^\.\//, '');
    const hit = tracked.filter((f) => f === p || f.endsWith('/' + p));
    if (hit.length !== 1) continue;
    let n = 0;
    try { n = countLines(fs.readFileSync(path.join(dir, hit[0]), 'utf8')); } catch { continue; }
    if (n >= LIMIT - NEAR) out.set(hit[0], n);
  }
  return [...out].map(([file, lines]) => ({ file, lines, limit: LIMIT }));
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url) && process.argv[2] === '--near') {
  // node trainworld/checks/line-limit.mjs --near <path>...   JSON of the named files over or near the limit (for brief.py)
  const dir = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  console.log(JSON.stringify(nearLimitMentioned(dir, process.argv.slice(3))));
} else if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const into = process.argv[2] ?? 'master';
  const dir = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  const files = changedFiles(dir, into);
  const bad = lineLimitIn(dir, files, into);
  if (bad.length) { console.error(lineLimitMessage(bad)); process.exit(1); }
  console.log(`line limit ok: no non-test source file grew past ${LIMIT} lines (${files.filter(gated).length} checked)`);
}
