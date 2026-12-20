// Agent worktrees (T-792): one git worktree per code agent, in maps/.tw-trees/<name> on branch tw/<name>. Run from anywhere.
//   node trainworld/checks/agent-tree.mjs new <name> [commit]   from master's tip unless a commit is given
//   node trainworld/checks/agent-tree.mjs list [--json]
//   node trainworld/checks/agent-tree.mjs finish <name> "<one sentence>" (--task T-1,T-2 --outcome "..." [--notes notes/T-1.md] [--rest T-9]
//        | --left T-3 "<context>" [--left-title "<title>"] [--left-goal "<goal>"] (repeatable) | --no-task)
//        [--coauthor "Name <email>"] [--keep-tree] [--skip-checks] [--dry-run] [--log <file>] [--no-close-check "<why>" | --goal-ok <ask id>]
//        [--pin|--stopped "<held.save>:<id,id,...>" --why "<decision and reason>"] (repeat per save)
//        [--rail-loss "<held.save>" --why "<decision and reason>"] (repeat per save)
//        [--change fix|feature|delete|refactor|docs|tooling] [--deletes <file with ## Deletes>]
//        gates.mjs's gates (a --task's notes/T-<id>.md with a ## Deletes block is the --deletes file when none is given);
//        each --task first passes tasks.py done --dry-run (T-5839: refused while its report or notes say not done, unless
//        --rest names the open tasks holding the rest), then tools/close_check.py alongside preparation, joined before
//        landing.lock (reuses a passing draft on an unchanged tree, otherwise Neon, or Claude Opus when Neon
//        fails, reads goal, report, notes and diff; --rest tells the close check which open tasks hold the rest; "not done"
//        refuses except for an approved goal trade; both failing refuses unless --no-close-check; its answer ends the archive line); finish, land and
//        remove refuse while a worker runs in the tree; each landing adds a row to notes/landings.jsonl (labelled by --change) with today's gross totals
//        [--and <name2> "<one sentence>" <its own task options> ...]   a round: one WASM rebuild at the end
//   node trainworld/checks/agent-tree.mjs land <name> "<one sentence>" [--dry-run] [--skip-checks]   land only (no changelog, tasks, removal)
//   node trainworld/checks/agent-tree.mjs rebase <name> [--dry-run]   rebase onto master (commits dirty work as WIP, auto-settles safe conflicts; does not touch master)
//   node trainworld/checks/agent-tree.mjs continue <name>   after resolving the conflict a landing, rebase or merge stopped on
//   node trainworld/checks/agent-tree.mjs restore <name> trainworld/<file> ...   put tracked files back to HEAD
//   node trainworld/checks/agent-tree.mjs hold <name> "<why>" [--minutes 120]   merge window: other trees' landings wait until <name> lands
//   node trainworld/checks/agent-tree.mjs release   ends a merge window early
//   node trainworld/checks/agent-tree.mjs wasm   rebuilds the main tree's WASM for master's sim/, in turn with landings' (after a failed rebuild)
//   node trainworld/checks/agent-tree.mjs warm-seed [--force] [--bg] [--dry-run]   refreshes .tw-trees/_seed/target for master's sim/ when stale (60 GB disk guard)
//   node trainworld/checks/agent-tree.mjs park [--dry-run]   deletes sim/target of trees with no live worker and nothing written for 6 h (the next agent_cargo.py run re-seeds)
//   node trainworld/checks/agent-tree.mjs remove <name> [--force]   refuses without --force while a worker runs in the tree
//        (or the run folders can't be read) or it has changes not on master (game json copied at new that still match the main tree's are none)
//
// finish = land + archive: 1 the tree's changelog items parked, 2 land, 3 WASM when sim/ changed, 4 remove the tree,
// 5 tasks.py done or left per task. It stops at the first failure and says what state things are in. A landing takes everything
// changed under trainworld/ in the tree (committed on the branch or not), rebases it onto master, copies the main tree's WASM bindings
// in when the tree's sim/ is master's (a tree whose own bindings are older than the sim/ it was rebased onto rebuilds them first,
// agent_cargo.py wasm, when app/ is to be typechecked), runs the quick checks on the result (typecheck for app/, ruff for pipeline/ and tools/ .py
// files, the pipeline's unit tests for pipeline/, eight held saves for load changes, for sim/ the compile check and the full Rust tests (T-4996, T-5781: agent_cargo.py test --full, in the tree's own target folder); --skip-checks only for a check already failing on master), rebuilds trainworld/wiki/read/ via wiki_build.py when the landing touched trainworld/wiki/ or a file wiki_build.py reads (T-4985), squashes it into one
// commit and fast-forwards master. The parked changelog items reach the main tree's next.json once master has the commit. A round
// (--and) lands its trees in turn, sim/-free trees first, and rebuilds the main tree's WASM once, also when a later tree fails
// (taking the modules a landing just built in its tree from that same sim/, T-5780). A
// landing holds landing.lock only until its commit is in; the WASM rebuild after a sim/ change runs under a marker of its own, which
// only the main tree's WASM readers wait for (T-4881). If master moves, rebase again. Notes and docs alone keep the checks valid and cost no attempt.
// A rebase conflict in ARCHIVE.md keeps both sides (master's first), one in changelog/next.json merges items 3-way (master's order and edits win, keeping branch additions and removals), and one in notes/ is settled where one side already
// holds the other. Track rules merge by id. For conflicts left over, decide in the tree, continue <name> stages the resolutions, finish again. Merge commits on the
// branch are squashed to its net diff first, since the rebase would drop them. new copies the main tree's uncommitted
// app/src/game/*.json except freeze.GAME. A landing puts back the copies the agent did not edit.
// remove and finish name the processes that may hold a tree (never kill them) and refuse when this shell's cwd is inside it.
import { execFileSync, spawn, spawnSync } from 'node:child_process';
import os from 'node:os';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { pinSelf } from './cores.mjs';
import { MARK } from './lib/progress.mjs';
import { LANDING, parseApproval, preparePins, saveLoadReason } from './held-saves.mjs';
import { startCloseChecks, joinCloseChecks } from './lib/close-checks.mjs';
import { changedFiles, ignoredByMaster, withMasterExcludes } from './line-limit.mjs';
import { CHANGELOG, MAIN, blockerMessage, clashLine, clashes, copiedAsMain, copiedFile, copiedUnedited, mainBlockers, owners, sha, treeFiles } from './overlap.mjs';
import { appendLedger, dayLine, grossLines, ledgerPath, readLedger } from './landings.mjs';
import { GATE_FLAGS, gateProblem, sourceGates } from './gates.mjs';
import { mergeRuleRows, ruleChanges } from './track-rules.mjs';
import { parseDeletes } from './deletes.mjs';
import { parkTrees, parkVerdict, targetUse } from './park.mjs';
import { maps as twMaps } from './twpaths.mjs';

import { checkoutFiles, git, gitRaw, isLink } from './lib/tree-files.mjs';
// The main tree, also when this copy of the script sits in an agent's tree.
const here = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
const maps = path.dirname(path.resolve(here, git(here, 'rev-parse', '--git-common-dir')));
const trees = path.join(maps, '.tw-trees');
// Epoch seconds when this finish/land/remove process began (matches Python run_history/builder timestamps).
const STARTED = Date.now() / 1000;
// Untracked in git, so a new tree gets them as junctions to the main tree's.
const LINKS = ['trainworld/app/node_modules', 'artifacts/trainworld', 'venv'];
// T-5717: data/ is a folder of the tree's own holding a junction per folder of the main tree's data/ but work/, which the
// tree has empty and of its own, so nothing run in a tree reaches the landing lock, queue state, run locks or backups.
const DATA = 'trainworld/data', OWN_DATA = 'work';

// `finish` sets LOG: everything the steps print (git warnings, wasm build) goes to that file, and a failure throws.
let LOG = null;
let warned = 0;
const say = (m) => (LOG ? fs.appendFileSync(LOG, `${m}
`) : console.log(m));
const warn = (m) => { if (LOG) { warned++; fs.appendFileSync(LOG, `WARNING ${m}
`); } else console.warn(m); };
function runToLog(cmd, args, opts) {
  say(`$ ${cmd} ${args.join(' ')}`);
  const fd = fs.openSync(LOG, 'a+');
  try {
    const start = fs.fstatSync(fd).size;
    const r = spawnSync(cmd, args, { ...opts, windowsHide: true, stdio: ['ignore', fd, fd] });
    if (r.status !== 0) {
      const bytes = Buffer.alloc(fs.fstatSync(fd).size - start);
      fs.readSync(fd, bytes, 0, bytes.length, start);
      r.stdout = bytes.toString();
    }
    return r;
  } finally { fs.closeSync(fd); }
}

function run(cmd, args, { live, ...opts } = {}) {
  if (!LOG) { execFileSync(cmd, args, { stdio: 'inherit', ...opts }); return ''; }
  const r = live ? runToLog(cmd, args, opts) : spawnSync(cmd, args, { encoding: 'utf8', maxBuffer: 1 << 30, ...opts });
  if (!live) fs.appendFileSync(LOG, `$ ${cmd} ${args.join(' ')}
${r.stdout ?? ''}${r.stderr ?? ''}`);
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error(`${cmd} ${args.join(' ')} failed (exit ${r.status}):
${(r.stderr || r.stdout || '').trim()}`);
  return r.stdout ?? '';
}
const gitLoud = (cwd, ...args) => run('git', ['-C', cwd, ...args]);
// GIT_EDITOR takes precedence over `-c core.editor`, so callers with GIT_EDITOR=false would otherwise fail rebase/merge continues.
const noEditorEnv = () => ({ ...process.env, GIT_EDITOR: 'true', GIT_SEQUENCE_EDITOR: 'true' });
const fail = (msg) => { if (LOG) throw new Error(msg); console.error(msg); process.exit(1); };

// T-4121: a tree's first Rust build starts from a warm copy of an earlier tree's trainworld/sim/target (agent profile, native and
// wasm32), so it recompiles only the sim crate, incrementally. T-4672: the copy is made by agent_cargo.py when a tree first builds
// (a tree that never builds sim/ never pays its 2.9 GB), not here. A copy, never a link or a shared CARGO_TARGET_DIR: every tree
// gets the same hash for the sim crate, so one shared dir takes a tree's sources as already built by another's (cargo compares
// source mtimes with the last build; the T-4189 incident in perf_bench.mjs), and 2.6 of the 2.9 GB is the sim crate's own
// incremental data, which sharing would not remove from any tree that edits sim/.
// The seed is kept from removed trees that match master's sim/ (instant rename, 0 extra disk), or refreshed via
// `agent_cargo.py warm-seed` after sim/ landings when still stale. Swaps coordinate with concurrent agent_cargo.py
// robocopy readers via _seed/seed.lock and _seed/readers/<pid>.json.
const seedRoot = path.join(trees, '_seed');
const seedDir = path.join(seedRoot, 'target');
const stamp = path.join(seedRoot, 'stamp');
const seedLock = path.join(seedRoot, 'seed.lock');
const seedReadersDir = path.join(seedRoot, 'readers');
const SEED_MAX_AGE_H = 12;
const SEED_LOCK_STALE_MS = 45 * 60e3;
const SEED_READER_STALE_MS = 30 * 60e3;

function readSeedStamp() {
  try {
    const raw = fs.readFileSync(stamp, 'utf8').trim();
    if (!raw) return null;
    try {
      const j = JSON.parse(raw);
      if (j && typeof j === 'object') return j;
    } catch { /* legacy plain-text stamp */ }
    return { sim: null, from: raw };
  } catch { return null; }
}
function seedFresh(ref = 'master') {
  const masterSim = simAt(maps, ref);
  if (!masterSim || !fs.existsSync(path.join(seedDir, 'agent'))) return false;
  const st = readSeedStamp();
  return Boolean(st && st.sim && st.sim === masterSim);
}
function seedLockLive() {
  let st;
  try { st = fs.statSync(seedLock); } catch { return false; }
  const age = Date.now() - st.mtimeMs;
  let j = null;
  try { j = JSON.parse(fs.readFileSync(seedLock, 'utf8')); } catch { /* being written */ }
  if (!j) return age < 10e3;
  if (j.pid && age < SEED_LOCK_STALE_MS && pidAlive(j.pid)) return true;
  try { fs.rmSync(seedLock, { force: true }); } catch { /* gone */ }
  return false;
}
function acquireSeedLock(action, waitMs = 10e3) {
  fs.mkdirSync(seedRoot, { recursive: true });
  const deadline = Date.now() + waitMs;
  const body = JSON.stringify({ pid: process.pid, since: new Date().toISOString(), action });
  for (;;) {
    try { fs.writeFileSync(seedLock, body, { flag: 'wx' }); return true; } catch (e) { if (e.code !== 'EEXIST') throw e; }
    if (!seedLockLive()) continue;
    if (Date.now() >= deadline) return false;
    sleepMs(500);
  }
}
function releaseSeedLock() {
  try {
    const j = JSON.parse(fs.readFileSync(seedLock, 'utf8'));
    if (j && j.pid === process.pid) fs.rmSync(seedLock, { force: true });
  } catch { /* gone */ }
}
function waitSeedReaders(waitMs = 30e3) {
  const deadline = Date.now() + waitMs;
  for (;;) {
    let names = [];
    try { names = fs.readdirSync(seedReadersDir).filter((n) => n.endsWith('.json')); } catch { return true; }
    let live = 0;
    for (const n of names) {
      const p = path.join(seedReadersDir, n);
      let age;
      try { age = Date.now() - fs.statSync(p).mtimeMs; } catch { continue; }
      let j = null;
      try { j = JSON.parse(fs.readFileSync(p, 'utf8')); } catch { /* being written */ }
      if (!j) { if (age < 10e3) live++; continue; }
      if (j.pid && age < SEED_READER_STALE_MS && pidAlive(j.pid)) live++;
      else { try { fs.rmSync(p, { force: true }); } catch { /* gone */ } }
    }
    if (!live) return true;
    if (Date.now() >= deadline) return false;
    sleepMs(500);
  }
}
function cleanupOldSeeds() {
  let names = [];
  try { names = fs.readdirSync(seedRoot).filter((n) => n.startsWith('target.old-')); } catch { return; }
  for (const n of names) { try { fs.rmSync(path.join(seedRoot, n), { recursive: true, force: true }); } catch { /* best effort */ } }
}
function keepSeed(dir) {
  const tgt = path.join(dir, 'trainworld', 'sim', 'target');
  const hasAgent = fs.existsSync(path.join(tgt, 'agent'));
  if (!hasAgent) return;
  const hasWasm = fs.existsSync(path.join(tgt, 'wasm32-unknown-unknown', 'agent'));
  try {
    const masterSim = simAt(maps, 'master');
    const treeSim = simAt(dir, 'HEAD');
    const st = readSeedStamp();
    const haveSeed = fs.existsSync(path.join(seedDir, 'agent'));
    const seedIsMaster = Boolean(haveSeed && masterSim && st?.sim === masterSim);
    const treeIsMaster = Boolean(masterSim && treeSim === masterSim);
    const stampFreshAge = fs.existsSync(stamp) && (Date.now() - fs.statSync(stamp).mtimeMs < SEED_MAX_AGE_H * 3600e3);
    if (haveSeed) {
      if (seedIsMaster && (!treeIsMaster || stampFreshAge)) return;
      if (!seedIsMaster && !treeIsMaster && stampFreshAge) return;
    }
    if (!acquireSeedLock('keepSeed', 10e3)) {
      warn('could not update the Rust warm cache: seed.lock is held by another refresh');
      return;
    }
    let oldDir = null;
    try {
      if (!waitSeedReaders(30e3)) {
        warn('could not update the Rust warm cache: another build is still copying _seed/target');
        return;
      }
      cleanupOldSeeds();
      let movedOld = false;
      if (fs.existsSync(seedDir)) {
        oldDir = path.join(seedRoot, `target.old-${process.pid}-${Date.now()}`);
        fs.renameSync(seedDir, oldDir);
        movedOld = true;
      }
      try {
        fs.renameSync(tgt, seedDir);
      } catch (e) {
        if (movedOld) { try { fs.renameSync(oldDir, seedDir); } catch { /* best effort */ } }
        throw e;
      }
      if (!hasWasm && movedOld && fs.existsSync(path.join(oldDir, 'wasm32-unknown-unknown', 'agent'))) {
        try { fs.renameSync(path.join(oldDir, 'wasm32-unknown-unknown'), path.join(seedDir, 'wasm32-unknown-unknown')); } catch { /* best effort */ }
      }
      try { fs.rmSync(path.join(seedDir, 'debug'), { recursive: true, force: true }); } catch { /* best effort */ }
      const meta = {
        sim: treeSim,
        commit: git(dir, 'rev-parse', '--short', 'HEAD'),
        at: new Date().toISOString(),
        from: path.basename(dir),
      };
      fs.writeFileSync(`${stamp}.part`, `${JSON.stringify(meta, null, 2)}\n`);
      fs.renameSync(`${stamp}.part`, stamp);
      say(`kept ${path.basename(dir)}'s Rust target as the warm cache for new trees (${meta.commit})`);
    } finally {
      releaseSeedLock();
    }
    if (oldDir) { try { fs.rmSync(oldDir, { recursive: true, force: true }); } catch { /* best effort */ } }
  } catch (e) { warn(`could not keep the Rust cache: ${e.message.split('\n')[0]}`); }
}
function maybeWarmSeed() {
  if (seedFresh('master')) return;
  const cargoPy = path.join(maps, 'trainworld', 'tools', 'agent_cargo.py');
  if (!fs.existsSync(cargoPy)) return;
  const r = spawnSync(pythonExe(), [cargoPy, 'warm-seed', '--bg'], { cwd: maps, encoding: 'utf8', windowsHide: true });
  const out = `${r.stdout ?? ''}${r.stderr ?? ''}`.trim();
  if (r.status !== 0) warn(`warm-seed trigger failed (exit ${r.status}): ${out}`);
  else if (out) say(`warm-seed: ${out}`);
}

// T-4672: a tree is a sparse checkout: trainworld/ (all the code and docs an agent works in) and .claude/ (hooks, skills), plus the
// files at the root (cores.py, CLAUDE.md ...), which cone mode always keeps. The other map projects, about 1.5 GB of the 1.6 GB
// checkout, stay out of the folder (TW_FULL_TREE=1 makes a full one). Falls back to a full checkout, with a warning, if git cannot do it.
const SPARSE = ['trainworld', '.claude'];
function addWorktree(dir, ...args) {
  if (process.env.TW_FULL_TREE) { gitLoud(maps, 'worktree', 'add', '-q', ...args); return; }
  gitLoud(maps, 'worktree', 'add', '-q', '--no-checkout', ...args);
  try {
    gitLoud(dir, 'sparse-checkout', 'init', '--cone');
    gitLoud(dir, 'sparse-checkout', 'set', ...SPARSE);
  } catch (e) {
    warn(`sparse checkout failed (${e.message.split('\n')[0]}); making a full checkout`);
    try { gitLoud(dir, 'sparse-checkout', 'disable'); } catch { /* not enabled */ }
  }
  gitLoud(dir, 'checkout', '-q');
}

function treeOf(name) {
  if (!/^[a-z0-9][a-z0-9-]{0,30}$/.test(name ?? '')) fail(`a name is lowercase letters, digits and dashes: "${name ?? ''}"`);
  return { dir: path.join(trees, name), branch: `tw/${name}` };
}

function excludeTrees() {
  const file = path.join(maps, '.git', 'info', 'exclude');
  const text = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
  if (!/^\.tw-trees\/$/m.test(text)) fs.appendFileSync(file, (text.endsWith('\n') || !text ? '' : '\n') + '.tw-trees/\n');
}

// Every junction in the tree, not only LINKS: `worktree remove --force` deletes through any it meets, and an agent's
// own scratch junction to app/node_modules emptied the main tree's on 2026-11-18.
function unlinkJunctions(dir) {
  for (const rel of LINKS) {
    const p = path.join(dir, rel);
    if (isLink(p)) fs.unlinkSync(p);
  }
  const stack = [dir];
  while (stack.length) {
    const d = stack.pop();
    let ents;
    try { ents = fs.readdirSync(d, { withFileTypes: true }); } catch { continue; }
    for (const e of ents) {
      if (e.name === '.git') continue;
      const p = path.join(d, e.name);
      const link = e.isSymbolicLink() || (e.isDirectory() && isLink(p));
      if (link) { try { fs.unlinkSync(p); } catch { fs.rmdirSync(p); } }
      else if (e.isDirectory()) stack.push(p);
    }
  }
}

// Changed paths in the tree against master, split into trainworld/ and the rest.
function changes(dir, into = 'master') {
  const files = changedFiles(dir, into);
  const tw = files.filter((f) => f.startsWith('trainworld/'));
  return { tw, other: files.filter((f) => !f.startsWith('trainworld/')) };
}

// A world run can leave the main registry missing cities that saves need. Keep the new checkout's freeze intact.
const GAME_JSON = 'trainworld/app/src/game';
let _worldGameSet = null;
function worldGameFiles() {
  if (_worldGameSet) return _worldGameSet;
  const r = execFileSync(pythonExe(), ['-I', path.join(here, 'trainworld', 'pipeline', 'freeze.py'), 'game-files'],
    { encoding: 'utf8', windowsHide: true });
  _worldGameSet = new Set(JSON.parse(r));
  return _worldGameSet;
}
const sharedGameJson = (f) => f.endsWith('.json') && !worldGameFiles().has(f);
function warnGameJson(dir, when, copied = [], ref = 'master') {
  const rels = git(maps, 'ls-tree', '--name-only', ref, `${GAME_JSON}/`).split('\n').filter(sharedGameJson);
  const behind = [];
  for (const rel of rels) {
    const mine = path.join(dir, rel);
    if (!fs.existsSync(mine)) { behind.push(`${rel} (missing in the tree)`); continue; }
    const lf = (b) => Buffer.from(b.toString('latin1').replace(/\r\n/g, '\n'), 'latin1');
    const have = lf(fs.readFileSync(mine));
    const main = path.join(maps, rel);
    const live = fs.existsSync(main) ? lf(fs.readFileSync(main)) : null;
    if (live && !copied.includes(rel) && !have.equals(live)) behind.push(`${path.basename(rel)} differs from the main tree's working copy`);
  }
  if (!behind.length) return;
  warn(`WARNING: ${when}, app/src/game json in ${path.basename(dir)} is out of step with the main tree:\n  ${behind.join('\n  ')}\n` +
    `The tree shares the main tree's data/packs, so a page here may refuse a market pack ("demand: market pack X would not open") and run with no regional market; smoke fails on that.\n` +
    `Unless you changed these on purpose, copy the main tree's version of each (the packs were built for it).`);
}

// The main tree's uncommitted game json, copied into a new tree; the record of the copies is overlap.mjs's copiedFile.
export function copyGameJson(dir, root = maps) {
  const dirty = git(root, 'status', '--porcelain', '--', GAME_JSON).split('\n').filter(Boolean)
    .map((l) => l.replace(/^\s*[A-Z?]+\s+/, '')).filter(sharedGameJson).filter((f) => fs.existsSync(path.join(root, f)));
  const record = {};
  for (const rel of dirty) {
    fs.mkdirSync(path.dirname(path.join(dir, rel)), { recursive: true });
    fs.copyFileSync(path.join(root, rel), path.join(dir, rel));
    record[rel] = sha(path.join(dir, rel));
  }
  fs.writeFileSync(copiedFile(dir), JSON.stringify(record, null, 2));
  if (dirty.length) console.log(`copied the main tree's uncommitted game json into the tree (land puts them back):\n  ${dirty.join('\n  ')}`);
  return dirty;
}
export function restoreFiles(dir, rels) {
  const file = copiedFile(dir);
  const record = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : {};
  const files = checkoutFiles(dir, rels);
  if (!files.some(rel => Object.hasOwn(record, rel))) return;
  for (const rel of files) delete record[rel];
  fs.writeFileSync(file, JSON.stringify(record, null, 2));
}
export function restoreGameJson(dir) {
  let record = {};
  try { record = JSON.parse(fs.readFileSync(copiedFile(dir), 'utf8')); } catch { return; }
  for (const [rel, hash] of Object.entries(record)) {
    const mine = path.join(dir, rel);
    if (!fs.existsSync(mine)) continue;
    if (sha(mine) === hash) { gitLoud(dir, 'checkout', 'HEAD', '--', rel); say(`put back ${rel} (a copy from the main tree, not an edit)`); }
    else warn(`WARNING: ${rel} was edited in the tree after the copy, so it lands with the work`);
  }
  fs.writeFileSync(copiedFile(dir), '{}');   // emptied, not removed: overlap.mjs takes a tree without it as still being made
}

// A conflict settled without a person: ARCHIVE.md only grows, so both texts are kept (master's first). changelog/next.json is
// merged 3-way by item id (T-5149): master's order, metadata, deletions and edits win, branch additions (not already on master)
// are prepended, and untouched items the branch removed (e.g. parkChangelog reverting an earlier WIP commit) are dropped. notes/
// are rewritten in place (T-4648), so there only a hunk where one side already holds the other is settled, to the fuller side (a
// note committed on master early, then grown in the tree, T-4760); settleText returns null when any hunk needs a person.
const APPEND_ONLY = /^trainworld\/ARCHIVE\.md$/;
const SETTLED_IF_HELD = /^trainworld\/notes\//;
const itemText = (i) => i.edited || i.reworded || i.text;
const sameItem = (a, b) => (a.text === b.text || itemText(a) === itemText(b)) && (a.task ?? null) === (b.task ?? null);
const CONFLICT = /^<<<<<<< [^\n]*\n([\s\S]*?)(?:^\|\|\|\|\|\|\| [^\n]*\n([\s\S]*?))?^=======\r?\n([\s\S]*?)^>>>>>>> [^\n]*(?:\n|$)/gm;
const MARKERS = /^(?:<<<<<<<|=======|>>>>>>>|\|{7})(?: |$)/m;
const UNMERGED = /^(AA|UU|DD|AU|UA|DU|UD) /;
function readStage(dir, stage, rel) {
  try {
    return execFileSync('git', ['-C', dir, 'show', `:${stage}:${rel}`], { encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
  } catch {
    return null;
  }
}
function parseChangelogObj(text) {
  if (text === null) return { ok: true, data: null };
  try {
    const data = JSON.parse(text);
    if (!data || typeof data !== 'object' || Array.isArray(data)) return { ok: false, data: null };
    if (data.items !== undefined && !Array.isArray(data.items)) return { ok: false, data: null };
    return { ok: true, data };
  } catch {
    return { ok: false, data: null };
  }
}
function mergeChangelogJson(baseText, oursText, theirsText) {
  const b = parseChangelogObj(baseText);
  const o = parseChangelogObj(oursText);
  const t = parseChangelogObj(theirsText);
  if (!b.ok || !o.ok || !t.ok) return null;
  const baseItems = b.data?.items ?? [];
  const oursItems = o.data?.items ?? [];
  const theirsItems = t.data?.items ?? [];
  if ([...baseItems, ...oursItems, ...theirsItems].some((i) => !i || typeof i.id !== 'string')) return null;
  const canon = (i) => JSON.stringify(i);
  const baseById = new Map(baseItems.map((i) => [i.id, i]));
  const oursById = new Map(oursItems.map((i) => [i.id, i]));
  const theirsById = new Map(theirsItems.map((i) => [i.id, i]));
  for (const item of theirsItems) {
    if (!baseById.has(item.id) && oursById.has(item.id) && canon(oursById.get(item.id)) !== canon(item)) return null;
  }
  const kept = [];
  let dropped = 0;
  for (const item of oursItems) {
    const baseItem = baseById.get(item.id);
    const theirItem = theirsById.get(item.id);
    if (baseItem && !theirItem) {
      if (canon(item) === canon(baseItem)) { dropped++; continue; }
      kept.push(item);
    } else if (baseItem && theirItem && canon(item) === canon(baseItem) && canon(theirItem) !== canon(baseItem)) {
      kept.push(theirItem);
    } else {
      kept.push(item);
    }
  }
  const added = [];
  for (const item of theirsItems) {
    if (baseById.has(item.id) || oursById.has(item.id)) continue;
    if (kept.some((k) => sameItem(k, item)) || added.some((a) => sameItem(a, item))) continue;
    added.push(item);
  }
  const items = [...added, ...kept];
  if (o.data === null && !items.length) return { deleted: true, text: null, added: 0, dropped };
  const merged = o.data ? { ...o.data, items } : { release: t.data?.release ?? 'next', line: '', items };
  return { deleted: false, text: `${JSON.stringify(merged, null, 2)}\n`, added: added.length, dropped };
}
const stages = (dir, rel) => [1, 2, 3].map(stage => readStage(dir, stage, rel));
function settleChangelog(dir, rel) {
  return mergeChangelogJson(...stages(dir, rel));
}
function settleNotes(text, append) {
  return text.replace(CONFLICT, (whole, a, base, b) => {
    const has = (big, small) => big.replace(/\r/g, '').includes(small.replace(/\r/g, '').trim());
    if (has(b, a)) return b;
    if (has(a, b)) return a;
    if (append) return a + (a.endsWith('\n') || !a ? '' : '\n') + b;
    return whole;
  });
}
export function settleText(dir, rel) {
  const rules = rel === TRACK_RULES, append = APPEND_ONLY.test(rel);
  if (!rules && !append && !SETTLED_IF_HELD.test(rel)) return null;
  const file = path.join(dir, rel);
  if (!fs.existsSync(file)) return null;
  const source = fs.readFileSync(file, 'utf8');
  const text = rules ? mergeRuleRows(source, CONFLICT, stages(dir, rel)) : settleNotes(source, append);
  const reason = rules ? 'merged track rules by id'
    : append ? "kept both sides, master's first" : 'kept the side that already holds the other';
  return text === null || MARKERS.test(text) ? null : { text, reason };
}
const rebasing = (dir) => ['rebase-merge', 'rebase-apply'].some((n) => fs.existsSync(path.resolve(dir, git(dir, 'rev-parse', '--git-path', n))));
const unmergedIn = (dir) => gitRaw(dir, 'status', '--porcelain', '-z', '--no-renames', '-uno').split('\0').filter((l) => UNMERGED.test(l)).map((l) => [l.slice(0, 2), l.slice(3)]);

// Only an explicit continue accepts a marker-free resolution (including a deletion) on the worker's behalf.
export function stageResolved(dir) {
  const ready = [], marked = [];
  for (const [, rel] of unmergedIn(dir)) {
    let text;
    try { text = fs.readFileSync(path.join(dir, rel), 'utf8'); }
    catch (e) { if (e.code !== 'ENOENT') throw e; }
    if (text && MARKERS.test(text)) marked.push(rel);
    else ready.push(rel);
  }
  if (ready.length) gitLoud(dir, '--literal-pathspecs', 'add', '-A', '--', ...ready);
  // An already staged file can differ from the working copy. Check the version Git would commit.
  const staged = gitRaw(dir, 'diff', '--cached', '--name-only', '-z', '--diff-filter=ACMRT').split('\0').filter(Boolean);
  for (const rel of staged) {
    if (!ready.includes(rel) && MARKERS.test(gitRaw(dir, 'show', ':' + rel))) marked.push(rel);
  }
  return marked;
}
const resolutionHint = (dir) => `resolve the conflicts there, then run \`node trainworld/checks/agent-tree.mjs continue ${path.basename(dir)}\` to stage the resolutions and continue`;
function rebaseOnto(dir, onto = 'master', opts = {}) {
  try { run('git', ['-C', dir, 'rebase', '-q', onto], { env: noEditorEnv() }); } catch (e) { continueRebase(dir, e, opts); }
}
// A later commit can conflict again, so settle each round before continuing.
function continueRebase(dir, last = null, { after = 'land again' } = {}) {
  for (let round = 0; round < 30 && rebasing(dir); round++) {
    const unmerged = unmergedIn(dir);
    if (!unmerged.length && last) fail(`the rebase onto master failed in ${dir} without a conflict: ${last.message}`);
    const stuck = [];
    for (const [st, rel] of unmerged) {
      const file = path.join(dir, rel);
      if ((st === 'AA' || st === 'UU') && /^trainworld\/wiki\/read\//.test(rel)) {
        gitLoud(dir, 'checkout', '--ours', '--', rel);
        gitLoud(dir, 'add', '--', rel);
        say(`rebase conflict in ${rel}: took master's copy (wiki_build.py rebuilds wiki/read/ before the commit)`);
        continue;
      }
      if (rel === CHANGELOG) {
        const res = settleChangelog(dir, rel);
        if (!res) { stuck.push(rel); continue; }
        if (res.deleted) {
          gitLoud(dir, 'rm', '-f', '-q', '--', rel);
          say(`rebase conflict in ${rel}: kept master's deletion (no new changelog items on the branch)`);
        } else {
          fs.mkdirSync(path.dirname(file), { recursive: true });
          fs.writeFileSync(file, res.text);
          gitLoud(dir, 'add', '--', rel);
          say(`rebase conflict in ${rel}: merged changelog items (master's copy${res.added ? ` + ${res.added} branch item(s)` : ''}${res.dropped ? `, -${res.dropped} removed` : ''})`);
        }
        continue;
      }
      const out = (st === 'AA' || st === 'UU') && settleText(dir, rel);
      if (!out) { stuck.push(rel); continue; }
      fs.writeFileSync(file, out.text);
      gitLoud(dir, 'add', '--', rel);
      say(`rebase conflict in ${rel}: ${out.reason}`);
    }
    if (stuck.length) {
      fail(`the rebase onto master stopped on a conflict in ${dir}: ${stuck.join(', ')}. Please ${resolutionHint(dir)}${after ? ` and ${after}` : ''} (or \`git rebase --abort\`).`);
    }
    last = null;
    const empty = !git(dir, 'diff', '--cached', '--name-only');
    try { run('git', ['-C', dir, '-c', 'core.editor=true', 'rebase', empty ? '--skip' : '--continue'], { env: noEditorEnv() }); } catch (e) { last = e; }
  }
  if (rebasing(dir)) fail(`the rebase onto master in ${dir} kept conflicting after 30 rounds; resolve there by hand`);
}

// T-3665: what could be holding a tree open. A shell's cwd is not readable from outside, but this process inherits the
// shell's cwd, which is the usual culprit (2026-11-18: an orchestrator shell inside the tree, "Permission denied").
function cwdInside(dir) {
  const norm = (p) => path.resolve(p).toLowerCase().replace(/\//g, '\\');
  const here = norm(process.cwd()), mine = norm(dir);
  return here === mine || here.startsWith(mine + '\\') ? `this shell's current directory is ${process.cwd()} (cd out of the tree first)` : null;
}
function holders(dir) {
  const norm = (p) => path.resolve(p).toLowerCase().replace(/\//g, '\\');
  const mine = norm(dir);
  const found = [];
  const c = cwdInside(dir);
  if (c) found.push(c);
  if (process.platform === 'win32') {
    const r = spawnSync('powershell', ['-NoProfile', '-Command',
      'Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress'], { encoding: 'utf8', maxBuffer: 1 << 28 });
    let list = [];
    try { const j = JSON.parse(r.stdout); list = Array.isArray(j) ? j : [j]; } catch { /* no listing */ }
    if (!list.length) found.push('(could not list processes)');
    for (const p of list) {
      if (p.ProcessId === process.pid || p.ProcessId === process.ppid || !p.CommandLine) continue;
      if (/Get-CimInstance Win32_Process/.test(p.CommandLine)) continue;
      if (norm(p.CommandLine.replace(/\//g, '\\')).includes(mine)) found.push(`pid ${p.ProcessId} ${p.Name}: ${p.CommandLine.slice(0, 160)}`);
    }
    found.push('(a shell sitting in the tree has no command line to find: look at your open shells too)');
  }
  return found;
}

// The tree's links to the main tree (`root`), made where missing: for a new tree, and again after unlinkJunctions (which also
// turns a tree from before T-5717, whose whole data/ was one junction, into the split data/).
export function linkTree(dir, root = maps) {
  const isDir = (p) => { try { return fs.statSync(p).isDirectory(); } catch { return false; } };
  const data = path.join(root, DATA);
  const shared = isDir(data) ? fs.readdirSync(data).filter((n) => n !== OWN_DATA && isDir(path.join(data, n))).map((n) => `${DATA}/${n}`) : [];
  for (const rel of [...LINKS, ...shared]) {
    const target = path.join(root, rel), p = path.join(dir, rel);
    if (!fs.existsSync(target) || fs.existsSync(p)) continue;
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.symlinkSync(target, p, 'junction');
  }
  if (!isLink(path.join(dir, DATA))) fs.mkdirSync(path.join(dir, DATA, OWN_DATA), { recursive: true });
}

// Why a tree must not be touched while a worker runs in it, or null. `live` is liveTreeNames(since).
export function busyRefusal(name, live) {
  if (!live) return 'the run folders could not be read (live_trees.py failed), so a worker may still be running in it';
  const what = live.get(name.toLowerCase());
  if (what) return `a worker runs in it (${what}): wait for its report or stop it`;
  return null;
}

// Why `remove` without --force keeps the tree (lost files), or null (T-5841). Nothing is lost by the game json copies still the main tree's.
export function removeRefusal(name, dir, root = maps) {
  if (!fs.existsSync(path.join(dir, '.git'))) return null;
  const same = new Set(copiedAsMain(dir, root));
  const lost = changedFiles(dir).filter((f) => !same.has(f));
  return lost.length ? `${lost.length} changed files not on master; land them or pass --force:\n  ${lost.slice(0, 10).join('\n  ')}` : null;
}

// Removes a tree and its branch. Never kills anything; names what may hold it when git cannot remove it.
function removeTree(dir, branch, { force = false } = {}) {
  const cwd = cwdInside(dir);
  if (cwd) fail(`${dir} was not removed: ${cwd}`);
  if (!force) {
    const busy = busyRefusal(path.basename(dir), liveTreeNames(STARTED));
    if (busy) fail(`${dir} was not removed: ${busy}`);
  }
  if (fs.existsSync(dir) && !fs.existsSync(path.join(dir, '.git'))) {
    // left by an earlier failed removal
    try { fs.rmdirSync(dir); say(`cleaned up the leftover folder ${dir}`); } catch {
      fail(`${dir} is not a worktree and not empty (${fs.readdirSync(dir).slice(0, 5).join(', ')}); delete it by hand. Possibly held by:\n  ${holders(dir).join('\n  ')}`);
    }
    gitLoud(maps, 'worktree', 'prune');
  }
  if (fs.existsSync(path.join(dir, '.git'))) keepSeed(dir);
  if (fs.existsSync(dir)) {
    unlinkJunctions(dir);
    try { gitLoud(maps, 'worktree', 'remove', '--force', dir); } catch (e) {
      // git can drop the checkout and leave the folder (empty, or holding what it could not delete)
      if (fs.existsSync(dir) && !fs.existsSync(path.join(dir, '.git'))) { try { fs.rmdirSync(dir); } catch { /* not empty */ } }
      if (fs.existsSync(dir)) {
        if (fs.existsSync(path.join(dir, '.git'))) linkTree(dir);
        const h = holders(dir);
        fail(`${dir} was not removed (${e.message.split('\n')[0]}). Possibly held by:\n  ${h.join('\n  ')}\nClose or stop them yourself, then: node trainworld/checks/agent-tree.mjs remove ${path.basename(dir)}`);
      }
      gitLoud(maps, 'worktree', 'prune');
    }
  }
  try { git(maps, 'branch', '-D', branch); } catch { /* already gone */ }
}

// T-4648: the quick checks for the folders a landing touches, run in the tree on the rebased work before master moves. Typecheck when app/
// changed, ruff when a .py under pipeline/ or tools/ did (the rule set is trainworld/ruff.toml), the pipeline's unit tests when
// a .py under pipeline/ did. Returns a summary line; a failure throws with the tail of the output. First, always, the source gates (gates.mjs).
// Ruff judges only what the tree changed: the .py files it touched, and only the diagnostics those files did not already
// have at the merge base (so an old tree is not stopped by errors master fixed since).
function ruffOwn(dir, tw, ruff, into) {
  const root = path.join(dir, 'trainworld');
  const base = git(dir, 'merge-base', 'HEAD', into);
  const rels = tw.filter((f) => /^trainworld\/(pipeline|tools)\/.*\.py$/.test(f) && fs.existsSync(path.join(dir, f))).map((f) => f.slice('trainworld/'.length));
  if (!rels.length) return { ok: true, out: '' };
  const env = { ...process.env, PYTHONDONTWRITEBYTECODE: '1' };
  const json = (r) => { try { return JSON.parse(r.stdout || '[]'); } catch { return null; } };
  const r = spawnSync(ruff, ['check', '--output-format', 'json', '--no-cache', ...rels], { cwd: root, encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true, env });
  if (r.error) return { ok: false, out: String(r.error.message) };
  if (r.status === 0) return { ok: true, out: '' };
  const now = json(r);
  if (!now) return { ok: false, out: `${r.stdout ?? ''}${r.stderr ?? ''}`.trim().split('\n').slice(-40).join('\n') };
  const key = (d) => `${path.relative(root, d.filename).replace(/\\/g, '/')}|${d.code}`;
  const had = new Map();
  for (const rel of new Set(now.map((d) => key(d).split('|')[0]))) {
    let text = null;
    try { text = execFileSync('git', ['-C', dir, 'show', `${base}:trainworld/${rel}`], { encoding: 'utf8', maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'ignore'] }); } catch { /* new file: nothing was there */ }
    if (text === null) continue;
    const b = spawnSync(ruff, ['check', '--output-format', 'json', '--no-cache', '--stdin-filename', rel, '-'], { cwd: root, input: text, encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true, env });
    for (const d of json(b) ?? []) { const k = `${rel}|${d.code}`; had.set(k, (had.get(k) ?? 0) + 1); }
  }
  // per file and rule, the first N diagnostics are the old ones; any beyond that the tree added
  const seen = new Map();
  const added = now.filter((d) => { const k = key(d); const n = (seen.get(k) ?? 0) + 1; seen.set(k, n); return n > (had.get(k) ?? 0); });
  if (!added.length) return { ok: true, out: '' };
  return { ok: false, out: added.slice(0, 40).map((d) => `${key(d).split('|')[0]}:${d.location?.row}:${d.location?.column}: ${d.code} ${d.message}`).join('\n') };
}
const touchesSim = (files) => files.some((f) => f.startsWith('trainworld/sim/'));
// --force lifts worker rerun limits. Only agent_cargo knows whether the full suite passed on this exact sim/.
const rustStep = (root) => ['rust tests', pythonExe(), [path.join(root, 'tools', 'agent_cargo.py'), 'test', '--full', '--force'], root];
function previewHeldSaves(dir) {
  const reason = saveLoadReason(dir, git(dir, 'merge-base', 'master', 'HEAD'));
  if (reason) console.log(`would run the held-saves check on its ${LANDING.length} landing saves: ${reason}`);
}

function heldSaves(dir, base, { pins = [], args = [path.basename(dir), '<same landing arguments>'] } = {}) {
  const reason = saveLoadReason(dir, base);
  if (!reason && pins.length) throw new Error('Held save approvals need a change that triggers the held-saves check');
  if (!reason) return '';
  tell(`${path.basename(dir)}: checking held saves (${reason})`);
  if (!treeWasmFresh(dir)) rebuildTreeWasm(dir);
  const root = path.join(dir, 'trainworld');
  let publish;
  const review = output => { publish = preparePins(dir, pins, args, output, requireLanding, 'landing'); };
  const [result] = runSteps([['held saves', process.execPath, [path.join(root, 'checks', 'held-saves.mjs'), '--landing'], root, review]], dir, [], base);
  if (pins.length && !publish) throw new Error('No held save changes to approve. Drop the approvals and their --why.');
  return { result, publish };
}

function quickChecks(dir, into = 'master', gate = null) {
  const { tw } = changes(dir, into);
  const simple = sourceGates(dir, tw, into, gate);
  const touched =(folder, ext) => tw.some((f) => f.startsWith(`trainworld/${folder}/`) && (!ext || f.endsWith(ext)));
  const root = path.join(dir, 'trainworld');
  const steps = [];
  // Two trees that compile separately may break master together, even within one --and round.
  if (touchesSim(tw)) steps.push(rustStep(root));
  if (touched('app')) steps.push(['typecheck', process.execPath, [path.join(root, 'app', 'node_modules', 'typescript', 'bin', 'tsc'), '--noEmit'], path.join(root, 'app')]);
  if (touched('pipeline', '.py') || touched('tools', '.py')) steps.push(['ruff', null, null, root]);
  if (touched('pipeline', '.py')) steps.push(['pipeline tests', pythonExe(), ['-m', 'unittest', 'discover', '-s', 'pipeline', '-p', 'test_*.py'], root]);
  if (!steps.length) return `quick checks: ${simple}, nothing else to run for the folders changed`;
  const done = [simple, ...runSteps(steps, dir, tw, into)];
  return `quick checks: ${done.join(', ')}`;
}

function runSteps(steps, dir, tw, into) {
  const done = [];
  for (const [label, cmd, args, cwd, review] of steps) {
    const t0 = Date.now();
    if (label === 'ruff') {
      const o = ruffOwn(dir, tw, path.join(maps, 'venv', 'Scripts', 'ruff.exe'), into);
      const secs = ((Date.now() - t0) / 1000).toFixed(1);
      if (LOG) fs.appendFileSync(LOG, `quick check ruff (${secs} s, ${o.ok ? 'ok' : 'failed'})\n${o.out}\n`);
      if (!o.ok) throw new Error(`the ruff check failed on what this tree changed, so nothing was landed or changed:\n${o.out}\nFix it in the tree and land again (--skip-checks lands anyway, for a check already failing on master).`);
      done.push(`ruff ok ${secs} s`);
      continue;
    }
    const env = { ...process.env, PYTHONDONTWRITEBYTECODE: '1' };
    const r = LOG ? runToLog(cmd, args, { cwd, env }) : spawnSync(cmd, args, { cwd, encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true, env });
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    if (LOG) say(`quick check ${label} (${secs} s, exit ${r.status})`);
    if (r.error || r.status !== 0) {
      let all = r.error ? [String(r.error.message)] : `${r.stdout ?? ''}${r.stderr ?? ''}`.trim().split('\n');
      // the compile errors among the warnings, or the failing tests' panics and names (summarize_test_output keeps those)
      if (label === 'rust tests') {
        all = all.filter((l) => !l.startsWith(MARK));
        all = [...all.filter((l) => /\berror\b|panicked|^ {4}\S+::\S+$/.test(l)).slice(0, 37), ...all.slice(-3)];
      }
      const out = all.slice(-40).join('\n');
      if (!r.error && r.status === 1 && review) {
        try { review(out); }
        catch (e) { throw new Error(`the ${label} check failed:\n${out}\n${e.message}`); }
        done.push(`${label} with approved line changes ${secs} s`);
        continue;
      }
      throw new Error(`the ${label} check failed, so nothing was landed or changed:\n${out}\nFix it in the tree and land again (--skip-checks lands anyway, for a check already failing on master).`);
    }
    done.push(`${label} ok ${secs} s`);
  }
  return done;
}

// T-4985: source files wiki_build.py reads from wiki/*.md (markers {{path:...}} and Exact rule:/In the code: paths), plus itself.
const WIKI_MARK = /\{\{([^{}:]+):[^{}|]+?(?:\|\d+)?\}\}/g;
const WIKI_CODE_SPAN = /`([^`]+)`/g;
function wikiInputs(dir) {
  const wikiDir = path.join(dir, 'trainworld', 'wiki');
  const files = new Set(['trainworld/tools/wiki_build.py']);
  if (!fs.existsSync(wikiDir)) return files;
  for (const name of fs.readdirSync(wikiDir)) {
    if (!name.endsWith('.md') || name === 'RULES.md') continue;
    const text = fs.readFileSync(path.join(wikiDir, name), 'utf8');
    for (const m of text.matchAll(WIKI_MARK)) files.add(`trainworld/${m[1].trim()}`);
    for (const line of text.split('\n')) {
      if (!line.startsWith('Exact rule:') && !line.startsWith('In the code:')) continue;
      for (const m of line.matchAll(WIKI_CODE_SPAN)) {
        if (m[1].includes('/')) files.add(`trainworld/${m[1].trim()}`);
      }
    }
  }
  return files;
}
function wikiTriggers(dir, tw) {
  const inputs = wikiInputs(dir);
  return tw.filter((f) => f.startsWith('trainworld/wiki/') || inputs.has(f));
}
function formatWikiTriggers(triggers) {
  return triggers.slice(0, 4).join(', ') + (triggers.length > 4 ? ` and ${triggers.length - 4} more` : '');
}
// Rebuilds trainworld/wiki/read/ in the rebased tree when the landing touched wiki/ or any source file wiki_build.py reads.
function rebuildWiki(dir, base, skipChecks = false) {
  const { tw } = changes(dir, base);
  const triggers = wikiTriggers(dir, tw);
  if (!triggers.length) return { changed: [], note: '' };
  const script = path.join(dir, 'trainworld', 'tools', 'wiki_build.py');
  if (!fs.existsSync(script)) return { changed: [], note: '' };
  const t0 = Date.now();
  const r = spawnSync(pythonExe(), [script], {
    cwd: dir,
    encoding: 'utf8',
    maxBuffer: 1 << 28,
    windowsHide: true,
    env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
  });
  const secs = ((Date.now() - t0) / 1000).toFixed(1);
  const out = `${r.stdout ?? ''}${r.stderr ?? ''}`.trim();
  if (LOG) fs.appendFileSync(LOG, `wiki_build (${secs} s, exit ${r.status})\n${out}\n`);
  if (r.error || r.status !== 0) {
    const errText = r.error ? String(r.error.message) : out.split('\n').slice(-40).join('\n');
    if (skipChecks) {
      warn(`wiki_build.py failed (--skip-checks, continuing without rebuilding wiki/read/): ${errText.split('\n')[0]}`);
      return { changed: [], note: 'wiki rebuild failed (--skip-checks)' };
    }
    throw new Error(`wiki_build.py failed, so nothing was landed or changed:\n${errText}\nFix it in the tree and land again (--skip-checks lands anyway, for a check already failing on master).`);
  }
  const changed = [
    ...git(dir, 'diff', '--name-only', '--', 'trainworld/wiki/read').split('\n'),
    ...git(dir, 'ls-files', '--others', '--exclude-standard', '--', 'trainworld/wiki/read').split('\n'),
  ].filter(Boolean);
  if (!changed.length) return { changed, note: `wiki ok ${secs} s` };
  const names = changed.map((f) => path.basename(f));
  const shown = names.slice(0, 5).join(', ') + (names.length > 5 ? ` and ${names.length - 5} more` : '');
  return { changed, note: `wiki rebuilt ${changed.length} page(s) (${shown}) ${secs} s` };
}

// T-4180: a tree mid-merge, mid-rebase or mid-cherry-pick must not be landed: committing it would make a merge commit
// that the rebase below drops (lost work, 2026-11-24). Returns the problem as a sentence, or '' when the tree is clean.
function inProgress(dir, action = 'land') {
  const has = (n) => fs.existsSync(path.resolve(dir, git(dir, 'rev-parse', '--git-path', n)));
  const found = [['MERGE_HEAD', 'a merge'], ['CHERRY_PICK_HEAD', 'a cherry-pick'], ['REVERT_HEAD', 'a revert'], ['rebase-merge', 'a rebase'], ['rebase-apply', 'a rebase']].filter(([n]) => has(n)).map(([, w]) => w);
  if (!found.length) return '';
  const hint = found.includes('a rebase') || found.includes('a merge') ? resolutionHint(dir) : 'finish it there';
  return `${dir} has ${[...new Set(found)].join(' and ')} in progress, so nothing was ${action === 'rebase' ? 'rebased' : 'landed'}. Please ${hint} (or --abort), then ${action} again`;
}

// Merge commits on the branch since it left master (an agent merged master into its tree). Rebase drops merges, so landTree first
// squashes the branch to its net diff against the merge base, which is the work without what the merge brought in.
const mergesOnBranch = (dir) => Number(git(dir, 'rev-list', '--merges', '--count', `${git(dir, 'merge-base', 'master', 'HEAD')}..HEAD`));

const ignoredError = (bad) => `refused: would commit ${bad.length} master-ignored file(s) (e.g. ${bad.slice(0, 5).join(', ')}): untrack them before landing`;

// What a landing would take, or why it would refuse; changes nothing (the dry runs call it as is, landTree after restoreGameJson).
export function preflight(dir, skip = []) {
  const p = inProgress(dir);
  if (p) return { error: p };
  const drop = new Set([...copiedUnedited(dir), ...skip]);
  const { tw, other } = changes(dir);
  if (other.length) return { error: `changes outside trainworld/, land them by hand:\n  ${other.join('\n  ')}` };
  const own = tw.filter((f) => !drop.has(f));
  const added = gitRaw(dir, 'diff', '--name-only', '-z', '--diff-filter=A', git(dir, 'merge-base', 'master', 'HEAD')).split('\0').filter((f) => f && f.startsWith('trainworld/') && !drop.has(f));
  const ignored = ignoredByMaster(dir, added);
  if (ignored.length) return { error: ignoredError(ignored) };
  const gameEdits = own.filter((f) => worldGameFiles().has(f));
  if (gameEdits.length) {
    return {
      error: `refused: a landing may not edit world game files directly (master's copies come only from freezes via run_commit.py sync):\n` +
        `  ${gameEdits.join('\n  ')}\n` +
        `Make the change through a pipeline step or a rebuild-queue job (tools/rebuildq.py) that writes the file and freezes.`,
    };
  }
  const blockers = mainBlockers(own, maps);
  if (blockers.length) return { error: blockerMessage(blockers, maps) };
  if (own.length) return { tw: own };
  const ahead = Number(git(dir, 'rev-list', '--count', 'master..HEAD'));
  if (ahead) return { error: `nothing to land: the branch's ${ahead} commit(s) change nothing against master (their work is on master already)` };
  if (tw.length) return { error: `nothing to land: only ${tw.join(', ')} differ, and the landing does not take them (copies from the main tree, or the changelog it moves itself)` };
  return { error: 'nothing to land: the tree has no change against master under trainworld/ (the agent wrote nothing there, or its work was landed already)' };
}

// After the rebase the tree's app/src/wasm (copied at new, or its own agent_cargo.py build) may predate the sim/ it now sits on.
// When the tree's sim/ is master's and the main tree's bindings are built from it, those are the right ones for the typecheck
// (Gemini's point 4, T-4760). A tree with sim/ work keeps its own build.
// T-4908: a tree's own bindings carry a stamp, the git hash of the sim/ they were built from (agent_cargo.py wasm writes it from
// the working tree; the copy below writes master's). A landing whose app/ is typechecked rebuilds them when the stamp is not the
// hash of the sim/ it now sits on, which is the tree's and master's changes together (2026-11-30: t4776 and t4559).
const WASM_STAMP = '.sim-tree';
const treeWasmDir = (dir) => path.join(dir, 'trainworld', 'app', 'src', 'wasm');
const simAt = (cwd, ref) => { try { return git(cwd, 'rev-parse', `${ref}:trainworld/sim`); } catch { return null; } };
// Whether the main tree's bindings are built from ref's sim/: no rebuild owed or under way, and the last good one started from it.
function mainWasmFresh(ref = 'master') {
  if (owing || wasmMarkers().length) return false;
  const built = readStamp();
  if (built) return built.sim === simAt(maps, ref);
  // no stamp yet (no landing rebuild since T-4881): the bindings' newest file against ref's last sim/ commit
  let newest = 0;
  const walk = (d) => { for (const e of fs.readdirSync(d, { withFileTypes: true })) { const p = path.join(d, e.name); if (e.isDirectory()) walk(p); else newest = Math.max(newest, fs.statSync(p).mtimeMs); } };
  try { walk(path.join(maps, 'trainworld', 'app', 'src', 'wasm')); } catch { return false; }
  return newest > Number(git(maps, 'log', '-1', '--format=%ct', ref, '--', 'trainworld/sim')) * 1000;
}
// A landing that takes the main tree's bindings for its typecheck: it changes app/ and its sim/ is master's.
const treeWasmSim = (dir) => { try { return fs.readFileSync(path.join(treeWasmDir(dir), WASM_STAMP), 'utf8').trim(); } catch { return null; } };
const treeWasmFresh = (dir) => treeWasmSim(dir) === simAt(dir, 'HEAD');
// T-5780: tree folder -> when this process's rebuild of its bindings started; a module file written since came from that build,
// and so from the sim/ in the tree's stamp (rebuildWasm takes it instead of building the same sim/ again).
const treeBuilds = new Map();
// agent_cargo.py claims its cores in the ledger like any agent's build, and waits at the cap.
function rebuildTreeWasm(dir) {
  say("the tree's WASM bindings are older than the sim/ it now sits on: rebuilding them (agent_cargo.py wasm)");
  const t0 = Date.now();
  treeBuilds.set(dir, t0);
  try { run(pythonExe(), [path.join(dir, 'trainworld', 'tools', 'agent_cargo.py'), 'wasm'], { cwd: dir, windowsHide: true, live: true }); } catch (e) {
    throw new Error(`the tree's WASM rebuild (agent_cargo.py wasm) failed: ${e.message.split('\n').slice(0, 12).join('\n')}`);
  }
  if (!treeWasmFresh(dir)) throw new Error("the tree's WASM rebuild finished but the bindings carry no stamp for this sim/ (was sim/ edited while it ran?)");
  say(`the tree's WASM rebuilt in ${Math.round((Date.now() - t0) / 1000)} s`);
}
const wantsMainWasm = (files, skipChecks) => !skipChecks && files.some((f) => f.startsWith('trainworld/app/')) && !touchesSim(files);
function refreshWasm(dir, onto = 'master', simOwed = false) {
  if (simAt(dir, 'HEAD') !== simAt(dir, onto)) return 'the tree has sim/ work: its own WASM build is used (rebuilt below when stale)';
  if (simOwed || owing || wasmMarkers().length) return "the main tree's WASM is being rebuilt: the tree keeps its own (rebuilt below when stale)";
  if (!mainWasmFresh(onto)) return "the main tree's WASM is older than master's sim/ (its last rebuild failed, or was made by hand: node trainworld/checks/agent-tree.mjs wasm): the tree keeps its own (rebuilt below when stale)";
  const src = path.join(maps, 'trainworld', 'app', 'src', 'wasm'), dst = path.join(dir, 'trainworld', 'app', 'src', 'wasm');
  fs.rmSync(dst, { recursive: true, force: true });
  fs.cpSync(src, dst, { recursive: true });
  fs.writeFileSync(path.join(dst, WASM_STAMP), `${simAt(dir, 'HEAD')}\n`);
  return "copied the main tree's WASM bindings in (the tree's sim/ is master's)";
}

// Commits dirty work under trainworld/ as WIP and flattens any merge commits on the branch so git rebase keeps all work.
export function commitWipAndFlattenMerges(dir, into = 'master') {
  // The links are untracked junctions; `add trainworld` must not see them as content, nor build output ignored on master.
  withMasterExcludes(dir, (ex) => gitLoud(dir, ...ex, 'add', '--all', '--', 'trainworld'), into);
  let committed = false;
  if (git(dir, 'diff', '--cached', '--name-only')) {
    gitLoud(dir, 'commit', '-q', '-m', 'agent-tree: work in progress');
    committed = true;
  }
  const merges = mergesOnBranch(dir);
  if (merges) {
    gitLoud(dir, 'reset', '-q', '--soft', git(dir, 'merge-base', 'master', 'HEAD'));
    if (git(dir, 'diff', '--cached', '--name-only')) gitLoud(dir, 'commit', '-q', '-m', 'agent-tree: work in progress');
    say(`${merges} merge commit(s) on the branch: squashed its net diff against master before the rebase`);
  }
  return { committed, merges };
}

// T-5137: rebases a tree onto master without touching master or landing anything. Restores unedited game json copies,
// commits dirty trainworld/ work as WIP, flattens any branch merges, and auto-settles safe conflicts.
function rebaseTree(dir, { dry = false } = {}) {
  if (!fs.existsSync(path.join(dir, '.git'))) fail(`no tree ${dir}`);
  { const p = inProgress(dir, 'rebase'); if (p) fail(p); }
  const name = path.basename(dir);
  const masterHead = git(maps, 'rev-parse', 'master');
  const masterShort = masterHead.slice(0, 9);
  const behind = Number(git(dir, 'rev-list', '--count', `HEAD..${masterHead}`));
  const ahead = Number(git(dir, 'rev-list', '--count', `${masterHead}..HEAD`));
  const merges = mergesOnBranch(dir);

  // Uncommitted tracked changes outside trainworld/ would make git rebase refuse after trainworld/ is committed.
  const dirtyOther = [...new Set([
    ...git(dir, 'diff', '--name-only', 'HEAD').split('\n'),
    ...git(dir, 'diff', '--cached', '--name-only').split('\n'),
  ].filter((f) => f && !f.startsWith('trainworld/')))];
  if (dirtyOther.length) {
    fail(`uncommitted changes outside trainworld/ in ${dir}, so nothing was rebased:\n  ${dirtyOther.join('\n  ')}\nCommit or revert them first, then rebase again`);
  }

  if (!behind && !merges) {
    say(`${name} is already up to date with master (${masterShort}): nothing to rebase`);
    return;
  }

  if (dry) {
    const unedited = copiedUnedited(dir);
    const drop = new Set(unedited);
    const dirtyTw = withMasterExcludes(dir, (ex) => [...new Set([
      ...git(dir, 'diff', '--name-only', 'HEAD', '--', 'trainworld').split('\n'),
      ...git(dir, 'diff', '--cached', '--name-only', '--', 'trainworld').split('\n'),
      ...git(dir, ...ex, 'ls-files', '--others', '--exclude-standard', '--', 'trainworld').split('\n'),
    ].filter((f) => f && !drop.has(f)))]);
    const parts = [];
    if (unedited.length) parts.push(`restore ${unedited.length} unedited game json copy/copies`);
    if (dirtyTw.length) parts.push(`commit ${dirtyTw.length} dirty trainworld file(s) as "agent-tree: work in progress"`);
    if (merges) parts.push(`squash ${merges} merge commit(s) to net diff`);
    parts.push(`rebase ${ahead}${dirtyTw.length ? '+1' : ''} commit(s) onto master (${masterShort}, ${behind} behind)`);
    say(`(dry run) rebase ${name}: ${parts.join('; ')}`);
    return;
  }

  restoreGameJson(dir);
  const { committed } = commitWipAndFlattenMerges(dir);
  rebaseOnto(dir, masterHead, { after: '' });
  const nowAhead = Number(git(dir, 'rev-list', '--count', `${masterHead}..HEAD`));
  const head = git(dir, 'log', '-1', '--format=%h %s');
  say(`rebased ${name} onto master (${masterShort}, was ${behind} behind): now ${head} (${nowAhead} commit(s) ahead${committed ? ', dirty work committed as WIP' : ''})`);
}

function stageLanding(dir) {
  if (!fs.existsSync(dir)) fail(`no tree ${dir}`);
  { const p = inProgress(dir); if (p) fail(p); }
  const treeName = path.basename(dir);
  { const busy = busyRefusal(treeName, liveTreeNames(STARTED)); if (busy) fail(`${treeName}: ${busy}`); }
  restoreGameJson(dir);
  const pre = preflight(dir);
  if (pre.error) fail(pre.error);
  commitWipAndFlattenMerges(dir);
  return pre.tw;
}

function testBeforeLock(dir, files, skipChecks, finish) {
  if (skipChecks || !touchesSim(files)) return;
  const name = path.basename(dir);
  tell(`${name}: rebasing onto master before landing.lock`);
  const tw = stageLanding(dir);
  const base = git(maps, 'rev-parse', 'master');
  rebaseOnto(dir, base);
  tell(`${name}: compile check and full Rust tests before landing.lock (${base.slice(0, 9)})`);
  try {
    const [result] = runSteps([rustStep(path.join(dir, 'trainworld'))], dir, tw, base);
    tell(`${name}: ${result}`);
    const held = heldSaves(dir, base, finish);
    if (held) tell(`${name}: ${held.result}`);
  } catch (e) {
    gitLoud(dir, 'reset', '-q', base);
    fail(`${e.message}\nThe tree is rebased onto master now, its work uncommitted again.`);
  }
}

const TRACK_RULES = 'trainworld/docs/track-rules.md';
export function trackRulesNotice(dir, base, tip, finish, main = maps) {
  const read = ref => git(dir, 'ls-tree', '--name-only', ref, '--', TRACK_RULES)
    ? gitRaw(dir, 'show', `${ref}:${TRACK_RULES}`) : '';
  return ruleChanges(read(base), read(tip), main, finish);
}

const LAND_ATTEMPTS = 4;
// Match pipeline/run_commit.py and tools/tasks.py so a brief concurrent index.lock does not abort a landing.
const INDEX_LOCK_ATTEMPTS = 6;
const INDEX_LOCK_WAIT_MS = 2000;

export function ffMerge(root, branch, base, { attempts = INDEX_LOCK_ATTEMPTS, waitMs = INDEX_LOCK_WAIT_MS, sleep = sleepMs, onRetry = say } = {}) {
  for (let attempt = 1; attempt <= attempts; attempt++) {
    const r = spawnSync('git', ['-C', root, 'merge', '-q', '--ff-only', branch], {
      encoding: 'utf8', windowsHide: true, maxBuffer: 1 << 30,
    });
    const out = r.stdout ?? '';
    const err = r.stderr ?? '';
    if (LOG) fs.appendFileSync(LOG, `$ git -C ${root} merge -q --ff-only ${branch}\n${out}${err}`);
    if (!r.error && r.status === 0) {
      if (!LOG) {
        if (out) process.stdout.write(out);
        if (err) process.stderr.write(err);
      }
      return { ok: true };
    }
    if (git(root, 'rev-parse', 'master') !== base) return { ok: false, moved: true };
    const detail = (err || out || r.error?.message || '').trim();
    const locked = !r.error && /index\.lock/.test(detail);
    if (locked && attempt < attempts) {
      onRetry?.(`master merge hit .git/index.lock; waiting ${waitMs} ms (attempt ${attempt} of ${attempts})`);
      sleep(waitMs);
      if (git(root, 'rev-parse', 'master') !== base) return { ok: false, moved: true };
      continue;
    }
    if (!LOG) {
      if (out) process.stdout.write(out);
      if (err) process.stderr.write(err);
    }
    return { ok: false, moved: false, locked, detail };
  }
  return { ok: false, moved: false, locked: true, detail: '' };
}
export function notesOnly(paths) {
  return paths.every(p => p.endsWith('.md') || /^trainworld\/(notes|docs|wiki)\//.test(p));
}
// A net diff can hide a revert, and rename detection can hide a move out of code.
function notesOnlyMove(from, to) {
  return git(maps, 'merge-base', from, to) === from &&
    notesOnly(gitRaw(maps, 'log', '-m', '--format=', '--name-only', '-z', '--no-renames', `${from}..${to}`).split('\0').filter(Boolean));
}
function jobRefusal(files) {
  const r = spawnSync(pythonExe(), ['trainworld/tools/rebuildq.py', 'busy'], {
    cwd: maps, input: files.join('\n'), encoding: 'utf8', windowsHide: true, timeout: 30e3,
  });
  if (!r.error) {
    if (r.status === 0) return null;
    if (r.status === 1 && r.stdout?.trim()) return r.stdout.trim();
  }
  return `rebuildq.py busy check failed (${r.error || r.stderr?.trim() || r.signal || r.status}), refusing to land`;
}

function landTree(dir, branch, message, { coauthors = [], skipChecks = false, mine = [], simOwed = false, gate = null, finish } = {}) {
  const treeName = path.basename(dir);
  // Recheck ownership, blockers and dirty work after the wait, even for a tree tested earlier.
  const tw = stageLanding(dir);
  const mainWasm = wantsMainWasm(tw, skipChecks);
  // Pin the same base for the retry decision, rebase and squash so a racing commit can't be overwritten.
  let previous, checks = 'quick checks skipped (--skip-checks)', held;
  for (let attempt = 0; ;) {
    const refusal = jobRefusal(tw);
    if (refusal) fail(`${treeName}: ${refusal}`);
    const base = git(maps, 'rev-parse', 'master');
    const reuse = previous && notesOnlyMove(previous, base);
    if (!reuse && attempt === LAND_ATTEMPTS) fail(`master kept moving for ${LAND_ATTEMPTS} attempts (now ${base.slice(0, 9)}): the commit waits on the branch, nothing of master was changed; land again`);
    tell(`${treeName}: landing.lock held, rebasing onto ${base.slice(0, 9)}`);
    rebaseOnto(dir, base);
    if (mainWasm && !simOwed && othersRebuilding()) {
      // a landing with sim/ work went in after this one's wait: wait for its rebuild with landing.lock let go, then go again
      releaseLanding();
      waitWasm(path.basename(dir));
      holdLanding(mine);
      continue;
    }
    if (!reuse) attempt++;
    if (previous) say(`master moved from ${previous.slice(0, 9)} to ${base.slice(0, 9)}: ${reuse ? 'only notes or docs, keeping checks' : `attempt ${attempt} of ${LAND_ATTEMPTS}`}`);
    const wasmNote = reuse ? 'unchanged' : refreshWasm(dir, base, simOwed);
    say(`wasm before the checks: ${wasmNote}`);
    let wiki;
    try {
      if (!skipChecks && !reuse) {
        tell(`${treeName}: running landing checks${touchesSim(tw) ? ' (full Rust tests if sim/ has no matching pass)' : ''}`);
        if (tw.some((f) => f.startsWith('trainworld/app/')) && !treeWasmFresh(dir)) rebuildTreeWasm(dir);
        checks = quickChecks(dir, base, gate);
        held = touchesSim(tw) && heldSaves(dir, base, finish);
        if (held) checks += ', ' + held.result;
      }
      wiki = rebuildWiki(dir, base, skipChecks);
    } catch (e) {
      gitLoud(dir, 'reset', '-q', base);
      fail(`${e.message}\nThe tree is rebased onto master now, its work uncommitted again (wasm: ${wasmNote}).`);
    }
    const summary = wiki.note ? `${checks}; ${wiki.note}` : checks;
    say(summary);
    gitLoud(dir, 'reset', '-q', '--soft', base);
    if (wiki.changed.length) gitLoud(dir, 'add', '--all', '--', 'trainworld/wiki/read');
    if (!git(dir, 'diff', '--cached', '--name-only')) fail('nothing to commit after rebuilding wiki/read/ (the tree only had stale wiki/read/ changes)');
    const stagedAdded = gitRaw(dir, 'diff', '--cached', '--name-only', '-z', '--diff-filter=A').split('\0').filter(Boolean);
    const ignored = ignoredByMaster(dir, stagedAdded, base);
    if (ignored.length) { gitLoud(dir, 'reset', '-q', base); fail(ignoredError(ignored)); }
    // one trailer paragraph, so GitHub credits a contributor (--coauthor) beside the agent
    const trailers = [...coauthors.map((c) => `Co-Authored-By: ${c}`), 'Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>'];
    gitLoud(dir, 'commit', '-q', '-m', message, '-m', trailers.join('\n'));
    const landedTw = git(dir, 'diff', '--name-only', base, 'HEAD').split('\n').filter((f) => f.startsWith('trainworld/'));
    { const busy = busyRefusal(treeName, liveTreeNames(STARTED)); if (busy) fail(`${treeName}: ${busy}; the commit waits on the branch, nothing of master was changed`); }
    if (held?.publish) requireLanding();
    const merged = ffMerge(maps, branch, base);
    if (!merged.ok) {
      if (merged.moved) {
        previous = base;
        continue;
      }
      if (merged.locked) {
        fail(`master did not fast-forward to ${branch} (.git/index.lock stayed held after ${INDEX_LOCK_ATTEMPTS} attempts): the commit waits on the branch, nothing of master was changed; land again`);
      }
      // the main tree was clean of these at preflight: they were written while the checks ran
      const blockers = mainBlockers(git(maps, 'diff', '--name-only', `master..${branch}`).split('\n').filter(Boolean), maps);
      if (blockers.length) {
        fail(`master did not fast-forward to ${branch}; the commit waits on the branch: ${blockerMessage(blockers, maps)}: node trainworld/checks/agent-tree.mjs ${LOG ? 'finish' : 'land'} ${treeName} <the same arguments as before>`);
      }
      fail(`master did not fast-forward to ${branch} (git refused for another reason; see the log): the commit waits on the branch; land again`);
    }
    if (landedTw.includes(TRACK_RULES)) {
      try {
        tell(`${treeName}: ${trackRulesNotice(dir, base, 'HEAD', finish)}`);
      } catch (e) {
        tell(`${treeName}: Check row and word counts and compare docs/track-rules.md with the plan manually before reporting to Anita. ${e.message.split('\n')[0]}`);
      }
    }
    say(`master is now ${git(maps, 'log', '-1', '--format=%h %s')}`);
    return { tw: landedTw, checks: summary, simChanged: touchesSim(landedTw), publish: held?.publish };
  }
}

// T-4571, T-4881: a landing holds this file ({pid, since}) from before its final rebase until its commit is on master and its changelog
// items are moved, so a gate (world_run.py freeze_app) never copies app/ mid-merge, and (T-4760: taken only when free) two landings
// never interleave. A queued landing waits for it as long as its holder lives; a dead holder's, or one 45 minutes old, is taken over.
// Gates and rebuildq wait for it on the same terms. A merge window (hold) is the same file with no pid, a tree and an until: other
// trees' landings refuse until that tree lands or the time is up. Gates don't wait for a window: master stands still.
const workDir = path.join(twMaps(), 'trainworld', 'data', 'work');
const landingLock = path.join(workDir, 'landing.lock');
const LOCK_STALE_MIN = 45;
// T-5149: on Windows, process.kill(pid, 0) uses OpenProcess without checking GetExitCodeProcess, so an exited process
// whose handle another process still holds reports alive and stalls locks. Fast-path self and ESRCH/EPERM, then ask
// cores.alive(pid) (OpenProcess + GetExitCodeProcess == STILL_ACTIVE) with windowsHide so no console window flashes.
function pidAlive(pid) {
  const n = Number(pid);
  if (!Number.isInteger(n) || n <= 0) return false;
  if (n === process.pid) return true;
  try {
    process.kill(n, 0);
  } catch (e) {
    return e?.code === 'EPERM';
  }
  if (process.platform !== 'win32') return true;
  const r = spawnSync(
    pythonExe(),
    ['-c', 'import sys; sys.path.insert(0, sys.argv[1]); import cores; print(1 if cores.alive(int(sys.argv[2])) else 0)', maps, String(n)],
    { cwd: maps, encoding: 'utf8', windowsHide: true, timeout: 5000, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } },
  );
  if (!r.error && r.status === 0) {
    const out = (r.stdout ?? '').trim();
    if (out === '1') return true;
    if (out === '0') return false;
  }
  const t = spawnSync('tasklist', ['/FI', `PID eq ${n}`, '/FO', 'CSV', '/NH'], { encoding: 'utf8', windowsHide: true, timeout: 5000 });
  if (!t.error && t.status === 0) return new RegExp(`,"${n}",`).test(t.stdout ?? '');
  return true;
}
function readLock() {
  let raw, st;
  try { raw = fs.readFileSync(landingLock, 'utf8'); st = fs.statSync(landingLock); } catch { return null; }
  let j = null;
  try { j = JSON.parse(raw); } catch { /* being written, or broken */ }
  return { raw, j, age: Date.now() - st.mtimeMs };
}
// The lock's live holder, or null when it is free, a dead or 45-minute-old landing's, or a window past its time.
function liveHolder(l = readLock()) {
  if (!l) return null;
  if (!l.j) return l.age < 10e3 ? { pid: '?', since: 'now' } : null;
  if (l.j.until) return Date.parse(l.j.until) > Date.now() ? l.j : null;
  return l.j.pid && l.age < LOCK_STALE_MIN * 60e3 && pidAlive(l.j.pid) ? l.j : null;
}
const holderText = (h) => (h.until ? `a merge window for ${h.tree} until ${h.until.slice(11, 16)} UTC (${h.why})` : `a landing, pid ${h.pid} since ${h.since}`);
const sleepMs = (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
// Takes landing.lock with body, waiting up to waitMin for another landing; a window refuses at once unless one of mine (tree names) owns it.
function takeLock(body, mine, waitMin, pollMs = 3000) {
  fs.mkdirSync(path.dirname(landingLock), { recursive: true });
  const t0 = Date.now();
  let said = false;
  for (;;) {
    try { fs.writeFileSync(landingLock, body, { flag: 'wx' }); return; } catch (e) { if (e.code !== 'EEXIST') throw e; }
    const l = readLock();
    const h = liveHolder(l);
    if (!h || (h.until && mine.includes(h.tree))) {
      // free to take: a dead owner's, an old one, a window past its time, or this tree's own window (its landing ends it)
      if (l && readLock()?.raw === l.raw) fs.rmSync(landingLock, { force: true });
      continue;
    }
    if (h.until) fail(`landing.lock: ${holderText(h)}, so nothing was landed. Land after it, or end it: node trainworld/checks/agent-tree.mjs release`);
    if (Date.now() - t0 > waitMin * 60e3) fail(`landing.lock: ${holderText(h)}, for over ${waitMin} minutes, so nothing was landed`);
    if (!said) { tell(`waiting for landing.lock: ${holderText(h)}`); said = true; }
    sleepMs(pollMs);
  }
}
let holdingLanding = false, releaseHooked = false;
function requireLanding() {
  if (!holdingLanding || liveHolder()?.pid !== process.pid) throw new Error('Cannot pin held saves without owning landing.lock');
}

// Strict lock-order invariant (T-5375): never acquire landing.lock while holding a wasm-rebuild marker, and never wait
// on wasm-rebuild while holding landing.lock. A multi-tree round that changes sim/ keeps landing.lock held through its
// remaining trees and hands off to wasm-rebuild/<pid>.json via endLanding() right before releasing landing.lock.
function holdLanding(mine, pollMs = 3000) {
  if (owing && !holdingLanding) {
    throw new Error('lock-order violation: cannot acquire landing.lock while holding a wasm-rebuild marker');
  }
  const body = JSON.stringify({ pid: process.pid, since: new Date().toISOString() });
  if (holdingLanding) { fs.writeFileSync(landingLock, body); return; }
  takeLock(body, mine, Infinity, pollMs);
  if (!releaseHooked) { process.on('exit', releaseLanding); releaseHooked = true; }
  holdingLanding = true;
}
function releaseLanding() {
  if (!holdingLanding) return;
  holdingLanding = false;
  try { if (JSON.parse(fs.readFileSync(landingLock, 'utf8')).pid === process.pid) fs.rmSync(landingLock, { force: true }); } catch { /* gone */ }
}
// Handoff from landing.lock to wasm-rebuild/<pid>.json: when sim/ changed, write the marker before dropping
// landing.lock so readers (shared_lock.wait_app, other landings) never see both free while main WASM is stale.
function endLanding(needsWasm = false) {
  if (needsWasm) oweWasm();
  releaseLanding();
  if (!needsWasm || process.env.TW_TEST_ROOT || process.env.TW_NO_BOARD) return;
  const script = path.join(maps, 'trainworld', 'tools', 'snap_wasm.py');
  if (!fs.existsSync(script)) return;
  const env = { ...process.env };
  delete env.TW_CORES;
  delete env.TW_CLAIM_PID;
  const failed = (error) => warn(`WASM prebuild failed: ${error}`);
  try {
    const child = spawn(pythonExe(), [script, 'prebuild'], { cwd: maps, env, stdio: 'ignore', windowsHide: true });
    child.on('error', failed);
    child.on('exit', (code) => { if (code !== 0) failed(`exit ${code}`); });
    child.unref();
  } catch (error) { failed(error); }
}
// Runs one or more trees' landing phase under the strict lock-order invariant (T-5375):
//   1. Never wait on wasm-rebuild while holding landing.lock.
//   2. Never wait on landing.lock while holding a wasm-rebuild marker.
//   3. Once any tree in the round changes sim/, keep landing.lock held across remaining trees and hand off to
//      wasm-rebuild/<pid>.json via endLanding(true) right before releasing landing.lock (zero stale-WASM window).
function runLandingRound(items, { names, pollMs = 3000, prepare, onTree, dry = false }) {
  // Once a sim tree lands we may already hold the lock for every remaining tree.
  for (const item of items) {
    if (prepare?.(item)?.stop) return false;
  }
  if (dry) return false;
  let roundSimChanged = false;
  try {
    for (const item of items) {
      let res;
      try {
        res = onTree(item, {
          simOwed: roundSimChanged,
          acquireLanding: (needsMainWasm, label) => {
            if (!roundSimChanged && needsMainWasm) waitWasm(label, pollMs);
            holdLanding(names, pollMs);
          },
        });
        if (res?.simChanged) roundSimChanged = true;
      } finally {
        if (!roundSimChanged) releaseLanding();
      }
      if (res?.stop) break;
    }
  } finally {
    endLanding(roundSimChanged);
  }
  return roundSimChanged;
}

// Agents' pages in the main tree load its WASM bindings, which a landed Rust change leaves stale
// (three agents hit "set_part is not a function" after T-1543, 2026-10-27). T-5762: those readers need it correct, not fast,
// so it is the light agent profile (minutes, not 10-25); what times or ships the game builds full (tools/snap_wasm.py).
// T-5780: each module is built once per sim/: one this process's landing just built in its tree (agent_cargo.py wasm runs the
// same npm scripts) from the sim/ master now has is copied in, and only the others are built here.
const WASM_MODULES = ['track', 'demand'];
function rebuildWasm() {
  const sim = simAt(maps, 'master');
  const [src, t0] = [...treeBuilds].find(([d]) => sim && treeWasmSim(d) === sim) ?? [];
  const builtThere = (m) => !!src && (fs.statSync(path.join(treeWasmDir(src), m, 'sim_bg.wasm'), { throwIfNoEntry: false })?.mtimeMs ?? 0) >= t0;
  const take = WASM_MODULES.filter(builtThere), build = WASM_MODULES.filter((m) => !builtThere(m));
  for (const m of take) fs.cpSync(path.join(treeWasmDir(src), m), path.join(treeWasmDir(maps), m), { recursive: true, force: true });
  // the corridor file is keyed by the main tree's market rows, so it is made here, as wasm:agent:demand does after its build
  if (take.includes('demand')) run(process.execPath, [path.join(maps, 'trainworld', 'tools', 'corridor_file.mjs')], { cwd: maps, windowsHide: true });
  if (build.length) {
    const script = build.length === WASM_MODULES.length ? 'wasm:agent' : `wasm:agent:${build[0]}`;
    say(`Rust changed: rebuilding the WASM in the main tree, light (npm run ${script})`);
    const cargoBin = path.join(process.env.USERPROFILE ?? '', '.cargo', 'bin');
    run('npm', ['run', script, '--prefix', path.join(maps, 'trainworld', 'app')], {
      live: true,
      shell: true,
      windowsHide: true,
      env: { ...process.env, CARGO_BUILD_JOBS: '3', BINARYEN_CORES: '3', RAYON_NUM_THREADS: '3', PATH: `${cargoBin}${path.delimiter}${process.env.PATH}` },
    });
  }
  return take.length ? `took ${take.join(' and ')} from ${path.basename(src)}'s landing build of this sim/${build.length ? `, rebuilt ${build.join(' and ')}` : ''}` : 'rebuilt';
}

// T-4881, T-5375: the main tree's WASM is rebuilt outside landing.lock, so a landing that needs no WASM never waits for a rebuild.
// A process whose landing (or --and round) changed sim/ owes the rebuild: endLanding(true) writes its marker (wasm-rebuild/<pid>.json)
// right before releasing landing.lock at the end of the landing phase, so from the merge until the WASM is built one of the two is live,
// and no process ever waits on landing.lock while holding a wasm-rebuild marker. The readers of the main tree's WASM
// wait while a marker lives: a world run's gate copy and corridor step and freeze.py build of the main tree (shared_lock.wait_app,
// the same rule in Python), and here a landing whose typecheck takes the main tree's bindings. Markers build oldest first, one at a
// time; built.json holds master's sim/ tree as read before the last good build, so a turn an earlier build already covered is skipped.
const wasmDir = path.join(workDir, 'wasm-rebuild');
const wasmStamp = path.join(wasmDir, 'built.json');
const myMarker = path.join(wasmDir, `${process.pid}.json`);
// The live markers, oldest first: owner alive, refreshed within LOCK_STALE_MIN; one being written (unreadable, under 10 s old) counts.
function wasmMarkers() {
  let names;
  try { names = fs.readdirSync(wasmDir).filter((n) => /^\d+\.json$/.test(n)); } catch { return []; }
  const out = [];
  for (const n of names) {
    const p = path.join(wasmDir, n);
    let age, j = null;
    try { age = Date.now() - fs.statSync(p).mtimeMs; } catch { continue; }
    try { j = JSON.parse(fs.readFileSync(p, 'utf8')); } catch { /* being written */ }
    if (!j) { if (age < 10e3) out.push({ pid: Number(n.slice(0, -5)), t: 0, since: 'now' }); continue; }
    if (!pidAlive(j.pid)) { try { fs.rmSync(p, { force: true }); } catch { /* a reader has it open */ } continue; }
    if (age < LOCK_STALE_MIN * 60e3) out.push(j);
  }
  return out.sort((a, b) => a.t - b.t || a.pid - b.pid);
}
const othersRebuilding = () => wasmMarkers().some((m) => m.pid !== process.pid);
const markerText = (ms) => ms.map((m) => `pid ${m.pid} since ${m.since}`).join(', ');
const readStamp = () => { try { return JSON.parse(fs.readFileSync(wasmStamp, 'utf8')); } catch { return null; } };
const tell = (m) => { console.log(m); if (LOG) fs.appendFileSync(LOG, `${m}\n`); };
let owing = null, dropHooked = false;
function oweWasm() {
  if (owing) return;
  owing = { pid: process.pid, t: Date.now(), since: new Date().toISOString() };
  fs.mkdirSync(wasmDir, { recursive: true });
  fs.writeFileSync(myMarker, JSON.stringify(owing));
  if (!dropHooked) { process.on('exit', dropMarker); dropHooked = true; }
}
function dropMarker() {
  if (!owing) return;
  owing = null;
  // a reader holding it open makes Windows refuse the delete for a moment
  for (let k = 0; k < 20; k++) { try { fs.rmSync(myMarker, { force: true }); return; } catch { sleepMs(100); } }
}
const touchMarker = () => { if (!owing) return; try { const now = new Date(); fs.utimesSync(myMarker, now, now); } catch { /* gone */ } };
// Waits, holding no landing.lock, while another process owes the main tree a rebuild (never for this process's own marker).
function waitWasm(name, pollMs = 3000) {
  releaseLanding();
  let said = false;
  while (othersRebuilding()) {
    if (!said) { tell(`waiting for the main tree's WASM rebuild before landing ${name} (its app/ typecheck takes those bindings): ${markerText(wasmMarkers())}`); said = true; }
    sleepMs(pollMs);
  }
  if (said) tell(`the main tree's WASM is rebuilt: landing ${name}`);
}
// This process's rebuild in its turn, after the markers older than its own; the marker goes whatever happens. Says what was done.
function payWasm(pollMs = 3000, rebuildFn = rebuildWasm) {
  releaseLanding();
  try {
    let said = false;
    for (;;) {
      const ahead = wasmMarkers().filter((m) => m.pid !== process.pid && (m.t < owing.t || (m.t === owing.t && m.pid < process.pid)));
      if (!ahead.length) break;
      if (!said) { tell(`the main tree's WASM: waiting for the rebuild ahead of this one (${markerText(ahead)})`); said = true; }
      touchMarker();
      sleepMs(pollMs);
    }
    touchMarker();
    // read before the build: a later commit's sim/ that the build happens to take in still gets its own turn
    const sim = simAt(maps, 'master');
    if (sim && readStamp()?.sim === sim) return "already built for master's sim/ by the rebuild ahead: skipped";
    const how = rebuildFn() || 'rebuilt';
    if (sim) {
      fs.writeFileSync(`${wasmStamp}.part`, JSON.stringify({ sim, commit: git(maps, 'rev-parse', '--short', 'master'), at: new Date().toISOString() }));
      fs.renameSync(`${wasmStamp}.part`, wasmStamp);
    }
    return how;
  } finally { dropMarker(); }
}

function pythonExe() {
  if (process.env.TW_PYTHON) return process.env.TW_PYTHON;
  const v = path.join(maps, 'venv', 'Scripts', 'python.exe');
  return fs.existsSync(v) ? v : 'python';
}
// The agent leaves the board and its taking marks clear only once its tree is removed and tasks are archived/left (tasks.py release); a failure only warns.
function releaseBoard(name) {
  if (process.env.TW_NO_BOARD) return;
  const r = spawnSync(pythonExe(), [path.join(maps, 'trainworld', 'tools', 'tasks.py'), 'release', name], { cwd: maps, encoding: 'utf8', windowsHide: true });
  const out = `${r.stdout ?? ''}${r.stderr ?? ''}`.trim();
  if (r.status !== 0) warn(`tasks.py release ${name} failed (exit ${r.status}): ${out}`);
  else if (out) { if (LOG) fs.appendFileSync(LOG, `${out}\n`); else console.log(out); }
}
// After a landing: the board is rebuilt in the background, and the shared folders are listed against the watch's last
// listing (watch.py shared, T-5728): the landing ran the tree's tests in the main tree, so a deletion is reported now.
function afterLanding() {
  if (process.env.TW_NO_BOARD) return;
  const board = path.join(maps, 'trainworld', 'board');
  if (!fs.existsSync(path.join(board, 'build.py'))) return;
  try {
    const child = spawn(pythonExe(), [path.join(board, 'build.py')], { cwd: maps, stdio: 'ignore', windowsHide: true });
    child.on('error', () => {});
    child.unref();
  } catch { /* best effort */ }
  const r = spawnSync(pythonExe(), [path.join(board, 'watch.py'), 'shared'], { cwd: maps, encoding: 'utf8', windowsHide: true });
  if (r.stdout?.trim()) console.log(r.stdout.trim());
}
const readJsonText = (text) => { try { return JSON.parse(text); } catch (e) { throw new Error(`${CHANGELOG} is not valid JSON: ${e.message}`); } };

// New items in the tree's next.json (ids the tree's base does not have) and whether anything else in it differs.
function treeChangelog(dir) {
  const file = path.join(dir, CHANGELOG);
  if (!fs.existsSync(file)) return { exists: false, items: [], edited: 0 };
  const base = git(dir, 'merge-base', 'master', 'HEAD');
  let baseText = null;
  try { baseText = execFileSync('git', ['-C', dir, 'show', `${base}:${CHANGELOG}`], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }); } catch { /* not in base */ }
  const mine = fs.readFileSync(file, 'utf8');
  if (baseText !== null && mine.replace(/\r\n/g, '\n') === baseText.replace(/\r\n/g, '\n')) return { exists: true, base, baseText, items: [], edited: 0, differs: false };
  const baseItems = new Map((baseText ? readJsonText(baseText).items ?? [] : []).map((i) => [i.id, JSON.stringify(i)]));
  const all = readJsonText(mine).items ?? [];
  return {
    exists: true, base, baseText, differs: true,
    items: all.filter((i) => !baseItems.has(i.id)),
    edited: all.filter((i) => baseItems.has(i.id) && baseItems.get(i.id) !== JSON.stringify(i)).length,
  };
}
// T-4760 (Gemini): a tree's new items reach the main tree's next.json only once master has its landing. Before the rebase the
// tree's next.json goes back to its base (so it never conflicts or rides along) and the items wait in the tree's git dir; a landing
// that fails leaves them there for the next finish, and the main tree untouched.
const pendingFile = (dir) => path.join(git(dir, 'rev-parse', '--absolute-git-dir'), 'tw-pending-changelog.json');
const readPending = (dir) => { try { return JSON.parse(fs.readFileSync(pendingFile(dir), 'utf8')); } catch { return []; } };
function parkChangelog(dir, cl) {
  const parked = readPending(dir);
  // an item reworded inside the tree moves with its new wording
  const fresh = cl.items.map((i) => ({
    text: itemText(i),
    area: i.area ?? 'other',
    ...(i.fix ? { fix: true } : {}),
    ...(i.task ? { task: i.task } : {}),
    ...(i.by ? { by: i.by } : {}),
    ...(i.note ? { note: i.note } : {}),
    ...(i.group ? { group: true } : {}),
    ...(i.collapsed !== undefined ? { collapsed: Boolean(i.collapsed) } : {}),
    ...(i.parent ? { parent: i.parent } : {}),
  }))
    .filter((i) => !parked.some((p) => sameItem(p, i)));
  if (cl.baseText === null) { fs.rmSync(path.join(dir, CHANGELOG), { force: true }); try { git(dir, 'rm', '-q', '--cached', '--', CHANGELOG); } catch { /* untracked */ } }
  else gitLoud(dir, 'checkout', cl.base, '--', CHANGELOG);
  fs.writeFileSync(pendingFile(dir), JSON.stringify([...parked, ...fresh], null, 2));
}
// The parked items into the main tree's next.json (changelog.py add/group); returns them with the ids the main tree gave, and how many
// were there already.
function moveChangelog(dir) {
  const parked = readPending(dir);
  const mainFile = path.join(maps, CHANGELOG);
  const have = fs.existsSync(mainFile) ? readJsonText(fs.readFileSync(mainFile, 'utf8')).items ?? [] : [];
  const moved = [];
  const ordered = [...parked.filter((p) => p.group), ...parked.filter((p) => !p.group)];
  for (const it of ordered) {
    if (have.some((h) => sameItem(h, it))) continue;
    const a2 = [path.join(maps, 'trainworld', 'tools', 'changelog.py'), it.group ? 'group' : 'add', it.text, '--area', it.area ?? 'other'];
    if (it.fix) a2.push('--fix');
    if (it.group) {
      if (it.collapsed === true) a2.push('--collapsed');
      else if (it.collapsed === false) a2.push('--expanded');
    } else {
      if (it.parent) a2.push('--under', it.parent);
      if (it.task) a2.push('--task', it.task);
    }
    if (it.note) a2.push('--note', it.note);
    if (it.by) a2.push('--by', it.by);
    const out = run(pythonExe(), a2, { cwd: maps });
    moved.push({ ...it, finalId: (/added (?:group )?(c\d+)/.exec(out) ?? [])[1] });   // the id the main tree gave it: the one to quote
    fs.writeFileSync(pendingFile(dir), JSON.stringify(parked.filter((p) => !moved.some((m) => sameItem(m, p))), null, 2));
  }
  fs.rmSync(pendingFile(dir), { force: true });
  return { moved, dup: parked.length - moved.length };
}

// T-4760, T-5761: another open tree that changed one of the landing's files meets a conflict when it lands. Warns, never stops;
// the main tree's copies are preflight's refusal instead.
function overlaps(name, files, dir = path.join(maps, '.tw-trees', name)) {
  const others = owners(maps).filter((o) => o.name !== name && o.name !== MAIN);
  return clashes([...others, { name, dir, changed: files, declared: [] }], maps).filter((c) => c.owners.includes(name)).map(clashLine);
}

// tasks.py left for one --left of finish; dry only checks (the main tree's TASKS.md is the one it reads and edits).
function leftArgs(l, dry) {
  const a = [path.join(maps, 'trainworld', 'tools', 'tasks.py'), 'left', l.id, '--context', l.context];
  if (l.title) a.push('--title', l.title);
  if (l.goal) a.push('--goal', l.goal);
  if (dry) a.push('--dry-run');
  return a;
}

// The agent archived its own task: that counts as done.
function isArchived(t) {
  const file = path.join(maps, 'trainworld', 'ARCHIVE.md');
  return fs.existsSync(file) && new RegExp(`^- ${t} \\[`, 'm').test(fs.readFileSync(file, 'utf8'));
}

// tasks.py done for one --task of finish; tree (the dry run before landing) also reads that tree's notes (T-5839).
function doneArgs(s, t, tree) {
  const a = [path.join(maps, 'trainworld', 'tools', 'tasks.py'), 'done', t, '--outcome', s.outcome];
  if (s.notes) a.push('--notes', s.notes);
  if (s.rest) a.push('--rest', s.rest);
  if (tree) a.push('--tree', tree, '--dry-run');
  else if (s.closeCheck[t]) a.push('--close-check', s.closeCheck[t]);
  return a;
}

// One tree's part of a finish command line; exits 2 on a usage error, before anything is changed.
function parseFinish(args) {
  const [name, ...rest] = args;
  const gate = {};   // GATE_FLAGS' options
  const o = { name, args, pins: [], keep: false, dry: false, coauthor: [], left: [], words: [], gate, closeCheck: {} };
  const bad = (m) => { console.error(m); process.exit(2); };
  for (let i = 0; i < rest.length; i++) {
    const a = rest[i];
    if (a === '--keep-tree') o.keep = true;
    else if (a === '--pin' || a === '--stopped' || a === '--rail-loss') {
      try { o.pins.push(parseApproval(a, rest[i + 1], rest[i + 2], rest[i + 3])); }
      catch (e) { bad(a + ': ' + e.message); }
      i += 3;
    }
    else if (a === '--skip-checks') o.skipChecks = true;
    else if (a === '--dry-run') o.dry = true;
    else if (a === '--into') bad('--into is gone: long-lived branches are retired (DECISIONS 2026-11-29); every tree lands on master');
    else if (a === '--coauthor') {
      if (i + 1 >= rest.length) bad('--coauthor needs "Name <email>"');
      o.coauthor.push(rest[++i]);
    }
    else if (a === '--no-task') o.noTask = true;
    else if (a === '--left') {
      if (i + 2 >= rest.length) bad('--left needs a task id and a context: --left T-3 "<what is done, what is left>"');
      if (rest[i + 2].startsWith('--')) bad(`--left ${rest[i + 1]} needs its context in quotes, got ${rest[i + 2]}`);
      o.left.push({ id: rest[i + 1].trim(), context: rest[i + 2] });
      i += 2;
    }
    else if (a === '--left-title' || a === '--left-goal') {
      if (i + 1 >= rest.length || !o.left.length) bad(`${a} needs a value and follows the --left it belongs to`);
      o.left[o.left.length - 1][a.slice(7)] = rest[++i];
    }
    else if (['--task', '--outcome', '--notes', '--rest', '--log', '--no-close-check', '--goal-ok'].includes(a)) {
      if (i + 1 >= rest.length) bad(`${a} needs a value`);
      o[a.slice(2)] = rest[++i];
    } else if (GATE_FLAGS[a]) {
      if (i + 1 >= rest.length) bad(`${a} needs a value`);
      gate[GATE_FLAGS[a]] = rest[++i];
    } else if (a.startsWith('--')) bad(`unknown option ${a}`);
    else o.words.push(a);
  }
  if (o.pins.length && o.skipChecks) bad('Held save approvals require checks');
  const problem = gateProblem(gate);
  if (problem) bad(`finish ${name}: ${problem}`);
  const { dir } = treeOf(name);
  const busy = busyRefusal(name, liveTreeNames());
  if (busy) bad(`finish ${name}: ${busy}`);
  o.message = o.words.join(' ').trim();
  o.tasks = o.task ? String(o.task).split(',').map((t) => t.trim()).filter(Boolean) : [];
  const who = `finish ${name}:`;
  if (!o.message) bad(`${who} needs a commit sentence`);
  if (o.tasks.length && !o.outcome) bad(`${who} --task needs --outcome "..."`);
  for (const f of ['rest', 'no-close-check', 'goal-ok']) if (o[f] != null && !o.tasks.length) bad(`${who} --${f} goes with --task`);
  if (o.noTask && (o.tasks.length || o.left.length)) bad(`${who} --no-task is for a landing with no task: drop it, or drop --task and --left`);
  if (!o.tasks.length && !o.left.length && !o.noTask) {
    bad(`${who} needs the task's fate: --task T-1 --outcome "..." when it is done, --left T-1 "<what is done, what is left>" when the task stays open (its Context is rewritten), or --no-task for tooling with no task`);
  }
  for (const l of o.left) {
    if (o.tasks.includes(l.id)) bad(`${who} ${l.id} is in both --task and --left`);
    const r = spawnSync(pythonExe(), leftArgs(l, true), { cwd: maps, encoding: 'utf8', windowsHide: true });   // open task, word limits
    if (r.status !== 0) bad(`${who} --left ${l.id} refused: ${`${r.stdout ?? ''}${r.stderr ?? ''}`.trim()}`);
  }
  for (const t of o.tasks) {
    // the tree's notes are the ones landing; main's when the tree has none
    const notes = [dir, maps].map((d) => path.join(d, 'trainworld', 'notes', `${t}.md`)).find((f) => fs.existsSync(f));
    if (!gate.deletes && notes && parseDeletes(fs.readFileSync(notes, 'utf8'))) gate.deletes = notes;
    if (isArchived(t)) continue;
    const r = spawnSync(pythonExe(), doneArgs(o, t, dir), { cwd: maps, encoding: 'utf8', windowsHide: true });   // not-done guard, --rest
    if (r.status !== 0) bad(`${who} --task ${t} refused: ${`${r.stdout ?? ''}${r.stderr ?? ''}`.trim()}`);
    o.closeCheck[t] = null;
  }
  return o;
}

// finish for one tree or a round (--and): every tree's arguments are checked before anything changes; the trees land in turn, each
// under landing.lock until its commit is in, sim/-free ones first (their checks meet the main tree's bindings while those are
// fresh); the WASM is rebuilt once after the last landing, also when a later tree failed; then each landed tree is removed and its
// tasks archived.
async function finishRound(specs) {
  const dry = specs.some((s) => s.dry);
  const names = specs.map((s) => s.name);
  if (new Set(names).size !== names.length) { console.error('a tree is named twice in the round'); process.exit(2); }
  for (const s of specs) {
    s.dir = treeOf(s.name).dir; s.branch = treeOf(s.name).branch;
    if (!fs.existsSync(s.dir)) { console.error(`no tree ${s.dir}`); process.exit(1); }
    const inside = s.keep ? null : cwdInside(s.dir);
    if (inside) { console.error(`finish stopped before changing anything: ${inside}`); process.exit(1); }
    const p = inProgress(s.dir);
    if (p) { console.error(`finish stopped before changing anything: ${p}`); process.exit(1); }
    s.sim = touchesSim(treeFiles(s.dir));
    if (s.pins.length && !s.sim) { console.error('Held save approvals require a sim change'); process.exit(2); }
    s.state = { moved: [], landed: false, removed: false, doneTasks: [], leftDone: [] };
  }
  const order = [...specs.filter((s) => !s.sim), ...specs.filter((s) => s.sim)];
  const logDir = fs.existsSync(path.join(maps, 'artifacts', 'trainworld')) ? path.join(maps, 'artifacts', 'trainworld') : os.tmpdir();
  const stamp = new Date().toISOString().replace(/[-:]/g, '').slice(0, 15);
  const logOpt = specs.find((s) => s.log)?.log;
  LOG = logOpt ? path.resolve(logOpt) : path.join(logDir, `finish-${names.join('+').slice(0, 80)}-${stamp}.log`);
  if (!dry) fs.writeFileSync(LOG, `finish ${names.join(' ')} ${new Date().toISOString()}\n`);
  const tag = dry ? '(dry run) ' : '';
  const line = (s, n, text) => console.log(`[${specs.length > 1 ? `${s.name} ` : ''}${n}/5] ${tag}${text}`);
  let failed = null;
  const stepNames = ['quick checks', 'changelog', 'land', 'wasm', 'remove tree', 'tasks'];
  const failAt = (s, step, e) => { failed = { s, step, e }; };

  // 1-2 per tree: changelog parked, landed, items moved (lock-order and handoff handled by runLandingRound).
  await startCloseChecks(order, maps, pythonExe());
  for (const s of order) {
    let step = 0;
    try {
      const cl = treeChangelog(s.dir);
      const parked = readPending(s.dir).length;
      const fresh = cl.exists && cl.differs ? cl.items.length : 0;
      if (dry) {
        if (!s.skipChecks && s.sim) previewHeldSaves(s.dir);
        console.log(`[${specs.length > 1 ? `${s.name} ` : ''}0] (dry run) ${s.skipChecks ? 'quick checks skipped (--skip-checks)' : quickChecks(s.dir, 'master', s.gate)} (on the tree as it is; the landing runs them again after the rebase)`);
        step = 1;
        line(s, 1, `changelog: ${fresh + parked} item(s) to move to the main tree after the landing${cl.edited ? `, ${cl.edited} edit(s) to existing items discarded` : ''}`);
      } else {
        step = 1;
        if (cl.exists && cl.differs) parkChangelog(s.dir, cl);
        line(s, 1, fresh || parked ? `changelog: ${fresh + parked} item(s) parked, moved to the main tree once master has the landing${cl.edited ? `, ${cl.edited} edit(s) to existing items discarded` : ''}` : 'changelog: tree untouched');
      }
      step = 2;
      const pre = preflight(s.dir, cl.exists && cl.differs ? [CHANGELOG] : []);
      if (pre.error) throw new Error(pre.error);
      for (const w of overlaps(s.name, pre.tw, s.dir)) { console.log(`      WARNING overlap: ${w}; the other tree meets it when it lands`); warn(`overlap: ${w}`); }
      if (!dry) {
        s.mainWasm = wantsMainWasm(pre.tw, s.skipChecks);
        testBeforeLock(s.dir, pre.tw, s.skipChecks, s);
      }
      await joinCloseChecks(s, tell);
      if (dry) {
        const refusal = jobRefusal(pre.tw);
        if (refusal) { console.log(`      WARNING ${refusal}`); warn(refusal); }
        const wikiTrig = wikiTriggers(s.dir, pre.tw);
        const wikiDry = wikiTrig.length ? `; wiki_build.py would rebuild wiki/read/ (touched ${formatWikiTriggers(wikiTrig)})` : '';
        line(s, 2, `land ${s.branch}: ${pre.tw.length} trainworld file(s), ${git(s.dir, 'rev-list', '--count', 'master..HEAD')} branch commit(s) plus any uncommitted work, rebased onto master and squashed into one commit "${s.message}"${s.gate.change ? ` (--change ${s.gate.change})` : ''}${wikiDry}`);
        line(s, 2, `so far ${dayLine(readLedger(ledgerPath(maps)))}`);
      }
    } catch (e) { failAt(s, step, e); break; }
  }
  if (failed) await Promise.all(order.flatMap(s => s.reviews.map(r => r.exited)));
  else runLandingRound(order, {
    names, dry,
    onTree: (s, { simOwed, acquireLanding }) => {
      let step = 2;
      let simChanged = false;
      try {
        acquireLanding(s.mainWasm, s.name);
        const res = landTree(s.dir, s.branch, s.message, { coauthors: s.coauthor, skipChecks: s.skipChecks, mine: names, simOwed, gate: s.gate, finish: s });
        simChanged = res.simChanged;
        const { tw, checks } = res;
        s.state.landed = true;
        if (res.publish) {
          res.publish();
          tell(`${s.name}: updated the held reference on master for approved line changes`);
        }
        line(s, 2, `landed ${s.branch} on master: ${git(maps, 'log', '-1', '--format=%h %s')} (${tw.length} trainworld file(s); ${checks})`);
        try {
          const commit = git(maps, 'rev-parse', '--short', 'master');
          // `tasks` is only what the landing closed: run_history.py ends a task's run count there, and a --left task stays open
          appendLedger(ledgerPath(maps), { t: new Date().toISOString(), tree: s.name, task: s.tasks.join(','), tasks: s.tasks, left: s.left.map((l) => l.id), change: s.gate.change, commit, lines: grossLines(maps, `${commit}~1`, commit) });
          line(s, 2, dayLine(readLedger(ledgerPath(maps))));
        } catch (e) { warn(`the landings ledger was not written: ${e.message.split('\n')[0]}`); }
        step = 1;
        const { moved, dup } = moveChangelog(s.dir);
        s.state.moved = moved;
        if (moved.length || dup) {
          line(s, 1, `changelog: ${moved.length} item(s) moved to the main tree${dup ? `, ${dup} already there` : ''}`);
          for (const it of moved) console.log(`      ${it.finalId ? `${it.finalId} ` : ''}${it.fix ? 'fix ' : ''}${it.area ?? 'other'} ${it.task ?? '-'} ${it.by ?? '-'}: ${it.text}`);
        }
        return { simChanged };
      } catch (e) { failAt(s, step, e); return { simChanged, stop: true }; }
    },
  });

  // 3: one WASM rebuild for the round, after any other process's owed before it (endLanding marked it owed right before releasing landing.lock)
  const wasmTodo = !dry && !!owing;
  let wasmDone = false;
  if (dry) {
    const sims = order.filter((s) => s.sim).map((s) => s.name);
    const s0 = specs[0];
    line(s0, 3, sims.length ? `wasm: sim/ changed (${sims.join(', ')}), the main tree's WASM would be rebuilt once` : 'wasm: sim/ unchanged, no rebuild');
  } else if (wasmTodo) {
    try {
      const how = payWasm();
      wasmDone = true;
      line(specs[0], 3, `wasm: sim/ changed, main tree's WASM ${how}`);
    } catch (e) { if (!failed) failAt(specs[0], 3, e); else warn(`the WASM rebuild failed too: ${e.message.split('\n')[0]}`); }
  } else if (!failed) line(specs[0], 3, 'wasm: sim/ unchanged, no rebuild');

  // 4-5 per landed tree (in a dry run, per tree that passed)
  for (const s of order) {
    if (failed && (failed.s === s || failed.step === 3)) break;
    if (!dry && !s.state.landed) continue;
    let step = 4;
    try {
      if (s.keep) line(s, 4, `tree kept: ${s.dir}`);
      else {
        if (!dry) { removeTree(s.dir, s.branch); s.state.removed = true; }
        line(s, 4, `tree ${dry ? 'would be removed' : 'removed'}: ${s.name}`);
      }
      step = 5;
      if (s.left.length) {
        for (const l of s.left) {
          if (dry) continue;
          run(pythonExe(), leftArgs(l, false), { cwd: maps });
          s.state.leftDone.push(l.id);
        }
        line(s, 5, `tasks left open: ${s.left.map((l) => l.id).join(', ')} ${dry ? 'would get' : 'got'} the new Context`);
      }
      if (!s.tasks.length) line(s, 5, s.noTask ? 'tasks: none (--no-task)' : 'tasks: none to archive');
      else {
        const already = [];
        for (const t of s.tasks) {
          if (dry) continue;
          if (isArchived(t)) { already.push(t); s.state.doneTasks.push(t); continue; }
          run(pythonExe(), doneArgs(s, t, null), { cwd: maps });
          s.state.doneTasks.push(t);
        }
        line(s, 5, `tasks: ${s.tasks.join(', ')} ${dry ? 'would be archived' : 'archived'}${already.length ? ` (${already.join(', ')} already archived)` : ''}`);
      }
      if (!dry) {
        run(pythonExe(), [path.join(maps, 'trainworld', 'tools', 'reports.py'), 'read', '--tree', s.name, '--by', 'agent-tree finish'], { cwd: maps });
        if (!s.keep) releaseBoard(s.name);
      }
    } catch (e) { if (!failed) failAt(s, step, e); break; }
  }
  if (!dry && specs.some((s) => s.state.landed)) afterLanding();
  if (!failed) {
    if (!dry && wasmTodo) maybeWarmSeed();
    if (!dry) console.log(`log: ${LOG}${warned ? ` (${warned} warning(s) in it)` : ''}`);
    else console.log(`dry run: nothing changed${warned ? `; ${warned} warning(s) above` : ''}`);
    return;
  }
  const { s: fs0, step, e } = failed;
  console.error(`FAILED at step ${step}/5 (${stepNames[step]})${specs.length > 1 ? ` for ${fs0.name}` : ''}:\n${e.message}`);
  const todo = [];
  if (wasmTodo && !wasmDone) todo.push('node trainworld/checks/agent-tree.mjs wasm');
  for (const s of specs) {
    const st = s.state;
    const parts = [];
    if (st.landed) parts.push(`landed (${st.moved.length} changelog item(s) moved)`);
    else parts.push('not landed (master unchanged by it)');
    if (readPending(s.dir).length && fs.existsSync(s.dir)) parts.push(`${readPending(s.dir).length} changelog item(s) still parked in its git dir (the next finish moves them)`);
    parts.push(st.removed ? 'tree removed' : 'tree still there');
    if (st.doneTasks.length) parts.push(`tasks archived: ${st.doneTasks.join(', ')}`);
    console.error(`state ${s.name}: ${parts.join('; ')}`);
    if (!st.landed) continue;
    if (!st.removed && !s.keep) todo.push(`node trainworld/checks/agent-tree.mjs remove ${s.name}`);
    for (const l of s.left.filter((l) => !st.leftDone.includes(l.id))) todo.push(`venv\\Scripts\\python.exe trainworld/tools/tasks.py left ${l.id} --context "..."`);
    for (const t of s.tasks.filter((t) => !st.doneTasks.includes(t))) todo.push(`venv\\Scripts\\python.exe trainworld/tools/tasks.py done ${t} --outcome "..." --close-check "${s.closeCheck[t]}"`);
  }
  if (todo.length) console.error(`still to do by hand:\n  ${todo.join('\n  ')}`);
  if (!dry) console.error(`log: ${LOG}`);
  process.exit(1);
}

export { pidAlive, mergeChangelogJson, settleChangelog, rebaseOnto, holdLanding, releaseLanding, endLanding, runLandingRound, oweWasm, waitWasm, payWasm, othersRebuilding, unlinkJunctions, targetUse, parkVerdict };

// Trees to leave alone: Map of lower-cased tree name -> run holding it (tools/ops/live_trees.py, reading run folders).
function liveTreeNames(since = null) {
  const args = [path.join(here, 'trainworld', 'tools', 'ops', 'live_trees.py')];
  if (since != null) args.push('--since', String(since));
  const r = spawnSync(pythonExe(), args,
    { cwd: maps, encoding: 'utf8', windowsHide: true, timeout: 30e3, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } });
  if (r.error || r.status !== 0) return null;
  try {
    const obj = JSON.parse(r.stdout);
    if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;
    return new Map(Object.entries(obj));
  } catch { return null; }
}

// agy's global grants allow every form, so the worker boundary lives here.
export function workerRefusal(env, cmd, name, rest) {
  if (!env.TW_WORKER_RUN) return null;
  const own = path.basename(env.TW_WORKER_TREE || '');
  const allowed = cmd === 'restore' ? rest.length > 0 : ['rebase', 'continue'].includes(cmd) && rest.length === 0;
  return allowed && own && name === own ? null
    : 'agent-tree.mjs: a worker runs only rebase, continue or restore on its own tree';
}

function main() {
const [cmd, name, ...rest] = process.argv.slice(2);
const refused = workerRefusal(process.env, cmd, name, rest);
if (refused) { console.error(refused); process.exit(2); }
pinSelf();

if (cmd === 'restore') {
  restoreFiles(treeOf(name).dir, rest);
} else if (cmd === 'new') {
  const { dir, branch } = treeOf(name);
  if (fs.existsSync(dir)) fail(`${dir} exists already`);
  const from = rest[0] ?? 'master';
  excludeTrees();
  fs.mkdirSync(trees, { recursive: true });
  addWorktree(dir, '-b', branch, dir, from);
  linkTree(dir);
  // Generated WASM bindings, so the app runs before the first `npm run wasm`; a copy, since they differ by branch.
  const wasm = path.join(maps, 'trainworld', 'app', 'src', 'wasm');
  if (fs.existsSync(wasm)) fs.cpSync(wasm, path.join(dir, 'trainworld', 'app', 'src', 'wasm'), { recursive: true });
  if (fs.existsSync(wasm) && !mainWasmFresh()) {
    console.warn(wasmMarkers().length ? "WARNING: the main tree's WASM is being rebuilt after a sim/ landing, so the tree's copy may be part old: run agent_cargo.py wasm in it before a game run"
      : "WARNING: the main tree's WASM is older than master's sim/ (a landing's rebuild failed: node trainworld/checks/agent-tree.mjs wasm), and so is the tree's copy: run agent_cargo.py wasm in it before a game run");
  }
  console.log(`\n${dir}\nbranch ${branch} from ${git(dir, 'rev-parse', '--short', 'HEAD')}`);
  console.log("Sparse checkout: trainworld/ and .claude/ (other folders at the maps root are not in the tree). Rust builds into the tree's own trainworld/sim/target; its first agent_cargo.py run copies the warm cache in (T-4672).");
  const copied = copyGameJson(dir);
  warnGameJson(dir, 'new', copied);
} else if (cmd === 'list') {
  const json = [name, ...rest].includes('--json');
  const out = [];
  for (const n of fs.existsSync(trees) ? fs.readdirSync(trees) : []) {
    const dir = path.join(trees, n);
    if (!fs.existsSync(path.join(dir, '.git'))) continue;
    const { other } = changes(dir);
    out.push({ name: n, head: git(dir, 'rev-parse', '--short', 'HEAD'), ahead: Number(git(dir, 'rev-list', '--count', 'master..HEAD')),
      behind: Number(git(dir, 'rev-list', '--count', 'HEAD..master')), files: treeFiles(dir), outside: other });
  }
  if (json) console.log(JSON.stringify(out, null, 1));
  else if (!out.length) console.log('no trees');
  else for (const t of out) console.log(`${t.name.padEnd(20)} ${t.head}  ${t.ahead} ahead, ${t.behind} behind master, ${t.files.length} trainworld files changed${t.outside.length ? `, ${t.outside.length} outside` : ''}`);
} else if (cmd === 'land') {
  const { dir, branch } = treeOf(name);
  const words = [];
  let dry = false, skipChecks = false;
  for (const a of rest) {
    if (a === '--into') fail('--into is gone: long-lived branches are retired (DECISIONS 2026-11-29); every tree lands on master');
    else if (a === '--dry-run') dry = true;
    else if (a === '--skip-checks') skipChecks = true;
    else words.push(a);
  }
  if (!fs.existsSync(dir)) fail(`no tree ${dir}`);
  if (dry) {
    const pre = preflight(dir);
    if (pre.error) fail(pre.error);
    if (!skipChecks) {
      try {
        if (touchesSim(pre.tw)) previewHeldSaves(dir);
        console.log(`${quickChecks(dir)} (on the tree as it is; the landing runs them again after the rebase)`);
      } catch (e) { fail(e.message); }
    }
    const nm = mergesOnBranch(dir);
    if (nm) console.log(`${nm} merge commit(s) on the branch: the real land squashes its net diff first`);
    for (const w of overlaps(name, pre.tw, dir)) console.log(`WARNING overlap: ${w}`);
    const refusal = jobRefusal(pre.tw);
    if (refusal) console.log(`WARNING ${refusal}`);
    const wikiTrig = wikiTriggers(dir, pre.tw);
    const wikiDry = wikiTrig.length ? `; wiki_build.py would rebuild wiki/read/ (touched ${formatWikiTriggers(wikiTrig)})` : '';
    console.log(`(dry run) land ${branch} onto master: ${pre.tw.length} trainworld file(s), ${git(dir, 'rev-list', '--count', 'master..HEAD')} branch commit(s) plus any uncommitted work${wikiDry}`);
    process.exit(0);
  }
  const message = words.join(' ').trim();
  if (!message) fail('land needs a commit message');
  const pre = preflight(dir);
  if (pre.error) fail(pre.error);
  runLandingRound([name], {
    names: [name],
    prepare: () => testBeforeLock(dir, pre.tw, skipChecks),
    onTree: (_n, { acquireLanding }) => {
      acquireLanding(wantsMainWasm(pre.tw, skipChecks), name);
      const res = landTree(dir, branch, message, { skipChecks, mine: [name] });
      console.log(res.checks);
      return { simChanged: res.simChanged };
    },
  });
  if (owing) {
    try { console.log(`wasm: sim/ changed, main tree's WASM ${payWasm()}`); } catch (e) {
      fail(`the commit is on master, but the main tree's WASM rebuild failed: ${e.message.split('\n')[0]}\nRebuild it with: node trainworld/checks/agent-tree.mjs wasm`);
    }
    maybeWarmSeed();
  }
  afterLanding();
} else if (cmd === 'rebase') {
  const { dir } = treeOf(name);
  let dry = false;
  for (const a of rest) {
    if (a === '--dry-run') dry = true;
    else if (a === '--into') fail('--into is gone: long-lived branches are retired (DECISIONS 2026-11-29); every tree rebases onto master');
    else fail(`unknown option ${a}`);
  }
  rebaseTree(dir, { dry });
} else if (cmd === 'finish') {
  // a round: finish a "..." --task ... --and b "..." --task ...
  const parts = [[]];
  for (const a of [name, ...rest]) { if (a === '--and') parts.push([]); else parts[parts.length - 1].push(a); }
  if (parts.some((p) => !p.length || p[0] === undefined)) { console.error('finish <name> "<sentence>" ... [--and <name2> "<sentence>" ...]'); process.exit(2); }
  return finishRound(parts.map(parseFinish));
} else if (cmd === 'continue') {
  // T-4760: the tool path for what a stopped landing (or the tree's own merge of master) left: agents and the orchestrator never
  // need a git commit or rebase --continue of their own.
  const { dir } = treeOf(name);
  if (!fs.existsSync(path.join(dir, '.git'))) fail(`no tree ${dir}`);
  const merging = fs.existsSync(path.resolve(dir, git(dir, 'rev-parse', '--git-path', 'MERGE_HEAD')));
  if (!rebasing(dir) && !merging) fail(`${dir} has no rebase or merge in progress: nothing to continue`);
  const marked = stageResolved(dir);
  if (marked.length) fail(`conflict markers are left in ${marked.join(', ')} (${dir}): decide the text there, then continue again`);
  if (merging) {
    run('git', ['-C', dir, '-c', 'core.editor=true', 'commit', '--no-edit'], { env: noEditorEnv() });
    console.log(`committed the merge in ${name}: ${git(dir, 'log', '-1', '--format=%h %s')}. A landing squashes it to the tree's net diff`);
  } else {
    continueRebase(dir, null, { after: '' });
    console.log(`the rebase in ${name} is done (${git(dir, 'log', '-1', '--format=%h %s')}): keep working or land with finish`);
  }
} else if (cmd === 'hold') {
  // T-4760 (Fable's point 7): a merge window, so master stands still while a long merge in one tree is resolved
  const { dir } = treeOf(name);
  if (!fs.existsSync(path.join(dir, '.git'))) fail(`no tree ${dir}`);
  const words = [];
  let minutes = 120;
  for (let i = 0; i < rest.length; i++) {
    if (rest[i] === '--minutes') { minutes = Number(rest[++i]); if (!(minutes > 0)) fail('--minutes takes a number'); }
    else words.push(rest[i]);
  }
  const why = words.join(' ').trim();
  if (!why) fail('hold <name> "<why>": say why master should stand still');
  const until = new Date(Date.now() + minutes * 60e3).toISOString();
  takeLock(JSON.stringify({ pid: null, tree: name, why, since: new Date().toISOString(), until }), [], 0);
  console.log(`merge window open for ${name} until ${until.slice(11, 16)} UTC: other trees' landings refuse until ${name} lands (its landing ends the window) or: node trainworld/checks/agent-tree.mjs release`);
} else if (cmd === 'release') {
  const l = readLock();
  if (!l) console.log('landing.lock is free');
  else if (l.j?.until) { fs.rmSync(landingLock, { force: true }); console.log(`ended the merge window for ${l.j.tree}`); }
  else if (liveHolder(l)) fail(`landing.lock is held by ${holderText(liveHolder(l))}; it lets go by itself when that landing ends`);
  else { fs.rmSync(landingLock, { force: true }); console.log('removed a stale landing.lock (its owner had died)'); }
} else if (cmd === 'wasm') {
  // T-4881: after a failed rebuild, or one by hand (npm run wasm leaves built.json behind); queued like a landing's
  oweWasm();
  try { console.log(`the main tree's WASM: ${payWasm()}`); } catch (e) { fail(`the main tree's WASM rebuild failed: ${e.message.split('\n')[0]}`); }
} else if (cmd === 'warm-seed') {
  const localCargo = path.join(here, 'trainworld', 'tools', 'agent_cargo.py');
  const cargoPy = fs.existsSync(localCargo) ? localCargo : path.join(maps, 'trainworld', 'tools', 'agent_cargo.py');
  const pass = [name, ...rest].filter((x) => x !== undefined);
  const r = spawnSync(pythonExe(), [cargoPy, 'warm-seed', ...pass], { cwd: maps, stdio: 'inherit', windowsHide: true });
  process.exit(r.status ?? 1);
} else if (cmd === 'park') {
  parkTrees({ trees, live: liveTreeNames(), lock: liveHolder(), dry: [name, ...rest].includes('--dry-run'), fail });
} else if (cmd === 'remove') {
  const { dir, branch } = treeOf(name);
  const force = rest.includes('--force');
  if (!force) {
    const why = removeRefusal(name, dir);
    if (why) fail(`${name} was not removed: ${why}`);
  }
  removeTree(dir, branch, { force });
  releaseBoard(name);
  console.log(`removed ${name}`);
} else {
  const lines = fs.readFileSync(fileURLToPath(import.meta.url), 'utf8').split('\n');
  console.log(lines.slice(0, lines.findIndex((l) => l.trim() === '//')).join('\n'));
  process.exit(cmd ? 2 : 0);
}
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
