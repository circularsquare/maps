// Nightly master checks: the ones in NIGHTLY, in an agent tree named `standing` that nobody edits, so every process of a
// run reads one commit. "plan" lists them. "due" (hourly, from the board) makes the tree and launches a hidden "run --record".
// run --only a,b --state DIR --no-file runs some of them on this tree and keeps results in DIR.
// Any other check is run directly with node.
import { execFileSync } from 'node:child_process';
import { once } from 'node:events';
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { HERE, MAPS, startVite, pickFreePort } from './lib.mjs';
import { liveHolder, mainWasmFresh } from './agent-tree.mjs';
import { MACHINE_EXIT, ownerAlive, pythonExe } from './cores.mjs';
import { maps } from './twpaths.mjs';
import { startHidden } from './lib/hidden.mjs';
import { masterTests } from './lib/master-tests.mjs';
import { playerSave } from './lib/player-saves.mjs';
import { progress, runChild } from './lib/progress.mjs';

const home = join(maps(), 'artifacts/trainworld/standing');
const tree = join(maps(), '.tw-trees/standing');
const self = fileURLToPath(import.meta.url);
const tools = join(MAPS, 'trainworld/tools');
const read = path => readFileSync(path, 'utf8');
const json = path => existsSync(path) ? JSON.parse(read(path)) : {};
const commandOutput = (cmd, ...args) => execFileSync(cmd, args, { encoding: 'utf8', cwd: MAPS, windowsHide: true }).trim();
const python = (...args) => commandOutput(pythonExe(), ...args);
const git = (...args) => commandOutput('git', ...args);
const smoke = 'smoke.mjs';
const HOUR = 3600e3, LANES = 2, LANE_CORES = 3, CHECK_MINUTES = 15, RUN_MINUTES = 90;

// file -> its arguments. URL and PORT are the run's shared Vite, SAVE the typical player's save. A check without them starts
// its own server or needs none.
export const NIGHTLY = {
  'smoke.mjs': '',
  'settings-matrix.mjs': '',
  'app-tests.mjs': '',
  // saves
  't1826-saves.mjs': 'URL',
  't1053-load-check.mjs': '',
  't3302-player-saves.mjs': 'URL',
  't3734-two-tabs.mjs': 'URL',
  't3734-load-gap.mjs': 'URL nightly',
  't3734-stops-out.mjs': 'URL',
  't7482-beta-merge.mjs': 'URL',
  // crash and download recovery
  't1007-panic.mjs': 'URL',
  't1174-panic-recover.mjs': 'URL',
  't2704-worker-retry.mjs': 'URL',
  't3196-download-stall.mjs': 'PORT',
  // money and figures in the browser
  't3303-fare-spike.mjs': 'URL',
  't3303-local-fares.mjs': 'URL',
  't4055-stale-final.mjs': 'URL',
  't2793-figure-dips.mjs': 'SAVE URL lodEdit',
  't1270-terrain.mjs': 'URL',
  // figures without a browser
  't1148-market-rule.mjs': '',
  't3239-hsr-market-route.mjs': '',
  't1177-cross-everyday.mjs': '',
  't301-worker-check.mjs': '',
  't325-bare-check.mjs': '',
  't409-worker-check.mjs': '',
  't1862-noise-keep.mjs': '',
  't3925-restart-solve.mjs': '',
  't3903-view-fields.mjs': '',
  't4117-coarse-goals.mjs': '',
  't3373-plan.mjs': '',
  't3373-sums.mjs': '',
  't5382-aux-invariants.mjs': '',
  't5453-split-balance.mjs': '',
  't5453-standin.mjs': '',
  't5906-ridden.test.mjs': '',
  // map, edits and the tutorial
  't4153-net.mjs': '',
  't4170-one-path.mjs': 'URL',
  't4214-waiting-clicks.mjs': 'URL',
  't4509-zoom-edits.mjs': 'URL',
  't3556-play.mjs': 'URL',
  't671-station-snap-check.mjs': '',
  't2192-ferry-routes.mjs': 'URL',
  't2123-tutorial.mjs': 'URL',
  // the tools that land work
  'gates.test.mjs': '',
  'landings.test.mjs': '',
  'remove.test.mjs': '',
  't5149-locks-settle.mjs': '',
  't5411-line-limit.mjs': '',
  'l10n-write.test.mjs': '',
  'progress.test.mjs': '',
  'ledger-changes.test.mjs': '',
  'held-saves.test.mjs': '',
  'landing-checks.test.mjs': '',
  'track-rules.test.mjs': '',
  'tree-links.test.mjs': '',
  'standing.test.mjs': '',
  'deletes.test.mjs': '',
  'park.test.mjs': '',
  'play-invariants.test.mjs': '',
  'linecounts-board.test.mjs': '',
  'wasm-count.test.mjs': '',
};
const shared = file => /\b(URL|PORT)\b/.test(NIGHTLY[file]);

export function outcome(code) {
  return ({ 0: 'ok', [MACHINE_EXIT]: 'could not run' })[code] ?? 'failed';
}

export function confirm(first, retry) {
  if (retry === 'failed') return first === 'failed' ? 'FAIL' : 'failed';
  return first === 'failed' && retry === 'ok' ? 'flaky' : retry;
}

/** Takes the run's lock file for this process unless its owner is alive. The file's time tells the owner from a later
 * process with the same id. Same order as agent-tree.mjs takeLock, which waits and holds landings' own fields. */
export function takeRun(lock) {
  const take = () => {
    try { writeFileSync(lock, String(process.pid), { flag: 'wx' }); return true; }
    catch (e) { if (e.code === 'EEXIST') return false; throw e; }
  };
  const look = () => {
    try { return { pid: read(lock), mtime: statSync(lock).mtimeMs }; }
    catch (e) { if (e.code === 'ENOENT') return null; throw e; }
  };
  if (take()) return true;
  const old = look();
  if (!old || ownerAlive(old.pid, old.mtime / 1000) !== false) return false;
  // Another process may have taken it while Python looked the owner up.
  const now = look();
  if (now?.pid !== old.pid || now.mtime !== old.mtime) return false;
  rmSync(lock, { force: true });
  return take();
}

function due() {
  if (resolve(MAPS) !== maps() || git('branch', '--show-current') !== 'master') return console.log('outside master');
  const state = json(join(home, 'state.json'));
  const hour = new Date().getHours();
  if (hour < 1 || hour > 4 || Date.now() - Date.parse(state.started) < 20 * HOUR) return console.log('not due');
  const commit = git('rev-parse', 'HEAD');
  if (state.checked && !git('diff', '--name-only', state.checked, commit, '--',
    'trainworld/app', 'trainworld/sim', 'trainworld/checks')) return console.log('unchanged');
  if (masterTests().state !== 'green') return console.log("waiting for master's sim/ to pass the full Rust tests");
  // The new tree copies the main tree's WASM and game json. A merge window has no pid: master stands still in it.
  if (liveHolder()?.pid || !mainWasmFresh()) return console.log("waiting for a landing or the main tree's WASM");
  mkdirSync(home, { recursive: true });
  const lock = join(home, 'run.lock');
  if (!takeRun(lock)) return console.log('already running');
  const log = '"' + join(home, 'last.log') + '" 2>&1';
  const node = (...args) => [process.execPath, ...args].map(a => '"' + a + '"').join(' ');
  const agentTree = (...args) => node(join(HERE, 'agent-tree.mjs'), ...args);
  const remove = agentTree('remove', 'standing', '--force');
  const cmd = join(home, 'run.cmd');
  writeFileSync(cmd, ['@echo off', 'cd /d "' + maps() + '"',
    remove + ' > ' + log,
    agentTree('new', 'standing', commit) + ' >> ' + log + ' && ' +
      node(join(tree, 'trainworld/checks/standing.mjs'), 'run', '--record') + ' >> ' + log,
    remove + ' >> ' + log,
    'del "' + lock + '"', ''].join('\r\n'));
  const started = startHidden(cmd);
  const pid = /^pid (\d+) rc 0$/m.exec(started)?.[1];
  if (!pid) throw Error('run.cmd did not start: ' + started);
  // run.cmd owns the lock until the tree is removed.
  writeFileSync(lock, pid);
  console.log('standing started', started);
}

function fileTask(key, title, context) {
  return python(join(tools, 'recurring.py'), 'file', '--key', key, '--line', 'checks', '--title', title,
    '--context', context, '--goal', 'The check passes on master or is deleted if nothing needs it.').split(/\r?\n/).at(-1);
}

export function fileFailures(results, dir, file = fileTask) {
  return results.filter(r => r.status === 'FAIL').map(r => file('standing:' + r.file, 'Repair standing check ' + r.file,
    (r.file + ' failed on ' + r.commit + ', last passed ' + (r.lastPass ?? 'never') + '. Log artifacts/trainworld/standing/' + r.log +
      ' ' + read(join(dir, r.log)).trim().split(/\r?\n/).slice(-3).join(' ')).split(/\s+/).slice(0, 60).join(' ').slice(0, 1500)));
}

async function run(opts) {
  const files = opts.only?.split(',') ?? Object.keys(NIGHTLY);
  for (const file of files) if (!(file in NIGHTLY)) throw Error(file + ' is not in the nightly list: run it with node');
  const dir = resolve(opts.state ?? home);
  if (opts.record && (dir !== home || opts.only || relative(tree, MAPS))) throw Error('Only record full runs, from the standing tree');
  if (!opts.record && dir === home) throw Error('Use --state DIR for a local run');
  mkdirSync(dir, { recursive: true });
  const path = join(dir, 'state.json');
  const { started: before, checked, results: old = {} } = json(path);
  const previous = Object.fromEntries(Object.entries(old).filter(([file]) => file in NIGHTLY));
  const commit = git('rev-parse', 'HEAD');
  const results = { ...previous };
  const state = { started: before, checked, commit, results };
  const save = () => {
    writeFileSync(path + '.tmp', JSON.stringify(state, null, 2) + '\n');
    renameSync(path + '.tmp', path);
  };
  let vite, status;
  try {
    if (opts.record) {
      // One claim for the whole run, dropped with this process. A cap under six grants fewer, which the lanes can't use.
      const { out } = await runChild('cores', pythonExe(), ['cores.py', 'claim', String(LANES * LANE_CORES), 'standing',
        '--pid', String(process.pid), '--timeout', '1800', 'nightly checks'], { cwd: MAPS });
      console.log(out.trim());
      if (!out.split('\n').includes(String(LANES * LANE_CORES))) { process.exitCode = MACHINE_EXIT; return; }
    }
    const env = opts.record ? { ...process.env, TW_CORES: String(LANE_CORES) } : process.env;
    state.started = new Date().toISOString();
    save();
    const deadline = Date.now() + RUN_MINUTES * 60e3;
    const logs = state.started.replace(/[:.]/g, '-');
    mkdirSync(join(dir, logs));
    status = progress('standing', { total: files.length });

    async function attempt(file, first) {
      const start = Date.now();
      const result = { file, commit, at: new Date().toISOString(), lastPass: previous[file]?.lastPass, status: 'not run' };
      if (start < deadline) {
        const values = { SAVE: playerSave('typical'), URL: vite?.url, PORT: vite && new URL(vite.url).port };
        const args = [join(HERE, file), ...NIGHTLY[file].split(' ').filter(Boolean).map(a => values[a] ?? a)];
        if (file.endsWith('.test.mjs')) args.unshift('--test');
        const { code, out } = await runChild(file, process.execPath, args,
          { cwd: MAPS, env, timeout: Math.min(CHECK_MINUTES * 60e3, deadline - start) });
        result.log = logs + '/' + file + (first ? '.retry' : '') + '.log';
        writeFileSync(join(dir, result.log), out || 'exit ' + code);
        result.code = code;
        result.seconds = (Date.now() - start) / 1000;
        // A check the run's own limit cut short says nothing about the game.
        if (code !== null || Date.now() < deadline) result.status = first ? confirm(first, outcome(code)) : outcome(code);
        if (['ok', 'flaky'].includes(result.status)) result.lastPass = commit;
      }
      results[file] = result;
      appendFileSync(join(dir, 'runs.jsonl'), JSON.stringify(result) + '\n');
      save();
      console.log(file, result.status);
      return result.status;
    }
    async function check(file) {
      status.step(file);
      let result = await attempt(file);
      for (const again of ['could not run', 'failed']) if (result === again) result = await attempt(file, result);
      return result;
    }

    const proceed = opts.only || ['ok', 'flaky'].includes(await check(smoke));
    const queue = proceed ? files.filter(file => opts.only || file !== smoke) : [];
    if (queue.some(shared)) {
      // Private servers with strictPort start later, so their defaults can still look free.
      const privateSources = queue.filter(file => !shared(file)).map(file => read(join(HERE, file)));
      const port = Number(opts.port) || await pickFreePort(p => !privateSources.some(src => src.includes(String(p))));
      vite = await startVite(port);
    }
    queue.sort((a, b) => (previous[b]?.seconds ?? 0) - (previous[a]?.seconds ?? 0));
    async function lane() { while (queue.length) await check(queue.shift()); }
    await Promise.all(Array.from({ length: LANES }, lane));

    const current = (proceed ? files : [smoke]).map(file => results[file]);
    const count = status => current.filter(r => r.status === status).length;
    if (opts.record && !opts['no-file']) {
      const news = fileFailures(current, dir).filter(s => s.startsWith('filed '));
      if (count('not run')) news.push(count('not run') + ' checks not run: the run reached ' + RUN_MINUTES + ' minutes');
      if (news.length) python(join(tools, 'inbox.py'), 'send', '--role', 'main', '[standing, automatic] ' + news.join(', '));
    }
    if (proceed && !opts.only && !count('could not run') && !count('not run')) state.checked = commit;
    if (count('FAIL')) process.exitCode = 1;
  } finally {
    save();
    status?.done();
    if (vite && vite.child.exitCode === null) {
      // The tree can't be removed while Vite still runs in it.
      const gone = once(vite.child, 'exit');
      vite.child.kill();
      await Promise.race([gone, delay(10000, null, { ref: false })]);
    }
  }
}

if (resolve(process.argv[1]) === self) {
  const { values, positionals: [command] } = parseArgs({ allowPositionals: true, options: {
    only: { type: 'string' }, state: { type: 'string' }, port: { type: 'string' },
    record: { type: 'boolean' }, 'no-file': { type: 'boolean' },
  } });
  if (command === 'due') due();
  else if (command === 'plan') for (const [file, args] of Object.entries(NIGHTLY)) console.log(file, args);
  else if (command === 'run') await run(values);
  else throw Error('expected due, plan or run');
}
