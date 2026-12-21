// Nightly master checks. "plan" only lists invocations. "due" launches a hidden "run --record".
// run --only a,b --state DIR --no-file skips the smoke canary and keeps results in DIR.
import { execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { HERE, MAPS, REAL_SAVE, startVite, pickFreePort } from './lib.mjs';
import { MACHINE_EXIT, pythonExe } from './cores.mjs';
import { maps, openTask } from './twpaths.mjs';
import { startHidden } from './lib/hidden.mjs';
import { progress, runChild } from './lib/progress.mjs';

const home = join(maps(), 'artifacts/trainworld/standing');
const self = fileURLToPath(import.meta.url);
const tools = join(MAPS, 'trainworld/tools');
const read = path => readFileSync(path, 'utf8');
const json = path => existsSync(path) ? JSON.parse(read(path)) : {};
const commandOutput = (cmd, ...args) => execFileSync(cmd, args, { encoding: 'utf8', cwd: MAPS, windowsHide: true }).trim();
const python = (...args) => commandOutput(pythonExe(), ...args);
const git = (...args) => commandOutput('git', ...args);
const exclude = ':!trainworld/checks/INDEX.md';
const smoke = 'smoke.mjs';
const settings = 'settings-matrix.mjs';
const rollup = 'standing:first-pass';

const EXCEPTIONS = {
  't756-reach.mjs': 'needs a capture or comparison label',
  't988-cloud.mjs': 'needs shonei-server',
  't1832-keep.mjs': 'needs shonei-server',
  't2213_packs_load.py': 'needs an output file and pack baseline',
  't328-cache-check.mjs': 'needs a prepared browser profile',
  't6713-crossover-undo.mjs': 'needs play.mjs with a fresh game',
  't2614-cloud-fail.mjs': 'needs shonei-server',
  't3395-saves.mjs': 'needs shonei-server',
  't3599-replay.mjs': 'needs a recorded replay',
  't4075-on-track.mjs': 'needs saves from Downloads and scratch',
  't2192-ferry-routes.mjs': 'url',
  't2773-pending-dip.mjs': 'save url',
  't2793-figure-dips.mjs': 'save url',
  't3196-download-stall.mjs': 'port',
};

export function invocation(file, src = read(join(HERE, file))) {
  if (EXCEPTIONS[file]) return EXCEPTIONS[file];
  if (file.endsWith('.py')) return 'python';
  if (file.endsWith('.test.mjs')) return 'test';
  if (/\b(startVite|launchGames)\s*\(|\bcreateServer\s*\([^)]*\broot\b/.test(src)) return 'own Vite';
  if (/\bprocess\.env\.BASE\b/.test(src)) return 'BASE';
  if (/localhost:\$\{process\.argv\[2\]|\bport\s*=\s*Number\(process\.argv\[2\]/i.test(src)) return 'port';
  if (/http:\/\/(?:localhost|127\.0\.0\.1):/.test(src) && /process\.argv/.test(src)) return 'url';
  if (!/localhost:|launchChrome|127\.0\.0\.1:/.test(src)) return 'bare';
  return "can't tell how to run it";
}

function plan() {
  const index = JSON.parse(python(join(tools, 'checks_index.py'), '--json'));
  return Object.keys(index).filter(f => index[f].kind === 'check' || f.endsWith('.test.mjs') ||
    [smoke, settings, 'held-saves.mjs'].includes(f)).map(file => ({ file, mode: invocation(file) }));
}

export function outcome(code) {
  return ({ 0: 'ok', [MACHINE_EXIT]: 'could not run', 3: 'not due' })[code] ?? 'failed';
}

export function confirm(first, retry) {
  if (retry === 'failed') return first === 'failed' ? 'FAIL' : 'failed';
  return first === 'failed' && retry === 'ok' ? 'flaky' : retry;
}

function due() {
  if (resolve(MAPS) !== maps() || git('branch', '--show-current') !== 'master') return console.log('outside master');
  const state = json(join(home, 'state.json'));
  if (state.pid) {
    try { process.kill(state.pid, 0); return console.log('already running', state.pid); }
    catch (e) { if (e.code !== 'ESRCH') throw e; }
  }
  if (new Date().getHours() < 1 || Date.now() - Date.parse(state.started) < 86400e3) return console.log('not due');
  if (state.checked && !git('diff', '--name-only', state.checked, 'HEAD', '--',
    'trainworld/app', 'trainworld/sim', 'trainworld/checks', exclude)) return console.log('unchanged');
  mkdirSync(home, { recursive: true });
  const cmd = join(home, 'run.cmd');
  writeFileSync(cmd, '@echo off\r\ncd /d "' + maps() + '"\r\n"' + process.execPath + '" "' + self +
    '" run --record > "' + join(home, 'last.log') + '" 2>&1\r\n');
  console.log('standing started', startHidden(cmd));
}

async function attempt({ file, mode }, url, retry) {
  const args = [join(HERE, file)];
  if (mode === 'test') args.unshift('--test');
  if (mode === 'save url') args.push(REAL_SAVE);
  if (mode.endsWith('url')) args.push(url);
  if (mode === 'port') args.push(new URL(url).port);
  // The first failure wrote its own ledger entry. Only confirmation can bypass the daily guard.
  if (file === settings && retry) args.push('--force');
  const env = mode === 'BASE' ? { ...process.env, BASE: url } : process.env;
  return runChild(file, mode === 'python' ? pythonExe() : process.execPath, args,
    { cwd: MAPS, timeout: 45 * 60e3, env });
}

function fileTask(key, title, context) {
  return python(join(tools, 'recurring.py'), 'file', '--key', key, '--line', 'checks', '--title', title,
    '--context', context, '--goal', 'Each listed check passes on master or is deleted if nothing needs it.').split(/\r?\n/).at(-1);
}

export function fileFailures(results, dir, file = fileTask) {
  const failures = results.filter(r => r.status === 'FAIL');
  if (!failures.length) return [];
  const details = r => r.file + ' failed on ' + r.commit + ', last passed ' + (r.lastPass ?? 'never') +
    '. Log artifacts/trainworld/standing/' + r.log + ' ' + read(join(dir, r.log)).trim().split(/\r?\n/).slice(-3).join(' ');
  if (failures[0].key === rollup) {
    writeFileSync(join(dir, 'first-pass.md'), failures.map(r => '- ' + details(r).slice(0, 1500)).join('\n') + '\n');
    return [file(rollup, 'Repair standing checks from the first nightly pass',
      failures.length + ' confirmed failures on ' + failures[0].commit + '. See artifacts/trainworld/standing/first-pass.md.')];
  }
  return failures.map(r => file(r.key, 'Repair standing check ' + r.file,
    details(r).split(/\s+/).slice(0, 60).join(' ').slice(0, 1500)));
}

export function failureKey(file, first) {
  return first && file !== smoke ? rollup : 'standing:' + file;
}

async function run(opts, jobs) {
  const dir = resolve(opts.state ?? home);
  const record = opts.record && !opts['no-file'];
  if (dir === home && (!opts.record || opts.only || resolve(MAPS) !== maps())) throw Error('Use --state DIR for a local run');
  if (record && (dir !== home || opts.only || git('branch', '--show-current') !== 'master')) throw Error('Only record full runs on master');
  mkdirSync(dir, { recursive: true });
  const path = join(dir, 'state.json');
  const state = json(path);
  const previous = state.results ?? {};
  const first = !Object.keys(previous).some(file => file !== smoke);
  const openRollup = record && openTask(json(join(MAPS, 'trainworld/notes/recurring.json'))[rollup]?.id);
  const commit = git('rev-parse', 'HEAD');
  const dirty = git('status', '--short', '--', 'trainworld/app/src', 'trainworld/sim/src', 'trainworld/checks', exclude);
  const started = new Date().toISOString();
  const logs = started.replace(/[:.]/g, '-');
  mkdirSync(join(dir, logs));
  Object.assign(state, { pid: process.pid, started, commit, dirty, results: { ...previous } });
  const save = () => {
    writeFileSync(path + '.tmp', JSON.stringify(state, null, 2) + '\n');
    renameSync(path + '.tmp', path);
  };
  save();
  const results = state.results;
  const status = progress('standing', { total: jobs.length });
  const store = (file, result) => {
    results[file] = { file, commit, at: new Date().toISOString(), lastPass: previous[file]?.lastPass, ...result };
    appendFileSync(join(dir, 'runs.jsonl'), JSON.stringify(results[file]) + '\n');
    save();
    console.log(file, result.status);
  };
  let vite;
  async function check(job, retry = false) {
    const { file } = job;
    if (!retry) status.step(file);
    while (true) {
      const free = python('cores.py', 'list').match(/\bfree (\d+)/);
      if (!free) throw Error('cannot read free cores');
      if (+free[1] >= 6) break;
      status.note('waiting for six free cores for ' + file);
      await delay(30000);
    }
    const start = Date.now();
    const { code, out } = await attempt(job, vite?.url, retry);
    const log = logs + '/' + file + (retry ? '.retry' : '') + '.log';
    writeFileSync(join(dir, log), out || 'exit ' + code);
    const result = retry ? confirm(results[file].status, outcome(code)) : outcome(code);
    store(file, { status: result, code, log, seconds: (Date.now() - start) / 1000,
      lastPass: result === 'ok' || result === 'flaky' ? commit : previous[file]?.lastPass,
      key: result === 'FAIL' ? failureKey(file, first || (openRollup && previous[file]?.key === rollup)) : undefined });
    return result;
  }
  async function retry(job) {
    if (results[job.file].status === 'could not run') await check(job, true);
    if (results[job.file].status === 'failed') await check(job, true);
  }
  try {
    const canary = !opts.only && jobs.find(j => j.file === smoke);
    if (canary) {
      await check(canary);
      await retry(canary);
    }
    const proceed = !canary || ['ok', 'flaky'].includes(results[smoke].status);
    const rest = proceed ? jobs.filter(j => j !== canary) : [];
    const queue = [];
    for (const job of rest) {
      if (['url', 'save url', 'port', 'BASE', 'own Vite', 'bare', 'python', 'test'].includes(job.mode)) queue.push(job);
      else { status.step(job.file); store(job.file, { status: 'skip', reason: job.mode }); }
    }
    if (queue.some(j => ['url', 'save url', 'port', 'BASE'].includes(j.mode))) {
      // Private servers with strictPort start later, so their defaults can still look free.
      const privateSources = queue.filter(j => j.mode === 'own Vite').map(j => read(join(HERE, j.file)));
      const port = Number(opts.port) || await pickFreePort(p => !privateSources.some(src => src.includes(String(p))));
      vite = await startVite(port);
    }
    queue.sort((a, b) => (previous[b.file]?.seconds ?? 0) - (previous[a.file]?.seconds ?? 0));
    async function lane() { while (queue.length) await check(queue.shift()); }
    await Promise.all([lane(), lane()]);
    for (const job of rest) await retry(job);
    const current = jobs.filter(j => proceed || j === canary).map(j => results[j.file]);
    const failures = current.filter(r => r.status === 'FAIL');
    if (record) {
      const filed = fileFailures(failures.filter(r => first || r.key !== rollup), dir).filter(s => s.startsWith('filed '));
      if (filed.length) python(join(tools, 'inbox.py'), 'send', '--role', 'main', '[standing, automatic] ' + filed.join(', '));
    }
    if (proceed && !opts.only && !current.some(r => r.status === 'could not run')) state.checked = commit;
    if (failures.length) process.exitCode = 1;
  } finally {
    vite?.child.kill();
    delete state.pid;
    save();
    status.done();
  }
  if (opts.record) {
    const { code, out } = await runChild('checks index', pythonExe(), [join(tools, 'checks_index.py'), '--state', dir]);
    console.log(out);
    if (code) throw Error('index failed');
  }
}

if (resolve(process.argv[1]) === self) {
  const { values, positionals: [command] } = parseArgs({ allowPositionals: true, options: {
    only: { type: 'string' }, state: { type: 'string' }, port: { type: 'string' },
    record: { type: 'boolean' }, 'no-file': { type: 'boolean' },
  } });
  if (command === 'due') due();
  else if (command === 'plan') for (const { file, mode } of plan()) console.log(file, mode);
  else if (command === 'run') {
    const jobs = plan();
    const only = values.only?.split(',');
    for (const file of only ?? []) if (!jobs.some(j => j.file === file)) throw Error('Unknown check ' + file);
    await run(values, only ? jobs.filter(j => only.includes(j.file)) : jobs);
  } else throw Error('expected due, plan or run');
}
