// T-5149: fast Node unit tests for agent-tree.mjs Windows pidAlive() and changelog/next.json conflict auto-settle.
// Never touches live data/work/ locks or live branches (git rebase tests run in an isolated os.tmpdir() repo).
// Run: node trainworld/checks/t5149-locks-settle.mjs

import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { pidAlive, mergeChangelogJson, rebaseOnto } from './agent-tree.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const MAPS = path.dirname(path.resolve(HERE, execFileSync('git', ['-C', HERE, 'rev-parse', '--git-common-dir'], { encoding: 'utf8' }).trim()));
const PYTHON = fs.existsSync(path.join(MAPS, 'venv', 'Scripts', 'python.exe')) ? path.join(MAPS, 'venv', 'Scripts', 'python.exe') : 'python';

let passed = 0;
function test(name, fn) {
  fn();
  passed++;
  console.log(`ok  ${name}`);
}
async function testAsync(name, fn) {
  await fn();
  passed++;
  console.log(`ok  ${name}`);
}

const mkItem = (id, text, extra = {}) => ({
  id, text, edited: null, hidden: false, task: 'T-999', by: 'test', at: '2026-12-01T00:00:00Z', rev: 1, area: 'other', fix: false, ...extra,
});
const mkDoc = (items, extra = {}) => `${JSON.stringify({ release: 'next', line: '', items, ...extra }, null, 2)}\n`;

// --- 1. pidAlive ---
test('pidAlive rejects invalid PIDs and recognizes self/parent/dead', () => {
  for (const bad of [0, -1, null, undefined, 'abc', NaN, 1.5]) {
    assert.equal(pidAlive(bad), false, `expected false for ${String(bad)}`);
  }
  assert.equal(pidAlive(process.pid), true, 'self must be alive');
  assert.equal(pidAlive(String(process.pid)), true, 'numeric string self must be alive');
  if (process.ppid > 0) assert.equal(pidAlive(process.ppid), true, 'parent must be alive');
  assert.equal(pidAlive(99999999), false, 'bogus high PID must be dead');
});

await testAsync('pidAlive returns false for an exited Windows process whose handle is still open', async () => {
  if (process.platform !== 'win32') return;
  // Spawn a Python holder that starts a short-lived child, waits for it to exit, keeps its Win32 handle open,
  // prints the exited child PID, and waits for stdin EOF before closing the handle.
  const script = [
    'import subprocess, sys, ctypes',
    'from ctypes import wintypes',
    'p = subprocess.Popen([sys.executable, "-c", "pass"], creationflags=subprocess.CREATE_NO_WINDOW)',
    'h = ctypes.WinDLL("kernel32").OpenProcess(0x1000, False, p.pid)',
    'p.wait()',
    'print(p.pid, flush=True)',
    'sys.stdin.read()',
    'if h: ctypes.WinDLL("kernel32").CloseHandle(h)',
  ].join('\n');
  const holder = spawn(PYTHON, ['-c', script], { stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
  try {
    const pidText = await new Promise((resolve, reject) => {
      let buf = '';
      holder.stdout.on('data', (d) => {
        buf += d.toString('utf8');
        if (buf.includes('\n')) resolve(buf.trim());
      });
      holder.on('error', reject);
      holder.on('exit', (code) => reject(new Error(`holder exited early (${code}): ${buf}`)));
    });
    const zombiePid = Number(pidText);
    assert.ok(Number.isInteger(zombiePid) && zombiePid > 0, `bad zombiePid: ${pidText}`);
    let killThrew = false;
    try { process.kill(zombiePid, 0); } catch { killThrew = true; }
    // Even if process.kill(zombiePid, 0) falsely succeeds (the Windows zombie-handle bug), pidAlive must return false.
    assert.equal(pidAlive(zombiePid), false, `pidAlive(${zombiePid}) must be false (process.kill threw=${killThrew})`);
  } finally {
    holder.stdin.end();
    await new Promise((r) => holder.on('exit', r));
  }
});

// --- 2. mergeChangelogJson ---
test('mergeChangelogJson UU concurrent additions: master order kept, branch addition prepended', () => {
  const c1 = mkItem('c001', 'base item', { task: 'T-1' });
  const c2 = mkItem('c002', 'master item', { task: 'T-2' });
  const b1 = mkItem('my-tree-1', 'branch item', { task: 'T-3' });
  const res = mergeChangelogJson(mkDoc([c1]), mkDoc([c2, c1], { line: 'update v0.4' }), mkDoc([b1, c1]));
  assert.ok(res && !res.deleted);
  assert.equal(res.added, 1);
  assert.equal(res.dropped, 0);
  const data = JSON.parse(res.text);
  assert.equal(data.line, 'update v0.4');
  assert.deepEqual(data.items.map((i) => i.id), ['my-tree-1', 'c002', 'c001']);
});

test('mergeChangelogJson parkChangelog 2-commit revert drops untouched branch item', () => {
  const c1 = mkItem('c001', 'base item', { task: 'T-1' });
  const c2 = mkItem('c002', 'master item', { task: 'T-2' });
  const b1 = mkItem('my-tree-1', 'branch item', { task: 'T-3' });
  // Commit 1 replayed onto master produced [b1, c2, c1]; Commit 2 reverts [b1, c1] -> [c1]
  const res = mergeChangelogJson(mkDoc([b1, c1]), mkDoc([b1, c2, c1]), mkDoc([c1]));
  assert.ok(res && !res.deleted);
  assert.equal(res.added, 0);
  assert.equal(res.dropped, 1);
  const data = JSON.parse(res.text);
  assert.deepEqual(data.items.map((i) => i.id), ['c002', 'c001']);
});

test('mergeChangelogJson skips semantic duplicate already on master (including reworded)', () => {
  const c1 = mkItem('c001', 'base item', { task: 'T-1' });
  const c2 = mkItem('c002', 'branch item reworded', { task: 'T-3' });
  const b1 = mkItem('my-tree-1', 'branch item', { reworded: 'branch item reworded', task: 'T-3' });
  const res = mergeChangelogJson(mkDoc([c1]), mkDoc([c2, c1]), mkDoc([b1, c1]));
  assert.ok(res && !res.deleted);
  assert.equal(res.added, 0);
  assert.deepEqual(JSON.parse(res.text).items.map((i) => i.id), ['c002', 'c001']);
});

test('mergeChangelogJson preserves branch edit when master left item untouched, master wins on both-edited', () => {
  const c1 = mkItem('c001', 'orig', { task: 'T-1' });
  const c1Branch = mkItem('c001', 'orig', { reworded: 'branch reword', rev: 2, task: 'T-1' });
  const c1Master = mkItem('c001', 'orig', { edited: 'anita edit', rev: 2, task: 'T-1' });
  const r1 = mergeChangelogJson(mkDoc([c1]), mkDoc([c1]), mkDoc([c1Branch]));
  assert.equal(JSON.parse(r1.text).items[0].reworded, 'branch reword');
  const r2 = mergeChangelogJson(mkDoc([c1]), mkDoc([c1Master]), mkDoc([c1Branch]));
  assert.equal(JSON.parse(r2.text).items[0].edited, 'anita edit');
});

test('mergeChangelogJson AA (no base) merges distinct items and refuses same-id collision', () => {
  const c1 = mkItem('c001', 'master item', { task: 'T-1' });
  const b1 = mkItem('my-tree-1', 'branch item', { task: 'T-2' });
  const r1 = mergeChangelogJson(null, mkDoc([c1]), mkDoc([b1]));
  assert.ok(r1 && !r1.deleted);
  assert.deepEqual(JSON.parse(r1.text).items.map((i) => i.id), ['my-tree-1', 'c001']);
  const c1Diff = mkItem('c001', 'different text', { task: 'T-9' });
  assert.equal(mergeChangelogJson(null, mkDoc([c1]), mkDoc([c1Diff])), null);
});

test('mergeChangelogJson DU (master deleted next.json after publish)', () => {
  const c1 = mkItem('c001', 'old published', { task: 'T-1' });
  const b1 = mkItem('my-tree-1', 'new branch item', { task: 'T-2' });
  const rWithNew = mergeChangelogJson(mkDoc([c1]), null, mkDoc([b1, c1]));
  assert.ok(rWithNew && !rWithNew.deleted);
  assert.deepEqual(JSON.parse(rWithNew.text).items.map((i) => i.id), ['my-tree-1']);
  const rNoNew = mergeChangelogJson(mkDoc([c1]), null, mkDoc([c1]));
  assert.deepEqual(rNoNew, { deleted: true, text: null, added: 0, dropped: 0 });
});

test('mergeChangelogJson returns null on malformed JSON', () => {
  assert.equal(mergeChangelogJson('{bad', mkDoc([]), mkDoc([])), null);
  assert.equal(mergeChangelogJson(mkDoc([]), '[]', mkDoc([])), null);
});

// --- 3. Real git rebase in an isolated tmpdir ---
test('rebaseOnto auto-settles next.json UU conflict, parkChangelog revert, and empty duplicate skip', () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'tw-t5149-'));
  const g = (...args) => execFileSync('git', ['-C', tmp, ...args], { encoding: 'utf8', windowsHide: true }).trim();
  const writeCl = (items) => {
    const p = path.join(tmp, 'trainworld', 'changelog', 'next.json');
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, mkDoc(items));
  };
  try {
    g('init', '-b', 'master');
    g('config', 'user.name', 'Test');
    g('config', 'user.email', 'test@example.com');
    const c1 = mkItem('c001', 'base item', { task: 'T-1' });
    const c2 = mkItem('c002', 'master item', { task: 'T-2' });
    const b1 = mkItem('feat-1', 'feature item', { task: 'T-3' });
    writeCl([c1]);
    fs.writeFileSync(path.join(tmp, 'trainworld', 'a.txt'), 'v1\n');
    g('add', '-A');
    g('commit', '-m', 'base');

    // Branch adds feat-1 + code change, then a second commit reverts next.json (like parkChangelog)
    g('checkout', '-b', 'feat');
    writeCl([b1, c1]);
    fs.writeFileSync(path.join(tmp, 'trainworld', 'a.txt'), 'v2\n');
    g('add', '-A');
    g('commit', '-m', 'wip with changelog');
    writeCl([c1]);
    g('add', '-A');
    g('commit', '-m', 'parked changelog revert');

    // Master advances with c2 (guaranteed UU conflict on next.json)
    g('checkout', 'master');
    writeCl([c2, c1]);
    g('add', '-A');
    g('commit', '-m', 'master adds c2');

    // Rebase feat onto master
    g('checkout', 'feat');
    rebaseOnto(tmp, 'master');
    const finalCl = JSON.parse(fs.readFileSync(path.join(tmp, 'trainworld', 'changelog', 'next.json'), 'utf8'));
    assert.deepEqual(finalCl.items.map((i) => i.id), ['c002', 'c001']);
    assert.equal(fs.readFileSync(path.join(tmp, 'trainworld', 'a.txt'), 'utf8').trim(), 'v2');

    // Also test a commit that ONLY adds a duplicate of c2 -> settles to empty and skips cleanly
    g('checkout', '-b', 'dup', 'master~1');
    writeCl([mkItem('dup-1', 'master item', { task: 'T-2' }), c1]);
    g('add', '-A');
    g('commit', '-m', 'dup changelog only');
    rebaseOnto(tmp, 'master');
    const dupCl = JSON.parse(fs.readFileSync(path.join(tmp, 'trainworld', 'changelog', 'next.json'), 'utf8'));
    assert.deepEqual(dupCl.items.map((i) => i.id), ['c002', 'c001']);
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

// agent-tree.mjs keeps landing.lock and wasm-rebuild/ in <maps root>/trainworld/data/work; a child given TW_TEST_ROOT
// (checks/twpaths.mjs) takes a temp folder for the maps root, and tmp below is its work folder.
const makeWork = (prefix) => {
  const work = path.join(fs.mkdtempSync(path.join(os.tmpdir(), prefix)), 'trainworld', 'data', 'work');
  fs.mkdirSync(work, { recursive: true });
  return work;
};
const rootOf = (work) => path.resolve(work, '..', '..', '..');

// --- 4. waitWasm never holds landing.lock while waiting on wasm-rebuild markers (T-5269) ---
await testAsync('waitWasm releases landing.lock before waiting on a live wasm-rebuild marker', async () => {
  const tmp = makeWork('tw-t5269-');
  const wasmDir = path.join(tmp, 'wasm-rebuild');
  const lockFile = path.join(tmp, 'landing.lock');
  fs.mkdirSync(wasmDir, { recursive: true });
  const holder = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 30000)'], { stdio: 'ignore', windowsHide: true });
  const marker = path.join(wasmDir, `${holder.pid}.json`);
  try {
    fs.writeFileSync(marker, JSON.stringify({ pid: holder.pid, t: Date.now(), since: new Date().toISOString() }));
    const agentTreeUrl = pathToFileURL(path.join(HERE, 'agent-tree.mjs')).href;
    const childCode = [
      `import fs from 'node:fs';`,
      `import assert from 'node:assert/strict';`,
      `import { holdLanding, waitWasm } from ${JSON.stringify(agentTreeUrl)};`,
      `holdLanding(['tree-a']);`,
      `assert.equal(fs.existsSync(${JSON.stringify(lockFile)}), true, 'landing.lock must exist after holdLanding');`,
      `waitWasm('tree-b', 50);`,
      `console.log('WAIT_DONE');`,
    ].join('\n');
    const child = spawn(process.execPath, ['--input-type=module', '-e', childCode], {
      cwd: MAPS,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, TW_TEST_ROOT: rootOf(tmp) },
    });
    let out = '', err = '';
    child.stdout.on('data', (d) => { out += d.toString('utf8'); });
    child.stderr.on('data', (d) => { err += d.toString('utf8'); });
    const deadline = Date.now() + 10000;
    while (!out.includes('waiting for the main tree') && Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 25));
    }
    assert.ok(out.includes('waiting for the main tree'), `expected waitWasm to start waiting; stdout=${out} stderr=${err}`);
    assert.equal(fs.existsSync(lockFile), false, 'landing.lock must be released while waitWasm waits on wasm-rebuild marker');
    fs.rmSync(marker, { force: true });
    const code = await new Promise((resolve) => child.on('exit', resolve));
    assert.equal(code, 0, `child exited ${code}: stdout=${out} stderr=${err}`);
    assert.ok(out.includes('WAIT_DONE'), `expected WAIT_DONE; stdout=${out}`);
  } finally {
    try { holder.kill(); } catch { /* exited */ }
    fs.rmSync(rootOf(tmp), { recursive: true, force: true });
  }
});

// --- 5. Strict lock-order & --and handoff invariant (T-5375) ---
await testAsync('holdLanding refuses to acquire landing.lock while holding a wasm-rebuild marker', async () => {
  const tmp = makeWork('tw-t5375-guard-');
  const agentTreeUrl = pathToFileURL(path.join(HERE, 'agent-tree.mjs')).href;
  const code = [
    `import assert from 'node:assert/strict';`,
    `import { holdLanding, endLanding, payWasm } from ${JSON.stringify(agentTreeUrl)};`,
    `holdLanding(['tree-1'], 25);`,
    `endLanding(true);`,
    `assert.throws(() => holdLanding(['tree-2'], 25), /lock-order violation/);`,
    `payWasm(25, () => {});`,
    `console.log('GUARD_OK');`,
  ].join('\n');
  try {
    const child = spawn(process.execPath, ['--input-type=module', '-e', code], {
      cwd: MAPS,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, TW_TEST_ROOT: rootOf(tmp) },
    });
    let out = '', err = '';
    child.stdout.on('data', (d) => { out += d.toString('utf8'); });
    child.stderr.on('data', (d) => { err += d.toString('utf8'); });
    const exitCode = await new Promise((resolve) => child.on('exit', resolve));
    assert.equal(exitCode, 0, `guard child exited ${exitCode}: stdout=${out} stderr=${err}`);
    assert.ok(out.includes('GUARD_OK'), `expected GUARD_OK; stdout=${out}`);
  } finally {
    fs.rmSync(rootOf(tmp), { recursive: true, force: true });
  }
});

await testAsync('runLandingRound keeps landing.lock across sim trees, defers wasm-rebuild until handoff, and handles later-tree failure', async () => {
  const tmp = makeWork('tw-t5375-handoff-');
  const lockFile = path.join(tmp, 'landing.lock');
  const wasmDir = path.join(tmp, 'wasm-rebuild');
  const agentTreeUrl = pathToFileURL(path.join(HERE, 'agent-tree.mjs')).href;
  const code = [
    `import fs from 'node:fs';`,
    `import path from 'node:path';`,
    `import assert from 'node:assert/strict';`,
    `import { runLandingRound, payWasm } from ${JSON.stringify(agentTreeUrl)};`,
    `const lockFile = ${JSON.stringify(lockFile)};`,
    `const myMarker = path.join(${JSON.stringify(wasmDir)}, process.pid + '.json');`,
    // Case A: [app1, sim1, sim2] — app1 releases landing.lock, sim1 keeps it through sim2 without writing marker early
    `const events = [];`,
    `const simChangedA = runLandingRound(['app1', 'sim1', 'sim2'], {`,
    `  names: ['app1', 'sim1', 'sim2'], pollMs: 25,`,
    `  onTree: (name, { simOwed, acquireLanding }) => {`,
    `    if (name === 'sim1') assert.equal(fs.existsSync(lockFile), false, 'lock released after non-sim app1');`,
    `    if (name === 'sim2') {`,
    `      assert.equal(simOwed, true, 'simOwed must be true on tree after sim1');`,
    `      assert.equal(fs.existsSync(lockFile), true, 'landing.lock must stay held across sim1 -> sim2');`,
    `      assert.equal(fs.existsSync(myMarker), false, 'wasm-rebuild marker must not exist before sim2 finishes');`,
    `    }`,
    `    acquireLanding(name === 'app1', name);`,
    `    assert.equal(fs.existsSync(lockFile), true, 'landing.lock must be held during ' + name);`,
    `    events.push(name);`,
    `    return { simChanged: name.startsWith('sim') };`,
    `  },`,
    `});`,
    `assert.equal(simChangedA, true);`,
    `assert.deepEqual(events, ['app1', 'sim1', 'sim2']);`,
    `assert.equal(fs.existsSync(lockFile), false, 'landing.lock released after round');`,
    `assert.equal(fs.existsSync(myMarker), true, 'wasm-rebuild marker written at round handoff');`,
    `payWasm(25, () => {});`,
    `assert.equal(fs.existsSync(myMarker), false, 'wasm-rebuild marker dropped after payWasm');`,
    // Case B: [sim1, sim2-fails] — handoff still writes marker and releases landing.lock when sim2 stops
    `const simChangedB = runLandingRound(['sim1', 'sim2-fails'], {`,
    `  names: ['sim1', 'sim2-fails'], pollMs: 25,`,
    `  onTree: (name, { acquireLanding }) => {`,
    `    acquireLanding(false, name);`,
    `    if (name === 'sim2-fails') return { stop: true };`,
    `    return { simChanged: true };`,
    `  },`,
    `});`,
    `assert.equal(simChangedB, true);`,
    `assert.equal(fs.existsSync(lockFile), false, 'landing.lock released even when sim2 failed');`,
    `assert.equal(fs.existsSync(myMarker), true, 'wasm-rebuild marker still written after sim1 when sim2 failed');`,
    `payWasm(25, () => {});`,
    `console.log('HANDOFF_OK');`,
  ].join('\n');
  try {
    const child = spawn(process.execPath, ['--input-type=module', '-e', code], {
      cwd: MAPS,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, TW_TEST_ROOT: rootOf(tmp) },
    });
    let out = '', err = '';
    child.stdout.on('data', (d) => { out += d.toString('utf8'); });
    child.stderr.on('data', (d) => { err += d.toString('utf8'); });
    const exitCode = await new Promise((resolve) => child.on('exit', resolve));
    assert.equal(exitCode, 0, `handoff child exited ${exitCode}: stdout=${out} stderr=${err}`);
    assert.ok(out.includes('HANDOFF_OK'), `expected HANDOFF_OK; stdout=${out}`);
  } finally {
    fs.rmSync(rootOf(tmp), { recursive: true, force: true });
  }
});

// Concurrent multi-process property test: simulate whole class of --and + concurrent finish shapes
// (app-only, sim-only, two concurrent --and rounds, failing second tree, and an adversarial peer that
// waits on wasm-rebuild while holding landing.lock) and verify zero deadlock + clean lock teardown.
await testAsync('concurrent --and + second finish shapes never deadlock across lock-order matrix', async () => {
  const agentTreeUrl = pathToFileURL(path.join(HERE, 'agent-tree.mjs')).href;
  const runWorker = (tmp, spec) => {
    const workerCode = [
      `import fs from 'node:fs';`,
      `import path from 'node:path';`,
      `import { runLandingRound, holdLanding, releaseLanding, waitWasm, payWasm, othersRebuilding } from ${JSON.stringify(agentTreeUrl)};`,
      `const sleep = (ms) => Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);`,
      `const spec = ${JSON.stringify(spec)};`,
      `if (spec.startDelayMs) sleep(spec.startDelayMs);`,
      `if (spec.adversarial) {`,
      `  holdLanding(spec.names, 25);`,
      `  // Misbehaving/older peer: waits on wasm-rebuild while holding landing.lock`,
      `  while (othersRebuilding()) sleep(25);`,
      `  releaseLanding();`,
      `  console.log('DONE:' + spec.id);`,
      `  process.exit(0);`,
      `}`,
      `const simChanged = runLandingRound(spec.trees, {`,
      `  names: spec.names, pollMs: 25,`,
      `  onTree: (t, { simOwed, acquireLanding }) => {`,
      `    acquireLanding(t.wantsMainWasm, t.name);`,
      `    // Mirror landTree's post-acquire re-check for app-only trees`,
      `    while (t.wantsMainWasm && !simOwed && othersRebuilding()) {`,
      `      releaseLanding();`,
      `      waitWasm(t.name, 25);`,
      `      holdLanding(spec.names, 25);`,
      `    }`,
      `    if (t.workMs) sleep(t.workMs);`,
      `    if (t.fail) return { stop: true };`,
      `    return { simChanged: Boolean(t.sim) };`,
      `  },`,
      `});`,
      `if (simChanged) payWasm(25, () => sleep(spec.wasmMs ?? 120));`,
      `console.log('DONE:' + spec.id);`,
    ].join('\n');
    const child = spawn(process.execPath, ['--input-type=module', '-e', workerCode], {
      cwd: MAPS,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
      env: { ...process.env, TW_TEST_ROOT: rootOf(tmp) },
    });
    let out = '', err = '';
    child.stdout.on('data', (d) => { out += d.toString('utf8'); });
    child.stderr.on('data', (d) => { err += d.toString('utf8'); });
    return {
      id: spec.id,
      child,
      done: new Promise((resolve) => child.on('exit', (code) => resolve({ id: spec.id, code, out, err }))),
    };
  };

  const shapes = [
    {
      name: 'reported AB-BA: --and [sim1, sim2] + concurrent app-only finish',
      workers: [
        { id: 'A', names: ['sim1', 'sim2'], trees: [{ name: 'sim1', sim: true, workMs: 80 }, { name: 'sim2', sim: true, workMs: 120 }], wasmMs: 150 },
        { id: 'B', names: ['appB'], startDelayMs: 40, trees: [{ name: 'appB', wantsMainWasm: true, workMs: 40 }] },
      ],
    },
    {
      name: '--and [sim1, sim2] + concurrent sim-only finish (FIFO payWasm)',
      workers: [
        { id: 'A', names: ['sim1', 'sim2'], trees: [{ name: 'sim1', sim: true, workMs: 80 }, { name: 'sim2', sim: true, workMs: 100 }], wasmMs: 120 },
        { id: 'B', names: ['simB'], startDelayMs: 40, trees: [{ name: 'simB', sim: true, workMs: 60 }], wasmMs: 80 },
      ],
    },
    {
      name: 'two concurrent --and rounds: [app1, sim1, sim2] + [simB1, simB2]',
      workers: [
        { id: 'A', names: ['app1', 'sim1', 'sim2'], trees: [{ name: 'app1', wantsMainWasm: true, workMs: 40 }, { name: 'sim1', sim: true, workMs: 60 }, { name: 'sim2', sim: true, workMs: 60 }], wasmMs: 100 },
        { id: 'B', names: ['simB1', 'simB2'], startDelayMs: 20, trees: [{ name: 'simB1', sim: true, workMs: 60 }, { name: 'simB2', sim: true, workMs: 60 }], wasmMs: 100 },
      ],
    },
    {
      name: '--and [sim1, sim2-fails] + concurrent app-only finish',
      workers: [
        { id: 'A', names: ['sim1', 'sim2'], trees: [{ name: 'sim1', sim: true, workMs: 80 }, { name: 'sim2', sim: true, workMs: 60, fail: true }], wasmMs: 120 },
        { id: 'B', names: ['appB'], startDelayMs: 40, trees: [{ name: 'appB', wantsMainWasm: true, workMs: 40 }] },
      ],
    },
    {
      name: '--and [sim1, sim2] + adversarial peer holding landing.lock while waiting on wasm-rebuild',
      workers: [
        { id: 'A', names: ['sim1', 'sim2'], trees: [{ name: 'sim1', sim: true, workMs: 80 }, { name: 'sim2', sim: true, workMs: 100 }], wasmMs: 150 },
        { id: 'B', names: ['adv'], startDelayMs: 40, adversarial: true },
      ],
    },
  ];

  for (const shape of shapes) {
    const tmp = makeWork('tw-t5375-shape-');
    const procs = shape.workers.map((w) => runWorker(tmp, w));
    try {
      const timeoutMs = 15000;
      const results = await Promise.race([
        Promise.all(procs.map((p) => p.done)),
        new Promise((_, reject) => setTimeout(() => reject(new Error(`DEADLOCK / timeout (${timeoutMs} ms) in shape: ${shape.name}`)), timeoutMs)),
      ]);
      for (const r of results) {
        assert.equal(r.code, 0, `${shape.name} worker ${r.id} exited ${r.code}: stdout=${r.out} stderr=${r.err}`);
        assert.ok(r.out.includes(`DONE:${r.id}`), `${shape.name} worker ${r.id} missing DONE marker: stdout=${r.out}`);
      }
      assert.equal(fs.existsSync(path.join(tmp, 'landing.lock')), false, `${shape.name}: landing.lock must be cleaned up`);
      const wasmDir = path.join(tmp, 'wasm-rebuild');
      const leftoverMarkers = fs.existsSync(wasmDir) ? fs.readdirSync(wasmDir).filter((n) => /^\d+\.json$/.test(n)) : [];
      assert.deepEqual(leftoverMarkers, [], `${shape.name}: wasm-rebuild markers must be cleaned up`);
    } finally {
      for (const p of procs) { try { p.child.kill(); } catch { /* exited */ } }
      fs.rmSync(rootOf(tmp), { recursive: true, force: true });
    }
  }
});

console.log(`ALL ${passed} TESTS PASSED`);
