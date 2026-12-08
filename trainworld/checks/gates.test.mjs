// node --test trainworld/checks/gates.test.mjs
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { sourceGates, windowRisks } from './gates.mjs';

test('a process start without windowsHide, or DETACHED_PROCESS, is a window risk; prose and regex exec are not', () => {
  const js = (code) => windowRisks('trainworld/tools/x.mjs', code);
  assert.equal(js("spawn(process.execPath, [join(a, 'b')], { stdio: 'ignore' });"), 1);
  assert.equal(js('execSync(cmd); fork(m);'), 2);
  assert.equal(js("spawnSync('git', [f(x)], { windowsHide: true });"), 0);
  assert.equal(js("/a(b)/.exec(s); // spawn(x)\nconst t = 'exec(y)';"), 0);
  const py = (code) => windowRisks('trainworld/tools/x.py', code);
  assert.equal(py('flags = subprocess.DETACHED_PROCESS'), 1);
  assert.equal(py('"""never DETACHED_PROCESS"""\nf = CREATE_NO_WINDOW  # not DETACHED_PROCESS'), 0);
});

test('the gates refuse what a change adds to docs and process starts, not what master already had', (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'gates-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const put = (rel, text) => {
    const p = path.join(dir, 'trainworld', rel);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, text);
  };
  const git = (...a) => execFileSync('git', ['-C', dir, '-c', 'user.name=t', '-c', 'user.email=t@t', ...a], { windowsHide: true, stdio: 'pipe' });
  const long = `# Spec\n## Old\n${'x\n'.repeat(200)}`;
  put('checks/doc_lint.py', fs.readFileSync(fileURLToPath(new URL('doc_lint.py', import.meta.url)), 'utf8'));
  for (const rel of ['TASKS.md', 'app/src/ui/toolKeys.ts', 'app/src/diagram/view.ts', 'docs/a.md']) put(rel, '');
  put('SPEC.md', long);
  put('tools/x.mjs', 'spawn(a);\n');
  git('init', '-q', '-b', 'master');
  git('add', '.');
  git('commit', '-qm', 'base');
  const gates = (...files) => sourceGates(dir, files.map((f) => `trainworld/${f}`), 'master', null);

  put('SPEC.md', `${long}one more line\n`);
  put('tools/x.mjs', 'spawn(a); // edited\n');
  assert.match(gates('SPEC.md', 'tools/x.mjs'), /no new windows, docs ok/);

  put('docs/a.md', `## New\nUpdate: changed.\n${'y\n'.repeat(160)}`);
  assert.throws(() => gates('docs/a.md'), (e) => /\[update\]/.test(e.message) && /\[long-section\] \d+ lines under "New"/.test(e.message) && !/Old/.test(e.message));
  put('tools/x.mjs', 'spawn(a);\nspawn(b);\n');
  assert.throws(() => gates('tools/x.mjs'), /window[\s\S]*trainworld\/tools\/x\.mjs/);
});
