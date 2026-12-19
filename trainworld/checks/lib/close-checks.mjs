import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { progress } from './progress.mjs';

function launch(s, task, maps, python, folder) {
  const stem = path.join(folder, `close-${s.name}-${task}-result`);
  const result = stem + '.json', log = stem + '.log';
  const args = [path.join(maps, 'trainworld', 'tools', 'close_check.py'), task, '--tree', s.dir, '--result', result];
  for (const key of ['notes', 'rest', 'goal-ok']) if (s[key] != null) args.push('--' + key, s[key]);
  if (s['no-close-check']) args.push('--skip', s['no-close-check']);
  fs.rmSync(result, { force: true });
  const fd = fs.openSync(log, 'w');
  try {
    const child = spawn(python, args, { cwd: maps, windowsHide: true, stdio: ['ignore', fd, fd] });
    const exited = new Promise(resolve => {
      child.once('error', error => resolve(error.message));
      child.once('close', code => resolve(`exit ${code}`));
    });
    const read = () => fs.existsSync(result) ? JSON.parse(fs.readFileSync(result, 'utf8')) : {};
    return { task, log, read, exited };
  } finally { fs.closeSync(fd); }
}

export async function startCloseChecks(specs, maps, python) {
  const folder = path.join(maps, 'artifacts', 'trainworld', 'gemini');
  fs.mkdirSync(folder, { recursive: true });
  for (const s of specs) {
    s.reviews = Object.keys(s.closeCheck).map(task => launch(s, task, maps, python, folder));
  }
  // Parking the changelog or rebasing before the brief exists would change the reviewer's diff.
  await Promise.all(specs.flatMap(s => s.reviews.map(async ({ read, exited }) => {
    for (;;) {
      const data = read();
      if (data.state === 'asking' || 'code' in data || await Promise.race([exited, delay(100)])) return;
    }
  })));
}

export async function joinCloseChecks(s, tell) {
  for (const { task, log, read, exited } of s.reviews) {
    const status = progress(`close check ${task}`);
    const exit = await exited;
    status.done();
    const { code, message } = read();
    if (code !== 0 || !message) {
      throw new Error(`finish ${s.name}: --task ${task} refused: ${message || `no close check result (${exit}, see ${log})`}`);
    }
    s.closeCheck[task] = message;
    if (s['goal-ok']) s.message += `\n\n${task}: ${message}`;
    tell(`${task}: ${message}`);
  }
}
