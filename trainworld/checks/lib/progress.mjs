import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { performance } from 'node:perf_hooks';

export const MARK = 'progress ';

// Sampling a wedged page must never delay the line that tells us it is wedged.
export function progress(what, { total, every = 60, sample } = {}) {
  const start = performance.now();
  let count = 0, last = '', pending = false, stopped = false;
  const note = (label) => {
    if (stopped) return;
    last = label;
    const n = total == null ? '' : ` ${count} of ${total}`;
    console.log(`${MARK}${what}${n} ${last} (${Math.round((performance.now() - start) / 1000)}s)`);
  };
  const timer = setInterval(() => {
    if (!sample || pending) return note(last);
    const value = sample();
    if (!value?.then) return note(value);
    pending = true;
    note('reading status');
    value.then(note, () => {}).finally(() => { pending = false; });
  }, every * 1000).unref();
  return {
    step(label) { count++; note(label); },
    note,
    done() { stopped = true; clearInterval(timer); },
  };
}

// Ordinary output can contain whole bundles. Only markers belong in the parent's live log.
export function runChild(name, cmd, args, { every, ...opts } = {}) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { ...opts, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
    let out = '', last = '';
    const status = progress(name, { every, sample: () => 'still running' + last });
    for (const input of [child.stdout, child.stderr]) {
      createInterface({ input, crlfDelay: Infinity }).on('line', (line) => {
        if (line.startsWith(MARK)) {
          last = ' ' + line.slice(MARK.length);
          status.note(last.trimStart());
        } else out += line + '\n';
      });
    }
    child.on('error', reject);
    child.on('close', (code) => { status.done(); resolve({ code, out }); });
  });
}
