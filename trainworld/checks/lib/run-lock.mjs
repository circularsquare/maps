// One run at a time, by a lock file that holds its owner's pid and name. A dead owner's lock is taken over; the file's
// time tells the owner from a later process with the same id.
import { readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { setTimeout as delay } from 'node:timers/promises';
import { ownerAlive } from '../cores.mjs';

const look = (lock) => {
  try {
    const [pid, who] = readFileSync(lock, 'utf8').split('\n');
    return { pid, who, mtime: statSync(lock).mtimeMs };
  } catch (e) { if (e.code === 'ENOENT') return null; throw e; }
};

/** Takes the lock file for this process unless its owner is alive. */
export function takeRun(lock, who = '') {
  const take = () => {
    try { writeFileSync(lock, `${process.pid}\n${who}`, { flag: 'wx' }); return true; }
    catch (e) { if (e.code === 'EEXIST') return false; throw e; }
  };
  if (take()) return true;
  const old = look(lock);
  if (!old || ownerAlive(old.pid, old.mtime / 1000) !== false) return false;
  // Another process may have taken it while Python looked the owner up.
  const now = look(lock);
  if (now?.pid !== old.pid || now.mtime !== old.mtime) return false;
  rmSync(lock, { force: true });
  return take();
}

/** takeRun, waiting up to `minutes` for a live owner and saying so once a minute; the lock goes when this process ends.
 * False when the time is up, after saying who holds it. */
export async function waitRun(lock, who, { minutes = 30, pollMs = 3000, say = console.log } = {}) {
  const start = Date.now();
  let said = -Infinity;
  while (!takeRun(lock, who)) {
    const held = look(lock);
    const holder = held ? `${held.who || 'a run'} (pid ${held.pid}, since ${new Date(held.mtime).toLocaleTimeString('en-GB')})` : 'another run';
    if (Date.now() - start >= minutes * 60e3) { say(`gave up after ${minutes} minutes: ${holder} holds ${lock}`); return false; }
    if (Date.now() - said >= 60e3) { say(`      waiting for ${holder}`); said = Date.now(); }
    await delay(pollMs);
  }
  process.on('exit', () => { if (look(lock)?.pid === String(process.pid)) rmSync(lock, { force: true }); });
  return true;
}
