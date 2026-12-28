import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

export const PLAY_DIR = join(tmpdir(), 'tw-play');

// A sandbox can deny even the signal-zero probe. Only ESRCH establishes absence.
function probe(pid) {
  try { process.kill(pid, 0); return 'running'; }
  catch (e) { return e.code === 'ESRCH' ? 'gone' : 'unknown'; }
}
export const alive = (pid) => probe(pid) !== 'gone';

function commandLine(pid) {
  const [command, ...args] = process.platform === 'win32'
    ? ['powershell', '-NoProfile', '-NonInteractive', '-Command', `(Get-CimInstance Win32_Process -Filter "ProcessId=${Number(pid)}" -ErrorAction Stop).CommandLine`]
    : ['ps', '-ww', '-p', String(pid), '-o', 'args='];
  return spawnSync(command, args, { encoding: 'utf8', windowsHide: true });
}

export function gameProcess(pid, lookup = commandLine) {
  const status = probe(pid);
  if (status !== 'running') return status;
  const r = lookup(pid);
  if (r.error || r.status !== 0 || !r.stdout?.trim()) return 'unknown';
  // A crash or reboot can leave a file behind after another program gets the PID.
  return /play\.mjs"?\s+serve\b/.test(r.stdout) ? 'game' : 'gone';
}

export function playStates(dir, lookup) {
  const statePath = (port) => join(dir, `${port}.json`);
  function readState(port) {
    try {
      const s = JSON.parse(readFileSync(statePath(port), 'utf8'));
      return s.port === Number(port) && Number.isInteger(s.pid) && s.pid > 0 ? s : null;
    } catch { return null; }
  }
  function removeState(s) {
    // The port can reopen while a process lookup or stop is in flight.
    if (readState(s.port)?.pid === s.pid) rmSync(statePath(s.port), { force: true });
  }
  function game(port) {
    const s = readState(port);
    if (!s) return null;
    const owner = gameProcess(s.pid, lookup);
    if (owner !== 'gone') return { ...s, owner };
    removeState(s);
    return null;
  }
  function games() {
    return (existsSync(dir) ? readdirSync(dir) : [])
      .filter((f) => /^\d+\.json$/.test(f)).map((f) => game(f.slice(0, -5))).filter(Boolean);
  }
  return { statePath, readState, removeState, game, games };
}
