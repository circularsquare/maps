import { spawnSync } from 'node:child_process';
import { join } from 'node:path';
import { maps } from '../twpaths.mjs';

// The detached process must outlive the board tick or build that started it.
export function startHidden(cmdFile) {
  const cwd = maps();
  const r = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
    '-File', join(cwd, 'trainworld', 'tools', 'country', 'start_hidden.ps1'), cmdFile, '-NoChildren'],
  { encoding: 'utf8', windowsHide: true, cwd });
  if (r.status !== 0) throw r.error ?? new Error(r.stderr);
  return r.stdout.trim();
}
