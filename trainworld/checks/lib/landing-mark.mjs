import fs from 'node:fs';
import path from 'node:path';
import { ownerAlive } from '../cores.mjs';
import { git } from './tree-files.mjs';
import { masterTests } from './master-tests.mjs';

// A landing can still owe its full Rust run after releasing landing.lock, before the test process exists.
const finishMark = dir => path.join(git(dir, 'rev-parse', '--absolute-git-dir'), 'tw-finish');
export const markFinishing = (dir, failedCommit) =>
  fs.writeFileSync(finishMark(dir), failedCommit ? 'failed ' + failedCommit : String(process.pid));
export function landingHold(dir) {
  let mark, value;
  try {
    mark = finishMark(dir);
    value = fs.readFileSync(mark, 'utf8');
    if (!value.startsWith('failed ')) return ownerAlive(value, fs.statSync(mark).mtimeMs / 1000) !== false ? 'its landing is still running' : null;
  } catch (e) { return e.code === 'ENOENT' ? null : 'cannot check its landing'; }
  try {
    const sim = ref => git(dir, 'rev-parse', ref + ':trainworld/sim');
    if (sim(value.slice(7)) === sim('master') && masterTests().state !== 'green') return 'kept for the failed full Rust tests';
  } catch { return 'cannot check the failed landing'; }
  return null;
}
