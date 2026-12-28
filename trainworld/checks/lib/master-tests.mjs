import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { pythonExe } from '../cores.mjs';
import { touchesSim } from '../landing-checks.mjs';
import { maps } from '../twpaths.mjs';
import { git } from './tree-files.mjs';

// T-7780, a trial until 2026-12-27: a sim/ landing runs the full Rust tests once it is on master. false puts them back before it.
export const RUST_AFTER = true;

/** {state: green, red, untested or unknown, why} for master's sim/ (tools/master_tests.py owns the rule). */
export function masterTests() {
  const r = spawnSync(pythonExe(), [path.join(maps(), 'trainworld/tools/master_tests.py')], { cwd: maps(), encoding: 'utf8', windowsHide: true });
  try { return JSON.parse(r.stdout); }
  catch { return { state: 'unknown', why: `master_tests.py failed: ${r.error?.message || r.stderr}` }; }
}

/** Why a landing of these files waits while master is red or its record can't be read, or null. */
export function redRefusal({ fixesMaster }, files) {
  if (!RUST_AFTER || !touchesSim(files)) return null;
  const { state, why } = masterTests();
  if (state === 'green' || state === 'untested' || (state === 'red' && fixesMaster)) return null;
  return `${why}, so no other sim/ change lands${state === 'red' ? '. Land the fix alone, with finish --fixes-master' : ''}`;
}

/** The full tests of the sim/ that `commit` put on master, run in the tree it came from. Says how it went; throws on a failure. */
export function testMaster(dir, commit, { run, tell }) {
  const [landed, now, tree] = [[maps(), commit], [maps(), 'master'], [dir, 'HEAD']].map(([at, ref]) => git(at, 'rev-parse', `${ref}:trainworld/sim`));
  if (now !== landed) return 'full Rust tests skipped: a newer sim/ is on master, and its landing runs them';
  if (tree !== landed) throw new Error(`${dir} no longer holds the landed sim/, so master is untested: run agent_cargo.py test --full in the main tree`);
  if (masterTests().state !== 'green') {
    // Starts GitHub's run, which agent_cargo.py waits for instead of testing here.
    try { git(maps(), 'push', '-q', 'origin', 'master:refs/heads/tw/master-tests'); }
    catch (e) { tell(`master not pushed to tw/master-tests for GitHub's run of the full Rust tests: ${e.stderr || e.message}`); }
  }
  tell(`landed; running the full Rust tests on master's sim/ in ${path.basename(dir)}`);
  try {
    run(pythonExe(), [path.join(dir, 'trainworld/tools/agent_cargo.py'), 'test', '--full', '--force'],
      { cwd: dir, live: true, env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' } });
  } catch (e) {
    const { state, why } = masterTests();
    throw new Error(`it is on master, but ${state === 'red' ? why : 'the full Rust tests did not pass, with nothing recorded for master'}\n${e.message.split('\n').slice(-20).join('\n')}`);
  }
  if (masterTests().state === 'green') return 'full Rust tests passed';
  if (git(maps(), 'rev-parse', 'master:trainworld/sim') !== landed) return "full Rust tests passed, but a newer sim/ is on master now: its landing's run decides";
  throw new Error('it is on master, but its full Rust tests were not recorded (see the run), so it is untested: run agent_cargo.py test --full in the main tree');
}
