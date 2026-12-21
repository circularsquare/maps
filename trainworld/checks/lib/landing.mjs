import path from 'node:path';
import { git, gitRaw } from './tree-files.mjs';
import { touchesSim } from '../landing-checks.mjs';
import { treeFiles } from '../overlap.mjs';

const LAND_ATTEMPTS = 4;
const short = id => id.slice(0, 9);

function recordStands(dir, tested, base, notesOnly) {
  if (git(dir, 'rev-parse', 'HEAD') !== tested.commit) return { reason: 'tree edited' };
  if (base === tested.base) return { reuse: true, reason: 'same commit and base' };
  // A net diff hides reverts, and rename detection hides moves out of code.
  const paths = gitRaw(dir, 'log', '-m', '--format=', '--name-only', '-z', '--no-renames', `${tested.base}..${base}`).split('\0').filter(Boolean);
  if (git(dir, 'merge-base', tested.base, base) !== tested.base || !notesOnly(paths) || touchesSim(paths))
    return { reason: 'master changed outside notes and docs' };
  if (paths.some(file => tested.tw.includes(file))) return { reason: 'master touched a file in this landing' };
  return { reuse: true, reason: 'only unrelated notes or docs moved' };
}

export function landing({ dir, branch, skipChecks, pins, name = path.basename(dir) }, {
  stage, build, check, beforeMerge, merge, jobRefusal, notesOnly, simAt,
  wantsMainWasm, waitWasm, othersRebuilding, releaseLanding, tell,
}) {
  function prepare(base) {
    const wiki = build(base);
    const commit = git(dir, 'rev-parse', 'HEAD');
    const tw = gitRaw(dir, 'diff', '--no-renames', '--name-only', '-z', base, commit, '--', 'trainworld').split('\0').filter(Boolean);
    return { commit, base, tw, wiki };
  }

  function requireClean(commit) {
    if (git(dir, 'rev-parse', 'HEAD') !== commit || git(dir, 'rev-parse', branch) !== commit ||
        git(dir, 'status', '--porcelain', '--', 'trainworld'))
      throw new Error(`${name}: tree changed during checks, land again`);
  }

  function verify(candidate, simOwed, reuse) {
    const { base, commit, tw } = candidate;
    const sim = reuse ? reuse.sim : simAt(dir, commit);
    if (!skipChecks && !sim) throw new Error('cannot read the simulation hash of the finished commit');
    let result = reuse || { checks: 'quick checks skipped (--skip-checks)' };
    if (!skipChecks && (!reuse || pins?.length)) {
      requireClean(commit);
      try {
        const checked = check(base, tw, simOwed, Boolean(reuse));
        result = reuse ? { ...reuse, publish: checked.publish } : checked;
      } catch (e) {
        if (git(dir, 'rev-parse', 'HEAD') !== commit) throw e;
        git(dir, 'reset', '-q', base);
        throw new Error(`${e.message}\nThe tree is rebased onto master now, its work uncommitted again.`);
      }
    }
    if (!reuse && !skipChecks) tell(`${name}: tested ${short(commit)}: sim ${sim} on ${short(base)}`);
    return { ...candidate, sim, checks: result.checks, publish: result.publish };
  }

  function testCommit(simOwed = false) {
    if (!simOwed && wantsMainWasm(treeFiles(dir), skipChecks)) waitWasm(name);
    stage();
    return verify(prepare(git(dir, 'rev-parse', 'master')), simOwed);
  }

  function publish({ acquireLanding, simOwed }, tested) {
    // The round already holds the lock. Give the next suite its own full lease.
    if (simOwed) acquireLanding(false, name);
    tested ??= testCommit(simOwed);
    let attempt = 0;
    while (attempt < LAND_ATTEMPTS) {
      acquireLanding(false, name);
      const files = stage();
      const refusal = jobRefusal(files);
      if (refusal) throw new Error(`${name}: ${refusal}`);
      const base = git(dir, 'rev-parse', 'master');
      tell(`${name}: landing.lock held, master at ${short(base)}`);
      const { reuse, reason } = recordStands(dir, tested, base, notesOnly);
      tell(skipChecks ? `${name}: checks skipped (--skip-checks)` : `${name}: checks ${reuse ? 'stand' : 'do not stand'}: ${reason}`);
      if (!reuse && !simOwed && wantsMainWasm(files, skipChecks) && othersRebuilding()) {
        releaseLanding();
        waitWasm(name);
        continue;
      }
      attempt++;
      const candidate = reuse && base === tested.base ? tested : prepare(base);
      const changedSim = touchesSim(candidate.tw);
      if (!reuse && !skipChecks && !simOwed && changedSim && simAt(dir, candidate.commit) !== tested.sim) {
        releaseLanding();
        tell(`${name}: landing.lock let go, simulation changed`);
        if (attempt < LAND_ATTEMPTS) tested = verify(candidate, simOwed);
        continue;
      }
      tested = verify(candidate, simOwed, reuse && tested);
      const { commit, tw, checks, wiki } = tested;
      beforeMerge(tested);
      const sim = simAt(dir, commit);
      if (!skipChecks && changedSim && (!sim || sim !== tested.sim))
        throw new Error(`${name}: refusing to publish simulation ${sim}, tested ${tested.sim}`);
      requireClean(commit);
      // A branch can move even during git's index.lock retries.
      tell(`${name}: publishing ${short(commit)}, sim ${sim}`);
      if (merge(commit, base)) return { ...tested, checks: wiki ? `${checks}; ${wiki}` : checks, simChanged: changedSim };
    }
    throw new Error(`master kept moving for ${LAND_ATTEMPTS} attempts: the commit waits on the branch, nothing of master was changed; land again`);
  }
  return { testCommit, publish };
}
