import { approvals, buildChain, filesBetween, firstBad, requireSource, runOffset } from './chain.mjs';
import path from 'node:path';
import { git, gitRaw } from './tree-files.mjs';
import { touchesSim } from '../landing-checks.mjs';
import { treeFiles } from '../overlap.mjs';

const LAND_ATTEMPTS = 4;
const short = id => id.slice(0, 9);

function recordStands(dir, tested, base, notesOnly) {
  for (const entry of tested.entries ?? []) requireSource(entry);
  if (git(dir, 'rev-parse', 'HEAD') !== tested.commit) return { reason: 'tree edited' };
  if (base === tested.base) return { reuse: true, reason: 'same commit and base' };
  // A net diff hides reverts, and rename detection hides moves out of code.
  const paths = gitRaw(dir, 'log', '-m', '--format=', '--name-only', '-z', '--no-renames', `${tested.base}..${base}`).split('\0').filter(Boolean);
  if (git(dir, 'merge-base', tested.base, base) !== tested.base || !notesOnly(paths) || touchesSim(paths))
    return { reason: 'master changed outside notes and docs' };
  if (paths.some(file => tested.tw.includes(file))) return { reason: 'master touched a file in this landing' };
  return { reuse: true, reason: 'only unrelated notes or docs moved' };
}

export function landing({ dir, branch, skipChecks, pins, members, name = path.basename(dir) }, {
  stage, build, check, aside, probe, beforeMerge, merge, jobRefusal, notesOnly, simAt,
  wantsMainWasm, waitWasm, othersRebuilding, releaseLanding, tell,
}) {
  let searched = false;
  const active = () => members.filter(s => !s.aside);
  function prepare(base, group = members && active()) {
    const entries = group && buildChain(dir, base, group, build, aside);
    const wiki = entries ? entries.map(x => x.wiki).filter(Boolean).join(', ') : build(base);
    const commit = git(dir, 'rev-parse', 'HEAD');
    return { commit, base, tw: filesBetween(dir, base, commit), wiki, entries };
  }

  function requireClean(commit) {
    if (git(dir, 'rev-parse', 'HEAD') !== commit || (!members && git(dir, 'rev-parse', branch) !== commit) ||
        git(dir, 'status', '--porcelain', '--', 'trainworld'))
      throw new Error(`${name}: tree changed during checks, land again`);
  }

  function verify(candidate, simOwed, reuse) {
    const { base, commit, tw } = candidate;
    const review = members ? approvals(candidate.entries) : { pins };
    const sim = reuse ? reuse.sim : simAt(dir, commit);
    if (!skipChecks && !sim) throw new Error('cannot read the simulation hash of the finished commit');
    let result = reuse || { checks: 'quick checks skipped (--skip-checks)' };
    if (!skipChecks && (!reuse || review.pins?.length)) {
      requireClean(commit);
      const offset = members && runOffset(dir);
      try {
        const checked = check(base, tw, simOwed, Boolean(reuse), review);
        result = reuse ? { ...reuse, publish: checked.publish } : checked;
      } catch (e) {
        if (git(dir, 'rev-parse', 'HEAD') !== commit) throw e;
        if (members) {
          if (reuse || searched || !e.row || candidate.entries.length < 2) throw e;
          searched = true;
          const suspect = firstBad(dir, candidate, { row: e.row, message: e.message, offset }, probe);
          const note = `chain search: suspect ${suspect.s.name}, ${e.row} failed at ${suspect.commit}`;
          let retry;
          try {
            retry = testCommit(false, active().filter(s => s !== suspect.s));
            if (!retry) throw new Error('no trees left to test');
          } catch (second) {
            const summary = `${note}; retest without it failed too (${second.row || second.message}); no tree identified`;
            tell(summary);
            throw new Error(`${summary}\n${second.message}`);
          }
          tell(note);
          aside(suspect.s, e);
          return retry;
        }
        git(dir, 'reset', '-q', base);
        throw new Error(`${e.message}\nThe tree is rebased onto master now, its work uncommitted again.`);
      }
    }
    if (!reuse && !skipChecks) tell(`${name}: tested ${short(commit)}: sim ${sim} on ${short(base)}`);
    return { ...candidate, sim, checks: result.checks, publish: result.publish };
  }

  function testCommit(simOwed = false, group) {
    if (members) {
      const candidate = prepare(git(dir, 'rev-parse', 'master'), group);
      return candidate.entries.length ? verify(candidate, false) : null;
    }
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
      if (!tested) return null;
      acquireLanding(false, name);
      const files = [];
      for (const s of members ? active() : [{ name }]) {
        const own = stage(s);
        const refusal = jobRefusal(own);
        if (refusal) throw new Error(`${s.name}: ${refusal}`);
        files.push(...own);
      }
      const base = git(dir, 'rev-parse', 'master');
      tell(`${name}: landing.lock held, master at ${short(base)}`);
      const { reuse, reason } = recordStands(dir, tested, base, notesOnly);
      tell(skipChecks ? `${name}: checks skipped (--skip-checks)` : `${name}: checks ${reuse ? 'stand' : 'do not stand'}: ${reason}`);
      if (!members && !reuse && !simOwed && wantsMainWasm(files, skipChecks) && othersRebuilding()) {
        releaseLanding();
        waitWasm(name);
        continue;
      }
      attempt++;
      const candidate = reuse && base === tested.base ? tested : prepare(base);
      if (members && (!reuse || candidate.entries.length !== tested.entries.length)) {
        releaseLanding();
        tell(`${name}: landing.lock let go for chain checks`);
        if (attempt < LAND_ATTEMPTS) tested = candidate.entries.length ? verify(candidate, false) : null;
        continue;
      }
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
      for (const entry of tested.entries ?? []) requireSource(entry);
      requireClean(commit);
      // A branch can move even during git's index.lock retries.
      const detail = members ? ': ' + tested.entries.map(x => x.s.name + '=' + x.commit).join(' ') : ', sim ' + sim;
      tell(`${name}: publishing ${short(commit)}${detail}`);
      if (merge(commit, base)) return { ...tested, checks: wiki ? `${checks}; ${wiki}` : checks, simChanged: changedSim };
    }
    throw new Error(`master kept moving for ${LAND_ATTEMPTS} attempts: the commit waits on the branch, nothing of master was changed; land again`);
  }
  return { testCommit, publish };
}
