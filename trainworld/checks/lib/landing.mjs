import { approvals, buildChain, filesBetween, firstBad, requireSource, runOffset } from './chain.mjs';
import path from 'node:path';
import { git, gitRaw } from './tree-files.mjs';
import { restarts, touchesSim } from '../landing-checks.mjs';
import { treeFiles } from '../overlap.mjs';

const LAND_ATTEMPTS = 4;
const short = id => id.slice(0, 9);
const recordOnly = file => file.startsWith('trainworld/')
  ? /^trainworld\/(?:notes\/|(?:TASKS|ARCHIVE|DECISIONS|LINES)\.md$)/.test(file)
  : file.includes('/');

function recordStands(dir, tested, base, tables, deletes) {
  for (const entry of tested.entries ?? []) requireSource(entry);
  if (git(dir, 'rev-parse', 'HEAD') !== tested.commit) return { reason: 'tree edited' };
  if (base === tested.base) return { reuse: true, reason: 'same commit and base' };
  // A net diff hides reverts, and rename detection hides moves out of code.
  const paths = gitRaw(dir, 'log', '-m', '--format=', '--name-only', '-z', '--no-renames', `${tested.base}..${base}`).split('\0').filter(Boolean);
  if (git(dir, 'merge-base', tested.base, base) !== tested.base) return { reason: 'master history changed' };
  if (paths.every(recordOnly)) return { reuse: true, reason: 'only records or other projects moved', rebase: true };
  const file = restarts(paths, tested.tw, tables(), deletes);
  return file ? { reason: 'master changed ' + file } : { reuse: true, reason: 'only unrelated files moved' };
}

export function landing({ dir, branch, skipChecks, pins, members, gate, name = path.basename(dir) }, {
  stage, build, rebaseOnto, check, aside, probe, beforeMerge, merge, jobRefusal, tables, simAt,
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

  function rebaseTested(tested, base) {
    rebaseOnto(dir, base);
    // The ledger and worker branches need one new commit per tested tree, in the same order.
    const commits = git(dir, 'rev-list', '--reverse', base + '..HEAD').split('\n').filter(Boolean);
    if (commits.length !== (tested.entries?.length ?? 1))
      throw new Error(`${name}: rebase changed the number of landing commits, land again`);
    const commit = commits.at(-1);
    // A worker rename can carry a master's notes edit into a checked file.
    if (!filesBetween(dir, tested.commit, commit).every(recordOnly))
      throw new Error(`${name}: rebase changed checked files, land again`);
    const entries = tested.entries?.map((entry, i) => {
      const parent = i ? commits[i - 1] : base;
      return { ...entry, base: parent, commit: commits[i], tw: filesBetween(dir, parent, commits[i]) };
    });
    return { ...tested, base, commit, entries, tw: filesBetween(dir, base, commit) };
  }

  function requireClean(commit) {
    if (git(dir, 'rev-parse', 'HEAD') !== commit || (!members && git(dir, 'rev-parse', branch) !== commit) ||
        git(dir, 'status', '--porcelain', '--', 'trainworld'))
      throw new Error(`${name}: tree changed during checks, land again`);
  }

  function verify(candidate, reuse) {
    const { base, commit, tw } = candidate;
    const review = members ? approvals(candidate.entries) : { pins };
    const sim = reuse ? reuse.sim : simAt(dir, commit);
    if (!skipChecks && !sim) throw new Error('cannot read the simulation hash of the finished commit');
    let result = reuse || { checks: 'quick checks skipped (--skip-checks)' };
    if (!skipChecks && (!reuse || review.pins?.length)) {
      requireClean(commit);
      const offset = members && runOffset(dir);
      try {
        const checked = check(base, tw, Boolean(reuse), review);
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
            retry = testCommit(active().filter(s => s !== suspect.s));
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

  function testCommit(group) {
    if (members) {
      const candidate = prepare(git(dir, 'rev-parse', 'master'), group);
      return candidate.entries.length ? verify(candidate) : null;
    }
    if (wantsMainWasm(treeFiles(dir), skipChecks)) waitWasm(name);
    stage();
    return verify(prepare(git(dir, 'rev-parse', 'master')));
  }

  function publish({ acquireLanding }, tested) {
    tested ??= testCommit();
    let attempt = 0;
    while (attempt < LAND_ATTEMPTS) {
      if (!tested) return null;
      acquireLanding();
      const files = [];
      for (const s of members ? active() : [{ name }]) {
        const own = stage(s);
        const refusal = jobRefusal(own);
        if (refusal) throw new Error(`${s.name}: ${refusal}`);
        files.push(...own);
      }
      const base = git(dir, 'rev-parse', 'master');
      tell(`${name}: landing.lock held, master at ${short(base)}`);
      const { reuse, reason, rebase } = recordStands(dir, tested, base, tables, Boolean(gate?.deletes));
      tell(skipChecks ? `${name}: checks skipped (--skip-checks)` : `${name}: checks ${reuse ? 'stand' : 'do not stand'}: ${reason}`);
      if (!members && !reuse && wantsMainWasm(files, skipChecks) && othersRebuilding()) {
        releaseLanding();
        waitWasm(name);
        continue;
      }
      attempt++;
      const candidate = rebase ? rebaseTested(tested, base) : reuse && base === tested.base ? tested : prepare(base);
      if (members && (!reuse || candidate.entries.length !== tested.entries.length)) {
        releaseLanding();
        tell(`${name}: landing.lock let go for chain checks`);
        if (attempt < LAND_ATTEMPTS) tested = candidate.entries.length ? verify(candidate) : null;
        continue;
      }
      const changedSim = touchesSim(candidate.tw);
      if (!reuse && !skipChecks && changedSim && simAt(dir, candidate.commit) !== tested.sim) {
        releaseLanding();
        tell(`${name}: landing.lock let go, simulation changed`);
        if (attempt < LAND_ATTEMPTS) tested = verify(candidate);
        continue;
      }
      tested = verify(candidate, reuse && tested);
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
