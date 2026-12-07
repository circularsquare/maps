// T-5701: the source gates of a landing (2,000-line limit, branch delta for --change, ## Deletes), one copy for
// agent-tree.mjs and for a worker's run in its own tree before it reports. Reads only.
// Run: node trainworld/checks/gates.mjs --change fix|feature|delete|refactor|docs|tooling [--max-branches N] [--deletes <file with ## Deletes>]

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { changedFiles, lineLimitIn, lineLimitMessage } from './line-limit.mjs';
import { CHANGES, branchDeltaIn, deltaLine, deltaVerdict } from './branch-delta.mjs';
import { deletesIn } from './deletes.mjs';

export const GATE_FLAGS = { '--change': 'change', '--max-branches': 'maxBranches', '--deletes': 'deletes' };

// -> why the gate options are unusable, or ''; maxBranches becomes a number
export function gateProblem(gate) {
  if (!CHANGES.includes(gate.change)) return `--change ${CHANGES.join('|')} is required${gate.change ? ` (got "${gate.change}")` : ''}; it picks the branch-delta rule the landing must meet`;
  if (gate.maxBranches === undefined) return '';
  if (!/^\d+$/.test(gate.maxBranches)) return '--max-branches needs a whole number';
  gate.maxBranches = Number(gate.maxBranches);
  return '';
}

// -> the summary line; throws on a failed gate. gate: GATE_FLAGS' options plus finish's why and task, or null (report only).
// Branch-delta warnings go on the summary line; gate.why (--branches-why) overrides a refusal into gate.override.
export function sourceGates(dir, tw, into, gate) {
  const long = lineLimitIn(dir, tw, into);
  if (long.length) throw new Error(lineLimitMessage(long));
  const delta = branchDeltaIn(dir, tw, into);
  const { refuse, warnings } = deltaVerdict(delta, { ...gate, files: tw });
  if (refuse.length && gate?.why) {
    // kept on gate (overwritten per retry), written to the main root by finishRound once the landing succeeded
    gate.override = { t: new Date().toISOString(), tree: path.basename(dir), task: gate.task ?? '', delta, why: gate.why };
  } else if (refuse.length) {
    throw new Error(`the branch-delta gate failed, so nothing was landed or changed:\n${deltaLine(delta)}\n${[...refuse, ...warnings].join('\n')}\nSimplify the change, or land with --branches-why "<reason>" (logged in notes/branch-overrides.jsonl).`);
  }
  if (gate?.change === 'delete' && !gate.deletes) throw new Error('--change delete needs --deletes <notes-or-brief file> with a "## Deletes" block');
  if (gate?.deletes) {
    const file = [path.resolve(dir, gate.deletes), path.resolve(gate.deletes)].find((f) => fs.existsSync(f));
    if (!file) throw new Error(`--deletes ${gate.deletes}: no such file`);
    const dbad = deletesIn(dir, tw, into, fs.readFileSync(file, 'utf8'));
    if (dbad.length) throw new Error(`the deletes check failed, so nothing was landed or changed:\n${dbad.map((b) => `  ${b}`).join('\n')}`);
  }
  return `line limit ok, ${deltaLine(delta)}${refuse.length ? ' (overridden: --branches-why)' : ''}${warnings.length ? ` (WARNING: ${warnings.join('; ')})` : ''}${gate?.deletes ? ', deletes ok' : ''}`;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const gate = {};
  const usage = (m) => { console.error(m); process.exit(2); };
  for (let i = 0; i < args.length; i += 2) {
    if (!GATE_FLAGS[args[i]] || args[i + 1] === undefined) usage(`usage: gates.mjs --change <kind> [--max-branches N] [--deletes <file>] (at "${args[i]}")`);
    gate[GATE_FLAGS[args[i]]] = args[i + 1];
  }
  const problem = gateProblem(gate);
  if (problem) usage(problem);
  const dir = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  try {
    console.log(`gates ok: ${sourceGates(dir, changedFiles(dir), 'master', gate)}`);
  } catch (e) {
    console.error(`${e.message}\nFix it before you report; if it can't be fixed, say why in your report (only the orchestrator overrides a gate).`);
    process.exit(1);
  }
}
