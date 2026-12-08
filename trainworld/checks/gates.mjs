// T-5701: the source gates of a landing (2,000-line limit, ## Deletes when given), one copy for agent-tree.mjs and
// for a worker's run in its own tree before it reports. Reads only. --change only labels the landing's ledger row.
// Run: node trainworld/checks/gates.mjs [--change fix|feature|delete|refactor|docs|tooling] [--deletes <file with ## Deletes>]

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { changedFiles, lineLimitIn, lineLimitMessage } from './line-limit.mjs';
import { deletesIn } from './deletes.mjs';

export const CHANGES = ['fix', 'feature', 'delete', 'refactor', 'docs', 'tooling'];
export const GATE_FLAGS = { '--change': 'change', '--deletes': 'deletes' };

// -> why the gate options are unusable, or ''
export function gateProblem(gate) {
  return !gate.change || CHANGES.includes(gate.change) ? '' : `--change takes ${CHANGES.join('|')} (got "${gate.change}")`;
}

// -> the summary line; throws on a failed gate. gate: GATE_FLAGS' options, or null (line limit only).
export function sourceGates(dir, tw, into, gate) {
  const long = lineLimitIn(dir, tw, into);
  if (long.length) throw new Error(lineLimitMessage(long));
  if (gate?.deletes) {
    const file = [path.resolve(dir, gate.deletes), path.resolve(gate.deletes)].find((f) => fs.existsSync(f));
    if (!file) throw new Error(`--deletes ${gate.deletes}: no such file`);
    const dbad = deletesIn(dir, tw, into, fs.readFileSync(file, 'utf8'));
    if (dbad.length) throw new Error(`the deletes check failed, so nothing was landed or changed:\n${dbad.map((b) => `  ${b}`).join('\n')}`);
  }
  return `line limit ok${gate?.deletes ? ', deletes ok' : ''}`;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const gate = {};
  const usage = (m) => { console.error(m); process.exit(2); };
  for (let i = 0; i < args.length; i += 2) {
    if (!GATE_FLAGS[args[i]] || args[i + 1] === undefined) usage(`usage: gates.mjs [--change <kind>] [--deletes <file>] (at "${args[i]}")`);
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
