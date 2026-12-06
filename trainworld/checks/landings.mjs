// T-5502: the landings ledger. agent-tree.mjs finish appends one row per landing to the main tree's notes/landings.jsonl
// ({t, tree, task, tasks, change, commit, decisions: {added, removed}, lines: {added, removed}}, gross over gated source, from
// branch-delta.mjs grossBetween on the landed commit) and prints the UTC day's totals, so a day that adds far more
// decisions than it removes shows at every finish.
// Run: node trainworld/checks/landings.mjs [<YYYY-MM-DD>]   that day's totals (default today, UTC)

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const ledgerPath = (maps) => path.join(maps, 'trainworld', 'notes', 'landings.jsonl');

export function readLedger(file) {
  let text = '';
  try { text = fs.readFileSync(file, 'utf8'); } catch { return []; }
  const rows = [];
  for (const l of text.split('\n')) {
    try { if (l.trim()) rows.push(JSON.parse(l)); } catch { /* a torn line */ }
  }
  return rows;
}

export const appendLedger = (file, row) => fs.appendFileSync(file, `${JSON.stringify(row)}\n`);

// The day's landings as one line: count, kinds, gross decisions and lines added and removed, and their nets.
export function dayLine(rows, day = new Date().toISOString().slice(0, 10)) {
  const today = rows.filter((r) => String(r.t ?? '').startsWith(day));
  const sum = (k, side) => today.reduce((a, r) => a + (r[k]?.[side] ?? 0), 0);
  const kinds = {};
  for (const r of today) kinds[r.change ?? '?'] = (kinds[r.change ?? '?'] ?? 0) + 1;
  const net = (k) => { const n = sum(k, 'added') - sum(k, 'removed'); return n > 0 ? `+${n}` : String(n); };
  return `landings ${day} UTC: ${today.length} (${Object.entries(kinds).map(([k, n]) => `${n} ${k}`).join(', ') || 'none'}); `
    + `decisions +${sum('decisions', 'added')}/-${sum('decisions', 'removed')} gross (net ${net('decisions')}), `
    + `lines +${sum('lines', 'added')}/-${sum('lines', 'removed')} (net ${net('lines')})`;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const here = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  // the main tree's ledger, also from a copy of this script in an agent's tree
  const common = execFileSync('git', ['-C', here, 'rev-parse', '--git-common-dir'], { encoding: 'utf8', windowsHide: true }).trim();
  const maps = path.dirname(path.resolve(here, common));
  console.log(dayLine(readLedger(ledgerPath(maps)), process.argv[2]));
}
