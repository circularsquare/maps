// T-5502: the landings ledger. agent-tree.mjs finish appends one row per landing to the main tree's notes/landings.jsonl
// ({t, tree, task, tasks, left, change, commit, lines: {added, removed}, rulesOk}, the gated source lines the landed commit adds and
// removes, and Anita's OK when it changed track rule rows) and prints the UTC day's totals.
// Run: node trainworld/checks/landings.mjs [<YYYY-MM-DD>]   that day's totals (default today, UTC)

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { gated } from './line-limit.mjs';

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

export const appendLedger = (file, ...rows) => fs.appendFileSync(file, rows.map(row => JSON.stringify(row) + '\n').join(''));

// -> { added, removed }: gated source lines from one commit to another (a moved file counts as removed and added)
export function grossLines(dir, from, to) {
  const g = { added: 0, removed: 0 };
  const out = execFileSync('git', ['-C', dir, 'diff', '--numstat', '-z', '--no-renames', from, to, '--', 'trainworld/'], { encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true });
  for (const rec of out.split('\0')) {
    const m = /^(\d+)\t(\d+)\t(.*)$/s.exec(rec);
    if (m && gated(m[3])) { g.added += Number(m[1]); g.removed += Number(m[2]); }
  }
  return g;
}

// The day's landings as one line: count, kinds, gross lines added and removed, and their net.
export function dayLine(rows, day = new Date().toISOString().slice(0, 10)) {
  const today = rows.filter((r) => String(r.t ?? '').startsWith(day));
  const sum = (side) => today.reduce((a, r) => a + (r.lines?.[side] ?? 0), 0);
  const kinds = {};
  for (const r of today) kinds[r.change ?? '?'] = (kinds[r.change ?? '?'] ?? 0) + 1;
  const n = sum('added') - sum('removed');
  return `landings ${day} UTC: ${today.length} (${Object.entries(kinds).map(([k, c]) => `${c} ${k}`).join(', ') || 'none'}); `
    + `lines +${sum('added')}/-${sum('removed')} (net ${n > 0 ? `+${n}` : n})`;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const here = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  // the main tree's ledger, also from a copy of this script in an agent's tree
  const common = execFileSync('git', ['-C', here, 'rev-parse', '--git-common-dir'], { encoding: 'utf8', windowsHide: true }).trim();
  const maps = path.dirname(path.resolve(here, common));
  console.log(dayLine(readLedger(ledgerPath(maps)), process.argv[2]));
}
