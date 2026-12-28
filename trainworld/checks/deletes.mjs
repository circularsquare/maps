// T-5471: the deletion-defined task gate. A brief or task note carries
//   ## Deletes
//   symbols: a, b          (each must have zero whole-word hits in source and tests, comments included)
//   files: path/a.rs       (each must no longer exist)
//   net lines: <= -500     (non-test source lines, merge base to working tree)
// and the landing fails unless all hold and no newly added identifier is a rename dodge (old_*, legacy_*, compat_*, *_old, *_new, *_v2).
// agent-tree.mjs finish --deletes <file> runs it; --change delete requires it.
// Run: node trainworld/checks/deletes.mjs <file> [<ref>]   (or --spec <file>)

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { changedFiles, countLines, sourcePairs } from './line-limit.mjs';

const DODGE = /^(?:old|legacy|compat)_|_(?:old|new|v2)$/i;
export const deletionSource = file => file.startsWith('trainworld/') && !file.startsWith('trainworld/notes/') && /\.(rs|ts|tsx|py|mjs|js|css)$/.test(file);
const NOTHING = /^(?:none|\(.*\))$/i;
const list = (s) => s.split(',').map((x) => x.trim()).filter((x) => x && !NOTHING.test(x));

// The symbols:, files: and net lines: matches between "## Deletes" and the next heading, or null without the block.
function keyLines(text) {
  const m = /^##\s+Deletes\s*$([\s\S]*?)(?=^#{1,6}\s|(?![\s\S]))/m.exec(text.replace(/\r\n?/g, '\n'));
  return m && m[1].split('\n').map((line) => /^\s*(symbols|files|net lines)\s*:\s*(.*)$/i.exec(line)).filter(Boolean);
}

// The block as { symbols, files, net: { op, n } | { unread: line } | null }, or null without it.
export function parseDeletes(text) {
  const lines = keyLines(text);
  if (!lines) return null;
  const spec = { symbols: [], files: [], net: null };
  for (const kv of lines) {
    const key = kv[1].toLowerCase();
    if (key === 'symbols') spec.symbols = list(kv[2]);
    else if (key === 'files') spec.files = list(kv[2]);
    else {
      const value = kv[2].trim();
      const n = /^(<=|>=|<|>|=)?\s*(-?\d+)/.exec(value);
      if (n) spec.net = { op: n[1] ?? '<=', n: Number(n[2]) };
      else if (value && !NOTHING.test(value)) spec.net = { unread: kv[0].trim() };
    }
  }
  return spec;
}

const OPS = { '<=': (a, b) => a <= b, '<': (a, b) => a < b, '>=': (a, b) => a >= b, '>': (a, b) => a > b, '=': (a, b) => a === b };
// Words of the whole text, comments and strings too: a dodge name only there is flagged as well (rare, and plain to see).
const idents = (text) => new Set(text.match(/[A-Za-z_]\w*/g) ?? []);

// ctx: { hits(symbol) -> ['file:line', ...], exists(file) -> bool, pairs: [{ file, before, after }] }
export function deleteFailures(spec, { hits, exists, pairs }) {
  const out = [];
  for (const s of spec.symbols) {
    const h = hits(s);
    if (h.length) out.push(`symbol ${s} still has ${h.length} hit(s): ${h.slice(0, 5).join(', ')}${h.length > 5 ? ', ...' : ''}`);
  }
  for (const f of spec.files) if (exists(f)) out.push(`file ${f} still exists`);
  if (spec.net?.unread) out.push(`cannot read the line "${spec.net.unread}": write a number, as in "net lines: <= -500", or "none"`);
  else if (spec.net) {
    const net = pairs.reduce((t, p) => t + countLines(p.after) - countLines(p.before), 0);
    if (!OPS[spec.net.op](net, spec.net.n)) out.push(`net non-test source lines are ${net}, the target is ${spec.net.op} ${spec.net.n}`);
  }
  const had = new Set();
  for (const p of pairs) for (const id of idents(p.before)) had.add(id);
  const added = new Set();
  for (const p of pairs) for (const id of idents(p.after)) if (!had.has(id) && DODGE.test(id)) added.add(id);
  if (added.size) out.push(`new identifier(s) that look like a rename dodge (old_/legacy_/compat_ prefix, _old/_new/_v2 suffix): ${[...added].slice(0, 8).join(', ')}`);
  return out;
}

export function deletesIn(dir, pairs, specText) {
  const spec = parseDeletes(specText);
  if (!spec) return ['no "## Deletes" block in the notes or brief given'];
  // A block in free text must not pass unread.
  if (!keyLines(specText).length) return ['the ## Deletes block has no symbols:, files: or net lines: line'];
  const hits = (sym) => {
    let out = '';
    try { out = execFileSync('git', ['-C', dir, 'grep', '-n', '-w', '-F', '-I', '--untracked', '-e', sym, '--', 'trainworld'], { encoding: 'utf8', maxBuffer: 1 << 28, windowsHide: true }); } catch { /* exit 1: no hit */ }
    return out.split('\n').filter(l => deletionSource(l.split(':')[0])).map(l => l.split(':').slice(0, 2).join(':'));
  };
  return deleteFailures(spec, { hits, exists: (f) => fs.existsSync(path.join(dir, f)), pairs });
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const i = args.indexOf('--spec');
  const specFile = i >= 0 ? args.splice(i, 2)[1] : args.shift();
  if (!specFile) { console.error('usage: deletes.mjs <notes-or-brief file> [<ref>]'); process.exit(2); }
  const into = args[0] ?? 'master';
  const dir = path.resolve(fileURLToPath(new URL('../..', import.meta.url)));
  const bad = deletesIn(dir, sourcePairs(dir, changedFiles(dir, into), into), fs.readFileSync(path.resolve(specFile), 'utf8'));
  if (bad.length) { console.error(`the deletes check failed:\n${bad.map((b) => `  ${b}`).join('\n')}`); process.exit(1); }
  console.log('deletes ok');
}
