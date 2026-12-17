// Part B caps named tests per rule and requires a row for new track tests.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const TW = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const DOC = path.join(TW, 'docs', 'track-rules.md');
const MAX_WORDS = 30;
export const MAX_TESTS = 5;
export const wordCount = (text) => (text.match(/\S+/g) ?? []).length;

const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
const rowId = line => /^\|\s*([RED]\d+)\s*\|/.exec(line)?.[1];

export function parseDoc(text) {
  const rows = [];
  for (const line of text.split(/\r?\n/)) {
    const id = rowId(line);
    if (!id) continue;
    const c = cells(line);
    if (c.length === 5) rows.push({ id, rule: c[1], kind: c[2], code: c[3], check: c[4] });
  }
  return rows;
}

function ruleLines(text) {
  if (text == null) return null;
  const rows = new Map();
  for (const line of text.split(/\r?\n/)) {
    const id = rowId(line);
    if (!id) continue;
    if (rows.has(id)) return null;
    rows.set(id, line);
  }
  return rows;
}

// Git may put only part of a change inside markers. Decide by whole-file id, but
// replace only marked rows so Git's clean merges of headings and prose survive.
export function mergeRuleRows(text, conflict, stages) {
  const [base, ours, theirs] = stages.map(ruleLines);
  if (!base || !ours || !theirs) return null;
  const merged = new Map();
  for (const id of new Set([...ours.keys(), ...theirs.keys()])) {
    const a = ours.get(id), b = theirs.get(id), old = base.get(id);
    if (a !== b && a !== old && b !== old) return null;
    const line = a === old ? b : a;
    if (line !== undefined) merged.set(id, line);
  }

  const ids = block => block.split(/\r?\n/).slice(0, -1).map(rowId);
  const out = text.replace(conflict, (whole, left, ancestor, right) => {
    const a = ids(left), b = ids(right);
    if (a.includes(undefined) || b.includes(undefined) || ids(ancestor ?? '').includes(undefined)) return whole;
    // Shared rows anchor insertions from either side, master first in a tie.
    const order = [];
    let j = 0;
    for (const id of a) {
      const at = b.indexOf(id);
      if (at >= 0) {
        if (at < j) return whole;
        order.push(...b.slice(j, at));
        j = at + 1;
      }
      order.push(id);
    }
    order.push(...b.slice(j));
    const eol = whole.includes('\r\n') ? '\r\n' : '\n';
    return order.filter(id => merged.has(id)).map(id => merged.get(id) + eol).join('');
  });
  if (out === text) return null;
  const actual = ruleLines(out);
  if (actual?.size !== merged.size) return null;
  for (const [id, line] of merged) if (actual.get(id) !== line) return null;
  return out;
}

export function ruleChanges(base, tip, main, { tasks = [], left = [], notes } = {}) {
  const count = text => ({ rows: new Map(parseDoc(text).map(row => [row.id, row])), words: wordCount(text) });
  const before = count(base), after = count(tip);
  const rows = `${before.rows.size} to ${after.rows.size} rule rows`;
  const words = `${before.words} to ${after.words} words`;
  const prompt = 'Tell Anita in this landing message that docs/track-rules.md grew from';
  const counts = after.rows.size > before.rows.size ? `${prompt} ${rows} (${words}).`
    : after.words > before.words ? `${prompt} ${words} (${rows}).` : `docs/track-rules.md, ${rows} (${words}).`;
  const files = new Set([...tasks, ...left.map(l => l.id)].map(id => `notes/${id}-plan.md`));
  if (notes?.endsWith('-plan.md')) files.add(notes);
  const plan = [...files].map(file => path.resolve(main, 'trainworld', file))
    .filter(file => fs.existsSync(file)).map(file => fs.readFileSync(file, 'utf8')).join('\n');
  const unlisted = [];
  for (const id of new Set([...before.rows.keys(), ...after.rows.keys()])) {
    const old = before.rows.get(id), row = after.rows.get(id);
    if (JSON.stringify(old) === JSON.stringify(row) || new RegExp(`\\b${id}\\b`).test(plan)) continue;
    unlisted.push(`${old ? row ? 'changed' : 'removed' : 'added'} ${id} (${(row ?? old).rule})`);
  }
  return unlisted.length ? `${counts} Tell Anita the plan did not list ${unlisted.join(', ')}.` : counts;
}

// Row quality: one short plain sentence with at most one condition, and a kind that matches the id and names a real parent.
export function rowIssues(rows) {
  const ids = new Set();
  const out = [];
  for (const { id } of rows) {
    if (ids.has(id)) out.push(`${id}: duplicate id`);
    ids.add(id);
  }
  for (const r of rows) {
    const bad = (why) => out.push(`${r.id}: ${why}`);
    const words = wordCount(r.rule);
    const count = checkNames(r.check).length;
    if (count > MAX_TESTS) bad(`Check names ${count} tests (max ${MAX_TESTS}). Keep the ${MAX_TESTS} that best prove the rule and leave the rest unnamed.`);
    if (words > MAX_WORDS) bad(`rule has ${words} words (max ${MAX_WORDS})`);
    // R1 uses one ';' to join two halves of a single statement, so a second ';' is what counts as stuffing.
    if (/\.\s+[A-Z]/.test(r.rule) || (r.rule.match(/;/g) ?? []).length > 1) bad('rule is more than one sentence');
    if ((r.rule.match(/\b(when|if|unless)\b/gi) ?? []).length > 1) bad('rule has more than one condition');
    const kind = /^exception to ([RD]\d+)$/.exec(r.kind);
    const okKind = r.id[0] === 'R' ? r.kind === 'rule' : r.id[0] === 'D' ? r.kind === 'divergence' : !!kind;
    if (!okKind) bad(`kind "${r.kind}" does not fit the id`);
    else if (kind && !ids.has(kind[1])) bad(`parent ${kind[1]} does not exist`);
  }
  return out;
}

function resolveFile(root, name) {
  const cand = name === 'walk.mjs' ? [path.join(root, 'checks', 'walk.mjs')]
    : name.startsWith('checks/') ? [path.join(root, name)]
      : name.startsWith('app/') ? [path.join(root, 'app', 'src', name.slice(4)), path.join(root, name)]
        : [path.join(root, 'sim', 'src', 'track', name)];
  return cand.find((f) => fs.existsSync(f) && fs.statSync(f).isFile()) ?? null;
}

// Backticked tokens: a name with a file extension starts a file; later tokens are symbols looked up in it (every `::` part).
function tokens(cell) {
  const groups = [];
  for (const m of cell.matchAll(/`([^`]+)`|\bwalk\.mjs\b/g)) {
    const tok = m[1] ?? m[0];
    if (/\.(rs|mjs|ts)$/.test(tok)) groups.push({ file: tok, names: [] });
    else groups.at(-1)?.names.push(tok);
  }
  return groups;
}

export function checkNames(cell) {
  return tokens(cell).flatMap(({ file, names }) => names.map(name => ({ file, name })));
}

// A lifetime has no closing quote. Only consume a single character or escape between apostrophes.
export const RUST_QUOTED = /\/\/.*|\/\*[\s\S]*?\*\/|r(#*)"[\s\S]*?"\1|"(?:\\[\s\S]|[^"\\])*"|'(?:\\(?:x\w\w|u\{[\da-f_]+\}|.)|[^'\\\n])'/giu;

// These modules await rules for service, capacity, boarding and buses.
const UNKEYED = /(?:^|\/)(?:service|timing|capacity|boarding|bus|ferry|streets|overtake|nudge|move_train|gap_pass(?:_tests)?|span|daily|spacing|profile|hours_tests|slot_tests|moves_tests|transition_tests|world_tests|wasm\/(?:bus_tests|keeps_tests|scope_tests|streets_rework_tests|t1071_tests|move_tests|ferry_tests|crowding|demand|tests\/fleet_tests))(?:\/|\.rs$)/;

function testNames(text) {
  const code = text.replace(RUST_QUOTED, ' ');
  return Array.from(code.matchAll(/#\s*\[\s*test\s*\]\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?fn\s+(\w+)/g), m => m[1]);
}

export function unnamedNewTests(pairs, rows) {
  // Compare across files so moving a test doesn't make it new.
  const known = new Set(pairs.flatMap(p => testNames(p.before)));
  for (const row of rows) for (const { name } of checkNames(row.check)) known.add(name);
  return pairs.filter(p => !UNKEYED.test(p.file)).flatMap(({ file, after }) =>
    testNames(after).filter(name => !known.has(name)).map(name => ({ file, name })));
}

export function codeFiles(rows, root = TW) {
  const files = new Set();
  for (const { code } of rows) {
    for (const { file: tok } of tokens(code)) {
      const file = resolveFile(root, tok);
      if (file) files.add('trainworld/' + path.relative(root, file).split(path.sep).join('/'));
    }
  }
  return [...files];
}

function linksIn(root, id, cell, label) {
  if (cell.includes('(target: T-') || /^(none yet|)$/.test(cell)) return [];
  const bad = [];
  for (const { file: ref, names } of tokens(cell)) {
    const file = resolveFile(root, ref);
    if (!file) {
      bad.push(`${id}: ${label} file ${ref} not found`);
      continue;
    }
    const text = fs.readFileSync(file, 'utf8');
    for (const tok of names) {
      const missing = tok.split('::').find((p) => !new RegExp(`\\b${p.replace(/[^\w]/g, '\\$&')}\\b`).test(text));
      if (missing !== undefined) bad.push(`${id}: ${label} symbol ${tok} not in ${path.basename(file)}`);
    }
  }
  return bad;
}

export function brokenLinks(rows, root = TW) {
  return rows.flatMap((r) => [...linksIn(root, r.id, r.code, 'Code'), ...linksIn(root, r.id, r.check, 'Check')]);
}

export function checkDoc(text, root = TW) {
  const rows = parseDoc(text);
  return rows.length ? [...rowIssues(rows), ...brokenLinks(rows, root)] : ['no rule rows found'];
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const fi = args.indexOf('--file');
  const file = fi >= 0 ? path.resolve(args[fi + 1] ?? '') : DOC;
  const root = path.dirname(path.dirname(file));
  const words = args.includes('--words');
  const files = args.includes('--files');
  if ((words || files) && !fs.existsSync(file)) process.exit(0);
  const text = fs.readFileSync(file, 'utf8');
  if (words) console.log(wordCount(text));
  if (files) for (const name of codeFiles(parseDoc(text), root)) console.log(name);
  if (!words && !files) {
    const bad = checkDoc(text, root);
    console.log(bad.length ? `track-rules: ${bad.length} problem(s)` : 'track-rules: ok');
    for (const m of bad) console.log(`  ${m}`);
    process.exitCode = bad.length ? 1 : 0;
  }
}
