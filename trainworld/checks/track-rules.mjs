// Part B caps named tests per rule. The track tests no row names may only go down; new tests outside track need a rule pointer.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const TW = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
export const TRACK_RULES = 'trainworld/docs/track-rules.md';
export const checksTrackRules = files => files.some(f => f === TRACK_RULES || /^trainworld\/(sim|app)\/src\//.test(f));
const DOC = path.resolve(TW, '..', TRACK_RULES);
const MAX_WORDS = 30;
export const MAX_TESTS = 5;
export const wordCount = (text) => (text.match(/\S+/g) ?? []).length;

// What a rules page's reading depends on: its ids, the file kinds its cells name, and where a named file may be.
// The functions below read track's page unless given another (demand-rules.mjs).
const TRACK_PAGE = {
  id: /^\|\s*([RED]\d+)\s*\|/,
  file: /\.(rs|mjs|tsx?)$/,
  places: (root, name) => name === 'walk.mjs' ? [path.join(root, 'checks', 'walk.mjs')]
    : name.startsWith('checks/') ? [path.join(root, name)]
      : name.startsWith('app/') ? [path.join(root, 'app', 'src', name.slice(4)), path.join(root, name)]
        : [path.join(root, 'sim', 'src', 'track', name)],
};

const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
const rowId = (line, page = TRACK_PAGE) => page.id.exec(line)?.[1];

export function parseDoc(text, page) {
  const rows = [];
  for (const line of text.split(/\r?\n/)) {
    const id = rowId(line, page);
    if (!id) continue;
    const [, rule = '', kind = '', code = '', check = ''] = cells(line);
    rows.push({ id, rule, kind, code, check });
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

  const ids = block => block.split(/\r?\n/).slice(0, -1).map(line => rowId(line));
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

// The rows a landing adds, rewords or drops. The kind counts as wording, since it says which rule an exception is to.
export function ruleChanges(base, tip) {
  const wording = text => {
    const rows = new Map();   // an id's rows together: --skip-checks skips the gate that refuses a repeated id
    for (const { id, rule, kind } of parseDoc(text)) rows.set(id, [...(rows.get(id) ?? []), `"${rule}" (${kind})`]);
    return new Map([...rows].map(([id, all]) => [id, all.join(' and ')]));
  };
  const before = wording(base), after = wording(tip);
  return [...new Set([...before.keys(), ...after.keys()])].filter(id => before.get(id) !== after.get(id)).map(id => {
    const old = before.get(id), row = after.get(id);
    return !old ? `added ${id}: ${row}` : !row ? `dropped ${id}: ${old}` : `reworded ${id}: ${old} -> ${row}`;
  });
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
    if (count > MAX_TESTS) bad(`Check names ${count} tests (max ${MAX_TESTS}). Merge one into another or delete it: a test only taken off the row still counts.`);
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

function resolveFile(root, name, page = TRACK_PAGE) {
  return page.places(root, name).find((f) => fs.existsSync(f) && fs.statSync(f).isFile()) ?? null;
}

// Backticked tokens: a name with a file extension starts a file; later tokens are symbols looked up in it (every `::` part).
function tokens(cell, page = TRACK_PAGE) {
  const groups = [];
  for (const m of cell.matchAll(/`([^`]+)`|\bwalk\.mjs\b/g)) {
    const tok = m[1] ?? m[0];
    if (page.file.test(tok)) groups.push({ file: tok, names: [] });
    else groups.at(-1)?.names.push(tok);
  }
  return groups;
}

export function checkNames(cell) {
  return tokens(cell).flatMap(({ file, names }) => names.map(name => ({ file, name })));
}

// A lifetime has no closing quote. Only consume a single character or escape between apostrophes.
export const RUST_QUOTED = /\/\/.*|\/\*[\s\S]*?\*\/|r(#*)"[\s\S]*?"\1|"(?:\\[\s\S]|[^"\\])*"|'(?:\\(?:x\w\w|u\{[\da-f_]+\}|.)|[^'\\\n])'/giu;

export function testNames(text) {
  // Preserve offsets so the original comment can be read above the attributes.
  const code = text.replace(RUST_QUOTED, s => ' '.repeat(s.length));
  return Array.from(code.matchAll(/#\s*\[\s*test\s*\]\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?fn\s+(\w+)/g),
    m => ({ name: m[1], index: m.index }));
}

export const trackFile = file => /^trainworld\/sim\/src\/track\/.*\.rs$/.test(file);

// The track tests no row names, before and after: `pairs` holds the changed files, `dir` the tree as it stands. Names
// alone are compared, so a moved test stays the same one.
export function unnamedTrackTests(dir, pairs, rowsBefore, rowsAfter) {
  const root = path.join(dir, 'trainworld', 'sim', 'src', 'track');
  const changed = new Set(pairs.map(p => path.resolve(dir, p.file)));
  const kept = fs.readdirSync(root, { recursive: true }).filter(f => f.endsWith('.rs')).map(f => path.join(root, f))
    .filter(f => !changed.has(f)).flatMap(f => testNames(fs.readFileSync(f, 'utf8')));
  const unnamed = (texts, rows) => {
    const named = new Set(rows.flatMap(row => checkNames(row.check).map(c => c.name)));
    return [...kept, ...texts.flatMap(testNames)].map(t => t.name).filter(name => !named.has(name));
  };
  return { before: unnamed(pairs.map(p => p.before), rowsBefore), after: unnamed(pairs.map(p => p.after), rowsAfter) };
}

function rulePointer(text) {
  return /(?:^|\/\/|[^\w./-])(docs\/[\w.-]+\.md|SPEC\.md)[ \t]+"([^"\r\n]+)"/.exec(text);
}

function pointsToHeading(root, comment) {
  const pointer = rulePointer(comment);
  if (!pointer) return false;
  const [, doc, heading] = pointer;
  if (doc.toLowerCase() === 'docs/track-rules.md') return false;
  const file = path.join(root, doc);
  if (!fs.statSync(file, { throwIfNoEntry: false })?.isFile()) return false;
  return fs.readFileSync(file, 'utf8').split('\n').some(line => /^#+[ \t]+(.+)/.exec(line)?.[1].trim() === heading);
}

export const pointerFile = file => /^trainworld\/(sim\/src\/(?!track\/|bin\/).*\.rs|app\/src\/.*\.test\.tsx?)$/.test(file);

export function unpointedNewTests(pairs, rows, root = TW) {
  const files = pairs.filter(p => pointerFile(p.file));
  const rust = files.filter(p => p.file.endsWith('.rs'));
  // Compare across files so moving a test doesn't make it new.
  const known = new Set(rust.flatMap(p => testNames(p.before).map(t => t.name)));
  for (const row of rows) for (const { name } of checkNames(row.check)) known.add(name);
  const pointed = (text, index) => {
    const comment = /(?:^|\n)((?:[ \t]*\/\/.*\r?\n)+)(?:[ \t]*#\[[^\]]*\][ \t]*\r?\n)*[ \t]*$/.exec(text.slice(0, index));
    return pointsToHeading(root, comment?.[1] ?? '');
  };
  const missing = rust.flatMap(({ file, after }) => testNames(after)
    .filter(({ name, index }) => !known.has(name) && !pointed(after, index))
    .map(({ name }) => ({ file, name })));
  const app = files.filter(p => !p.before && !p.file.endsWith('.rs'));
  if (app.length) {
    const named = referencedFiles(rows, root, 'check');
    for (const { file, after } of app) {
      const comment = /^\s*(?:(?:[ \t]*\/\/.*(?:\r?\n|$))+|\/\*[\s\S]*?\*\/)/.exec(after);
      if (!named.has(file) && !pointsToHeading(root, comment?.[0] ?? '')) missing.push({ file, name: file });
    }
  }
  return missing;
}

function referencedFiles(rows, root, column) {
  const files = new Set();
  for (const row of rows) {
    for (const { file: tok } of tokens(row[column])) {
      const file = resolveFile(root, tok);
      if (file) files.add('trainworld/' + path.relative(root, file).split(path.sep).join('/'));
    }
  }
  return files;
}

export function codeFiles(rows, root = TW) {
  return [...referencedFiles(rows, root, 'code')];
}

/** A cell's files as found (`text` null for one that isn't there), each with its names and whether the text has every part of them. */
export function cellLinks(root, cell, page) {
  return tokens(cell, page).map(({ file: ref, names }) => {
    const file = resolveFile(root, ref, page);
    const text = file && fs.readFileSync(file, 'utf8');
    const found = (name) => text != null && name.split('::').every((p) => new RegExp(`\\b${p.replace(/[^\w]/g, '\\$&')}\\b`).test(text));
    return { ref, file, text, names: names.map((name) => ({ name, found: found(name) })) };
  });
}

function linksIn(root, id, cell, label, page) {
  if (cell.includes('(target: T-') || /^(none yet|)$/.test(cell)) return [];
  return cellLinks(root, cell, page).flatMap(({ ref, file, names }) => !file ? [`${id}: ${label} file ${ref} not found`]
    : names.filter((n) => !n.found).map(({ name }) => `${id}: ${label} symbol ${name} not in ${path.basename(file)}`));
}

export function brokenLinks(rows, root = TW, page) {
  return rows.flatMap((r) => [...linksIn(root, r.id, r.code, 'Code', page), ...linksIn(root, r.id, r.check, 'Check', page)]);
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
