// Which demand rules a test or a piece of code names, and which nothing does (T-6852). A list to look at, not a gate: it always exits 0.
//   node trainworld/checks/demand-rules.mjs
// The page names tests in Check and code in Code; a comment names a rule by its number ("docs/demand-rules.md M84", "M207-M209").
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { cellLinks, parseDoc, RUST_QUOTED, testNames } from './track-rules.mjs';

const TW = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
export const DEMAND_PAGE = {
  id: /^\|\s*(M\d+)\s*\|/,
  file: /\.(rs|mjs|tsx?|py|json|csv)$/,
  places: (root, name) => [path.join(root, /^(sim|app|pipeline|checks)\//.test(name) ? name : `sim/src/demand/${name}`)],
};

const PY = /#.*|("""|''')[\s\S]*?\1|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/g;
const JS = /\/\/.*|\/\*[\s\S]*?\*\/|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/g;
const ATTRIBUTES = /^\s*(?:#\s*\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?/;

/** A file's comments, those on lines after one another as one: where each starts, and its text. */
function comments(file, text) {
  const py = file.endsWith('.py'), out = [];
  for (const m of text.matchAll(py ? PY : file.endsWith('.rs') ? RUST_QUOTED : JS)) {
    if (!(py ? /^(#|"""|''')/ : /^\/[/*]/).test(m[0])) continue;
    const last = out.at(-1);
    if (last && /^[ \t]*\r?\n[ \t]*$/.test(text.slice(last.end, m.index))) last.end = m.index + m[0].length;
    else out.push({ start: m.index, end: m.index + m[0].length });
  }
  return out.map(({ start, end }) => ({ start, end, text: text.slice(start, end) }));
}

/** Each rule number a file's comments name: the number, its line, and whether it stands on or in a test. */
export function named(file, text) {
  if (!/\bM\d/.test(text)) return [];
  const testFile = /(^|\/)(tests?|test_[^/]*)(\/|\.\w+$)|_tests?\.\w+$|\.test\.\w+$|^checks\//.test(file);
  const mod = file.endsWith('.rs') ? text.search(/#\[cfg\(test\)\]\s*(?:pub\s+)?mod\s+\w+\s*\{/) : -1;
  const fns = file.endsWith('.rs') ? new Set(testNames(text).map((t) => t.name)) : new Set();
  const out = [];
  for (const c of comments(file, text)) {
    if (!file.startsWith('sim/src/demand/') && !/\bdemand-[a-z]+\.md\b/.test(c.text)) continue;
    const onTest = fns.has(/^fn\s+(\w+)/.exec(text.slice(c.end).replace(ATTRIBUTES, ''))?.[1]);
    const test = testFile || onTest || (mod >= 0 && c.start > mod);
    for (const m of c.text.matchAll(/\bM(\d{1,4})\b(?:\s*(?:[-–]|to)\s*M(\d{1,4})\b)?/g)) {
      const line = text.slice(0, c.start + m.index).split('\n').length;
      for (let n = +m[1]; n <= +(m[2] ?? m[1]); n++) out.push({ id: `M${n}`, line, test });
    }
  }
  return out;
}

function sources(root) {
  const skip = /(^|\/)(node_modules|wasm|target|venv|__pycache__|data)(\/|$)/;
  return ['sim/src', 'app/src', 'pipeline', 'checks'].flatMap((dir) => fs.existsSync(path.join(root, dir))
    ? fs.readdirSync(path.join(root, dir), { recursive: true }).map((f) => `${dir}/${f.split(path.sep).join('/')}`) : [])
    .filter((f) => /\.(rs|mjs|tsx?|py)$/.test(f) && !skip.test(f) && !/^checks\/demand-rules\./.test(f));
}

/** In Check a name must be a test, not only a word the file holds. */
function isTest({ ref, text }, name) {
  if (ref.endsWith('.rs')) return testNames(text).some((t) => t.name === name);
  if (ref.endsWith('.py')) return new RegExp(`^\\s*(?:def|class)\\s+${name}\\b`, 'm').test(text);
  return true;
}

export function count(root = TW) {
  const rows = parseDoc(fs.readFileSync(path.join(root, 'docs', 'demand-rules.md'), 'utf8'), DEMAND_PAGE);
  const ids = new Set(rows.map((r) => r.id)), test = new Set(), code = new Set(), unknown = [], dead = [];
  for (const { id, code: codeCell, check } of rows) {
    for (const [label, cell, into] of [['Code', codeCell, code], ['Check', check, test]]) {
      for (const link of cellLinks(root, cell, DEMAND_PAGE)) {
        if (!link.file) dead.push(`${id}: ${label} file ${link.ref} not found`);
        for (const { name, found } of link.file ? link.names : []) {
          if (!found) dead.push(`${id}: ${label} name ${name} not in ${link.ref}`);
          else if (label === 'Check' && !isTest(link, name)) dead.push(`${id}: Check name ${name} in ${link.ref} is not a test`);
          else into.add(id);
        }
      }
    }
  }
  for (const file of sources(root)) {
    for (const m of named(file, fs.readFileSync(path.join(root, file), 'utf8'))) {
      if (!ids.has(m.id)) unknown.push(`${file}:${m.line}: ${m.id}`);
      else (m.test ? test : code).add(m.id);
    }
  }
  const onlyCode = rows.filter((r) => !test.has(r.id) && code.has(r.id)), nothing = rows.filter((r) => !test.has(r.id) && !code.has(r.id));
  return { rules: rows.length, tested: test.size, onlyCode, nothing, dead, unknown };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const { rules, tested, onlyCode, nothing, dead, unknown } = count();
  const list = (title, lines) => { console.log(`${title}: ${lines.length}`); for (const l of lines) console.log(`  ${l}`); };
  console.log(`demand rules: ${rules}`);
  console.log(`named by a test: ${tested}`);
  console.log(`named only by code: ${onlyCode.length}${onlyCode.length ? ` (${onlyCode.map((r) => r.id).join(' ')})` : ''}`);
  list('named by nothing', nothing.map((r) => `${r.id} ${r.rule}`));
  list('names on the page that lead nowhere', dead);
  list('rule numbers in comments that are not on the page', unknown);
}
