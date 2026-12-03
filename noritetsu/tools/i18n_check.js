/*
 * The page's text by language (spec.md "Languages"): checks dist/i18n/ against the page files.
 *
 *   node tools/i18n_check.js            faults, key and word counts, each translation's progress,
 *                                       and the visitor text still written inline, per file
 *   node tools/i18n_check.js --list     the same, with each inline string as file:line
 *
 * Fails (exit 1) on:
 *   - a key the page files use that en.json lacks; a key listed twice in a file; a key not
 *     shaped `file.name`
 *   - a message, English or translated, that the page's own formatter cannot read (it runs the
 *     part of index.html between I18N-FORMAT-START and I18N-FORMAT-END)
 *   - an English key without a note in context.json, or a note or translated key English lacks
 *   - a translation whose placeholders differ from the English (missing, added, or of another
 *     kind), a select without one of the English options, or a plural option the language has
 *     no category for
 * Inline text is counted, not failed: a string that looks like visitor text and is not marked
 * `// i18n-ignore` on its line or the line above (or, in the HTML, inside translate="no").
 */
'use strict';
const fs = require('fs'), path = require('path'), vm = require('vm');

const DIST = path.join(__dirname, '..', 'dist');
const I18N_DIR = path.join(DIST, 'i18n');
const PAGE_FILES = ['index.html', 'account.js', 'share.js', 'poster.js'];
const PREFIXES = ['common', 'index', 'account', 'share', 'poster'];
const LIST = process.argv.includes('--list');

const faults = [];
const fault = m => faults.push(m);
const read = f => fs.readFileSync(f, 'utf8');

// ------------------------------------------------------------------ the page's formatter
const html = read(path.join(DIST, 'index.html'));
const scripts = [...html.matchAll(/<script>\n?([\s\S]*?)<\/script>/g)].map(m => m[1]);
const inline = scripts.sort((a, b) => b.length - a.length)[0] || '';
try { new vm.Script(inline, { filename: 'index.html inline script' }); } catch (e) { fault(`index.html: the inline script does not parse: ${e.message}`); }
const fm = /\/\* I18N-FORMAT-START[\s\S]*?\*\/([\s\S]*?)\/\* I18N-FORMAT-END \*\//.exec(inline);
if (!fm) { console.log('FAIL: no I18N-FORMAT-START ... END in index.html'); process.exit(1); }
const ctx = {};
vm.createContext(ctx);
vm.runInContext(`${fm[1]}\nthis.parse = i18nParse;`, ctx);
const parse = src => ctx.parse(src);

// ------------------------------------------------------------------ the files
function readJson(name, required) {
  const f = path.join(I18N_DIR, name);
  if (!fs.existsSync(f)) { if (required) fault(`${name} is missing`); return null; }
  const raw = read(f);
  const seen = new Set();
  for (const m of raw.matchAll(/^\s*"([^"]+)"\s*:/gm)) {
    if (seen.has(m[1]) && name !== 'glossary.json') fault(`${name}: "${m[1]}" is listed twice`);
    seen.add(m[1]);
  }
  try { return JSON.parse(raw); } catch (e) { fault(`${name} does not parse: ${e.message}`); return null; }
}
const en = readJson('en.json', true) || {};
const context = readJson('context.json', true) || {};
const glossary = readJson('glossary.json', true);

const KEY_RE = new RegExp(`^(${PREFIXES.join('|')})\\.[a-z][A-Za-z0-9]*$`);
for (const k of Object.keys(en)) if (!KEY_RE.test(k)) fault(`en.json: "${k}" is not shaped file.name (${PREFIXES.join(', ')})`);

// What a message holds: each placeholder's kind, and each select's options.
function shape(ast, out = { args: new Map(), selects: new Map(), plurals: [] }) {
  for (const x of ast) {
    if (typeof x === 'string' || x.t === '#') continue;
    const kind = x.t === 'arg' ? 'text' : x.t;
    const had = out.args.get(x.name);
    if (had && had !== kind && !(had === 'text' || kind === 'text')) out.args.set(x.name, `${had}/${kind}`);
    else if (!had || had === 'text') out.args.set(x.name, kind);
    if (x.t === 'select') out.selects.set(x.name, new Set([...(out.selects.get(x.name) || []), ...Object.keys(x.options)]));
    if (x.t === 'plural') out.plurals.push(Object.keys(x.options));
    if (x.options) for (const o of Object.values(x.options)) shape(o, out);
  }
  return out;
}
const enShape = {};
let words = 0;
const textOf = ast => ast.map(x => (typeof x === 'string' ? x : x.options ? Object.values(x.options).map(textOf).join(' ') : ' ')).join('');
for (const [k, v] of Object.entries(en)) {
  try {
    const ast = parse(v);
    enShape[k] = shape(ast);
    // Words a translator reads: a plural's or select's options each count.
    words += (textOf(ast).match(/[A-Za-z0-9][A-Za-z0-9'’-]*/g) || []).length;
  } catch (e) { fault(`en.json: "${k}" does not parse: ${e.message}`); }
}

// ------------------------------------------------------------------ keys the page uses
const used = new Map();     // key -> first file:line
const sources = {};
for (const f of PAGE_FILES) {
  const p = path.join(DIST, f);
  if (!fs.existsSync(p)) { fault(`${f} is missing`); continue; }
  sources[f] = read(p);
  const lines = sources[f].split('\n');
  lines.forEach((ln, i) => {
    const at = `${f}:${i + 1}`;
    for (const m of ln.matchAll(new RegExp(`['"\`]((?:${PREFIXES.join('|')})\\.[a-z][A-Za-z0-9]*)['"\`]`, 'g')))
      if (!/\.(js|html|json|txt|css)$/.test(m[1]) && !used.has(m[1])) used.set(m[1], at);
    // A key worked out in code (data-i18n="${...}") is caught as a quoted key above.
    for (const m of ln.matchAll(/data-i18n(?:-html|-title|-placeholder)?="([^"]+)"/g))
      if (!m[1].includes('${')) for (const k of m[1].split(/\s+/)) if (k && !used.has(k)) used.set(k, at);
  });
}
for (const [k, at] of used) if (!(k in en)) fault(`${at}: "${k}" is not in en.json`);
const unused = Object.keys(en).filter(k => !used.has(k));

// ------------------------------------------------------------------ notes
for (const k of Object.keys(en)) {
  const n = context[k];
  if (!n || (typeof n === 'string' && !n.trim())) fault(`context.json: no note for "${k}"`);
}
for (const k of Object.keys(context)) if (!(k in en)) fault(`context.json: "${k}" is not in en.json`);
if (glossary && typeof glossary !== 'object') fault('glossary.json: not an object');

// ------------------------------------------------------------------ translations
const LANG_FILES = fs.readdirSync(I18N_DIR)
  .filter(f => f.endsWith('.json') && !['en.json', 'context.json', 'glossary.json'].includes(f));
const progress = [];
for (const f of LANG_FILES) {
  const lang = f.replace(/\.json$/, '');
  const tr = readJson(f, false) || {};
  let cats;
  try { cats = new Set(new Intl.PluralRules(lang).resolvedOptions().pluralCategories); } catch (e) { cats = new Set(['other']); }
  let done = 0;
  for (const [k, v] of Object.entries(tr)) {
    if (!(k in en)) { fault(`${f}: "${k}" is not in en.json`); continue; }
    let s;
    try { s = shape(parse(v)); } catch (e) { fault(`${f}: "${k}" does not parse: ${e.message}`); continue; }
    done++;
    const e = enShape[k];
    if (!e) continue;
    for (const [name, kind] of e.args) {
      if (!s.args.has(name)) fault(`${f}: "${k}" lacks {${name}}`);
      else if (s.args.get(name) !== kind) fault(`${f}: "${k}" has {${name}} as ${s.args.get(name)}, English as ${kind}`);
    }
    for (const name of s.args.keys()) if (!e.args.has(name)) fault(`${f}: "${k}" adds {${name}}, which English lacks`);
    for (const [name, opts] of e.selects)
      for (const o of opts) if (!(s.selects.get(name) || new Set()).has(o)) fault(`${f}: "${k}" select {${name}} lacks "${o}"`);
    for (const opts of s.plurals)
      for (const o of opts) if (!o.startsWith('=') && !cats.has(o)) fault(`${f}: "${k}" plural option "${o}": ${lang} has no such category`);
  }
  progress.push(`${lang} ${done}/${Object.keys(en).length}`);
}

// ------------------------------------------------------------------ inline text
/* The string literals of a script with their lines: '...', "..." and template text (each
   ${...} a \u0000), comments and regex literals skipped. Lines marked i18n-ignore (on the line
   or the line above) are returned so the caller can skip them. */
function jsStrings(src, line0 = 1) {
  const out = [], ignore = new Set();
  let i = 0, line = line0, prev = '', word = '';
  const KW = new Set(['return', 'typeof', 'case', 'do', 'else', 'in', 'of', 'void', 'delete', 'throw', 'new', 'yield', 'await']);
  const nl = s => { for (const c of s) if (c === '\n') line++; };
  function quoted(q) {
    const start = line;
    let s = '';
    i++;
    while (i < src.length && src[i] !== q) {
      if (src[i] === '\\') { s += src[i + 1]; i += 2; continue; }
      if (src[i] === '\n') line++;
      s += src[i++];
    }
    i++;
    out.push({ s, line: start });
  }
  function template() {
    const start = line;
    let s = '';
    i++;
    while (i < src.length && src[i] !== '`') {
      if (src[i] === '\\') { s += src[i + 1]; i += 2; continue; }
      if (src[i] === '$' && src[i + 1] === '{') { i += 2; code(true); s += '\u0000'; continue; }
      if (src[i] === '\n') line++;
      s += src[i++];
    }
    i++;
    out.push({ s, line: start });
  }
  function code(inBrace) {
    let depth = 0;
    while (i < src.length) {
      const c = src[i], d = src[i + 1];
      if (c === '/' && d === '/') {
        const e = src.indexOf('\n', i);
        const text = src.slice(i, e < 0 ? src.length : e);
        if (/i18n-ignore/.test(text)) { ignore.add(line); ignore.add(line + 1); }
        i = e < 0 ? src.length : e;
        continue;
      }
      if (c === '/' && d === '*') {
        const e = src.indexOf('*/', i + 2);
        const text = src.slice(i, e < 0 ? src.length : e + 2);
        if (/i18n-ignore/.test(text)) { ignore.add(line); ignore.add(line + 1); }
        nl(text);
        i = e < 0 ? src.length : e + 2;
        continue;
      }
      if (c === "'" || c === '"') { quoted(c); prev = 'x'; word = ''; continue; }
      if (c === '`') { template(); prev = 'x'; word = ''; continue; }
      if (c === '/' && (!prev || '(,=:[!&|?{};+-*%<>~^'.includes(prev) || KW.has(word))) {
        i++;
        let cls = false;
        while (i < src.length) {
          const x = src[i];
          if (x === '\\') { i += 2; continue; }
          if (x === '\n') break;
          if (x === '[') cls = true; else if (x === ']') cls = false;
          else if (x === '/' && !cls) break;
          i++;
        }
        i++;
        while (/[a-z]/.test(src[i] || '')) i++;
        prev = 'x'; word = '';
        continue;
      }
      if (c === '{') depth++;
      if (c === '}') { if (inBrace && depth === 0) { i++; return; } depth--; }
      if (c === '\n') line++;
      if (/[A-Za-z0-9_$]/.test(c)) {
        let w = '';
        while (i < src.length && /[A-Za-z0-9_$]/.test(src[i])) w += src[i++];
        word = w; prev = 'x';
        continue;
      }
      if (!/\s/.test(c)) { prev = c; word = ''; }
      i++;
    }
  }
  code(false);
  /* A comment on a line of its own covers the statement after it: to the line closing the
     bracket that statement's first line opens (a whole constant), at that line's indent. */
  const lines = src.split('\n');
  for (const l of [...ignore]) {
    const ln = lines[l - line0];
    if (ln === undefined || !/^\s*(\/\/|\/\*|\*)/.test(ln)) continue;
    const next = lines[l + 1 - line0];
    if (!next || !/[{[(]\s*$/.test(next)) continue;
    const ind = /^\s*/.exec(next)[0].length;
    for (let k = l + 2; k - line0 < lines.length; k++) {
      ignore.add(k);
      const t = lines[k - line0];
      if (/^\s*[}\])]/.test(t) && /^\s*/.exec(t)[0].length === ind) break;
    }
  }
  return { strings: out, ignore };
}
// The page's CSS classes that are also English words, so a class list is not taken for text.
const CLASSES = new Set(['in', 'pick', 'via', 'past', 'reached', 'quiet', 'stub', 'gone', 'act', 'go', 'del', 'small',
                         'on', 'hidden', 'editing', 'over', 'ride', 'bad', 'top', 'bottom', 'more', 'also']);
// Looks like words for a visitor: two words in a row, or one capitalised word alone, once
// tags, entities and ${...} are taken out; or a title/placeholder/alt/aria-label written out.
function visitorText(s) {
  const attr = /\b(?:title|placeholder|alt|aria-label)="([^"\u0000]*[A-Za-z]{3,}[^"\u0000]*)"/.exec(s);
  if (attr) return attr[1];
  if (/^(https?:|data:|\.{0,2}\/|#|[a-z]+:\/\/)/.test(s)) return null;
  if (/^(Feature|FeatureCollection|Point|MultiPoint|LineString|MultiLineString|Polygon|MultiPolygon|Bearer|use strict|noritetsu)$/.test(s.trim())) return null;
  if (/\b(sans-serif|serif|monospace)\b/.test(s)) return null;      // a font stack
  const t = s.replace(/\b[\w-]+="[^"]*"/g, ' ').replace(/<[^>]*>/g, ' ').replace(/<\/?[a-zA-Z][\w-]*|\/?>/g, ' ')
    .replace(/&[a-z#0-9]+;/gi, ' ').replace(/\u0000/g, ' ').trim();
  if (!t) return null;
  if (/[{};=]|\w\(|\)\s*$|\bpx\b|^[.#]?[a-z-]+\s*:/.test(t)) return null;      // code, CSS
  if (t.split(/\s+/).every(w => CLASSES.has(w))) return null;      // a class list
  if (/\b[A-Za-z][a-z']+[ ,]+[a-z][a-z']+\b/.test(t)) return t;
  if (/^[A-Z][a-z]+[.!?…]?$/.test(t)) return t;
  return null;
}
const DEV = /console\.\w+\(\s*$|Error\(\s*$|\berr\(\s*$|\b(?:querySelector(?:All)?|getElementById|addEventListener|removeEventListener|classList\.\w+|getItem|setItem|removeItem|createElement|setAttribute|getAttribute|getPropertyValue|setProperty|matchMedia|postMessage|fetch|on|off)\(\s*$/;
function scanJs(file, src, line0, lines) {
  const found = [];
  const { strings, ignore } = jsStrings(src, line0);
  for (const { s, line } of strings) {
    if (ignore.has(line)) continue;
    const t = visitorText(s);
    if (!t) continue;
    // What comes just before the string on its line: a console call, an error, a DOM call.
    const head = s.slice(0, 12).replace(/\u0000[\s\S]*/, '');
    const before = ((head ? (lines[line - 1] || '').split(head)[0] : '') || '').replace(/['"`]$/, '');
    if (DEV.test(before)) continue;
    found.push({ at: `${file}:${line}`, t });
  }
  return found;
}
function scanHtml(file, src) {
  const found = [];
  const lineAt = i => src.slice(0, i).split('\n').length;
  const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);
  const stack = [];
  const re = /<!--[\s\S]*?-->|<![^>]*>|<(\/?)([a-zA-Z][a-zA-Z0-9-]*)([^>]*)>|([^<]+)|</g;
  let m;
  while ((m = re.exec(src))) {
    if (m[2]) {
      const tag = m[2].toLowerCase(), attrs = m[3] || '';
      if (m[1]) { while (stack.length && stack.pop().tag !== tag); continue; }
      // translate="no": not to be translated (language names); data-i18n-js: worded by the script.
      const off = stack.some(x => x.off) || /translate="no"|data-i18n-js/.test(attrs);
      const own = /\bdata-i18n(?:-html)?="/.test(attrs) || stack.some(x => x.own);
      for (const a of attrs.matchAll(/\b(title|placeholder|alt|aria-label)="([^"]*)"/g)) {
        const marked = a[1] === 'title' ? /data-i18n-title=/.test(attrs) : a[1] === 'placeholder' ? /data-i18n-placeholder=/.test(attrs) : false;
        if (!marked && !off && visitorText(a[2])) found.push({ at: `${file}:${lineAt(m.index)}`, t: a[2] });
      }
      if (tag === 'script' || tag === 'style') {
        const end = src.indexOf(`</${tag}>`, re.lastIndex);
        if (tag === 'script' && !/\bsrc=/.test(attrs)) {
          const body = src.slice(re.lastIndex, end);
          found.push(...scanJs(file, body, lineAt(re.lastIndex), src.split('\n')));
        }
        re.lastIndex = end + tag.length + 3;
        continue;
      }
      if (!VOID.has(tag) && !/\/\s*$/.test(attrs)) stack.push({ tag, off, own });
      continue;
    }
    if (m[4]) {
      const t = m[4].replace(/&[a-z#0-9]+;/gi, ' ').trim();
      if (!/[A-Za-z]{2,}/.test(t) || t === 'noritetsu') continue;
      if (stack.some(x => x.off || x.own)) continue;
      found.push({ at: `${file}:${lineAt(m.index)}`, t });
    }
  }
  return found;
}
const inlineFound = {};
for (const f of PAGE_FILES) {
  if (!sources[f]) continue;
  inlineFound[f] = f.endsWith('.html') ? scanHtml(f, sources[f]) : scanJs(f, sources[f], 1, sources[f].split('\n'));
}

// ------------------------------------------------------------------ report
const prefixCount = {};
for (const k of Object.keys(en)) { const p = k.split('.')[0]; prefixCount[p] = (prefixCount[p] || 0) + 1; }
console.log(`en.json: ${Object.keys(en).length} keys (${Object.entries(prefixCount).map(([p, n]) => `${p} ${n}`).join(', ')}), ${words} words`);
console.log(`context.json: ${Object.keys(context).length} notes; glossary.json: ${glossary ? (glossary.terms || []).length + ' terms' : 'none'}`);
console.log(`translations: ${progress.join(', ') || 'none yet'}`);
if (unused.length) console.log(`in en.json, not seen used (${unused.length}): ${unused.join(', ')}`);
console.log(`inline text: ${Object.entries(inlineFound).map(([f, l]) => `${f} ${l.length}`).join(', ')}`);
if (LIST) for (const l of Object.values(inlineFound)) for (const x of l) console.log(`  ${x.at}  ${JSON.stringify(x.t.slice(0, 90))}`);
if (faults.length) {
  console.log(`\nFAIL: ${faults.length}`);
  for (const f of faults) console.log(`  ${f}`);
  process.exit(1);
}
console.log('ok');
