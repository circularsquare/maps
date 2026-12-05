// T-5492: mechanical check of docs/track-rules.md (Part B rows, Part C budget). Report-only until T-5484 lands; --enforce makes
// row-quality failures and broken Code/Check links exit 1. Over-cap budget triggers never block (Part C).
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const TW = path.resolve(fileURLToPath(new URL('..', import.meta.url)));
const DOC = path.join(TW, 'docs', 'track-rules.md');
const MAX_WORDS = 30;
const EXCEPTION_REVIEW = 3;
const KINDS = ['rules', 'exceptions', 'divergences'];
const ID_KIND = { R: 'rules', E: 'exceptions', D: 'divergences' };

const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());

export function parseDoc(text) {
  const rows = [];
  const caps = {};
  for (const line of text.split(/\r?\n/)) {
    if (!line.startsWith('|')) continue;
    const c = cells(line);
    if (/^[RED]\d+$/.test(c[0]) && c.length === 5) rows.push({ id: c[0], rule: c[1], kind: c[2], code: c[3], check: c[4] });
    else if (KINDS.includes(c[0]) && c.length === 3 && /^\d+$/.test(c[2])) caps[c[0]] = Number(c[2]);
  }
  return { rows, caps };
}

export function countRows(rows) {
  const counts = { rules: 0, exceptions: 0, divergences: 0 };
  const perParent = {};
  for (const r of rows) {
    counts[ID_KIND[r.id[0]]]++;
    const m = /^exception to (R\d+)$/.exec(r.kind);
    if (m) perParent[m[1]] = (perParent[m[1]] ?? 0) + 1;
  }
  return { counts, perParent };
}

// Row quality: one short plain sentence with at most one condition, and a kind that matches the id and names a real parent.
export function rowIssues(rows) {
  const ids = new Set(rows.map((r) => r.id));
  const out = [];
  for (const r of rows) {
    const bad = (why) => out.push(`${r.id}: ${why}`);
    const words = r.rule.split(/\s+/).filter(Boolean).length;
    if (words > MAX_WORDS) bad(`rule has ${words} words (max ${MAX_WORDS})`);
    // R1 uses one ';' to join two halves of a single statement, so a second ';' is what counts as stuffing.
    if (/\.\s+[A-Z]/.test(r.rule) || (r.rule.match(/;/g) ?? []).length > 1) bad('rule is more than one sentence');
    if ((r.rule.match(/\b(when|if|unless)\b/gi) ?? []).length > 1) bad('rule has more than one condition');
    const kind = /^exception to (R\d+)$/.exec(r.kind);
    const okKind = r.id[0] === 'R' ? r.kind === 'rule' : r.id[0] === 'D' ? r.kind === 'divergence' : !!kind;
    if (!okKind) bad(`kind "${r.kind}" does not fit the id`);
    else if (kind && !ids.has(kind[1])) bad(`parent ${kind[1]} does not exist`);
  }
  return out;
}

function resolveFile(root, name) {
  const cand = name === 'walk.mjs' ? [path.join(root, 'checks', 'walk.mjs')]
    : name.startsWith('app/') ? [path.join(root, 'app', 'src', name.slice(4)), path.join(root, name)]
      : [path.join(root, 'sim', 'src', 'track', name)];
  return cand.find((f) => fs.existsSync(f) && fs.statSync(f).isFile()) ?? null;
}

// Backticked tokens: a name with a file extension starts a file; later tokens are symbols looked up in it (every `::` part).
function linksIn(root, id, cell, label) {
  if (cell.includes('(target: T-') || /^(none yet|)$/.test(cell)) return [];
  const bad = [];
  let file = null;
  let text = '';
  for (const m of cell.matchAll(/`([^`]+)`|\bwalk\.mjs\b/g)) {
    const tok = m[1] ?? m[0];
    if (/\.(rs|mjs|ts)$/.test(tok)) {
      file = resolveFile(root, tok);
      text = file ? fs.readFileSync(file, 'utf8') : '';
      if (!file) bad.push(`${id}: ${label} file ${tok} not found`);
    } else if (file) {
      const missing = tok.split('::').find((p) => !new RegExp(`\\b${p.replace(/[^\w]/g, '\\$&')}\\b`).test(text));
      if (missing !== undefined) bad.push(`${id}: ${label} symbol ${tok} not in ${path.basename(file)}`);
    }
  }
  return bad;
}

export function brokenLinks(rows, root = TW) {
  return rows.flatMap((r) => [...linksIn(root, r.id, r.code, 'Code'), ...linksIn(root, r.id, r.check, 'Check')]);
}

const target = (cap) => Math.floor(cap * 0.9);

// Pure. state.armed[kind] (default true). Over cap while armed: one trigger, then disarmed until the count is back at <= 90% of cap.
export function evaluateBudget(counts, caps, state = {}) {
  const armed = { ...(state.armed ?? {}) };
  const triggers = [];
  for (const kind of KINDS) {
    const cap = caps[kind];
    if (cap === undefined) continue;
    const n = counts[kind] ?? 0;
    const t = target(cap);
    if (n <= t) armed[kind] = true;
    else if ((armed[kind] ?? true) && n > cap) {
      triggers.push(`Rules review: ${n} of ${cap} ${kind} (target <= ${t})`);
      armed[kind] = false;
    }
  }
  return { triggers, state: { armed } };
}

export function parentTriggers(perParent) {
  return Object.entries(perParent).filter(([, k]) => k >= EXCEPTION_REVIEW).map(([p, k]) => `Rule review: ${p} has ${k} exceptions`);
}

export function checkDoc(text, root = TW) {
  const { rows, caps } = parseDoc(text);
  const { counts, perParent } = countRows(rows);
  const issues = rowIssues(rows);
  const broken = brokenLinks(rows, root);
  if (!rows.length) issues.push('no rule rows found');
  for (const k of KINDS) if (caps[k] === undefined) issues.push(`Part C has no cap for ${k}`);
  const notes = [...evaluateBudget(counts, caps).triggers, ...parentTriggers(perParent)];
  const line = `track-rules: ${KINDS.map((k) => `${counts[k]}/${caps[k] ?? '?'} ${k}`).join(', ')}; ${issues.length} row issues, ${broken.length} broken links`;
  return { counts, caps, issues, broken, notes, line };
}

// One line for agent-tree finish: the summary plus any review triggers.
export function trackRulesLine(root = TW) {
  const docFile = path.join(root, 'docs', 'track-rules.md');
  if (!fs.existsSync(docFile)) return 'track-rules: docs/track-rules.md missing';
  const r = checkDoc(fs.readFileSync(docFile, 'utf8'), root);
  return [r.line, ...r.notes].join('; ');
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const fi = args.indexOf('--file');
  const file = fi >= 0 ? path.resolve(args[fi + 1] ?? '') : DOC;
  const r = checkDoc(fs.readFileSync(file, 'utf8'));
  console.log([r.line, ...r.notes].join('; '));
  for (const m of [...r.issues, ...r.broken]) console.log(`  ${m}`);
  process.exit(args.includes('--enforce') && (r.issues.length || r.broken.length) ? 1 : 0);
}
