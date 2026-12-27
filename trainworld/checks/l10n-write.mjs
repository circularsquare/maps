// The one writer of the flat message files, one entry to a line (l10n.mjs merge and drop). It edits lines rather than
// writing the object out again: key order, indentation, spacing and newlines stay, so two text changes don't conflict.
import { existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";

/** The 1-based numbers of the entry lines with no space after the key's colon (a translation batch's slip). */
export const gluedColons = (text) => text.split("\n").flatMap((l, i) => (/^\s*"(?:[^"\\]|\\.)*":(?=\S)/.test(l) ? [i + 1] : []));

/** The flat message files, which two branches share key by key (checks/overlap.mjs, agent-tree.mjs). */
export const isKeyed = (file) => /(?:^|\/)app\/src\/i18n\/(?:context\.json|(?:messages|sources)\/[^/]+\.json)$/.test(file);

const differs = (a, b, k) => JSON.stringify(a[k]) !== JSON.stringify(b[k]);
/** The keys added, removed or reworded between two texts of a message file. */
export function changedKeys(beforeText, afterText) {
  const a = JSON.parse(beforeText), b = JSON.parse(afterText);
  return new Set([...Object.keys(a), ...Object.keys(b)].filter((k) => differs(a, b, k)));
}
/** `theirs`' changes since `base` put into `ours`, or null when both changed one key differently or a text can't be read. */
export function mergeKeyed(base, ours, theirs) {
  if (ours === null || theirs === null) return null;
  try {
    const mine = JSON.parse(ours), add = JSON.parse(theirs), changes = {};
    const mineChanged = changedKeys(base ?? "{}", ours);
    for (const k of changedKeys(base ?? "{}", theirs)) {
      if (mineChanged.has(k) && differs(mine, add, k)) return null;
      changes[k] = add[k] ?? null;
    }
    return editText(ours, changes);
  } catch {
    return null;
  }
}

/** `changes` is {key: text, or null to take it out}. A new key goes after the key that would precede it sorted. */
export function editJson(path, changes) {
  const raw = existsSync(path) ? readFileSync(path, "utf8") : "{\n}\n";
  const text = editText(raw, changes, path);
  if (text === raw) return;
  writeFileSync(path + ".tmp", text, "utf8");
  renameSync(path + ".tmp", path);
}

function editText(raw, changes, path = "the message file") {
  const obj = JSON.parse(raw);
  const cr = raw.includes("\r\n") ? "\r" : "";
  const lines = raw.split("\n");
  const open = lines.findIndex((l) => l.trim() === "{"), close = lines.findLastIndex((l) => l.trim() === "}");
  const rows = lines.slice(open + 1, close).map((l) => {
    const m = /^([ \t]*)("(?:[^"\\]|\\.)*")/.exec(l);
    if (!m) throw new Error(`${path}: not one entry to a line: ${l}`);
    return { key: JSON.parse(m[2]), indent: m[1], text: l.replace(/,?(\r?)$/, "$1") };
  });
  const indent = rows[0]?.indent ?? "  ";
  const row = (key, value, pad, end) => ({ key, indent: pad, text: `${pad}${JSON.stringify(key)}: ${JSON.stringify(value)}${end}` });
  for (const [k, v] of Object.entries(changes)) {
    const i = rows.findIndex((r) => r.key === k);
    if (v === null) {
      if (i >= 0) rows.splice(i, 1);
    } else if (i >= 0) {
      if (obj[k] !== v) rows[i] = row(k, v, rows[i].indent, rows[i].text.endsWith("\r") ? "\r" : "");
    } else {
      let at = -1;
      for (let j = 0; j < rows.length; j++) if (rows[j].key < k && (at < 0 || rows[j].key > rows[at].key)) at = j;
      rows.splice(at + 1, 0, row(k, v, indent, cr));
    }
  }
  const body = rows.map((r, i) => (i < rows.length - 1 ? r.text.replace(/(\r?)$/, ",$1") : r.text));
  const text = [...lines.slice(0, open + 1), ...body, ...lines.slice(close)].join("\n");
  JSON.parse(text);   // never leave a broken file behind
  return text;
}
