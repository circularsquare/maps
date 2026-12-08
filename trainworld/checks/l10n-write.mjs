// The one writer of the flat message files, one entry to a line (l10n.mjs merge and drop). It edits lines rather than
// writing the object out again: key order, indentation, spacing and newlines stay, so two text changes don't conflict.
import { existsSync, readFileSync, renameSync, writeFileSync } from "node:fs";

/** The 1-based numbers of the entry lines with no space after the key's colon (a translation batch's slip). */
export const gluedColons = (text) => text.split("\n").flatMap((l, i) => (/^\s*"(?:[^"\\]|\\.)*":(?=\S)/.test(l) ? [i + 1] : []));

/** `changes` is {key: text, or null to take it out}. A new key goes after the key that would precede it sorted. */
export function editJson(path, changes) {
  const raw = existsSync(path) ? readFileSync(path, "utf8") : "{\n}\n";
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
  if (text === raw) return;
  JSON.parse(text);   // never leave a broken file behind
  writeFileSync(path + ".tmp", text, "utf8");
  renameSync(path + ".tmp", path);
}
