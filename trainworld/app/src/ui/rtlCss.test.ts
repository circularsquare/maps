// T-5404: the style files (style*.css) mirror for Arabic in one of two ways per rule: the base rule in logical terms (start, end,
// inline), or physical terms with a `:root[dir="rtl"]` copy that swaps them. Both on one selector flips it twice,
// which is how the schedule's and ledger's columns lost their gaps. Every override is checked against every base
// rule with its selector, so the whole class is covered, not the reported tables.
// Run with: npx vite-node src/ui/rtlCss.test.ts
import card from "./loading-card.css?raw";
import base1 from "./style.css?raw";
import base2 from "./style-inspector.css?raw";
import base3 from "./style-main.css?raw";
import base4 from "./style-screens.css?raw";

const style = [card, base1, base2, base3, base4].join("\n");

function assert(cond: unknown, msg: string): asserts cond {
  if (!cond) throw new Error(msg);
}

const css = style.replace(/\/\*[\s\S]*?\*\//g, "");

/** every innermost rule (inside @media and @container too) as its selectors and declarations */
function rules(src: string): { sels: string[]; decls: Map<string, string> }[] {
  const out: { sels: string[]; decls: Map<string, string> }[] = [];
  const re = /([^{}]+)\{([^{}]*)\}/g;
  for (let m; (m = re.exec(src)); ) {
    const head = m[1].trim().replace(/^@[^{]*$/, "");
    if (!head || head.startsWith("@") || /^(from|to|\d+%)/.test(head)) continue;
    const decls = new Map<string, string>();
    for (const d of m[2].split(";")) {
      const i = d.indexOf(":");
      if (i > 0) decls.set(d.slice(0, i).trim(), d.slice(i + 1).trim());
    }
    out.push({ sels: head.split(/,(?![^(]*\))/).map((s) => s.trim().replace(/\s+/g, " ")), decls });
  }
  return out;
}

/** the side an override flips, by the property family it sets */
const FAMILY: [RegExp, RegExp][] = [
  [/^margin(-left|-right)?$/, /^margin-inline/],
  [/^padding(-left|-right)?$/, /^padding-inline/],
  [/^(left|right|inset)$/, /^inset-inline/],
  [/^text-align$/, /^text-align$/],
];
const logical = (prop: string, v: string) => (prop === "text-align" ? /^(start|end)\b/.test(v) : true);

const all = rules(css);
const RTL = ':root[dir="rtl"] ';
const base = new Map<string, Map<string, string>[]>();
for (const r of all) for (const s of r.sels) if (!s.startsWith(RTL)) base.set(s, [...(base.get(s) ?? []), r.decls]);

let overrides = 0;
const bad: string[] = [];
for (const r of all) {
  for (const s of r.sels) {
    if (!s.startsWith(RTL)) continue;
    overrides++;
    const plain = s.slice(RTL.length);
    for (const prop of r.decls.keys()) {
      const fam = FAMILY.find(([phys]) => phys.test(prop));
      if (!fam) continue;
      for (const d of base.get(plain) ?? []) {
        for (const [bp, bv] of d) if (fam[1].test(bp) && logical(bp, bv)) bad.push(`${s} { ${prop} } over a logical base ${bp}: ${bv}`);
      }
    }
  }
}
assert(overrides > 50, `found only ${overrides} RTL overrides: the parse no longer reads style.css`);
assert(!bad.length, "an RTL override on a rule already in logical terms flips it twice:\n" + bad.join("\n"));

// the figure tables and row figures are logical, with no override of their own
for (const sel of ["table.sched", "table.ledger", ".rows .val"]) {
  for (const r of all) for (const s of r.sels) {
    if (!s.includes(sel)) continue;
    assert(!s.startsWith(RTL), `${s}: ${sel} mirrors by logical properties, not an RTL override`);
    for (const [p, v] of r.decls) assert(!/^(padding|margin)-(left|right)$/.test(p) && !(p === "text-align" && /^(left|right)$/.test(v)), `${s} { ${p}: ${v} } is physical`);
  }
}

// an SVG's text is placed for left to right whatever the page's direction
assert(all.some((r) => r.sels.includes("svg") && r.decls.get("direction") === "ltr"), "svg { direction: ltr } is gone");
assert(!all.some((r) => r.sels.some((s) => /\bsvg\b/.test(s)) && r.decls.get("direction") === "rtl"), "an SVG is given direction: rtl");

console.log(`rtlCss: ${overrides} RTL overrides, none over a logical base; figure tables logical; svg ltr`);
