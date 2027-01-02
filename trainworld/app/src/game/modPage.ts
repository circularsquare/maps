// A mod's web page as text (docs/modding.md "Mods that are a web page"): taking it out of what a player pasted, and the
// check in its loops. Nothing here runs the page: that is modBox.ts.
//
// The text can be hostile and is read in the game's own page, so each pattern below always matches to its end: one that
// fails late would try again from every start and freeze the game.

import type { Node, Options, Token } from "acorn";

export const MAX_PAGE_KB = 200;
export const MAX_NAME = 80;

/** One line of at most `max` characters. */
export const oneLine = (text: string, max: number): string =>
  [...text.trim().slice(0, 10 * max).replace(/[ \p{Cc}\p{Zl}\p{Zp}]+/gu, " ")].slice(0, max).join("").trim();

const TAG = /<[a-z!]/i;

/** The page in a pasted text, alone or between an AI's ``` lines, and its `<title>` ("" without one). */
export function readPage(text: string): { name: string; page: string } | "none" | "size" {
  let page = text.trim();
  if (!page.startsWith("<")) {
    const blocks = page.split(/^[ \t]*```.*$/m).filter((b, i) => i % 2 && TAG.test(b)); // every second part is between two such lines
    if (blocks.length) page = blocks.reduce((a, b) => (b.length > a.length ? b : a)).trim();
  }
  if (!TAG.test(page)) return "none";
  if (new Blob([page]).size > MAX_PAGE_KB * 1024) return "size";
  return { name: oneLine(/<title[^>]*(?:>|$)([^<]*)/i.exec(page)?.[1] ?? "", MAX_NAME), page };
}

/** A mistake in a mod's code, with its line in the page. */
export class ModError extends Error {
  constructor(message: string, readonly line: number) { super(message); }
}

// a comment, or a script block's attributes and code; a missing end runs to the end of the text, as it does in a browser
const SCRIPTS = /<!--[^]*?(?:-->|$)|(<script\b(?:[^>"']|"[^"]*(?:"|$)|'[^']*(?:'|$))*(?:>|$))([^]*?)(?=<\/script|$)/gi;
const TYPE = /[\s"'/]type\s*=\s*["']?([^\s"'>]*)/i;
const RUNS = /(?:java|ecma|live|j)script/i;
const LOOPS = new Set(["ForStatement", "ForInStatement", "ForOfStatement", "WhileStatement", "DoWhileStatement"]);

/** The page with a check at the top of every loop in its script blocks, and a space in `i<a`, which the box would take for
 * a tag; throws a ModError for code that doesn't parse. */
export async function stopLoops(page: string): Promise<string> {
  const { parse } = await import("acorn");
  let startLine = 1, counted = 0;
  return page.replace(SCRIPTS, (all: string, tag: string | undefined, code: string, at: number) => {
    if (!tag || !code.trim()) return all;
    const type = TYPE.exec(tag)?.[1] ?? "", module = /^module$/i.test(type);
    if (type && !module && !RUNS.test(type)) return all;
    startLine += page.slice(counted, at + tag.length).match(/\r\n?|\n/g)?.length ?? 0;
    counted = at + tag.length;
    const tokens: Token[] = [];
    const options: Options = { ecmaVersion: "latest", sourceType: module ? "module" : "script", locations: true, onToken: tokens };
    try {
      return tag + checked(code, parse(code, options), tokens, startLine);
    } catch (e) {
      const { message, loc } = e as Error & { loc?: { line: number } };
      throw new ModError(message.replace(/ \(\d+:\d+\)$/, ""), startLine + (loc?.line ?? 1) - 1);
    }
  });
}

/** `$loopCheck` (mod-box.html) throws, naming the line, once a loop has held the page for too long. */
function checked(code: string, program: Node, tokens: Token[], startLine: number): string {
  const puts: [at: number, text: string][] = tokens.filter((t) => code[t.end - 1] === "<" && t.end - t.start < 3 && /[a-z]/i.test(code[t.end] ?? "")).map((t) => [t.end, " "]);
  const walk = (node: unknown) => {
    if (!node || typeof node !== "object") return;
    const { type, body, loc } = node as Partial<Node> & { body?: Node };
    if (type && LOOPS.has(type) && body) {
      const check = `$loopCheck(${startLine + loc!.start.line - 1});`;
      if (body.type === "BlockStatement") puts.push([body.start + 1, check]);
      else puts.push([body.start, "{" + check], [body.end, "}"]);
    }
    for (const child of Object.values(node)) walk(child);
  };
  walk(program);
  let out = "", from = 0;
  for (const [at, text] of puts.sort((a, b) => a[0] - b[0])) {
    out += code.slice(from, at) + text;
    from = at;
  }
  return out + code.slice(from);
}
