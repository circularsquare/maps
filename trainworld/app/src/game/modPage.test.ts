// docs/modding.md "Mods that are a web page": which page is read, and the check in every loop.
import { ModError, readPage, stopLoops } from "./modPage";

function same(got: unknown, want: unknown, what: string) {
  if (got !== want) throw new Error(`${what}\n got  ${got}\n want ${want}`);
}
const C = "$loopCheck(1);";
const script = async (code: string, tag = "<script>") => {
  const page = await stopLoops(`<p>a</p>${tag}${code}</script>`);
  return page.slice(`<p>a</p>${tag}`.length, -"</script>".length);
};
const mistake = (page: string) => stopLoops(page).then(() => "none", (e) => e instanceof ModError ? `${e.message} at ${e.line}` : String(e));

for (const head of ["for(;;)", "for(k in o)", "for(const k of o)", "while(x)"]) {
  same(await script(`${head}{f()}`), `${head}{${C}f()}`, "with braces");
  same(await script(`${head} f()\ng()`), `${head} {${C}f()}\ng()`, "without braces");
  same(await script(`${head};`), `${head}{${C};}`, "no body");
  same(await script(`${head}for(;;)f()`), `${head}{${C}for(;;){${C}f()}}`, "nested, without braces");
  same(await script(`${head}{${head}{}}`), `${head}{${C}${head}{${C}}}`, "nested, with braces");
}
same(await script("do{f()}while(x)"), `do{${C}f()}while(x)`, "do with braces");
same(await script("do f(); while(x)"), `do {${C}f();} while(x)`, "do without braces");
same(await script("async()=>{for await(const k of o)f()}"), `async()=>{for await(const k of o){${C}f()}}`, "for await");
same(await script("const f=()=>{class A{static{while(1);}}}"), `const f=()=>{class A{static{while(1){${C};}}}}`, "a loop deep inside");

const plain = "let a = 1; // for(;;)\n[1].map((x) => x);\nconst s = 'while(1);'";
same(await script(plain), plain, "no loops");
same(await script("if(i<a && 1<<b)s='<a href>'+`<a ${i<a }`;/<a /"), "if(i< a && 1<< b)s='<a href>'+`<a ${i< a }`;/<a /", "a comparison that reads like a tag");
const module = "import x from 'x'\nawait x";
same(await script(`${module};while(1);`, "<script type=module>"), `${module};while(1){$loopCheck(2);;}`, "a module");
same(await script("for(;;);", `<SCRIPT data-a=">" type='text/javascript'>`), `for(;;){${C};}`, "a named type");
same(await script("for(;;);", `<script type="text/jscript">`), `for(;;){${C};}`, "an old type");
for (const type of ["application/json", "importmap", "text/template"]) same(await script("{for(;;);", `<script type="${type}">`), "{for(;;);", type);
same(await stopLoops("<!-- <script>for(;;)</script> --><p>"), "<!-- <script>for(;;)</script> --><p>", "a comment");
same(await stopLoops("<script>for(;;);"), `<script>for(;;){${C};}`, "no end tag");

same(await stopLoops("<p>\r\n<script>\r\nfor(;;);</script>\n<script>for(;;);</script>"),
  "<p>\r\n<script>\r\nfor(;;){$loopCheck(3);;}</script>\n<script>for(;;){$loopCheck(4);;}</script>", "a loop's line in the page");

same(await mistake("<title>a</title>\n<script>\nlet a\nlet b = ;\n</script>"), "Unexpected token at 4", "a mistake's line");
same(await mistake("<script>let a</script>\r\n<script>await 1</script>").then((t) => t.endsWith("at 2")), true, "await outside a module");

const page = "<!doctype html><title> Sad\n stations </title><script>const t = `\n```\n`</script>";
const read = (text: string) => { const r = readPage(text); return typeof r === "string" ? r : `${r.name}|${r.page}`; };
same(read(page), `Sad stations|${page}`, "a page alone");
same(read("Here it is!\n\n```html\n<title>B</title><p>b\n```\nPut it in <b>Mods</b>."), "B|<title>B</title><p>b", "an answer with chat around it");
same(read("Run `npm` first:\n```sh\nnpm\n```\n```\n<p>c\n```"), "|<p>c", "the block that holds a page");
same(read("```html\n<p>cut off"), "|<p>cut off", "an answer that was cut off");
same(read("make me a mod"), "none", "no page");
same(read("<p>" + "é".repeat(103_000)), "size", "too large");
same(read(`<title>${"x".repeat(200)}</title>`).split("|")[0].length, 80, "a long name");

// hostile text must not hold the page: each of these took seconds to minutes with a pattern that could fail late
for (const part of ["<script ", "<script>", "<!--", "<title", "<script a=\"", "```\n", " type"]) {
  const text = "<p>" + part.repeat(Math.floor(200_000 / part.length)), t = performance.now();
  readPage(text);
  await stopLoops(text).catch(() => {});
  if (performance.now() - t > 1500) throw new Error(`${JSON.stringify(part)} repeated took ${Math.round(performance.now() - t)} ms`);
}
