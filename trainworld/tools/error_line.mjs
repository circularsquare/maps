// T-8743: an error line from a published version, back to its lines of code, by the maps that release's build kept
// (pipeline/freeze.py `keep_maps`, artifacts/trainworld/release-maps/<build id>/).
//   node trainworld/tools/error_line.mjs <version or build id> '<line>'
// The line is a problem report's, with positions (File-hash.js:line:column), or a failure count's, with function names
// only (game/crashCount.ts `thrownLine`: "page error in StartLogo Wb < Ib < index Qn: ...").

import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createSourceMapper, HERE, MAPS } from './bench_gate.mjs';

// tools/ has no node_modules of its own
const { parse } = await import(pathToFileURL(join(HERE, '../app/node_modules/acorn/dist/acorn.mjs')).href);

const STORE = join(MAPS, 'artifacts/trainworld/release-maps');
const POSITION = /([^\s()@/\\]+\.m?js):(\d+):(\d+)/g;
const COUNTED = / in ((?:[\w$.-]+ )?[\w$]+(?: < (?:[\w$.-]+ )?[\w$]+)*)(?=:|$)/;

const readBuilds = () => JSON.parse(readFileSync(join(HERE, 'feedback-inbox/builds.json'), 'utf8')).builds;
const gitSource = (commit, path) => {
  try {
    return execFileSync('git', ['-C', MAPS, 'show', `${commit}:${path}`], { encoding: 'utf8', maxBuffer: 1 << 26, stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
  } catch { return null; }
};

/** The build id `version` means: itself, or the newest build of that release name (`note` says there were several). */
function buildOf(version, store, builds) {
  if (existsSync(join(store, version, 'release.json'))) return { id: version };
  const name = (s) => s.toLowerCase().replace(/^v/, '');
  const named = Object.keys(builds).filter((id) => name(builds[id]) === name(version)).sort((a, b) => parseInt(b, 36) - parseInt(a, 36));
  if (!named.length) return { id: version };
  return { id: named[0], note: named.length > 1 ? `${named.length} builds are ${builds[named[0]]}: reading the newest, ${named[0]}` : '' };
}

/** Every named function and class of a script: the name in the script, where that name is, and the text it spans. */
function namedFunctions(code) {
  let ast;
  try { ast = parse(code, { ecmaVersion: 'latest', sourceType: 'module' }); }
  catch { ast = parse(code, { ecmaVersion: 'latest', sourceType: 'script' }); }
  const out = [];
  const stack = [[ast, null]];
  while (stack.length) {
    const [node, parent] = stack.pop();
    if (/Function|^Class(Declaration|Expression)$/.test(node.type)) {
      const holder = node.id ?? (parent?.type === 'VariableDeclarator' ? parent.id
        : /^(Property|MethodDefinition|PropertyDefinition)$/.test(parent?.type) ? parent.key
          : parent?.type === 'AssignmentExpression' ? parent.left.property ?? parent.left : null);
      // a constructor is named by its class
      if (holder?.name && holder.name !== 'constructor') out.push({ name: holder.name, at: holder.start, start: node.start, end: node.end });
    }
    for (const value of Object.values(node)) {
      for (const child of Array.isArray(value) ? value : [value]) if (typeof child?.type === 'string') stack.push([child, node]);
    }
  }
  return out;
}

/** One build's scripts: positions and function names to its source. */
function reader(folder, commit, sourceLine) {
  const mapper = createSourceMapper(folder);
  const scripts = new Map();
  function script(file) {
    if (!scripts.has(file)) {
      const path = join(folder, 'assets', file);
      if (!existsSync(path) || !existsSync(`${path}.map`)) scripts.set(file, null);
      else {
        const code = readFileSync(path, 'utf8');
        const starts = [0];
        for (let i = code.indexOf('\n'); i >= 0; i = code.indexOf('\n', i + 1)) starts.push(i + 1);
        scripts.set(file, { starts, functions: namedFunctions(code), sources: JSON.parse(readFileSync(`${path}.map`, 'utf8')).sources });
      }
    }
    return scripts.get(file);
  }
  /** `fn`'s own name and where it is declared */
  function declared(file, fn) {
    const { starts } = script(file);
    const line = starts.findLastIndex((s) => s <= fn.at);
    const there = mapper.resolvePos(`assets/${file}`, line + 1, fn.at - starts[line] + 1);
    return { name: there?.name ?? fn.name, there };
  }
  /** "src/x.ts:12 in name", then that line of code where git has it */
  function place(file, there, name) {
    const where = `  ${there.source}:${there.line}${name ? ` in ${name}` : ''}`;
    // a library's source is cut to the same "src/..." as ours, and only ours is in git
    if (!script(file).sources.some((s) => s.replaceAll('\\', '/').endsWith(`/app/${there.source}`))) return [where];
    const code = sourceLine(commit, `trainworld/app/${there.source}`)?.split('\n')[there.line - 1]?.trim();
    return code ? [where, `    ${code}`] : [where];
  }
  return { mapper, script, declared, place };
}

/** What `line`, from `version`, says about the code, as lines of text. */
export function explain(version, line, { store = STORE, builds = readBuilds(), sourceLine = gitSource } = {}) {
  const { id, note } = buildOf(version, store, builds);
  const out = note ? [note] : [];
  const folder = join(store, id);
  if (!existsSync(join(folder, 'release.json'))) {
    const kept = existsSync(store) ? readdirSync(store).filter((d) => existsSync(join(store, d, 'release.json'))) : [];
    return [...out, `no maps for ${version}. Maps are kept for: ${kept.map((d) => (builds[d] ? `${d} (${builds[d]})` : d)).join(', ') || 'none yet'}.`,
      'The script itself is in the website repo\'s git history.'];
  }
  const { commit } = JSON.parse(readFileSync(join(folder, 'release.json'), 'utf8'));
  const read = reader(folder, commit, sourceLine);
  out.push(`build ${id}${builds[id] ? ` (${builds[id]})` : ''}, commit ${commit}`);

  const positions = [...line.matchAll(POSITION)];
  for (const [at, file, row, column] of positions) {
    const script = read.script(file);
    const there = script && read.mapper.resolvePos(`assets/${file}`, Number(row), Number(column));
    if (!there) { out.push(`${at}: ${script ? 'no source for that place' : 'not a script of this build'}`); continue; }
    const offset = script.starts[Number(row) - 1] + Number(column) - 1;
    const inner = script.functions.filter((f) => f.start <= offset && offset < f.end).sort((a, b) => (a.end - a.start) - (b.end - b.start))[0];
    out.push(at, ...read.place(file, there, inner && read.declared(file, inner).name));
  }
  if (positions.length) return out;

  const counted = COUNTED.exec(line)?.[1].split(' < ');
  if (!counted) return [...out, 'no position or function name in that line'];
  const files = readdirSync(join(folder, 'assets')).filter((f) => /\.m?js$/.test(f));
  let stem = '';
  for (const part of counted) {
    const words = part.split(' ');
    const name = words.pop();
    stem = words[0] ?? stem;
    const found = [];
    for (const file of files.filter((f) => f.replace(/(-[\w-]{8})?\.m?js$/, '') === stem)) {
      for (const fn of read.script(file)?.functions.filter((f) => f.name === name) ?? []) {
        const { name: own, there } = read.declared(file, fn);
        if (there) found.push(...read.place(file, there, own));
      }
    }
    out.push(`${stem} ${name}`, ...(found.length ? found : ['  no function of that name']));
  }
  return out;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [version, line] = process.argv.slice(2);
  if (!version || !line) {
    console.error("usage: node trainworld/tools/error_line.mjs <version or build id> '<line>' (single quotes, or the shell expands a $ in a minified name)");
    process.exit(2);
  }
  console.log(explain(version, line).join('\n'));
}
