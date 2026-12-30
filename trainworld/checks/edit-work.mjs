// Count each edit's WASM instructions and bytes copied on the typical and the big player's save in a tree and its merge base, compare
// them, and count the lines whose times the first edit after loading changes though it is far from all of them (0 is right).
// Run: node trainworld/checks/edit-work.mjs <tree|master> [--saves typical,big]
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { execFileSync, spawnSync } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { maps } from './twpaths.mjs';
import { corePlan, pythonExe } from './cores.mjs';
import { readStamp, wasmMarkers } from './agent-tree.mjs';
import { MARK, runChild } from './lib/progress.mjs';
import { countedWasm, COUNTS_EXPORT, hasFunctionNames } from './lib/wasm-count.mjs';
import { bundleWorker, readSaveFile, runCity } from './lib/edit-steps.mjs';
import { playerSave, PLAYER_SAVES } from './lib/player-saves.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const selfFile = fileURLToPath(import.meta.url);
const WASM_REL = path.join('trainworld', 'app', 'src', 'wasm', 'track', 'sim_bg.wasm');
const SIM_JS_REL = path.join('trainworld', 'app', 'src', 'wasm', 'track', 'sim.js');
const STAMP_REL = path.join('trainworld', 'app', 'src', 'wasm', '.sim-tree');

function fail(msg) {
  console.error(msg);
  process.exit(1);
}

function git(cwd, ...args) {
  const r = spawnSync('git', ['-C', cwd, ...args], { encoding: 'utf8', windowsHide: true });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error((r.stderr || r.stdout || `git ${args[0]} failed`).trim());
  return r.stdout.trim();
}

function currentSimTree(treeDir) {
  const r = spawnSync(pythonExe(), ['trainworld/tools/agent_cargo.py', 'sim-tree'], {
    cwd: treeDir, encoding: 'utf8', windowsHide: true,
  });
  if (r.error) throw r.error;
  if (r.status !== 0) throw new Error((r.stderr || r.stdout || 'agent_cargo.py sim-tree failed').trim());
  return r.stdout.trim();
}

function fmtInstrs(n) {
  const abs = Math.abs(n);
  if (abs >= 1e9) return `${(n / 1e9).toFixed(2)}G`;
  if (abs >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (abs >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

function fmtBytes(n) {
  const abs = Math.abs(n);
  if (abs >= 1e6) return `${(n / 1e6).toFixed(1)} MB`;
  if (abs >= 1e3) return `${(n / 1e3).toFixed(1)} KB`;
  return `${n} B`;
}

function fmtPct(p) {
  return p > 0 ? `+${p}%` : `${p}%`;
}

function pad(s, w, right = false) {
  return right ? s.padStart(w) : s.padEnd(w);
}

// App changes can alter the calls even for identical WASM. Key the baseline
// on the actual worker bundle, glue, save and counting code used by this child.
function baselineKey(wasmBytes, glue, savePath, output) {
  const hash = createHash('sha256');
  const add = (value) => hash.update(String(Buffer.byteLength(value)) + ':').update(value);
  add(process.version);
  add(wasmBytes);
  for (const file of [glue, savePath, selfFile, path.join(here, 'lib/edit-steps.mjs'), path.join(here, 'lib/wasm-count.mjs')]) {
    add(fs.readFileSync(file));
  }
  for (const part of output) {
    add(part.fileName);
    add(part.type === 'chunk' ? part.code : part.source);
  }
  return hash.digest('hex');
}

async function runChildMode(wasmDir, outFile, save, baseline) {
  const realNow = performance.now.bind(performance);
  const t0 = realNow();
  const appDir = path.resolve('trainworld', 'app');
  const wasmBytes = fs.readFileSync(path.join(wasmDir, WASM_REL));
  const glue = path.join(wasmDir, SIM_JS_REL);
  const { mod, output } = await bundleWorker(appDir);
  const savePath = playerSave(save);
  const cache = path.join(maps(), 'artifacts', 'trainworld', 'edit-work', 'cache', save + '.json');
  const key = baseline && baselineKey(wasmBytes, glue, savePath, output);
  if (baseline && fs.existsSync(cache)) {
    const saved = JSON.parse(fs.readFileSync(cache, 'utf8'));
    if (saved.key === key) {
      console.log(`${MARK}reusing base counts`);
      fs.writeFileSync(outFile, JSON.stringify({ ...saved, elapsedMs: Math.round(realNow() - t0) }));
      return;
    }
  }
  const { wasm: instWasm, names, slotCount } = countedWasm(wasmBytes);
  console.log(`${MARK}rewrote WASM (${slotCount - 1} fns)`);

  const { saveBytes, loadLevel } = readSaveFile(savePath);

  // Fix performance.now before running WASM so timing calls inside sim stay deterministic.
  Object.defineProperty(globalThis.performance, 'now', { value: () => 1000, configurable: true });

  const simMod = await import(pathToFileURL(glue).href);
  const exports = await simMod.default({ module_or_path: instWasm });
  const counts = new BigUint64Array(exports[COUNTS_EXPORT].buffer, 0, slotCount * 2);

  const steps = [];
  let stepIdx = 0, first = null, nextClick = null;
  runCity({
    TrackApi: simMod.TrackApi,
    saveBytes,
    loadLevel,
    mod,
    playerSave: { onFirst: (r) => { first = r; }, onRows: (r) => { nextClick = r; } },
    measure: (name, fn) => {
      console.log(`${MARK}step ${++stepIdx} (${name})`);
      counts.fill(0n);
      fn();
      const funcs = {};
      let instrs = 0, bytes = 0;
      for (let i = 1; i < slotCount; i++) {
        const ins = Number(counts[i * 2]);
        const byt = Number(counts[i * 2 + 1]);
        if (ins || byt) {
          funcs[names[i]] = [ins, byt];
          instrs += ins;
          bytes += byt;
        }
      }
      steps.push({ name, instrs, bytes, funcs });
    },
  });

  const elapsedMs = Math.round(realNow() - t0);
  const result = JSON.stringify({
    key,
    elapsedMs,
    first,
    nextClick,
    slotNames: names.slice(1),
    steps,
  });
  fs.writeFileSync(outFile, result);
  if (baseline) {
    fs.mkdirSync(path.dirname(cache), { recursive: true });
    const tmp = cache + '.' + process.pid;
    fs.writeFileSync(tmp, result);
    fs.renameSync(tmp, cache);
  }
}

function compareRuns(base, head) {
  if (base.steps.length !== head.steps.length) {
    throw new Error(`Step count mismatch: base ${base.steps.length} vs tree ${head.steps.length}`);
  }
  const baseNames = new Set(base.slotNames);
  const headNames = new Set(head.slotNames);

  const stepDiffs = [];
  const fnBest = new Map(); // fn -> { name, step, share, dI, dB, status }

  for (let i = 0; i < base.steps.length; i++) {
    const a = base.steps[i], b = head.steps[i];
    if (a.name !== b.name) throw new Error(`Step name mismatch at ${i}: ${a.name} vs ${b.name}`);
    const dI = b.instrs - a.instrs;
    const dB = b.bytes - a.bytes;
    const pctI = a.instrs > 0 ? Math.round((dI / a.instrs) * 100) : (b.instrs > 0 ? 100 : 0);
    const pctB = a.bytes > 0 ? Math.round((dB / a.bytes) * 100) : (b.bytes > 0 ? 100 : 0);
    const stepFuncs = [];
    const fns = new Set([...Object.keys(a.funcs), ...Object.keys(b.funcs)]);
    for (const fn of fns) {
      const [ai, ab] = a.funcs[fn] ?? [0, 0];
      const [bi, bb] = b.funcs[fn] ?? [0, 0];
      const fdi = bi - ai, fdb = bb - ab;
      if (fdi === 0 && fdb === 0) continue;
      const status = !baseNames.has(fn) ? 'new' : !headNames.has(fn) ? 'gone' : '';
      stepFuncs.push({
        name: fn,
        baseInstrs: ai, treeInstrs: bi, dI: fdi,
        baseBytes: ab, treeBytes: bb, dB: fdb,
        ...(status ? { status } : {}),
      });
      const share = a.instrs > 0 ? (fdi / a.instrs) * 100 : 0;
      const byteShare = a.bytes > 0 ? (fdb / a.bytes) * 100 : 0;
      const score = Math.abs(share) > 0 ? Math.abs(share) : Math.abs(byteShare) * 0.01;
      const prev = fnBest.get(fn);
      if (!prev || score > prev.score) {
        fnBest.set(fn, { name: fn, step: a.name, share, dI: fdi, dB: fdb, score, status });
      }
    }
    stepFuncs.sort((x, y) => Math.abs(y.dI) - Math.abs(x.dI) || Math.abs(y.dB) - Math.abs(x.dB));
    stepDiffs.push({
      name: a.name,
      baseInstrs: a.instrs, treeInstrs: b.instrs, dI, pctI,
      baseBytes: a.bytes, treeBytes: b.bytes, dB, pctB,
      funcs: stepFuncs,
    });
  }

  const changedSteps = stepDiffs
    .filter((s) => s.pctI !== 0 || s.pctB !== 0)
    .sort((x, y) => Math.max(Math.abs(y.pctI), Math.abs(y.pctB)) - Math.max(Math.abs(x.pctI), Math.abs(x.pctB)));

  const lessFns = [...fnBest.values()]
    .filter((f) => f.dI < 0 || (f.dI === 0 && f.dB < 0))
    .sort((x, y) => x.share - y.share || x.dB - y.dB);
  const moreFns = [...fnBest.values()]
    .filter((f) => f.dI > 0 || (f.dI === 0 && f.dB > 0))
    .sort((x, y) => y.share - x.share || y.dB - x.dB);

  const lessI = stepDiffs.filter((s) => s.pctI < 0);
  const moreI = stepDiffs.filter((s) => s.pctI > 0);
  const lessB = stepDiffs.filter((s) => s.pctB < 0);
  const moreB = stepDiffs.filter((s) => s.pctB > 0);
  const mostLess = [...lessI].sort((x, y) => x.pctI - y.pctI)[0] ?? null;
  const mostMore = [...moreI].sort((x, y) => y.pctI - x.pctI)[0] ?? null;
  const mostLessB = [...lessB].sort((x, y) => x.pctB - y.pctB)[0] ?? null;
  const mostMoreB = [...moreB].sort((x, y) => y.pctB - x.pctB)[0] ?? null;

  return { stepDiffs, changedSteps, lessFns, moreFns, lessI, moreI, lessB, moreB, mostLess, mostMore, mostLessB, mostMoreB };
}

function printReport({ save, first, nextClick, baseCommit, treeLabel, treeCommit, totalSec, nSteps, cmp, outPath }) {
  const lines = [];
  lines.push(`Edit work on the ${save} save: base ${baseCommit} -> ${treeLabel} ${treeCommit}   (${nSteps} steps, ${totalSec} s)`);
  lines.push(`First edit after loading, far from every line: times changed on ${first.base.retimed} of ${first.base.lines} lines in base, ${first.tree.retimed} of ${first.tree.lines} in ${treeLabel} (0 is right)`);
  const rowsRead = ({ noted, read, left }) => `${read} lines read and ${left} left of ${noted} noted`;
  lines.push(`A stop click right after another: ${rowsRead(nextClick.base)} in base, ${rowsRead(nextClick.tree)} in ${treeLabel}`);

  if (cmp.changedSteps.length) {
    lines.push('Steps that changed          instructions              bytes copied');
    const shown = cmp.changedSteps.slice(0, 8);
    for (const s of shown) {
      const iStr = `${fmtInstrs(s.baseInstrs)} -> ${fmtInstrs(s.treeInstrs)}  ${fmtPct(s.pctI)}`;
      const bStr = `${fmtBytes(s.baseBytes)} -> ${fmtBytes(s.treeBytes)}  ${fmtPct(s.pctB)}`;
      lines.push(`  ${pad(s.name, 24)}  ${pad(iStr, 24)}  ${bStr}`);
    }
    if (cmp.changedSteps.length > 8) {
      lines.push(`  and ${cmp.changedSteps.length - 8} more`);
    }
  }

  const fmtFnLine = (f) => {
    const shareStr = f.share !== 0
      ? `${f.share > 0 ? '+' : ''}${Math.round(f.share)}% of ${f.step}`
      : `${f.dI > 0 ? '+' : ''}${fmtInstrs(f.dI)} in ${f.step}`;
    const bStr = f.dB !== 0 ? `  ${f.dB > 0 ? '+' : ''}${fmtBytes(f.dB)}` : '';
    const tag = f.status ? `  [${f.status}]` : '';
    const shortName = f.name.length > 42 ? '…' + f.name.slice(-41) : f.name;
    return `  ${pad(shortName, 42)}  ${pad(shareStr, 26)}${bStr}${tag}`;
  };

  if (cmp.lessFns.length) {
    lines.push('Functions doing less (share of the step where it changed most; 6 at most)');
    for (const f of cmp.lessFns.slice(0, 6)) lines.push(fmtFnLine(f));
  }
  if (cmp.moreFns.length) {
    lines.push('Functions doing more (6 at most; "new" or "gone" where only one build has it)');
    for (const f of cmp.moreFns.slice(0, 6)) lines.push(fmtFnLine(f));
  }

  lines.push(`All of it: ${outPath}`);
  if (!cmp.lessI.length && !cmp.moreI.length && !cmp.lessB.length && !cmp.moreB.length) {
    lines.push(`VERDICT: same work in all ${nSteps} steps.`);
  } else if (!cmp.lessI.length && !cmp.moreI.length) {
    const mlb = cmp.mostLessB ? ` (most: ${cmp.mostLessB.name} ${cmp.mostLessB.pctB}%)` : '';
    const mmb = cmp.mostMoreB ? ` (most: ${cmp.mostMoreB.name} +${cmp.mostMoreB.pctB}%)` : '';
    lines.push(`VERDICT: bytes copied less in ${cmp.lessB.length} of ${nSteps} steps${mlb}, more in ${cmp.moreB.length}${mmb}; instructions same in all ${nSteps}.`);
  } else {
    const ml = cmp.mostLess ? ` (most: ${cmp.mostLess.name} ${cmp.mostLess.pctI}%)` : '';
    const mm = cmp.mostMore ? ` (most: ${cmp.mostMore.name} +${cmp.mostMore.pctI}%)` : '';
    lines.push(`VERDICT: less work in ${cmp.lessI.length} of ${nSteps} steps${ml}, more in ${cmp.moreI.length}${mm}. Bytes copied: less in ${cmp.lessB.length}, more in ${cmp.moreB.length}.`);
  }
  console.log(lines.join('\n'));
}

async function main() {
  const args = process.argv.slice(2);
  if (args[0] === '--child' || args[0] === '--base-child') {
    if (args.length !== 4) fail('Usage: edit-work.mjs --child <wasmDir> <outJson> <save>');
    return runChildMode(args[1], args[2], args[3], args[0] === '--base-child');
  }
  const saves = args[1] === '--saves' && args.length === 3 ? args[2].split(',') : args.length === 1 ? Object.keys(PLAYER_SAVES) : [];
  if (!saves.length || args[0].startsWith('-') || saves.some((s) => !(s in PLAYER_SAVES))) {
    fail(`Usage: node trainworld/checks/edit-work.mjs <tree|master> [--saves ${Object.keys(PLAYER_SAVES)}]`);
  }

  const target = args[0];
  const mapsRoot = maps();
  const isSelf = target === 'master';
  const treeDir = isSelf
    ? mapsRoot
    : (fs.existsSync(path.join(target, '.git')) ? path.resolve(target) : path.join(mapsRoot, '.tw-trees', target));
  const treeLabel = isSelf ? 'master' : path.basename(treeDir);

  if (!fs.existsSync(path.join(treeDir, '.git'))) {
    fail(`Tree not found: ${treeDir}`);
  }

  // 1. Validate master's WASM build.
  if (wasmMarkers().length) {
    fail("Main tree's WASM rebuild is in progress; wait for it to finish.");
  }
  const master = git(mapsRoot, 'rev-parse', 'master');
  const masterSim = git(mapsRoot, 'rev-parse', master + ':trainworld/sim');
  const stamp = readStamp();
  if (!stamp || stamp.sim !== masterSim) {
    fail("Main tree's WASM is missing or stale. Rebuild it with:\n  node trainworld/checks/agent-tree.mjs wasm");
  }
  const masterWasmPath = path.join(mapsRoot, WASM_REL);
  if (!fs.existsSync(masterWasmPath)) {
    fail("Main tree's track WASM is missing. Rebuild it with:\n  node trainworld/checks/agent-tree.mjs wasm");
  }
  const masterWasmBytes = fs.readFileSync(masterWasmPath);
  if (!hasFunctionNames(masterWasmBytes)) {
    fail("Main tree's track WASM has no function names (shipped build). Rebuild the light build with:\n  node trainworld/checks/agent-tree.mjs wasm");
  }

  // 2. Validate tree's WASM build (when not comparing master to itself).
  const mergeBase = isSelf ? master : git(treeDir, 'merge-base', 'HEAD', master);
  const baseCommit = git(treeDir, 'rev-parse', '--short', mergeBase);
  let treeCommit = baseCommit;
  if (!isSelf) {
    treeCommit = git(treeDir, 'rev-parse', '--short', 'HEAD');
    const treeWasmPath = path.join(treeDir, WASM_REL);
    if (!fs.existsSync(treeWasmPath)) {
      fail(`Tree ${treeLabel} has no track WASM. Build it with:\n  venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`);
    }
    const stampPath = path.join(treeDir, STAMP_REL);
    const recordedSim = fs.existsSync(stampPath) ? fs.readFileSync(stampPath, 'utf8').trim() : '';
    const liveSim = currentSimTree(treeDir);
    if (!recordedSim || recordedSim !== liveSim) {
      fail(`Tree ${treeLabel}'s WASM stamp (.sim-tree) does not match its current sim/. Rebuild it with:\n  venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`);
    }
    const treeWasmBytes = fs.readFileSync(treeWasmPath);
    if (!hasFunctionNames(treeWasmBytes)) {
      fail(`Tree ${treeLabel}'s track WASM has no function names (shipped build). Rebuild the light build with:\n  venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`);
    }
    // Only the app can come from the archive. The base borrows master's compiled sim and glue.
    const simChange = git(treeDir, 'diff', '--name-only', mergeBase, master, '--', 'trainworld/sim');
    if (simChange) {
      fail(`Tree ${treeLabel} branched from an older sim/ than master (${simChange.split('\n')[0]}). Rebase and rebuild first:\n  node trainworld/checks/agent-tree.mjs rebase ${treeLabel}\n  venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`);
    }
    // (each child bundles its own tree's app/, so the same WASM alone can still do other work)
    if (masterWasmBytes.equals(treeWasmBytes)
        && !git(treeDir, 'diff', '--name-only', mergeBase, '--', 'trainworld/app')
        && !git(treeDir, 'ls-files', '--others', '--exclude-standard', '--', 'trainworld/app')) {
      console.log('same build: nothing to compare');
      return;
    }
  }

  // 3. Claim cores (asks for 3, takes 2) and run both children side by side.
  corePlan();
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'tw-editwork-'));
  const baseDir = mergeBase === master ? mapsRoot : tmpDir;
  const modules = path.join(tmpDir, 'trainworld/app/node_modules');
  try {
    if (baseDir === tmpDir) {
      git(mapsRoot, 'archive', '--output=' + path.join(tmpDir, 'app.tar'), mergeBase, 'trainworld/app');
      execFileSync('tar', ['-xf', 'app.tar'], { cwd: tmpDir, windowsHide: true });
      fs.symlinkSync(path.join(mapsRoot, 'trainworld/app/node_modules'), modules, 'junction');
    }
    for (const save of saves) await compareOn(save, { tmpDir, mapsRoot, baseDir, treeDir, treeLabel, baseCommit, treeCommit });
  } finally {
    if (fs.lstatSync(modules, { throwIfNoEntry: false })?.isSymbolicLink()) fs.unlinkSync(modules);
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

async function compareOn(save, { tmpDir, mapsRoot, baseDir, treeDir, treeLabel, baseCommit, treeCommit }) {
  playerSave(save);   // (fetched here, so the two children don't both write it)
  const t0 = performance.now();
  const baseOut = path.join(tmpDir, 'base.json');
  const treeOut = path.join(tmpDir, 'tree.json');
  const [rBase, rTree] = await Promise.all([
    runChild(`base ${baseCommit}, ${save}`, process.execPath, [selfFile, '--base-child', mapsRoot, baseOut, save], { cwd: baseDir }),
    runChild(`${treeLabel}, ${save}`, process.execPath, [selfFile, '--child', treeDir, treeOut, save], { cwd: treeDir }),
  ]);
  if (rBase.code !== 0) throw new Error(`base child failed (exit ${rBase.code}):\n${rBase.out.trim()}`);
  if (rTree.code !== 0) throw new Error(`${treeLabel} child failed (exit ${rTree.code}):\n${rTree.out.trim()}`);

  const baseData = JSON.parse(fs.readFileSync(baseOut, 'utf8'));
  const treeData = JSON.parse(fs.readFileSync(treeOut, 'utf8'));
  const totalSec = Math.round((performance.now() - t0) / 1000);
  const cmp = compareRuns(baseData, treeData);
  const first = { base: baseData.first, tree: treeData.first }, nextClick = { base: baseData.nextClick, tree: treeData.nextClick };

  const outDir = path.join(mapsRoot, 'artifacts', 'trainworld', 'edit-work');
  fs.mkdirSync(outDir, { recursive: true });
  const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const outPath = path.join(outDir, `${treeLabel}-${save}-${ts}.json`);
  fs.writeFileSync(outPath, JSON.stringify({
    save, first, nextClick, baseCommit, treeLabel, treeCommit, totalSec,
    baseElapsedMs: baseData.elapsedMs,
    treeElapsedMs: treeData.elapsedMs,
    steps: cmp.stepDiffs,
    lessFns: cmp.lessFns,
    moreFns: cmp.moreFns,
  }, null, 2));

  printReport({ save, first, nextClick, baseCommit, treeLabel, treeCommit, totalSec, nSteps: cmp.stepDiffs.length, cmp, outPath });
}

await main();
