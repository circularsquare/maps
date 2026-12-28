// T-5270 stage 1: non-destructively convert legacy unfaced anchor stations in `.save` files
// to faced platforms (T-5226) using the track WASM (`TrackApi.upgrade_all_legacy_stations`),
// writing `*-converted.save` copies into `artifacts/trainworld/perfbench/saves/` and verifying
// each converted save reloads cleanly with 0 errors.
//
// Usage:
//   node trainworld/tools/convert_legacy_saves.mjs [--out <dir>] [--dry-run] [--json] [file.save ...]
//
// With no positional files, converts `artifacts/trainworld/saves/T-007-real-nyc.save` and every `*.save` in
// `artifacts/trainworld/perfbench/saves/` (excluding `*-converted.save`).

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gunzipSync, gzipSync } from 'node:zlib';
import init, { TrackApi } from '../app/src/wasm/track/sim.js';

const TW = fileURLToPath(new URL('..', import.meta.url));
const TREE = fileURLToPath(new URL('../..', import.meta.url));
const DEFAULT_SAVES_DIR = join(TREE, 'artifacts', 'trainworld', 'perfbench', 'saves');
const REAL_NYC = join(TREE, 'artifacts', 'trainworld', 'saves', 'T-007-real-nyc.save');
const WASM_PATH = new URL('../app/src/wasm/track/sim_bg.wasm', import.meta.url);

// Match sim/src/track/wasm/world_data.rs (`FrameKind::Merc = 2`) and app/src/workers/infoRows.ts.
const MERCATOR_FRAME = 2;
const NODE_INFO_STRIDE = 10;
const LINE_INFO_STRIDE = 26;

let wasmReady = false;
async function ensureWasm() {
  if (wasmReady) return;
  await init({ module_or_path: readFileSync(WASM_PATH) });
  wasmReady = true;
}

/** Decode a `.save` buffer (`gzip(TWG1 + u32LE headerLen + JSON header + track bytes)`). */
export function decodeSaveBuffer(buf) {
  const raw = gunzipSync(buf);
  if (raw.length < 8 || raw.subarray(0, 4).toString('latin1') !== 'TWG1') {
    throw new Error('not a TWG1 save');
  }
  const headerLen = raw.readUInt32LE(4);
  if (8 + headerLen > raw.length) {
    throw new Error(`truncated header (${headerLen} bytes)`);
  }
  const header = JSON.parse(raw.subarray(8, 8 + headerLen).toString('utf8'));
  const track = raw.subarray(8 + headerLen);
  return { header, track };
}

/** Encode a `.save` buffer with the same TWG1 layout as `app/src/workers/saveFile.ts`. */
export function encodeSaveBuffer(header, track) {
  const headerBuf = Buffer.from(JSON.stringify(header), 'utf8');
  const prefix = Buffer.alloc(8);
  prefix.write('TWG1', 0, 'latin1');
  prefix.writeUInt32LE(headerBuf.length, 4);
  return gzipSync(Buffer.concat([prefix, headerBuf, Buffer.from(track)]));
}

function lineCounts(api) {
  const info = api.lines_info();
  let total = 0;
  let ok = 0;
  for (let i = 0; i < info.length; i += LINE_INFO_STRIDE) {
    total++;
    if (info[i + 2] !== 0) ok++;
  }
  return { total, ok, broken: total - ok };
}

/** Collect any remaining legacy station nodes and why `upgrade_legacy_station` refuses each. */
function inspectRemainingLegacy(api) {
  const ni = api.nodes_info();
  const remaining = [];
  for (let i = 0; i < ni.length; i += NODE_INFO_STRIDE) {
    const id = ni[i] | 0;
    if (!api.station_legacy(id)) continue;
    const name = api.node_name(id) || `#${id}`;
    // `upgrade_legacy_station` rolls back on refusal and populates `issue_kinds()`.
    const rc = api.upgrade_legacy_station(id);
    const reason = rc === 0 ? 'upgraded-on-retry' : (api.issue_kinds().replace(/\n/g, ', ') || `code=${rc}`);
    remaining.push({ node: id, name, reason });
  }
  return remaining;
}

/** Convert one `.save` file into `<outDir>/<stem>-converted.save` and verify it reloads cleanly. */
export async function convertSaveFile(inPath, outDir, { dryRun = false } = {}) {
  await ensureWasm();
  const absIn = resolve(inPath);
  const name = basename(absIn);
  const stem = name.endsWith('.save') ? name.slice(0, -5) : name;
  const outPath = resolve(outDir, `${stem}-converted.save`);
  if (outPath === absIn) {
    throw new Error(`refusing to overwrite input file: ${absIn}`);
  }

  const result = {
    input: absIn,
    output: outPath,
    name,
    ok: false,
    legacyBefore: 0,
    upgraded: 0,
    failed: 0,
    legacyAfter: 0,
    linesBefore: null,
    linesAfter: null,
    remainingDetails: [],
    reloadUnread: 0,
    reloadOk: false,
    reloadIssues: '',
    error: null,
  };

  let api = null;
  let verifyApi = null;
  try {
    const { header, track } = decodeSaveBuffer(readFileSync(absIn));
    const unreadIn = TrackApi.save_unread(track);
    if (unreadIn > 0) {
      throw new Error(`input save has ${unreadIn} unread bytes (newer build)`);
    }

    // Match `clockSaveOpen.ts`: convert non-Mercator saves to the world frame before loading.
    const conv = TrackApi.convert_save_frame(track, MERCATOR_FRAME);
    const net = conv.length > 0 ? conv : track;

    api = new TrackApi(-73.985, 40.758, true);
    api.set_load_level(header.level ?? 0);
    if (!api.load(net)) {
      throw new Error('TrackApi.load returned false on input save');
    }

    result.linesBefore = lineCounts(api);
    result.legacyBefore = api.legacy_station_count();

    const res = api.upgrade_all_legacy_stations();
    result.upgraded = res[0] ?? 0;
    result.failed = res[1] ?? 0;
    result.legacyAfter = api.legacy_station_count();
    result.linesAfter = lineCounts(api);

    // Save before inspecting remaining legacy stations so any probe cannot alter output bytes.
    const savedTrack = api.save();
    if (result.legacyAfter > 0) {
      result.remainingDetails = inspectRemainingLegacy(api);
    }

    const outHeader = {
      ...header,
      level: TrackApi.save_level(),
      legacyAsked: true,
    };
    const outBuf = encodeSaveBuffer(outHeader, savedTrack);

    if (!dryRun) {
      mkdirSync(outDir, { recursive: true });
      writeFileSync(outPath, outBuf);
    }

    // Round-trip verification on the written (or in-memory) converted save.
    const checkBuf = dryRun ? outBuf : readFileSync(outPath);
    const v = decodeSaveBuffer(checkBuf);
    result.reloadUnread = TrackApi.save_unread(v.track);
    if (result.reloadUnread !== 0) {
      throw new Error(`converted save has ${result.reloadUnread} unread bytes`);
    }
    verifyApi = new TrackApi(-73.985, 40.758, true);
    verifyApi.set_load_level(v.header.level ?? 0);
    result.reloadOk = verifyApi.load(v.track);
    result.reloadIssues = verifyApi.issue_kinds();
    if (!result.reloadOk) {
      throw new Error('TrackApi.load returned false on converted save');
    }
    if (result.reloadIssues) {
      throw new Error(`converted save reload reported issues: ${result.reloadIssues}`);
    }
    const verifyLegacy = verifyApi.legacy_station_count();
    if (verifyLegacy !== result.legacyAfter) {
      throw new Error(`legacy count drift after reload: saved ${result.legacyAfter}, reloaded ${verifyLegacy}`);
    }
    const verifyLines = lineCounts(verifyApi);
    if (verifyLines.total !== result.linesAfter.total) {
      throw new Error(`line count drift after reload: saved ${result.linesAfter.total}, reloaded ${verifyLines.total}`);
    }

    result.ok = true;
  } catch (err) {
    result.error = err instanceof Error ? err.message : String(err);
  } finally {
    api?.free();
    verifyApi?.free();
  }
  return result;
}

/** Default save list: `T-007-real-nyc.save` plus every non-converted `.save` in perfbench/saves/. */
export function defaultSaveFiles() {
  const files = [];
  if (existsSync(REAL_NYC)) files.push(REAL_NYC);
  if (existsSync(DEFAULT_SAVES_DIR)) {
    for (const entry of readdirSync(DEFAULT_SAVES_DIR).sort()) {
      if (!entry.endsWith('.save') || entry.endsWith('-converted.save')) continue;
      files.push(join(DEFAULT_SAVES_DIR, entry));
    }
  }
  return files;
}

function parseArgs(argv) {
  let outDir = DEFAULT_SAVES_DIR;
  let dryRun = false;
  let json = false;
  const files = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--out') {
      outDir = argv[++i];
      if (!outDir) throw new Error('--out requires a directory');
    } else if (a === '--dry-run') {
      dryRun = true;
    } else if (a === '--json') {
      json = true;
    } else if (a.startsWith('-')) {
      throw new Error(`unknown option: ${a}`);
    } else {
      files.push(a);
    }
  }
  return { outDir: resolve(outDir), dryRun, json, files };
}

async function main() {
  const { outDir, dryRun, json, files } = parseArgs(process.argv.slice(2));
  const inputs = files.length ? files : defaultSaveFiles();
  if (!inputs.length) {
    console.error('No .save files found.');
    process.exit(1);
  }

  const results = [];
  for (const f of inputs) {
    results.push(await convertSaveFile(f, outDir, { dryRun }));
  }

  if (json) {
    console.log(JSON.stringify({ dryRun, outDir, results }, null, 2));
  } else {
    const pad = (s, n) => String(s).padEnd(n);
    const rpad = (s, n) => String(s).padStart(n);
    console.log(`${pad('save', 34)} ${rpad('before', 6)} ${rpad('upgr', 6)} ${rpad('fail', 6)} ${rpad('after', 6)} ${rpad('lines(ok/tot)', 14)} status`);
    for (const r of results) {
      const lines = r.linesAfter ? `${r.linesAfter.ok}/${r.linesAfter.total}` : '-';
      const status = r.ok ? (dryRun ? 'OK (dry-run)' : 'OK') : `ERR: ${r.error}`;
      console.log(`${pad(r.name, 34)} ${rpad(r.legacyBefore, 6)} ${rpad(r.upgraded, 6)} ${rpad(r.failed, 6)} ${rpad(r.legacyAfter, 6)} ${rpad(lines, 14)} ${status}`);
      for (const d of r.remainingDetails) {
        console.log(`  remaining legacy: node ${d.node} (${d.name}): ${d.reason}`);
      }
    }
  }

  const bad = results.filter((r) => !r.ok);
  process.exit(bad.length ? 1 : 0);
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
