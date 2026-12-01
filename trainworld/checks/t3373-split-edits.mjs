// T-3373 B stage 6: two split workers (Boston on w0, Philadelphia and the market on w1) against one unsplit
// `exactSum=1` worker across load, view-change keep, city edit (`endLocal`) + idle `refresh`, intercity edit
// (with market window), T-1609 refine, and T-3925 restart. Every local result and every final, every period and
// field, must equal one worker's to the bit.
// Run from the maps root: node trainworld/checks/t3373-split-edits.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { ARTIFACTS, REAL_SAVE, bundleDemandWorker, collectErrors, demandFinal, importSave, launchChrome, startWorker, network, workerPack as pack, marketPacks, marketRows } from './lib.mjs';

const nycIdx = process.argv.indexOf('--nyc');
if (nycIdx >= 0) {
  const base = process.argv[nycIdx + 1] ?? 'http://localhost:6121/';
  const { ctx, close } = await launchChrome({ prefix: 'tw-t3373-nyc-' });
  const errors = [];
  try {
    const page = await ctx.newPage();
    collectErrors(page, errors);
    await page.goto(`${base}?debug=1&new=1&paused=1&demandWorkers=2`);
    await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 60000 });
    await page.waitForTimeout(500);
    const t0 = Date.now();
    await importSave(page, readFileSync(REAL_SAVE));
    await page.waitForFunction(() => window.tw.client.lastLoad?.from === 'file' && window.tw.world.value.save.lines.length > 0, undefined, { timeout: 120000 });
    await demandFinal(page, 240000);
    const loadS = ((Date.now() - t0) / 1000).toFixed(1);
    const s1 = await page.evaluate(() => {
      const v = window.twDemand.view();
      const log = window.twDemand.client.log;
      const cur = log[log.length - 1];
      const est = window.twDemand.cores.estimate(2);
      return { version: v.version, rail: Math.round(v.railTripsPerDay), memMB: cur.memBytes.map((b) => Math.round((b ?? 0) / 2 ** 20)), barrier: cur.barrier, hasPlan: !!cur.plan, coresEstGB: est ? +(est.bytes / 2 ** 30).toFixed(2) : null };
    });
    assert.ok(s1.hasPlan, 'default URL runs split pool');
    assert.ok(s1.coresEstGB !== null && s1.coresEstGB > 0, `coresEstimate available under split (${s1.coresEstGB})`);
    assert.ok(s1.rail > 10_000_000, `NYC real save rail trips (${s1.rail})`);
    console.log(`PASS  NYC default-split load: ${loadS} s, v${s1.version}, rail ${s1.rail}, WASM MB [${s1.memMB.join(', ')}], coresEst ${s1.coresEstGB} GB`);
    // 1 edit: +1 train at peak on the busiest non-auto line
    const t1 = Date.now();
    await page.evaluate(async () => {
      const w = window.tw.world.value;
      const lines = w.save.lines.filter((l) => { const s = w.lineStats[l.id]; return s && s.status === 'running' && !s.autoS && s.trainsNeeded[0] > 0; });
      lines.sort((a, b) => w.lineStats[b.id].trainsNeeded[0] - w.lineStats[a.id].trainsNeeded[0]);
      const l = lines[0], tr = w.lineStats[l.id].trainsNeeded;
      const a = await window.tw.client.edit({ op: 'setTrainCount', line: l.num, trains: [tr[0] + 1, tr[1], tr[2]] });
      if (!a.ok) throw new Error('edit failed');
    });
    await page.waitForFunction((prevV) => {
      const v = window.twDemand?.view?.();
      return !!v && v.final && v.version > prevV;
    }, s1.version, { timeout: 240000 });
    const editS = ((Date.now() - t1) / 1000).toFixed(1);
    const s2 = await page.evaluate(() => {
      const v = window.twDemand.view();
      const log = window.twDemand.client.log;
      const cur = log[log.length - 1];
      return { version: v.version, rail: Math.round(v.railTripsPerDay), memMB: cur.memBytes.map((b) => Math.round((b ?? 0) / 2 ** 20)), barrier: cur.barrier, endLocal: !!cur.endLocal };
    });
    assert.equal(s2.barrier, false, 'edit ran without barrier');
    assert.equal(errors.length, 0, `browser errors: ${errors.join('; ')}`);
    console.log(`PASS  NYC ?split=1 edit: ${editS} s, v${s2.version}, rail ${s2.rail}, barrier=${s2.barrier}, endLocal=${s2.endLocal}, WASM MB [${s2.memMB.join(', ')}]`);
  } finally {
    await close();
  }
  process.exit(0);
}

const s8Idx = process.argv.indexOf('--stage8');
if (s8Idx >= 0) {
  const base = process.argv[s8Idx + 1] ?? 'http://localhost:6133/';
  const runNyc = async (query, saveBytes, doExport = false) => {
    const { ctx, close } = await launchChrome({ prefix: 'tw-t3373-s8-' });
    const errors = [];
    try {
      const page = await ctx.newPage();
      collectErrors(page, errors);
      await page.goto(`${base}?debug=1&new=1&paused=1&${query}`);
      await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client, undefined, { timeout: 60000 });
      await page.waitForTimeout(500);
      const t0 = Date.now();
      await importSave(page, saveBytes);
      await page.waitForFunction(() => window.tw.client.lastLoad?.from === 'file' && window.tw.world.value.save.lines.length > 0, undefined, { timeout: 120000 });
      await page.waitForFunction(() => { const v = window.twDemand?.view?.(); return !!v && v.final && v.railTripsPerDay > 1_000_000; }, undefined, { timeout: 300000 });
      const loadS = +((Date.now() - t0) / 1000).toFixed(1);
      // wait for all solving workers' `done` messages (`c.doneBy` counts solving workers only, not aux)
      await page.waitForFunction(() => {
        const v = window.twDemand.view(), c = window.twDemand.client;
        return c.cur?.version === v.version && c.doneBy.size >= c.computeN;
      }, undefined, { timeout: 60000 });
      await page.waitForTimeout(300);
      const info = await page.evaluate(() => {
        const v = window.twDemand.view();
        const c = window.twDemand.client;
        const solved = [...c.log].reverse().find((s) => s.version === v.version) ?? c.log[c.log.length - 1];
        const nycCity = solved?.plan?.cities?.find((x) => x.id === 'nyc');
        return {
          version: v.version,
          rail: Math.round(v.railTripsPerDay),
          memMB: (solved?.memBytes ?? []).map((b) => Math.round((b ?? 0) / 2 ** 20)),
          nycBy: nycCity?.by ?? null,
          nycSolver: nycCity?.solver ?? null,
          market: solved?.plan?.market ?? null,
          marketSolver: solved?.plan?.marketSolver ?? null,
        };
      });
      let exported = null;
      if (doExport) {
        const b64 = await page.evaluate(async () => {
          const { exportForShare } = await import('/src/workers/clockSaves.ts');
          const bytes = await exportForShare();
          if (!bytes) throw new Error('exportForShare returned null');
          let bin = '';
          for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
          return btoa(bin);
        });
        exported = Buffer.from(b64, 'base64');
      }
      assert.equal(errors.length, 0, `browser errors (${query}): ${errors.join('; ')}`);
      return { loadS, ...info, exported };
    } finally {
      await close();
    }
  };
  const orig = readFileSync(REAL_SAVE);
  const s2 = await runNyc('split=1&demandWorkers=2', orig, true);
  console.log(`RUN  split=1 w=2 (cold, no demandCosts): ${s2.loadS} s, rail ${s2.rail}, WASM MB [${s2.memMB.join(', ')}], nycSolver=${JSON.stringify(s2.nycSolver)}, market=${s2.market}`);
  assert.ok(s2.exported?.length > 100, 'exported save bytes');
  const raw = gunzipSync(s2.exported);
  const hLen = raw.readUInt32LE(4);
  const header = JSON.parse(raw.subarray(8, 8 + hLen).toString('utf8'));
  assert.ok(header.demandCosts && header.demandCosts.nyc?.length >= 5 && header.demandCosts.market?.length >= 5, `save header carries demandCosts: ${JSON.stringify(header.demandCosts)}`);
  console.log(`PASS  save header demandCosts: nyc=${JSON.stringify(header.demandCosts.nyc)}, market=${JSON.stringify(header.demandCosts.market)}`);
  const s2r = await runNyc('split=1&demandWorkers=2', s2.exported);
  console.log(`RUN  split=1 w=2 (reloaded with demandCosts): ${s2r.loadS} s, rail ${s2r.rail}, WASM MB [${s2r.memMB.join(', ')}], nycSolver=${JSON.stringify(s2r.nycSolver)}, market=${s2r.market}`);
  assert.ok(s2r.nycSolver && new Set(s2r.nycSolver).size === 2, `reloaded w=2 NYC copied across 2 workers from saved costs (${JSON.stringify(s2r.nycSolver)})`);
  assert.equal(s2r.rail, s2.rail, 'reloaded 2-worker split matches rail trips');
  const s3 = await runNyc('split=1&demandWorkers=3', s2.exported);
  console.log(`RUN  split=1 w=3 (reloaded with demandCosts): ${s3.loadS} s, rail ${s3.rail}, WASM MB [${s3.memMB.join(', ')}], nycSolver=${JSON.stringify(s3.nycSolver)}, market=${s3.market}`);
  assert.ok(s3.nycSolver && new Set(s3.nycSolver).size >= 2, `reloaded w=3 NYC copied from saved costs (${JSON.stringify(s3.nycSolver)})`);
  assert.equal(s3.rail, s2.rail, 'reloaded 3-worker split matches rail trips');
  const u3 = await runNyc('perfOff=split&demandWorkers=3', orig);
  console.log(`RUN  unsplit w=3: ${u3.loadS} s, rail ${u3.rail}, WASM MB [${u3.memMB.join(', ')}]`);
  console.log('PASS  stage 8 NYC 2/3 split vs unsplit + save/reload demandCosts');
  process.exit(0);
}

const HERE = fileURLToPath(new URL('.', import.meta.url));
const wrapper = await bundleDemandWorker('t3373-stage6');
const { rolldown } = await import(pathToFileURL(join(HERE, '../app/node_modules/rolldown/dist/index.mjs')).href);
const sumsFile = join(ARTIFACTS, 't3373-stage6', 'demand-sums.mjs');
const sumsBundle = await rolldown({ input: fileURLToPath(new URL('../app/src/workers/demandSums.ts', import.meta.url)), platform: 'node', transform: { define: { 'import.meta.env.DEV': 'false', 'import.meta.glob': '(() => ({}))' } } });
await sumsBundle.write({ file: sumsFile, format: 'esm', codeSplitting: false });
await sumsBundle.close();
const { addParts } = await import(pathToFileURL(sumsFile).href);
const REG = JSON.parse(readFileSync(new URL('../app/src/game/registry.json', import.meta.url), 'utf8'));
const ROWS = marketRows(), MARKET = marketPacks(['bos', 'phl']);
const ROUNDS = 3, PERIODS = 5, ALL = [0, 1, 2, 3, 4];
const IDS = { lines: ['bos', 'phl'], stations: Array.from({ length: 8 }, (_, i) => `s${i}`) };
const ORDER = new Map(REG.cities.map((c, i) => [c.id, i]));

const SKIP = new Set(['version', 'kind', 'ms', 'setupMs', 'memBytes', 'heap', 'part', 'fareRaw', 'come', 'exact']);
const TIMED = /\.(summary|intercitySummary|citySummary\.\w+)$/;
function diff(a, b, path, out) {
  if (out.length > 8) return out;
  if (ArrayBuffer.isView(a) || Array.isArray(a)) {
    if (!(ArrayBuffer.isView(b) || Array.isArray(b)) || a.length !== b.length) { out.push(`${path}: length ${a.length} vs ${b?.length}`); return out; }
    for (let i = 0; i < a.length; i++) {
      if (i === 4 && TIMED.test(path)) continue;
      if (typeof a[i] === 'object' && a[i] !== null) diff(a[i], b[i], `${path}[${i}]`, out);
      else if (!Object.is(a[i], b[i])) { out.push(`${path}[${i}] ${a[i]} vs ${b[i]}`); if (out.length > 8) return out; }
    }
  } else if (a && typeof a === 'object') {
    if (!b || typeof b !== 'object') { out.push(`${path}: ${typeof a} vs ${b}`); return out; }
    for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) if (!SKIP.has(key)) diff(a[key], b[key], `${path}.${key}`, out);
  } else if (!Object.is(a, b)) out.push(`${path}: ${a} vs ${b}`);
  return out;
}
const diffAll = (A, B) => A.flatMap((r, q) => diff(r, B[q], `p${q}`, []));

async function makeSingle() {
  const k = startWorker(wrapper);
  await k.next((m) => m.kind === 'boot');
  k.w.postMessage({ kind: 'init', packs: [pack('bos'), pack('phl')], intercity: MARKET, rows: ROWS, periods: ALL, exactSum: true });
  const r = await k.next((m) => m.kind === 'ready' || m.kind === 'failed');
  assert.equal(r.kind, 'ready', r.error);
  return k;
}

async function makeSplit() {
  const ws = [startWorker(wrapper), startWorker(wrapper)];
  for (const k of ws) await k.next((m) => m.kind === 'boot');
  ws[0].w.postMessage({ kind: 'init', packs: [], periods: ALL, exactSum: true });
  ws[1].w.postMessage({ kind: 'init', packs: [], periods: ALL, exactSum: true });
  for (const k of ws) {
    const r = await k.next((m) => m.kind === 'ready' || m.kind === 'failed');
    assert.equal(r.kind, 'ready', r.error);
  }
  ws[0].w.postMessage({ kind: 'open', packs: [pack('bos')] });
  ws[1].w.postMessage({ kind: 'open', packs: [pack('phl')], intercity: MARKET, rows: ROWS });
  const boxes = {}, kinds = {};
  for (let i = 0; i < 2; i++) {
    const r = await ws[i].next((m) => m.kind === 'opened' || m.kind === 'failed');
    assert.equal(r.kind, 'opened', r.error);
    Object.assign(boxes, r.boxes ?? {});
    Object.assign(kinds, r.kinds ?? {});
  }
  assert.ok(boxes.bos && boxes.phl, 'both zone boxes from opened');
  const plan = {
    cities: [
      { id: 'bos', box: boxes.bos ?? null, by: 0, kinds: kinds.bos ?? 0 },
      { id: 'phl', box: boxes.phl ?? null, by: 1, kinds: kinds.phl ?? 0 },
    ],
    market: 1,
    active: [0, 1],
  };
  // relay loads, zones and facts between the two workers, as DemandClient.receive does
  const relayed = [0, 0];
  const counts = { facts: 0, window: 0 };
  const relay = () => {
    for (let i = 0; i < 2; i++) {
      while (relayed[i] < ws[i].messages.length) {
        const m = ws[i].messages[relayed[i]++];
        if (m.kind === 'zones') ws[1 - i].w.postMessage(m);
        else if (m.kind === 'facts') {
          counts.facts++;
          for (const j of m.to ?? [0, 1]) if (j !== i) ws[j].w.postMessage(m);
        } else if (m.kind === 'loads' && m.to) {
          if (m.tag === 'window') counts.window++;
          for (const j of m.to) if (j !== i) ws[j].w.postMessage(m);
        }
      }
    }
  };
  const timers = ws.map((k) => {
    const orig = k.w.listeners('message')[0];
    k.w.on('message', relay);
    return orig;
  });
  void timers;
  return { ws, plan, relay, counts };
}

function collectResults(msgs, version, isLocal) {
  const parts = new Map(), full = new Map();
  for (const m of msgs) {
    if (m.kind !== 'result' || m.version !== version || m.summary[0] !== ROUNDS) continue;
    if (isLocal ? !m.cluster?.local : !!m.cluster) continue;
    if (m.part) {
      const key = `${isLocal ? m.cluster.cities.join(',') : ''}:${m.period}`;
      const list = parts.get(key) ?? [];
      list[m.part[0]] = m;
      parts.set(key, list);
      if (list.filter(Boolean).length === m.part[1]) full.set(key, addParts(list, ORDER));
    } else {
      const key = `${isLocal ? m.cluster.cities.join(',') : ''}:${m.period}`;
      full.set(key, m);
    }
  }
  return [...full.entries()].sort((a, b) => a[0].localeCompare(b[0])).map(([, v]) => v);
}

async function runOne(single, split, version, net, opts = {}) {
  const { redealt, ...solveOpts } = opts;
  const sFrom = single.messages.length;
  const wFrom = split.ws.map((k) => k.messages.length);
  const base = { kind: 'solve', version, net, ids: IDS, rounds: ROUNDS, ...solveOpts };
  single.w.postMessage(base);
  for (let i = 0; i < 2; i++) split.ws[i].w.postMessage({ ...base, split: { ...split.plan, me: i } });

  // wait for plans; send go (for barrier), endLocal (if final), or whole (if local)
  const sp = await single.next((m) => m.kind === 'plan' && m.version === version, sFrom);
  const wp = await Promise.all(split.ws.map((k, i) => k.next((m) => m.kind === 'plan' && m.version === version, wFrom[i])));
  assert.deepEqual(wp[0].solving, wp[1].solving, `v${version}: split workers agree on solving`);
  assert.deepEqual(wp[0].kept, wp[1].kept, `v${version}: split workers agree on kept`);
  assert.equal(wp[0].local, wp[1].local, `v${version}: split workers agree on local`);
  assert.equal(!!wp[0].final, !!wp[1].final, `v${version}: split workers agree on final`);
  if (!redealt) {
    assert.equal(wp[0].local, sp.local, `v${version}: split local count matches single (${wp[0].local} vs ${sp.local})`);
    assert.equal(!!wp[0].final, !!sp.final, `v${version}: split final flag matches single (${!!wp[0].final} vs ${!!sp.final})`);
  }

  if (solveOpts.barrier) {
    for (let r = 1; r <= ROUNDS; r++) {
      for (const g of [0, 1]) {
        single.w.postMessage({ kind: 'go', version, round: r, group: g });
        for (const k of split.ws) k.w.postMessage({ kind: 'go', version, round: r, group: g });
      }
    }
  } else {
    const drive = async (ks, froms, plan) => {
      if (!plan.local) return;
      if (plan.final) { for (const k of ks) k.w.postMessage({ kind: 'endLocal', version }); return; }
      const needLoc = plan.local * PERIODS;
      while (collectResults(ks.flatMap((k, i) => k.messages.slice(froms[i])), version, true).length < needLoc) {
        await Promise.race(ks.map((k) => k.next((m) => m.kind === 'result' && m.version === version && m.cluster?.local, k.messages.length)));
      }
      for (const k of ks) k.w.postMessage({ kind: 'whole', version });
    };
    await Promise.all([drive([single], [sFrom], sp), drive(split.ws, wFrom, wp[0])]);
  }

  const sd = await single.next((m) => (m.kind === 'done' && m.version === version) || m.kind === 'failed', sFrom);
  const wd = await Promise.all(split.ws.map((k, i) => k.next((m) => (m.kind === 'done' && m.version === version) || m.kind === 'failed', wFrom[i])));
  assert.equal(sd.kind, 'done', sd.error);
  for (const d of wd) assert.equal(d.kind, 'done', d.error);

  const sFin = collectResults(single.messages.slice(sFrom), version, false);
  const wFin = collectResults(split.ws.flatMap((k, i) => k.messages.slice(wFrom[i])), version, false);
  assert.equal(sFin.length, PERIODS, `v${version}: single finals`);
  assert.equal(wFin.length, PERIODS, `v${version}: split finals`);
  const dFin = diffAll(sFin, wFin);
  assert.deepEqual(dFin, [], `v${version}: final differs: ${dFin.join('; ')}`);

  if (sp.local > 0) {
    const sLoc = collectResults(single.messages.slice(sFrom), version, true);
    const wLoc = collectResults(split.ws.flatMap((k, i) => k.messages.slice(wFrom[i])), version, true);
    assert.equal(wLoc.length, sLoc.length, `v${version}: local result count`);
    const dLoc = diffAll(sLoc, wLoc);
    assert.deepEqual(dLoc, [], `v${version}: local differs: ${dLoc.join('; ')}`);
  }
  return { sp, wp, sd, wd };
}

const single = await makeSingle();
const split = await makeSplit();
let v = 1;
const pass = (what) => console.log(`PASS  ${what}`);

try {
  // 1. Barrier load
  const A = network(['bos', 'phl']);
  await runOne(single, split, v++, A, { barrier: true });
  pass('barrier load: split equals single to the bit');

  // 2. View change (same network, barrier=true): every cluster kept (0 dirty)
  const r2 = await runOne(single, split, v++, A, { barrier: true, first: 'phl' });
  assert.equal(r2.wp[0].solving.length, 0, 'view change kept all clusters');
  pass('view change (barrier): all clusters kept, equal to the bit');

  // 3. City edit on Boston only (small train count bump -> endLocal, Philadelphia kept)
  const B = network(['bos', 'phl'], { bos: [15, 12, 8], phl: [12, 10, 6] });
  const r3 = await runOne(single, split, v++, B);
  assert.equal(r3.wp[0].local, 1, 'city edit ran locally');
  assert.equal(!!r3.wp[0].final, true, 'city edit ended locally (T-2188)');
  assert.ok(r3.wd.some((d) => d.localHeld), 'localHeld reported after endLocal');
  pass('city edit on Boston (T-2188 endLocal): local & final equal to the bit');

  // 4. Idle refresh clears localHeld and solves whole
  const r4 = await runOne(single, split, v++, B, { refresh: true });
  assert.ok(!r4.wd.some((d) => d.localHeld), 'refresh cleared localHeld');
  pass('idle refresh (T-2188): clears localHeld, equal to the bit');

  // 5. Switch Boston trains off at peak (intercity edit + market window opens; localShare=[1] so local stage runs)
  const C = network(['bos', 'phl'], { bos: [0, 12, 8], phl: [12, 10, 6] });
  const winBefore = split.counts.window;
  const r5 = await runOne(single, split, v++, C, { localShare: [1] });
  assert.equal(r5.wp[0].local, 1, 'switched-off edit ran locally');
  assert.equal(!!r5.wp[0].final, false, 'switched-off edit is intercity (whole solve follows)');
  assert.ok(split.counts.window > winBefore, 'market window exchange happened');
  pass('intercity edit with market window (T-1735): local & final equal to the bit');

  // 6. Switch trains back on (restores B)
  await runOne(single, split, v++, B);
  pass('switch back on: local & final equal to the bit');

  // 7. Close and reopen Boston (T-1609 refine: w0 refines bos, w1 frozen)
  single.w.postMessage({ kind: 'close', ids: ['bos'] });
  split.ws[0].w.postMessage({ kind: 'close', ids: ['bos'] });
  await Promise.all([single.next((m) => m.kind === 'closed'), split.ws[0].next((m) => m.kind === 'closed')]);
  const sOpenFrom = single.messages.length, wOpenFrom = split.ws[0].messages.length;
  single.w.postMessage({ kind: 'open', packs: [pack('bos')] });
  split.ws[0].w.postMessage({ kind: 'open', packs: [pack('bos')] });
  await Promise.all([
    single.next((m) => m.kind === 'opened', sOpenFrom),
    split.ws[0].next((m) => m.kind === 'opened', wOpenFrom),
  ]);
  const r7 = await runOne(single, split, v++, B);
  assert.deepEqual(r7.sd.local, ['bos'], 'single refined bos');
  assert.deepEqual(r7.wd[0].local, ['bos'], 'w0 refined bos');
  assert.deepEqual(r7.wd[1].local, ['bos'], 'w1 agreed bos refined');
  pass('reopen Boston (T-1609 refine): equal to the bit');

  // 8. T-3925 restart: cut an edit mid-solve with a newer edit
  const D = network(['bos', 'phl'], { bos: [18, 14, 9], phl: [12, 10, 6] });
  const E = network(['bos', 'phl'], { bos: [12, 10, 6], phl: [16, 12, 8] });
  const cutV = v++;
  single.w.postMessage({ kind: 'solve', version: cutV, net: D, ids: IDS, rounds: ROUNDS });
  for (let i = 0; i < 2; i++) split.ws[i].w.postMessage({ kind: 'solve', version: cutV, net: D, ids: IDS, rounds: ROUNDS, split: { ...split.plan, me: i } });
  await Promise.all([
    single.next((m) => m.kind === 'plan' && m.version === cutV),
    ...split.ws.map((k) => k.next((m) => m.kind === 'plan' && m.version === cutV)),
  ]);
  await runOne(single, split, v++, E);
  pass('T-3925 restart mid-solve: equal to the bit');

  // 9. Stage 8: copy Boston + market onto the other worker and split their periods across both workers
  const w0From = split.ws[0].messages.length, w1From = split.ws[1].messages.length;
  split.ws[0].w.postMessage({ kind: 'open', packs: [], intercity: MARKET, rows: ROWS });
  split.ws[1].w.postMessage({ kind: 'open', packs: [pack('bos')] });
  await Promise.all([
    split.ws[0].next((m) => m.kind === 'opened', w0From),
    split.ws[1].next((m) => m.kind === 'opened', w1From),
  ]);
  split.plan.cities[0].solver = [0, 1, 0, 1, 0];
  split.plan.market = 0;
  split.plan.marketSolver = [0, 0, 1, 1, 1];
  const r9 = await runOne(single, split, v++, E, { barrier: true, refresh: true });
  // verify done.unitMs covers all 5 periods across both workers for bos, phl, and market
  const mergedMs = {};
  for (const d of r9.wd) {
    assert.ok(d.unitMs, 'done carries unitMs under split');
    for (const [u, row] of Object.entries(d.unitMs)) {
      const cur = (mergedMs[u] ??= [-1, -1, -1, -1, -1]);
      for (let q = 0; q < 5; q++) if (row[q] >= 0) cur[q] = row[q];
    }
  }
  for (const u of ['bos', 'phl', 'market']) assert.ok(mergedMs[u]?.every((x) => x >= 0), `unitMs complete for ${u}`);
  pass('stage 8 copied city + copied market (barrier): equal to the bit & unitMs complete');

  // 10. Stage 8: city edit on copied Boston (T-2188 endLocal)
  const F = network(['bos', 'phl'], { bos: [15, 10, 6], phl: [16, 12, 8] });
  const r10 = await runOne(single, split, v++, F);
  assert.equal(r10.wp[0].local, 1, 'copied city edit ran locally');
  assert.equal(!!r10.wp[0].final, true, 'copied city edit ended locally');
  pass('stage 8 copied city edit (T-2188 endLocal): local & final equal to the bit');

  // 11. Stage 8: intercity edit with market window on copied market
  const G = network(['bos', 'phl'], { bos: [0, 10, 6], phl: [16, 12, 8] });
  const v11 = v;
  const r11 = await runOne(single, split, v++, G, { localShare: [1] });
  assert.equal(r11.wp[0].local, 1, 'copied intercity edit ran locally');
  assert.equal(!!r11.wp[0].final, false, 'copied intercity edit solved whole after local');
  pass('stage 8 copied city + copied market window (T-1735): local & final equal to the bit');

  // 12. Stage 8: between-solve re-deal dropping a copy (deferred close):
  //   - before the next solve, old holder w1 still holds bos so v11 queries cover all 5 periods
  //   - next solve on the same network G with bos on w0 alone must detect period-mask mismatch (not treat as `same`)
  //     while w1 ignores bos even though w1 hasn't closed it yet
  //   - after v12 lands, deferred close runs on w1 and v12 queries on w0 cover all 5 periods
  const askStation = async (ks, version, id) => {
    const froms = ks.map((k) => k.messages.length);
    for (const k of ks) k.w.postMessage({ kind: 'station', id, city: 'bos', version, round: ROUNDS, station: 0 });
    return Promise.all(ks.map((k, i) => k.next((m) => m.kind === 'station' && m.id === id, froms[i])));
  };
  const q11 = await askStation(split.ws, v11, 1);
  assert.equal(q11[0].mask & q11[1].mask, 0, 'v11 copied bos query masks are disjoint');
  assert.equal(q11[0].mask | q11[1].mask, 0b11111, 'v11 copied bos query covers all 5 periods while close is deferred');
  split.plan.cities[0].solver = [0, 0, 0, 0, 0];
  const v12 = v;
  const r12 = await runOne(single, split, v++, G, { redealt: true });
  assert.ok(r12.wp[0].solving.some((cs) => cs.includes('bos')), 'dropping copy on same network marks bos dirty so w0 solves gained periods');
  const w1CloseFrom = split.ws[1].messages.length;
  split.ws[1].w.postMessage({ kind: 'close', ids: ['bos'] });
  await split.ws[1].next((m) => m.kind === 'closed', w1CloseFrom);
  const [q12] = await askStation([split.ws[0]], v12, 2);
  assert.equal(q12.mask, 0b11111, 'v12 single-holder bos query covers all 5 periods after deferred close on w1');
  pass('stage 8 between-solve re-deal drop copy + deferred close: queries & unchanged-network solve equal to the bit');

  assert.ok(split.counts.facts > 0, 'facts exchanged');
  console.log(`all passed (${split.counts.facts} facts, ${split.counts.window} window exchanges)`);
} finally {
  await single.w.terminate();
  for (const k of split.ws) await k.w.terminate();
}
