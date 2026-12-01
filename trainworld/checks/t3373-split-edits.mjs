// T-3373 B stage 6: two split workers (Boston on w0, Philadelphia and the market on w1) against one unsplit
// `exactSum=1` worker across load, view-change keep, city edit (`endLocal`) + idle `refresh`, intercity edit
// (with market window), T-1609 refine, and T-3925 restart. Every local result and every final, every period and
// field, must equal one worker's to the bit.
// Run from the maps root: node trainworld/checks/t3373-split-edits.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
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
    await page.goto(`${base}?debug=1&new=1&paused=1&split=1&demandWorkers=2`);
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
      return { version: v.version, rail: Math.round(v.railTripsPerDay), memMB: cur.memBytes.map((b) => Math.round((b ?? 0) / 2 ** 20)), barrier: cur.barrier };
    });
    assert.ok(s1.rail > 10_000_000, `NYC real save rail trips (${s1.rail})`);
    console.log(`PASS  NYC ?split=1 load: ${loadS} s, v${s1.version}, rail ${s1.rail}, WASM MB [${s1.memMB.join(', ')}]`);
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
  const sFrom = single.messages.length;
  const wFrom = split.ws.map((k) => k.messages.length);
  const base = { kind: 'solve', version, net, ids: IDS, rounds: ROUNDS, ...opts };
  single.w.postMessage(base);
  for (let i = 0; i < 2; i++) split.ws[i].w.postMessage({ ...base, split: { ...split.plan, me: i } });

  // wait for plans; send go (for barrier), endLocal (if final), or whole (if local)
  const sp = await single.next((m) => m.kind === 'plan' && m.version === version, sFrom);
  const wp = await Promise.all(split.ws.map((k, i) => k.next((m) => m.kind === 'plan' && m.version === version, wFrom[i])));
  assert.deepEqual(wp[0].solving, wp[1].solving, `v${version}: split workers agree on solving`);
  assert.deepEqual(wp[0].kept, wp[1].kept, `v${version}: split workers agree on kept`);
  assert.equal(wp[0].local, wp[1].local, `v${version}: split workers agree on local`);
  assert.equal(!!wp[0].final, !!wp[1].final, `v${version}: split workers agree on final`);
  assert.equal(wp[0].local, sp.local, `v${version}: split local count matches single (${wp[0].local} vs ${sp.local})`);
  assert.equal(!!wp[0].final, !!sp.final, `v${version}: split final flag matches single (${!!wp[0].final} vs ${!!sp.final})`);

  if (opts.barrier) {
    for (let r = 1; r <= ROUNDS; r++) {
      for (const g of [0, 1]) {
        single.w.postMessage({ kind: 'go', version, round: r, group: g });
        for (const k of split.ws) k.w.postMessage({ kind: 'go', version, round: r, group: g });
      }
    }
  } else if (sp.local > 0) {
    if (sp.final) {
      single.w.postMessage({ kind: 'endLocal', version });
      for (const k of split.ws) k.w.postMessage({ kind: 'endLocal', version });
    } else {
      // Wait for local results (every period of every local cluster) before sending `whole`, as the page does
      const needLoc = sp.local * PERIODS;
      const waitLoc = async (ks, froms) => {
        while (collectResults(ks.flatMap((k, i) => k.messages.slice(froms[i])), version, true).length < needLoc) {
          await Promise.race(ks.map((k, i) => k.next((m) => m.kind === 'result' && m.version === version && m.cluster?.local, k.messages.length)));
        }
      };
      await Promise.all([waitLoc([single], [sFrom]), waitLoc(split.ws, wFrom)]);
      single.w.postMessage({ kind: 'whole', version });
      for (const k of split.ws) k.w.postMessage({ kind: 'whole', version });
    }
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

  assert.ok(split.counts.facts > 0, 'facts exchanged');
  console.log(`all passed (${split.counts.facts} facts, ${split.counts.window} window exchanges)`);
} finally {
  await single.w.terminate();
  for (const k of split.ws) await k.w.terminate();
}
