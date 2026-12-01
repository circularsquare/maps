// T-2868: on a 32-bit browser (`?bits32=1`), the demand module declares a WebAssembly memory maximum
// (1,024 MB for the solving worker, 384 MB for aux), while 64-bit browsers leave the memory uncapped.
// Verifies `withMaxMemory` on a minimal module (enforced by `memory.grow`) and on the real demand
// `sim_bg.wasm`, then loads the real NYC save under `?bits32=1` to final figures.
// Usage (maps root): node trainworld/checks/t2868-max-memory.mjs [dev server url]. About 2 minutes.
import { readFile } from 'node:fs/promises';
import { REAL_SAVE, NOISE, launchChrome, collectErrors, importSave, demandFinal } from './lib.mjs';

const BASE = process.argv[2] ?? 'http://localhost:6175/';
let failed = 0;
const report = (name, ok, detail = '') => { if (!ok) failed++; console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`); };

const { ctx, close } = await launchChrome({ prefix: 'tw-t2868-' });
const errors = [];

try {
  const page = await ctx.newPage();
  collectErrors(page, errors, NOISE, /glyphs/);

  // 1. 32-bit mode (?bits32=1): check withMaxMemory + real save load to final
  await page.goto(`${BASE}?debug=1&new=1&paused=1&bits32=1&v=${Date.now()}`);
  await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client?.start?.workers?.length >= 2, undefined, { timeout: 180000 });

  const unit = await page.evaluate(async () => {
    const { withMaxMemory } = await import('/src/workers/wasmInit.ts');
    // Minimal Wasm module: 1 memory (min=2 pages, no max), exported as "m".
    const tiny = new Uint8Array([
      0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
      0x05, 0x03, 0x01, 0x00, 0x02,
      0x07, 0x05, 0x01, 0x01, 0x6d, 0x02, 0x00,
    ]);
    const capped = withMaxMemory(tiny, 4);
    const { instance } = await WebAssembly.instantiate(capped);
    const mem = instance.exports.m;
    const g1 = mem.grow(2); // 2 -> 4 pages: ok
    let g2Refused = false;
    try { mem.grow(1); } catch { g2Refused = true; } // 4 -> 5 pages: refused by declared max

    // Clamp below min: maxPages=1 on min=2 clamps to 2
    const clamped = withMaxMemory(tiny, 1);
    const clampValid = WebAssembly.validate(clamped);

    // Real demand sim_bg.wasm compiles with both caps
    const resp = await fetch('/src/wasm/demand/sim_bg.wasm');
    const real = new Uint8Array(await resp.arrayBuffer());
    const real1024 = withMaxMemory(real, 16384);
    const real384 = withMaxMemory(real, 6144);
    await WebAssembly.compile(real1024);
    await WebAssembly.compile(real384);

    return {
      g1Ok: g1 === 2,
      g2Refused,
      clampValid,
      realChanged: real1024.length > real.length && real384.length > real.length,
    };
  });

  report('withMaxMemory enforces cap via memory.grow', unit.g1Ok && unit.g2Refused && unit.clampValid, JSON.stringify(unit));
  report('real demand sim_bg.wasm compiles with 1024 MB and 384 MB caps', unit.realChanged);

  const bits32Start = await page.evaluate(() => ({
    limited: window.twDemand.addressLimited(),
    computeN: window.twDemand.client.computeN,
    workers: window.twDemand.client.start.workers.map((w) => ({ memMB: Math.round(w.memBytes / 2 ** 20), maxMB: w.maxMemBytes ? Math.round(w.maxMemBytes / 2 ** 20) : null })),
  }));
  const solvingCapsOk = bits32Start.workers.slice(0, bits32Start.computeN).every((w) => w.maxMB === 1024);
  const auxCapOk = bits32Start.workers[bits32Start.computeN]?.maxMB === 384;
  report('?bits32=1 declares 1024 MB cap on solving workers and 384 MB on aux',
    bits32Start.limited && bits32Start.workers.length === bits32Start.computeN + 1 && solvingCapsOk && auxCapOk,
    JSON.stringify(bits32Start));

  await importSave(page, await readFile(REAL_SAVE));
  await page.waitForFunction(() => window.tw.client.lastLoad?.from === 'file' && window.tw.world.value.save.lines.length > 0, undefined, { timeout: 120000 });
  await demandFinal(page, { polling: 250, lines: 100, timeout: 420000 });
  const final32 = await page.evaluate(() => {
    const v = window.twDemand.view();
    return { final: !!v?.final, rail: Math.round(v?.railTripsPerDay ?? 0), status: String(window.twDemand.client.status) };
  });
  report('real NYC save reaches final figures under ?bits32=1', final32.final && final32.rail > 1_000_000 && !final32.status.startsWith('failed'), JSON.stringify(final32));

  // 2. 64-bit mode (default): no cap declared
  await page.goto(`${BASE}?debug=1&new=1&paused=1&v=${Date.now()}`);
  await page.waitForFunction(() => window.tw?.world?.value && window.twDemand?.client?.start?.workers?.length >= 1, undefined, { timeout: 180000 });
  const bits64Start = await page.evaluate(() => ({
    limited: window.twDemand.addressLimited(),
    caps: window.twDemand.client.start.workers.map((w) => w.maxMemBytes ?? null),
  }));
  report('64-bit browser declares no memory cap', !bits64Start.limited && bits64Start.caps.every((c) => c === null), JSON.stringify(bits64Start));

  report('no console errors', errors.length === 0, errors.slice(0, 5).join(' | '));
} finally {
  await close();
}
console.log(failed ? `T2868 FAILED: ${failed}` : 'T2868 PASSED');
process.exit(failed ? 1 : 0);
