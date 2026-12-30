// T-3225: every real network loads from the new game sheet and reaches playable. For each city: a fresh profile's
// new game sheet, Sandbox, the city picked in the sheet's Real world network map, Start; then seconds
// from Start to the lines drawn (`drawn`), the first demand final (`final`) and the clock running
// (`playable`), with the save's line and station counts and any page errors. From the maps root:
//   node trainworld/checks/t3225-real-load.mjs [url] [id ...] [--until drawn|final|playable] [--out dir]      (default: every network in the list)
// TW_CORES / TW_CORES_WANT as checks/cores.mjs. Writes artifacts/trainworld/t3225/load-<city>.json
// and a shot of the sheet (sheet.png) and of each city once playable (<city>.png).
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { join } from 'node:path';
import { GAME_NAVIGATION, ARTIFACTS, launchChrome, collectErrors } from './lib.mjs';

const { positionals, values } = parseArgs({ allowPositionals: true, options: { until: { type: 'string' }, out: { type: 'string' } } });
const OUT = values.out ?? join(ARTIFACTS, 't3225', process.env.T3225_OUT ?? '');
const until = values.until ?? process.env.T3225_UNTIL ?? 'playable';
if (!['drawn', 'final', 'playable'].includes(until)) throw new Error('Unknown phase: ' + until);
await mkdir(OUT, { recursive: true });
const url = positionals[0] ?? 'http://localhost:6136/';
const all = JSON.parse(await readFile(new URL('../app/src/game/realNetworks.json', import.meta.url), 'utf8'));
const cities = positionals.length > 1 ? positionals.slice(1) : all.map(({ id }) => id);
const SHOTS = process.env.SHOTS !== '0';
const rows = [];
for (const city of cities) {
  const chrome = await launchChrome({ prefix: 'tw-t3225-', size: [1400, 900] });
  const errors = [];
  const row = { city };
  let page;
  try {
    page = await chrome.ctx.newPage();
    collectErrors(page, errors);
    await page.goto(`${url}?debug=1&v=${Date.now()}`, GAME_NAVIGATION);
    // a fresh profile opens on the new game sheet
    await page.waitForSelector('.start-menu .new-game-mode', { timeout: 120000 });
    await page.click('.start-menu .new-game-mode [data-mode="sandbox"]');
    const network = all.find(row => row.id === city);
    await page.click('.start-menu .new-game-real');
    const dialog = page.locator('.real-networks');
    await dialog.locator(`[data-city="${network.start}"]`).press('Enter');
    if (network.country) await dialog.locator(`[data-network="${city}"]`).click();
    if (SHOTS && city === cities[0]) await page.screenshot({ path: join(OUT, 'networks.png') });
    await page.keyboard.press('Escape');
    await dialog.waitFor({ state: 'detached' });
    if (SHOTS && city === cities[0]) await page.screenshot({ path: join(OUT, 'sheet.png') });
    const failBefore = await page.evaluate(() => {
      try { return JSON.parse(localStorage.getItem('tw-open-failures') ?? 'null')?.count ?? 0; } catch { return 0; }
    });
    const t0 = await page.evaluate(() => {
      window.__t = {};
      const t = performance.now();
      const mark = (k) => { if (!(k in window.__t)) window.__t[k] = Math.round(performance.now() - t); };
      const id = setInterval(() => {
        const w = window.tw?.world?.value;
        if ((w?.save?.lines?.length ?? 0) > 0) mark('drawn');
        const v = window.twDemand?.view?.();
        if (v?.final && window.__t.drawn !== undefined) mark('final');
        if (window.__t.final !== undefined && window.tw?.clock?.held?.peek() === false && !window.tw.clock.capped?.peek()) { mark('playable'); clearInterval(id); }
      }, 20);
      document.querySelector('.start-menu .new-game-start').click();
      return t;
    });
    await page.waitForFunction(({ key, failBefore }) => {
      if (window.__t?.[key] !== undefined) return true;
      try { return (JSON.parse(localStorage.getItem('tw-open-failures') ?? 'null')?.count ?? 0) > failBefore; } catch { return false; }
    }, { key: until, failBefore }, { timeout: 900000, polling: 1000 });
    const openFail = await page.evaluate(({ key, failBefore }) => {
      if (window.__t?.[key] !== undefined) return null;
      try {
        const f = JSON.parse(localStorage.getItem('tw-open-failures') ?? 'null');
        return (f?.count ?? 0) > failBefore ? f.recent?.[0] ?? {} : null;
      } catch { return {}; }
    }, { key: until, failBefore });
    if (openFail) throw new Error(`open failed: ${openFail.why ?? openFail.error ?? 'unknown'}`);
    Object.assign(row, await page.evaluate(() => {
      const w = window.tw.world.value;
      return { ...Object.fromEntries(Object.entries(window.__t).map(([k, v]) => [k, +(v / 1000).toFixed(1)])),
        lines: w.save.lines.length, stations: w.save.stations.length, sandbox: window.tw.mode?.peek?.() ?? null };
    }));
    if (SHOTS) {
      await page.waitForTimeout(3000);
      await page.screenshot({ path: join(OUT, `${city}.png`) });
    }
    void t0;
  } catch (e) {
    row.failed = e.message.split('\n')[0];
    await page?.screenshot({ path: join(OUT, `failed-${city}.png`) }).catch(() => {});
  } finally {
    row.errors = errors.slice(0, 5);
    await chrome.close();
  }
  rows.push(row);
  console.log(JSON.stringify(row));
  await writeFile(join(OUT, `load-${city}.json`), JSON.stringify(row, null, 1));
}
const bad = rows.filter((r) => r.failed || r.errors.length);
console.log(`${rows.length - bad.length} of ${rows.length} loaded and reached ${until} with no errors${bad.length ? '; not: ' + bad.map((r) => r.city).join(' ') : ''}`);
process.exit(bad.length ? 1 : 0);
