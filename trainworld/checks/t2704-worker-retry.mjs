// Run from maps: node trainworld/checks/t2704-worker-retry.mjs <url>      (about a minute)
// T-2704: a demand worker whose code did not download is tried again (demandClient.ts `scriptFailed`).
// Headless Chrome on a ?new=1 game:
// 1. the first download of the demand worker's script is cut off: a new worker takes its place and
//    demand still reaches ready;
// 2. every download of it cut off: the pool stops after its tries, with the reason on the failure screen;
// 3. T-2710: the same for the clock worker (clockClient.ts `spawnWorker`): cut once, the game starts;
//    cut on every try, the failure screen.
import assert from 'node:assert/strict';
import { GAME_NAVIGATION, launchChrome } from './lib.mjs';

const url = (process.argv[2] ?? 'http://localhost:6171/').replace(/\/?$/, '/');
const { ctx, close } = await launchChrome({ prefix: 'tw-workerretry-', size: [1200, 800] });
let failed = false;
async function exercise(worker, always) {
  const page = await ctx.newPage(), warned = [];
  let cut = 0, asked = 0;
  // Leave Vite's URL module and workerWarm's fetch intact so the worker itself sees the failure.
  await page.route(u => u.pathname.endsWith('/' + worker + '.worker.ts') && u.searchParams.has('worker_file'), route => {
    if (route.request().resourceType() === 'fetch') return route.continue();
    asked++;
    if (cut && !always) return route.continue();
    cut++;
    return route.abort('connectionreset');
  });
  page.on('console', m => {
    if (m.text().startsWith(worker) && m.text().includes('did not download; trying again')) warned.push(m.text());
  });
  try {
    await page.goto(`${url}?debug=1&new=1&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
    await page.waitForFunction(() => {
      const s = String(window.twDemand?.client?.status ?? '');
      return (s === 'ready' && !!window.tw?.world?.value) || s.startsWith('failed') || document.querySelector('.loading-screen .load-why')?.textContent;
    }, undefined, { timeout: 180000, polling: 500 });
    assert.ok(cut, `no ${worker} worker download intercepted`);
    if (always) {
      const why = await page.locator('.loading-screen .load-why').textContent({ timeout: 120000 });
      assert.match(why, worker === 'clock' ? /could not start/ : /could not be downloaded/, `the reason: ${why}`);
      console.log(`PASS  ${worker} never downloads, load stops: ${why}`);
    } else {
      assert.equal(cut, 1);
      const loaded = await page.evaluate(() => ({
        status: window.twDemand?.client.status,
        world: !!window.tw?.world?.value,
        why: document.querySelector('.loading-screen .load-why')?.textContent ?? '',
      }));
      assert.deepEqual(loaded, { status: 'ready', world: true, why: '' });
      assert.equal(warned.length, 1, JSON.stringify(warned));
      console.log(`PASS  ${worker} retried once, game and demand started (${asked} requests)`);
    }
  } catch (e) {
    const state = await page.evaluate(() => {
      const c = window.twDemand?.client;
      return { status: c?.status, isReady: [...(c?.memCtrl.isReady ?? [])], respawn: [...(c?.respawn.keys() ?? [])] };
    }).catch(() => ({}));
    console.log({ worker, always, cut, asked, warned, ...state });
    throw e;
  } finally {
    await page.close();
  }
}

try {
  for (const worker of ['demand', 'clock']) {
    await exercise(worker, false);
    await exercise(worker, true);
  }
} catch (e) {
  failed = true;
  console.log('FAIL  ' + e.message.split('\n')[0]);
} finally {
  await close();
}
console.log(failed ? 't2704-worker-retry: FAILED' : 't2704-worker-retry: PASSED');
process.exit(failed ? 1 : 0);
