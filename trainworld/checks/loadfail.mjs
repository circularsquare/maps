// Run from maps: node trainworld/checks/loadfail.mjs [port] [--dist <built folder>]   (default 6191; about 2 minutes)
// A load that meets a transient failure (loadfail, 2026-11-06: Anita's North America save failed once
// at "Failed to load" and opened fine on the next two tries). Own Vite on `port`, headless Chrome:
// 1. the first download of each WASM file (track model, demand) is cut off; the game retries it
//    (in the preload before the workers start) and the game and its demand still start.
// 2. a load that cannot finish (`?quietMs=1`, the watchdog at once) shows its reason under the
//    failure sentence (`.load-why`) and logs it to the console.
// 3. the page's own files fail or hang (app/page-start.js): one reload, then a message with a button.
//    With `--dist`, only these, on a production build (it alone has a stylesheet and chunks).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { GAME_NAVIGATION, launchChrome, startVite } from './lib.mjs';
import { serveStatic } from './static-serve.mjs';

const args = process.argv.slice(2);
const at = args.indexOf('--dist');
const dist = at < 0 ? null : args.splice(at, 2)[1];
const port = Number(args[0] ?? 6191);
let url, stop;
if (dist) {
  const server = await serveStatic(dist);
  url = server.url;
  stop = server.close;
} else {
  const vite = await startVite(port);
  url = vite.url;
  stop = () => vite.child.kill();
}
const { ctx, close } = await launchChrome({ prefix: 'tw-loadfail-', size: [1200, 800] });
let failed = false;

// the files to cut: the build names its own in index.html; on the dev server, main.ts and a module it imports
const built = dist && readFileSync(join(dist, 'index.html'), 'utf8');
const MAIN = built ? built.match(/<script type="module"[^>]*src="\.(\/[^"]+)"/)[1] : '/src/main.ts';
const CHUNK = built ? /\/assets\/registry-\w+\.js$/ : '/src/game/today.ts';
const STYLE = built && built.match(/<link rel="stylesheet"[^>]*href="\.(\/[^"]+)"/)[1];
const MESSAGE = '#page-start', MENU = '.start-version';

/** A page on which `handle` answers each request for `file`, with its page loads counted. */
async function start(file, handle, { init } = {}) {
  const page = await ctx.newPage();
  if (init) await page.addInitScript(init);
  const seen = { loads: 0, asked: 0 };
  page.on('request', (r) => { if (r.isNavigationRequest() && r.frame() === page.mainFrame()) seen.loads++; });
  await page.route((u) => (typeof file === 'string' ? u.pathname === file : file.test(u.pathname)),
    (route) => handle(route, ++seen.asked));
  await page.goto(url, GAME_NAVIGATION);
  return { page, seen };
}
const cut = (route) => route.abort('connectionreset');
// the menu waits for the whole game's code (the dev server's first transform takes long); the message doesn't
const up = (page, selector) => page.waitForSelector(selector, { timeout: selector === MENU ? 90000 : 30000 });
/** long enough for a reload that should not come */
const settle = (page) => page.waitForTimeout(4000);

/** One case on its own page: a failure is reported and the next case still runs. */
async function pageStartCase(says, file, handle, body, options) {
  const { page, seen } = await start(file, handle, options);
  try {
    await body(page, seen);
    console.log('PASS  ' + says);
  } catch (e) {
    failed = true;
    console.log(`FAIL  ${says}: ${e.message.split('\n')[0]} (${seen.loads} page loads, the file asked for ${seen.asked} times)`);
  }
  await page.close();
}

async function pageStartCases() {
  await pageStartCase('a cut main script reloads once and the game starts', MAIN,
    (route, n) => (n === 1 ? cut(route) : route.continue()), async (page, seen) => {
      await up(page, MENU);
      assert.equal(seen.loads, 2, 'page loads after the main script is cut once');
      // never assert on the handle itself: a failure prints the whole of Playwright behind it (159 GB, 2026-12-27)
      assert.ok(!(await page.$(MESSAGE)), 'no message once the reload got in');
    });
  for (const [what, file, init] of [
    ['the main script', MAIN],
    ['a static chunk', CHUNK],
    ['the main script, with storage refused,', MAIN, () => Object.defineProperty(window, 'sessionStorage', { get() { throw new Error('refused'); } })],
  ]) {
    await pageStartCase(`${what} always cut: one reload, then the message and its button`, file, cut, async (page, seen) => {
      await up(page, MESSAGE);
      await settle(page);
      assert.equal(seen.loads, 2, `page loads with ${what} always cut`);
      await Promise.all([page.waitForEvent('domcontentloaded'), page.click(`${MESSAGE} button`)]);
      await up(page, MESSAGE);
      await settle(page);
      assert.equal(seen.loads, 3, `page loads after the message's button, ${what} still cut`);
    }, { init });
  }
  if (STYLE) {
    // the first failure comes late, after the game's scripts have run without their styles
    const late = async (route, n) => {
      if (n === 1) await new Promise((r) => setTimeout(r, 5000));
      await cut(route);
    };
    await pageStartCase('a stylesheet always cut: one reload, then the message, and its button works', STYLE, late, async (page, seen) => {
      await up(page, MESSAGE);
      // the game's scripts run all the same
      await page.waitForSelector(MENU, { state: 'attached', timeout: 90000 });
      await settle(page);
      assert.equal(seen.loads, 2, 'page loads with the stylesheet always cut');
      const tall = await page.evaluate(() => document.getElementById('map').clientHeight);
      assert.ok(tall < 2000, `the unstyled map stays small: ${tall} px`);
      await Promise.all([page.waitForEvent('domcontentloaded'), page.click(`${MESSAGE} button`, { timeout: 20000 })]);
      await up(page, MESSAGE);
      assert.equal(seen.loads, 3, 'page loads after the button, the stylesheet still cut');
    });
  }
  await pageStartCase("another site's stylesheet that fails leaves the game alone", '/foreign.css', cut, async (page, seen) => {
    await up(page, MENU);
    await page.waitForFunction(() => window.foreignFailed);
    assert.equal(await page.evaluate(() => window.foreignFailed), 'early', 'it failed while page-start.js was deciding');
    await settle(page);
    assert.equal(seen.loads, 1, 'no reload');
    assert.ok(!(await page.$(MESSAGE)), 'no message');
  }, { init: linkForeignSheet });
  let hold;
  const held = new Promise((r) => { hold = r; });
  await pageStartCase('a main script held past 90 s: the message, then the game without it', MAIN, (route) => hold(route), async (page, seen) => {
    const route = await held;
    await page.waitForFunction(() => window.fireSlowStart);
    await page.evaluate(() => window.fireSlowStart());
    await up(page, MESSAGE);
    await route.continue();
    await up(page, MENU);
    assert.ok(!(await page.$(MESSAGE)), 'the message goes when the game starts');
    assert.equal(seen.loads, 1, 'no reload for a slow file');
  }, { init: keepSlowTimer });
}

/** As an extension would: a stylesheet from elsewhere, here one that fails. Added once page-start.js is listening (there
 * is a body), and records whether it failed before the game started. */
function linkForeignSheet() {
  let started = false;
  document.addEventListener('tw-started', () => { started = true; });
  new MutationObserver((_, observer) => {
    if (!document.body) return;
    observer.disconnect();
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = 'https://elsewhere.invalid/foreign.css';
    link.onerror = () => { window.foreignFailed = started ? 'late' : 'early'; };
    document.head.appendChild(link);
  }).observe(document, { childList: true, subtree: true });
}

/** Keeps page-start.js's 90 s timer for the case to fire. Playwright's fake clock won't do: it replaces `performance`,
 * which the loop guard reads. */
function keepSlowTimer() {
  const real = window.setTimeout;
  window.setTimeout = (fn, ms, ...rest) => {
    if (ms !== 90000) return real(fn, ms, ...rest);
    window.setTimeout = real;
    window.fireSlowStart = fn;
    return 0;
  };
}

try {
  if (!dist) {
  // 1
  const page = await ctx.newPage();
  const cut = new Map();
  await page.route(
    (u) => u.pathname.endsWith('/sim_bg.wasm') && !u.searchParams.has('url') && !u.searchParams.has('import'),
    (route) => {
      const path = new URL(route.request().url()).pathname;
      if (cut.has(path)) return route.continue();
      cut.set(path, 1);
      return route.abort('connectionreset');
    },
  );
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(`${url}?debug=1&new=1&paused=1&v=${Date.now()}`, GAME_NAVIGATION);
  await page.waitForFunction(() => window.tw?.world?.value && window.tw?.client, undefined, { timeout: 180000 });
  const status = await page.waitForFunction(() => {
    const s = String(window.twDemand?.client?.status ?? '');
    return s === 'ready' || s.startsWith('failed') || document.querySelector('.loading-screen') ? s || 'failure screen' : null;
  }, undefined, { timeout: 180000, polling: 500 }).then((h) => h.jsonValue());
  assert.ok(cut.size >= 2, `cut ${cut.size} WASM downloads (${[...cut.keys()].join(', ')}), wanted the track model's and demand's`);
  assert.equal(status, 'ready', `demand after its WASM download was cut: ${status}`);
  assert.deepEqual(errors, [], 'page errors');
  console.log(`PASS  a cut WASM download is tried again  (${[...cut.keys()].map((p) => p.split('/').slice(-2).join('/')).join(', ')})`);
  await page.close();

  // 2
  const p2 = await ctx.newPage();
  const logged = [];
  // the demand WASM held back, so the game cannot be up before the watchdog looks
  await p2.route((u) => u.pathname.endsWith('/demand/sim_bg.wasm') && !u.searchParams.has('url') && !u.searchParams.has('import'), () => {});
  p2.on('console', (m) => { if (m.type() === 'error' && m.text().startsWith('load failed:')) logged.push(m.text()); });
  await p2.goto(`${url}?debug=1&new=1&paused=1&quietMs=1&v=${Date.now()}`, GAME_NAVIGATION);
  const why = await p2.waitForFunction(() => document.querySelector('.loading-screen .load-why')?.textContent, undefined, { timeout: 120000, polling: 250 }).then((h) => h.jsonValue());
  assert.ok(why.length > 0, 'a reason under the failure sentence');
  assert.ok(logged.some((l) => l.includes(why)), `the reason in the console: ${JSON.stringify(logged)}`);
  console.log(`PASS  the failure screen gives its reason  ("${why}")`);
  await p2.close();
  }
  await pageStartCases();
} catch (e) {
  failed = true;
  console.log('FAIL  ' + e.message.split('\n')[0]);
} finally {
  await close();
  await stop();
}
console.log(failed ? 'loadfail: FAILED' : 'loadfail: PASSED');
process.exit(failed ? 1 : 0);
