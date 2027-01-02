// The downloadable game's one check: the real app, hidden and silent, against Chrome on the same build (about 8 minutes).
//   node trainworld/desktop/trial.mjs [--dist <built folder>] [--only start,disk,same,move,close,crash,web]
//   node trainworld/desktop/trial.mjs --packed <desktop_pack output directory> --packs <local packs>
// Steps: `start` the start menu opens, and closes at once; `disk` a file kept on disk is served with its host cut off; `same`
// the typical save opens with the street map from the web and Chrome's figures; `move` saves go in and out as
// files; `close` nothing is lost on closing (a build since T-8736); `crash` a page that
// crashes opens its game again, and asks once it crashes in a row; `web` a new city opens with nothing on disk (a
// published page, which names the web address of its data).
// A step the build can't run is named as open. Needs Electron unpacked at ELECTRON below and the internet.
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { once } from 'node:events';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { createServer } from 'node:net';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { GAME_NAVIGATION, GL, SHOTS, collectErrors, demandFinal, dismissLoadDialogs, launchChrome, playwright } from '../checks/lib.mjs';
import { corePlan, pythonExe } from '../checks/cores.mjs';
import { playerSave } from '../checks/lib/player-saves.mjs';
import { serveStatic } from '../checks/static-serve.mjs';
import { maps } from '../checks/twpaths.mjs';
import { progress } from '../checks/lib/progress.mjs';

const require = createRequire(import.meta.url);
const { INNER, PAGE } = require('./files.cjs'), { devDependencies } = require('./package.json');
const option = (name) => { const at = process.argv.indexOf('--' + name); return at < 0 ? undefined : process.argv[at + 1]; };
const packed = option('packed'), packs = option('packs');
if (packed && (!packs || !existsSync(packs) || option('only'))) throw new Error('the packed trial needs --packs and runs as a whole');
const DIST = packed ? join(packed, 'trainsworld/resources/app/dist') : resolve(option('dist') ?? join(maps(), 'artifacts/trainworld/publish/v0.6-page/dist'));
const ONLY = option('only')?.split(',');
const HERE = dirname(fileURLToPath(import.meta.url)), HIDDEN = join(HERE, '../tools/hidden_desktop.py');
const archive = packed && join(packed, 'trainsworld-0.6-dirty-windows-x64.zip');
let program = join(maps(), `artifacts/trainworld/electron/v${devDependencies.electron}-win32-x64/electron.exe`);
for (const needed of [archive || program, HIDDEN, join(DIST, 'index.html')]) if (!existsSync(needed)) { console.error('missing: ' + needed); process.exit(1); }

function unpack(name) {
  const folder = join(OUT, name);
  execFileSync(pythonExe(), ['-m', 'zipfile', '-e', archive, folder], { windowsHide: true });
  program = join(folder, 'trainsworld/trainsworld.exe');
}

const index = readFileSync(join(DIST, 'index.html'), 'utf8'), published = index.includes('name="tw-data"');
const closes = readdirSync(join(DIST, 'assets')).some((f) => /^index-.*\.js$/.test(f) && readFileSync(join(DIST, 'assets', f), 'utf8').includes('twClosing'));
process.env.TW_CORES_TIMEOUT ??= '14400'; // nobody waits for this check, so it can stand in a long queue
if (option('only') === 'start') process.env.TW_CORES_WANT ??= '1';
const { workers } = corePlan() ?? { workers: 2 };
const QUERY = `?lang=en&debug=1&acct=off&demandWorkers=${workers}`;
const SAVE = { name: 'typical.save', file: playerSave('typical') };
const QUESTION = "This game isn't saved. Close anyway?", FAILED = 'Failed to load :( Try reloading the page.';
mkdirSync(SHOTS, { recursive: true });
const OUT = packed ? mkdtempSync(join(SHOTS, 'zip-')) : join(SHOTS, 'desktop-trial');
const status = progress('desktop trial');
if (!packed) rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });
let starts = 0;
const say = (...words) => console.log(new Date().toISOString().slice(11, 19), ...words);

/** the page's file picker is handed `window.__file`, so that no file window opens */
const handFile = () => {
  const click = HTMLInputElement.prototype.click;
  HTMLInputElement.prototype.click = function () {
    if (this.type !== 'file') return click.call(this);
    const held = new DataTransfer();
    held.items.add(new File([window.__file.bytes], window.__file.name));
    this.files = held.files;
    this.dispatchEvent(new Event('change', { bubbles: true }));
  };
};

/** What both browsers' pages are watched for: errors, and the answers by host. An unpublished page looks for noritetsu's data
 * beside itself before the web (regionsJson.ts), and the app has none there. */
function watch(page) {
  const seen = { errors: [], hosts: {} };
  collectErrors(page, seen.errors, /favicon|ERR_BLOCKED_BY_CLIENT/, /noritetsu\/regions\.json$/);
  page.on('response', (r) => { const host = new URL(r.url()).host; if (r.ok()) seen.hosts[host] = (seen.hosts[host] ?? 0) + 1; });
  return seen;
}

/** The app on `data`, a folder in OUT that holds its saves from one start to the next. Through tools/hidden_desktop.py, so
 * not even an error box of Electron's own can show; never through Playwright's launcher, whose shell can garble a path. */
async function startApp(data, switches = [], manifest) {
  const main = packed ? join(dirname(program), 'resources/app/main.cjs') : join(HERE, 'main.cjs');
  execFileSync(process.execPath, ['--check', main], { windowsHide: true }); // Electron answers a broken one with a box
  const own = join(OUT, data), downloads = join(OUT, 'downloads'), pipe = `\\\\.\\pipe\\tw-trial-${process.pid}-${++starts}`;
  mkdirSync(downloads, { recursive: true });
  const base = (name) => index.match(new RegExp('name="' + name + '" content="([^"]+)"'))[1];
  const bases = packed && { [base('tw-data')]: '', [base('tw-terrain')]: 'terrain-world/' };
  const env = { ...process.env, TW_APP_TRIAL: JSON.stringify({ data: own, downloads, pipe, manifest, packs, bases }) };
  delete env.ELECTRON_RUN_AS_NODE;
  delete env.NODE_OPTIONS;
  const server = createServer().listen(pipe), connected = once(server, 'connection');
  await once(server, 'listening');
  const child = spawn(pythonExe(), [HIDDEN, program, '--remote-debugging-port=0', ...switches, ...(packed ? [] : [`--dist=${DIST}`, HERE])], { env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] });
  const ended = new Promise((done) => { child.once('exit', done); child.once('error', done); }).then(() => server.close());
  const windows = [];
  createInterface({ input: child.stdout }).on('line', (line) => { const said = JSON.parse(line); if (said.window) windows.push(said.window); if (said.exit) say('the app ended with', said.exit); });
  let printed = '', app, page, seen, attach;
  const start = new Promise((done, fail) => {
    child.stderr.setEncoding('utf8').on('data', (text) => { printed += text; const m = /DevTools listening on (ws:\S+)/.exec(printed); if (m) done(m[1]); });
    void ended.then(() => fail(new Error('the app ended at its start')));
    setTimeout(fail, 60000, new Error('the app did not start in a minute')).unref();
  });
  try {
    const { chromium } = await playwright();
    // noDefaults: Playwright would take the app's downloads for itself
    const at = await start;
    attach = async () => {
      const [ctx] = (await chromium.connectOverCDP(at, { noDefaults: true })).contexts();
      return ctx.pages()[0] ?? ctx.waitForEvent('page', { timeout: 60000 });
    };
    page = await attach();
    [app] = await connected;
    await page.waitForURL((url) => url.href === PAGE, { timeout: 60000 }); // the app's own first load, which would cut the next one short
    seen = watch(page);
    page.on('dialog', (d) => d.dismiss().catch(() => {})); // "leave page?", which the app answers and may be gone by then
    await page.addInitScript(handFile);
    await page.goto(PAGE + QUERY, GAME_NAVIGATION);
  } catch (err) {
    child.kill();
    await ended;
    throw Object.assign(err, { message: `${err.message}\nwindows: ${windows.join(', ') || 'none'}\n${printed}`, startFailed: true });
  }
  const waiting = new Map();
  createInterface({ input: app.on('error', () => {}) }).on('line', (line) => { const said = JSON.parse(line); waiting.get(said.id)(said); });
  const tell = (what = {}) => new Promise((done, fail) => {
    waiting.set(waiting.size, done);
    app.write(JSON.stringify({ id: waiting.size - 1, ...what }) + '\n');
    void ended.then(() => fail(new Error('the app has ended')));
  });
  return {
    page, seen, downloads, tell,
    /** the page after a crash: Playwright gives up on the old one */
    attach,
    /** the window's cross */
    cross: () => tell({ close: true }),
    /** whether the app ends within `ms` */
    ends: (ms) => Promise.race([ended.then(() => true), new Promise((done) => setTimeout(done, ms, false))]),
    async quit(expected = []) {
      const { shown, asked, permissions } = await tell();
      say('permissions asked', JSON.stringify(permissions));
      await this.cross();
      assert.ok(await this.ends(20000), 'the app did not close');
      assert.deepEqual([shown, asked], [0, expected], 'the window showed, or the app asked something');
    },
    /** ends it if it still runs, and says so if any window showed on its desktop */
    async kill() { child.kill(); await ended; assert.deepEqual(windows, [], 'a window opened'); },
  };
}

const atMenu = (page) => page.waitForFunction(() => !!document.querySelector('.start-menu'), null, { timeout: 180000 });
const gameOpen = async (page) => {
  await page.waitForFunction(() => window.tw?.world?.value?.save?.lines?.length > 5, null, { timeout: 600000 });
  await dismissLoadDialogs(page, { timeout: 600000 });
};
async function loadFile(page, { name, file }) {
  await page.waitForSelector('.start-file, .new-game-foot', { timeout: 180000 });
  const back = page.locator('.new-game-foot button:not(.start-new)'); // with no saves the menu opens on New game
  if (await back.count()) await back.click();
  await page.evaluate(([bytes, name]) => { window.__file = { bytes: Uint8Array.from(atob(bytes), (c) => c.charCodeAt(0)), name }; }, [readFileSync(file).toString('base64'), name]);
  await page.getByRole('button', { name: 'Load from file' }).click();
  await gameOpen(page);
}
/** opens the game kept in the app from its start menu */
async function openKept(page) {
  await atMenu(page);
  await page.getByText('typical', { exact: true }).first().click({ timeout: 30000 });
  await gameOpen(page);
}
const network = (page) => page.evaluate(() => { const { lines, stations } = window.tw.world.value.save; return { lines: lines.length, stations: stations.length }; });
async function figures(page) {
  await demandFinal(page, { timeout: 40 * 60000, lines: 0, polling: 1000 });
  return { ...await network(page), riders: await page.evaluate(() => Math.round([...window.twDemand.view().lines.values()].reduce((sum, l) => sum + (l.ridersPerDay ?? 0), 0))) };
}
/** ms until the street map is drawn at a place the save hasn't shown, and the roads drawn there */
const streets = (page) => page.evaluate(async () => {
  const { map } = window.tw, from = performance.now();
  map.jumpTo({ center: [18.0686, 59.3293], zoom: 13 });
  do await new Promise((done) => setTimeout(done, 50)); while (!map.areTilesLoaded() && performance.now() - from < 60000);
  const ms = Math.round(performance.now() - from);
  await new Promise((done) => setTimeout(done, 1000));
  return { ms, roads: map.queryRenderedFeatures().filter((f) => f.sourceLayer === 'transportation').length };
});
const rename = (page, name) => page.evaluate(async (name) => {
  const station = window.tw.world.value.save.stations.find((s) => s.built !== false);
  const done = await window.tw.client.edit({ op: 'renameStation', node: station.num, name });
  if (!done.ok) throw new Error('not renamed: ' + done.issues);
}, name);
const named = (page, name) => page.evaluate((name) => JSON.stringify(window.tw.world.value.save.stations).includes(name), name);

async function inChrome(use) {
  const server = await serveStatic(DIST);
  const chrome = await launchChrome({ prefix: 'tw-desktop-', args: [...GL, '--mute-audio'], deviceScaleFactor: 1 });
  try {
    const page = await chrome.ctx.newPage(), seen = watch(page);
    await page.addInitScript(handFile);
    await page.goto(server.url + QUERY, GAME_NAVIGATION);
    return await use(page, seen);
  } finally { await chrome.close(); await server.close(); }
}
async function inApp(data, use, switches) {
  const app = await startApp(data, switches);
  try { const got = await use(app); await app.quit(); return got; }
  finally { await app.kill(); }
}

const STEPS = {
  async start() {
    await inApp('start', async ({ page }) => { await atMenu(page); await page.screenshot({ path: join(OUT, 'start.png') }); });
  },
  async disk() {
    const folder = join(OUT, 'disk/files/data.anita.garden/trial');
    mkdirSync(folder, { recursive: true });
    writeFileSync(join(folder, 'ground.bin'), 'kept on disk');
    await inApp('disk', async ({ page }) => {
      await atMenu(page);
      const ask = (file) => page.evaluate((url) => fetch(url).then((r) => r.text(), () => 'failed'), INNER + 'data.anita.garden/trial/' + file);
      assert.equal(await ask('ground.bin'), 'kept on disk');
      assert.equal(await ask('other.bin'), 'failed', 'the host was not cut off');
    }, ['--host-resolver-rules=MAP data.anita.garden ~NOTFOUND']);
  },
  async same() {
    const look = async (page, seen) => {
      await loadFile(page, SAVE);
      const now = await figures(page), map = await streets(page);
      assert.ok(map.roads > 0 && seen.hosts['tiles.openfreemap.org'] > 0, 'no street map from the web');
      assert.deepEqual(seen.errors, [], 'page errors');
      return { now, map };
    };
    const app = await inApp('same', async ({ page, seen }) => { const got = await look(page, seen); await page.screenshot({ path: join(OUT, 'app.png') }); return got; });
    say('app', JSON.stringify(app));
    const chrome = await inChrome(look);
    say('Chrome', JSON.stringify(chrome));
    assert.deepEqual(app.now, chrome.now);
  },
  async move() {
    const before = await inApp('move', async ({ page, downloads }) => {
      await loadFile(page, SAVE);
      await page.getByRole('button', { name: 'Saved games' }).first().click();
      await page.getByRole('button', { name: 'Download as a file' }).first().click();
      const until = Date.now() + 60000;
      while (!readdirSync(downloads).some((f) => f.endsWith('.save'))) { assert.ok(Date.now() < until, 'no file came'); await page.waitForTimeout(250); }
      // else a full disk empties it; asked at the first save (saveSafety.ts)
      await page.waitForFunction(() => navigator.storage.persisted(), null, { timeout: 60000 });
      return network(page);
    });
    const name = readdirSync(join(OUT, 'downloads')).find((f) => f.endsWith('.save'));
    const after = await inChrome(async (page) => { await loadFile(page, { name, file: join(OUT, 'downloads', name) }); return network(page); });
    say(name, JSON.stringify(after));
    assert.deepEqual(after, before);
  },
  async close() {
    const start = async (use) => { const app = await startApp('close'); try { await use(app); } finally { await app.kill(); } };
    const shut = async (app, what) => {
      const from = Date.now();
      await app.cross();
      assert.ok(await app.ends(9000), `${what}: the window stayed`);
      say(what, 'closed in', Date.now() - from, 'ms');
    };
    await start(async (app) => { await atMenu(app.page); await shut(app, 'start menu'); });
    await start(async (app) => {
      await loadFile(app.page, SAVE);
      await rename(app.page, 'Trial one');
      await shut(app, 'after a rename');
    });
    await start(async (app) => {
      await openKept(app.page);
      assert.ok(await named(app.page, 'Trial one'), 'the last edit was lost');
      // the save goes its way, but the app never hears of it
      await app.page.evaluate(() => { window.__save = window.twClosing.save; window.twClosing.save = () => { void window.__save(); return new Promise(() => {}); }; });
      await app.tell({ answer: 'Keep playing' });
      const from = Date.now();
      await app.cross();
      await app.cross();
      assert.ok(!await app.ends(12000), 'closed without an answer from the page');
      assert.deepEqual((await app.tell()).asked, [QUESTION]);
      say('asked once after the limit, kept playing', Date.now() - from, 'ms');
      await app.page.evaluate(() => { window.twClosing.save = window.__save; });
      await rename(app.page, 'Trial two');
      await shut(app, 'after Keep playing');
    });
    await start(async (app) => {
      await openKept(app.page);
      assert.ok(await named(app.page, 'Trial two'), 'nothing was saved after Keep playing');
      await rename(app.page, 'Trial three');
      // two saves are written but heard of too late, and the player edits on after the first has let the slot go: the question
      // comes twice, and a third answer would be Keep playing
      await app.page.evaluate(() => {
        const save = window.twClosing.save; let late = 2;
        window.twClosing.save = () => (late-- > 0 ? save().then(() => { window.__let = true; return new Promise(() => {}); }) : save());
      });
      await app.tell({ answer: 'Save and close' });
      await app.tell({ answer: 'Save and close' });
      const from = Date.now();
      await app.cross();
      await app.page.waitForFunction(() => window.__let, null, { timeout: 9000 });
      await rename(app.page, 'Trial four');
      assert.ok(await app.ends(30000), 'Save and close: the window stayed');
      say('Save and close, twice after a late answer, closed in', Date.now() - from, 'ms');
    });
    await start(async (app) => {
      await openKept(app.page);
      assert.ok(await named(app.page, 'Trial four'), 'Save and close did not save');
      // a save that fails, with the page holding itself as it does then
      await app.page.evaluate(() => { window.twClosing.save = () => Promise.reject(new Error('full')); addEventListener('beforeunload', (e) => e.preventDefault()); });
      await app.tell({ answer: 'Close' });
      await shut(app, 'unsaved, on Close');
    });
  },
  async crash() {
    const app = await startApp('crash'), crash = async () => { await app.tell({ crash: true }); await new Promise((done) => setTimeout(done, 3000)); };
    try {
      await loadFile(app.page, SAVE);
      await app.page.waitForFunction(() => JSON.parse(sessionStorage.getItem('tw-load-started') ?? '{}').playing, null, { timeout: 60000 });
      const before = await network(app.page);
      await crash();
      const page = await app.attach();
      await gameOpen(page);
      assert.deepEqual(await network(page), before);
      const steps = await page.evaluate(() => Object.values(JSON.parse(localStorage.getItem('anitabuilder-lighter') ?? '{}')).map((save) => save.step));
      assert.deepEqual(steps, [1], 'the game did not open one step lighter');
      assert.deepEqual((await app.tell()).asked, [], 'asked at the first crash');
      say('crashed once: the game is back, one step lighter');
      await page.waitForTimeout(2000); // the window looks once a second whether a game is open
      await app.tell({ answer: 'Reload page' });
      await app.tell({ answer: 'Close' });
      await crash();
      assert.deepEqual((await app.tell()).asked, [], 'asked though a game had been open');
      await crash();
      assert.deepEqual((await app.tell()).asked, [FAILED]);
      await app.tell({ crash: true });
      assert.ok(await app.ends(9000), 'Close: the window stayed');
      say('crashed twice in a row: asked, reloaded, asked again, closed');
    } finally { await app.kill(); }
  },
  async web() {
    await inApp('web', async ({ page, seen }) => {
      await page.goto(`${PAGE}${QUERY}&new=1&city=sin`, GAME_NAVIGATION);
      await page.waitForFunction(() => window.tw?.startup?.value === 'ready' && window.tw.map?.areTilesLoaded(), null, { timeout: 300000 });
      await page.screenshot({ path: join(OUT, 'web.png') });
      say('answers by host', JSON.stringify(seen.hosts));
      assert.ok(seen.hosts['data.anita.garden'] > 0 && seen.hosts['tiles.openfreemap.org'] > 0, 'data and map from the web');
      assert.ok(!existsSync(join(OUT, 'web/files')), 'files were kept on disk');
      assert.deepEqual(seen.errors, [], 'page errors');
    });
  },
};
if (packed) {
  STEPS.replace = async () => {
    unpack('first');
    await inApp('packed', async ({ page }) => {
      await loadFile(page, SAVE);
      await rename(page, 'Windows zip trial');
    });
    rmSync(join(OUT, 'first'), { recursive: true, maxRetries: 10, retryDelay: 200 });
    unpack('second');
    await inApp('packed', async ({ page }) => {
      await openKept(page);
      assert.ok(await named(page, 'Windows zip trial'), 'lost the save after replacing the folder');
    });
  };
  STEPS.updates = async () => {
    const newer = { downloads: [{ version: '0.7', dataVersion: 'v0.7', files: [{ url: 'https://example.org/a.zip', size: 1, sha256: 'a'.repeat(64) }] }] };
    const check = async (name, manifest, expected) => {
      const app = await startApp(name, [], manifest);
      try {
        await atMenu(app.page);
        const { headers, opened } = await Promise.race([app.tell({ waitForUpdate: true }), new Promise((_, fail) => {
          setTimeout(fail, 30000, new Error('no update check after opening')).unref();
        })]);
        if (name === 'store') assert.equal(headers, undefined);
        else {
          assert.ok(headers, 'no release request');
          assert.equal(new Headers(headers).get('user-agent'), 'trainsworld');
          assert.equal(new Headers(headers).get('cookie'), null);
        }
        assert.deepEqual(opened, []);
        await app.quit(expected);
        say(name, expected.length ? 'Later' : 'no question');
      } finally { await app.kill(); }
    };
    await check('updates', newer, ['trainsworld 0.7 is out! You have 0.6.']);
    await check('updates', newer, []);
    await check('offline', undefined, []);
    mkdirSync(join(OUT, 'places/files'), { recursive: true });
    writeFileSync(join(OUT, 'places/files/place'), 'kept');
    await check('places', newer, ['trainsworld 0.7 is out! your downloads are for 0.6.']);
    writeFileSync(join(dirname(program), 'store'), '', { flag: 'wx' });
    await check('store', newer, []);
  };
}
const OPEN = { close: !closes && 'the build has no save for closing (T-8736)', web: !published && 'the page names no web address for its data' };

let failed = 0;
for (const [name, step] of Object.entries(STEPS)) {
  if (packed && !['replace', 'updates'].includes(name)) continue;
  if (ONLY && !ONLY.includes(name)) continue;
  if (OPEN[name]) { say('OPEN', name + ':', OPEN[name]); continue; }
  say('step', name);
  try { await step(); say('PASS', name); }
  catch (err) {
    failed++;
    say('FAIL', name + ':', err.message, err.stack);
    if (packed || err.startFailed || name === 'start') break; // the next start would fail the same way
  }
}
const left = execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', "(Get-CimInstance Win32_Process -Filter \"Name='electron.exe' OR Name='trainsworld.exe'\").CommandLine"], { windowsHide: true, encoding: 'utf8' })
  .split('\n').filter((line) => line.includes(OUT) || line.includes(HERE));
if (left.length) { failed++; say('FAIL processes left:', left.join('\n')); }
if (packed) rmSync(OUT, { recursive: true, maxRetries: 10, retryDelay: 200 });
else for (const data of ['start', 'same', 'move', 'disk', 'close', 'crash', 'web']) rmSync(join(OUT, data), { recursive: true, force: true, maxRetries: 10, retryDelay: 200 });
status.done();
say(failed ? 'desktop trial: FAILED' : 'desktop trial: PASSED');
process.exit(failed ? 1 : 0);
