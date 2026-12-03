// T-5215: verify non-beta (live) build never exposes synced beta games as accountOnly cards
// before listOtherDbCloudIds resolves, and downloadAccountGame refuses to double-tie them.
import assert from 'node:assert/strict';
import { createServer } from 'node:net';
import { collectErrors, launchChrome, startVite } from './lib.mjs';

function portFree(port) {
  return new Promise((resolve) => {
    const s = createServer();
    s.once('error', () => resolve(false));
    s.once('listening', () => s.close(() => resolve(true)));
    s.listen(port, '127.0.0.1');
  });
}

async function pickFreePort() {
  const start = Math.floor(Math.random() * 100);
  for (let i = 0; i < 100; i++) {
    const p = 6100 + ((start + i) % 100);
    if (await portFree(p)) return p;
  }
  throw new Error('no free port in 6100-6199');
}

process.env.TW_CORES_WANT ??= '1';
process.env.TW_CORES_MIN ??= '1';

let vite = null;
let chrome = null;
const errors = [];

try {
  const port = await pickFreePort();
  vite = await startVite(port);
  chrome = await launchChrome({ prefix: 'tw-t5215-race-', size: [1280, 800] });
  const page = await chrome.ctx.newPage();
  collectErrors(page, errors);

  const fetchedGameIds = [];
  await page.route('http://127.0.0.1:8083/**', async (route) => {
    const url = route.request().url();
    if (url.includes('/noritetsu/config')) {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({ googleClientId: '', dev: true, password: false, signIn: true, trainworld: true, trainworldGames: true }),
      });
      return;
    }
    const m = url.match(/\/trainworld\/games\/([^/?]+)/);
    if (m) {
      fetchedGameIds.push(m[1]);
      await route.fulfill({ status: 200, contentType: 'application/octet-stream', body: '' });
      return;
    }
    await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify({ games: [], deleted: [] }) });
  });

  await page.goto(`${vite.url}?acct=local`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('.start-menu', { timeout: 20000 });

  // Seed "anitabuilder-beta" with a synced beta save ("g-beta-synced")
  await page.evaluate(async () => {
    await new Promise((resolve, reject) => {
      const req = indexedDB.open('anitabuilder-beta', 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains('saves')) db.createObjectStore('saves');
      };
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('saves', 'readwrite');
        const os = tx.objectStore('saves');
        os.put({ bytes: new Uint8Array([1, 2, 3, 4]), name: 'Beta Synced City', at: Date.now(), day: 5, cities: ['nyc'], lines: 1, stations: 2, cash: 1000 }, 'slot-beta-1');
        os.put({ id: 'g-beta-synced', acct: 'acct-probe', rev: 2, syncedAt: Date.now() }, 'sync:slot-beta-1');
        tx.oncomplete = () => { db.close(); resolve(); };
        tx.onerror = () => reject(tx.error);
      };
      req.onerror = () => reject(req.error);
    });
  });

  // Verify module-level behavior in live build
  const res = await page.evaluate(async () => {
    const { listOtherDbCloudIds } = await import('/src/workers/saveFile.ts');
    const { accountOnly, accountOtherOnly, accountList, deleteVersions, downloadAccountGame } = await import('/src/game/accountGames.ts');
    const { accountConfig, accountState, cloudContext, session } = await import('/src/game/account.ts');

    const gBeta = { id: 'g-beta-synced', name: 'Beta Synced City', savedAt: Math.floor(Date.now() / 1000), rev: 2, pictureRev: 0, facts: { level: 68, channel: 'beta', day: 5, cities: ['nyc'] } };
    const gBetaRemote = { id: 'g-beta-remote', name: 'Beta Remote City', savedAt: Math.floor(Date.now() / 1000), rev: 1, pictureRev: 0, facts: { level: 68, channel: 'beta', day: 3, cities: ['nyc'] } };
    const gRemote = { id: 'g-remote-only', name: 'Remote Only City', savedAt: Math.floor(Date.now() / 1000), rev: 1, pictureRev: 0, facts: { level: 68, day: 2, cities: ['nyc'] } };

    accountList.value = { games: [gBeta, gBetaRemote, gRemote], deleted: [] };

    const beforeResolve = accountOnly([], null).map((g) => g.id);
    const otherBeforeResolve = accountOtherOnly([], null).map((g) => g.id);
    const ids = await listOtherDbCloudIds('anitabuilder-beta');
    const afterResolve = accountOnly([], ids).map((g) => g.id);
    const otherAfterResolve = accountOtherOnly([], ids).map((g) => g.id);

    // Enable cloudContext().on so downloadAccountGame / deleteVersions actually reach the channel guards
    accountState.value = 'on';
    accountConfig.value = { googleClientId: '', dev: true, password: false, signIn: true, trainworld: true, trainworldGames: true };
    session.value = { token: 't', account: { id: 'acct-probe', logins: [], email: '' } };
    const ctxOn = !!cloudContext()?.on;
    const dlBeta = await downloadAccountGame(gBeta);
    const dlBetaRemote = await downloadAccountGame(gBetaRemote);
    const delBetaRemote = await deleteVersions([{ kind: 'account', game: gBetaRemote, at: 0, edit: 0 }]);

    return {
      beforeResolve,
      otherBeforeResolve,
      ids: [...ids],
      afterResolve,
      otherAfterResolve,
      ctxOn,
      dlBeta,
      dlBetaRemote,
      delBetaRemote,
    };
  });

  const fetchedBeforeRemote = [...fetchedGameIds];
  await page.evaluate(async () => {
    const { downloadAccountGame } = await import('/src/game/accountGames.ts');
    const gRemote = { id: 'g-remote-only', name: 'Remote Only City', savedAt: Math.floor(Date.now() / 1000), rev: 1, pictureRev: 0, facts: { level: 68, day: 2, cities: ['nyc'] } };
    await downloadAccountGame(gRemote);
  });

  assert.deepEqual(res.beforeResolve, [], 'accountOnly must return [] before otherIds resolves in live');
  assert.deepEqual(res.otherBeforeResolve, [], 'accountOtherOnly must return [] before otherIds resolves in live');
  assert.deepEqual(res.ids, ['g-beta-synced'], 'listOtherDbCloudIds must return beta sync id');
  assert.deepEqual(res.afterResolve, ['g-remote-only'], 'accountOnly must exclude both local and remote beta games');
  assert.deepEqual(res.otherAfterResolve, ['g-beta-remote'], 'accountOtherOnly must list remote beta games not in local beta DB');
  assert.equal(res.ctxOn, true, 'cloudContext().on must be true so downloadAccountGame reaches the channel guards');
  assert.equal(res.dlBeta, null, 'downloadAccountGame must refuse g-beta-synced when present in beta DB');
  assert.equal(res.dlBetaRemote, null, 'downloadAccountGame must refuse remote beta account game in live');
  assert.deepEqual(fetchedBeforeRemote, [], 'downloadAccountGame must not fetch refused beta games');
  assert.ok(fetchedGameIds.includes('g-remote-only'), 'downloadAccountGame must proceed to fetch a non-beta remote game');
  assert.ok(res.delBetaRemote.length > 0, 'deleteVersions must refuse deleting a remote beta account game in live');

  // Reload page and check StartMenu DOM: beta saves appear under Copy from beta, never as deletable main cards
  await page.reload({ waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('ul.start-other-saves li[data-other-slot="slot-beta-1"]', { timeout: 15000 });
  const domCheck = await page.evaluate(async () => {
    const { accountList } = await import('/src/game/accountGames.ts');
    accountList.value = {
      games: [
        { id: 'g-beta-synced', name: 'Beta Synced City', savedAt: Math.floor(Date.now() / 1000), rev: 2, pictureRev: 0, facts: { level: 68, channel: 'beta', day: 5, cities: ['nyc'] } },
        { id: 'g-beta-remote', name: 'Beta Remote City', savedAt: Math.floor(Date.now() / 1000), rev: 1, pictureRev: 0, facts: { level: 68, channel: 'beta', day: 3, cities: ['nyc'] } },
      ],
      deleted: [],
    };
    await new Promise((r) => setTimeout(r, 100));
    const remoteOtherEl = document.querySelector('ul.start-other-saves li[data-other-account="g-beta-remote"]');
    return {
      otherCard: !!document.querySelector('ul.start-other-saves li[data-other-slot="slot-beta-1"]'),
      otherRemoteCard: !!remoteOtherEl,
      otherRemoteHasDelete: !!remoteOtherEl?.querySelector('.start-delete'),
      mainBetaCard: !!document.querySelector('ul.start-saves:not(.start-other-saves) li[data-origin] button[data-slot="account:g-beta-synced"]'),
      mainRemoteBetaCard: !!document.querySelector('ul.start-saves:not(.start-other-saves) li[data-origin] button[data-slot="account:g-beta-remote"]'),
    };
  });

  assert.equal(domCheck.otherCard, true, 'Copy from beta local card should render');
  assert.equal(domCheck.otherRemoteCard, true, 'Copy from beta remote beta card should render');
  assert.equal(domCheck.otherRemoteHasDelete, false, 'Copy from beta remote beta card must have no delete button');
  assert.equal(domCheck.mainBetaCard, false, 'Synced beta game must not appear in main StartMenu list');
  assert.equal(domCheck.mainRemoteBetaCard, false, 'Remote beta game must not appear in main StartMenu list');
  assert.deepEqual(errors, [], `Unexpected browser errors: ${errors.join('; ')}`);

  console.log('PASS t5215-live-race-probe:', JSON.stringify({ res, domCheck }));
} finally {
  if (chrome) await chrome.close().catch(() => {});
  if (vite?.child) try { vite.child.kill(); } catch {}
}
