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

  await page.goto(vite.url, { waitUntil: 'domcontentloaded', timeout: 30000 });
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
    const { accountOnly, accountList, downloadAccountGame } = await import('/src/game/accountGames.ts');
    const { session } = await import('/src/game/account.ts');

    const gBeta = { id: 'g-beta-synced', name: 'Beta Synced City', savedAt: Math.floor(Date.now() / 1000), rev: 2, pictureRev: 0, facts: { level: 44, channel: 'beta', day: 5, cities: ['nyc'] } };
    const gRemote = { id: 'g-remote-only', name: 'Remote Only City', savedAt: Math.floor(Date.now() / 1000), rev: 1, pictureRev: 0, facts: { level: 44, day: 2, cities: ['nyc'] } };

    accountList.value = { games: [gBeta, gRemote], deleted: [] };

    const beforeResolve = accountOnly([], null).map((g) => g.id);
    const ids = await listOtherDbCloudIds('anitabuilder-beta');
    const afterResolve = accountOnly([], ids).map((g) => g.id);

    // Simulate signed-in session so downloadAccountGame reaches the other-DB re-check
    session.value = { token: 't', account: { id: 'acct-probe', handle: 'probe' } };
    const dlBeta = await downloadAccountGame(gBeta);

    return {
      beforeResolve,
      ids: [...ids],
      afterResolve,
      dlBeta,
    };
  });

  assert.deepEqual(res.beforeResolve, [], 'accountOnly must return [] before otherIds resolves in live');
  assert.deepEqual(res.ids, ['g-beta-synced'], 'listOtherDbCloudIds must return beta sync id');
  assert.deepEqual(res.afterResolve, ['g-remote-only'], 'accountOnly must exclude g-beta-synced and keep g-remote-only');
  assert.equal(res.dlBeta, null, 'downloadAccountGame must refuse g-beta-synced when present in beta DB');

  // Reload page and check StartMenu DOM: beta save appears under Copy from beta, never as an account card
  await page.reload({ waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('ul.start-other-saves li[data-other-slot="slot-beta-1"]', { timeout: 15000 });
  const domCheck = await page.evaluate(async () => {
    const { accountList } = await import('/src/game/accountGames.ts');
    accountList.value = {
      games: [
        { id: 'g-beta-synced', name: 'Beta Synced City', savedAt: Math.floor(Date.now() / 1000), rev: 2, pictureRev: 0, facts: { level: 44, channel: 'beta', day: 5, cities: ['nyc'] } },
      ],
      deleted: [],
    };
    await new Promise((r) => setTimeout(r, 100));
    return {
      otherCard: !!document.querySelector('ul.start-other-saves li[data-other-slot="slot-beta-1"]'),
      mainBetaCard: !!document.querySelector('ul.start-saves:not(.start-other-saves) li[data-account="g-beta-synced"]'),
    };
  });

  assert.equal(domCheck.otherCard, true, 'Copy from beta card should render');
  assert.equal(domCheck.mainBetaCard, false, 'Synced beta game must not appear in main StartMenu list');
  assert.deepEqual(errors, [], `Unexpected browser errors: ${errors.join('; ')}`);

  console.log('PASS t5215-live-race-probe:', JSON.stringify({ res, domCheck }));
} finally {
  if (chrome) await chrome.close().catch(() => {});
  if (vite?.child) try { vite.child.kill(); } catch {}
}
