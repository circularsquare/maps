// T-5243: temporary browser probe for beta wording and disabled Community/sharing in beta
import assert from 'node:assert/strict';
import { collectErrors, launchChrome } from './lib.mjs';

process.env.TW_CORES_WANT ??= '1';
process.env.TW_CORES_MIN ??= '1';

const BASE_URL = 'http://localhost:6128/';
const errors = [];
let chrome = null;

try {
  chrome = await launchChrome({ prefix: 'tw-t5243-', size: [1280, 800] });
  const page = await chrome.ctx.newPage();
  collectErrors(page, errors);

  // Intercept /noritetsu/config so accountState becomes "on" and server advertises Community
  await page.route('**/noritetsu/config', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({
        googleClientId: '',
        dev: true,
        password: true,
        signIn: true,
        trainworld: true,
        trainworldGames: true,
        trainworldCommunity: true,
        trainworldCommunityPreview: true,
      }),
    });
  });

  // 1. Live mode: verify Community button is visible and copyFromBetaTip wording when beta DB has a save
  await page.goto(`${BASE_URL}?acct=local`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('.start-menu', { timeout: 20000 });

  // Seed a 0.4 save in "anitabuilder" and a beta save in "anitabuilder-beta" for tooltip checks
  await page.evaluate(async () => {
    const seed = (dbName, slotKey, name) => new Promise((resolve, reject) => {
      const req = indexedDB.open(dbName, 1);
      req.onupgradeneeded = () => {
        if (!req.result.objectStoreNames.contains('saves')) req.result.createObjectStore('saves');
      };
      req.onsuccess = () => {
        const db = req.result;
        const tx = db.transaction('saves', 'readwrite');
        tx.objectStore('saves').put(
          { bytes: new Uint8Array([1, 2, 3, 4]), name, at: Date.now(), day: 2, cities: ['nyc'], lines: 1, stations: 1, cash: 1000 },
          slotKey,
        );
        tx.oncomplete = () => { db.close(); resolve(); };
        tx.onerror = () => reject(tx.error);
      };
      req.onerror = () => reject(req.error);
    });
    await seed('anitabuilder', 'slot-04-probe', 'Live 0.4 Save');
    await seed('anitabuilder-beta', 'slot-beta-probe', 'Beta 0.5 Save');
  });

  await page.goto(`${BASE_URL}?acct=local`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('.start-menu', { timeout: 20000 });
  await page.waitForSelector('button.cm-start', { timeout: 10000 });
  await page.waitForSelector('.start-other-saves .start-save', { timeout: 10000 });

  const liveCopyTip = await page.getAttribute('.start-other-saves .start-save', 'data-tip');
  assert.equal(liveCopyTip, 'Opens a copy here, leaving your beta save as is');

  // 2. Beta mode with ?community and ?share=...: verify Community is disabled and wording updated
  await page.goto(`${BASE_URL}?acct=local&channel=beta&community&share=abcd2345`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('.start-menu', { timeout: 20000 });
  await page.waitForSelector('.beta-badge', { timeout: 10000 });
  await page.waitForSelector('.start-other-saves .start-save', { timeout: 10000 });

  const betaTopTip = await page.getAttribute('.beta-badge', 'data-tip');
  assert.equal(betaTopTip, '0.5 beta. Saves are kept separate from 0.4.');

  const betaCopyTip = await page.getAttribute('.start-other-saves .start-save', 'data-tip');
  assert.equal(betaCopyTip, 'Opens a copy in the beta, leaving your 0.4 save as is');

  const cmStartCount = await page.locator('button.cm-start').count();
  const cmPanelOpen = await page.locator('.community-panel').count();
  assert.equal(cmStartCount, 0, 'Community button must be hidden in beta');
  assert.equal(cmPanelOpen, 0, 'Community panel must not open from ?share= in beta');

  // Start a new game in beta to verify TopBar badge & no Community/Share buttons in Settings/Saves
  await page.goto(`${BASE_URL}?acct=local&channel=beta&city=nyc&new=1&demandWorkers=1`, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForSelector('#topbar .beta-badge', { timeout: 30000 });
  const topBarTip = await page.getAttribute('#topbar .beta-badge', 'data-tip');
  assert.equal(topBarTip, '0.5 beta. Saves are kept separate from 0.4.');

  assert.equal(await page.locator('button.cm-head, button.cm-share').count(), 0, 'No Community/Share buttons in beta game');

  assert.deepEqual(errors, [], `Browser errors: ${JSON.stringify(errors)}`);
  console.log('T-5243 probe PASS:', { liveCopyTip, betaTopTip, betaCopyTip, topBarTip, cmStartCount, cmPanelOpen });
} finally {
  await chrome?.close();
}
