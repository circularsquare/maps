import { join } from 'node:path';
import { corePlan } from './cores.mjs';
import { ARTIFACTS, SHOTS, pickFreePort, startVite } from './lib.mjs';
import { openGame } from './lib/play.mjs';
import { progress } from './lib/progress.mjs';

process.env.TW_CORES_TIMEOUT = '2400';
corePlan();
const status = progress('Cairo');
const vite = await startVite(await pickFreePort());
const cairo = [31.2357, 30.0444];
let game;
try {
  status.note('opening big save');
  game = await openGame({ url: vite.url, saveVia: 'post', save: join(ARTIFACTS, 'perfbench/saves/player-big.save') });
  const { act, page, driver } = game;
  status.note('waiting for trips');
  await game.waitDemand({ timeout: 4800000 });
  await act.camera(cairo, 11);
  const settle = () => driver.state('settle', { timeout: 90000 });
  await settle();
  await page.locator('.travel-clock').click();
  await act.press(cairo);
  await page.mouse.move(20, 20);
  for (const zoom of [11, 13]) {
    if (zoom !== 11) await act.camera(cairo, zoom);
    for (const shade of ['light', 'dark']) {
      status.note(shade + ' zoom ' + zoom);
      await page.evaluate(value => { window.tw.shade.value = value; }, shade);
      await settle();
      await page.waitForFunction(() => {
        const map = window.tw.map, src = map.getSource('travel-time');
        if (!src || !document.querySelector('.travel-pin') || document.querySelector('.travel-key [role=status]')) return false;
        const bounds = map.getBounds();
        const width = src.coordinates[1][0] - src.coordinates[0][0];
        return Math.abs(width / (bounds.getEast() - bounds.getWest()) - 1.16) < 0.001;
      }, undefined, { timeout: 180000 });
      await settle();
      await game.shot(join(SHOTS, 'cairo-' + shade + '-' + zoom + '.png'));
    }
  }
  console.log(game.errors);
} finally {
  status.done();
  try { await game?.close(); } finally { vite.child.kill(); }
}
