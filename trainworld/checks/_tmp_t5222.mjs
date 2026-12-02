import { mkdir } from 'node:fs/promises';
import { openGame } from './lib/play.mjs';

const OUT = 'C:/Users/anita/.gemini/antigravity-cli/brain/c1d7bf2b-f67b-40d7-830a-29d7d48dc3ff/scratch/t5222-crowding.png';
await mkdir('C:/Users/anita/.gemini/antigravity-cli/brain/c1d7bf2b-f67b-40d7-830a-29d7d48dc3ff/scratch', { recursive: true });

const g = await openGame({ url: 'http://localhost:6124/', city: 'nyc', mode: 'sandbox' });
let ok = false;
try {
  await g.act.camera([-73.985, 40.75], 14);
  await g.act.tool('track', { type: 'regular', tracks: 2, snap: { real: false } });
  await g.act.drawTrack([[-74.00, 40.75], [-73.985, 40.75], [-73.97, 40.75]]);
  await g.act.placeStation([-73.998, 40.75]);
  await g.act.placeStation([-73.985, 40.75]);
  await g.act.placeStation([-73.972, 40.75]);
  await g.act.newLine([[-73.998, 40.75], [-73.985, 40.75], [-73.972, 40.75]], { name: 'T5222 Line', zoom: 15 });

  await g.page.locator('button[aria-label="Line crowding and upgrades"]').click();
  await g.page.locator('.cp-upg-sticky').first().waitFor({ state: 'visible', timeout: 10000 });

  const rows = await g.page.evaluate(() => {
    return [...document.querySelectorAll('.cp-upg-sticky')].map((el) => ({
      name: el.querySelector('.cp-upg-name')?.textContent?.trim(),
      btn: el.querySelector('.cp-bulk-btn:not(.cp-bulk-remove)')?.textContent?.trim(),
      tip: el.querySelector('.cp-bulk-btn:not(.cp-bulk-remove)')?.getAttribute('data-tip'),
    }));
  });
  console.log('ROWS:', JSON.stringify(rows));

  await g.page.screenshot({ path: OUT });

  const termRow = g.page.locator('.cp-upg-sticky', { hasText: 'Terminal' });
  await termRow.locator('.cp-bulk-btn:not(.cp-bulk-remove)').click();
  const askText = await g.page.locator('.ask p, .modal p, .dialog p').first().textContent().catch(() => null);
  console.log('ASK:', askText);
  await g.page.locator('button', { hasText: 'Build at ends' }).last().click();
  await g.page.waitForTimeout(300);

  const upgrades = await g.page.evaluate(() => {
    return (window.tw.world.value?.save?.stations ?? []).map((s) => ({ name: s.name, upg: s.upgrades ?? 0 }));
  });
  console.log('UPGRADES:', JSON.stringify(upgrades));

  const term = rows.find((r) => r.name === 'Terminal');
  const park = rows.find((r) => r.name === 'Parking lot');
  ok = term?.btn === 'Build at ends'
    && term?.tip?.startsWith('Build Terminal at 2 stations')
    && park?.btn === 'Build all'
    && upgrades.length === 3
    && (upgrades[0].upg & 1) === 1
    && (upgrades[1].upg & 1) === 0
    && (upgrades[2].upg & 1) === 1;
  console.log(ok ? 'PASS t5222' : 'FAIL t5222');
} finally {
  await g.close();
}
if (!ok) process.exit(1);
