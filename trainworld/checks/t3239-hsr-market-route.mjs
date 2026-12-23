// T-3239: the regional market's route search weighs fares as its longer trips do. Since T-1906 a
// game's curve is in its start country's dollars, and the market's weight was minutes a dollar of
// India's units, so its route choice saw every fare km 11.6x too heavy in a US start (7.3x in Japan).
// Then (Anita's option A) the search charges a longer trip's weight, 0.4 of a local one's, so a long
// trip on a high-speed line no longer changes to a slower line for the last stretch to save its fare.
// For a US start, a Japan start (with and without a scale set) and a save from before T-1906, the
// market's route search weighs a curve dollar at 0.4 of every country's own at its default scale
// (within the scales' tenths), the commutes' mode choice (that times `fareFactors`) at each country's
// own at its scale, and every market row's country has a factor.
//   node trainworld/checks/t3239-hsr-market-route.mjs     (from the maps root; no browser, about a second)
// Prints PASS or FAIL lines and exits 1 on a failure.
import { readFileSync } from 'node:fs';
import { loadApp } from './lib.mjs';

const results = [];
const report = (name, ok, detail = '') => { results.push(ok); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}  ${detail}`); };

const inc = await loadApp("export { marketFareWeight, fareFactors, fareScale, defaultScale, fareWeight, LONG_TRIP_MONEY } from '@app/src/game/income.ts';");
const rows = JSON.parse(readFileSync(new URL('../app/src/game/market-rows.json', import.meta.url), 'utf8'));
const rowCountries = [...new Set(Object.values(rows).map((r) => r.country))];
for (const [name, scales] of [['a US start', { '@': 11.6 }], ['a Japan start', { '@': 7.3 }], ['a Japan start, Poland at 1.4x', { '@': 7.3, PL: 1.4 }], ['a save from before T-1906', undefined]]) {
  const w = inc.marketFareWeight(scales), f = inc.fareFactors(scales);
  let worstRoute = 0, worstMode = 0;
  for (const c of rowCountries) {
    const own = inc.fareWeight(c) * inc.defaultScale(c, scales);
    worstRoute = Math.max(worstRoute, Math.abs(w / (inc.LONG_TRIP_MONEY * own) - 1));
    const e = Math.abs((w * (f[c] ?? NaN)) / inc.fareWeight(c) - 1);
    worstMode = Math.max(worstMode, Number.isNaN(e) ? Infinity : e);
  }
  report(`${name}: the market's route search weighs a curve dollar at 0.4 of riders' own`, worstRoute < 0.06, `(${w.toFixed(2)} min a dollar, worst ${(100 * worstRoute).toFixed(1)}% off over ${rowCountries.length} countries)`);
  report(`${name}: commutes between zones weigh charged dollars at their country's value of time`, worstMode < 0.06, `(worst ${(100 * worstMode).toFixed(1)}% off)`);
}
console.log(results.every(Boolean) ? 'T-3239 PASSED' : 'T-3239 FAILED');
process.exit(results.every(Boolean) ? 0 : 1);
