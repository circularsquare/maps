// node --test trainworld/checks/t5906-ridden.test.mjs
// Whether a trip panel's route counts as ridden: transit has at least 0.5% of the headline's trips before rounding, and
// the route has a share in the shown period (T-5906).
import assert from 'node:assert/strict';
import test from 'node:test';
import { marketRidden, tripRidden, withRiders } from '../app/src/game/ridden.ts';

const at = (share, pTrain = 0) => ({ pTrain, routes: [{ share }] });
const mix = (rail, walk, drive) => ({ rail, walk, drive, none: 0, purposes: [] });

test('between two points', () => {
  assert.equal(tripRidden(at(1, 0.56), mix(0.36, 4.87, 3.06)), true, 'Waterfront to Main Street: 0.36 of 8 trips, 0 whole ones');
  const metrotown = mix(0.68, 2.35, 95.99);
  const [day, night] = withRiders([at(0), at(0)], metrotown);
  assert.deepEqual([tripRidden(day, metrotown), tripRidden(night, metrotown)], [true, true], 'Metrotown to Nanaimo Street at 10 times the fare: 0.68 of 99 trips, the exact points never ride');
  assert.equal(tripRidden(withRiders([at(1), at(0)], metrotown)[1], metrotown), false, 'the points ride in another period only');
  assert.equal(withRiders([at(0)], mix(0.25, 35, 21.4))[0].routes[0].share, 0, 'Main Street to Robson at 10 times the fare: 0.25 of 57 trips');
  assert.equal(tripRidden(at(1), mix(20, 0, 80)), true, 'a lifted route the counted trips take');
  assert.equal(tripRidden(at(1, 0.3), mix(0.4, 0, 99.6)), false, 'under 0.5% of the counted trips');
  assert.equal(tripRidden(at(1), null), false, 'nothing counted, the points themselves never ride');
  assert.equal(tripRidden(at(1, 0.3), null), true, 'nothing counted, the points ride');
  assert.equal(tripRidden(at(0), mix(20, 0, 80)), false, 'nobody rides in this period');
  assert.equal(tripRidden({ pTrain: 0.3, routes: [] }, mix(20, 0, 80)), false, 'no route');
});

test('between zones', () => {
  const none = { legs: 0, rail: 0 };
  const zones = (o) => ({ trips: 1000, rail: 0, commute: none, everyday: none, routes: [{ share: 1 }], ...o });
  assert.equal(marketRidden(zones({ rail: 5 })), true, 'the longer trips ride');
  assert.equal(marketRidden(zones({ rail: 4 })), false, 'under 0.5% of the longer trips');
  assert.equal(marketRidden(zones({ commute: { legs: 10, rail: 1 } })), true, 'only commuters ride, few beside the longer trips');
  assert.equal(marketRidden(zones({ rail: 5, routes: [{ share: 0 }] })), false, 'nobody rides in this period');
});
