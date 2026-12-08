// The station tool's choice among overlapping tracks and its end snap (T-469, T-671).
// Run from maps: node trainworld/checks/t671-station-snap-check.mjs [url]
// With a URL (a dev server) it also runs t671-ghost-hover.mjs there, about 5 minutes.
import assert from 'node:assert/strict';
import { loadApp } from './lib.mjs';
const { orderOverlapping, firstAccepted, stationHere, onlyRoomIssues, fractionAlong, pointAlong, layoutIssues, layoutOf, likelyFirst, roomNear, rampSpans } = await loadApp('src/map/stationSnap.ts');

// track A: 1 - 9 - 2 - 5 (junction), edges 10, 12, 11 of 100 m, 100 m, 1000 m; track B: 3 - 4, edge 20 of 1000 m
const E = (id, a, b, lengthM, built = true, platNext) => ({ id, a, b, lengthM, built, ...(platNext ? { platNext } : {}) });
const edges = [E(10, 1, 9, 100), E(12, 9, 2, 100), E(11, 2, 5, 1000), E(20, 3, 4, 1000), E(30, 5, 6, 500), E(31, 5, 7, 500), E(32, 5, 8, 500)];
const plain = { platform: 0, ports: 2 };
const nodes = new Map([[1, { platform: 0, ports: 1 }], [9, plain], [2, plain], [3, { platform: 0, ports: 1 }], [4, { platform: 0, ports: 1 }], [5, { platform: 0, ports: 3 }], [6, plain], [7, plain], [8, plain]]);
const none = new Set();
const choose = (...a) => orderOverlapping(...a)[0];
const at = (edge, frac) => ({ edge, frac });

assert.equal(stationHere(at(10, 0.5), 200, edges, nodes), false, 'no station anywhere');
assert.equal(choose([at(10, 0.5), at(20, 0.5)], 200, edges, nodes, none), 0, 'nothing differs: the nearest');

// a station on the joint at 2 (reach 100 m each way): near it on A the platform would meet it
nodes.set(2, { platform: 200, ports: 2 });
assert.equal(stationHere(at(11, 0.05), 200, edges, nodes), true, '50 m from it');
assert.equal(stationHere(at(11, 0.5), 200, edges, nodes), false, '500 m from it');
assert.equal(stationHere(at(10, 0.9), 200, edges, nodes), true, 'through the plain joint at 9: 110 m');
assert.equal(stationHere(at(10, 0.5), 200, edges, nodes), true, '150 m, inside the two reaches (100 + 100)');
assert.equal(stationHere(at(10, 0.5), 100, edges, nodes), false, '150 m is not inside 50 + 100: a shorter platform fits');
assert.equal(choose([at(11, 0.05), at(20, 0.05)], 200, edges, nodes, none), 1, 'the track the station would not meet, though further');
assert.equal(choose([at(20, 0.05), at(11, 0.05)], 200, edges, nodes, none), 0);

// a junction ends the walk
nodes.set(2, plain);
nodes.set(6, { platform: 200, ports: 1 });
assert.equal(stationHere(at(11, 0.99), 200, edges, nodes), false, 'a station past a junction is another track');

// a terminal's platform runs its full length from the node
nodes.set(6, plain);
nodes.set(4, { platform: 200, ports: 1 });
assert.equal(stationHere(at(20, 0.75), 200, edges, nodes), true, '250 m from a terminal station, inside 100 + 200');
assert.equal(stationHere(at(20, 0.5), 200, edges, nodes), false);

// both meet a station: blueprint before built, then the last station's track, then the nearest
nodes.set(2, { platform: 200, ports: 2 });
const a = at(11, 0.05), b = at(20, 0.95);
assert.equal(choose([a, b], 200, edges, nodes, none), 0, 'both meet one, both built: the nearest');
edges.find((e) => e.id === 20).built = false;
assert.equal(choose([a, b], 200, edges, nodes, none), 1, 'blueprint before built');
edges.find((e) => e.id === 20).built = true;
assert.equal(choose([a, b], 200, edges, nodes, new Set([20])), 1, 'the last station\'s track');
// free of stations beats blueprint with one
edges.find((e) => e.id === 11).built = false;
assert.equal(choose([a, at(20, 0.5)], 200, edges, nodes, none), 1, 'built and free beats blueprint and meeting a station');

assert.equal(onlyRoomIssues(['PlatformTooLong']), true);
assert.equal(onlyRoomIssues(['PlatformJoint']), true);
assert.equal(onlyRoomIssues(['PlatformTooLong', 'GroundOverWater']), false, 'another refusal keeps refusing');
assert.equal(onlyRoomIssues([]), false);
assert.equal(onlyRoomIssues(['PlatformStation', 'PlatformJunction', 'SplitPoint']), true, 'T-1870: a station, a junction, a split by a node');
assert.equal(onlyRoomIssues(['PlatformTooLong', 'NoRoomToSpread']), true, 'T-5192: spreading station near a dead end still slides');
assert.equal(onlyRoomIssues(['NoRoomToSpread', 'StationGroundOverWater']), false, 'T-5192: non-room refusal still blocks slide');

const pts = [0, 0, 0, 100, 0, 0, 100, 100, 0];
assert.equal(fractionAlong(pts, 10, 0), 0.05);
assert.equal(fractionAlong(pts, 100, 150), 1, 'past the end is the end');
assert.equal(fractionAlong([0, 0, 0, 100, 0, 0, 100, 10, 0, 5, 10, 0], 60, 0) < 0.5, true, 'along the track, not as the crow flies');
// the first spot the track model accepts wins, whatever ranks first (T-671, Anita: never suggest a
// station where one already stands while another spot under the pointer works)
const refuses = { node7: ['StationPorts'], edge1: ['PlatformTooLong', 'GroundOverWater'], edge2: ['StationInUse'], edge3: ['PlatformTooLong'], 'node9': null };
const ask = async (s) => refuses[s] === undefined ? null : refuses[s];
const never = () => false;
const none2 = () => [];
let r = await firstAccepted(['node7', 'edge1', 'edge4'], ask, none2, never);
assert.deepEqual(r, { spot: 'edge4', issues: [] }, 'a refused node and a refused track: the next that is taken');
r = await firstAccepted(['node7', 'edge2'], ask, none2, never);
assert.deepEqual(r, { spot: null, issues: ['StationPorts'] }, 'none taken: the first one\'s reason');
r = await firstAccepted(['edge3', 'edge2'], ask, (s) => (s === 'edge3' ? ['node9'] : []), never);
assert.deepEqual(r, { spot: 'node9', issues: [] }, 'refused only for the track end: the end node');
r = await firstAccepted(['edge1'], ask, () => ['node9'], never);
assert.equal(r.spot, null, 'another refusal beside the end one is not moved to the end');
r = await firstAccepted(['edge3', 'edge4'], ask, () => ['node7'], never);
assert.equal(r.spot, 'edge4', 'an end node that is refused moves on to the next spot');
r = await firstAccepted(['edge3'], ask, () => ['node7', 'node9'], never);
assert.equal(r.spot, 'node9', 'T-1870: the room spots in turn');
r = await firstAccepted(['node7', 'edge4'], ask, none2, () => true);
assert.deepEqual(r, { spot: null, issues: [] }, 'stops when the pointer has moved on');

// T-695: the layout's guess. A dead end 41, a plain joint 42, a junction 44; 300 m pieces.
{
  const edges = [E(40, 41, 42, 300, true, [-1, 43]), E(43, 42, 44, 300, true, [40, -1]), E(45, 44, 46, 500), E(47, 44, 48, 500)];
  const nodes = new Map([[41, { platform: 0, ports: 1 }], [42, plain], [44, { platform: 0, ports: 3 }], [46, { platform: 0, ports: 1 }], [48, { platform: 0, ports: 1 }]]);
  const on = (edge, frac) => ({ kind: 'edge', edge, frac });
  const node = (n) => ({ kind: 'node', node: n });
  // a flat crossing 200 m along edge 47 from 44
  const more = { crossingsOn: (e) => (e === 47 ? [200] : []) };
  const L = (c, platform) => layoutIssues(c, platform, layoutOf(edges, nodes, more));
  assert.deepEqual(L(on(40, 0.5), 200), [], '150 m either way: room for 100 m');
  assert.deepEqual(L(on(40, 0.2), 200), ['PlatformTooLong'], '60 m from the dead end');
  assert.deepEqual(L(on(43, 0.1), 200), [], 'the plain joint 30 m away is crossed (sim platNext)');
  assert.deepEqual(L(on(43, 0.95), 200), ['PlatformJunction'], '15 m from the junction');
  edges[0].platNext = [-1, -1]; edges[1].platNext = [-1, -1];
  assert.deepEqual(L(on(43, 0.1), 200), ['PlatformJoint'], 'joint the sim does not cross (e.g. built|blueprint) stops');
  edges[0].platNext = [-1, 43]; edges[1].platNext = [40, -1];
  assert.deepEqual(L(node(41), 200), [], 'a terminal: the platform runs 200 m from the end');
  assert.deepEqual(L(node(41), 300), [], 'T-860: a 300 m platform from the end crosses the joint');
  edges[0].platNext = [-1, -1]; edges[1].platNext = [-1, -1];
  assert.deepEqual(L(node(41), 300), ['PlatformJoint'], 'but stops where the sim does not cross');
  edges[0].platNext = [-1, 43]; edges[1].platNext = [40, -1];
  assert.deepEqual(L(node(44), 200), ['StationJunction'], 'never on a junction');
  assert.deepEqual(L(on(47, 0.5), 200), ['PlatformCrossing'], 'the crossing 50 m away is under the platform');
  assert.deepEqual(L(on(47, 0.7), 200), [], 'the crossing 150 m away is not');
  nodes.set(46, { platform: 200, ports: 1 });
  assert.deepEqual(L(on(45, 0.5), 200), ['PlatformStation'], '250 m from a terminal whose platform reaches 200 m');
  assert.deepEqual(L(node(46), 200), ['StationPorts'], 'a station already');
  // the guess walks the candidates as firstAccepted does, room snap included
  const issuesOf = (s) => L(s, 200);
  assert.deepEqual(likelyFirst([on(40, 0.2)], issuesOf, () => [node(41)]), { spot: node(41), issues: [] }, 'off the end: the end node');
  assert.deepEqual(likelyFirst([node(44), on(45, 0.5), on(47, 0.7)], issuesOf, () => []), { spot: on(47, 0.7), issues: [] }, 'the junction and the track by a station are passed over');
  assert.deepEqual(likelyFirst([node(44), on(45, 0.5)], issuesOf, () => [node(46)]), { spot: null, issues: ['StationJunction'] }, 'none: the first one\'s reason');

  // T-1870: the nearest spot with room. 41 (dead end) - 300 m - 42 (joint) - 300 m - 44 (junction); 46 a terminal station reaching 200 m.
  const lay = layoutOf(edges, nodes, more);
  const R = (edge, frac, platform = 200) => roomNear({ edge, frac }, platform, lay);
  const near = ([c], edge, m) => c && c.kind === 'edge' && c.edge === edge && Math.abs(c.frac * edges.find((e) => e.id === edge).lengthM - m) < 0.01;
  assert.deepEqual(R(40, 0.5), [], 'room both ways: nothing to move');
  assert.deepEqual(R(40, 0.2), [{ kind: 'node', node: 41 }], '60 m from a dead end: the end station');
  assert.ok(near(R(43, 0.95), 43, 300 - 102), '15 m from the junction: moved to 102 m from it ' + JSON.stringify(R(43, 0.95)));
  assert.ok(near(R(43, 1), 43, 300 - 102), 'right on the junction too');
  assert.deepEqual(L(R(43, 0.95)[0], 200), [], 'and taken there');
  // 46's platform reaches 200 m back along 45 (500 m): a spot 250 m from 46 (50 m past its platform) moves to 302 m from it
  assert.ok(near(R(45, 0.5), 45, 500 - 302), '50 m past a station\'s platform: moved clear of it ' + JSON.stringify(R(45, 0.5)));
  assert.deepEqual(R(45, 0.7), [], 'on that station\'s platform: refused, not moved');
  // a joint that is not crossed (e.g. blueprint 40 beside built 43): 20 m from it, the joint itself first; 80 m from it, the moved spot first
  edges[0].platNext = [-1, -1]; edges[1].platNext = [-1, -1];
  assert.deepEqual(R(43, 20 / 300)[0], { kind: 'node', node: 42 }, '20 m from the joint: on it');
  assert.ok(near(R(43, 80 / 300), 43, 102), '80 m from the joint: moved clear of it ' + JSON.stringify(R(43, 80 / 300)));
  assert.deepEqual(R(43, 80 / 300)[1], { kind: 'node', node: 42 }, 'and the joint after');
  edges[0].platNext = [-1, 43]; edges[1].platNext = [40, -1];
  // moved on through a plain joint: a 50 m piece from a junction 50 to the joint 41, then edge 40
  edges.push(E(49, 50, 41, 50, true, [-1, 40]));
  edges[0].platNext = [49, 43];
  nodes.set(41, plain);
  nodes.set(50, { platform: 0, ports: 3 });
  const lay2 = layoutOf(edges, nodes, more);
  const c2 = roomNear({ edge: 49, frac: 0.5 }, 200, lay2);
  assert.ok(near(c2, 40, 52), '25 m from a junction: 102 m from it, past the joint ' + JSON.stringify(c2));
  assert.deepEqual(layoutIssues(c2[0], 200, lay2), [], 'and taken there');
  edges.push(E(51, 52, 53, 150));
  nodes.set(52, { platform: 0, ports: 1 }).set(53, { platform: 0, ports: 3 });
  assert.deepEqual(roomNear({ edge: 51, frac: 0.5 }, 200, layoutOf(edges, nodes)), [], 'no room either way: stays refused');

  // T-2268: a platform is never on a ramp; the spot slides to the foot of the ramp. Edge 60, 1000 m, ramps at 300-500, 520-700 and 800-820.
  edges.push(E(60, 61, 62, 1000));
  nodes.set(61, { platform: 0, ports: 1 }).set(62, { platform: 0, ports: 1 });
  const ramps = [[300, 500], [520, 700], [800, 820]];
  const lay3 = layoutOf(edges, nodes, { rampsOn: (e) => (e === 60 ? ramps : []) });
  const at3 = (m, platform = 60) => roomNear({ edge: 60, frac: m / 1000 }, platform, lay3).map((c) => Math.round(c.frac * 1000));
  assert.deepEqual(layoutIssues({ kind: 'edge', edge: 60, frac: 0.4 }, 60, lay3), ['PlatformNotLevel'], 'on a ramp');
  assert.deepEqual(layoutIssues({ kind: 'edge', edge: 60, frac: 0.2 }, 60, lay3), [], 'on the level');
  assert.deepEqual(layoutIssues({ kind: 'edge', edge: 60, frac: 0.2 }, 60, layoutOf(edges, nodes)), [], 'no ramp data: nothing');
  assert.deepEqual(at3(450), [268, 732], 'mid-ramp: the feet, nearest first; the 20 m stretch between the ramps is too short');
  assert.deepEqual(at3(280), [268], 'its platform reaches 10 m onto the ramp: slid 12 m; the rest are past the 400 m cap');
  assert.deepEqual(at3(750), [], 'on the level already: nothing to move');
  assert.deepEqual(at3(450, 400), [], 'a 400 m platform has no level stretch long enough');
  assert.deepEqual(at3(690), [732, 852], 'the foot below is 422 m away: past the 400 m cap');
  assert.equal(onlyRoomIssues(['PlatformNotLevel']), true);
  assert.deepEqual(likelyFirst([on(60, 0.45)], (s) => layoutIssues(s, 60, lay3), (s) => roomNear(s, 60, lay3)).spot, { kind: 'edge', edge: 60, frac: 0.268 }, 'the ghost goes to the foot');
  // the ramps of an edge's points: x, y, height; 100 m of level, 200 m up, 100 m level
  const prof = [0, 0, 0, 100, 0, 0, 200, 0, 4, 300, 0, 8, 400, 0, 8];
  assert.deepEqual(rampSpans(prof, 400), [[100, 300]]);
  assert.deepEqual(rampSpans([0, 0, 0, 100, 0, 0], 100), []);
}
// T-5446: a station is met the same wherever it stands. The same 2000 m of track with a 200 m station at its middle,
// once at a joint (edges 70 and 71 meeting at 72) and once inside one piece (edge 80, an anchor): at every spot along it
// the ranking, the layout's refusals and the spot moved for room agree, as metres from the west end.
{
  const joint = layoutOf([E(70, 71, 72, 1000), E(71, 72, 73, 1000)], new Map([[71, { platform: 0, ports: 1 }], [72, { platform: 200, ports: 2 }], [73, { platform: 0, ports: 1 }]]));
  const inside = layoutOf([E(80, 81, 83, 2000)], new Map([[81, { platform: 0, ports: 1 }], [83, { platform: 0, ports: 1 }]]), { anchorsOn: (e) => (e === 80 ? [[1000, 100]] : []) });
  const onJoint = (m) => (m < 1000 ? { edge: 70, frac: m / 1000 } : { edge: 71, frac: (m - 1000) / 1000 });
  const onInside = (m) => ({ edge: 80, frac: m / 2000 });
  const metres = (c) => (c.kind === 'node' ? c.node : Math.round((c.edge === 71 ? 1000 : 0) + c.frac * (c.edge === 80 ? 2000 : 1000)));
  for (const m of [150, 500, 750, 790, 850, 880, 950, 1000, 1050, 1120, 1150, 1210, 1250, 1500, 1880]) {
    for (const platform of [100, 200, 300]) {
      const [j, i] = [onJoint(m), onInside(m)];
      const tag = `${m} m, a ${platform} m platform`;
      assert.equal(stationHere(i, platform, [], inside.nodes, inside), stationHere(j, platform, [], joint.nodes, joint), `met: ${tag}`);
      assert.deepEqual(layoutIssues({ kind: 'edge', ...i }, platform, inside), layoutIssues({ kind: 'edge', ...j }, platform, joint), `refusals: ${tag}`);
      // (the dead ends are 71/73 and 81/83: moved onto one is the same end)
      const ends = (c) => (c.kind === 'node' ? (c.node % 10 === 1 ? 'W' : 'E') : metres(c));
      assert.deepEqual(roomNear(i, platform, inside).map(ends), roomNear(j, platform, joint).map(ends), `moved for room: ${tag}`);
    }
  }
}
assert.deepEqual(pointAlong(pts, 0.25), [50, 0]);
assert.deepEqual(pointAlong(pts, 0.75), [100, 50]);
assert.equal(fractionAlong(pts, ...pointAlong(pts, 0.6)), 0.6);
console.log('t671-station-snap-check ok');
// with a dev server's URL, the browser stage: the ghost's first frame against the worker on the real save (T-695)
if (process.argv[2]) await import('./t671-ghost-hover.mjs');
