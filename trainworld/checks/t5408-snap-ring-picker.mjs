// T-5408: General invariant check for single-track node snapping across zooms z14.3-z19.
// Verifies via the real `trackSnap.ts` picker (`snap`, `joinPoint`, `slotTargetsAt`, `trackEndPts`):
//   1. 4-to-2 tapers (both drawn 4+2 and addTrack with `loose` flags), 3-to-2 tapers, and 6-to-2 tapers:
//      at z15, z16, z17, z18, z19, hovering/clicking any outer loose/stub rail picks that exact rail on
//      the wider piece (never an inner rail and never undefined), including slight inward offsets at z17+.
//   2. Bare multi-track ends (2, 3, 4 tracks):
//      at z17-z19 (once adjacent rails are >= LANE_PART_PX apart), targets sit on exact drawn rail ends
//      so clicking outer track 0 picks slot 0; at z14.3 (merged rails), targets still fan >= 20 px (T-5185).
//   3. Mid-corridor equal-width joints (2-to-2): empty gap between parted rails still rejects via inTrackGap (T-5201).
//
// Run from maps: node trainworld/checks/t5408-snap-ring-picker.mjs
import { loadApp } from './lib.mjs';

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

globalThis.location = { search: '' };
globalThis.document = {
  visibilityState: 'visible',
  documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } },
  addEventListener() {},
  querySelector() { return null; },
  fonts: { ready: Promise.resolve() },
};

const app = await loadApp(`
  export { snap, joinPoint, slotTargetsAt, trackEndPts, nodeWideEdges, outerTracks, doubleEnds, edgeById, edgeTrackJoin, pointerJoin, withJoin, pxPerMetre, SLOT_MIN_GAP_PX } from '@app/src/map/trackSnap.ts';
  export { setAnchor, makeAnchor, toLocal, toLngLat, kAtY } from '@app/src/map/geo.ts';
  export { world } from '@app/src/game/world.ts';
  export { tool, singleTrack } from '@app/src/game/ui.ts';
  export { LANE_PART_PX } from '@app/src/map/rendererParts.ts';
`);

const {
  snap,
  joinPoint,
  slotTargetsAt,
  trackEndPts,
  nodeWideEdges,
  outerTracks,
  doubleEnds,
  edgeById,
  edgeTrackJoin,
  pointerJoin,
  withJoin,
  pxPerMetre,
  SLOT_MIN_GAP_PX,
  setAnchor,
  makeAnchor,
  toLocal,
  toLngLat,
  kAtY,
  world,
  tool,
  singleTrack,
  LANE_PART_PX,
} = app;

const ORIGIN_LNG = -73.98;
const ORIGIN_LAT = 40.75;
setAnchor(makeAnchor(ORIGIN_LNG, ORIGIN_LAT));
tool.value = 'track';
singleTrack.value = true;

// Build a synthetic world + pickNet with straight east-west pieces meeting at node 1 (origin).
function makeHarness(edgesSpec, zoom) {
  const nodes = new Map();
  const addNode = (id, lx, ly, ports) => {
    const [lng, lat] = toLngLat(lx, ly);
    nodes.set(id, { id, lng, lat, level: 0, ports, builtPorts: ports, platform: 0 });
  };
  const edgePts = new Map();
  const edges = [];
  const portCounts = new Map();
  for (const s of edgesSpec) {
    portCounts.set(s.a, (portCounts.get(s.a) ?? 0) + 1);
    portCounts.set(s.b, (portCounts.get(s.b) ?? 0) + 1);
  }
  const nodeCoords = new Map();
  for (const s of edgesSpec) {
    nodeCoords.set(s.a, [s.ax, s.ay]);
    nodeCoords.set(s.b, [s.bx, s.by]);
  }
  for (const [id, [lx, ly]] of nodeCoords) addNode(id, lx, ly, portCounts.get(id) ?? 1);

  for (const s of edgesSpec) {
    const pts = new Float32Array([s.ax, s.ay, 0, s.bx, s.by, 0]);
    edgePts.set(s.id, pts);
    const len = Math.hypot(s.bx - s.ax, s.by - s.ay) / kAtY((s.ay + s.by) / 2);
    edges.push({
      id: s.id,
      a: s.a,
      b: s.b,
      tracks: s.tracks,
      spacing: 4,
      lengthM: len,
      built: true,
      kind: 0,
      hsr: false,
      offsets: s.offsets,
      ...(s.loose ? { loose: s.loose } : {}),
      lines: [],
      levelMin: 0,
      levelMax: 0,
      bundle: 0,
      slot: 0,
    });
  }

  const w = { version: 1, nodes, edges, save: { lines: [], stations: [] } };
  world.value = w;

  // Mercator CSS px per local unit at `zoom`: matches rendererParts.ts pxPerUnitAt(zoom).
  const pxPerUnit = (512 * Math.pow(2, zoom)) / (2 * Math.PI * 6378137);
  const cx = 700, cy = 450;
  const screen = (lx, ly) => [cx + lx * pxPerUnit, cy - ly * pxPerUnit];
  const unproject = ([px, py]) => {
    const [lng, lat] = toLngLat((px - cx) / pxPerUnit, (cy - py) / pxPerUnit);
    return { lng, lat };
  };

  const pickNet = { edgePts };
  const tk = {
    start: null,
    freeClick: false,
    noSnap: false,
    autoProbe: false,
    alts: [],
    pickNet,
    map: { getZoom: () => zoom, unproject },
    overlay: {
      camMatrix: null,
      cssW: 1400,
      cssH: 900,
      toScreen: screen,
      screenToLocal: (px, py) => [(px - cx) / pxPerUnit, (cy - py) / pxPerUnit],
    },
    screen,
    snap(px, py, ll, nd = true) { return snap(this, px, py, ll, nd); },
    withJoin(hit, fx, fy) { return withJoin(this, hit, fx, fy); },
    joinPoint(hit, fx, fy) { return joinPoint(this, hit, fx, fy); },
    edgeTrackJoin(w0, n0, hit, fx, fy, l) { return edgeTrackJoin(this, w0, n0, hit, fx, fy, l); },
    pointerJoin(hit, fx, fy) { return pointerJoin(this, hit, fx, fy); },
    nodeWideEdges(w0) { return nodeWideEdges(this, w0); },
    trackEndPts(n0, e, node) { return trackEndPts(n0, e, node); },
    outerTracks(w0) { return outerTracks(this, w0); },
    doubleEnds(w0) { return doubleEnds(this, w0); },
    edgeById(w0) { return edgeById(this, w0); },
    pxPerMetre(fx, fy) { return pxPerMetre(this, fx, fy); },
    nodeWideEdges_: null,
    outerTracks_: null,
    doubleIndex: null,
    edgeById_: null,
  };
  return { tk, w, pickNet, screen, unproject };
}

function offsetsFor(tracks, shift = 0) {
  const out = [];
  for (let i = 0; i < tracks; i++) {
    const o = (i - (tracks - 1) / 2) * 4 + shift;
    out.push(o, o, o);
  }
  return out;
}

let checks = 0;

// 1. Count-change tapers: 4-to-2 (drawn), 4-to-2 (addTrack loose), 3-to-2, 6-to-2 across z15..z19
const tapers = [
  {
    name: '4-to-2 drawn taper',
    edges: [
      { id: 10, a: 0, b: 1, ax: -400, ay: 0, bx: 0, by: 0, tracks: 4, offsets: offsetsFor(4) },
      { id: 11, a: 1, b: 2, ax: 0, ay: 0, bx: 400, by: 0, tracks: 2, offsets: offsetsFor(2) },
    ],
    wideId: 10,
    node: 1,
    outerSlots: [0, 3],
    expectConnect: false,
  },
  {
    name: '4-to-2 addTrack loose taper',
    edges: [
      { id: 20, a: 0, b: 1, ax: -400, ay: 0, bx: 0, by: 0, tracks: 4, offsets: offsetsFor(4), loose: [2, 0, 0, 2] },
      { id: 21, a: 1, b: 2, ax: 0, ay: 0, bx: 400, by: 0, tracks: 2, offsets: offsetsFor(2) },
    ],
    wideId: 20,
    node: 1,
    outerSlots: [0, 3],
    expectConnect: true,
  },
  {
    name: '3-to-2 taper',
    edges: [
      { id: 30, a: 0, b: 1, ax: -400, ay: 0, bx: 0, by: 0, tracks: 3, offsets: offsetsFor(3) },
      { id: 31, a: 1, b: 2, ax: 0, ay: 0, bx: 400, by: 0, tracks: 2, offsets: [0, 0, 0, 4, 4, 4] },
    ],
    wideId: 30,
    node: 1,
    outerSlots: [0, 2],
    expectConnect: false,
  },
  {
    name: '6-to-2 taper',
    edges: [
      { id: 40, a: 0, b: 1, ax: -400, ay: 0, bx: 0, by: 0, tracks: 6, offsets: offsetsFor(6) },
      { id: 41, a: 1, b: 2, ax: 0, ay: 0, bx: 400, by: 0, tracks: 2, offsets: offsetsFor(2) },
    ],
    wideId: 40,
    node: 1,
    outerSlots: [0, 5],
    expectConnect: false,
  },
];

for (const tc of tapers) {
  for (const z of [15, 16, 17, 18, 19]) {
    const { tk, w, pickNet, screen, unproject } = makeHarness(tc.edges, z);
    const wide = w.edges.find((e) => e.id === tc.wideId);
    const ends = trackEndPts(pickNet, wide, tc.node);
    for (const wantSlot of tc.outerSlots) {
      const end = ends[wantSlot];
      const [sx, sy] = screen(end.x, end.y);
      const ll = unproject([sx, sy]);
      const res = tk.snap(sx, sy, ll);
      assert(
        res.kind === 'node' && res.node === tc.node && res.pick?.piece === tc.wideId && res.pick?.slot === wantSlot,
        `${tc.name} z${z} slot ${wantSlot}: expected node ${tc.node} piece ${tc.wideId} slot ${wantSlot}, got ${JSON.stringify(res)}`,
      );
      if (tc.expectConnect) {
        assert(res.connect === true, `${tc.name} z${z} slot ${wantSlot}: expected connect=true`);
      }
      checks++;

      // Slight inward offset (2 px toward centre) at z17+ must still pick outer slot, never drop to inner edge!
      if (z >= 17) {
        const inwardDy = wantSlot === 0 ? 2 : -2;
        const llIn = unproject([sx, sy + inwardDy]);
        const resIn = tk.snap(sx, sy + inwardDy, llIn);
        assert(
          resIn.kind === 'node' && resIn.node === tc.node && resIn.pick?.piece === tc.wideId && resIn.pick?.slot === wantSlot,
          `${tc.name} z${z} slot ${wantSlot} inward ${inwardDy}px: expected slot ${wantSlot}, got ${JSON.stringify(resIn)}`,
        );
        checks++;
      }
    }
  }
}

// 2. Bare 4-track end: z17-z19 targets sit on drawn rails (no inner bubble hijacking outer track 0);
//    z14.3 fans >= SLOT_MIN_GAP_PX (T-5185).
const bare4 = [{ id: 50, a: 0, b: 1, ax: -400, ay: 0, bx: 0, by: 0, tracks: 4, offsets: offsetsFor(4) }];
for (const z of [17, 18, 19]) {
  const { tk, w, pickNet, screen, unproject } = makeHarness(bare4, z);
  const ends = trackEndPts(pickNet, w.edges[0], 0);
  for (const wantSlot of [0, 1, 2, 3]) {
    const [sx, sy] = screen(ends[wantSlot].x, ends[wantSlot].y);
    const res = tk.snap(sx, sy, unproject([sx, sy]));
    assert(
      res.kind === 'node' && res.node === 0 && res.pick?.piece === 50 && res.pick?.slot === wantSlot,
      `bare 4-track end z${z} slot ${wantSlot}: got ${JSON.stringify(res)}`,
    );
    checks++;
  }
}
{
  const { tk, w, pickNet } = makeHarness(bare4, 14.3);
  const st = slotTargetsAt(tk, w, pickNet, 0, false);
  assert(st && st.slots.length === 4, 'bare 4-track end z14.3 should show 4 slot targets');
  const ys = st.slots.map((s) => s.sy).sort((a, b) => a - b);
  const minGap = Math.min(...ys.slice(1).map((y, i) => y - ys[i]));
  assert(minGap >= SLOT_MIN_GAP_PX - 0.1, `bare 4-track end z14.3 minGap ${minGap} < ${SLOT_MIN_GAP_PX}`);
  checks++;
}

// 3. Plain mid-corridor 2-to-2 joint at z18: empty centre gap between rails still rejected by inTrackGap (T-5201).
{
  const plain2 = [
    { id: 60, a: 0, b: 1, ax: -400, ay: 0, bx: 0, by: 0, tracks: 2, offsets: offsetsFor(2) },
    { id: 61, a: 1, b: 2, ax: 0, ay: 0, bx: 400, by: 0, tracks: 2, offsets: offsetsFor(2) },
  ];
  const { tk, screen, unproject } = makeHarness(plain2, 18);
  const [nx, ny] = screen(0, 0);
  const res = tk.snap(nx, ny, unproject([nx, ny]));
  assert(res.kind === 'free', `plain 2-to-2 centre gap at z18 should reject into free, got ${JSON.stringify(res)}`);
  checks++;
}

console.log(`t5408-snap-ring-picker: ${checks} invariant cases passed across z14.3-z19; ok`);
