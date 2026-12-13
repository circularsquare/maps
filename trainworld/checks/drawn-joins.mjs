// Check consecutive line strokes at their parted and banded ends on each save.
// node trainworld/checks/drawn-joins.mjs <file.save> ...
import { readFileSync } from 'node:fs';
import init, { TrackApi } from '../app/src/wasm/track/sim.js';
import { loadApp } from './lib.mjs';
import { gunzipSync } from 'node:zlib';

globalThis.location = { search: '' };
globalThis.document = {
  visibilityState: 'visible',
  documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} } },
  addEventListener() {},
  fonts: { ready: Promise.resolve() },
};

await init({ module_or_path: readFileSync(new URL('../app/src/wasm/track/sim_bg.wasm', import.meta.url)) });

const app = await loadApp(`
  export { networkFromState, newNetCache } from '@app/src/map/network.ts';
  export { StateRows } from '@app/src/workers/stateRows.ts';
  export { setDrawParams } from '@app/src/map/trackStrokes.ts';
  export { makeAnchor, setAnchor, toLocal } from '@app/src/map/geo.ts';
  export { makeFrame, frameKindName } from '@app/src/game/frame.ts';
  export { railsByPiece, linesById, lineRailsOf, checkStrides } from '@app/src/workers/railPolylines.ts';
  export { drawnJoinBreaks } from '@app/src/map/drawnJoins.ts';
`);
const { StateRows, railsByPiece, toLocal, newNetCache, networkFromState } = app;
app.checkStrides(TrackApi.polyline_strides());
app.setDrawParams(TrackApi.draw_params());

function buildNet(api) {
  const [lon, lat] = api.frame_origin();
  const frame = app.makeFrame({ kind: app.frameKindName(api.frame_kind()), lon, lat });
  const rowEnv = {
    lngLat: (x, y) => frame.toLonLat(x, y),
    periodHours: new Float64Array([4, 6, 4, 4, 6]),
    busRow: () => ({ built: false, route: [], stops: [], street: [], roadM: 0 }),
  };
  function localPts(raw) {
    const out = new Float32Array(raw.length);
    for (let i = 0; i + 2 < raw.length; i += 3) {
      const [lng, lat] = frame.toLonLat(raw[i], raw[i + 1]);
      const [lx, ly] = toLocal(lng, lat);
      out[i] = lx;
      out[i + 1] = ly;
      out[i + 2] = raw[i + 2];
    }
    return out;
  }
  const rows = new StateRows();
  const read = rows.read(api, rowEnv, frame, new Map());
  const first = read.nodes.find(n => n.stationBuilt) ?? read.nodes[0];
  if (first) app.setAnchor(app.makeAnchor(first.lng, first.lat, 0));
  const lineRails = new Map();
  for (const [id, buf] of app.linesById(api.line_polylines())) lineRails.set(id, app.lineRailsOf(buf, localPts));
  const maxLine = read.lines.reduce((m, l) => Math.max(m, l.id), 0);
  const edgeParts = read.edges.map((e) => localPts(api.edge_render(e.id)));
  const rawRails = railsByPiece(api.rail_polylines());
  const edgeRails = read.edges.map((e) => {
    const r = e.kind === 4 ? undefined : rawRails.get(e.id);
    return r ? { tracks: r.tracks.map(localPts), keys: r.keys, order: r.order, leads: r.leads.map(localPts), leadBuilt: r.leadBuilt } : undefined;
  });
  const state = {
    edges: read.edges,
    nodes: read.nodes,
    lines: read.lines,
    buildings: [],
    facilities: [],
    zones: [],
    render: {
      phases: new Float32Array(0),
      meta: new Float32Array((maxLine + 1) * 32),
      samples: new Float32Array(0),
      lineTable: new Float32Array((maxLine + 1) * 8),
      lineRails,
      edgeParts,
      edgeRails,
    },
    complexOf: new Map(),
    buildingLL: [],
  };
  const cache = newNetCache();
  networkFromState(state, cache, true);
  for (const { id, ok, bus } of read.lines) {
    if (ok && !bus && lineRails.has(id) && cache.lines.get(id)?.rails !== lineRails.get(id).key)
      throw new Error(`line ${id} was not drawn from its rows`);
  }
  return app.drawnJoinBreaks(lineRails, cache.lines);
}

if (!process.argv[2]) throw new Error('Give one or more save files');
for (const file of process.argv.slice(2)) {
  const buf = gunzipSync(readFileSync(file));
  let header, netBytes;
  if (buf.subarray(0, 4).toString('latin1') === 'TWG1') {
    const hLen = buf.readUInt32LE(4);
    header = JSON.parse(buf.subarray(8, 8 + hLen).toString('utf8'));
    netBytes = new Uint8Array(buf.buffer, buf.byteOffset + 8 + hLen, buf.byteLength - 8 - hLen);
  } else {
    header = JSON.parse(buf.toString('utf8'));
    netBytes = Uint8Array.from(Buffer.from(header.network, 'base64'));
  }
  const orig = header.origin ?? [-73.98, 40.73];
  const api = new TrackApi(orig[0], orig[1], true);
  if (!api.load(netBytes)) throw new Error('real save did not load');
  const breaks = buildNet(api);
  api.free();
  const count = look => breaks.filter(b => b.detail.includes(look)).length;
  console.log(`${file}: ${breaks.length} breaks, ${count('(parted)')} parted, ${count('(banded)')} banded, ${count('missing')} missing`);
  for (const b of breaks) console.log(`line ${b.line}: ${b.detail}`);
  if (breaks.length) process.exitCode = 1;
}
