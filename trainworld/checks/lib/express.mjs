import { placeStationEdit } from './actions.mjs';

const LAT = 40.3, LNG0 = -79.6, N = 7, STEP_KM = 30, KM = 1 / (111.32 * Math.cos((LAT * Math.PI) / 180));
export const PTS = Array.from({ length: N }, (_, k) => [LNG0 + k * STEP_KM * KM, LAT]);

export function stationTracks(page, stops) {
  return page.evaluate(stops => {
    const w = window.tw.world.value;
    return stops.map(id => {
      const node = w.nodes.get(id);
      return w.edges.find(e => e.id === (node.anchor ?? node.slotsOn))?.tracks;
    });
  }, stops);
}

export async function expressStations(page) {
  const nodes = await page.evaluate(async (PTS) => {
    const { TRACK_SPECS } = await import('/src/game/trackSpecs.ts');
    const tw = window.tw, c = tw.client;
    const pause = (ms) => new Promise((d) => setTimeout(d, ms));
    const xy = PTS.map(([lng, lat]) => { const p = tw.lngLatToPack(lng, lat); return [p.x, p.y]; });
    const near = (p) => { let best = null, bd = 1e12; for (const n of tw.world.value.nodes.values()) { const d = Math.hypot(n.x - p[0], n.y - p[1]); if (d < bd) { bd = d; best = n.id; } } return best; };
    const log = [];
    log.push((await c.edit({ op: 'route', from: { kind: 'free', x: xy[0][0], y: xy[0][1], level: 0 }, to: { kind: 'free', x: xy[1][0], y: xy[1][1], level: 0 }, pis: [], tracks: 2, track: TRACK_SPECS.highSpeed.id, design: 320 }))?.ok);
    for (let k = 2; k < xy.length; k++) {
      await pause(250);
      log.push((await c.edit({ op: 'route', from: { kind: 'node', node: near(xy[k - 1]) }, to: { kind: 'free', x: xy[k][0], y: xy[k][1], level: 0 }, pis: [], tracks: 2, track: TRACK_SPECS.highSpeed.id, design: 320 }))?.ok);
    }
    await pause(500);
    if (!log.every(Boolean)) throw Error('Could not lay the high-speed track');
    return xy.map(near);
  }, PTS);
  // Station anchors can share coordinates with the original track nodes.
  const stops = [];
  for (const [k, node] of nodes.entries()) {
    const name = 'ABCDEFG'[k];
    const r = await placeStationEdit(page, { at: { kind: 'node', node }, platform: 400, name });
    if (!r.ok) throw Error(name + ': ' + JSON.stringify(r.issues));
    stops.push(r.station);
  }
  return stops;
}
