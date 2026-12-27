import { blueprints, lineDrawn } from './actions.mjs';

/** A line built through the game's edits: track, a station at each of `pts` ([lng, lat]), the line, its trains
 * ([high, medium, low], null for none), all constructed. Answers `{ line, bad }`, the line's id and what was refused. */
export const buildLine = async (page, pts, name, trains) => {
  const before = await blueprints(page);
  const built = await page.evaluate(async (pts) => {
  const tw = window.tw, c = tw.client;
  const nearNode = ([lng, lat], skip) => { const p = tw.lngLatToPack(lng, lat); let best = null, bd = Infinity; for (const n of tw.world.value.nodes.values()) { if (skip?.has(n.id)) continue; const d = Math.hypot(n.x - p.x, n.y - p.y); if (d < bd) { bd = d; best = n.id; } } return best; };
  const free = ([lng, lat]) => { const p = tw.lngLatToPack(lng, lat); return { kind: 'free', x: p.x, y: p.y, level: -1 }; };
  const send = async (op) => { const w0 = tw.world.value, t = performance.now(); const a = await c.edit(op); while (tw.world.value === w0 && performance.now() - t < 3000) await new Promise((r) => setTimeout(r, 30)); return a; };
  const old = new Set([...tw.world.value.nodes.values()].map((n) => n.id)), mine = (p) => nearNode(p, old), bad = [];
  const step = async (what, op) => { const a = await send(op); if (a?.ok === false) bad.push(`${what}: ${(a.issues ?? []).join(', ')}`); return a; };
  await step('track 1', { op: 'route', from: free(pts[0]), to: free(pts[1]), pis: [], tracks: 2 });
  for (let k = 2; k < pts.length; k++) await step(`track ${k}`, { op: 'route', from: { kind: 'node', node: mine(pts[k - 1]) }, to: free(pts[k]), pis: [], tracks: 2 });
  const stops = [];
  for (const [k, p] of pts.entries()) {
    const station = await step(`station ${k + 1}`, { op: 'addStation', at: { kind: 'node', node: mine(p) }, platform: 200, name: '' });
    if (!station.ok) return { line: null, bad };
    stops.push(station.stations[0]);
  }
    return { stops, bad };
  }, pts);
  if (!built.stops) return built;
  const { line, refused } = await lineDrawn(page, before, { stops: built.stops, name, trains });
  return { line, bad: [...built.bad, ...refused] };
};
