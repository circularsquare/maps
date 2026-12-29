// The network a save's game packs for demand, as JSON for `demand_mem --network`: the app's own code opens the save on this
// checkout's track WASM and packs it (`buildSnapshot`, `serviceFromSnapshot`, `packService`), so a trip figure comparison
// solves what the game solves. Run by `agent_cargo.py figures --player`.
//   node trainworld/checks/figure-net.mjs <typical|big|file.save> <out.json> [zone,zone,...]
// The file holds the cities to solve, packed line ids, fares by population and the rest of the network in longitude and latitude.
import { closeSync, existsSync, openSync, readFileSync, readSync, statSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';
import { loadApp } from './lib.mjs';
import { playerSave } from './lib/player-saves.mjs';

const [save, out, requested] = process.argv.slice(2);
if (!save || !out) throw new Error('usage: figure-net.mjs <typical|big|file.save> <out.json> [zone,zone,...]');

globalThis.self ??= globalThis;
globalThis.location ??= { search: '', hash: '', href: 'http://localhost/' };
globalThis.document ??= { documentElement: { dataset: {}, style: { setProperty() {} } }, addEventListener() {} };
globalThis.postMessage = () => {};
// the app's own readers ask for the packs by URL: served from this checkout's data/packs, whole or as a range
const PACKS = new URL('../data/packs/', import.meta.url);
globalThis.fetch = async (url, { headers } = {}) => {
  const name = new URL(url).pathname.split('/packs/')[1], file = name && fileURLToPath(new URL(name, PACKS));
  if (!file || !existsSync(file)) return new Response(null, { status: 404 });
  const range = /^bytes=(\d+)-(\d+)$/.exec(headers?.Range ?? '');
  if (!range) return new Response(readFileSync(file));
  const start = Number(range[1]), bytes = Buffer.alloc(Number(range[2]) + 1 - start), fd = openSync(file, 'r');
  try { readSync(fd, bytes, 0, bytes.length, start); } finally { closeSync(fd); }
  return new Response(bytes, { status: 206, headers: { 'content-range': `bytes ${start}-${range[2]}/${statSync(file).size}` } });
};

const app = await loadApp(`
  export { buildSnapshot } from '@app/src/workers/clockDemand.ts';
  export { missingStationFootprints, serviceFromSnapshot } from '@app/src/workers/demandClientCores.ts';
  export { loadFootprints } from '@app/src/workers/cityReach.ts';
  export { flushZonesIn, zoneUnsettled } from '@app/src/game/zonePlace.ts';
  export { popFares } from '@app/src/workers/popFares.ts';
  export { packService } from '@app/src/workers/demandPack.ts';
  export { cs } from '@app/src/workers/clockState.ts';
  export { loadFares } from '@app/src/workers/clockFares.ts';
  export { openInactive } from '@app/src/workers/clockInactive.ts';
  export { newModel } from '@app/src/workers/clockPanic.ts';
  export { ensureMasks, ensureStreets, groundState, masksIn, streetsIn, zonesOfPoints } from '@app/src/workers/clockGround.ts';
  export { currentZones, isMercTrack, isNewerSave, isRetiredTrackFormat, isThisWorld } from '@app/src/workers/saveFile.ts';
  export { isActive } from '@app/src/game/inactiveCities.ts';
  export { MERC_FRAME_KIND } from '@app/src/game/frame.ts';
  export { worldToLonLat } from '@app/src/game/cities.ts';
  export { DATA_BASE } from '@app/src/game/dataBase.ts';
  export { default as initSim, TrackApi } from '@app/src/wasm/track/sim.js';`);
await app.initSim({ module_or_path: readFileSync(new URL('../app/src/wasm/track/sim_bg.wasm', import.meta.url)) });

const raw = gunzipSync(readFileSync(playerSave(save) ?? save)), at = 8 + raw.readUInt32LE(4);
const header = app.currentZones(JSON.parse(raw.toString('utf8', 8, at))), track = new Uint8Array(raw.subarray(at));
if (!app.isThisWorld(header)) throw new Error(`${save} is for another world`);
if (app.isRetiredTrackFormat(track)) throw new Error(`${save} is from an older version of the game and no longer opens`);
if (app.isNewerSave(header, track) || app.TrackApi.save_unread(track) > 0) throw new Error(`${save} is from a newer build than this checkout`);
const saved = app.isMercTrack(track) ? track : app.TrackApi.convert_save_frame(track, app.MERC_FRAME_KIND);

// in the order the game opens a save (clockSaveOpen.ts `openSave`)
const api = app.newModel();
await app.openInactive(header.inactive);
app.groundState.packBase = app.DATA_BASE;
const wet = app.zonesOfPoints(app.TrackApi.save_points(saved)), streets = app.zonesOfPoints(app.TrackApi.save_bus_points(saved));
// (track over water is laid again, which moves its run times by a hair and can move a shared stretch's wait by a step)
await Promise.all([app.ensureMasks(wet, false), app.ensureStreets(streets)]);
const missing = [...wet.filter((id) => !app.masksIn.has(id)), ...streets.filter((id) => !app.streetsIn.has(id))];
if (missing.length) throw new Error(`no water or street speeds for ${missing.join(', ')}: their packs aren't in data/packs`);
api.set_load_level(header.level ?? 0);
if (!api.load(saved)) throw new Error(`${save} did not load`);
app.cs.fares = app.loadFares(header.fares);

const snapshot = app.buildSnapshot();
await app.loadFootprints(app.missingStationFootprints(snapshot));
app.flushZonesIn();
const service = app.serviceFromSnapshot(snapshot);
if (service.standInZone) {
  const stations = service.stations.filter(({ x, y }) => app.zoneUnsettled(...app.worldToLonLat(x, y)));
  throw new Error(`missing zone boundaries for stations ${stations.map((s) => s.id).join(', ')}`);
}
const { net: full, ids } = app.packService(service);
const zones = requested === undefined ? (header.opened ?? []).filter(app.isActive) : requested.split(',').filter(Boolean);
const fares = Object.fromEntries(zones.map((id) => [id, app.popFares(full, id)]));
fares.market = app.popFares(full, null);
const { stXY, catchXY, fare, fz, fzDist, fzPassOff, fzPass, fareW, baseW, fareS, baseS, ...net } = full;
const lonLat = (xy) => { const ll = []; for (let k = 0; k < xy.length; k += 2) ll.push(...app.worldToLonLat(xy[k], xy[k + 1])); return ll; };
const packed = { ...net, stLL: lonLat(stXY), ...(catchXY ? { catchLL: lonLat(catchXY) } : {}) };
// (a 32-bit array's numbers come back the same to the bit)
writeFileSync(out, JSON.stringify({ zones, lines: ids.lines, net: packed, fares }, (_, v) => ArrayBuffer.isView(v) ? Array.from(v) : v));
console.log(`${save}: ${ids.stations.length} stations, ${ids.lines.length} lines, ${zones.length} open cities -> ${out}`);
process.exit(0);
