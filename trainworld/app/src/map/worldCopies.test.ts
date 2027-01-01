// docs/world.md "Clock worker, renderer and pick" ("Over 180"). A flat view over 180 degrees shows both sides of it in one piece:
// every place is drawn, projected and picked where the same view turned to 10 degrees east has it.
import "../game/bubbleTestEnv";
import { zonesTouching } from "../game/cities";
import { makeFrame, worldStep } from "../game/frame";
import { anchorShift, anchorWanted, EARTH_C, makeAnchor, middleOver180, runToLocal, setAnchor, toLngLat, toLocal, toMerc01, WORLD_ANCHOR, worldsEast, worldToLocal } from "./geo";
import { cameraFrom, clipToCss, heldWorlds, localCamera, mercToCss } from "./gl";
import type { NetworkBuffers } from "./networkTypes";
import { pointerLocal } from "./pick";
import type { NetworkRenderer } from "./renderer";
import { stationAt } from "./rendererSelect";
import { StationIndex } from "./stationCull";
import { dotFadeAt } from "./stationGeometry";

const W = 1200, H = 800;
function same(got: unknown, want: unknown, what: string) {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${what}: ${JSON.stringify(got)}, not ${JSON.stringify(want)}`);
}
function close(got: ArrayLike<number>, want: ArrayLike<number>, by: number, what: string) {
  for (let i = 0; i < want.length; i++) if (!(Math.abs(got[i] - want[i]) <= by)) throw new Error(`${what}: ${got[0]}, ${got[1]}, not ${want[0]}, ${want[1]}`);
}
/** MapLibre's flat camera: Mercator 0..1 to clip space. */
function camera(lng: number, lat: number, zoom: number, bearing: number, width = W) {
  const [mx, my] = toMerc01(lng, lat), S = 512 * 2 ** zoom, b = (bearing * Math.PI) / 180;
  const kx = (2 * S) / width, ky = (2 * S) / H, c = Math.cos(b), s = Math.sin(b);
  const m = [kx * c, ky * s, 0, 0, kx * s, -ky * c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  m[12] = -(m[0] * mx + m[4] * my), m[13] = -(m[1] * mx + m[5] * my);
  return cameraFrom({ mainMatrix: m });
}
const folded = (lng: number) => (lng > 180 ? lng - 360 : lng);

/** The renderer as far as picking zoomed-out stations goes: each is a dot of 5 px. */
function dots(stations: Float32Array): NetworkRenderer {
  const net = { stations, stationCount: stations.length / 3, stationIds: [] } as unknown as NetworkBuffers;
  return {
    net, stationsOff: false, selectedStation: -1, selectedAlso: new Set(), stationHidden: () => false, stationIndex: new StationIndex(), reachOf: null,
    keptStations: new Set(), hotStations: [], dotLevels: new Uint8Array(0),
    stationStyle: { hidden: false, boxes: false, radius: [5, 5], dot: dotFadeAt(13, 1), boxLinePx: 2, boxRingPx: 1, ringPx: 1 },
    drawnShapeOf: (i: number, project: (x: number, y: number) => [number, number]) => {
      const [x, y] = project(stations[i * 3], stations[i * 3 + 1]);
      return { x, y, ux: 1, uy: 0, nx: 0, ny: 1, halfLength: 0, halfWidth: 0, shift: 0, dot: 5 };
    },
  } as unknown as NetworkRenderer;
}

for (const zoom of [13, 18, 20]) for (const side of [-200, 0, 200]) for (const bearing of [0, 50]) {
  const perPx = 360 / (512 * 2 ** zoom), mid = 180 + side * perPx;
  // a map just panned over 180 may still call its middle 180.01
  for (const at of new Set([mid, folded(mid)])) {
    const cam = camera(at, 52, zoom, bearing), plain = camera(mid - 170, 52, zoom, bearing), what = `${at}, zoom ${zoom}, turned ${bearing}`;
    const to = anchorWanted(at, 52, zoom, makeAnchor(170, 52, 0), W * perPx, true)!;
    same(to.round, true, `held the short way round at ${what}`);
    const a = makeAnchor(to.lng, to.lat, 1, to.round);
    setAnchor(a);
    const lngs = [-420, -230, -20, 20, 230, 420].map((px) => 180 + px * perPx), lat = 52 + 40 * perPx;
    // the network as it is sent: world units, held from the anchor in float32
    const world = Float64Array.from(lngs.flatMap((lng) => [...toLocal(folded(lng), lat, WORLD_ANCHOR), 0])), held = worldToLocal(world, a, 3, 3);
    const east = heldWorlds(cam, a), rnd = dots(held);
    const project = (x: number, y: number): [number, number] => {
      const out: [number, number] = [0, 0];
      mercToCss(cam, a.merc[0] + x / EARTH_C, a.merc[1] + y / EARTH_C, W, H, out, 0, east);
      return out;
    };
    const ov = { camMatrix: cam.merc, globe: false, toScreenInto: (x: number, y: number, out: number[], o = 0) => { [out[o], out[o + 1]] = project(x, y); } };
    lngs.forEach((lng, i) => {
      const want = [0, 0], got = [0, 0], x = held[i * 3], y = held[i * 3 + 1];
      mercToCss(plain, ...toMerc01(lng - 170, lat), W, H, want);
      mercToCss(cam, ...toMerc01(folded(lng), lat), W, H, got);
      close(got, want, 0.01, `${lng} on screen at ${what}`);
      clipToCss(localCamera(cam, a).m, x, y, W, H, got);
      close(got, want, 0.1, `${lng} drawn at ${what}`);
      close(pointerLocal(ov as never, want[0], want[1])!, [x, y], 0.2 * perPx * EARTH_C / 360, `the pointer on ${lng} at ${what}`);
      same(stationAt(rnd, want[0], want[1], project), i, `the station clicked on ${lng} at ${what}`);
      close([toLngLat(x, y)[0]], [folded(lng)], 0.2 * perPx, `${lng} back from local units at ${what}`);
    });
  }
}

// a piece of track over 180 is held whole, on the side of its first point
const over = makeAnchor(-180, 0, 1, true), half = EARTH_C / 2;
close(worldToLocal(Float64Array.of(half - 10, 0, 0, half + 10, 0, 8), over), [-10, 0, 0, 10, 0, 8], 0, "track over 180");
close(worldToLocal(Float64Array.of(half - 10, 0, -half + 10, 0), over, 2, 2), [-10, 0, 10, 0], 0, "places either side of 180");
// and moves to another anchor and back
const home = makeAnchor(179, 0, 2), [there] = anchorShift(over, home, 10), [back] = anchorShift(home, over, 10 + there);
close([10 + there, 10 + there + back], [toLocal(-180, 0, home)[0] + 10, 10], 1e-6, "a move from the anchor over 180 and back");

// a view inside one world, or a world wide, moves nothing, so a line right round the world from it isn't torn
same([middleOver180(0.95, 0.99), middleOver180(-0.4, 0.96), middleOver180(NaN, NaN), middleOver180(0.9, 1.1)], [null, null, null, 1], "views over 180");
same([0.01, 0.48, 1.02].map((x) => worldsEast(null, x)), [0, 0, 0], "a view short of 180");

// the anchor goes round as a drag nears 180 and stays so while it holds the view; a view a world wide is drawn as it lies
const plainAt = makeAnchor(170, 52, 1), roundAt = makeAnchor(180, 52, 1, true);
same(anchorWanted(170, 52, 9, plainAt, 1, true), null, "a drag away from 180");
same(anchorWanted(179.2, 52, 9, plainAt, 1, true), { lng: 170, lat: 52, round: true }, "a drag that nears 180");
same(anchorWanted(-179.2, 52, 9, roundAt, 1), null, "over 180 from the anchor");
same(anchorWanted(-100, 52, 1, roundAt, 300)?.round, false, "a wide view the anchor holds only part of");
same(anchorWanted(179, 52, 0, roundAt, 400), { lng: 180, lat: 52, round: false }, "a view wider than the world");
same(middleOver180(0.75, 1.25), null, "half a world wide");
same(anchorWanted(180, 52, 4, makeAnchor(0, 52, 1), 80), { lng: 180, lat: 52, round: true }, "the old origin would split the view");
same(anchorWanted(170, 52, 0, plainAt, 400), null, "a view wider than the world, drawn as it lies");
// away from 180 nothing is posted however far the view goes out, unless it stops over 180; nor while a wide view moves
for (const [lng, lat] of [[-73.98, 40.73], [-0.13, 51.5]]) for (let zoom = 12; zoom > 1; zoom -= 0.25) {
  const width = (1920 * 360) / (512 * 2 ** zoom), at = makeAnchor(Math.round(lng), Math.round(lat), 1);
  same(anchorWanted(lng, lat, zoom, at, width, true), null, `zooming out from ${lng} at ${zoom}`);
  same(anchorWanted(lng, lat, zoom, at, width)?.round ?? false, width < 180 && 180 - Math.abs(lng) < width / 2, `a stop at ${zoom} over ${lng}`);
}
for (let lng = 180; lng > 60; lng -= 5) same(anchorWanted(lng, 52, 2, roundAt, 340, true), null, `a view 340 degrees wide dragged to ${lng}`);
const f = makeFrame({ kind: "merc", lon: 0, lat: 0 });
close([worldStep(f.fromLonLat(-179.9, 0)[0] - f.fromLonLat(179.9, 0)[0])], [f.fromLonLat(0.2, 0)[0]], 1e-3, "a step east over 180");

const line = [-0.2, 5, -0.1, 5, 0.1, 5, 0.2, 5];
for (const run of [runToLocal(line, over), runToLocal(line, over, 2, 2), runToLocal([1, 4, ...line], over, 2, 4)]) {
  for (let i = 2; i < run.length; i += 2) same(Math.abs(run[i] - run[i - 2]) < half, true, "route, pair or lane across zero");
}
same([...runToLocal(line, home)], line.flatMap((x, i) => i % 2 ? [] : toLocal(x, line[i + 1], home)), "plain anchor");

const { Overlay } = await import("./overlay");
const width = 1920, zoom = 3.8;
const view = Object.assign(Object.create(Overlay.prototype) as InstanceType<typeof Overlay>, {
  cam: camera(-175, 35.7, zoom, 0, width), cssW: width, cssH: H,
});
const london = toMerc01(-0.12, 51.5), tokyo = toMerc01(139.7, 35.7);
for (const run of [[...london, ...tokyo], [...tokyo, ...london]]) {
  const at = run[0] === tokyo[0] ? 0 : 2;
  view.mercRunToScreen(run, run);
  same(run[at] > 0 && run[at] < width && run[at + 1] > 0 && run[at + 1] < H, true, "Tokyo in view from 175 W");
  same(Math.abs(run[0] - run[2]) < 512 * 2 ** zoom / 2, true, "London to Tokyo takes a short step");
}

const { localNetwork } = await import("./network");
setAnchor(over);
const n = localNetwork({
  stationLinks: Float64Array.of(-10, 0, 10, 0, half - 8, 0, half - 3, 0),
  buildings: [{ hall: [half - 5, 0], corners: Float64Array.of(half - 8, 0, half - 3, 0), shops: new Float64Array(), cells: new Float64Array() }],
} as unknown as NetworkBuffers<Float64Array>, { edgePts: new Map() });
const links = n.stationLinks!, building = n.buildings![0];
close([links[2] - links[0], links[4], links[6]], [20, -8, -3], 1, "station links held in pairs");
close([building.corners[0], building.hall[0], building.corners[2]], [-8, -5, -3], 1e-6, "hall by its corners");
same(zonesTouching(-186, -39, -172, -37).some(c => c.id === "hml"), true, "Hamilton in view over 180");
