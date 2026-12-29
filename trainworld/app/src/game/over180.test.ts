// docs/world.md "Demand packs and the market" (T-4248). A zone over 180 degrees is found, measured and put in its frame as
// anywhere else: every zone is turned east until New York lies over 180, and each answer has to be the one a plain walk
// gives where the zones really lie.
Object.assign(globalThis, { location: { hash: "" } });
import type { DemandNetwork } from "../workers/demandProtocol";
const { registry } = await import("./registryData");

type Box = [number, number, number, number];
const TURN = 254; // New York from 74 W to 180
const turned = (lon: number) => { const x = lon + TURN; return x > 180 ? x - 360 : x; };
const zones = registry.cities as unknown as { id: string; center: [number, number]; origin: { lon: number }; box: Box; utcOffset?: number }[];
const home = zones.map((z) => ({ id: z.id, center: [...z.center] as [number, number], box: [...z.box] as Box, utc: z.utcOffset }));
for (const z of zones) {
  z.center = [turned(z.center[0]), z.center[1]];
  z.origin.lon = turned(z.origin.lon);
  const w = turned(z.box[0]);
  z.box = [w, z.box[1], w + z.box[2] - z.box[0], z.box[3]];
}

const { CENTRE_REACH_M, centreWithin, cityNear, lonLatToCity, MARKET_FRAME, zonesTouching } = await import("./cities");
const { lonGap, M_PER_DEG, makeFrame, metresBetween } = await import("./frame");
const { nearestZone } = await import("./zonePlace");
const { lonOffset, utcOffsetAt } = await import("./localTime");
const { inOutline } = await import("../map/coarseOutlines");
const { citiesReached, zonesNearStations } = await import("../workers/cityReach");
const { MARKET_REACH_M, marketZonesNear, splitClusters } = await import("../workers/demandClusters");
const { RoadFeed } = await import("../workers/roadFeed");

function same(got: unknown, want: unknown, msg: string) {
  if (JSON.stringify(got) !== JSON.stringify(want)) throw new Error(`${msg}: got ${JSON.stringify(got)}, want ${JSON.stringify(want)}`);
}
const close = (got: number, want: number, by: number, msg: string) => { if (!(Math.abs(got - want) <= by)) throw new Error(`${msg}: got ${got}, want ${want}`); };
/** the ids of the zones at home whose box, widened by `m`, holds a place */
const holding = (lon: number, lat: number, m: number) => {
  const dy = m / M_PER_DEG, dx = dy / Math.cos((lat * Math.PI) / 180);
  return home.filter(({ box: [w, s, e, n] }) => lon >= w - dx && lon <= e + dx && lat >= s - dy && lat <= n + dy).map((z) => z.id);
};

const sides = new Set<number>();
for (let x = -77.03; x < -70; x += 0.37) for (let lat = 38.51; lat < 43; lat += 0.41) {
  const lon = turned(x), at = `${x.toFixed(2)}, ${lat.toFixed(2)}`, cos = Math.cos((lat * Math.PI) / 180);
  sides.add(Math.sign(lon));
  const near = home.map((z) => ({ z, d: Math.hypot((x - z.center[0]) * cos, lat - z.center[1]) })).reduce((a, b) => (b.d < a.d ? b : a)).z;
  same(cityNear(lon, lat), near.id, `the nearest zone at ${at}`);
  const within = Math.hypot((x - near.center[0]) * cos, lat - near.center[1]) * M_PER_DEG <= CENTRE_REACH_M;
  same(centreWithin(lon, lat), within ? near.id : null, `the zone in reach at ${at}`);
  same(utcOffsetAt(lon, lat), within && near.utc !== undefined ? near.utc : lonOffset(lon), `the local time at ${at}`);
  same(zonesTouching(lon, lat, lon, lat).map((c) => c.id), holding(x, lat, 0), `the zones whose box holds ${at}`);
  same(zonesNearStations([lon, lat], 20_000), holding(x, lat, 20_000), `the zones a station reaches at ${at}`);
  same([...marketZonesNear(lon, lat)].sort(), holding(x, lat, MARKET_REACH_M).sort(), `the market's zones at ${at}`);
}
same(sides.size, 2, "both sides of 180 are asked about");
same([179.9, -179.9, 180, -180].map(lonOffset), [12, -12, 12, -12], "the hour on each side");

// an outline over 180, against the same one at home
const outline = (o: number) => {
  const ring = [[-0.4, 51], [0.5, 51.1], [0.3, 51.6], [-0.2, 51.5], [-0.4, 51]].map(([x, y]) => [x + o, y]);
  return {
    f: { id: `over${o}`, rings: [Float64Array.from(ring.slice(0, -1).flat())], bbox: [o - 0.4, 51, o + 0.5, 51.6] as Box },
    g: { type: "MultiPolygon" as const, coordinates: [[ring]] },
  };
};
const plain = outline(10), over = outline(180);
for (let x = -1.07; x < 1.2; x += 0.13) for (let lat = 50.73; lat < 52; lat += 0.09) {
  const lon = lonGap(0, 180 + x), at = `${x.toFixed(2)}, ${lat.toFixed(2)}`;
  close(nearestZone([over.f], lon, lat)!.d, nearestZone([plain.f], 10 + x, lat)!.d, 1e-3, `metres to the outline at ${at}`);
  same(inOutline(over.f.id, over.g, lon, lat), inOutline(plain.f.id, plain.g, 10 + x, lat), `inside the outline at ${at}`);
  same(citiesReached([over.f], [lon, lat]).size, citiesReached([plain.f], [10 + x, lat]).size, `the outline in reach at ${at}`);
}

// a pack's frame looks over 180, the market's keeps its one cut there
const pack = home.find((z) => z.id === "nyc")!;
const [px] = makeFrame({ kind: "equirect", lon: 0, lat: 0 }).fromLonLat(1, 0);
const f = makeFrame({ kind: "equirect", lon: 179.5, lat: 0 });
close(f.fromLonLatNear(-179.5, 0)[0], px, 1e-3, "a degree over 180");
same(f.fromLonLatNear(100, 5), f.fromLonLat(100, 5), "a place on the frame's own side");
same(MARKET_FRAME.fromLonLatNear(110, 5), MARKET_FRAME.fromLonLat(110, 5), "a far place of the market");
for (const x of [-74.5, -73.5]) {
  const at = lonLatToCity(turned(x), 40.7, pack.id);
  if (Math.abs(at.x) > 100_000) throw new Error(`a station of New York's pack lies ${at.x} m off`);
}
close(metresBetween(179.9, 51, -179.9, 51), metresBetween(9.9, 51, 10.1, 51), 1e-6, "the distance over 180");

// one 6 km zone of the market over 180 joins the stations on both sides of it, and no other
const world = makeFrame({ kind: "merc", lon: 0, lat: 0 });
const stations = [[179.95, 51], [-179.95, 51], [170, 51]];
const net = {
  stXY: Float32Array.from(stations.flatMap(([x, y]) => world.fromLonLat(x, y))), complex: Uint32Array.from([0, 1, 2]), fare: { base: 1, perKm: 0 },
  lineN: new Uint32Array(0), stops: new Uint32Array(0), times: new Float32Array(0), tph: new Float32Array(0), cars: new Float32Array(0), hopKm: new Float32Array(0),
} as DemandNetwork;
for (const [w, e] of [[179.97, 180.03], [-180.03, -179.97]])
  same(splitClusters(net, [], Float64Array.from([7, w, 50.98, e, 51.02]), 1).map((c) => [c.marketKey, [...c.stLocal]]), [["7", [0, 1, -1]]], "the stations of a market zone over 180");
// road tiles meet at the edge of the world
const tiles = RoadFeed.tilesOf([179.99, 51, -179.99, 51]), cols = tiles.map((k) => k >> 14).sort((a, b) => a - b);
same([cols[0], cols[cols.length - 1], cols.length], [0, 16383, 2], "the road tiles of a street over 180");
