// docs/ui-building.md "Placing stations" (Placement help)
// docs/demand-runtime.md "The first drawing"
import { realTimeout, within } from "../game/bubbleTestEnv";
import type { CellModes, DemandQueries } from "../game/demand";

const { activeCity, getWorldFrame, viewedZone } = await import("../game/cities");
const { setDemandQueries } = await import("../game/demand");
const { zoneFailures } = await import("../game/loading");
const { nearbyZones } = await import("../game/zones");
const { tool, shownDay } = await import("../game/ui");
const { CityBubbles } = await import("../game/cityBubbles");
const { near, onLegsReady, legsRevision } = await import("./cellLegs");

// Overlapping registry boxes at Romont, before either outline arrives.
const lng = 6.918, lat = 46.695, focus = "brx", beside = "vux";
const xy = Float32Array.from(getWorldFrame().fromLonLat(lng, lat));
const n = Float32Array.of(1);
const estimate: CellModes = { version: -1, day: shownDay.peek(), first: true,
  homeRail: n, homeWalk: n, homeDrive: n, homeNone: n, workRail: n, workWalk: n, workDrive: n, workNone: n };
let send!: (m: CellModes) => void;
const later = new Promise<CellModes>((resolve) => { send = resolve; });
let released = false;
setDemandQueries({
  cityCells: async () => ({ n: 1, xy }),
  cellModes: () => new Promise(() => {}),
  firstModes: async (_purpose: string, id: string) => id === beside ? later : estimate,
  bubblesDone: (id: string) => { if (id === focus) released = true; },
  legsKey: () => "",
} as unknown as DemandQueries);
activeCity.value = viewedZone.value = focus;
nearbyZones.value = [beside];
const here = () => near(lng, lat, 1000);
const count = (legs: number) => within(new Promise<boolean>((resolve) => {
  onLegsReady(() => { if (here()?.legs === legs) resolve(true); });
}), 1500);
const first = count(8);
tool.value = "station";
if (!here()?.coming) throw new Error("No waiting row before the first drawing");
if (!await first || !here()?.coming) throw new Error("Need the focus count while the neighbor loads");
const before = legsRevision();
zoneFailures.value = new Map([[beside, { retry: true, trying: false }]]);
if (legsRevision() === before || here()?.coming) throw new Error("Waiting after the neighbor failed");
zoneFailures.value = new Map();
const both = count(16);
send(estimate);
if (!await both || here()?.coming) throw new Error("The circle must count both zones");
if (near(lng, lat + 0.02, 1000)?.legs !== 0) throw new Error("An empty circle must show zero");

let drawn!: () => void;
const ready = new Promise<void>((resolve) => { drawn = resolve; });
const map = new CityBubbles(focus, {
  last: () => undefined, drawn: () => "none", draw: async () => { drawn(); return true; },
});
map.want({ dv: null, purpose: "all" });
await ready;
map.stop();
if (released) throw new Error("The station tool still needs the helper copy");
tool.value = "select";
if (!released) throw new Error("The last reader must release the helper copy");
globalThis.setTimeout = realTimeout;
console.log("ok: station counts during loading, across zones and with a shared helper copy");
