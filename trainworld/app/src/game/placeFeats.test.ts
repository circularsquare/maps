// docs/ui-windows.md "Achievements"
import { attractionsNear, placeFeats } from "./placeFeats";
import type { TransitMode } from "./transitModes";

const stations = ["port", "cabin", "tram", "rail", "bus"].map((id, i) =>
  ({ id, name: id, built: true, level: [0, 0.4, 1, 2, 3][i], lat: 70, lng: 0 }));
const groups = new Map(stations.map(s => [s.id, 1]));
const lines = new Map(stations.map(s => [s.id, [{ id: s.id }]]));
lines.get("rail")!.push({ id: "bus" });
const running = new Map<string, TransitMode>([["port", "ferry"], ["cabin", "cable"], ["tram", "tram"], ["rail", "hsr"], ["bus", "bus"]]);
const read = () => placeFeats(stations, lines, running, groups, () => "home");
const all = read();
if (all.modes?.modes.size !== 5 || all.lines?.lines.size !== 5) throw Error("Five modes and five distinct lines");
if (all.levels?.levels.size !== 4) throw Error("Fractional levels round to whole levels");
if (all.count !== 4 || all.served.some(s => s.id === "bus")) throw Error("Bus alone does not serve a station");
running.delete("bus");
if (read().modes?.modes.size !== 4) throw Error("Only running lines count");
const points = { n: 3, lat: Float64Array.of(70, 70, 70), lng: Float64Array.of(0, 0.012, 0.014) };
if (attractionsNear(all.served, points, 3) !== 2) throw Error("Distinct attractions within 500 m at high latitude");
if (attractionsNear(all.served, points, 1) !== 1) throw Error("Stop at the cap");
